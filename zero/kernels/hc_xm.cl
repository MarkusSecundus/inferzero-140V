// The hyper-connection mixers of a prompt chunk on the matrix units of Xe2, in 16-bit floats (Qwen4 on the Arc 140V, fast mode; ARC_HC_XM).
// ops_flashnext.cl's prompt form writes and reads ~840 MB a mixer of a 4,096-token chunk (streams, normed values, gates, all as floats)
// between products of 10 - 40 MB. Here
//  - the residual streams are halves in tiles of 16 tokens: x [t / 16][stream][k / 16][16 tokens][16 values], a piece of 512 bytes, which
//    is what a product on the units takes and what every kernel here reads and writes at once;
//  - hx_add: the block's output added to the streams and each stream's 1 / rms; the normed values are never stored: the norm's weights are
//    in the down projection's staged rows (hx_stage), 1 / rms is applied to its sums (hx_lo);
//  - hx_up: the up projection, its gates and the mean over the streams in registers.
// The products are 16-bit float ones: no rounding of the inputs to int8, no second pass.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define E 2048
#define HC 4
#define LR 256
#define RD us8
// piece q (of E / 16) of stream c of token tile t, in halves
#define HX_AT(t, c, q) (((size_t)(t) * HC + (c)) * (E / 16) + (q)) * 256
#define H16(v) as_half16(v)
inline ushort16 rd16(__global const ushort* p) { return (ushort16)(intel_sub_group_block_read_us8(p), intel_sub_group_block_read_us8(p + 128)); }
inline void wr16(__global ushort* p, ushort16 v) { intel_sub_group_block_write_us8(p, v.lo); intel_sub_group_block_write_us8(p + 128, v.hi); }

#ifdef HX_CONV
// float rows [T][HC E] into tiles of halves, and back. grid (16 * HC, T / 16), local (16, 1). Rows past T: zeros
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_in(__global const float* x, __global ushort* xh, int T) {
  const int c = get_group_id(0), t = get_group_id(1);
  for (int q = 0; q < E / 16; ++q) {
    half16 h = 0;
    _Pragma("unroll") for (int i = 0; i < 16; ++i)
      if (t * 16 + i < T) ((half*)&h)[i] = convert_half(as_float(intel_sub_group_block_read((__global const uint*)x + ((size_t)(t * 16 + i) * HC + c) * E + q * 16)));
    wr16(xh + HX_AT(t, c, q), as_ushort16(h));
  }
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_out(__global float* x, __global const ushort* xh, int r0, int T) {  // (rows r0 .. r0 + T - 1 at their places)
  const int c = get_group_id(0), t = get_group_id(1);
  if (t * 16 + 15 < r0 || t * 16 >= r0 + T) return;
  for (int q = 0; q < E / 16; ++q) {
    const half16 h = H16(rd16(xh + HX_AT(t, c, q)));
    _Pragma("unroll") for (int i = 0; i < 16; ++i)
      if (t * 16 + i >= r0 && t * 16 + i < r0 + T) intel_sub_group_block_write((__global uint*)x + ((size_t)(t * 16 + i) * HC + c) * E + q * 16, as_uint(convert_float(((half*)&h)[i])));
  }
}
#endif

#ifdef HX_ADD
// x += g [token][stream] out [token][E] (-DHX_NOADD: nothing to add yet), rinv [token][stream] = 1 / rms of the new values.
// grid (16 * HC, T / 16), local (16, 1)
#ifdef HX_OUTH
#define HX_OT ushort
#define HX_OR(p) convert_float8(as_half8(intel_sub_group_block_read_us8(p)))
#else
#define HX_OT float
#define HX_OR(p) as_float8(intel_sub_group_block_read8((__global const uint*)(p)))
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_add(__global ushort* xh, __global const HX_OT* out, __global const float* g, __global float* rinv, float eps) {
  const int c = get_group_id(0), t = get_group_id(1), lane = get_sub_group_local_id();
  const float gl = g[(size_t)(t * 16 + lane) * HC + c];
  float16 ss = 0;
  __attribute__((opencl_unroll_hint(1))) for (int q = 0; q < E / 16; q += 8) {
    half16 x[8];
    _Pragma("unroll") for (int j = 0; j < 8; ++j) x[j] = H16(rd16(xh + HX_AT(t, c, q + j)));
#ifndef HX_NOADD
    _Pragma("unroll") for (int i = 0; i < 16; ++i) {
      const float8 o = HX_OR(out + (size_t)(t * 16 + i) * E + q * 16);
      const float gi = sub_group_broadcast(gl, i);
      _Pragma("unroll") for (int j = 0; j < 8; ++j) ((half*)&x[j])[i] = convert_half(fma(gi, ((float*)&o)[j], convert_float(((half*)&x[j])[i])));
    }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) wr16(xh + HX_AT(t, c, q + j), as_ushort16(x[j]));
#endif
    _Pragma("unroll") for (int j = 0; j < 8; ++j) { const float16 v = convert_float16(x[j]); ss = fma(v, v, ss); }
  }
  // (token i's sum in every lane's part i)
  _Pragma("unroll") for (int i = 0; i < 16; ++i) {
    const float s = sub_group_reduce_add(((float*)&ss)[i]);
    if (lane == i) rinv[(size_t)(t * 16 + i) * HC + c] = rsqrt(s / E + eps);
  }
}
#endif

// ---- products of halves: 8 rows by 16 outputs over 16 values. a: 8 rows of 16 halves (4 registers), w: 16 outputs' pairs (8 registers)
#define HX_DEF4(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\nmov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define HX_LD1(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" : "=rw"(v) : "rw"((ulong)(p)));
#define HX_LD(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" :: "rw"(v), "rw"((ulong)(p)));
// 16 rows (a: 8 registers) by 16 outputs: c 8 registers of halves [row][output]
#define HX_MUL(c, a, w)                                                                                         \
  __asm__ volatile("{\n.decl CL v_type=G type=hf num_elts=128 alias=<%0,0>\n.decl CH v_type=G type=hf num_elts=128 alias=<%0,256>\n" \
          ".decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n.decl AH v_type=G type=ud num_elts=64 alias=<%1,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n"                                               \
          "dpas.hf.hf.8.8 (M1_NM, 16) CL.0 CL.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.hf.hf.8.8 (M1_NM, 16) CH.0 CH.0 WU.0 AH(0,0)\n}\n" :: "rw"(c), "rw"(a), "rw"(w));

#ifdef HX_DOWN
// p [t / 16][stream][16 NG outputs' group][16 tokens][16 outputs] halves: the down projection's sums over each stream alone (x, whose 1 / rms
// comes after). w: the staged rows, [output group of 16][stream][k / 16][8][16] pairs of halves, the norm's weights in them.
// An item is 64 tokens x 64 outputs of a stream (the last, with the 4 inject outputs, 16). grid (groups * 512), local 512
#define NGR 17  // (groups of 16 outputs: 256 low-rank ones and the inject logits)
#define HX_4(M) M(0) M(1) M(2) M(3)
#define HX_ACC(g) ushort16 c##g##0, c##g##1, c##g##2, c##g##3;
#define HX_ZERO(g) HX_DEF4(c##g##0) HX_DEF4(c##g##1) HX_DEF4(c##g##2) HX_DEF4(c##g##3)
#define HX_W1(g) HX_LD1(w##g, wp + (size_t)g * WG, "0x0")
#define HX_ROW4(g) HX_MUL(c##g##0, a0, w##g) HX_MUL(c##g##1, a1, w##g) HX_MUL(c##g##2, a2, w##g) HX_MUL(c##g##3, a3, w##g)
#define HX_W(g) HX_LD(w##g, wp + (size_t)g * WG, "0x0")
#define HX_ST(g) wr16(pp + (size_t)g * 256, as_ushort16(c##g##0)); wr16(pp + (size_t)(HC * NGR + g) * 256, as_ushort16(c##g##1)); \
  wr16(pp + (size_t)(2 * HC * NGR + g) * 256, as_ushort16(c##g##2)); wr16(pp + (size_t)(3 * HC * NGR + g) * 256, as_ushort16(c##g##3));
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_down(__global const ushort* xh, __global const ushort* w, __global ushort* p, int tiles) {
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0);
  const size_t WG = (size_t)HC * (E / 16) * 256;  // (an output group's staged rows)
  for (int q = get_sub_group_id();; q += nsg) {
    // (a core takes the 20 items of a tile of 64 tokens together: they read the same inputs)
    const int vi = (q / 20 * ng + get_group_id(0)) * 20 + q % 20;
    if (vi >= tiles * 20) break;
    const int t = vi / 20 * 4, s = vi % 20, c = s % 4, g0 = s / 4 * 4;
    __global const ushort *x0 = xh + HX_AT(t, c, 0), *wp = w + (size_t)g0 * WG + (size_t)c * (E / 16) * 256;
    const size_t TS = (size_t)HC * (E / 16) * 256;
    __global ushort* pp = p + ((size_t)(t * HC + c) * NGR + g0) * 256;
    ushort16 a0, a1, a2, a3, w0, w1, w2, w3;
    HX_4(HX_ACC)
    HX_LD1(a0, x0, "0x0") HX_LD1(a1, x0 + TS, "0x0") HX_LD1(a2, x0 + 2 * TS, "0x0") HX_LD1(a3, x0 + 3 * TS, "0x0")
    HX_4(HX_ZERO)
    if (g0 < 16) {
      HX_4(HX_W1)
      __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < E / 16; ++k) {
        x0 += 256, wp += 256;
        HX_ROW4(0) HX_W(0) HX_ROW4(1) HX_W(1) HX_ROW4(2) HX_W(2) HX_ROW4(3) HX_W(3)
        HX_LD(a0, x0, "0x0") HX_LD(a1, x0 + TS, "0x0") HX_LD(a2, x0 + 2 * TS, "0x0") HX_LD(a3, x0 + 3 * TS, "0x0")
      }
      HX_4(HX_ST)
    } else {
      HX_W1(0)
      __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < E / 16; ++k) {
        x0 += 256, wp += 256;
        HX_ROW4(0) HX_W(0)
        HX_LD(a0, x0, "0x0") HX_LD(a1, x0 + TS, "0x0") HX_LD(a2, x0 + 2 * TS, "0x0") HX_LD(a3, x0 + 3 * TS, "0x0")
      }
      HX_ST(0)
    }
  }
}
#endif

#ifdef HX_LO
// a [t / 16][k / 16][16 tokens][16]: silu(lo / HC) of the low-rank values, lo the streams' sums times their 1 / rms; g [token][stream] =
// 2 sigmoid(inject / HC), hx_add's. grid (16, T / 16), local (16, 1)
#define NGR 17
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_lo(__global const ushort* p, __global const float* rinv, __global ushort* a, __global float* g, int T) {
  const int t = get_group_id(1), lane = get_sub_group_local_id();
  float r[HC];
  _Pragma("unroll") for (int c = 0; c < HC; ++c) r[c] = t * 16 + lane < T ? rinv[(size_t)(t * 16 + lane) * HC + c] * (1.0f / HC) : 0.0f;
  for (int n = 0; n < NGR; ++n) {
    float16 s = 0;
    _Pragma("unroll") for (int c = 0; c < HC; ++c) {
      const half16 v = H16(rd16(p + ((size_t)(t * HC + c) * NGR + n) * 256));
      _Pragma("unroll") for (int i = 0; i < 16; ++i) ((float*)&s)[i] += convert_float(((half*)&v)[i]) * sub_group_broadcast(r[c], i);
    }
    if (n < NGR - 1) {
      s = s * native_recip(1.0f + native_exp(-s));
      wr16(a + ((size_t)t * (LR / 16) + n) * 256, as_ushort16(convert_half16(s)));
    } else if (lane < HC) {
      _Pragma("unroll") for (int i = 0; i < 16; ++i) g[(size_t)(t * 16 + i) * HC + lane] = 2.0f / (1.0f + exp(-((float*)&s)[i]));
    }
  }
}
#endif

#ifdef HX_UP
// mixed [t / 16][e / 16][16 tokens][16] halves = the mean over the streams of x rinv nw sigmoid(w a). w: the staged rows, [stream][e / 16][k / 16][8][16]
// pairs of halves; nw [HC][E]: the norm's weights. An item is 64 tokens x 32 values. grid (groups * 512), local 512
#define HX_G2(M) M(0) M(1)
#define HX_ACC(g) ushort16 c##g##0, c##g##1, c##g##2, c##g##3;
#define HX_ZERO(g) HX_DEF4(c##g##0) HX_DEF4(c##g##1) HX_DEF4(c##g##2) HX_DEF4(c##g##3)
#define HX_ROW4(g) HX_MUL(c##g##0, a0, w##g) HX_MUL(c##g##1, a1, w##g) HX_MUL(c##g##2, a2, w##g) HX_MUL(c##g##3, a3, w##g)
// (the sums as they are now: to the compiler they never change)
#define HX_GET(v, c) half16 v; __asm__ volatile("{\n.decl SV v_type=G type=ud num_elts=128 alias=<%1,0>\n.decl DV v_type=G type=ud num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> SV(0,0)<1;1,0>\nmov (M1_NM, 32) DV(2,0)<1> SV(2,0)<1;1,0>\nmov (M1_NM, 32) DV(4,0)<1> SV(4,0)<1;1,0>\nmov (M1_NM, 32) DV(6,0)<1> SV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#define HX_ADD4(m, y) __asm__ volatile("{\n.decl MV v_type=G type=hf num_elts=256 alias=<%0,0>\n.decl YV v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
  "add (M1_NM, 32) MV(0,0)<1> MV(0,0)<1;1,0> YV(0,0)<1;1,0>\nadd (M1_NM, 32) MV(1,0)<1> MV(1,0)<1;1,0> YV(1,0)<1;1,0>\nadd (M1_NM, 32) MV(2,0)<1> MV(2,0)<1;1,0> YV(2,0)<1;1,0>\nadd (M1_NM, 32) MV(3,0)<1> MV(3,0)<1;1,0> YV(3,0)<1;1,0>\n" \
  "add (M1_NM, 32) MV(4,0)<1> MV(4,0)<1;1,0> YV(4,0)<1;1,0>\nadd (M1_NM, 32) MV(5,0)<1> MV(5,0)<1;1,0> YV(5,0)<1;1,0>\nadd (M1_NM, 32) MV(6,0)<1> MV(6,0)<1;1,0> YV(6,0)<1;1,0>\nadd (M1_NM, 32) MV(7,0)<1> MV(7,0)<1;1,0> YV(7,0)<1;1,0>\n}\n" :: "rw"(m), "rw"(y));
#define HX_EPI(g, i)                                                                                            \
  {                                                                                                             \
    HX_GET(z, c##g##i)                                                                                          \
    half16 x;                                                                                                   \
    HX_LD1(x, xh + HX_AT(t + i, c, e0 + g), "0x0")                                                              \
    const half16 s = native_recip(1.0h + native_exp(-z));                                                       \
    half16 y;                                                                                                   \
    _Pragma("unroll") for (int j = 0; j < 16; ++j) ((half*)&y)[j] = ((half*)&x)[j] * nw##g * ((half*)&s)[j] * sub_group_broadcast(r##i, j); \
    HX_ADD4(m##g##i, y)                                                                                         \
  }
#define HX_PUT(g, i) { HX_GET(v, m##g##i) wr16(mixed + ((size_t)(t + i) * (E / 16) + e0 + g) * 256, as_ushort16(v)); }
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_up(__global const ushort* xh, __global const ushort* w, __global const ushort* a, __global const float* rinv,
                    __global const float* nw, __global ushort* mixed, int tiles) {
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id();
  const size_t WG = (LR / 16) * 256, AS = (LR / 16) * 256;
  for (int q = get_sub_group_id();; q += nsg) {
    // (a core takes 32 items of a tile of 64 tokens together)
    const int vi = (q / 32 * ng + get_group_id(0)) * 32 + q % 32;
    if (vi >= tiles * (E / 32)) break;
    const int t = vi / (E / 32) * 4, e0 = vi % (E / 32) * 2;
    ushort16 m00, m01, m02, m03, m10, m11, m12, m13;  // (the means, changed in place as the sums are)
    HX_DEF4(m00) HX_DEF4(m01) HX_DEF4(m02) HX_DEF4(m03) HX_DEF4(m10) HX_DEF4(m11) HX_DEF4(m12) HX_DEF4(m13)
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < HC; ++c) {
      __global const ushort *wp = w + ((size_t)c * (E / 16) + e0) * WG, *ap = a + (size_t)t * AS;
      ushort16 a0, a1, a2, a3, w0, w1;
      HX_G2(HX_ACC)
      HX_LD1(a0, ap, "0x0") HX_LD1(a1, ap + AS, "0x0") HX_LD1(a2, ap + 2 * AS, "0x0") HX_LD1(a3, ap + 3 * AS, "0x0")
      HX_LD1(w0, wp, "0x0") HX_LD1(w1, wp + WG, "0x0")
      HX_G2(HX_ZERO)
      __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < LR / 16; ++k) {
        ap += 256, wp += 256;
        HX_ROW4(0) HX_LD(w0, wp, "0x0") HX_ROW4(1) HX_LD(w1, wp + WG, "0x0")
        HX_LD(a0, ap, "0x0") HX_LD(a1, ap + AS, "0x0") HX_LD(a2, ap + 2 * AS, "0x0") HX_LD(a3, ap + 3 * AS, "0x0")
      }
#define HX_RI(i) const half r##i = convert_half(rinv[(size_t)((t + i) * 16 + lane) * HC + c] * (1.0f / HC));
#define HX_NW(g) const half nw##g = convert_half(as_float(intel_sub_group_block_read((__global const uint*)nw + c * E + (e0 + g) * 16)));
      HX_RI(0) HX_RI(1) HX_RI(2) HX_RI(3) HX_NW(0) HX_NW(1)
      HX_EPI(0, 0) HX_EPI(1, 0) HX_EPI(0, 1) HX_EPI(1, 1) HX_EPI(0, 2) HX_EPI(1, 2) HX_EPI(0, 3) HX_EPI(1, 3)
    }
    HX_PUT(0, 0) HX_PUT(1, 0) HX_PUT(0, 1) HX_PUT(1, 1) HX_PUT(0, 2) HX_PUT(1, 2) HX_PUT(0, 3) HX_PUT(1, 3)
  }
}
#endif

#ifdef HX_STAGE
// The projections' rows as pairs of halves for the units (made again for a chunk: 4.5 and 4.2 MB, kept they would take 0.7 GB).
// down: Q8_0 rows (272 bytes for 256 values: 8 half scales, then the values), times the norm's weights nw [HC][E].
// grid (16 * 17, HC * E / 256), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_stage_down(__global const uchar* w, __global const float* nw, __global ushort* o) {
  const int g = get_group_id(0), s = get_group_id(1), lane = get_sub_group_local_id(), c = s / (E / 256), s0 = s % (E / 256);
  __global const uchar* p = w + ((size_t)(g * 16 + lane) * (HC * E / 256) + s) * 272;
  _Pragma("unroll") for (int q = 0; q < 16; ++q) {
    const float d = vload_half(q / 2, (__global const half*)p);
    const float16 v = convert_float16(vload16(q, (__global const char*)(p + 16))) * d;
    const float n = as_float(intel_sub_group_block_read((__global const uint*)nw + s * 256 + q * 16));  // (lane: value of the piece)
    uint8 r;
    _Pragma("unroll") for (int i = 0; i < 8; ++i)
      ((uint*)&r)[i] = as_uint(convert_half2((float2)(((float*)&v)[2 * i] * sub_group_broadcast(n, 2 * i), ((float*)&v)[2 * i + 1] * sub_group_broadcast(n, 2 * i + 1))));
    intel_sub_group_block_write8((__global uint*)(o + (((size_t)g * HC + c) * (E / 16) + s0 * 16 + q) * 256), r);
  }
}
// up: Q8S rows (320 bytes for 256 values: 16 float scales, then the values). grid (HC * E, 1), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_stage_up(__global const uchar* w, __global ushort* o) {
  const int g = get_group_id(0), lane = get_sub_group_local_id();
  __global const uchar* p = w + (size_t)(g * 16 + lane) * (LR / 256 * 320);
  _Pragma("unroll") for (int q = 0; q < 16; ++q) {
    const float d = ((__global const float*)p)[q];
    const half16 v = convert_half16(convert_float16(vload16(q, (__global const char*)(p + 64))) * d);
    intel_sub_group_block_write8((__global uint*)(o + ((size_t)g * 16 + q) * 256), as_uint8(v));
  }
}
#endif

#ifdef HX_QUANT
// The block's input: mixed's rows as int8 with a scale every 32 values, as ops.cl quant_store16 (act32) leaves them: aq [token][E], asc [E / 32][M].
// Rows T .. M - 1: zeros. grid (16 * E / 128, M / 16), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hx_quant(__global const ushort* mixed, __global char* aq, __global float* asc, int M, int T) {
  const int c = get_group_id(0) * 128, t = get_group_id(1), lane = get_sub_group_local_id();
  half16 x[8];
  _Pragma("unroll") for (int j = 0; j < 8; ++j) x[j] = H16(rd16(mixed + ((size_t)t * (E / 16) + c / 16 + j) * 256));
  _Pragma("unroll") for (int i = 0; i < 16; ++i) {
    const int m = t * 16 + i;
    if (m >= M) break;
    uchar8 q;
    float4 s;
    _Pragma("unroll") for (int b = 0; b < 4; ++b) {
      const half u = m < T ? ((half*)&x[2 * b])[i] : 0.0h, v = m < T ? ((half*)&x[2 * b + 1])[i] : 0.0h;
      const float a = convert_float(sub_group_reduce_max(fmax(fabs(u), fabs(v))));
      const float r = a > 0.0f ? 127.0f / a : 0.0f;
      ((float*)&s)[b] = a * (1.0f / 127.0f);
      ((uchar*)&q)[2 * b] = as_uchar(convert_char_rte(convert_float(u) * r)), ((uchar*)&q)[2 * b + 1] = as_uchar(convert_char_rte(convert_float(v) * r));
    }
    intel_sub_group_block_write_uc8((__global uchar*)aq + (size_t)m * E + c, q);
    if (lane < 4) asc[(size_t)(c / 32 + lane) * M + m] = lane == 0 ? s.x : lane == 1 ? s.y : lane == 2 ? s.z : s.w;
  }
}
#endif
