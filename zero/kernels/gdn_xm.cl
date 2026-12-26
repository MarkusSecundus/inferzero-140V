// The DeltaNet of a prompt chunk on the matrix units of Xe2, in blocks of 16 tokens and 16-bit floats (Qwen4 on the Arc 140V, fast mode;
// ARC_GDN_XM, zero/xe2/engine_gdn_xm.h). ops.cl's gdn_recur sweeps the state twice a token in f32; here a block's 16 steps are solved
// at once. For one v head (state S [128 v][128 k], decays l_t, gates b_t, a block's tokens t = 0 .. 15), with r_jt = l_(j+1) .. l_t and c_t = r of
// the state before the block:
//   P = S K', Q' = S Q', G = K K', H = K Q'                    products on the units
//   d_t = b_t (v_t - c_t P_t - sum_(j<t) r_jt G_jt d_j)        the step's update vector: D = (V - c P) M, M = b (I + (r G) b)^-1, a 16 x 16
//                                                              triangular inverse in f32, the same for all 128 v
//   o_t = c_t Q'_t + sum_(j<=t) r_jt H_jt d_j                  O = c Q' + D (r H)
//   S  <- c_15 S + sum_j r_j15 d_j k_j'                        S = c S + (D r) K
// The same recurrence, not bit for bit (sums in another order, products of halves).
//
// y [channel group 64][t / 16][16 tokens][128] halves: the conv's q (unit length: gx_norm puts 1 / sqrt(128) back), k, v rows, zeros past the
// chunk's end. g [v head][t / 16][2][16]: the sums of log2 decay from the block's start, the gates. o [v head][t / 16][64 pairs of v][16 tokens]{v, v + 1}.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef NV
#define NV 32
#endif
#ifndef NK
#define NK 16
#endif
#define C ((2 * NK + NV) * 128)
#define TB 2048  // (halves of a tile of 16 tokens by 128 channels)

#ifdef GX_CONV
// the convolution over 4 tokens with SiLU, q and k rows to unit length, as ops.cl gdn_conv; the last group of channels: the gates.
// -DGX_HT: qkv as gemm_xt.cl -DXT_HT leaves it, halves in y's own layout with MT tiles a group.
// grid (16 * (2 NK + NV + 1), tiles), local (16, 1)
#ifdef GX_HT
#define GX_QT ushort
#define GX_ROW(t) convert_float8(as_half8(intel_sub_group_block_read_us8(qkv + ((size_t)hg * MT + (t) / 16) * TB + (t) % 16 * 128)))
#else
#define GX_QT float
#define GX_ROW(t) as_float8(intel_sub_group_block_read8((__global const uint*)qkv + (size_t)(t) * C + hg * 128))
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_conv(__global const GX_QT* qkv, __global const float* cstate, __global const float* cw, __global const float* ab, __global const float* dt,
                      __global const float* sa, __global ushort* y, __global float* g, int T, int tiles, float eps, int MT) {
  const int hg = get_group_id(0), b = get_group_id(1), t0 = b * 16, lane = get_sub_group_local_id();
  if (hg == 2 * NK + NV) {
    const int t = t0 + lane;
    const bool on = t < T;
    for (int h = 0; h < NV; ++h) {
      const float a = on ? ab[(size_t)t * 2 * NV + h] + dt[h] : 0.0f, z = on ? ab[(size_t)t * 2 * NV + NV + h] : 0.0f;
      const float l = on ? (a > 20.0f ? a : log(1.0f + exp(a))) * sa[h] * M_LOG2E_F : 0.0f;
      __global uint* o = (__global uint*)g + ((size_t)h * tiles + b) * 32;
      intel_sub_group_block_write2(o, as_uint2((float2)(sub_group_scan_inclusive_add(l), on ? 1.0f / (1.0f + exp(-z)) : 0.0f)));
    }
    return;
  }
  float8 w[4], h[3];
  {
    float4 f[8];
    _Pragma("unroll") for (int i = 0; i < 8; ++i) f[i] = vload4(0, cw + (size_t)(hg * 128 + i * 16 + lane) * 4);
    _Pragma("unroll") for (int j = 0; j < 4; ++j) _Pragma("unroll") for (int i = 0; i < 8; ++i) ((float*)&w[j])[i] = ((float*)&f[i])[j];
  }
  _Pragma("unroll") for (int j = 0; j < 3; ++j)
    h[j] = b ? GX_ROW(t0 - 3 + j) : as_float8(intel_sub_group_block_read8((__global const uint*)cstate + (size_t)j * C + hg * 128));
  __global ushort* o = y + ((size_t)hg * tiles + b) * TB;
  __attribute__((opencl_unroll_hint(4))) for (int i = 0; i < 16; ++i) {
    half8 r = 0;
    if (t0 + i < T) {
      const float8 x = GX_ROW(t0 + i);
      const float8 a = fma(w[3], x, fma(w[2], h[2], fma(w[1], h[1], w[0] * h[0])));
      float8 v = a / (1.0f + native_exp(-a));
      if (hg < 2 * NK) {
        const float ss = sub_group_reduce_add(dot(v.lo, v.lo) + dot(v.hi, v.hi));
        v *= rsqrt(ss + eps);
      }
      r = convert_half8(v);
      h[0] = h[1], h[1] = h[2], h[2] = x;
    }
    intel_sub_group_block_write_us8(o + i * 128, as_ushort8(r));
  }
}
#endif

#ifdef GX_STATE
// the last 3 rows (T at least 3) as the conv's history, from -DGX_HT's halves. grid (16 * (2 NK + NV)), local (16)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_state(__global const ushort* qkv, __global float* cstate, int T, int MT) {
  const int hg = get_group_id(0);
  _Pragma("unroll") for (int j = 0; j < 3; ++j) {
    const int t = T - 3 + j;
    const float8 v = convert_float8(as_half8(intel_sub_group_block_read_us8(qkv + ((size_t)hg * MT + t / 16) * TB + t % 16 * 128)));
    intel_sub_group_block_write8((__global uint*)cstate + (size_t)j * C + hg * 128, as_uint8(v));
  }
}
#endif

#ifdef GX_RECUR
#define GX_8(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
// (registers changed in place are read by inline code only: the compiler takes them for unchanged. gx_cp: a copy it may read)
inline ushort16 gx_cp(ushort16 v) {
  ushort16 r;
  __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n.decl SV v_type=G type=d num_elts=128 alias=<%1,0>\n"
                   "mov (M1_NM, 32) DV(0,0)<1> SV(0,0)<1;1,0>\nmov (M1_NM, 32) DV(2,0)<1> SV(2,0)<1;1,0>\n"
                   "mov (M1_NM, 32) DV(4,0)<1> SV(4,0)<1;1,0>\nmov (M1_NM, 32) DV(6,0)<1> SV(6,0)<1;1,0>\n}\n" : "=rw"(r) : "rw"(v));
  return r;
}
#define GX_CP(d, s) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n.decl SV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> SV(0,0)<1;1,0>\nmov (M1_NM, 32) DV(2,0)<1> SV(2,0)<1;1,0>\n"                                                       \
  "mov (M1_NM, 32) DV(4,0)<1> SV(4,0)<1;1,0>\nmov (M1_NM, 32) DV(6,0)<1> SV(6,0)<1;1,0>\n}\n" : "=rw"(d) : "rw"(s));
#define GX_ZERO(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\nmov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// c [16 rows][16 lanes] += a [16 rows][16] x w (16 values by 16 lanes, in pairs)
#define GX_MUL(c, a, w)                                                                                         \
  __asm__ volatile("{\n.decl CL v_type=G type=hf num_elts=128 alias=<%0,0>\n.decl CH v_type=G type=hf num_elts=128 alias=<%0,256>\n" \
          ".decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n.decl AH v_type=G type=ud num_elts=64 alias=<%1,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n"                                               \
          "dpas.hf.hf.8.8 (M1_NM, 16) CL.0 CL.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.hf.hf.8.8 (M1_NM, 16) CH.0 CH.0 WU.0 AH(0,0)\n}\n" :: "rw"(c), "rw"(a), "rw"(w));
// s *= f (one half)
#define GX_SCL(s, f)                                                                                            \
  __asm__ volatile("{\n.decl SV v_type=G type=hf num_elts=256 alias=<%0,0>\n"                                   \
          "mul (M1_NM, 32) SV(0,0)<1> SV(0,0)<1;1,0> %1(0,0)<0;1,0>\nmul (M1_NM, 32) SV(1,0)<1> SV(1,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(2,0)<1> SV(2,0)<1;1,0> %1(0,0)<0;1,0>\nmul (M1_NM, 32) SV(3,0)<1> SV(3,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(4,0)<1> SV(4,0)<1;1,0> %1(0,0)<0;1,0>\nmul (M1_NM, 32) SV(5,0)<1> SV(5,0)<1;1,0> %1(0,0)<0;1,0>\n" \
          "mul (M1_NM, 32) SV(6,0)<1> SV(6,0)<1;1,0> %1(0,0)<0;1,0>\nmul (M1_NM, 32) SV(7,0)<1> SV(7,0)<1;1,0> %1(0,0)<0;1,0>\n}\n" :: "rw"(s), "rw"(f));
// 16 of a tile's 128 channels from channel 16 i, a tile [16 tokens][128] halves: as rows of tokens (R), as 8 pairs of channels by 16 tokens (T: a
// transposed read of double words), as 8 pairs of tokens by 16 channels (V)
#define GX_LDR(v, p, i) { const int x_ = 16 * (i); __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d16.16x16nn flat[%1,0xFF,0xF,0xFF,%2,0x0]\n" : "=rw"(v) : "rw"((ulong)(p)), "rw"(x_)); }
#define GX_LDT(v, p, i) { const int x_ = 8 * (i); __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32.8x16tn flat[%1,0xFF,0xF,0xFF,%2,0x0]\n" : "=rw"(v) : "rw"((ulong)(p)), "rw"(x_)); }
#define GX_LDV(v, p, i) { const int x_ = 16 * (i); __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d16.16x16nt flat[%1,0xFF,0xF,0xFF,%2,0x0]\n" : "=rw"(v) : "rw"((ulong)(p)), "rw"(x_)); }
#define GX_PRE(p) __asm__ volatile("lsc_load.ugm.ca.ca (M1_NM, 1) %%null:d64x64t flat[%0]:a64\n" :: "rw"((ulong)(p)));
#ifndef PF
#define PF 2  // (tiles ahead)
#endif

// An item: 16 v of a head. S [head][v][k] floats, read at the start, written at the end. grid (NV * 128), local 128: the 8 items of a head share its
// k and q rows
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_recur(__global const ushort* y, __global const float* g, __global const float* S, __global ushort* o, __global float* Sout, int tiles) {
  const int h = get_group_id(0), sl = get_sub_group_id(), kh = h % NK, lane = get_sub_group_local_id();
#define GX_SV(i) ushort16 s##i;
  GX_8(GX_SV)
  __global const float* sp = S + ((size_t)h * 128 + sl * 16) * 128;
  {
#define GX_TV(i) half16 a##i;
    GX_8(GX_TV)
    _Pragma("unroll") for (int j = 0; j < 16; ++j) {
      const half8 r = convert_half8(as_float8(intel_sub_group_block_read8((__global const uint*)sp + j * 128)));
#define GX_IN(i) ((half*)&a##i)[j] = r.s##i;
      GX_8(GX_IN)
    }
#define GX_CI(i) GX_CP(s##i, as_ushort16(a##i))
    GX_8(GX_CI)
  }
  __global const ushort *qp = y + (size_t)kh * tiles * TB, *kp = y + (size_t)(NK + kh) * tiles * TB, *vp = y + (size_t)(2 * NK + h) * tiles * TB;
  __global const uint* gp = (__global const uint*)g + (size_t)h * tiles * 32;
  __global ushort* op = o + (size_t)h * tiles * TB + sl * 256;
  __attribute__((opencl_unroll_hint(1))) for (int b = 0; b < tiles; ++b, qp += TB, kp += TB, vp += TB, gp += 32, op += TB) {
    if (b + PF < tiles) {  // (an eighth of the k and q rows each, and the item's own share of v)
      GX_PRE(qp + PF * TB + sl * 256) GX_PRE(kp + PF * TB + sl * 256) GX_PRE(vp + PF * TB + sl * 256)
    }
    ushort16 p, u, gg, hh;
    GX_ZERO(p) GX_ZERO(u) GX_ZERO(gg) GX_ZERO(hh)
    uint8 vt;  // (a register 16 tokens of a pair of v)
    GX_LDT(vt, vp, sl)
    const float2 lb = as_float2(intel_sub_group_block_read2(gp));
#define GX_KV(i) ushort16 kv##i;
    GX_8(GX_KV)
#define GX_L(i) ushort16 kt##i, qt##i, kr##i; GX_LDT(kt##i, kp, i) GX_LDT(qt##i, qp, i) GX_LDR(kr##i, kp, i) GX_LDV(kv##i, kp, i)
#define GX_M(i) GX_MUL(p, s##i, kt##i) GX_MUL(u, s##i, qt##i) GX_MUL(gg, kr##i, kt##i) GX_MUL(hh, kr##i, qt##i)
    GX_L(0) GX_L(1) GX_M(0) GX_L(2) GX_M(1) GX_L(3) GX_M(2) GX_L(4) GX_M(3) GX_L(5) GX_M(4) GX_L(6) GX_M(5) GX_L(7) GX_M(6) GX_M(7)
    const half16 P = as_half16(gx_cp(p)), U = as_half16(gx_cp(u)), G = as_half16(gx_cp(gg)), H = as_half16(gx_cp(hh));
    // the block's 16 x 16 system
    const float L = lb.x, be = lb.y, c = native_exp2(L), Ll = sub_group_broadcast(L, 15), rl = native_exp2(Ll - L);
    float n[16];
    uint8 mv, hv;
    {
      float ab[16];
      half hr[16];
      _Pragma("unroll") for (int j = 0; j < 16; ++j) {
        const float r = native_exp2(L - sub_group_broadcast(L, j));
        ab[j] = lane > j ? r * be * convert_float(((const half*)&G)[j]) : 0.0f;
        hr[j] = lane >= j ? convert_half(r * convert_float(((const half*)&H)[j])) : 0.0h;
      }
      _Pragma("unroll") for (int j = 15; j >= 0; --j) {
        n[j] = lane == j ? 1.0f : 0.0f;
        _Pragma("unroll") for (int i = j + 1; i < 16; ++i) n[j] = fma(-sub_group_broadcast(ab[j], i), n[i], n[j]);
      }
      _Pragma("unroll") for (int j = 0; j < 8; ++j) {
        const half m0 = convert_half(sub_group_broadcast(be, 2 * j) * n[2 * j]), m1 = convert_half(sub_group_broadcast(be, 2 * j + 1) * n[2 * j + 1]);
        ((uint*)&mv)[j] = as_uint((half2)(m0, m1));
        ((uint*)&hv)[j] = as_uint((half2)(hr[2 * j], hr[2 * j + 1]));
      }
    }
    half16 R;
    const half ch = convert_half(c);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      const half2 v2 = as_half2(((const uint*)&vt)[j]);
      ((half*)&R)[2 * j] = fma(-ch, ((const half*)&P)[2 * j], v2.x), ((half*)&R)[2 * j + 1] = fma(-ch, ((const half*)&P)[2 * j + 1], v2.y);
    }
    ushort16 d, ou;
    GX_ZERO(d)
    GX_MUL(d, as_ushort16(R), mv)
    const half16 D = as_half16(gx_cp(d));
    GX_CP(ou, as_ushort16(U * ch))
    GX_MUL(ou, as_ushort16(D), hv)
    const half16 O = as_half16(gx_cp(ou));
    uint8 ow;
    _Pragma("unroll") for (int j = 0; j < 8; ++j) ((uint*)&ow)[j] = as_uint((half2)(((const half*)&O)[2 * j], ((const half*)&O)[2 * j + 1]));
    intel_sub_group_block_write8((__global uint*)op, ow);
    const ushort16 D2 = as_ushort16(D * convert_half(rl));
    const half cl = convert_half(native_exp2(Ll));
#define GX_U(i) GX_SCL(s##i, cl) GX_MUL(s##i, D2, kv##i)
    GX_8(GX_U)
  }
  {
#define GX_CO(i) const half16 e##i = as_half16(gx_cp(s##i));
    GX_8(GX_CO)
    __global float* so = Sout + ((size_t)h * 128 + sl * 16) * 128;
    _Pragma("unroll") for (int j = 0; j < 16; ++j) {
      float8 r;
#define GX_OT(i) r.s##i = convert_float(((const half*)&e##i)[j]);
      GX_8(GX_OT)
      intel_sub_group_block_write8((__global uint*)so + j * 128, as_uint8(r));
    }
  }
}
#endif

#ifdef GX_NORM
// The rows of ssm_out's input: o to unit root mean square over a head times the norm's weights times sigmoid(z), floats [T][NV 128] (what
// engine_h8.h's rotation reads). grid (16 * NV, tiles), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_norm(__global const ushort* o, __global const float* z, __global const float* w, __global float* out, int T, int tiles, float eps) {
  const int h = get_group_id(0), b = get_group_id(1);
  const float8 wv = as_float8(intel_sub_group_block_read8((__global const uint*)w));
  __global const ushort* op = o + ((size_t)h * tiles + b) * TB;
  _Pragma("unroll") for (int q = 0; q < 2; ++q) {  // (8 tokens: 4 pieces of 32 v each, a register of 16 pairs a token)
    ushort16 a[4];
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {
      const int x = 8 * q, yy = 16 * i;
      ushort16 r;
      __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32.8x16tn flat[%1,0x3F,0x3F,0x3F,%2,%3]\n" : "=rw"(r) : "rw"((ulong)op), "rw"(x), "rw"(yy));
      a[i] = r;
    }
    _Pragma("unroll") for (int t = 0; t < 8; ++t) {
      const int tt = b * 16 + q * 8 + t;
      if (tt < T) {
        // (a register holds a token's 32 consecutive v)
        float8 v;
        _Pragma("unroll") for (int i = 0; i < 4; ++i) {
          ((float*)&v)[2 * i] = convert_float(as_half(((const ushort*)&a[i])[2 * t])), ((float*)&v)[2 * i + 1] = convert_float(as_half(((const ushort*)&a[i])[2 * t + 1]));
        }
        const float ss = sub_group_reduce_add(dot(v.lo, v.lo) + dot(v.hi, v.hi)) * (1.0f / 128.0f);
        const float r = rsqrt(ss / 128.0f + eps) * rsqrt(128.0f);
        const float8 zv = as_float8(intel_sub_group_block_read8((__global const uint*)z + (size_t)tt * NV * 128 + h * 128));
        intel_sub_group_block_write8((__global uint*)out + (size_t)tt * NV * 128 + h * 128, as_uint8(v * r * wv / (1.0f + native_exp(-zv))));
      }
    }
  }
}
#endif

#ifdef GX_NROT
// gx_norm and the rotation of ssm_out's input in one (rot.cl in front, HB 1,024): z as gemm_xt.cl -DXT_HT leaves it, halves [v head][MT tiles][16
// tokens][128]; out int8 in gemm_xt.cl's order [t / 32][K / 32][32 tokens][32], a scale a token. grid (16 * K / HB, T), local (16 * K / HB, 1)
#define GX_K (NV * 128)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gx_nrot(__global const ushort* o, __global const ushort* z, __global const float* w, __global uchar* out, __global float* asc, int tiles, int MT, float eps) {
  const int t = get_group_id(1), bk = get_sub_group_id();
  const float8 wv = as_float8(intel_sub_group_block_read8((__global const uint*)w));
  float v[ROT_NV];  // (value 16 j + lane of the block)
  _Pragma("unroll") for (int q = 0; q < HB / 128; ++q) {
    const int h = bk * (HB / 128) + q, x = t % 16;
    __global const ushort* op = o + ((size_t)h * tiles + t / 16) * TB;
    const float8 zv = convert_float8(as_half8(intel_sub_group_block_read_us8(z + ((size_t)h * MT + t / 16) * TB + x * 128)));
    float ss = 0;
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {  // (a token's 32 consecutive v: a column of 16 double words, read turned)
      const int yy = 16 * i;
      ushort2 r;
      __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32.1x16tn flat[%1,0x3F,0x3F,0x3F,%2,%3]\n" : "=rw"(r) : "rw"((ulong)op), "rw"(x), "rw"(yy));
      const float a = convert_float(as_half(r.x)), b = convert_float(as_half(r.y));
      v[q * 8 + 2 * i] = a, v[q * 8 + 2 * i + 1] = b, ss += a * a + b * b;
    }
    const float r = rsqrt(sub_group_reduce_add(ss) * (1.0f / (128.0f * 128.0f)) + eps) * rsqrt(128.0f);
    _Pragma("unroll") for (int i = 0; i < 8; ++i) v[q * 8 + i] *= r * ((const float*)&wv)[i] / (1.0f + native_exp(-((const float*)&zv)[i]));
  }
  rot_block(v);
  const float m = work_group_reduce_max(rot_amax(v)), iv = m > 0.0f ? 127.0f / m : 0.0f;
  if (get_local_id(0) == 0) asc[t] = rot_scale(m);
  __global uchar* to = out + ((size_t)(t / 32) * (GX_K / 32) + bk * (HB / 32)) * 1024 + t % 32 * 32;
  _Pragma("unroll") for (int j = 0; j < ROT_NV; j += 2)
    intel_sub_group_block_write_uc2(to + j / 2 * 1024, as_uchar2(convert_char2_rte((float2)(v[j], v[j + 1]) * iv)));
}
#endif
