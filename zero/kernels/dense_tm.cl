// The dense products of 1 - 8 rows (generation, a check of drafts) from K-quant rows that lie 16 side by side
// (ARC_DENSE_TURN, zero/gemm/strategies/dense_tm.h): dword x of the group's row r at x * 16 + r of its superblock, so a
// message is one piece of 512 bytes. The inputs go once into the core's local memory as halves; a thread takes 16 rows
// over the whole input and multiplies on the matrix units in halves, the sums of 256 values each added up in f32: a
// row's result does not depend on how many rows a pass has.
// -DQT=5: Q5_K (44 dwords: d and dmin, 12 bytes of scales and minimums, the fifth bits, the low nibbles), 6: Q6_K (54:
// low nibbles, upper pairs of bits, 16 int8 scales, d). -DTR: rows, -DKK: inputs. 256 registers.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef TR
#define TR 1
#endif
#ifndef KK
#define KK 2048
#endif
#if QT == 5
#define SBD 44
#else
#define SBD 54
#endif
#define DT_STR_(x) #x
#define DT_STR(x) DT_STR_(x)
#if TR == 1
typedef half hr_t;
#elif TR == 2
typedef half2 hr_t;
#elif TR <= 4
typedef half4 hr_t;
#else
typedef half8 hr_t;
#endif
// (hc_xm.cl HX_MULR, HX_PAIRS)
#define DT_MUL(c, a, \
    w) __asm__ \
    volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n" \
             ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
  "dpas.hf.hf.8." DT_STR(TR) " (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n}\n" : "+rw"(c) : "rw"(a), "rw"(w));
#define DT_PAIRS(o, r, s, \
    OFF) __asm__("{\n.decl RB v_type=G type=ub num_elts=64 alias=<%1,0>\n" \
                 ".decl P0 v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
  ".decl P1 v_type=G type=hf num_elts=32 alias=<%0,64>\n.decl U0 v_type=G type=w num_elts=32 alias=<%0,0>\n" \
  ".decl U1 v_type=G type=w num_elts=32 alias=<%0,64>\n" \
  ".decl SC v_type=G type=hf num_elts=32 alias=<%2,0>\n"                                                        \
  "add (M1_NM, 32) U0(0,0)<1> RB(0,0)<4;2,1> 0x6600:w\nadd (M1_NM, 32) U1(0,0)<1> RB(0,2)<4;2,1> 0x6600:w\n"      \
  "add (M1_NM, 32) P0(0,0)<1> P0(0,0)<1;1,0> " OFF ":hf\nadd (M1_NM, 32) P1(0,0)<1> P1(0,0)<1;1,0> " OFF ":hf\n"  \
  "mul (M1_NM, 32) P0(0,0)<1> P0(0,0)<1;1,0> SC(0,0)<1;1,0>\n" \
  "mul (M1_NM, 32) P1(0,0)<1> P1(0,0)<1;1,0> SC(0,0)<1;1,0>\n}\n" : "=rw"(o) : "rw"(r), "rw"(s));
inline uint dt_2h(half v) { return upsample(as_ushort(v), as_ushort(v)); }
inline float dt_half(uint v) { return vload_half(0, (const __private half*)&v); }

// (Q5_K: h the header, q[0] the fifth bits, q[1 .. 4] the nibbles; Q6_K: q[0 .. 3] nibbles, q[4 .. 5] upper bits, h
//  scales and d)
typedef struct { uint8 q[6]; uint8 h; } sb_t;
inline void dt_load(sb_t* b, __global const uint* p) {
#if QT == 5
  b->h.lo = intel_sub_group_block_read4(p);
  _Pragma("unroll") for (int i = 0; i < 5; ++i) b->q[i] = intel_sub_group_block_read8(p + (4 + 8 * i) * 16);
#else
  _Pragma("unroll") for (int i = 0; i < 6; ++i) b->q[i] = intel_sub_group_block_read8(p + 8 * i * 16);
  b->h.lo = intel_sub_group_block_read4(p + 48 * 16);
  b->h.s4 = intel_sub_group_block_read(p + 52 * 16);
#endif
}

// -DDT_GDN (one token of a DeltaNet layer, the q / k / v and z rows in one stack: 768 pieces of 16 rows, three for each
// of 256 threads): the two small steps after this product in its own launch. A work-group takes 32 neighbouring pieces
// a round, so whole groups of 128 channels: at the end it runs their convolution over the last 4 tokens and keeps the
// new history (ops.cl gdn_conv -DCONV_UPD; the raw q / k / v rows are not written). And the a / b rows
// (abw, Q8_0, 2 NV): 8 rows a work-group, a thread 2 pieces of 256 inputs, their sums added in local memory
// -DTR=2 .. 4 the same for a check of drafts (-DDT_SPEC): the history as it was goes to cpre and the raw q / k / v rows
// to craw, for the drafts taken back (Engine::verify_done); T <= TR the rows there are
#ifdef DT_GDN
#if TR > 4 || QT != 5 || KK != 2048
#error "DT_GDN: one to four rows, Q5_K, 2,048 inputs"
#endif
#ifdef DT_SPEC
#define DT_SARG , __global float* cpre, __global float* craw, int T
#else
#define DT_SARG
#define T 1
#endif
#define DT_GARG , __global float* cstate, __global const float* cw, __global float* cout, int nqk, float eps, \
    __global const uchar* abw, __global float* ab, int nab DT_SARG
#define DT_VI0 (get_group_id(0) * 32 + sg)
inline float8 dt_conv(const float8 h0, const float8 h1, const float8 h2, const float8 x, __global const float* cwp,
    const bool qk, const float qscale, const float eps) {
  float8 acc;
#define DT_TAP(s, i) { const float4 wi = vload4(i, cwp); acc.s = wi.x * h0.s + wi.y * h1.s + wi.z * h2.s + wi.w * x.s; }
  DT_TAP(s0, 0) DT_TAP(s1, 1) DT_TAP(s2, 2) DT_TAP(s3, 3) DT_TAP(s4, 4) DT_TAP(s5, 5) DT_TAP(s6, 6) DT_TAP(s7, 7)
  float8 v = acc / (1.0f + exp(-acc));
  if (qk) v *= rsqrt(sub_group_reduce_add(dot(v.lo, v.lo) + dot(v.hi, v.hi)) + eps) * qscale;
  return v;
}
#else
#define DT_GARG
#define DT_VI0 (get_group_id(0) + sg * ng)
#endif
// aq [t][KK] int8, asc [KK / 32][M] their scales; C [t][ldc] floats from column c_off, N rows of w; add 1: onto what is
// there. Rows from N0 on go to C2 [t][ldc2] instead (the DeltaNet's two matrices are one stack of rows; N0 = N: none).
// grid (groups * 512), local 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dt_mv(__global const uchar* aq, __global const float* asc, __global const uint* w, __global float* C,
    int M, int N, int ldc, int c_off, int add,
                    __global float* C2, int N0, int ldc2 DT_GARG) {
  __local ushort la[TR * KK];
  __local float ls[TR * KK / 32];  // (each 32 inputs' sum: what a minimum is multiplied by)
#ifdef DT_GDN
  __local float cs[TR * 1024], as[TR * 64];  // (this group's q / k / v sums; its a / b rows' parts)
#endif
  const int nsg = get_num_sub_groups(), sg = get_sub_group_id(), lane = get_sub_group_local_id(), ng =
      get_num_groups(0);
  for (int i = sg; i < TR * (KK / 256); i += nsg) {
    const int t = i / (KK / 256), s = i % (KK / 256);
    const uchar16 q = intel_sub_group_block_read_uc16(aq + (size_t)t * KK + s * 256);
    const float sc = asc[(size_t)(s * 8 + lane % 8) * M + t];
    ushort16 h;
    float8 b8;
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      const float f = sub_group_broadcast(sc, j), a = convert_float(as_char(((const uchar*)&q)[2 * j])) * f, b =
          convert_float(as_char(((const uchar*)&q)[2 * j + 1])) * f;
      ((ushort*)&h)[2 * j] = as_ushort(convert_half(a)), ((ushort*)&h)[2 * j + 1] = as_ushort(convert_half(b));
      ((float*)&b8)[j] = sub_group_reduce_add(a + b);
    }
    intel_sub_group_block_write_us8(la + t * KK + s * 256, h.lo), intel_sub_group_block_write_us8(la + t * KK + s * 256
        + 128, h.hi);
#if QT == 5
    if (lane < 8) ls[t * (KK / 32) + s * 8 + lane] = lane < 4 ? (lane < 2 ? (lane ? b8.s1 : b8.s0) : (lane == 2 ? b8.s2
        : b8.s3)) : (lane < 6 ? (lane == 4 ? b8.s4 : b8.s5) : (lane == 6 ? b8.s6 : b8.s7));
#endif
  }
  sb_t cur, nxt;
  const int first = DT_VI0;
  if (first < N / 16) dt_load(&nxt, w + (size_t)first * (KK / 256) * SBD * 16);  // (asked for before the wait)
#ifdef DT_GDN
  {  // (asked for now, read at the end)
    const int hg = sg / 4 * 32 + get_group_id(0) * 4 + sg % 4;  // (sg < 8: the channel group this thread convolves)
    if (sg < 8) {
      _Pragma("unroll") for (int j = 0; j < 3; ++j) prefetch(cstate + (size_t)j * N0 + hg * 128 + lane * 8, 8);
      prefetch(cw + (size_t)(hg * 128 + lane * 8) * 4, 16), prefetch(cw + (size_t)(hg * 128 + lane * 8) * 4 + 16, 16);
    }
  }
  uint4 abq[2];
  float abd[2];
  _Pragma("unroll") for (int p = 0; p < 2; ++p) {  // (rows 8 g .. 8 g + 7, 8 superblocks each: pieces sg and sg + 32)
    const int pc = sg + 32 * p, r = get_group_id(0) * 8 + pc / 8, s = pc % 8;
    __global const uchar* q = abw + ((size_t)min(r, nab - 1) * (KK / 256) + s) * 272;
    abd[p] = vload_half(lane / 2, (__global const half*)q), abq[p] = vload4(0, (__global const uint*)(q + 16 + 16
        * lane));
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#ifdef DT_GDN
  _Pragma("unroll") for (int p = 0; p < 2; ++p) {
    const int s = (sg + 32 * p) % 8;
    _Pragma("unroll") for (int t = 0; t < TR; ++t) {
      float acc = 0;
      _Pragma("unroll") for (int j = 0; j < 4; ++j) {  // (values 16 lane + 4 j .. + 3)
        const half4 a = vload4(0, (__local const half*)la + t * KK + s * 256 + 16 * lane + 4 * j);
        acc += dot(convert_float4(as_char4(((const uint*)&abq[p])[j])), convert_float4(a));
      }
      acc = sub_group_reduce_add(acc * abd[p]);
      if (lane == 0) as[t * 64 + sg + 32 * p] = acc;
    }
  }
#endif
  for (int vi = first; vi < N / 16; vi += ng * nsg) {
    __global const uint* wp = w + (size_t)vi * (KK / 256) * SBD * 16;
    float sum[TR];
    _Pragma("unroll") for (int t = 0; t < TR; ++t) sum[t] = 0;
    __attribute__((opencl_unroll_hint(1))) for (int s = 0; s < KK / 256; ++s) {
      cur = nxt;
      if (s + 1 < KK / 256) dt_load(&nxt, wp + (s + 1) * SBD * 16);
      else if (vi + ng * nsg < N / 16) dt_load(&nxt, wp + (size_t)(ng * nsg) * (KK / 256) * SBD * 16);
      hr_t acc = 0;
      __local const ushort* ap = la + s * 256;
#if QT == 5
      const uint h0 = cur.h.s0, h1 = cur.h.s1, h2 = cur.h.s2, h3 = cur.h.s3;
      const float d = dt_half(h0 & 0xFFFF), dm = dt_half(h0 >> 16);
      float xs[TR];
      _Pragma("unroll") for (int t = 0; t < TR; ++t) xs[t] = as_float(intel_sub_group_block_read((__local const uint*)ls
          + t * (KK / 32) + s * 8 - (s * 8 + 16 > KK / 32 ? 8 : 0)));
      _Pragma("unroll") for (int b = 0; b < 8; ++b) {
        const int e = b % 4 * 8;
        const uint sc = b < 4 ? (h1 >> e) & 63 : ((h3 >> e) & 15) | (((h1 >> (e + 6)) & 3) << 4), mn = b < 4
            ? (h2 >> e) & 63 : ((h3 >> (e + 4)) & 15) | (((h2 >> (e + 6)) & 3) << 4);
        const uint s2 = dt_2h(convert_half(d * convert_float(sc)));
        const float mf = dm * convert_float(mn);
        _Pragma("unroll") for (int t = 0; t < TR; ++t) sum[t] = fma(-mf, (s * 8 + 16 > KK / 32
            ? sub_group_broadcast(xs[t], 8 + b) : sub_group_broadcast(xs[t], b)), sum[t]);
        const uint8 L = cur.q[1 + b / 2], H = cur.q[0];
        _Pragma("unroll") for (int h = 0; h < 2; ++h) {
          hr_t a;
          _Pragma("unroll") for (int t = 0; t < TR; ++t) ((half*)&a)[t] = as_half(intel_sub_group_block_read_us(ap + t
              * KK + b * 32 + h * 16));
          uint2 o[4];
          _Pragma("unroll") for (int i = 0; i < 4; ++i) {
            const uint c = ((((const uint*)&L)[4 * h + i] >> (4 * (b & 1))) & 0x0F0F0F0Fu) | (((((const uint*)&H)[4 * h
                + i] >> b) & 0x01010101u) << 4);
            DT_PAIRS(o[i], c, s2, "0xE600")
          }
          const uint8 pw = (uint8)(o[0], o[1], o[2], o[3]);
          DT_MUL(acc, a, pw)
        }
      }
#else
      const float d = dt_half(cur.h.s4);
      _Pragma("unroll") for (int q = 0; q < 16; ++q) {  // (16 values: quarter u of a half n of the superblock)
        const int n = q / 8, u = q % 8 / 2, h = q % 2;
        const uint8 L = cur.q[2 * n + (u & 1)], H = cur.q[4 + n];
        const uint s2 = dt_2h(convert_half(d * convert_float((char)(((const uint*)&cur.h)[q / 4] >> (8 * (q % 4))))));
        hr_t a;
        _Pragma("unroll") for (int t = 0; t < TR; ++t) ((half*)&a)[t] = as_half(intel_sub_group_block_read_us(ap + t
            * KK + q * 16));
        uint2 o[4];
        _Pragma("unroll") for (int i = 0; i < 4; ++i) {
          const uint c = ((((const uint*)&L)[4 * h + i] >> (u >= 2 ? 4 : 0)) & 0x0F0F0F0Fu) | (((((const uint*)&H)[4 * h
              + i] >> (2 * u)) & 0x03030303u) << 4);
          DT_PAIRS(o[i], c, s2, "0xE620")
        }
        const uint8 pw = (uint8)(o[0], o[1], o[2], o[3]);
        DT_MUL(acc, a, pw)
      }
#endif
      _Pragma("unroll") for (int t = 0; t < TR; ++t) sum[t] += convert_float(((const half*)&acc)[t]);
    }
#ifdef DT_GDN
    if (vi * 16 < N0) {
      _Pragma("unroll") for (int t = 0; t < TR; ++t) intel_sub_group_block_write((__local uint*)cs + t * 1024
          + (vi / 256 * 32 + sg) * 16, as_uint(sum[t]));
      continue;
    }
#endif
    _Pragma("unroll") for (int t = 0; t < TR; ++t) {
      __global uint* o = vi * 16 < N0 ? (__global uint*)C + (size_t)t * ldc + c_off + vi * 16 : (__global uint*)C2
          + (size_t)t * ldc2 + vi * 16 - N0;
      intel_sub_group_block_write(o, as_uint(add ? sum[t] + as_float(intel_sub_group_block_read(o)) : sum[t]));
    }
  }
#ifdef DT_GDN
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg < 8) {
    const int hg = sg / 4 * 32 + get_group_id(0) * 4 + sg % 4, c0 = hg * 128 + lane * 8;
    float8 h[3 + TR];  // (the last three tokens', then this pass's)
    _Pragma("unroll") for (int j = 0; j < 3; ++j) h[j] = vload8(0, cstate + (size_t)j * N0 + c0);
    _Pragma("unroll") for (int t = 0; t < TR; ++t) h[3 + t] = vload8(0, cs + t * 1024 + sg * 128 + lane * 8);
#ifdef DT_SPEC
    _Pragma("unroll") for (int j = 0; j < 3; ++j) vstore8(h[j], 0, cpre + (size_t)j * N0 + c0);
    _Pragma("unroll") for (int t = 0; t < TR; ++t) if (t < T) vstore8(h[3 + t], 0, craw + (size_t)t * N0 + c0);
#endif
    _Pragma("unroll") for (int t = 0; t < TR; ++t) {
      const float8 v = dt_conv(h[t], h[t + 1], h[t + 2], h[t + 3], cw + (size_t)c0 * 4, hg < 2 * nqk, hg < nqk
          ? rsqrt(128.0f) : 1.0f, eps);
      if (t < T) vstore8(v, 0, cout + (size_t)t * N0 + c0);
    }
    _Pragma("unroll") for (int j = 0; j < 3; ++j) {
      float8 v = h[j + 1];
      _Pragma("unroll") for (int t = 2; t <= TR; ++t) if (T == t) v = h[j + t];
      vstore8(v, 0, cstate + (size_t)j * N0 + c0);
    }
  } else if (sg == 8 && lane < 8) {
    _Pragma("unroll") for (int t = 0; t < TR; ++t) {
      float v = 0;
      _Pragma("unroll") for (int s = 0; s < 8; ++s) v += as[t * 64 + lane * 8 + s];
      if (t < T && get_group_id(0) * 8 + lane < nab) ab[t * nab + get_group_id(0) * 8 + lane] = v;
    }
  }
#endif
}
