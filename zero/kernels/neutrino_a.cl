// Neutrino-2's attention over K and V kept as int8, on the matrix units (GPUs that run neutrino_x.cl). After
// kernels/gemm/tile.h.cl, whose functions attn_fx.cl uses the same way for the Qwen models. The network's attention is
// Inkling 2's (ops_inkling.cl ink_attn): a key's score is q . k / sqrt(128) + bias[distance] . r - sink, r 16 values a
// query, beside a key of score 0 that has no value; the sum times a gate's sigmoid.
//
// The cache of a layer visit, [8 heads][cap / 16 blocks] of 16 positions, a ring: K 32 words of 4 dims for the 16 keys
// (the systolic layout), V 128 dims of 16 keys' bytes; behind each, a scale a (head, position). Half of f16's memory.
//
// A sub-group takes one head's 8 consecutive rows over 32 keys at a time. The bias: with the table's distances stored
// backwards, the products of 8 rows' r with 16 distances are one DPAS; each row needs them one distance further along
// than the row before, which is a shuffle.
#define HD 128
#define BLKW 512      // words of a block, of K or of V
#define PADX 48       // the bias table's zeros on either side
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable

// ---- K and V rows into the cache: normed (K scaled down to a length of at most thr, V an RMS norm, as ink_rows_kv),
// then int8 with a scale each. x: K's rows, then V's: [2][T][KG] in two buffers. grid (128 * 2 * HKV, T), local (128, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_kv8(__global const float* k0, __global const float* v0, __global uchar* kc, __global uchar* vc, int HKV,
                     int cap, int pos0, float thr, float eps) {
  __local float2 red[8];
  const int g = get_group_id(0), l = get_local_id(0), t = get_group_id(1), isv = g >= HKV, h = isv ? g - HKV : g;
  float a = (isv ? v0 : k0)[((size_t)t * HKV + h) * HD + l];
  const float2 r1 = (float2)(sub_group_reduce_add(a * a), sub_group_reduce_max(fabs(a)));
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = r1;
  barrier(CLK_LOCAL_MEM_FENCE);
  float ss = 0.0f, mx = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += red[i].x, mx = fmax(mx, red[i].y);
  const float f = isv ? rsqrt(ss / 128.0f + eps) : clamp(thr / (sqrt(ss) + 1e-6f), 0.0f, 1.0f);
  const int u = (pos0 + t) % cap;
  const size_t blk = (size_t)h * (cap / 16) + u / 16;
  const uchar q = as_uchar(convert_char_sat_rte(mx > 0.0f ? a * (127.0f / mx) : 0.0f));
  if (isv) vc[blk * (BLKW * 4) + l * 16 + u % 16] = q;
  else kc[blk * (BLKW * 4) + (l / 4 * 16 + u % 16) * 4 + l % 4] = q;
  if (l == 0) ((__global float*)((isv ? vc : kc) + (size_t)HKV * cap * HD))[(size_t)h * cap + u] = mx * f / 127.0f;
}

// 8 rows' bias at the 16 columns from `at` on of the table
#define TSTR (ext + 2 * PADX)
inline float8 tile_bias(short8 r, __global const uint* table, int at, int ext) {
  int b[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) b[p] = as_int(intel_sub_group_block_read(table + p * TSTR + at));
  return tile_f16_r8(r, (int8)(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]), (float8)0.0f);
}
// row r of the 16 columns that start r before cur's: prev's last r, then cur's
#define SHIFTED(prev, cur)                                                                                            \
  (float8)(cur.s0, intel_sub_group_shuffle_up(prev.s1, cur.s1, 1u), intel_sub_group_shuffle_up(prev.s2, cur.s2, 2u),   \
           intel_sub_group_shuffle_up(prev.s3, cur.s3, 3u), intel_sub_group_shuffle_up(prev.s4, cur.s4, 4u),           \
           intel_sub_group_shuffle_up(prev.s5, cur.s5, 5u), intel_sub_group_shuffle_up(prev.s6, cur.s6, 6u),           \
           intel_sub_group_shuffle_up(prev.s7, cur.s7, 7u))

// ---- The attention. T rows from position pos0 on; win: 0 or the sliding window; table: the bias, [8 pairs of terms]
// [ext + 2 PADX] pairs of halves, distance d at PADX + ext - 1 - d.
// CHUNKED (one token and passes of up to 8 rows): the keys cut into chunks of ck (a multiple of 32) at fixed positions,
// chunk c0 + the group's; part [(row, head)][nch] {largest score, sum, 128 values} for nt_oin or ink_attn_merge, which add
// the sink. grid (HPG * 16 * nch, HKV), local (HPG * 16, 1).
// Otherwise the whole range of keys and the finished output, out [row][H][128]: NT groups of 8 rows of a head beside each
// other in a work-group. grid (ceil(T / (8 NT)) * NT * HPG * 16, HKV), local (NT * HPG * 16, 1)
#ifndef NT
#define NT 1
#endif
#define HPG 3
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_attn(__global const float* q, __global const float* rq, __global const float* sink, __global const float* gate,
                      __global const uint* kq, __global const uint* vq, __global const uint* table, int ext, int H, int HKV,
                      int pos0, int win, int cap, int T, int ck, int c0, int nch, __global float* out) {
  __local uchar qb[NT * HPG][8 * HD];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), kvh = get_group_id(1), h = kvh * HPG + sg % HPG;
#ifdef CHUNKED
  const int m0 = 0, chunk = get_group_id(0);
#else
  const int m0 = (((int)get_num_groups(0) - 1 - (int)get_group_id(0)) * NT + sg / HPG) * 8;  // (the most keys first)
  if (m0 >= T) return;
#endif
  const int nrow = min(8, T - m0), pfirst = pos0 + m0, plast = pfirst + nrow - 1, nbc = cap / 16;
  const size_t blk0 = (size_t)kvh * nbc;
  __global const float* ksc = (__global const float*)(kq + (size_t)HKV * nbc * BLKW);
  __global const float* vsc = (__global const float*)(vq + (size_t)HKV * nbc * BLKW);

  // the rows: q as int8 (the scores' A operand), its scale in the log2 domain; r as halves; the sink
  short8 qa[4], ra;
  float qs_[8], sk_[8];
  int ps_[8];
  {
    short r_[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const size_t th = (size_t)(m0 + min(r, nrow - 1)) * H + h;
      const uint8 v0 = intel_sub_group_block_read8((__global const uint*)(q + th * HD));
      const float v[8] = {as_float(v0.s0), as_float(v0.s1), as_float(v0.s2), as_float(v0.s3), as_float(v0.s4), as_float(v0.s5), as_float(v0.s6), as_float(v0.s7)};
      float a = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmax(a, fabs(v[i]));
      a = sub_group_reduce_max(a);
      const float inv = a > 0.0f ? 127.0f / a : 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) qb[sg][r * HD + i * 16 + lane] = as_uchar(convert_char_sat_rte(v[i] * inv));
      qs_[r] = a / 127.0f * (M_LOG2E_F * 0.08838834764831845f);  // (1 / sqrt(128))
      sk_[r] = sink[th] * M_LOG2E_F;
      r_[r] = as_short(convert_half(rq[th * 16 + lane] * M_LOG2E_F));
      ps_[r] = r < nrow ? pfirst + r : -1;
    }
    ra = (short8)(r_[0], r_[1], r_[2], r_[3], r_[4], r_[5], r_[6], r_[7]);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#define QR(r) as_short(intel_sub_group_block_read_us((__local const ushort*)(qb[sg] + (r) * HD + kb * 32)))
      qa[kb] = (short8)(QR(0), QR(1), QR(2), QR(3), QR(4), QR(5), QR(6), QR(7));
    }
  }
  const float8 qsv = (float8)(qs_[0], qs_[1], qs_[2], qs_[3], qs_[4], qs_[5], qs_[6], qs_[7]);
  const float8 skv = (float8)(sk_[0], sk_[1], sk_[2], sk_[3], sk_[4], sk_[5], sk_[6], sk_[7]);
  const int8 posv = (int8)(ps_[0], ps_[1], ps_[2], ps_[3], ps_[4], ps_[5], ps_[6], ps_[7]);
  const int8 lov = win > 0 ? posv - win + 1 : (int8)0;

  float8 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = (float8)0.0f;
#ifdef CHUNKED
  const int klo = max(win > 0 ? max(0, pfirst - win + 1) : 0, (c0 + chunk) * ck), khi = min(plast, (c0 + chunk + 1) * ck - 1);
  float8 mx = (float8)(-INFINITY), lp = (float8)0.0f;
#else
  const int klo = win > 0 ? max(0, pfirst - win + 1) : 0, khi = plast;
  float8 mx = (float8)0.0f, lp = (float8)(lane == 0 ? 1.0f : 0.0f);  // (the sink: a key of score 0 without a value)
#endif
  float8 bprev = (float8)0.0f;  // (the bias of the 16 distances before the block's, for the rows' shuffles)
  bool fresh = true;
  for (int s = klo / 32; s <= khi / 32; ++s) {  // (none when the range is empty: klo > khi may still share a span, masked)
    const int k0 = 32 * s;
    const size_t o0 = blk0 + (size_t)((2 * s) % nbc), o1 = blk0 + (size_t)((2 * s + 1) % nbc);
    __global const uint* kp0 = kq + o0 * BLKW;
    __global const uint* kp1 = kq + o1 * BLKW;
#ifndef CHUNKED
    if (s < khi / 32) {  // (the next span's blocks into L1, shared out over the work-group)
      const size_t n0 = blk0 + (size_t)((2 * s + 2) % nbc), n1 = blk0 + (size_t)((2 * s + 3) % nbc);
      for (int p = sg; p < 16; p += NT * HPG)
        intel_sub_group_block_prefetch_ui8(((p & 8) ? vq : kq) + ((p & 4) ? n1 : n0) * BLKW + (p & 3) * 128);
    }
#endif
    int8 a0 = (int8)0, a1 = (int8)0;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      a0 = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kp0 + kb * 128)), a0);
      a1 = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kp1 + kb * 128)), a1);
    }
    const float ks0 = as_float(intel_sub_group_block_read((__global const uint*)(ksc + o0 * 16))), ks1 = as_float(intel_sub_group_block_read((__global const uint*)(ksc + o1 * 16)));
    float8 s0 = convert_float8(a0) * qsv * ks0 - skv, s1 = convert_float8(a1) * qsv * ks1 - skv;
    // the bias: row r's distance to key k0 + l is pfirst + r - k0 - l, the table's column x - r + l
    const int x = PADX + ext - 1 - (pfirst - k0);
    if (x + 31 >= PADX) {  // (some key of the span within ext of the first row; the others read the table's zeros)
#define BIAS(at) tile_bias(ra, table, at, ext)
      if (fresh) bprev = BIAS(x - 16);
      fresh = false;
      const float8 b0 = BIAS(x), b1 = BIAS(x + 16);
      s0 += SHIFTED(bprev, b0), s1 += SHIFTED(b0, b1);
      bprev = b1;
    }
    const int key0 = k0 + lane, key1 = key0 + 16;
    if (k0 + 31 > pfirst || win > 0) {  // (the causal edge, the window's: a mask a row. A chunk's own ends are spans')
      const int8 hi = min(posv, (int8)khi), lo = max(lov, (int8)klo);
      s0 = select((float8)(-INFINITY), s0, (int8)(key0) <= hi && (int8)(key0) >= lo);
      s1 = select((float8)(-INFINITY), s1, (int8)(key1) <= hi && (int8)(key1) >= lo);
    }
    // the online softmax's step, as attn_fx
    const float8 tm = tile_rmax8(fmax(s0, s1));
    const int8 grew = isgreater(tm, mx);
    const float8 mn = fmax(mx, tm), corr = select((float8)1.0f, native_exp2(mx - mn), grew);
    lp *= corr;
    mx = mn;
    const float8 ms = select(mx, (float8)0.0f, isinf(mx)), p0 = native_exp2(s0 - ms), p1 = native_exp2(s1 - ms);
    lp += p0 + p1;
    // the weights times V's scales in 0..255 of each row's own largest (its keys alone: the same whatever rows are beside it)
    const float8 w0 = p0 * as_float(intel_sub_group_block_read((__global const uint*)(vsc + o0 * 16)));
    const float8 w1 = p1 * as_float(intel_sub_group_block_read((__global const uint*)(vsc + o1 * 16)));
    const float8 pmv = tile_rmax8(fmax(w0, w1)), inv = select((float8)0.0f, 255.0f * native_recip(pmv), isgreater(pmv, (float8)0.0f));
    const int8 q0 = min(convert_int8_rte(w0 * inv), (int8)255), q1 = min(convert_int8_rte(w1 * inv), (int8)255);
    const float8 ps = pmv * (1.0f / 255.0f);
    const uint pr0 = tile_p_pair(q0.s0, q0.s1, q1.s0, q1.s1, lane), pr1 = tile_p_pair(q0.s2, q0.s3, q1.s2, q1.s3, lane),
               pr2 = tile_p_pair(q0.s4, q0.s5, q1.s4, q1.s5, lane), pr3 = tile_p_pair(q0.s6, q0.s7, q1.s6, q1.s7, lane);
    const ushort8 pa = (ushort8)((ushort)pr0, (ushort)(pr0 >> 16), (ushort)pr1, (ushort)(pr1 >> 16), (ushort)pr2,
                                 (ushort)(pr2 >> 16), (ushort)pr3, (ushort)(pr3 >> 16));
    __global const uint4* vp0 = (__global const uint4*)(vq + o0 * BLKW);
    __global const uint4* vp1 = (__global const uint4*)(vq + o1 * BLKW);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int8 acc = tile_u8_r8(pa, as_int8((uint8)(vp0[16 * i + lane], vp1[16 * i + lane])), (int8)0);
      o[i] = fma(o[i], corr, convert_float8(acc) * ps);
    }
  }
  const float8 sum = tile_rsum8(lp);
#ifdef CHUNKED
#define WR(r, c)                                                                                                    \
  if (r < nrow) {                                                                                                   \
    __global float* d = out + (((size_t)r * H + h) * nch + chunk) * (HD + 2);                                       \
    if (lane == 0) d[0] = isinf(mx.c) ? 0.0f : mx.c * M_LN2_F, d[1] = isinf(mx.c) ? 0.0f : sum.c;                    \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) d[2 + 16 * i + lane] = o[i].c;                                    \
  }
#else
#define WR(r, c)                                                                                                    \
  if (r < nrow) {                                                                                                   \
    const size_t at = ((size_t)(m0 + r) * H + h) * HD + lane;                                                       \
    _Pragma("unroll") for (int i = 0; i < 8; ++i)                                                                   \
      out[at + 16 * i] = o[i].c / sum.c * (1.0f / (1.0f + exp(-gate[at + 16 * i])));                                \
  }
#endif
  WR(0, s0) WR(1, s1) WR(2, s2) WR(3, s3) WR(4, s4) WR(5, s5) WR(6, s6) WR(7, s7)
}
