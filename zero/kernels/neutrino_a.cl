// Neutrino-2's attention over K and V kept as int8, on the matrix units (GPUs that run neutrino_x.cl). After
// kernels/gemm/tile.h.cl, whose functions attn_fx.cl uses the same way for the Qwen models. The network's attention is
// Inkling 2's (ops_inkling.cl ink_attn): a key's score is q . k / sqrt(128) + bias[distance] . r - sink, r 16 values a
// query, beside a key of score 0 that has no value; the sum times a gate's sigmoid.
//
// The cache of a layer visit, [8 heads][cap / 16 blocks] of 16 positions, a ring: K 32 words of 4 dims for the 16 keys
// (the systolic layout), V so too with the roles turned: for every 16 dims 4 words of 4 keys, each word a byte block of
// the 16 dims (VAT), so both are read in whole blocks; behind each, a scale a (head, position). Half of f16's memory.
//
// A sub-group takes one head's 8 consecutive rows over 32 keys at a time. The bias: with the table's distances stored
// backwards, the products of 8 rows' r with 16 distances are one DPAS; each row needs them one distance further along
// than the row before, which is a shuffle.
#define HD 128
#define BLKW 512      // words of a block, of K or of V
#define KBLK (KB * 64)  // (words of 16 keys in KB bits, of 16 values in VB)
#define VBLK (VB * 64)
#define PADX 48       // the bias table's zeros on either side
// (V's byte of dim l, position u in a block)
#define VAT(l, u) (((l) / 16 * 4 + (u) % 16 / 4) * 64 + (l) % 16 * 4 + (u) % 4)
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable

// ---- KB (8, 6 or 4), VB (8 or 4): keys, values in fewer bits (for the visits whose keys grow with the context). A
// head's 128 values, their signs flipped by a fixed pattern, go through a Hadamard transform, after which they are
// close to normal whatever they were: 2^KB even levels (n - (2^KB - 1) / 2) KSTEP of the row's RMS. Queries and outputs
// turn with them, once a row, so the attention runs as before in the turned space. The codes lie as the matrix units
// take them (dpas.u4, dpas.u2: exact products with packed 4- and 2-bit operands, which OpenCL C has no function for),
//   so nothing is unpacked: K, a block of 16 keys: 16 words of 8 dims, the codes' upper 4 bits, then with 6 bits 8
//   words of 16 dims, their lower 2 V, a step of 64 keys: for every 16 dims 8 words of 8 keys; a word is written by
//   whoever writes its 8 keys (nt_kv4)
// (Fermion-KV, whose steps these follow, also takes each block of tokens' channel means and deviations out first: half
// the error, for a transform a block; docs/neutrino2.md)
#ifndef KB
#define KB 8
#endif
#ifndef VB
#define VB 8
#endif
#define KSTEP (KB == 4 ? 0.3352f : 0.1041f)  // (the best for 16 and 64 even levels and a normal distribution)
#define VSTEP 0.3352f
#ifndef VUNIT
// (what a step stands for: the codes' product with the values is theirs with themselves)
#define VUNIT (VSTEP * 1.0117f)
#endif
#define KV4_NEG(d, h) (((uint)((d) * 2654435761u + (h) * 40503u) >> 13) & 1u)
// dst += the products of R rows A of 32 int8 (AT s8) or uint8 (u8) with 16 columns B of 32 codes P (u4: 4 registers,
// u2: 2)
#define NT_DPU__(P, AT, R, NB, NA, dst, B, A) \
  __asm__("{\n.decl BU v_type=G type=ud num_elts=" #NB " alias=<%1,0>\n.decl AU v_type=G type=ud num_elts=" #NA \
      " alias=<%2,0>\n" \
          "dpas." #P "." #AT ".8." #R " (M1_NM, 16) %0.0 %0.0 BU.0 AU(0,0)\n}\n" \
          : "+rw"(dst) \
          : "rw"(B), "rw"(A))
#define NT_DPU_(P, AT, R, NB, NA, dst, B, A) NT_DPU__(P, AT, R, NB, NA, dst, B, A)
// 128 values of a sub-group, 16 a register: the transform over sqrt(128)
inline void had128(float* v) {
  const int lane = get_sub_group_local_id();
#pragma unroll
  for (int s = 1; s < 16; s <<= 1)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = intel_sub_group_shuffle_xor(v[i], s);
      v[i] = (lane & s) ? o - v[i] : v[i] + o;
    }
#pragma unroll
  for (int s = 1; s < 8; s <<= 1)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if ((i & s) == 0) {
        const float a = v[i], b = v[i + s];
        v[i] = a + b, v[i + s] = a - b;
      }
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= 0.08838834764831845f;
}
// ---- K and V rows into the cache: normed (K scaled down to a length of at most thr, V an RMS norm, as ink_rows_kv),
// then int8 with a scale each. x: K's rows, then V's: [2][T][KG] in two buffers. grid (128 * 2 * HKV, T), local (128,
// 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_kv8(__global const float* k0, __global const float* v0, __global uchar* kc, __global uchar* vc,
    int HKV,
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
  if (isv) vc[blk * (BLKW * 4) + VAT(l, u)] = q;
  else kc[blk * (BLKW * 4) + (l / 4 * 16 + u % 16) * 4 + l % 4] = q;
  if (l == 0) ((__global float*)((isv ? vc : kc) + (size_t)HKV * cap * HD))[(size_t)h * cap + u] = mx * f / 127.0f;
}

#if KB < 8 || VB < 8
// ---- The same with fewer bits. A sub-group writes one row of one head's K, or 8 positions of one head's V: the ones
// that share its words (what they hold of positions that are not written now stays). The V's scale is left out, its
// norm makes it
// 1. grid 16 * HKV * (T + the eights of positions), local 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_kv4(__global const float* k0, __global const float* v0, __global uchar* kc, __global uchar* vc,
    int HKV,
                     int cap, int pos0, float thr, float eps, int T) {
  __local uchar code[128];
  const int g = get_group_id(0), lane = get_sub_group_local_id(), h = g % HKV;
  float v[8];
  if (g < HKV * T) {
    const int t = g / HKV, u = (pos0 + t) % cap;
    const float8 x = as_float8(intel_sub_group_block_read8((__global const uint*)k0 + ((size_t)t * HKV + h) * HD));
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = ((const float*)&x)[i], ss += v[i] * v[i];
    ss = sub_group_reduce_add(ss);
    const float f = clamp(thr / (sqrt(ss) + 1e-6f), 0.0f, 1.0f);
    __global uint* d = (__global uint*)kc + ((size_t)h * (cap / 16) + u / 16) * KBLK + u % 16;
#if KB == 8
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmax(mx, fabs(v[i]));
    mx = sub_group_reduce_max(mx);
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f, sc = mx * f / 127.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) code[i * 16 + lane] = as_uchar(convert_char_sat_rte(v[i] * inv));
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = KV4_NEG(i * 16 + lane, h) ? -v[i] : v[i];
    had128(v);
#if KB == 4
    const float inv = 1.0f / (sqrt(ss * (1.0f / 128.0f)) * KSTEP + 1e-30f);
#else  // (64 levels up to the largest value: no clipping)
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmax(mx, fabs(v[i]));
    const float inv = 31.99f / (sub_group_reduce_max(mx) + 1e-30f);
#endif
    float vn = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float n = clamp(floor(v[i] * inv) + (1 << (KB - 1)), 0.0f, (1 << KB) - 1.0f);
      code[i * 16 + lane] = (uchar)n, vn += v[i] * (2.0f * n - ((1 << KB) - 1.0f));
    }
    // (the scale that keeps the key's product with itself, so a query like it scores what it should: the one with the
    //  least error makes every score smaller, by 1.2 % with 4 bits, beside the bias and the sink's, which are not)
    const float sc = f * ss / (sub_group_reduce_add(vn) + 1e-30f);
#endif
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#if KB == 8
#pragma unroll
    for (int i = 0; i < 2; ++i) d[(i * 16 + lane) * 16] = as_uint(vload4(i * 16 + lane, code));
#else
    {
      const uchar8 c = vload8(lane, code) >> (uchar)(KB - 4);
      const uchar4 b = c.even | (c.odd << (uchar)4);
      d[lane * 16] = as_uint(b);
    }
#if KB == 6
    if (lane < 8) {
      const uchar16 c = vload16(lane, code) & (uchar)3;
      const uchar4 b = c.s048c | (c.s159d << (uchar)2) | (c.s26ae << (uchar)4) | (c.s37bf << (uchar)6);
      d[(16 + lane) * 16] = as_uint(b);
    }
#endif
#endif
    if (lane == 0) ((__global float*)(kc + (size_t)HKV * cap * (KB * 16)))[(size_t)h * cap + u] = sc;
  } else {
    // (the first of the 8, its row and place in the ring)
    const int u0 = (pos0 / 8 + g / HKV - T) * 8, t0 = u0 - pos0, u = u0 % cap;
    uint w[8], keep = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = 0;
    __attribute__((opencl_unroll_hint(1))) for (int r = 0; r < 8; ++r) {
      if (t0 + r < 0 || t0 + r >= T) {
        keep |= 15u << (4 * r);
        continue;
      }
      const float8 x = as_float8(intel_sub_group_block_read8((__global const uint*)v0 + ((size_t)(t0 + r) * HKV + h)
          * HD));
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = ((const float*)&x)[i], ss += v[i] * v[i], v[i] = KV4_NEG(i * 16 + lane, h)
          ? -v[i] : v[i];
      had128(v);
      const float inv = 1.0f / (sqrt(sub_group_reduce_add(ss) * (1.0f / 128.0f)) * VSTEP + 1e-30f);
#pragma unroll
      for (int i = 0; i < 8; ++i) w[i] |= (uint)clamp(floor(v[i] * inv) + 8.0f, 0.0f, 15.0f) << (4 * r);
    }
    __global uint* d = (__global uint*)vc + ((size_t)h * (cap / 64) + u / 64) * 1024 + u % 64 / 8 * 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (keep) w[i] |= intel_sub_group_block_read(d + i * 128) & keep;
      intel_sub_group_block_write(d + i * 128, w[i]);
    }
  }
}
#endif

// ---- NRW rows a sub-group, 1, 2, 4 or 8 (a systolic product's): FV, IV, SV, UV a value for each. A row's result is
// the same in every form, the order of its sums too
#ifndef NRW
#define NRW 8
#endif
#if NRW == 1
#define NAU 8  // (words of the rows of a product)
typedef float FV;
typedef int IV;
typedef short SV;
typedef ushort UV;
#define CVF(x) convert_float(x)
#else
#if NRW == 2
#define NAU 16
#elif NRW == 4
#define NAU 32
#else
#define NAU 64
#endif
#define NRV_(t, n) t##n
#define NRV(t, n) NRV_(t, n)
#define FV NRV(float, NRW)
#define IV NRV(int, NRW)
#define SV NRV(short, NRW)
#define UV NRV(ushort, NRW)
#define CVF(x) NRV(convert_float, NRW)(x)
#endif
#define EL(t, x, r) (((t*)&(x))[r])
// A value for each row in one register: row r's in lane r * 16 / NRW (and the lanes after it), RL reads it
#define RL(x, r) intel_sub_group_shuffle(x, (r) * (16 / NRW))
// so the rows' largest over the sub-group, by halves (tile.h.cl's TILE_RED8_DEF without its last step)
inline float nt_rmaxt(FV v) {
  const uint l = get_sub_group_local_id();
  const bool b3 = (l & 8) != 0, b2 = (l & 4) != 0, b1 = (l & 2) != 0;
#define NT_HALF(b, x, y, n) fmax((b) ? (y) : (x), intel_sub_group_shuffle_xor((b) ? (x) : (y), n))
#if NRW == 8
  const float c0 = NT_HALF(b3, v.s0, v.s4, 8), c1 = NT_HALF(b3, v.s1, v.s5, 8), c2 = NT_HALF(b3, v.s2, v.s6, 8), c3 =
      NT_HALF(b3, v.s3, v.s7, 8);
  const float d0 = NT_HALF(b2, c0, c2, 4), d1 = NT_HALF(b2, c1, c3, 4);
  float e = NT_HALF(b1, d0, d1, 2);
#elif NRW == 4
  const float c0 = NT_HALF(b3, v.s0, v.s2, 8), c1 = NT_HALF(b3, v.s1, v.s3, 8);
  float e = NT_HALF(b2, c0, c1, 4);
  e = fmax(e, intel_sub_group_shuffle_xor(e, 2));
#elif NRW == 2
  float e = NT_HALF(b3, v.s0, v.s1, 8);
  e = fmax(e, intel_sub_group_shuffle_xor(e, 4));
  e = fmax(e, intel_sub_group_shuffle_xor(e, 2));
#else
  return sub_group_reduce_max(v);
#endif
#if NRW > 1
  return fmax(e, intel_sub_group_shuffle_xor(e, 1));
#endif
}
// Weights 0.5 .. 255.5 of 32 keys as a row of the systolic A operand: 32 bytes, those of a's lanes, then b's
inline ushort nt_bytes(float a, float b) {
  ushort d;
  const uint x = convert_uint(a), y = convert_uint(b);
  __asm__("{\n.decl PD v_type=G type=ub num_elts=32 alias=<%0,0>\n.decl PX v_type=G type=ub num_elts=64 alias=<%1,0>\n"
          ".decl PY v_type=G type=ub num_elts=64 alias=<%2,0>\n"
          "mov (M1_NM, 16) PD(0,0)<1> PX(0,0)<4;1,0>\nmov (M1_NM, 16) PD(0,16)<1> PY(0,0)<4;1,0>\n}\n"
          : "=rw"(d) : "rw"(x), "rw"(y));
  return d;
}
// (a sum that rounds: one order for every form)
inline float nt_sum16(float e) {
  e += intel_sub_group_shuffle_xor(e, 8), e += intel_sub_group_shuffle_xor(e, 4);
  e += intel_sub_group_shuffle_xor(e, 2);
  return e + intel_sub_group_shuffle_xor(e, 1);
}

// the rows' bias at the 16 columns from `at` on of the table
#define TSTR (ext + 2 * PADX)
inline FV tile_bias(SV r, __global const uint* table, int at, int ext) {
  int b[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) b[p] = as_int(intel_sub_group_block_read(table + p * TSTR + at));
  return tile_f16_r8(r, (int8)(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]), (FV)0.0f);
}
// row r of the 16 columns that start r before cur's: prev's last r, then cur's
inline FV nt_shifted(FV prev, FV cur) {
#pragma unroll
  for (uint r = 1; r < NRW; ++r) EL(float, cur, r) = intel_sub_group_shuffle_up(EL(float, prev, r), EL(float, cur, r),
      r);
  return cur;
}
#define SHIFTED(prev, cur) nt_shifted(prev, cur)

// ---- The attention. T rows from position pos0 on; win: 0 or the sliding window; table: the bias, [8 pairs of terms]
// [ext + 2 PADX] pairs of halves, distance d at PADX + ext - 1 - d.
// CHUNKED (one token and passes of up to 8 rows): the keys cut into chunks of ck (a multiple of 64) at fixed positions,
// chunk c0 + the group's; part [(row, head)][nch] {largest score, sum, 128 values} for nt_oin or ink_attn_merge, which
// add the sink. grid (HPG * 16 * nch, HKV), local (HPG * 16, 1).
// Otherwise the whole range of keys and the finished output, out [row][H][128]: NT groups of 8 rows of a head beside
// each other in a work-group. grid (ceil(T / (8 NT)) * NT * HPG * 16, HKV), local (NT * HPG * 16, 1)
// (The prompt form fetches the next step's keys and values into L1 ahead. The form in chunks does not: no gain)
#ifndef NT
#define NT 1
#endif
#define HPG 3
#ifndef SST
#define SST H
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_attn(__global const float* q, __global const float* rq, __global const float* sink,
    __global const float* gate,
                      __global const uint* kq, __global const uint* vq, __global const uint* table, int ext, int H,
                          int HKV,
                      int pos0, int win, int cap, int T, int ck, int c0, int nch, __global float* out
#ifdef ROWNORM  // (q and r as the products left them: scaled, cut to a length, both times tau in a global layer, here)
                      , __global const float* qsc, __global const float* rsc, float qthr, float rthr, float log_alpha,
                          float log_floor
#endif
                      ) {
  __local uchar qb[NT * HPG][8 * HD];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), kvh = get_group_id(1), h = kvh * HPG + sg % HPG;
#ifdef CHUNKED
  const int m0 = 0, chunk = get_group_id(0);
#else
  const int m0 = (((int)get_num_groups(0) - 1 - (int)get_group_id(0)) * NT + sg / HPG) * 8;  // (the most keys first)
  if (m0 >= T) return;
#endif
  const int nrow = min(NRW, T - m0), pfirst = pos0 + m0, plast = pfirst + nrow - 1, nbc = cap / 16;
  const size_t blk0 = (size_t)kvh * nbc;
  __global const float* ksc = (__global const float*)(kq + (size_t)HKV * nbc * KBLK);
  __global const float* vsc = (__global const float*)(vq + (size_t)HKV * nbc * VBLK);

  // the rows: q as int8 (the scores' A operand), its scale in the log2 domain; r as halves; the sink
  SV qa[4], ra;
  float qs_[8], sk_[8];
  int ps_[8];
  {
    short r_[8];
#pragma unroll
    for (int r = 0; r < NRW; ++r) {
      const size_t th = (size_t)(m0 + min(r, nrow - 1)) * H + h;
      const uint8 v0 = intel_sub_group_block_read8((__global const uint*)(q + th * HD));
      float v[8] = {as_float(v0.s0), as_float(v0.s1), as_float(v0.s2), as_float(v0.s3), as_float(v0.s4),
          as_float(v0.s5), as_float(v0.s6), as_float(v0.s7)};
      float a = 0.0f, rv = rq[th * 16 + lane];
#ifdef ROWNORM
      {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= qsc[h * HD + i * 16 + lane], ss += v[i] * v[i];
        rv *= rsc[h * 16 + lane];
        const float tau = win > 0 ? 1.0f : 1.0f + log_alpha * log(fmax(1.0f, (float)(pfirst + r + 1) / log_floor));
        const float fq = clamp(qthr / (sqrt(sub_group_reduce_add(ss)) + 1e-6f), 0.0f, 1.0f) * tau;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= fq;
        rv *= clamp(rthr / (sqrt(sub_group_reduce_add(rv * rv)) + 1e-6f), 0.0f, 1.0f) * tau;
      }
#endif
#if KB < 8  // (the query turned as the keys are)
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = KV4_NEG(i * 16 + lane, kvh) ? -v[i] : v[i];
      had128(v);
#endif
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmax(a, fabs(v[i]));
      a = sub_group_reduce_max(a);
      const float inv = a > 0.0f ? 127.0f / a : 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) qb[sg][r * HD + i * 16 + lane] = as_uchar(convert_char_sat_rte(v[i] * inv));
#if KB < 8
      a *= 2.0f;
#endif
      qs_[r] = a / 127.0f * (M_LOG2E_F * 0.08838834764831845f);  // (1 / sqrt(128))
      sk_[r] = sink[(size_t)(m0 + min(r, nrow - 1)) * SST + h] * M_LOG2E_F;  // (SST: its rows' stride)
      r_[r] = as_short(convert_half(rv * M_LOG2E_F));
      ps_[r] = r < nrow ? pfirst + r : -1;
    }
#pragma unroll
    for (int r = 0; r < NRW; ++r) EL(short, ra, r) = r_[r];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int r = 0; r < NRW; ++r) EL(short, qa[kb], r) =
          as_short(intel_sub_group_block_read_us((__local const ushort*)(qb[sg] + r * HD + kb * 32)));
    }
  }
// (a key's codes n stand for 2 n - (2^KB - 1): half that times each row's sum of q comes off the products with n)
#if KB < 8
  IV qoff;
  {
#pragma unroll
    for (int r = 0; r < NRW; ++r) {
      int s_ = 0;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const ushort w_ = as_ushort(((short*)&qa[kb])[r]);
        s_ += (int)as_char((uchar)(w_ & 0xFF)) + (int)as_char((uchar)(w_ >> 8));
      }
      EL(int, qoff, r) = -((((1 << KB) - 1) * sub_group_reduce_add(s_) + 1) >> 1);
    }
  }
#endif
  FV qsv, skv;
  IV posv;
#pragma unroll
  for (int r = 0; r < NRW; ++r) EL(float, qsv, r) = qs_[r], EL(float, skv, r) = sk_[r], EL(int, posv, r) = ps_[r];
  const IV lov = win > 0 ? posv - win + 1 : (IV)0;

  // (what a step does to a row as a whole, its largest score, scales, factors, is one value a lane, RL(x, r) the row's:
  //  one instruction for all rows, and no fused product left to the compiler: the forms for 1 - 8 rows would round
  //  differently)
  FV o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = (FV)0.0f;
#ifdef CHUNKED
  const int klo = max(win > 0 ? max(0, pfirst - win + 1) : 0, (c0 + chunk) * ck), khi = min(plast, (c0 + chunk + 1) * ck
      - 1);
  float mx = -INFINITY;
  FV lp = (FV)0.0f;
#else
  const int klo = win > 0 ? max(0, pfirst - win + 1) : 0, khi = plast;
  float mx = 0.0f;
  FV lp = (FV)(lane == 0 ? 1.0f : 0.0f);  // (the sink: a key of score 0 without a value)
#endif
#if VB < 8
  FV cp = (FV)0.0f;  // (the weights' sums in the values' units, for the codes' offset)
#endif
  FV bprev = (FV)0.0f;  // (the bias of the 16 distances before the block's, for the rows' shuffles)
  bool fresh = true;
  int ring = klo / 64 * 4 % nbc;  // (the step's first block in the ring; its length is a multiple of 64 positions)
  // (none when the range is empty: klo > khi may still share a step, masked)
  for (int s = klo / 64; s <= khi / 64; ++s, ring = ring + 4 == nbc ? 0 : ring + 4) {
    const int k0 = 64 * s;
    const size_t o0 = blk0 + ring;
    __global const uint* kp = kq + o0 * KBLK;
    __global const uint* vp = vq + o0 * VBLK;
#ifndef CHUNKED
    if (s < khi / 64) {  // (the next step's blocks into L1, 512 bytes a piece, shared out over the work-group)
      const int na = ring + 4;
      const size_t n0 = blk0 + (na >= nbc ? na - nbc : na);
#pragma unroll
      for (int p = sg; p < (KBLK + VBLK) / 32; p += NT * HPG) intel_sub_group_block_prefetch_ui8((p < KBLK / 32 ? kq
          + n0 * KBLK : vq + n0 * VBLK - 4 * KBLK) + p * 128);
    }
#endif
    // the scores
    FV sc[4];
    const float4 ks = as_float4(intel_sub_group_block_read4((__global const uint*)(ksc + o0 * 16)));
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#if KB < 8
      IV a = (IV)0;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint4 w = intel_sub_group_block_read4(kp + b * KBLK + kb * 64);
        NT_DPU_(u4, s8, NRW, 64, NAU, a, w, qa[kb]);
      }
#if KB == 6
      IV al = (IV)0;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const uint2 w = intel_sub_group_block_read2(kp + b * KBLK + 256 + kb * 32);
        NT_DPU_(u2, s8, NRW, 32, NAU, al, w, qa[kb]);
      }
      a = (a << 2) + al;
#endif
      a += qoff;
#else
      IV a = (IV)0;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) a = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kp + b * KBLK + kb
          * 128)), a);
#endif
      sc[b] = fma(CVF(a) * ((float*)&ks)[b], qsv, -skv);
    }
    // the bias: row r's distance to key k0 + l is pfirst + r - k0 - l, the table's column x - r + l
#pragma unroll
    for (int b = 0; b < 4; b += 2) {
      const int x = PADX + ext - 1 - (pfirst - k0) + 16 * b;
      // (some key of these 32 within ext of the first row; the others read the table's zeros)
      if (x + 31 >= PADX && k0 + 16 * b <= khi) {
#define BIAS(at) tile_bias(ra, table, at, ext)
        if (fresh) bprev = BIAS(x - 16);
        fresh = false;
        const FV b0 = BIAS(x), b1 = BIAS(x + 16);
        sc[b] += SHIFTED(bprev, b0), sc[b + 1] += SHIFTED(b0, b1);
        bprev = b1;
      }
    }
    // (the causal edge, the window's: a mask a row. A chunk's own ends are steps')
    if (k0 + 63 > pfirst || (win > 0 && k0 <= plast - win)) {
      const IV hi = min(posv, (IV)khi), lo = max(lov, (IV)klo);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const IV key = (IV)(k0 + 16 * b + lane);
        sc[b] = select((FV)(-INFINITY), sc[b], key <= hi && key >= lo);
      }
    }
    // the online softmax's step: where a row's largest score so far grows, all it has goes down with it
    const float tm = nt_rmaxt(fmax(fmax(sc[0], sc[1]), fmax(sc[2], sc[3]))), mn = fmax(mx, tm);
    if (sub_group_any(tm > mx)) {
      const float corr = tm > mx ? native_exp2(mx - mn) : 1.0f;
#pragma unroll
      for (int r = 0; r < NRW; ++r) {
        const float cr = RL(corr, r);
        EL(float, lp, r) *= cr;
#if VB < 8
        EL(float, cp, r) *= cr;
#endif
#pragma unroll
        for (int i = 0; i < 8; ++i) EL(float, o[i], r) *= cr;
      }
      mx = mn;
    }
    // the weights (times V's scales, which are all the same in 4 bits: V is normed) in 0..255 of each row's own largest
    // (its keys alone: the same whatever rows are beside it)
    const float ms = isinf(mx) ? 0.0f : mx;
#pragma unroll
    for (int r = 0; r < NRW; ++r) {
      const float m = RL(ms, r);
#pragma unroll
      for (int b = 0; b < 4; ++b) EL(float, sc[b], r) = native_exp2(EL(float, sc[b], r) - m);
      const float p01 = EL(float, sc[0], r) + EL(float, sc[1], r), p23 = EL(float, sc[2], r) + EL(float, sc[3], r),
          p03 = p01 + p23;
      EL(float, lp, r) += p03;
    }
#if VB < 8
    const float pm = native_exp2(tm - ms);
#else
    const float4 vs = as_float4(intel_sub_group_block_read4((__global const uint*)(vsc + o0 * 16)));
#pragma unroll
    for (int b = 0; b < 4; ++b) sc[b] *= ((float*)&vs)[b];
    const float pm = nt_rmaxt(fmax(fmax(sc[0], sc[1]), fmax(sc[2], sc[3])));
#endif
    const float inv = pm > 0.0f ? 255.0f * native_recip(pm) : 0.0f, ps = pm * (1.0f / 255.0f);
    UV pa[2];
#pragma unroll
    for (int r = 0; r < NRW; ++r) {
      const float f = RL(inv, r);
#pragma unroll
      for (int b = 0; b < 2; ++b)
        EL(ushort, pa[b], r) = nt_bytes(fma(EL(float, sc[2 * b], r), f, 0.5f), fma(EL(float, sc[2 * b + 1], r), f,
            0.5f));
    }
    FV psv;
#pragma unroll
    for (int r = 0; r < NRW; ++r) EL(float, psv, r) = RL(ps, r);
#if VB < 8
    cp = fma(CVF(tile_u8_r8(pa[1], (int8)0x01010101, tile_u8_r8(pa[0], (int8)0x01010101, (IV)0))), psv, cp);
#endif
#if VB < 8
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint8 x = intel_sub_group_block_read8(vp + i * 128);
      const uint4 w = x.lo, u = x.hi;
      IV a = (IV)0;
      NT_DPU_(u4, u8, NRW, 64, NAU, a, w, pa[0]);
      NT_DPU_(u4, u8, NRW, 64, NAU, a, u, pa[1]);
      o[i] = fma(CVF(a), psv, o[i]);
    }
#else
#pragma unroll
    for (int i = 0; i < VBLK / 64; i += 2) {
      const uint8 x0 = intel_sub_group_block_read8(vp + i * 64), x1 = intel_sub_group_block_read8(vp + VBLK + i * 64);
      const uint8 x2 = intel_sub_group_block_read8(vp + 2 * VBLK + i * 64), x3 = intel_sub_group_block_read8(vp + 3
          * VBLK + i * 64);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint8 w = j ? (uint8)(x0.hi, x1.hi) : (uint8)(x0.lo, x1.lo), u = j ? (uint8)(x2.hi, x3.hi)
            : (uint8)(x2.lo, x3.lo);
        o[i + j] = fma(CVF(tile_u8_r8(pa[1], as_int8(u), tile_u8_r8(pa[0], as_int8(w), (IV)0))), psv, o[i + j]);
      }
    }
#endif
  }
  FV sum, mxv;
#pragma unroll
  for (int r = 0; r < NRW; ++r) EL(float, sum, r) = nt_sum16(EL(float, lp, r)), EL(float, mxv, r) = RL(mx, r);
#if VB < 8  // (the codes' offset off; the outputs turned back: the transform is its own inverse, then the signs)
#pragma unroll
  for (int r = 0; r < NRW; ++r)
    if (r < nrow) {
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = fma(EL(float, o[i], r), 2.0f, -15.0f * EL(float, cp, r)) * (0.5f * VUNIT);
      had128(v);
#pragma unroll
      for (int i = 0; i < 8; ++i) EL(float, o[i], r) = KV4_NEG(i * 16 + lane, kvh) ? -v[i] : v[i];
    }
#endif
#pragma unroll
  for (int r = 0; r < NRW; ++r)
    if (r < nrow) {
#ifdef CHUNKED
      __global float* d = out + (((size_t)r * H + h) * nch + chunk) * (HD + 2);
      const float m = EL(float, mxv, r);
      if (lane == 0) d[0] = isinf(m) ? 0.0f : m * M_LN2_F, d[1] = isinf(m) ? 0.0f : EL(float, sum, r);
#pragma unroll
      for (int i = 0; i < 8; ++i) d[2 + 16 * i + lane] = EL(float, o[i], r);
#else
      const size_t at = ((size_t)(m0 + r) * H + h) * HD + lane;
#pragma unroll
      for (int i = 0; i < 8; ++i) out[at + 16 * i] = EL(float, o[i], r) / EL(float, sum, r) * (1.0f / (1.0f
          + exp(-gate[at + 16 * i])));
#endif
    }
}

// (tanh from one exp: absolute error ~1e-7, where the built-in one keeps a relative one near 0 at ten times the cost)
#define TANH4(x) (1.0f - 2.0f / (native_exp(2.0f * (x)) + 1.0f))

// ---- Two small float products of a prompt chunk on the matrix units, 8 rows a sub-group.
#define RD8F(d, p)                                                                                                  \
  {                                                                                                                 \
    const uint8 t_ = intel_sub_group_block_read8((__global const uint*)(p));                                        \
    (d)[0] = as_float(t_.s0), (d)[1] = as_float(t_.s1), (d)[2] = as_float(t_.s2), (d)[3] = as_float(t_.s3);          \
    (d)[4] = as_float(t_.s4), (d)[5] = as_float(t_.s5), (d)[6] = as_float(t_.s6), (d)[7] = as_float(t_.s7);          \
  }
// The router: x [row][E] times w [E][128 experts] halves, out [row][128]. 256 registers. grid (ceil(T / 8) * 16), local
// 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_router(__global const float* x, __global const ushort* w, __global float* out, int E, int T) {
  const int t0 = get_group_id(0) * 8, n = min(8, T - t0);
  float8 acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = (float8)0.0f;
  for (int c0 = 0; c0 < E; c0 += 128) {
    float v[8][8];  // ([row][16 columns])
#pragma unroll
    for (int r = 0; r < 8; ++r) RD8F(v[r], x + (size_t)(t0 + min(r, n - 1)) * E + c0)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const short8 a = (short8)(as_short(convert_half(v[0][i])), as_short(convert_half(v[1][i])),
          as_short(convert_half(v[2][i])),
                                as_short(convert_half(v[3][i])), as_short(convert_half(v[4][i])),
                                    as_short(convert_half(v[5][i])),
                                as_short(convert_half(v[6][i])), as_short(convert_half(v[7][i])));
      int b[8][8];  // ([experts' tile][pair of columns])
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const ushort8 lo = intel_sub_group_block_read_us8(w + (size_t)(c0 + i * 16 + 2 * p) * 128);
        const ushort8 hi = intel_sub_group_block_read_us8(w + (size_t)(c0 + i * 16 + 2 * p + 1) * 128);
        b[0][p] = as_int((ushort2)(lo.s0, hi.s0)), b[1][p] = as_int((ushort2)(lo.s1, hi.s1));
        b[2][p] = as_int((ushort2)(lo.s2, hi.s2)), b[3][p] = as_int((ushort2)(lo.s3, hi.s3));
        b[4][p] = as_int((ushort2)(lo.s4, hi.s4)), b[5][p] = as_int((ushort2)(lo.s5, hi.s5));
        b[6][p] = as_int((ushort2)(lo.s6, hi.s6)), b[7][p] = as_int((ushort2)(lo.s7, hi.s7));
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        acc[e] = tile_f16_r8(a, (int8)(b[e][0], b[e][1], b[e][2], b[e][3], b[e][4], b[e][5], b[e][6], b[e][7]), acc[e]);
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
    if (r < n)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        intel_sub_group_block_write((__global uint*)out + (size_t)(t0 + r) * 128 + e * 16,
            as_uint(((float*)&acc[e])[r]));
}
#ifdef HST  // (the chunk's states as halves, neutrino.cl)
#define ST ushort
#define RS4(p) convert_float4(as_half4(intel_sub_group_block_read_us4(p)))
#define WS4(p, v) intel_sub_group_block_write_us4(p, as_ushort4(convert_half4(v)))
#else
#define ST uint
#define RS4(p) as_float4(intel_sub_group_block_read4(p))
#define WS4(p, v) intel_sub_group_block_write4(p, as_uint4(v))
#endif
// A controller's last step (y may be x): y = x + tanh(gain lo) m - tanh(forget lo) x, lo [row][64], m [row][mst] from
// moff on. gf: its gain and forget, int8, nt_load_small's pieces: a piece for each 64 outputs and side, [16 words of 4
// terms][64 outputs], then their scales; the pieces of 64 outputs j at gf + (4 j + 2 or 3) * 1088. grid (36 * 16,
// ceil(T / 8)), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_ctrl(__global const ST* x, __global ST* y, __global const ST* m, __global const float* lo,
    __global const uint* gf, int E,
                      int moff, int mst, int T) {
  const int j = get_group_id(0), t0 = get_group_id(1) * 8, n = min(8, T - t0), lane = get_sub_group_local_id();
  __local uchar qb[8][64];
  float ls[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float4 v = as_float4(intel_sub_group_block_read4((__global const uint*)(lo + (size_t)(t0 + min(r, n - 1))
        * 64)));
    const float a = sub_group_reduce_max(fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3)))), inv =
        a > 0.0f ? 127.0f / a : 0.0f;
    ls[r] = a / 127.0f;
    qb[r][lane] = as_uchar(convert_char_sat_rte(v.s0 * inv)), qb[r][16 + lane] = as_uchar(convert_char_sat_rte(v.s1
        * inv));
    qb[r][32 + lane] = as_uchar(convert_char_sat_rte(v.s2 * inv)), qb[r][48 + lane] = as_uchar(convert_char_sat_rte(v.s3
        * inv));
  }
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#define CR(r, h) as_short(intel_sub_group_block_read_us((__local const ushort*)(qb[r] + (h) * 32)))
  const short8 a0 = (short8)(CR(0, 0), CR(1, 0), CR(2, 0), CR(3, 0), CR(4, 0), CR(5, 0), CR(6, 0), CR(7, 0));
  const short8 a1 = (short8)(CR(0, 1), CR(1, 1), CR(2, 1), CR(3, 1), CR(4, 1), CR(5, 1), CR(6, 1), CR(7, 1));
  int8 acc[2][4];
  float4 sc[2];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    __global const uint* p = gf + (size_t)(4 * j + 2 + s) * 1088;
    int b[4][16];  // ([16 outputs][word])
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      const uint4 v = intel_sub_group_block_read4(p + u * 64);
      b[0][u] = as_int(v.s0), b[1][u] = as_int(v.s1), b[2][u] = as_int(v.s2), b[3][u] = as_int(v.s3);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc[s][e] = tile_i8_r8(a0, (int8)(b[e][0], b[e][1], b[e][2], b[e][3], b[e][4], b[e][5], b[e][6], b[e][7]),
          (int8)0);
      acc[s][e] = tile_i8_r8(a1, (int8)(b[e][8], b[e][9], b[e][10], b[e][11], b[e][12], b[e][13], b[e][14], b[e][15]),
          acc[s][e]);
    }
    sc[s] = as_float4(intel_sub_group_block_read4(p + 1024));
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
    if (r < n) {
      const size_t at = (size_t)(t0 + r) * E + j * 64;
      const float4 xv = RS4(x + at), mv = RS4(m + moff + (size_t)(t0 + r) * mst + j * 64);
      const float4 g = convert_float4((int4)(((int*)&acc[0][0])[r], ((int*)&acc[0][1])[r], ((int*)&acc[0][2])[r],
          ((int*)&acc[0][3])[r])) * sc[0] * ls[r];
      const float4 f = convert_float4((int4)(((int*)&acc[1][0])[r], ((int*)&acc[1][1])[r], ((int*)&acc[1][2])[r],
          ((int*)&acc[1][3])[r])) * sc[1] * ls[r];
      WS4(y + at, xv - TANH4(f) * xv + TANH4(g) * mv);
    }
}

#ifdef ATTNP
// ---- The attention of a prompt chunk, nt_attn's prompt form written for the matrix units: 8 rows of a head a
// sub-group over steps of 64 keys, two at a time (a lone last one beside a masked one). What it does differently:
//  - 6-bit keys: their low 2 bits times q / 4, so all products of a score are one chain (the rounding of q / 4 adds ~3
//    % to q's own)
//  - scores as halves against the row's largest so far, 32 keys a register: half the registers, so keys are asked for
//    two blocks ahead of their products (a thread that waits for each load left the units half idle)
//  - the exponential's argument takes the 255 of the weights' bytes; the byte is the low one of e + 1.5 2^10 (a half)
//  - the two steps' weights are relative to their common largest one, so their values' products add up before they
//    become floats
//  - no division for the ring, no jumps in the steps beyond the bias' reach
// (log2 of 244, the largest byte aimed at: rounded as a half it may come out a little larger, and 256 would be 0)
#define LTOP 7.93073733756289f
#define TOP 244.0f
#define MAGIC 12582912.0f
#define DP8 " (M1_NM, 16) "
#define PADR(A, \
    p) __asm__ \
    volatile("{\n.decl AQ v_type=G type=uq num_elts=1 alias=<%0,0>\nmov (M1_NM, 1) AQ(0,0)<1> %1(0,0)<0;1,0>\n}\n" :: \
    "rw"(A), "rw"((ulong)(p)));
#define PLD(v, A, \
    o) __asm__ \
    volatile("{\n.decl AQ v_type=G type=uq num_elts=1 alias=<%1,0>\nlsc_load.ugm (M1_NM, 1) %0:d64x64t flat[AQ+" o \
    "]:a64\n}\n" :: "rw"(v), "rw"(A));
#define PLDH(v, A, o, \
    o2) __asm__ \
    volatile("{\n.decl AQ v_type=G type=uq num_elts=1 alias=<%1,0>\n" \
             ".decl LH v_type=G type=ud num_elts=64 alias=<%0,256>\n" \
    "lsc_load.ugm (M1_NM, 1) %0:d64x32t flat[AQ+" o "]:a64\nlsc_load.ugm (M1_NM, 1) LH:d64x32t flat[AQ+" o2 \
        "]:a64\n}\n" :: "rw"(v), "rw"(A));
// a block's keys, and its scores a (8 rows x 16 keys)
#define Q4DS(a, b, c, \
    d) "{\n.decl Q0 v_type=G type=ud num_elts=64 alias=<" a ",0>\n.decl Q1 v_type=G type=ud num_elts=64 alias=<" b \
    ",0>\n" \
  ".decl Q2 v_type=G type=ud num_elts=64 alias=<" c ",0>\n.decl Q3 v_type=G type=ud num_elts=64 alias=<" d ",0>\n"
#if KB == 8
#define KREG(k) uint8 k##0, k##1, k##2, k##3;
#define KZERO(k) ZERO8(k##0) ZERO8(k##1) ZERO8(k##2) ZERO8(k##3)
#define KSET(k, l) k##0 = l##0, k##1 = l##1, k##2 = l##2, k##3 = l##3;
#define KL0(k, A) PLD(k##0, A, "0x0") PLD(k##1, A, "0x200") PLD(k##2, A, "0x400") PLD(k##3, A, "0x600")
#define KL1(k, A) PLD(k##0, A, "0x800") PLD(k##1, A, "0xA00") PLD(k##2, A, "0xC00") PLD(k##3, A, "0xE00")
#define KL2(k, A) PLD(k##0, A, "0x1000") PLD(k##1, A, "0x1200") PLD(k##2, A, "0x1400") PLD(k##3, A, "0x1600")
#define KL3(k, A) PLD(k##0, A, "0x1800") PLD(k##1, A, "0x1A00") PLD(k##2, A, "0x1C00") PLD(k##3, A, "0x1E00")
#define SCORE(a, k) int8 a; __asm__ volatile(Q4DS("%5", "%6", "%7", "%8")                                        \
      "dpas.s8.s8.8.8" DP8 "%0.0 %%null.0 %1.0 Q0(0,0)\ndpas.s8.s8.8.8" DP8 "%0.0 %0.0 %2.0 Q1(0,0)\n"            \
      "dpas.s8.s8.8.8" DP8 "%0.0 %0.0 %3.0 Q2(0,0)\ndpas.s8.s8.8.8" DP8 "%0.0 %0.0 %4.0 Q3(0,0)\n}\n"             \
      : "=rw"(a) : "rw"(k##0), "rw"(k##1), "rw"(k##2), "rw"(k##3), "rw"(qa[0]), "rw"(qa[1]), "rw"(qa[2]), "rw"(qa[3]));
#elif KB == 6
#define KREG(k) uint8 k##0, k##1, k##2;
#define KZERO(k) ZERO8(k##0) ZERO8(k##1) ZERO8(k##2)
#define KSET(k, l) k##0 = l##0, k##1 = l##1, k##2 = l##2;
#define KL0(k, A) PLD(k##0, A, "0x0") PLD(k##1, A, "0x200") PLD(k##2, A, "0x400")
#define KL1(k, A) PLD(k##0, A, "0x600") PLD(k##1, A, "0x800") PLD(k##2, A, "0xA00")
#define KL2(k, A) PLD(k##0, A, "0xC00") PLD(k##1, A, "0xE00") PLD(k##2, A, "0x1000")
#define KL3(k, A) PLD(k##0, A, "0x1200") PLD(k##1, A, "0x1400") PLD(k##2, A, "0x1600")
#define SCORE(a, k) int8 a;                                                                                     \
  __asm__ volatile(Q4DS("%4", "%5", "%6", "%7")                                                                 \
      ".decl K1 v_type=G type=ud num_elts=64 alias=<%1,256>\n.decl K3 v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
      "dpas.u4.s8.8.8" DP8 "%0.0 %%null.0 %1.0 Q0(0,0)\ndpas.u4.s8.8.8" DP8 "%0.0 %0.0 K1.0 Q1(0,0)\n"                \
      "dpas.u4.s8.8.8" DP8 "%0.0 %0.0 %2.0 Q2(0,0)\ndpas.u4.s8.8.8" DP8 "%0.0 %0.0 K3.0 Q3(0,0)\n}\n"             \
      : "=rw"(a) : "rw"(k##0), "rw"(k##1), "rw"(k##2), "rw"(qa[0]), "rw"(qa[1]), "rw"(qa[2]), "rw"(qa[3])); \
  __asm__ volatile(Q4DS("%2", "%3", "%4", "%5")                                                                 \
      ".decl L0 v_type=G type=ud num_elts=32 alias=<%1,0>\n.decl L1 v_type=G type=ud num_elts=32 alias=<%1,128>\n" \
      ".decl L2 v_type=G type=ud num_elts=32 alias=<%1,256>\n.decl L3 v_type=G type=ud num_elts=32 alias=<%1,384>\n" \
      "dpas.u2.s8.8.8" DP8 "%0.0 %0.0 L0.0 Q0(0,0)\ndpas.u2.s8.8.8" DP8 "%0.0 %0.0 L1.0 Q1(0,0)\n"                \
      "dpas.u2.s8.8.8" DP8 "%0.0 %0.0 L2.0 Q2(0,0)\ndpas.u2.s8.8.8" DP8 "%0.0 %0.0 L3.0 Q3(0,0)\n}\n"             \
      :: "rw"(a), "rw"(k##2), "rw"(q4[0]), "rw"(q4[1]), "rw"(q4[2]), "rw"(q4[3]));
#else
#error "ATTNP: KB 8 or 6"
#endif
// 16 dims' values of a step, V<i>; their products with the step's bytes p, q onto s (VDP0: the first)
#define VDP_(ty, s0, s, x, y, p, q, \
    ...) __asm__ \
    volatile("{\n.decl P0 v_type=G type=ud num_elts=64 alias=<%3,0>\n" \
             ".decl P1 v_type=G type=ud num_elts=64 alias=<%4,0>\n" \
    "dpas." ty ".u8.8.8" DP8 "%0.0 " s0 " %1.0 P0(0,0)\ndpas." ty ".u8.8.8" DP8 "%0.0 %0.0 " y " P1(0,0)\n}\n" \
        __VA_ARGS__, "rw"(p), "rw"(q));
#if VB == 8
#define VLO(v, A, a, b, c, d) PLDH(v##x, A, a, b) PLDH(v##y, A, c, d)
#define VL0(v, A) VLO(v, A, "0x0", "0x800", "0x1000", "0x1800")
#define VL1(v, A) VLO(v, A, "0x100", "0x900", "0x1100", "0x1900")
#define VL2(v, A) VLO(v, A, "0x200", "0xA00", "0x1200", "0x1A00")
#define VL3(v, A) VLO(v, A, "0x300", "0xB00", "0x1300", "0x1B00")
#define VL4(v, A) VLO(v, A, "0x400", "0xC00", "0x1400", "0x1C00")
#define VL5(v, A) VLO(v, A, "0x500", "0xD00", "0x1500", "0x1D00")
#define VL6(v, A) VLO(v, A, "0x600", "0xE00", "0x1600", "0x1E00")
#define VL7(v, A) VLO(v, A, "0x700", "0xF00", "0x1700", "0x1F00")
#define VDP0(s, v, p, q) VDP_("s8", "%%null.0", s, v, "%2.0", p, q, : "=rw"(s) : "rw"(v##x), "rw"(v##y))
#define VDP(s, v, p, q) VDP_("s8", "%0.0", s, v, "%2.0", p, q, :: "rw"(s), "rw"(v##x), "rw"(v##y))
#else
#define VLO(v, A, a) PLD(v##x, A, a)
#define VL0(v, A) VLO(v, A, "0x0")
#define VL1(v, A) VLO(v, A, "0x200")
#define VL2(v, A) VLO(v, A, "0x400")
#define VL3(v, A) VLO(v, A, "0x600")
#define VL4(v, A) VLO(v, A, "0x800")
#define VL5(v, A) VLO(v, A, "0xA00")
#define VL6(v, A) VLO(v, A, "0xC00")
#define VL7(v, A) VLO(v, A, "0xE00")
#define VX1 ".decl X1 v_type=G type=ud num_elts=64 alias=<%1,256>\n"
#define VDP0(s, v, p, \
    q) __asm__ \
    volatile("{\n.decl P0 v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
             ".decl P1 v_type=G type=ud num_elts=64 alias=<%3,0>\n" VX1 \
    "dpas.u4.u8.8.8" DP8 "%0.0 %%null.0 %1.0 P0(0,0)\ndpas.u4.u8.8.8" DP8 "%0.0 %0.0 X1.0 P1(0,0)\n}\n" : "=rw"(s) \
        : "rw"(v##x), "rw"(p), "rw"(q));
#define VDP(s, v, p, \
    q) __asm__ \
    volatile("{\n.decl P0 v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
             ".decl P1 v_type=G type=ud num_elts=64 alias=<%3,0>\n" VX1 \
    "dpas.u4.u8.8.8" DP8 "%0.0 %0.0 %1.0 P0(0,0)\ndpas.u4.u8.8.8" DP8 "%0.0 %0.0 X1.0 P1(0,0)\n}\n" :: "rw"(s), \
        "rw"(v##x), "rw"(p), "rw"(q));
#endif
// ---- Steps on whole groups of registers, each one block of code in its place: left to the compiler, it moves the
// arithmetic away from the products, and what waits for it needs more registers than there are
#define ZERO8(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// f: 8 rows' scores of 32 keys as halves, from two blocks' products a, b: a sa qsr + off (a value a row in every other
// lane)
// (KB 6: a + qof, the keys' codes' offset times the row's sum of q)
#if KB == 6
#define QOF(t) "add (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %7(0," t \
    ")<0;1,0>\nadd (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %7(0," t ")<0;1,0>\n"
#else
#define QOF(t) ""
#endif
#define FSC(f, a, b, sa, \
    sb) __asm__ \
    volatile("{\n.decl IA v_type=G type=d num_elts=128 alias=<%1,0>\n" \
             ".decl IB v_type=G type=d num_elts=128 alias=<%2,0>\n" \
      ".decl TA v_type=G type=f num_elts=32 align=GRF\n.decl HD v_type=G type=hf num_elts=256 alias=<%0,0>\n"     \
      "mov (M1_NM, 16) TA(0,0)<1> IA(0,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(0,0)<1;1,0>\n" \
 QOF("0") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,0)<0;1,0> %6(0,0)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,0)<0;1,0> %6(0,0)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(0,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(0,16)<1> TA(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) TA(0,0)<1> IA(1,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(1,0)<1;1,0>\n" \
 QOF("2") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,2)<0;1,0> %6(0,2)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,2)<0;1,0> %6(0,2)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(1,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(1,16)<1> TA(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) TA(0,0)<1> IA(2,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(2,0)<1;1,0>\n" \
 QOF("4") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,4)<0;1,0> %6(0,4)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,4)<0;1,0> %6(0,4)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(2,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(2,16)<1> TA(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) TA(0,0)<1> IA(3,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(3,0)<1;1,0>\n" \
 QOF("6") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,6)<0;1,0> %6(0,6)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,6)<0;1,0> %6(0,6)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(3,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(3,16)<1> TA(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) TA(0,0)<1> IA(4,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(4,0)<1;1,0>\n" \
 QOF("8") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,8)<0;1,0> %6(0,8)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,8)<0;1,0> %6(0,8)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(4,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(4,16)<1> TA(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) TA(0,0)<1> IA(5,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(5,0)<1;1,0>\n" \
 QOF("10") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,10)<0;1,0> %6(0,10)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,10)<0;1,0> %6(0,10)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(5,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(5,16)<1> TA(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) TA(0,0)<1> IA(6,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(6,0)<1;1,0>\n" \
 QOF("12") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,12)<0;1,0> %6(0,12)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,12)<0;1,0> %6(0,12)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(6,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(6,16)<1> TA(1,0)<1;1,0>\n" \
      "mov (M1_NM, 16) TA(0,0)<1> IA(7,0)<1;1,0>\nmov (M1_NM, 16) TA(1,0)<1> IB(7,0)<1;1,0>\n" \
 QOF("14") \
      "mul (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %3(0,0)<1;1,0>\n" \
      "mul (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %4(0,0)<1;1,0>\n" \
      "mad (M1_NM, 16) TA(0,0)<1> TA(0,0)<1;1,0> %5(0,14)<0;1,0> %6(0,14)<0;1,0>\n" \
      "mad (M1_NM, 16) TA(1,0)<1> TA(1,0)<1;1,0> %5(0,14)<0;1,0> %6(0,14)<0;1,0>\n" \
      "mov (M1_NM, 16) HD(7,0)<1> TA(0,0)<1;1,0>\nmov (M1_NM, 16) HD(7,16)<1> TA(1,0)<1;1,0>\n" \
      "}\n" :: "rw"(f), "rw"(a), "rw"(b), "rw"(sa), "rw"(sb), "rw"(qsr), "rw"(off), "rw"(qof));
// f += x (32 halves) in every row
#define FADD(f, \
    x) __asm__ \
    volatile("{\n.decl HD v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
             ".decl HX v_type=G type=hf num_elts=32 alias=<%1,0>\n" \
    "add (M1_NM, 32) HD(0,0)<1> HD(0,0)<1;1,0> HX(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HD(1,0)<1> HD(1,0)<1;1,0> HX(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HD(2,0)<1> HD(2,0)<1;1,0> HX(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HD(3,0)<1> HD(3,0)<1;1,0> HX(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HD(4,0)<1> HD(4,0)<1;1,0> HX(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HD(5,0)<1> HD(5,0)<1;1,0> HX(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HD(6,0)<1> HD(6,0)<1;1,0> HX(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HD(7,0)<1> HD(7,0)<1;1,0> HX(0,0)<1;1,0>\n}\n" :: "rw"(f), "rw"(x));
// f += x, a register a row
#define FADD8(f, \
    x) __asm__ \
    volatile("{\n.decl HD v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
             ".decl HX v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
  "add (M1_NM, 32) HD(0,0)<1> HD(0,0)<1;1,0> HX(0,0)<1;1,0>\n" \
  "add (M1_NM, 32) HD(1,0)<1> HD(1,0)<1;1,0> HX(1,0)<1;1,0>\n" \
  "add (M1_NM, 32) HD(2,0)<1> HD(2,0)<1;1,0> HX(2,0)<1;1,0>\n" \
  "add (M1_NM, 32) HD(3,0)<1> HD(3,0)<1;1,0> HX(3,0)<1;1,0>\n" \
  "add (M1_NM, 32) HD(4,0)<1> HD(4,0)<1;1,0> HX(4,0)<1;1,0>\n" \
  "add (M1_NM, 32) HD(5,0)<1> HD(5,0)<1;1,0> HX(5,0)<1;1,0>\n" \
  "add (M1_NM, 32) HD(6,0)<1> HD(6,0)<1;1,0> HX(6,0)<1;1,0>\n" \
  "add (M1_NM, 32) HD(7,0)<1> HD(7,0)<1;1,0> HX(7,0)<1;1,0>\n}\n" :: "rw"(f), "rw"(x));
// the rows' largest of 128 keys, by 16 lanes
#define FMAX(t, f0, f1, f2, f3) float8 t; \
    __asm__ volatile("{\n.decl H0 v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
                     ".decl H1 v_type=G type=hf num_elts=256 alias=<%2,0>\n" \
  ".decl H2 v_type=G type=hf num_elts=256 alias=<%3,0>\n.decl H3 v_type=G type=hf num_elts=256 alias=<%4,0>\n" \
  ".decl HT v_type=G type=hf num_elts=32 align=GRF\n.decl HU v_type=G type=hf num_elts=32 align=GRF\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(0,0)<1;1,0> H1(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(0,0)<1;1,0> H3(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(0,0)<1> HT(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(1,0)<1;1,0> H1(1,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(1,0)<1;1,0> H3(1,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(1,0)<1> HT(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(2,0)<1;1,0> H1(2,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(2,0)<1;1,0> H3(2,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(2,0)<1> HT(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(3,0)<1;1,0> H1(3,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(3,0)<1;1,0> H3(3,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(3,0)<1> HT(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(4,0)<1;1,0> H1(4,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(4,0)<1;1,0> H3(4,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(4,0)<1> HT(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(5,0)<1;1,0> H1(5,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(5,0)<1;1,0> H3(5,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(5,0)<1> HT(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(6,0)<1;1,0> H1(6,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(6,0)<1;1,0> H3(6,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(6,0)<1> HT(0,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> H0(7,0)<1;1,0> H1(7,0)<1;1,0>\n" \
  "max (M1_NM, 32) HU(0,0)<1> H2(7,0)<1;1,0> H3(7,0)<1;1,0>\n" \
  "max (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> HU(0,0)<1;1,0>\n" \
  "max (M1_NM, 16) HT(0,0)<1> HT(0,0)<1;1,0> HT(0,16)<1;1,0>\nmov (M1_NM, 16) %0(7,0)<1> HT(0,0)<1;1,0>\n}\n" : \
      "=rw"(t) : "rw"(f0), "rw"(f1), "rw"(f2), "rw"(f3));
// p: round(2^(f + c)) as bytes, [row][32 keys]; c: halves, a value a row in every other place. The weights, before they
// are rounded (hundreds of keys below half a byte count together), times i onto the rows' sums w, 32 halves each; WSUM:
// those times s onto sums of floats
#if VB == 8
#define WADD \
    "mad (M1_NM, 32) HS(0,0)<1> HT(0,0)<1;1,0> HI(0,0)<1;1,0> HS(0,0)<1;1,0>\n" \
    "mad (M1_NM, 32) HS(1,0)<1> HT(1,0)<1;1,0> HI(0,0)<1;1,0> HS(1,0)<1;1,0>\n" \
    "mad (M1_NM, 32) HS(2,0)<1> HT(2,0)<1;1,0> HI(0,0)<1;1,0> HS(2,0)<1;1,0>\n" \
    "mad (M1_NM, 32) HS(3,0)<1> HT(3,0)<1;1,0> HI(0,0)<1;1,0> HS(3,0)<1;1,0>\n" \
    "mad (M1_NM, 32) HS(4,0)<1> HT(4,0)<1;1,0> HI(0,0)<1;1,0> HS(4,0)<1;1,0>\n" \
    "mad (M1_NM, 32) HS(5,0)<1> HT(5,0)<1;1,0> HI(0,0)<1;1,0> HS(5,0)<1;1,0>\n" \
    "mad (M1_NM, 32) HS(6,0)<1> HT(6,0)<1;1,0> HI(0,0)<1;1,0> HS(6,0)<1;1,0>\n" \
    "mad (M1_NM, 32) HS(7,0)<1> HT(7,0)<1;1,0> HI(0,0)<1;1,0> HS(7,0)<1;1,0>\n"
#else
#define WADD \
    "add (M1_NM, 32) HS(0,0)<1> HS(0,0)<1;1,0> HT(0,0)<1;1,0>\n" \
    "add (M1_NM, 32) HS(1,0)<1> HS(1,0)<1;1,0> HT(1,0)<1;1,0>\n" \
    "add (M1_NM, 32) HS(2,0)<1> HS(2,0)<1;1,0> HT(2,0)<1;1,0>\n" \
    "add (M1_NM, 32) HS(3,0)<1> HS(3,0)<1;1,0> HT(3,0)<1;1,0>\n" \
    "add (M1_NM, 32) HS(4,0)<1> HS(4,0)<1;1,0> HT(4,0)<1;1,0>\n" \
    "add (M1_NM, 32) HS(5,0)<1> HS(5,0)<1;1,0> HT(5,0)<1;1,0>\n" \
    "add (M1_NM, 32) HS(6,0)<1> HS(6,0)<1;1,0> HT(6,0)<1;1,0>\n" \
    "add (M1_NM, 32) HS(7,0)<1> HS(7,0)<1;1,0> HT(7,0)<1;1,0>\n"
#endif
#define FBYTES(p, f, c, w, i) ushort8 p; \
    __asm__ volatile("{\n.decl HX v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
                     ".decl HT v_type=G type=hf num_elts=256 align=GRF\n" \
    ".decl HB v_type=G type=ub num_elts=512 alias=<HT,0>\n" \
  ".decl HD v_type=G type=ub num_elts=256 alias=<%0,0>\n.decl HC v_type=G type=hf num_elts=32 alias=<%2,0>\n" \
  ".decl HS v_type=G type=hf num_elts=256 alias=<%3,0>\n.decl HI v_type=G type=hf num_elts=32 alias=<%4,0>\n" \
  "add (M1_NM, 32) HT(0,0)<1> HX(0,0)<1;1,0> HC(0,0)<0;1,0>\n" \
  "add (M1_NM, 32) HT(1,0)<1> HX(1,0)<1;1,0> HC(0,2)<0;1,0>\n" \
  "add (M1_NM, 32) HT(2,0)<1> HX(2,0)<1;1,0> HC(0,4)<0;1,0>\n" \
  "add (M1_NM, 32) HT(3,0)<1> HX(3,0)<1;1,0> HC(0,6)<0;1,0>\n" \
  "add (M1_NM, 32) HT(4,0)<1> HX(4,0)<1;1,0> HC(0,8)<0;1,0>\n" \
  "add (M1_NM, 32) HT(5,0)<1> HX(5,0)<1;1,0> HC(0,10)<0;1,0>\n" \
  "add (M1_NM, 32) HT(6,0)<1> HX(6,0)<1;1,0> HC(0,12)<0;1,0>\n" \
  "add (M1_NM, 32) HT(7,0)<1> HX(7,0)<1;1,0> HC(0,14)<0;1,0>\nexp (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0>\n" \
  "exp (M1_NM, 32) HT(1,0)<1> HT(1,0)<1;1,0>\nexp (M1_NM, 32) HT(2,0)<1> HT(2,0)<1;1,0>\n" \
  "exp (M1_NM, 32) HT(3,0)<1> HT(3,0)<1;1,0>\nexp (M1_NM, 32) HT(4,0)<1> HT(4,0)<1;1,0>\n" \
  "exp (M1_NM, 32) HT(5,0)<1> HT(5,0)<1;1,0>\nexp (M1_NM, 32) HT(6,0)<1> HT(6,0)<1;1,0>\n" \
  "exp (M1_NM, 32) HT(7,0)<1> HT(7,0)<1;1,0>\n" WADD "add (M1_NM, 32) HT(0,0)<1> HT(0,0)<1;1,0> 0x6600:hf\n" \
  "add (M1_NM, 32) HT(1,0)<1> HT(1,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) HT(2,0)<1> HT(2,0)<1;1,0> 0x6600:hf\n" \
  "add (M1_NM, 32) HT(3,0)<1> HT(3,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) HT(4,0)<1> HT(4,0)<1;1,0> 0x6600:hf\n" \
  "add (M1_NM, 32) HT(5,0)<1> HT(5,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) HT(6,0)<1> HT(6,0)<1;1,0> 0x6600:hf\n" \
  "add (M1_NM, 32) HT(7,0)<1> HT(7,0)<1;1,0> 0x6600:hf\nmov (M1_NM, 32) HD(0,0)<1> HB(0,0)<2;1,0>\n" \
  "mov (M1_NM, 32) HD(0,32)<1> HB(1,0)<2;1,0>\nmov (M1_NM, 32) HD(1,0)<1> HB(2,0)<2;1,0>\n" \
  "mov (M1_NM, 32) HD(1,32)<1> HB(3,0)<2;1,0>\nmov (M1_NM, 32) HD(2,0)<1> HB(4,0)<2;1,0>\n" \
  "mov (M1_NM, 32) HD(2,32)<1> HB(5,0)<2;1,0>\nmov (M1_NM, 32) HD(3,0)<1> HB(6,0)<2;1,0>\n" \
  "mov (M1_NM, 32) HD(3,32)<1> HB(7,0)<2;1,0>\n}\n" : "=rw"(p) : "rw"(f), "rw"(c), "rw"(w), "rw"(i));
#define WSUM(l, w, \
    s) __asm__ \
    volatile("{\n.decl HS v_type=G type=hf num_elts=256 alias=<%1,0>\n" \
             ".decl HU v_type=G type=hf num_elts=16 align=GRF\n.decl FU v_type=G type=f num_elts=16 align=GRF\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(0,0)<1;1,0> HS(0,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(0,0)<1> FU(0,0)<1;1,0> %2(0,0)<0;1,0> %0(0,0)<1;1,0>\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(1,0)<1;1,0> HS(1,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(1,0)<1> FU(0,0)<1;1,0> %2(0,2)<0;1,0> %0(1,0)<1;1,0>\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(2,0)<1;1,0> HS(2,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(2,0)<1> FU(0,0)<1;1,0> %2(0,4)<0;1,0> %0(2,0)<1;1,0>\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(3,0)<1;1,0> HS(3,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(3,0)<1> FU(0,0)<1;1,0> %2(0,6)<0;1,0> %0(3,0)<1;1,0>\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(4,0)<1;1,0> HS(4,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(4,0)<1> FU(0,0)<1;1,0> %2(0,8)<0;1,0> %0(4,0)<1;1,0>\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(5,0)<1;1,0> HS(5,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(5,0)<1> FU(0,0)<1;1,0> %2(0,10)<0;1,0> %0(5,0)<1;1,0>\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(6,0)<1;1,0> HS(6,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(6,0)<1> FU(0,0)<1;1,0> %2(0,12)<0;1,0> %0(6,0)<1;1,0>\n" \
    "add (M1_NM, 16) HU(0,0)<1> HS(7,0)<1;1,0> HS(7,16)<1;1,0>\nmov (M1_NM, 16) FU(0,0)<1> HU(0,0)<1;1,0>\n" \
    "mad (M1_NM, 16) %0(7,0)<1> FU(0,0)<1;1,0> %2(0,14)<0;1,0> %0(7,0)<1;1,0>\n}\n" :: "rw"(l), "rw"(w), "rw"(s));
// o += a ps, o *= c
#define VOUT(o, \
    a) __asm__ \
    volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
             ".decl FV v_type=G type=f num_elts=128 align=GRF\n" \
        "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                \
        "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(0,0)<1> FV(0,0)<1;1,0> %2(0,0)<0;1,0> %0(0,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(1,0)<1> FV(1,0)<1;1,0> %2(0,2)<0;1,0> %0(1,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(2,0)<1> FV(2,0)<1;1,0> %2(0,4)<0;1,0> %0(2,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(3,0)<1> FV(3,0)<1;1,0> %2(0,6)<0;1,0> %0(3,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(4,0)<1> FV(4,0)<1;1,0> %2(0,8)<0;1,0> %0(4,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(5,0)<1> FV(5,0)<1;1,0> %2(0,10)<0;1,0> %0(5,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(6,0)<1> FV(6,0)<1;1,0> %2(0,12)<0;1,0> %0(6,0)<1;1,0>\n" \
        "mad (M1_NM, 16) %0(7,0)<1> FV(7,0)<1;1,0> %2(0,14)<0;1,0> %0(7,0)<1;1,0>\n}\n" :: "rw"(o), "rw"(a), \
            "rw"(ps));
#define OMUL(o, \
    c) __asm__ \
    volatile("mul (M1_NM, 16) %0(0,0)<1> %0(0,0)<1;1,0> %1(0,0)<0;1,0>\n" \
             "mul (M1_NM, 16) %0(1,0)<1> %0(1,0)<1;1,0> %1(0,2)<0;1,0>\n" \
    "mul (M1_NM, 16) %0(2,0)<1> %0(2,0)<1;1,0> %1(0,4)<0;1,0>\n" \
    "mul (M1_NM, 16) %0(3,0)<1> %0(3,0)<1;1,0> %1(0,6)<0;1,0>\n" \
    "mul (M1_NM, 16) %0(4,0)<1> %0(4,0)<1;1,0> %1(0,8)<0;1,0>\n" \
    "mul (M1_NM, 16) %0(5,0)<1> %0(5,0)<1;1,0> %1(0,10)<0;1,0>\n" \
    "mul (M1_NM, 16) %0(6,0)<1> %0(6,0)<1;1,0> %1(0,12)<0;1,0>\n" \
    "mul (M1_NM, 16) %0(7,0)<1> %0(7,0)<1;1,0> %1(0,14)<0;1,0>\n" :: "rw"(o), "rw"(c));
// a row's 32 keys: those of m kept, the others -infinity
#define FMASK(f, r, m, \
    n) __asm__ volatile("and (M1_NM, 16) %0(" r ",0)<1> %0(" r ",0)<1;1,0> %1(0,0)<1;1,0>\nor (M1_NM, 16) %0(" r \
    ",0)<1> %0(" r ",0)<1;1,0> %2(0,0)<1;1,0>\n" :: "rw"(f), "rw"(m), "rw"(n));
// (a register of 32 halves of two of 16 floats)
inline uint h2(float x, float y) {
  uint d;
  __asm__("{\n.decl HD v_type=G type=hf num_elts=32 alias=<%0,0>\nmov (M1_NM, 16) HD(0,0)<1> %1(0,0)<1;1,0>\n"
          "mov (M1_NM, 16) HD(0,16)<1> %2(0,0)<1;1,0>\n}\n" : "=rw"(d) : "rw"(x), "rw"(y));
  return d;
}
// the bytes of 8 rows x 32 keys summed (o: ones): two rows a register, their halves' 8 sums each, onto s
#define BSUM(s, p, \
    o) __asm__ \
    volatile("{\n.decl PB v_type=G type=ud num_elts=64 alias=<%1,0>\n" \
             ".decl SB v_type=G type=ud num_elts=64 alias=<%0,0>\n" \
    ".decl OB v_type=G type=ud num_elts=16 alias=<%2,0>\n" \
    "dp4a (M1_NM, 16) SB(0,0)<1> SB(0,0)<1;1,0> PB(0,0)<1;1,0> OB(0,0)<1;1,0>\n" \
    "dp4a (M1_NM, 16) SB(1,0)<1> SB(1,0)<1;1,0> PB(1,0)<1;1,0> OB(0,0)<1;1,0>\n" \
    "dp4a (M1_NM, 16) SB(2,0)<1> SB(2,0)<1;1,0> PB(2,0)<1;1,0> OB(0,0)<1;1,0>\n" \
    "dp4a (M1_NM, 16) SB(3,0)<1> SB(3,0)<1;1,0> PB(3,0)<1;1,0> OB(0,0)<1;1,0>\n}\n" \
    :: "rw"(s), "rw"(p), "rw"(o));
#define TWO(x, i) select(RL(x, 2 * (i)), RL(x, 2 * (i) + 1), (int)(lane >= 8))  // (a value a row in that layout)

// grid and local as nt_attn's prompt form, and its arguments
#ifdef HQ  // (queries, gates and the outputs as halves)
#define QT ushort
#define QPF(p) intel_sub_group_block_prefetch_ui4((__global const uint*)(p))
#define QR8(p) convert_float8(as_half8(intel_sub_group_block_read_us8(p)))
#define QW8(p, v) intel_sub_group_block_write_us8(p, as_ushort8(convert_half8(v)))
#else
#define QT uint
#define QPF(p) intel_sub_group_block_prefetch_ui8(p)
#define QR8(p) as_float8(intel_sub_group_block_read8(p))
#define QW8(p, v) intel_sub_group_block_write8(p, as_uint8(v))
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_attnp(__global const QT* q, __global const float* rq, __global const float* sink,
    __global const QT* gate,
                       __global const uint* kq, __global const uint* vq, __global const uint* table, int ext, int H,
                           int HKV,
                       int pos0, int win, int cap, int T, int ck, int c0, int nch, __global QT* out,
                       __global const float* qsc, __global const float* rsc, float qthr, float rthr, float log_alpha,
                           float log_floor) {
  __local uchar qb[NT * HPG][(KB == 6 ? 2 : 1) * 8 * HD];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), kvh = get_group_id(1), h = kvh * HPG + sg % HPG;
  const int m0 = (((int)get_num_groups(0) - 1 - (int)get_group_id(0)) * NT + sg / HPG) * 8;  // (the most keys first)
  if (m0 >= T) return;
  const int nrow = min(8, T - m0), pfirst = pos0 + m0, plast = pfirst + nrow - 1, nbc = cap / 16;
  const size_t blk0 = (size_t)kvh * nbc;
  __global const float* ksc = (__global const float*)(kq + (size_t)HKV * nbc * KBLK);
  __global const float* vsc = (__global const float*)(vq + (size_t)HKV * nbc * VBLK);
  // the rows, as nt_attn: q as int8 (and its quarter), its scale in the log2 domain; r as halves; the sink
  short8 qa[4], q4[4], ra;
  float qsr = 0.0f, skr = 0.0f;  // (a value a row, RL reads it)
  int ps_[8];
  {
    // (all rows asked for at once: one after another, half of a window's time went to waiting for them)
    const size_t t0 = (size_t)m0 * H + h;
#pragma unroll
    for (int r = 0; r < 8; ++r) QPF(q + (t0 + (size_t)min(r, nrow - 1) * H) * HD);
#pragma unroll
    for (int r = 0; r < 8; ++r) intel_sub_group_block_prefetch_ui((__global const uint*)(rq + (t0 + (size_t)min(r, nrow
        - 1) * H) * 16));
    const float8 qs8 = as_float8(intel_sub_group_block_read8((__global const uint*)(qsc + h * HD)));
    const float rs1 = as_float(intel_sub_group_block_read((__global const uint*)(rsc + h * 16)));
    short r_[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const size_t th = t0 + (size_t)min(r, nrow - 1) * H;
      const float8 v0 = QR8(q + th * HD);
      float v[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v0.s4, v0.s5, v0.s6, v0.s7};
      float a = 0.0f, rv = as_float(intel_sub_group_block_read((__global const uint*)(rq + th * 16))), ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= ((float*)&qs8)[i], ss += v[i] * v[i];
      rv *= rs1;
      const float tau = win > 0 ? 1.0f : 1.0f + log_alpha * log(fmax(1.0f, (float)(pfirst + r + 1) / log_floor));
      const float fq = clamp(qthr / (sqrt(sub_group_reduce_add(ss)) + 1e-6f), 0.0f, 1.0f) * tau;
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= fq;
      rv *= clamp(rthr / (sqrt(sub_group_reduce_add(rv * rv)) + 1e-6f), 0.0f, 1.0f) * tau;
#if KB < 8
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = KV4_NEG(i * 16 + lane, kvh) ? -v[i] : v[i];
      had128(v);
#endif
#pragma unroll
      for (int i = 0; i < 8; ++i) a = fmax(a, fabs(v[i]));
      a = sub_group_reduce_max(a);
      const float inv = a > 0.0f ? 127.0f / a : 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        qb[sg][r * HD + i * 16 + lane] = as_uchar(convert_char_sat_rte(v[i] * inv));
#if KB == 6
        qb[sg][(8 + r) * HD + i * 16 + lane] = as_uchar(convert_char_sat_rte(v[i] * inv * 0.25f));
#endif
      }
#if KB == 6  // (a key's codes n = 4 n1 + n0 stand for 2 n - 63: 8 (n1 q + n0 q / 4 - 63 / 8 sum q))
      a *= 8.0f;
#endif
      const int mine = lane / 2 == r;
      qsr = select(qsr, a / 127.0f * (M_LOG2E_F * 0.08838834764831845f), mine);  // (1 / sqrt(128))
      skr = select(skr, sink[(size_t)(m0 + min(r, nrow - 1)) * SST + h] * M_LOG2E_F, mine);
      r_[r] = as_short(convert_half(rv * M_LOG2E_F));
      ps_[r] = r < nrow ? pfirst + r : -1;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) EL(short, ra, r) = r_[r];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        EL(short, qa[kb], r) = as_short(intel_sub_group_block_read_us((__local const ushort*)(qb[sg] + r * HD + kb
            * 32)));
#if KB == 6
        EL(short, q4[kb], r) = as_short(intel_sub_group_block_read_us((__local const ushort*)(qb[sg] + (8 + r) * HD + kb
            * 32)));
#endif
      }
  }
  float qof = 0.0f;
#if KB == 6
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    int s_ = 0;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const ushort w_ = as_ushort(((short*)&qa[kb])[r]);
      s_ += (int)as_char((uchar)(w_ & 0xFF)) + (int)as_char((uchar)(w_ >> 8));
    }
    qof = select(qof, -(63.0f / 8.0f) * convert_float(sub_group_reduce_add(s_)), (int)(lane / 2 == r));
  }
#endif
  float8 u0, u1, u2, u3, u4, u5, u6, u7;  // (the outputs, 16 dims each)
  ZERO8(u0) ZERO8(u1) ZERO8(u2) ZERO8(u3) ZERO8(u4) ZERO8(u5) ZERO8(u6) ZERO8(u7)
  const int klo = win > 0 ? max(0, pfirst - win + 1) : 0, khi = plast, s1 = khi / 64;
  // (the largest score and the sink's weight against it: a key of score 0 without a value)
  float mx = 0.0f, skw = 1.0f;
  float8 lw;  // (the weights' sums)
  ZERO8(lw)
#if VB < 8
  float4 lp = 0.0f;  // (their bytes' sums, two rows a register)
#endif
#if VB < 8
  uint ones;
  __asm__ volatile("mov (M1_NM, 16) %0(0,0)<1> 0x1010101:ud\n" : "=rw"(ones));
#endif
  float8 bprev = 0.0f;
  uint AK0, AK1, AKN, AV0, AV1;  // (addresses, a register each: the two steps' keys, the next one's, the values)
#define ADEF(A) __asm__ volatile("mov (M1_NM, 16) %0(0,0)<1> 0x0:ud\n" : "=rw"(A));
  ADEF(AK0) ADEF(AK1) ADEF(AKN) ADEF(AV0) ADEF(AV1)
#define RNEXT(r) select((r) + 4, 0, (int)((r) + 4 == nbc))  // (a step on in the ring)
  // (pairs of steps at fixed positions: a row's result does not depend on the rows beside it, nor on where its chunk
  //  began)
  int s = klo / 128 * 2, rg0 = s * 4 % nbc;
  KREG(ka) KREG(kb)  // (two blocks' keys; each is asked for again, two blocks on, when its products are under way)
  uint8 g0, g1, g2, g3;  // (the scores of 128 keys as halves, then, once those are bytes, the values)
  ZERO8(g0) ZERO8(g1) ZERO8(g2) ZERO8(g3) KZERO(ka) KZERO(kb)
  PADR(AK0, kq + (blk0 + rg0) * KBLK)
  KL0(ka, AK0) KL1(kb, AK0)
#ifdef FAR
  // (steps before it: beyond the bias' reach, and whole)
  const int sn = max(s, (pfirst - ext - 30 - 127) / 128 * 2 - 2);
  const int loops = 2;
#else
  const int sn = s, loops = 1;
#endif
#pragma unroll
  for (int part = 0; part < loops; ++part) {
    const bool far = loops == 2 && part == 0;  // (known when compiled)
    const int send = far ? sn : s1 + 1;
    for (; s < send; s += 2) {
      const int k0 = 64 * s, rg1 = RNEXT(rg0), rg2 = RNEXT(rg1), rg3 = RNEXT(rg2);
      // (the next two steps' blocks into L1, 512 bytes a piece, shared out over the work-group; past the last step:
      //  some others, harmless)
#pragma unroll
      for (int p = sg; p < 2 * (KBLK + VBLK) / 32; p += NT * HPG) {
        const int two = p >= (KBLK + VBLK) / 32, u = p - two * ((KBLK + VBLK) / 32), isv = u >= KBLK / 32;
        const size_t nb = blk0 + select(rg2, rg3, two);
        const ulong pk = (ulong)(kq + nb * KBLK + u * 128), pv = (ulong)(vq + nb * VBLK + (u - KBLK / 32) * 128);
        intel_sub_group_block_prefetch_ui8((__global const uint*)select(pk, pv, (ulong)(isv ? 1ul << 63 : 0ul)));
      }
      PADR(AK0, kq + (blk0 + rg0) * KBLK) PADR(AK1, kq + (blk0 + rg1) * KBLK) PADR(AKN, kq + (blk0 + rg2) * KBLK)
      PADR(AV0, vq + (blk0 + rg0) * VBLK) PADR(AV1, vq + (blk0 + rg1) * VBLK)
      const float4 ks0 = as_float4(intel_sub_group_block_read4((__global const uint*)(ksc + (blk0 + rg0) * 16)));
      const float4 ks1 = as_float4(intel_sub_group_block_read4((__global const uint*)(ksc + (blk0 + rg1) * 16)));
#if VB == 8
      const float4 vs0 = as_float4(intel_sub_group_block_read4((__global const uint*)(vsc + (blk0 + rg0) * 16)))
          + 1e-30f;
      const float4 vs1 = as_float4(intel_sub_group_block_read4((__global const uint*)(vsc + (blk0 + rg1) * 16)))
          + 1e-30f;
      const float4 lv0 = native_log2(vs0), lv1 = native_log2(vs1);
#endif
      // ---- the scores, as halves: less the row's largest so far (finest where it counts), with the values' scales'
      // logarithms
      const float off = -mx - skr;
      // (row r's distance to key k0 + l is pfirst + r - k0 - l, the table's column x - r + l)
      const int x = PADX + ext - 1 - (pfirst - k0);
// (the bias of 32 keys onto f, 16 at a time: row r's is the table's column r places on: the last r of the block before,
//  then cur's)
#define BADD(f, \
    o) __asm__ \
    volatile("{\n.decl HD v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
             ".decl HT v_type=G type=hf num_elts=16 align=GRF\n" \
  BA("0", o) BA("1", o) BA("2", o) BA("3", o) BA("4", o) BA("5", o) BA("6", o) BA("7", o) "}\n" :: "rw"(f), "rw"(t_));
#define BA(r, \
    o) "mov (M1_NM, 16) HT(0,0)<1> %1(" r ",0)<1;1,0>\nadd (M1_NM, 16) HD(" r "," o ")<1> HD(" r "," o \
    ")<1;1,0> HT(0,0)<1;1,0>\n"
#define BIAS16(f, at, o)                                                                                          \
      {                                                                                                            \
        const float8 cur = tile_bias(ra, table, clamp(x + (at), 0, PADX + ext + 32), ext);                         \
        float8 t_;                                                                                                 \
        t_.s0 = cur.s0;                                                                                            \
        _Pragma("unroll") for (uint r = 1; r < 8; ++r) EL(float, t_, r) = intel_sub_group_shuffle_up(EL(float, bprev, \
            r), EL(float, cur, r), r); \
        BADD(f, o)                                                                                                 \
        bprev = cur;                                                                                               \
      }
#define BIASF(f, n) if (!far) { BIAS16(f, 32 * (n), "0") BIAS16(f, 32 * (n) + 16, "16") }
#if VB == 8
#define LVADD(f, a, b) { const uint lh = h2(a, b); FADD(f, lh) }
#else
#define LVADD(f, a, b)
#endif
      if (!far) bprev = tile_bias(ra, table, clamp(x - 16, 0, PADX + ext + 32), ext);
        const float k00 = ks0.s0, k01 = ks0.s1, k02 = ks0.s2, k03 = ks0.s3, k10 = ks1.s0, k11 = ks1.s1, k12 = ks1.s2,
            k13 = ks1.s3;
        SCORE(a0, ka) KL2(ka, AK0)
        SCORE(a1, kb) KL3(kb, AK0)
        SCORE(a2, ka) KL0(ka, AK1)
        FSC(g0, a0, a1, k00, k01)
        SCORE(a3, kb) KL1(kb, AK1)
        SCORE(a4, ka) KL2(ka, AK1)
        FSC(g1, a2, a3, k02, k03)
        SCORE(a5, kb) KL3(kb, AK1)
        SCORE(a6, ka) KL0(ka, AKN)
        FSC(g2, a4, a5, k10, k11)
        SCORE(a7, kb) KL1(kb, AKN)
        FSC(g3, a6, a7, k12, k13)
        BIASF(g0, 0) BIASF(g1, 1) BIASF(g2, 2) BIASF(g3, 3)
        LVADD(g0, lv0.s0, lv0.s1) LVADD(g1, lv0.s2, lv0.s3) LVADD(g2, lv1.s0, lv1.s1) LVADD(g3, lv1.s2, lv1.s3)
      if (!far)
        if ((k0 + 127 > pfirst) | ((win > 0) & (k0 <= plast - win))) {  // (the causal edge, the window's)
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int hi = min(ps_[r], khi), lo = max(win > 0 ? ps_[r] - win + 1 : 0, klo);
#pragma unroll
            for (int b = 0; b < 4; ++b) {  // (keys of the 32: a lane holds two)
              const int key = k0 + 32 * b + 2 * lane;
              const uint m = select(0u, 0xFFFFu, (uint)((key <= hi) & (key >= lo))) | select(0u, 0xFFFF0000u,
                  (uint)((key + 1 <= hi) & (key + 1 >= lo))), n = 0xFC00FC00u & ~m;
#define FM(f) if (r == 0) FMASK(f, "0", m, n) if (r == 1) FMASK(f, "1", m, n) if (r == 2) FMASK(f, "2", m, n) if (r == \
    3) FMASK(f, "3", m, n) \
              if (r == 4) FMASK(f, "4", m, n) if (r == 5) FMASK(f, "5", m, n) if (r == 6) FMASK(f, "6", m, n) if (r == \
                  7) FMASK(f, "7", m, n)
              if (b == 0) { FM(g0) } else if (b == 1) { FM(g1) } else if (b == 2) { FM(g2) } else { FM(g3) }
            }
          }
        }
      // ---- the rows' largest, and the online softmax's step: where it grows, all a row has goes down with it
      FMAX(tv, g0, g1, g2, g3)
      const float tm = fmax(nt_rmaxt(tv), -60000.0f);  // (against mx)
      if (sub_group_any(tm > 0.0f)) {
        const float up = fmax(tm, 0.0f), corr = native_exp2(-up);
        skw *= corr, mx += up;
#if VB < 8
        lp.s0 *= TWO(corr, 0), lp.s1 *= TWO(corr, 1), lp.s2 *= TWO(corr, 2), lp.s3 *= TWO(corr, 3);
#endif
        OMUL(lw, corr)
        OMUL(u0, corr) OMUL(u1, corr) OMUL(u2, corr) OMUL(u3, corr) OMUL(u4, corr) OMUL(u5, corr) OMUL(u6,
            corr) OMUL(u7, corr)
      }
      const float ps = native_exp2(fmin(tm, 0.0f)) * (1.0f / TOP), c = LTOP - tm;
      // ---- the weights as bytes of the largest here, and their sum
      const uint ch = h2(c, c);  // (as halves; a row's value in places 2 r of its first half)
      uint8 ws;
      ZERO8(ws)
// (the values' scales are in the weights: their inverses over 128, the largest there can be: a value is normed to an
//  RMS of 1, so its
#if VB == 8
             //  largest of 128 is 1 - 11.3, 127 steps. A place of the ring never written may hold anything: cut to the
             //  same range)
#define INV(v) fmin(fmax(native_recip(v) * (1.0f / 128.0f), 0.0f), 1.0f)
      const uint i0 = h2(INV(vs0.s0), INV(vs0.s1)), i1 = h2(INV(vs0.s2), INV(vs0.s3)), i2 = h2(INV(vs1.s0),
          INV(vs1.s1)), i3 = h2(INV(vs1.s2), INV(vs1.s3));
      const float pw = ps * 128.0f;
#else
#define i0 ch
#define i1 ch
#define i2 ch
#define i3 ch
#define pw ps
#endif
#if VB == 8  // (V<step>: 16 dims of a step, asked for as soon as those before are under way)
#define V0x g0
#define V0y g1
#define V1x g2
#define V1y g3
      FBYTES(p0, g0, ch, ws, i0) FBYTES(p1, g1, ch, ws, i1) VL0(V0, AV0)
      FBYTES(p2, g2, ch, ws, i2) FBYTES(p3, g3, ch, ws, i3) VL0(V1, AV1)
#define VSTEP2(o, NEXT) int8 o; VDP0(o, V0, p0, p1) NEXT(V0, AV0) VDP(o, V1, p2, p3) NEXT(V1, AV1)
#define VSTEP2B VSTEP2
#else  // (the even dims' of the two steps in m0, m1, the odd ones' in m2, m3)
#define V0x g0
#define V1x g1
#define V2x g2
#define V3x g3
      FBYTES(p0, g0, ch, ws, i0) VL0(V0, AV0)
      FBYTES(p1, g1, ch, ws, i1) VL0(V1, AV1)
      FBYTES(p2, g2, ch, ws, i2) VL1(V2, AV0)
      FBYTES(p3, g3, ch, ws, i3) VL1(V3, AV1)
#define VSTEP2(o, NEXT) int8 o; VDP0(o, V0, p0, p1) NEXT(V0, AV0) VDP(o, V1, p2, p3) NEXT(V1, AV1)
#define VSTEP2B(o, NEXT) int8 o; VDP0(o, V2, p0, p1) NEXT(V2, AV0) VDP(o, V3, p2, p3) NEXT(V3, AV1)
#endif
#define VNONE(v, A)
      WSUM(lw, ws, pw)
#if VB < 8  // (the bytes' own sum, for the codes' offset)
      {
        uint4 bs;
        __asm__ volatile("{\n.decl Z v_type=G type=ud num_elts=64 alias=<%0,0>\nmov (M1_NM, 32) Z(0,0)<1> 0x0:ud\n"
                         "mov (M1_NM, 32) Z(2,0)<1> 0x0:ud\n}\n" : "=rw"(bs));
        BSUM(bs, p0, ones) BSUM(bs, p1, ones) BSUM(bs, p2, ones) BSUM(bs, p3, ones)
        float4 w;
        __asm__ volatile("{\n.decl ZF v_type=G type=f num_elts=64 alias=<%0,0>\n"
                         ".decl ZI v_type=G type=ud num_elts=64 alias=<%1,0>\n"
        "mov (M1_NM, 32) ZF(0,0)<1> ZI(0,0)<1;1,0>\nmov (M1_NM, 32) ZF(2,0)<1> ZI(2,0)<1;1,0>\n}\n" : "=rw"(w) :
            "rw"(bs));
        lp.s0 = mad(w.s0, TWO(ps, 0), lp.s0), lp.s1 = mad(w.s1, TWO(ps, 1), lp.s1), lp.s2 = mad(w.s2, TWO(ps, 2),
            lp.s2), lp.s3 = mad(w.s3, TWO(ps, 3), lp.s3);
      }
#endif
      // ---- the values: 16 dims' products of both steps, then the arithmetic of the dims before
#if VB == 8
#define VN(n) VL##n
#define VA1 VL1
#define VA2 VL2
#define VA3 VL3
#define VA4 VL4
#define VA5 VL5
#define VA6 VL6
#define VA7 VL7
#define VA8 VNONE
#else
#define VA1 VL2
#define VA2 VL3
#define VA3 VL4
#define VA4 VL5
#define VA5 VL6
#define VA6 VL7
#define VA7 VNONE
#define VA8 VNONE
#endif
      VSTEP2(o0, VA1)
      VSTEP2B(o1, VA2) VOUT(u0, o0)
      VSTEP2(o2, VA3) VOUT(u1, o1)
      VSTEP2B(o3, VA4) VOUT(u2, o2)
      VSTEP2(o4, VA5) VOUT(u3, o3)
      VSTEP2B(o5, VA6) VOUT(u4, o4)
      VSTEP2(o6, VA7) VOUT(u5, o5)
      VSTEP2B(o7, VA8) VOUT(u6, o6) VOUT(u7, o7)
      rg0 = rg2;
    }
  }
  // (the gates of all rows asked for at once)
#pragma unroll
  for (int r = 0; r < 8; ++r) QPF(gate + ((size_t)(m0 + min(r, nrow - 1)) * H + h) * HD);
  const float8 o[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
#pragma unroll
  for (int r = 0; r < 8; ++r)
    if (r < nrow) {
      const size_t at = ((size_t)(m0 + r) * H + h) * HD;
      const float sum = sub_group_reduce_add(EL(float, lw, r)) + RL(skw, r);
#if VB < 8
      const float z = r / 2 == 0 ? lp.s0 : r / 2 == 1 ? lp.s1 : r / 2 == 2 ? lp.s2 : lp.s3, cp =
          sub_group_reduce_add(select(0.0f, z, (int)(lane / 8 == r % 2)));
#endif
      float v[8];
#if VB < 8  // (the codes' offset off; the output turned back)
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = fma(EL(float, o[i], r), 2.0f, -15.0f * cp) * (0.5f * VUNIT);
      had128(v);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = KV4_NEG(i * 16 + lane, kvh) ? -v[i] : v[i];
#else
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = EL(float, o[i], r);
#endif
      const float8 g = native_exp(-QR8(gate + at));
      const float8 y = (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]) * native_recip(sum) * native_recip(1.0f
          + g);
      QW8(out + at, y);
    }
}
#endif
