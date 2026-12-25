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
#define PADX 48       // the bias table's zeros on either side
#define VAT(l, u) (((l) / 16 * 4 + (u) % 16 / 4) * 64 + (l) % 16 * 4 + (u) % 4)  // (V's byte of dim l, position u in a block)
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable

// ---- K4, V4 (0 or 1): keys, values in 4 bits instead (for the visits whose keys grow with the context). A head's 128 values, their signs flipped by a
// fixed pattern, go through a Hadamard transform, after which they are close to normal whatever they were: 16 even levels
// (n - 7.5) KV4_STEP of the row's RMS. Queries and outputs turn with them, once a row, so the attention runs as before in
// the turned space. A block: K 16 words of 4 dims, V 64 dims, laid out as int8's, a byte's low half dim i, its high half dim
// i + 64 of the same key. (Fermion-KV, whose steps these follow, also takes each block of tokens' channel means and
// deviations out first: half the error, for a transform a block; docs/neutrino2.md)
#ifndef K4
#define K4 0
#endif
#ifndef V4
#define V4 0
#endif
#define KV4_STEP 0.3352f  // (the best for 16 even levels and a normal distribution)
#define KV4_NEG(d, h) (((uint)((d) * 2654435761u + (h) * 40503u) >> 13) & 1u)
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
// A row's 128 values y (local memory) into the 4-bit cache at ring position u, by one sub-group; rms: theirs, f: the factor
// its norm still wants
inline void kv4_put(__global uchar* c, int isv, __local const float* y, float rms, float f, int h, int HKV, int cap, int u) {
  const int lane = get_sub_group_local_id();
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float a = y[i * 16 + lane];
    v[i] = KV4_NEG(i * 16 + lane, h) ? -a : a;
  }
  had128(v);
  const float inv = 1.0f / (rms * KV4_STEP + 1e-30f);
  uchar n[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) n[i] = (uchar)clamp(floor(v[i] * inv) + 8.0f, 0.0f, 15.0f);
  __global uchar* b = c + ((size_t)h * (cap / 16) + u / 16) * 1024;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int l = i * 16 + lane;
    b[isv ? VAT(l, u) : (l / 4 * 16 + u % 16) * 4 + l % 4] = (uchar)(n[i] | (n[i + 4] << 4));
  }
  if (lane == 0) ((__global float*)(c + (size_t)HKV * cap * 64))[(size_t)h * cap + u] = rms * f * (0.5f * KV4_STEP);  // (of 2 n - 15)
}

// ---- K and V rows into the cache: normed (K scaled down to a length of at most thr, V an RMS norm, as ink_rows_kv),
// then int8 with a scale each. x: K's rows, then V's: [2][T][KG] in two buffers. grid (128 * 2 * HKV, T), local (128, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_kv8(__global const float* k0, __global const float* v0, __global uchar* kc, __global uchar* vc, int HKV,
                     int cap, int pos0, float thr, float eps) {
  __local float2 red[8];
#if K4 || V4
  __local float y[128];
#endif
  const int g = get_group_id(0), l = get_local_id(0), t = get_group_id(1), isv = g >= HKV, h = isv ? g - HKV : g;
  float a = (isv ? v0 : k0)[((size_t)t * HKV + h) * HD + l];
  const float2 r1 = (float2)(sub_group_reduce_add(a * a), sub_group_reduce_max(fabs(a)));
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = r1;
#if K4 || V4
  y[l] = a;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  float ss = 0.0f, mx = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += red[i].x, mx = fmax(mx, red[i].y);
  const float f = isv ? rsqrt(ss / 128.0f + eps) : clamp(thr / (sqrt(ss) + 1e-6f), 0.0f, 1.0f);
  const int u = (pos0 + t) % cap;
  const size_t blk = (size_t)h * (cap / 16) + u / 16;
#if K4 || V4
  if (isv ? V4 : K4) {
    if (get_sub_group_id() == 0) kv4_put(isv ? vc : kc, isv, y, sqrt(ss * (1.0f / 128.0f)), f, h, HKV, cap, u);
    return;
  }
#endif
  const uchar q = as_uchar(convert_char_sat_rte(mx > 0.0f ? a * (127.0f / mx) : 0.0f));
  if (isv) vc[blk * (BLKW * 4) + VAT(l, u)] = q;
  else kc[blk * (BLKW * 4) + (l / 4 * 16 + u % 16) * 4 + l % 4] = q;
  if (l == 0) ((__global float*)((isv ? vc : kc) + (size_t)HKV * cap * HD))[(size_t)h * cap + u] = mx * f / 127.0f;
}

// ---- NRW rows a sub-group, 1, 2, 4 or 8 (a systolic product's): FV, IV, SV, UV a value for each. A row's result is the same
// in every form, the order of its sums too
#ifndef NRW
#define NRW 8
#endif
#if NRW == 1
typedef float FV;
typedef int IV;
typedef short SV;
typedef ushort UV;
#define CVF(x) convert_float(x)
#else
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
  const float c0 = NT_HALF(b3, v.s0, v.s4, 8), c1 = NT_HALF(b3, v.s1, v.s5, 8), c2 = NT_HALF(b3, v.s2, v.s6, 8), c3 = NT_HALF(b3, v.s3, v.s7, 8);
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
  for (uint r = 1; r < NRW; ++r) EL(float, cur, r) = intel_sub_group_shuffle_up(EL(float, prev, r), EL(float, cur, r), r);
  return cur;
}
#define SHIFTED(prev, cur) nt_shifted(prev, cur)

// ---- The attention. T rows from position pos0 on; win: 0 or the sliding window; table: the bias, [8 pairs of terms]
// [ext + 2 PADX] pairs of halves, distance d at PADX + ext - 1 - d.
// CHUNKED (one token and passes of up to 8 rows): the keys cut into chunks of ck (a multiple of 64) at fixed positions,
// chunk c0 + the group's; part [(row, head)][nch] {largest score, sum, 128 values} for nt_oin or ink_attn_merge, which add
// the sink. grid (HPG * 16 * nch, HKV), local (HPG * 16, 1).
// Otherwise the whole range of keys and the finished output, out [row][H][128]: NT groups of 8 rows of a head beside each
// other in a work-group. grid (ceil(T / (8 NT)) * NT * HPG * 16, HKV), local (NT * HPG * 16, 1)
// (The prompt form fetches the next step's keys and values into L1 ahead. The form in chunks does not: no gain)
#ifndef NT
#define NT 1
#endif
#define HPG 3
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_attn(__global const float* q, __global const float* rq, __global const float* sink, __global const float* gate,
                      __global const uint* kq, __global const uint* vq, __global const uint* table, int ext, int H, int HKV,
                      int pos0, int win, int cap, int T, int ck, int c0, int nch, __global float* out
#ifdef ROWNORM  // (q and r as the products left them: scaled, cut to a length, both times tau in a global layer, here)
                      , __global const float* qsc, __global const float* rsc, float qthr, float rthr, float log_alpha, float log_floor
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
#define KBLK (K4 ? BLKW / 2 : BLKW)  // (words of a block of keys, of values)
#define VBLK (V4 ? BLKW / 2 : BLKW)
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
      float v[8] = {as_float(v0.s0), as_float(v0.s1), as_float(v0.s2), as_float(v0.s3), as_float(v0.s4), as_float(v0.s5), as_float(v0.s6), as_float(v0.s7)};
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
#if K4  // (the query turned as the keys are)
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
#if K4
      a *= 2.0f;
#endif
      qs_[r] = a / 127.0f * (M_LOG2E_F * 0.08838834764831845f);  // (1 / sqrt(128))
      sk_[r] = sink[th] * M_LOG2E_F;
      r_[r] = as_short(convert_half(rv * M_LOG2E_F));
      ps_[r] = r < nrow ? pfirst + r : -1;
    }
#pragma unroll
    for (int r = 0; r < NRW; ++r) EL(short, ra, r) = r_[r];
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
      for (int r = 0; r < NRW; ++r) EL(short, qa[kb], r) = as_short(intel_sub_group_block_read_us((__local const ushort*)(qb[sg] + r * HD + kb * 32)));
    }
  }
#if K4  // (a key's codes n stand for 2 n - 15: 7.5 times each row's sum of q comes off the products with n)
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
      EL(int, qoff, r) = -((15 * sub_group_reduce_add(s_) + 1) >> 1);
    }
  }
#endif
  FV qsv, skv;
  IV posv;
#pragma unroll
  for (int r = 0; r < NRW; ++r) EL(float, qsv, r) = qs_[r], EL(float, skv, r) = sk_[r], EL(int, posv, r) = ps_[r];
  const IV lov = win > 0 ? posv - win + 1 : (IV)0;

  // (what a step does to a row as a whole, its largest score, scales, factors, is one value a lane, RL(x, r) the row's: one
  //  instruction for all rows, and no fused product left to the compiler: the forms for 1 - 8 rows would round differently)
  FV o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = (FV)0.0f;
#ifdef CHUNKED
  const int klo = max(win > 0 ? max(0, pfirst - win + 1) : 0, (c0 + chunk) * ck), khi = min(plast, (c0 + chunk + 1) * ck - 1);
  float mx = -INFINITY;
  FV lp = (FV)0.0f;
#else
  const int klo = win > 0 ? max(0, pfirst - win + 1) : 0, khi = plast;
  float mx = 0.0f;
  FV lp = (FV)(lane == 0 ? 1.0f : 0.0f);  // (the sink: a key of score 0 without a value)
#endif
#if V4
  FV cp = (FV)0.0f;  // (the weights' sums in the values' units, for the codes' offset)
#endif
  FV bprev = (FV)0.0f;  // (the bias of the 16 distances before the block's, for the rows' shuffles)
  bool fresh = true;
  int ring = klo / 64 * 4 % nbc;  // (the step's first block in the ring; its length is a multiple of 64 positions)
  for (int s = klo / 64; s <= khi / 64; ++s, ring = ring + 4 == nbc ? 0 : ring + 4) {  // (none when the range is empty: klo > khi may still share a step, masked)
    const int k0 = 64 * s;
    const size_t o0 = blk0 + ring;
    __global const uint* kp = kq + o0 * KBLK;
    __global const uint* vp = vq + o0 * VBLK;
#ifndef CHUNKED
    if (s < khi / 64) {  // (the next step's blocks into L1, 512 bytes a piece, shared out over the work-group)
      const int na = ring + 4;
      const size_t n0 = blk0 + (na >= nbc ? na - nbc : na);
#pragma unroll
      for (int p = sg; p < (KBLK + VBLK) / 32; p += NT * HPG) intel_sub_group_block_prefetch_ui8((p < KBLK / 32 ? kq + n0 * KBLK : vq + n0 * VBLK - 4 * KBLK) + p * 128);
    }
#endif
    // the scores
    FV sc[4];
    const float4 ks = as_float4(intel_sub_group_block_read4((__global const uint*)(ksc + o0 * 16)));
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#if K4
      IV a = qoff;
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {  // (32 dims in the bytes' low halves, those 64 further on in the high ones)
        const uint8 w = intel_sub_group_block_read8(kp + b * KBLK + kb * 128);
        a = tile_i8_r8(qa[kb], as_int8(w & 0x0F0F0F0Fu), a), a = tile_i8_r8(qa[kb + 2], as_int8((w >> 4) & 0x0F0F0F0Fu), a);
      }
#else
      IV a = (IV)0;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) a = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kp + b * KBLK + kb * 128)), a);
#endif
      sc[b] = fma(CVF(a) * ((float*)&ks)[b], qsv, -skv);
    }
    // the bias: row r's distance to key k0 + l is pfirst + r - k0 - l, the table's column x - r + l
#pragma unroll
    for (int b = 0; b < 4; b += 2) {
      const int x = PADX + ext - 1 - (pfirst - k0) + 16 * b;
      if (x + 31 >= PADX && k0 + 16 * b <= khi) {  // (some key of these 32 within ext of the first row; the others read the table's zeros)
#define BIAS(at) tile_bias(ra, table, at, ext)
        if (fresh) bprev = BIAS(x - 16);
        fresh = false;
        const FV b0 = BIAS(x), b1 = BIAS(x + 16);
        sc[b] += SHIFTED(bprev, b0), sc[b + 1] += SHIFTED(b0, b1);
        bprev = b1;
      }
    }
    if (k0 + 63 > pfirst || (win > 0 && k0 <= plast - win)) {  // (the causal edge, the window's: a mask a row. A chunk's own ends are steps')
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
#if V4
        EL(float, cp, r) *= cr;
#endif
#pragma unroll
        for (int i = 0; i < 8; ++i) EL(float, o[i], r) *= cr;
      }
      mx = mn;
    }
    // the weights (times V's scales, which are all the same in 4 bits: V is normed) in 0..255 of each row's own largest (its
    // keys alone: the same whatever rows are beside it)
    const float ms = isinf(mx) ? 0.0f : mx;
#pragma unroll
    for (int r = 0; r < NRW; ++r) {
      const float m = RL(ms, r);
#pragma unroll
      for (int b = 0; b < 4; ++b) EL(float, sc[b], r) = native_exp2(EL(float, sc[b], r) - m);
      const float p01 = EL(float, sc[0], r) + EL(float, sc[1], r), p23 = EL(float, sc[2], r) + EL(float, sc[3], r), p03 = p01 + p23;
      EL(float, lp, r) += p03;
    }
#if V4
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
        EL(ushort, pa[b], r) = nt_bytes(fma(EL(float, sc[2 * b], r), f, 0.5f), fma(EL(float, sc[2 * b + 1], r), f, 0.5f));
    }
    FV psv;
#pragma unroll
    for (int r = 0; r < NRW; ++r) EL(float, psv, r) = RL(ps, r);
#if V4
    cp = fma(CVF(tile_u8_r8(pa[1], (int8)0x01010101, tile_u8_r8(pa[0], (int8)0x01010101, (IV)0))), psv, cp);
#endif
#pragma unroll
    for (int i = 0; i < VBLK / 64; i += 2) {
      const uint8 x0 = intel_sub_group_block_read8(vp + i * 64), x1 = intel_sub_group_block_read8(vp + VBLK + i * 64);
      const uint8 x2 = intel_sub_group_block_read8(vp + 2 * VBLK + i * 64), x3 = intel_sub_group_block_read8(vp + 3 * VBLK + i * 64);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const uint8 w = j ? (uint8)(x0.hi, x1.hi) : (uint8)(x0.lo, x1.lo), u = j ? (uint8)(x2.hi, x3.hi) : (uint8)(x2.lo, x3.lo);
#if V4
        const IV al = tile_u8_r8(pa[1], as_int8(u & 0x0F0F0F0Fu), tile_u8_r8(pa[0], as_int8(w & 0x0F0F0F0Fu), (IV)0));
        const IV ah = tile_u8_r8(pa[1], as_int8((u >> 4) & 0x0F0F0F0Fu), tile_u8_r8(pa[0], as_int8((w >> 4) & 0x0F0F0F0Fu), (IV)0));
        o[i + j] = fma(CVF(al), psv, o[i + j]), o[i + j + 4] = fma(CVF(ah), psv, o[i + j + 4]);
#else
        o[i + j] = fma(CVF(tile_u8_r8(pa[1], as_int8(u), tile_u8_r8(pa[0], as_int8(w), (IV)0))), psv, o[i + j]);
#endif
      }
    }
  }
  FV sum, mxv;
#pragma unroll
  for (int r = 0; r < NRW; ++r) EL(float, sum, r) = nt_sum16(EL(float, lp, r)), EL(float, mxv, r) = RL(mx, r);
#if V4  // (the codes' offset off; the outputs turned back: the transform is its own inverse, then the signs)
#pragma unroll
  for (int r = 0; r < NRW; ++r)
    if (r < nrow) {
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = fma(EL(float, o[i], r), 2.0f, -15.0f * EL(float, cp, r)) * (0.5f * KV4_STEP);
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
      for (int i = 0; i < 8; ++i) out[at + 16 * i] = EL(float, o[i], r) / EL(float, sum, r) * (1.0f / (1.0f + exp(-gate[at + 16 * i])));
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
// The router: x [row][E] times w [E][128 experts] halves, out [row][128]. 256 registers. grid (ceil(T / 8) * 16), local 16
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
      const short8 a = (short8)(as_short(convert_half(v[0][i])), as_short(convert_half(v[1][i])), as_short(convert_half(v[2][i])),
                                as_short(convert_half(v[3][i])), as_short(convert_half(v[4][i])), as_short(convert_half(v[5][i])),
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
        intel_sub_group_block_write((__global uint*)out + (size_t)(t0 + r) * 128 + e * 16, as_uint(((float*)&acc[e])[r]));
}
// A controller's last step: x += tanh(gain lo) m - tanh(forget lo) x, lo [row][64], m [row][mst] from moff on. gf: its gain
// and forget, int8, nt_load_small's pieces: a piece for each 64 outputs and side, [16 words of 4 terms][64 outputs], then
// their scales; the pieces of 64 outputs j at gf + (4 j + 2 or 3) * 1088. grid (36 * 16, ceil(T / 8)), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_ctrl(__global float* x, __global const float* m, __global const float* lo, __global const uint* gf, int E,
                      int moff, int mst, int T) {
  const int j = get_group_id(0), t0 = get_group_id(1) * 8, n = min(8, T - t0), lane = get_sub_group_local_id();
  __local uchar qb[8][64];
  float ls[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const float4 v = as_float4(intel_sub_group_block_read4((__global const uint*)(lo + (size_t)(t0 + min(r, n - 1)) * 64)));
    const float a = sub_group_reduce_max(fmax(fmax(fabs(v.s0), fabs(v.s1)), fmax(fabs(v.s2), fabs(v.s3)))), inv = a > 0.0f ? 127.0f / a : 0.0f;
    ls[r] = a / 127.0f;
    qb[r][lane] = as_uchar(convert_char_sat_rte(v.s0 * inv)), qb[r][16 + lane] = as_uchar(convert_char_sat_rte(v.s1 * inv));
    qb[r][32 + lane] = as_uchar(convert_char_sat_rte(v.s2 * inv)), qb[r][48 + lane] = as_uchar(convert_char_sat_rte(v.s3 * inv));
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
      acc[s][e] = tile_i8_r8(a0, (int8)(b[e][0], b[e][1], b[e][2], b[e][3], b[e][4], b[e][5], b[e][6], b[e][7]), (int8)0);
      acc[s][e] = tile_i8_r8(a1, (int8)(b[e][8], b[e][9], b[e][10], b[e][11], b[e][12], b[e][13], b[e][14], b[e][15]), acc[s][e]);
    }
    sc[s] = as_float4(intel_sub_group_block_read4(p + 1024));
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
    if (r < n) {
      __global uint* xp = (__global uint*)x + (size_t)(t0 + r) * E + j * 64;
      const float4 xv = as_float4(intel_sub_group_block_read4(xp));
      const float4 mv = as_float4(intel_sub_group_block_read4((__global const uint*)m + moff + (size_t)(t0 + r) * mst + j * 64));
      const float4 g = convert_float4((int4)(((int*)&acc[0][0])[r], ((int*)&acc[0][1])[r], ((int*)&acc[0][2])[r], ((int*)&acc[0][3])[r])) * sc[0] * ls[r];
      const float4 f = convert_float4((int4)(((int*)&acc[1][0])[r], ((int*)&acc[1][1])[r], ((int*)&acc[1][2])[r], ((int*)&acc[1][3])[r])) * sc[1] * ls[r];
      intel_sub_group_block_write4(xp, as_uint4(xv - TANH4(f) * xv + TANH4(g) * mv));
    }
}
