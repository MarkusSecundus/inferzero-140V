// Neutrino-2's experts (the compressed Inkling 2 Mini, docs/neutrino2.md): trellis-coded matrices, stored rotated. One
// layer's experts, zero/engine_neutrino.h nt_moe: nt_rot (the FFN input turned and quantized), nt_mv (gate / up),
// nt_act
// (the activation, its output turned and quantized), nt_mv (down), nt_outr / nt_sum (the experts' weighted sum).
// nt_mv has a build of its own, -DNT_MV: its five rates are most of
// the compile time.
//
// The sums pass between the kernels as integers, a row of N (2,304) a slot (a token's use of an expert). nt_mv adds to
// them with atomics, so they must be zero before it; nt_act and nt_outr leave zeros behind.
// A slot's rows: gate 0 .. F - 1, up F .. 2 F - 1; then down's 0 .. E - 1.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define NT_BOOK (1.0f / 36.0f)  // (the codebook's int8 values are 36 times the weight before its row's scale)
#ifndef NR
#define NR 1  // (the rows of nf_mv's builds)
#endif
// The short convolutions of a sub-group's 16 channels (c the first) at row t of the inputs x [rows][C]: weights
// [channel][4], dyn's four more for the whole sub-group. Row t reads the rows before it, and the states [channel][3],
// what lies before row 0, stay as they are (nr rows: 1, or a verification's token and its drafts, up to 8,
// zero/engine_ntdraft.h); one row alone (nr 1) moves its state on. Every load is asked for before the first is waited
// for, and no jumps: this code runs once a launch
inline float nt_conv16(__global const float* x, int t, int nr, __global const float* w, __global const float* dyn,
    int has_dyn,
                       __global float* state, int c, int C, float scale, float* now) {
  const int l = get_sub_group_local_id();
  __global const uint* xp = (__global const uint*)x + c;
  const float4 cw = vload4(c + l, w);
  const float3 s = vload3(c + l, state);
  const float r3 = as_float(intel_sub_group_block_read(xp + (size_t)max(t - 3, 0) * C)), r2 =
      as_float(intel_sub_group_block_read(xp + (size_t)max(t - 2, 0) * C));
  const float r1 = as_float(intel_sub_group_block_read(xp + (size_t)max(t - 1, 0) * C)), b0 =
      as_float(intel_sub_group_block_read(xp + (size_t)t * C));
  float4 d = 0.0f;
  if (has_dyn) d = vload4(0, dyn);
  const float b3 = select(select(select(s.s2, s.s1, (int)(t == 1)), s.s0, (int)(t == 0)), r3, (int)(t >= 3));
  const float b2 = select(select(s.s2, s.s1, (int)(t == 0)), r2, (int)(t >= 2)), b1 = select(s.s2, r1, (int)(t >= 1));
  if (nr == 1) vstore3((float3)(s.s1, s.s2, b0), c + l, state);
  *now = b0;
  const float a = mad(cw.s3 + d.s0, b0, mad(cw.s2 + d.s1, b1, mad(cw.s1 + d.s2, b2, (cw.s0 + d.s3) * b3)));
  return (b0 + a) * scale;
}

#ifdef NT_MV
// ---- An expert matrix times up to TM int8 vectors. The code: tiles of 576 weights, 144 steps of `rate` (4..8) bits, 4
// weights a step; a step's state is the 16 bits of the stream that end with its own; scrambled, it picks one of 1,024
// codebook entries (4 int8), a turn of the four values and their signs. The stream is read as 16-bit words, 9 * rate a
// tile, the words of 32 consecutive rows side by side: 16 steps take `rate` whole words, so every shift is a constant,
// and a lane is a row. 32 lanes: the scramble's 16-bit arithmetic then does 32 rows an instruction.
// An item is 48 steps of 32 rows of one expert tile (its up to TM slots). The work-groups stay for the whole launch,
// stage the codebook once (each entry's four turns: 16 KB of local memory) and take the items in turn. Integer sums, so
// the same whatever the order. The other forms tried: bench/neutrino_bench.cl.
#define CHUNK 16   // steps
#define CHUNKS 9   // a tile's
#define ITEM_CH 3  // an item's
#define TILE_B 576
#ifndef TM
#define TM 1
#endif
typedef __local const uchar* lptr;

inline ushort nt_scramble(ushort m) {
  m ^= m >> 8;
  m = (ushort)(m * (ushort)0x88B5);
  m ^= m >> 7;
  m = (ushort)(m * (ushort)0xDB2D);
  m ^= m >> 9;
  return m;
}
// The codebook entry c turned by r, at word 4 c + r: bits 0-9 and 14-15 of m side by side after a turn by 4
inline uint nt_entry(ushort m, lptr kt) {
  return *(__local const uint*)(kt + (ushort)(rotate(m, (ushort)4) & (ushort)0x3FFC));
}
// 0xFF in each byte whose value is negated: bits 10-13
inline uint nt_mask(ushort m) { return ((((uint)(ushort)(m >> 10) & 15u) * 0x00204081u) & 0x01010101u) * 255u; }

// Step s's state from the chunk's words, h[0] the word before the chunk
#define NT_STATE(h, s, R)                                                                              \
  ((((s) + 1) * (R)) % 16 == 0 ? (h)[((s) + 1) * (R) / 16]                                             \
                               : (ushort)(((h)[((s) + 1) * (R) / 16] << ((((s) + 1) * (R)) % 16)) |    \
                                          ((h)[((s) + 1) * (R) / 16 + 1] >> (16 - (((s) + 1) * (R)) % 16))))

// A chunk's R words into h[1 .. R]
inline void nt_load(__global const ushort* p, const int R, ushort* h) {
  if (R >= 8) {
    const ushort8 a = intel_sub_group_block_read_us8(p);
    h[1] = a.s0, h[2] = a.s1, h[3] = a.s2, h[4] = a.s3, h[5] = a.s4, h[6] = a.s5, h[7] = a.s6, h[8] = a.s7;
    return;
  }
  const ushort4 a = intel_sub_group_block_read_us4(p);
  h[1] = a.s0, h[2] = a.s1, h[3] = a.s2, h[4] = a.s3;
  if (R == 5) h[5] = intel_sub_group_block_read_us(p + 128);
  if (R >= 6) {
    const ushort2 b = intel_sub_group_block_read_us2(p + 128);
    h[5] = b.s0, h[6] = b.s1;
  }
  if (R == 7) h[7] = intel_sub_group_block_read_us(p + 192);
}

// 16 steps: sum[t] - neg[t] += the products with vector t's activations (ap[t], the tile's)
inline __attribute__((always_inline)) void nt_chunk(const ushort* h, const int R, int c,
    __global const uchar* const* ap,
                                                    lptr kt, int* sum, int* neg) {
  uint a[TM];  // (lane s holds step s's four activations; lanes 16-31 the next chunk's, not used)
#pragma unroll
  for (int t = 0; t < TM; ++t) a[t] = intel_sub_group_block_read((__global const uint*)(ap[t] + (size_t)c * CHUNK * 4));
#pragma unroll
  for (int s = 0; s < CHUNK; ++s) {
    const ushort m = nt_scramble(NT_STATE(h, s, R));
    const uint k = nt_mask(m), w = nt_entry(m, kt) ^ k;  // (~x = -x - 1: the 1s through the mask, whose bytes are -1)
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const uint as = sub_group_broadcast(a[t], s);
      sum[t] += dot_4x8packed_ss_int(w, as);
      neg[t] += dot_4x8packed_ss_int(k, as);
    }
  }
}
// Chunks c0 .. c0 + 2 of the tile of rate R at p; the word before the tile's first is its last (the stream is a circle)
#define NT_ITEM(R)                                                                                                    \
  inline void nt_item##R(__global const ushort* p, __global const uchar* const* ap, lptr kt, int c0, int* sum, \
      int* neg) { \
    ushort h[10];                                                                                                     \
    h[0] = intel_sub_group_block_read_us(p + (size_t)((c0 ? c0 : CHUNKS) * R - 1) * 32);                              \
    for (int c = c0; c < c0 + ITEM_CH; ++c) {                                                                         \
      nt_load(p + (size_t)c * R * 32, R, h);                                                                          \
      nt_chunk(h, R, c, ap, kt, sum, neg);                                                                            \
      h[0] = h[R];                                                                                                    \
    }                                                                                                                 \
  }
NT_ITEM(4)
NT_ITEM(5)
NT_ITEM(6)
NT_ITEM(7)
NT_ITEM(8)

#ifdef NT_MM
// ---- The same product for a prompt chunk, on the matrix units: an expert tile of up to 8 NG slots, its weights
// decoded once. An item is 16 rows of the tile, all columns: 16 steps decoded into registers (their dwords are the
// systolic layout as they are: four values deep, a lane a row), then a DPAS pair for every 8 slots, whose sums stay in
// registers to the end of the rows. act: the slots' int8 rows cut into pieces of 32 bytes, [piece][slot][32], so 8
// slots are one block read. sum: [slot][N] int, written, not added to. grid (groups * lws), local lws: 16 lanes
#ifndef NG
#define NG 8
#endif
inline __attribute__((always_inline)) void nt_dec16(__global const ushort* p, const int R, ushort* h, lptr kt,
    int8* w) {
#pragma unroll
  for (int k = 0; k < R; ++k) h[1 + k] = intel_sub_group_block_read_us(p + 32 * k);
  uint v[16];
#pragma unroll
  for (int s = 0; s < 16; ++s) {
    const ushort m = nt_scramble(NT_STATE(h, s, R));
    const uint n = (((uint)(ushort)(m >> 10) & 15u) * 0x00204081u) & 0x01010101u, e = nt_entry(m, kt) ^ (n * 255u);
    v[s] = ((e & 0x7F7F7F7Fu) + n) ^ (e & 0x80808080u);  // (+ 1 in the negated bytes, no carry between them)
  }
  h[0] = h[R];
  w[0] = (int8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
  w[1] = (int8)(v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_mm(__global const ushort* data, __global const int2* tab, __global const uint* book,
                    __global const int* tiles, __global const uchar* act, __global int* sum_out, __global int* sexp,
                    int N, int tpr, int S) {
  __local uint kt[4096];
  for (int i = get_local_id(0); i < 4096; i += get_local_size(0)) {
    const uint e = book[i >> 2], s = 8 * (i & 3);
    kt[i] = (e >> s) | (e << ((32 - s) & 31));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id(), nb = N / 16;
  for (int vi = get_sub_group_id() * ng + get_group_id(0); vi < tiles[0] * nb; vi += ng * nsg) {
    const int ti = vi / nb, b = vi % nb;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2], R = tab[e].y;
    __global const ushort* pb = data + ((size_t)tab[e].x + (size_t)(b / 2 * tpr) * CHUNKS * R) * 32 + (b & 1) * 16;
    if (b == 0)
      for (int t = lane; t < nr; t += 16) sexp[r0 + t] = e;
    int8 acc[NG];
#pragma unroll
    for (int g = 0; g < NG; ++g) acc[g] = 0;
    for (int k = 0; k < tpr; ++k) {
      __global const ushort* p = pb + (size_t)k * CHUNKS * R * 32;
      ushort h[10];
      h[0] = intel_sub_group_block_read_us(p + (size_t)(CHUNKS * R - 1) * 32);
      for (int c = 0; c < CHUNKS; ++c) {
        int8 w[2];
        switch (R) {
          case 4: nt_dec16(p + c * 4 * 32, 4, h, (lptr)kt, w); break;
          case 5: nt_dec16(p + c * 5 * 32, 5, h, (lptr)kt, w); break;
          case 6: nt_dec16(p + c * 6 * 32, 6, h, (lptr)kt, w); break;
          case 7: nt_dec16(p + c * 7 * 32, 7, h, (lptr)kt, w); break;
          default: nt_dec16(p + c * 8 * 32, 8, h, (lptr)kt, w); break;
        }
        const size_t pc = (size_t)(k * 18 + c * 2) * S + r0;
#pragma unroll
        for (int g = 0; g < NG; ++g)
          if (g * 8 < nr) {  // (uniform; a last group's rows past nr: other slots' or the buffer's slack, not written)
            const ushort8 a0 = intel_sub_group_block_read_us8((__global const ushort*)(act + (pc + g * 8) * 32));
            const ushort8 a1 = intel_sub_group_block_read_us8((__global const ushort*)(act + (pc + S + g * 8) * 32));
            acc[g] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(a0), w[0], acc[g]);
            acc[g] = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(a1), w[1], acc[g]);
          }
      }
    }
#pragma unroll
    for (int g = 0; g < NG; ++g) {
      const uint8 v = as_uint8(acc[g]);
      const uint q[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (g * 8 + i < nr) intel_sub_group_block_write((__global uint*)sum_out + (size_t)(r0 + g * 8 + i) * N + b * 16,
            q[i]);
    }
  }
}
#endif

#ifdef NT_TAIL
// The output head's trellis rows (rate NT_TAIL, one int8 vector): an item 32 rows, all their tiles. out[tok[row]] = the
// logit, soft-capped. rows: a multiple of 32. grid (groups * 1024), local (1024)
#define NT_CAT(a, b) a##b
#define NT_ITEMR(R) NT_CAT(nt_item, R)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void nt_tail(__global const ushort* data, __global const ushort* scale, __global const uint* book,
                      __global const uchar* act, __global const float* asc, __global const int* tok,
                          __global float* out,
                      int rows, int tpr, float cap, int oo) {
  __local uint kt[4096];
  for (int i = get_local_id(0); i < 4096; i += get_local_size(0)) {
    const uint e = book[i >> 2], s = 8 * (i & 3);
    kt[i] = (e >> s) | (e << ((32 - s) & 31));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id();
  for (int b = get_sub_group_id() * ng + get_group_id(0); b < rows / 32; b += ng * nsg) {
    int sum[1] = {0}, neg[1] = {0};
    for (int k = 0; k < tpr; ++k) {
      __global const ushort* p = data + (size_t)(b * tpr + k) * CHUNKS * NT_TAIL * 32;
      __global const uchar* ap[1] = {act + (size_t)k * TILE_B};
      for (int c0 = 0; c0 < CHUNKS; c0 += ITEM_CH) NT_ITEMR(NT_TAIL)(p, ap, (lptr)kt, c0, sum, neg);
    }
    const float sc = convert_float(as_half(intel_sub_group_block_read_us(scale + b * 32))) * NT_BOOK * asc[0];
    const float v = convert_float(sum[0] - neg[0]) * sc;
    out[oo + as_int(intel_sub_group_block_read((__global const uint*)tok + b * 32))] = cap * tanh(v / cap);
  }
}
#endif

// data: the layer's experts; tab: per expert its first 16-bit word / 32 and its rate; book: the codebook; tiles:
// moe.cl's list (the count, then expert, first slot, slots); stok: slot -> token; act: int8 rows of tpr * 576, a
// token's (by_slot 0: gate / up) or a slot's (1: down); sum: [slot][N] int; sexp: slot -> expert, written here. N rows,
// tpr tiles a row. grid (groups * 1024), local (1024)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void nt_mv(__global const ushort* data, __global const int2* tab, __global const uint* book,
                    __global const int* tiles, __global const int* stok, __global const uchar* act, int by_slot,
                    __global int* sum_out, __global int* sexp, int N, int tpr) {
  __local uint kt[4096];
  for (int i = get_local_id(0); i < 4096; i += get_local_size(0)) {
    const uint e = book[i >> 2], s = 8 * (i & 3);
    kt[i] = (e >> s) | (e << ((32 - s) & 31));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), tp = tpr * (CHUNKS / ITEM_CH), per = N / 32 * tp;
  const int end = tiles[0] * per, step = ng * nsg, lane = get_sub_group_local_id();
  // (the last, partial turn falls on every group, so on every Xe-core)
  for (int vi = get_sub_group_id() * ng + get_group_id(0); vi < end; vi += step) {
    const int ti = vi / per, q = vi % per, b = q / tp, k = q % tp / (CHUNKS / ITEM_CH), c0 = q % (CHUNKS / ITEM_CH)
        * ITEM_CH;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2], R = tab[e].y;
    __global const ushort* p = data + ((size_t)tab[e].x + (size_t)(b * tpr + k) * CHUNKS * R) * 32;
    __global const uchar* ap[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const int slot = r0 + min(t, nr - 1);
      ap[t] = act + ((size_t)(by_slot ? slot : stok[slot]) * tpr + k) * TILE_B;
      if (q == 0 && lane == 0) sexp[slot] = e;
    }
    int sum[TM], neg[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) sum[t] = neg[t] = 0;
    switch (R) {
      case 4: nt_item4(p, ap, (lptr)kt, c0, sum, neg); break;
      case 5: nt_item5(p, ap, (lptr)kt, c0, sum, neg); break;
      case 6: nt_item6(p, ap, (lptr)kt, c0, sum, neg); break;
      case 7: nt_item7(p, ap, (lptr)kt, c0, sum, neg); break;
      default: nt_item8(p, ap, (lptr)kt, c0, sum, neg); break;
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t >= nr) break;  // (uniform)
      atomic_fetch_add_explicit((volatile __global atomic_int*)sum_out + (size_t)(r0 + t) * N + b * 32 + lane,
                                sum[t] - neg[t], memory_order_relaxed);
    }
  }
}

#elif defined(ND)
// The blocks of the head worth computing: of n scores (nf_mv -DNF_PICK) the NB or so largest. list: how many, then
// their numbers. One work-group of 256
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nd_select(__global const float* pick, int n, __global int* list, int NB) {
  __local int hist[256], cnt;
  const int l = get_local_id(0), LS = get_local_size(0);
  hist[l] = 0;
  if (l == 0) cnt = 0;
  float mx = -INFINITY;
  for (int i = l; i < n; i += LS) mx = pick[i] < 1e29f ? fmax(mx, pick[i]) : mx;
  mx = work_group_reduce_max(mx);
  const float sc = 255.0f / fmax(mx, 1e-9f);
#define BIN(v) ((v) >= 1e29f ? 0 : clamp((int)((mx - (v)) * sc), 0, 255))
  for (int i = l; i < n; i += LS) atomic_inc(&hist[BIN(pick[i])]);
  barrier(CLK_LOCAL_MEM_FENCE);
  const int upto = work_group_scan_inclusive_add(hist[l]);
  const int last = work_group_reduce_max(upto <= NB ? l : 0);  // (the bins taken: 0 .. last)
  for (int i = l; i < n; i += LS)
    if (BIN(pick[i]) <= last) {
      const int s = atomic_inc(&cnt);
      if (s < NB) list[1 + s] = i;
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (l == 0) list[0] = min(cnt, NB);
}
// ---- The draft head's own launches (zero/engine_ntdraft.h): between nf_mv's products, whose inputs they leave as
// halves.
#define E_ 2304
#define NSG 36  // (sub-groups of 64 values)
inline float nd_sum(float v, __local float* red) {  // (the work-group's sum of each sub-group's v)
  if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float s = 0.0f;
  for (int k = 0; k < NSG; ++k) s += red[k];
  barrier(CLK_LOCAL_MEM_FENCE);
  return s;
}
#define ND_RD(p, i) as_float(intel_sub_group_block_read((__global const uint*)(p) + j * 64 + (i) * 16))
// The stream x += add, then a = RMS(x, w) as halves. FIRST: x is a step's input instead: the token's embedding e normed
// as the model does, a bias, and the state: st (the first step: ready), or with NEXT the last step's x normed with sw.
// grid = local = (36 * 16)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nd_in(__global float* x, __global const float* add, __global const float* w, __global half* a, float eps,
                    __global const float* e, __global const float* ew, __global const float* bias,
                        __global const float* st, float eeps) {
  __local float red[NSG];
  const int j = get_sub_group_id();
  float v[4], s = 0.0f;
#ifdef FIRST
  float u[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = ND_RD(e, i), s += v[i] * v[i];
  float n = rsqrt(nd_sum(sub_group_reduce_add(s), red) / (float)E_ + eeps);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = v[i] * n * ND_RD(ew, i) + ND_RD(bias, i);
#ifdef NEXT
  s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) u[i] = ND_RD(x, i), s += u[i] * u[i];
  n = rsqrt(nd_sum(sub_group_reduce_add(s), red) / (float)E_ + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += u[i] * n * ND_RD(st, i);
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] += ND_RD(st, i);
#endif
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = ND_RD(x, i) + ND_RD(add, i);
#endif
  s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s += v[i] * v[i];
    intel_sub_group_block_write((__global uint*)x + j * 64 + i * 16, as_uint(v[i]));
  }
#ifndef LAST
  s = rsqrt(nd_sum(sub_group_reduce_add(s), red) / (float)E_ + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    intel_sub_group_block_write_us((__global ushort*)a + j * 64 + i * 16, as_ushort(convert_half(v[i] * s * ND_RD(w,
        i))));
#endif
}
// The FFN's gate: a = silu(g) u, gu [2][F]. grid (F)
__kernel void nd_act(__global const float* gu, __global half* a, int F) {
  const int i = get_global_id(0);
  if (i >= F) return;
  const float g = gu[i];
  vstore_half(g / (1.0f + exp(-g)) * gu[F + i], i, a);
}
// One row's attention: 24 heads of 128 values on 8 heads of K and V (halves, [head][cap][128], a ring). q, k, v: the
// products' outputs one after another; q and k RMS-normed (qw, kw) and rotated to position pos; the row's own K and V
// join the cache there. Keys lo .. pos. A work-group a K / V head, its keys cut over PSG sub-groups, each part with a
// softmax of its own (largest score, sum, 3 x 128 values), put together at the end. a: the output projection's input,
// halves. grid (8 * PSG * 16), local (PSG * 16)
#ifndef PSG
#define PSG 32
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nd_attn(__global const float* qkv, __global const float* qw, __global const float* kw, int pos,
    float base, float eps,
                      __global half* kc, __global half* vc, int cap, int lo, __global half* a) {
  __local float rows[5][128], part[PSG][3 * 128], pm[PSG][3], pz[PSG][3];  // (rows: q 0-2, k, v)
  const int h = get_group_id(0), i = get_sub_group_id(), lane = get_sub_group_local_id();
#pragma unroll
  for (int r = i; r < 5; r += PSG) {
    __global const uint* p = (__global const uint*)qkv + (r < 3 ? (h * 3 + r) * 128 : 3072 + (r == 4 ? 1024 : 0) + h
        * 128);
    const float8 v0 = as_float8(intel_sub_group_block_read8(p));
    float v[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v0.s4, v0.s5, v0.s6, v0.s7};
    if (r < 4) {
      float s = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) s += v[k] * v[k];
      s = rsqrt(sub_group_reduce_add(s) / 128.0f + eps);
      __global const float* w = r < 3 ? qw : kw;
#pragma unroll
      for (int k = 0; k < 8; ++k) v[k] *= s * w[k * 16 + lane];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float th = (float)pos * pow(base, -2.0f * (float)(k * 16 + lane) / 128.0f), cs = cos(th), sn = sin(th);
        const float x = v[k], y = v[k + 4];
        v[k] = x * cs - y * sn, v[k + 4] = y * cs + x * sn;
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) rows[r][k * 16 + lane] = v[k];
    if (r >= 3) {
      __global half* c = (r == 3 ? kc : vc) + ((size_t)h * cap + pos % cap) * 128;
#pragma unroll
      for (int k = 0; k < 8; ++k) vstore_half(v[k], k * 16 + lane, c);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float q[3][8], acc[3][8], m[3], z[3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    m[r] = -INFINITY, z[r] = 0.0f;
#pragma unroll
    // (1 / sqrt(128))
    for (int k = 0; k < 8; ++k) q[r][k] = rows[r][k * 16 + lane] * 0.08838834764831845f, acc[r][k] = 0.0f;
  }
  const int n = pos + 1 - lo, len = ((n + PSG * 8 - 1) / (PSG * 8)) * 8, k0 = lo + i * len, k1 = min(k0 + len, pos + 1);
  for (int b = k0; b < k1; b += 8) {
    float s[3][8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int at = b + e;
      if (at < k1) {
        float kv[8];
        if (at < pos) {
          const half8 t = as_half8(intel_sub_group_block_read_us8((__global const ushort*)kc + ((size_t)h * cap
              + at % cap) * 128));
          const float8 f = convert_float8(t);
          kv[0] = f.s0, kv[1] = f.s1, kv[2] = f.s2, kv[3] = f.s3, kv[4] = f.s4, kv[5] = f.s5, kv[6] = f.s6, kv[7] =
              f.s7;
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) kv[k] = rows[3][k * 16 + lane];
        }
#pragma unroll
        for (int r = 0; r < 3; ++r) {
          float d = 0.0f;
#pragma unroll
          for (int k = 0; k < 8; ++k) d = mad(q[r][k], kv[k], d);
          s[r][e] = sub_group_reduce_add(d);
        }
      } else {
#pragma unroll
        for (int r = 0; r < 3; ++r) s[r][e] = -INFINITY;
      }
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      float mx = m[r];
#pragma unroll
      for (int e = 0; e < 8; ++e) mx = fmax(mx, s[r][e]);
      const float f = m[r] == -INFINITY ? 0.0f : exp(m[r] - mx);
      m[r] = mx, z[r] *= f;
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[r][k] *= f;
#pragma unroll
      for (int e = 0; e < 8; ++e) s[r][e] = exp(s[r][e] - mx), z[r] += s[r][e];
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int at = b + e;
      if (at < k1) {
        float vv[8];
        if (at < pos) {
          const float8 f = convert_float8(as_half8(intel_sub_group_block_read_us8((__global const ushort*)vc
              + ((size_t)h * cap + at % cap) * 128)));
          vv[0] = f.s0, vv[1] = f.s1, vv[2] = f.s2, vv[3] = f.s3, vv[4] = f.s4, vv[5] = f.s5, vv[6] = f.s6, vv[7] =
              f.s7;
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) vv[k] = rows[4][k * 16 + lane];
        }
#pragma unroll
        for (int r = 0; r < 3; ++r)
#pragma unroll
          for (int k = 0; k < 8; ++k) acc[r][k] = mad(s[r][e], vv[k], acc[r][k]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    if (lane == 0) pm[i][r] = m[r], pz[i][r] = z[r];
#pragma unroll
    for (int k = 0; k < 8; ++k) part[i][r * 128 + k * 16 + lane] = acc[r][k];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int g = i; g < 24; g += PSG) {  // (24 pieces of 16 values)
    const int r = g / 8;
    float mx = -INFINITY, zz = 0.0f, o = 0.0f;
    for (int p = 0; p < PSG; ++p) mx = fmax(mx, pm[p][r]);
    for (int p = 0; p < PSG; ++p) {
      const float f = pm[p][r] == -INFINITY ? 0.0f : exp(pm[p][r] - mx);
      zz += pz[p][r] * f, o += part[p][g * 16 + lane] * f;
    }
    intel_sub_group_block_write_us((__global ushort*)a + (h * 3 * 128 + g * 16), as_ushort(convert_half(o / zz)));
  }
}

#elif defined(NF_MV)
// ---- Matrices of 3-, 4- and 5-bit codes (the attention, the head's common rows), and small ones as int8, times one
// int8 vector a matrix. The codes index the levels of a normal distribution; they are read as 16-bit words, the words
// of 32 rows side by side: a lane is a row, 16 columns take `bits` words. Two codes at a time (three bits: four) are
// one lookup, which gives their levels as int8 (tab: the pairs of 4 bits, 256 words; of 5 bits, 1,024; the quadruples
// of 3 bits, 4,096), so four columns take two lookups and a DP4a: the kernel is there to be bound by memory.
// A matrix' columns are cut into KS parts, a sub-group each, added in local memory. desc: a matrix each, {first word /
// 32, first scale / 32, bits, columns a scale, its vector, its first output, blocks of 32 rows, first word / 32 of its
// low-rank factor A or -1}: out = codes x + A c (c [vector][32]: B x, nt_in's). HEAD: out[tok[row]], soft-capped.
#ifndef KS
#define KS 2
#endif
#ifndef NF_SG
#define NF_SG 16  // sub-groups a work-group
#endif
typedef __local const uchar* lptr;

// The code group of nb bits from bit o of the block, times 4 (a byte offset into a table of words): bits o .. o + nb -
// 1
#define NF_IDX(h, o, nb)                                                                                          \
  ((ushort)(((o) % 16 < 2 ? (ushort)((h)[(o) / 16] << (2 - (o) % 16))                                             \
             : (o) % 16 + (nb) <= 16                                                                              \
                 ? (ushort)((h)[(o) / 16] >> ((o) % 16 - 2))                                                      \
                 : (ushort)(((h)[(o) / 16] >> ((o) % 16 - 2)) | ((h)[(o) / 16 + 1] << (18 - (o) % 16)))) &        \
            (ushort)(((1 << (nb)) - 1) << 2)))
#define NF_AT(t, i) (*(__local const uint*)((t) + (i)))

// 128 columns: their words (8 a bit), then s[0], s[1] += the products of each half
inline __attribute__((always_inline)) void nf_block(__global const ushort* p, const int B, const uint* a, lptr t,
    int* s) {
  ushort h[65];
#pragma unroll
  for (int k = 0; k < B; ++k) {
    const ushort8 v = intel_sub_group_block_read_us8(p + k * 256);
    h[8 * k] = v.s0, h[8 * k + 1] = v.s1, h[8 * k + 2] = v.s2, h[8 * k + 3] = v.s3;
    h[8 * k + 4] = v.s4, h[8 * k + 5] = v.s5, h[8 * k + 6] = v.s6, h[8 * k + 7] = v.s7;
  }
#pragma unroll
  for (int q = 0; q < 32; ++q) {
    uint w;
    if (B == 8) w = as_uint((ushort2)(h[2 * q], h[2 * q + 1]));
    else if (B == 3) w = NF_AT(t, NF_IDX(h, 12 * q, 12));
    else w = NF_AT(t, NF_IDX(h, 4 * B * q, 2 * B)) | (NF_AT(t, NF_IDX(h, 4 * B * q + 2 * B, 2 * B)) << 16);
#pragma unroll
    for (int i = 0; i < NR; ++i) s[2 * i + q / 16] += dot_4x8packed_ss_int(w, sub_group_broadcast(a[i], q));
  }
}
#ifdef NF_POLY
// The levels of the 4- and 5-bit codes computed instead of looked up: a level is an odd function of z = code - (n - 1)
// / 2, z (c0 + c1 z^2 + c2 z^4 (+ c3 z^6)), to 0.1-0.6 % of the weights (the int8 levels of the tables: 0.6-0.7 %).
// Local memory serves only ~8 lookups a clock and core, which held the kernel at 3/4 of the memory's speed with its
// arithmetic mostly idle. A code's bits go straight into a half's mantissa: y = 1 + code / n, z = y - 1 - (n - 1) / 2
// n; the coefficients (z in units of n) come with the build. 32 rows an instruction; a partial sum for each column of
// four
#define NF_Y(h, B, c)                                                                                               \
  as_half((ushort)(((((B) * (c)) % 16 + (B) > 16                                                                     \
                         ? (ushort)(NF_SH((h)[(B) * (c) / 16], ((B) * (c)) % 16 - 10 + (B)) |                        \
                                    (ushort)((h)[(B) * (c) / 16 + 1] << (26 - (B) - ((B) * (c)) % 16)))              \
                         : NF_SH((h)[(B) * (c) / 16], ((B) * (c)) % 16 - 10 + (B))) &                                \
                    (ushort)(0x400 - (1 << (10 - (B))))) |                                                          \
                   (ushort)0x3C00))
#define NF_SH(v, n) ((n) >= 0 ? (ushort)((v) >> ((n) & 15)) : (ushort)((v) << (-(n) & 15)))
#ifdef NF_AF  // (the vectors as halves, not int8: the draft head's, which are not turned: act [input][row][K] half)
#define NF_AN 4
#define NF_ACT(r, q) sub_group_broadcast(ah[t][((q) * 4 + (r)) / 32], ((q) * 4 + (r)) % 32)
#else
#define NF_AN 1
#define NF_ACT(r, q) sub_group_broadcast(ah[t][r], q)
#endif
inline __attribute__((always_inline)) void nf_blockp(__global const ushort* p, const int B, const uint* a, half* s) {
  ushort h[42];
#pragma unroll
  for (int k = 0; k < B; ++k) {
    const ushort8 v = intel_sub_group_block_read_us8(p + k * 256);
    h[8 * k] = v.s0, h[8 * k + 1] = v.s1, h[8 * k + 2] = v.s2, h[8 * k + 3] = v.s3;
    h[8 * k + 4] = v.s4, h[8 * k + 5] = v.s5, h[8 * k + 6] = v.s6, h[8 * k + 7] = v.s7;
  }
  h[8 * B] = 0;
  half4 ah[NR];  // (lane q: columns 4 q .. 4 q + 3)
#ifdef NF_AF  // (element j: columns 32 j .. 32 j + 31)
#pragma unroll
  for (int t = 0; t < NR; ++t) ah[t] = ((const half4*)a)[t];
#else
#pragma unroll
  for (int t = 0; t < NR; ++t) ah[t] = convert_half4(as_char4(a[t]));
#endif
  const float4 cf = B == 4 ? (float4)(NF_P4) : (float4)(NF_P5);
  const int terms = B == 4 ? NF_TERMS : 4;
  const half c0 = (half)cf.s0, c1 = (half)cf.s1, c2 = (half)cf.s2, c3 = (half)cf.s3, zc = (half)(B == 4 ? 1.46875f
      : 1.484375f);
#pragma unroll
  for (int q = 0; q < 32; ++q)
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const half z = NF_Y(h, B, 4 * q + r) - zc, u = z * z;
      const half l = terms == 3 ? mad(mad(c2, u, c1), u, c0) : mad(mad(mad(c3, u, c2), u, c1), u, c0);
      const half lz = l * z;
      // (a row's partial sums: the even and the odd columns of each 64)
#pragma unroll
      for (int t = 0; t < NR; ++t) s[t * 4 + q / 16 * 2 + r % 2] = mad(lz, NF_ACT(r, q), s[t * 4 + q / 16 * 2 + r % 2]);
    }
}
#ifdef NF_AF
#define NF_ALOAD ((ushort4*)a)[t] = intel_sub_group_block_read_us4((__global const ushort*)ap + t * K + c * 128);
#else
#define NF_ALOAD a[t] = intel_sub_group_block_read((__global const uint*)(ap + t * K + c * 128));
#endif
#define NF_ROWSP(B)                                                                                                 \
  for (int c = c0; c < c1; ++c) {                                                                                   \
    half s[NR * 4];                                                                                                 \
    uint a[NR * 2];                                                                                                 \
    _Pragma("unroll") for (int i = 0; i < NR * 4; ++i) s[i] = 0;                                                    \
    _Pragma("unroll") for (int t = 0; t < NR; ++t) NF_ALOAD                                                         \
    nf_blockp(p + (size_t)c * 256 * B, B, a, s);                                                                    \
    float f0, f1;                                                                                                   \
    if (G == 128) f0 = f1 = convert_float(as_half(intel_sub_group_block_read_us(sp + c * 32)));                      \
    else {                                                                                                          \
      const ushort2 f = intel_sub_group_block_read_us2(sp + c * 64);                                                \
      f0 = convert_float(as_half(f.s0)), f1 = convert_float(as_half(f.s1));                                         \
    }                                                                                                               \
    _Pragma("unroll") for (int t = 0; t < NR; ++t)                                                                  \
      acc[t] += (convert_float(s[t * 4]) + convert_float(s[t * 4 + 1])) * f0 + (convert_float(s[t * 4 + 2]) \
          + convert_float(s[t * 4 + 3])) * f1; \
  }
#endif
#define NF_ROWS(B, tt)                                                                                              \
  for (int c = c0; c < c1; ++c) {                                                                                   \
    int s[NR * 2];                                                                                                  \
    uint a[NR];                                                                                                     \
    _Pragma("unroll") for (int i = 0; i < NR * 2; ++i) s[i] = 0;                                                    \
    _Pragma("unroll") for (int t = 0; t < NR; ++t) a[t] = intel_sub_group_block_read((__global const uint*)(ap + t * K \
        + c * 128)); \
    nf_block(p + (size_t)c * 256 * B, B, a, tt, s);                                                                 \
    if (G == 128) {                                                                                                 \
      const float f = convert_float(as_half(intel_sub_group_block_read_us(sp + c * 32)));                           \
      _Pragma("unroll") for (int t = 0; t < NR; ++t) acc[t] += convert_float(s[2 * t] + s[2 * t + 1]) * f;          \
    } else {                                                                                                        \
      const ushort2 f = intel_sub_group_block_read_us2(sp + c * 64);                                                \
      _Pragma("unroll") for (int t = 0; t < NR; ++t)                                                                \
        acc[t] += convert_float(s[2 * t]) * convert_float(as_half(f.s0)) + convert_float(s[2 * t + 1]) \
            * convert_float(as_half(f.s1)); \
    }                                                                                                               \
  }
#define NF_LEV(f) _Pragma("unroll") for (int t = 0; t < NR; ++t) acc[t] *= (f)

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void nf_mv(__global const ushort* data, __global const ushort* scale, __global const uint* tab,
                    __global const int8* desc, __global const uchar* act, __global const float* asc,
                    __global const float* lc, __global float* out, int K, int nm, float4 lev
#ifdef HEAD
                    , __global const int* tok, int oo, int nl
#endif
#ifdef NF_LIST
                    , __global const int* list
#endif
) {
  const int lid = get_local_id(0), lsz = get_local_size(0), sg = get_sub_group_id();
#if defined(NF_B4) && !defined(NF_POLY)
  __local uint t4[256];
  for (int i = lid; i < 256; i += lsz) t4[i] = tab[i];
#endif
#if defined(NF_B5) && !defined(NF_POLY)
  __local uint t5[1024];
  for (int i = lid; i < 1024; i += lsz) t5[i] = tab[256 + i];
#endif
#ifdef NF_B3
  __local uint t3[4096];
  for (int i = lid; i < 4096; i += lsz) t3[i] = tab[1280 + i];
#endif
#if KS > 1
  __local float part[NF_SG * NR][32];
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  int b = get_group_id(0) * (NF_SG / KS) + sg / KS, m = 0;
#ifdef NF_LIST  // (only these blocks: how many, then their numbers)
  if (b >= list[0]) return;
  b = list[1 + b];
#endif
#ifdef NF_PICK
  const int blk = b;
#endif
  const int ks = sg % KS, c0 = K / 128 * ks / KS;
  while (m < nm && b >= desc[m].s6) b -= desc[m].s6, ++m;  // (uniform)
#ifdef NF_PICK  // (the first NF_PICK groups of 128 columns only, but for the plain rows)
  const int c1 = desc[min(m, nm - 1)].s2 == 8 ? K / 128 : NF_PICK;
#else
  const int c1 = K / 128 * (ks + 1) / KS;
#endif
  float acc[NR];
#pragma unroll
  for (int t = 0; t < NR; ++t) acc[t] = 0.0f;
  const int8 d = desc[min(m, nm - 1)];
  if (m < nm) {
    const int G = d.s3, B = d.s2;
    __global const ushort* p = data + ((size_t)d.s0 + (size_t)b * (K / 16) * B) * 32;
    __global const ushort* sp = scale + ((size_t)d.s1 + (size_t)b * (K / G)) * 32;
    __global const uchar* ap = act + (size_t)d.s4 * NR * K;  // (act: [input][row][K])
#ifdef NF_B5
    if (B == 5) {
#ifdef NF_POLY
      NF_ROWSP(5)
#else
      NF_ROWS(5, (lptr)t5)
      NF_LEV(lev.s2);
#endif
    }
#endif
#ifdef NF_B3
    if (B == 3) {
      NF_ROWS(3, (lptr)t3)
      NF_LEV(lev.s0);
    }
#endif
#ifdef NF_B4
    if (B == 4) {
#ifdef NF_POLY
      NF_ROWSP(4)
#else
      NF_ROWS(4, (lptr)t4)
      NF_LEV(lev.s1);
#endif
    }
#endif
    if (B == 8) {
      NF_ROWS(8, (lptr)0)
    }
  }
#if KS > 1
#pragma unroll
  for (int t = 0; t < NR; ++t) intel_sub_group_block_write((__local uint*)part[sg * NR + t], as_uint(acc[t]));
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ks != 0 || m >= nm) return;
#pragma unroll
  for (int k = 1; k < KS; ++k)
#pragma unroll
    for (int t = 0; t < NR; ++t) acc[t] += as_float(intel_sub_group_block_read((__local const uint*)part[(sg + k) * NR
        + t]));
#else
  if (m >= nm) return;
#endif
#pragma unroll
  for (int t = 0; t < NR; ++t) acc[t] *= asc[d.s4 * NR + t];
#ifdef NF_LR
  if (d.s7 >= 0) {
    __global const ushort* ar = data + ((size_t)d.s7 + (size_t)b * 32) * 32;
    uint c[NR];
#pragma unroll
    // (lane k: c[k])
    for (int t = 0; t < NR; ++t) c[t] = intel_sub_group_block_read((__global const uint*)(lc + (d.s4 * NR + t) * 32));
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
      const half8 v = as_half8(intel_sub_group_block_read_us8(ar + k * 32));
      const float f[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int t = 0; t < NR; ++t) acc[t] += f[i] * as_float(sub_group_broadcast(c[t], k + i));
    }
  }
#endif
#ifdef NF_PICK  // (out [block]: its best row by those columns; the plain rows' blocks 1e30: always taken)
  const int id = as_int(intel_sub_group_block_read((__global const uint*)tok + d.s5 + b * 32));
  const float best = d.s2 == 8 ? 1e30f : sub_group_reduce_max(id < nl ? acc[0] : -INFINITY);
  if (get_sub_group_local_id() == 0) out[blk] = best;
// (out: one ulong, the best logit so far and its token, the lower token first when equal; zero before)
#elif defined(NF_ARG)
  const int id = as_int(intel_sub_group_block_read((__global const uint*)tok + d.s5 + b * 32));
  const float best = sub_group_reduce_max(id < nl ? acc[0] : -INFINITY);
  const uint tk = sub_group_reduce_min(id < nl && acc[0] == best ? (uint)id : 0xFFFFFFFFu);
  const uint key = as_uint(best) ^ (best < 0.0f ? 0xFFFFFFFFu : 0x80000000u);  // (in the floats' order)
  // (out[2]: the sum of all rows' exponentials, for the best token's probability)
  const float es = sub_group_reduce_add(id < nl ? exp(HEAD * tanh(acc[0] / HEAD)) : 0.0f);
  if (get_sub_group_local_id() == 0) {
    atom_max((volatile __global ulong*)out, ((ulong)key << 32) | (0xFFFFFFFFu - tk));
    atomic_fetch_add_explicit((volatile __global atomic_float*)out + 2, es, memory_order_relaxed);
  }
#elif defined(HEAD)
  const int id = as_int(intel_sub_group_block_read((__global const uint*)tok + d.s5 + b * 32));
#pragma unroll
  for (int t = 0; t < NR; ++t) out[oo + t * nl + id] = HEAD * tanh(acc[t] / HEAD);
#elif NR == 1
  intel_sub_group_block_write((__global uint*)(out + d.s5 + b * 32), as_uint(acc[0]));
#else
  // (a matrix' outputs: [8 rows][its rows], from 8 times its first output on. d.s7 < -1: only -d.s7 of its rows, filled
  //  up to 32 in the file: written one by one, the next row's outputs lie behind them)
  const int nr = d.s7 < -1 ? -d.s7 : d.s6 * 32;
#pragma unroll
  for (int t = 0; t < NR; ++t) {
    __global float* o = out + (size_t)d.s5 * 8 + t * nr + b * 32;
    if (d.s7 >= -1) intel_sub_group_block_write((__global uint*)o, as_uint(acc[t]));
    else if (b * 32 + (int)get_sub_group_local_id() < nr) o[get_sub_group_local_id()] = acc[t];
  }
#endif
}

#elif defined(NT_ROWS)
// row i's of eight values
inline float nt_of8(float8 t, int i) {
  const float4 a = select(t.lo, t.hi, (int4)(-(i >= 4)));
  const float2 b = select(a.lo, a.hi, (int2)(-((i & 3) >= 2)));
  return select(b.x, b.y, i & 1);
  // ---- One token's K and V through their short convolutions and norms into the cache, and Q's and the relative
  // weights'
}
// norms: ops_inkling.cl's ink_conv1x2 and ink_rows_kv in one launch. A work-group a head: 0 .. H - 1 its query (D 128
// values) and its NREL relative weights, then the HKV heads of K, then of V. grid (128 * (H + 2 HKV), NR), local (128,
// 1). NR rows: a row's position is at + t, its tau tau[t]; the convolutions' inputs are kept in ksv / vsv
// [row][channels]
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_rows(__global const float* k0, __global const float* kw, __global const float* kd, __global float* ks,
                      __global const float* v0, __global const float* vw, __global const float* vd, __global float* vs,
                      int has_dyn, float cscale, __global float* q, __global float* rr, __global const float* qsc,
                      __global const float* rsc, float qthr, float rthr, float8 taus, int H, int HKV, int NREL,
                          float eps,
                      __global half* kc, __global half* vc, int cap, int at
                      , __global float* ksv, __global float* vsv, int nr) {
  __local float red[8 * 16];
#ifdef KV8
  __local float redm[8];
#endif
  const int g = get_group_id(0), l = get_local_id(0), j = get_sub_group_id(), lane = get_sub_group_local_id();
  const int row = get_group_id(1), c0 = j * 16;
  const float tau = nt_of8(taus, row);
  q += (size_t)row * H * 128, rr += (size_t)row * H * NREL, at = (at + row) % cap;
  const int isq = g < H, isv = g >= H + HKV, h = isq ? g : isv ? g - H - HKV : g - H, C = HKV * 128;
  float a, b = 0.0f;
  if (isq) {
    a = as_float(intel_sub_group_block_read((__global const uint*)q + h * 128 + c0))
        * as_float(intel_sub_group_block_read((__global const uint*)qsc + h * 128 + c0));
    if (j == 0) b = select(0.0f, rr[h * NREL + min(lane, NREL - 1)] * rsc[h * NREL + min(lane, NREL - 1)],
        (int)(lane < NREL));
  } else {
    float now;
    a = nt_conv16(isv ? v0 : k0, row, nr, isv ? vw : kw, (isv ? vd : kd) + (row * HKV + h) * 4, has_dyn, isv ? vs : ks,
        h * 128 + c0, C, cscale, &now);
    if (nr > 1) intel_sub_group_block_write((__global uint*)(isv ? vsv : ksv) + (size_t)row * C + h * 128 + c0,
        as_uint(now));
  }
  const float sa = sub_group_reduce_add(a * a), sb = sub_group_reduce_add(b * b);
  intel_sub_group_block_write((__local uint*)(red + j * 16), as_uint(select(select(0.0f, sb, (int)(lane == 1)), sa,
      (int)(lane == 0))));
  barrier(CLK_LOCAL_MEM_FENCE);
  float t = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) t += as_float(intel_sub_group_block_read((__local const uint*)(red + i * 16)));
  const float ta = sub_group_broadcast(t, 0), tb = sub_group_broadcast(t, 1);
  // (V: an RMS norm; the others scaled down to a length of at most the threshold, Q's and the relative weights' times
  //  tau)
  a *= select(clamp(native_divide(qthr, native_sqrt(ta) + 1e-6f), 0.0f, 1.0f) * select(1.0f, tau, isq), native_rsqrt(ta
      * (1.0f / 128.0f) + eps), isv);
  if (isq) {
    intel_sub_group_block_write((__global uint*)q + h * 128 + c0, as_uint(a));
    if (j == 0 && lane < NREL) rr[h * NREL + lane] = b * clamp(native_divide(rthr, native_sqrt(tb) + 1e-6f), 0.0f, 1.0f)
        * tau;
  } else {
#ifdef KVROWS  // (as rows [row][channels] of floats in kc / vc: nt_kv8 of neutrino_a.cl puts them into the cache)
    intel_sub_group_block_write((__global uint*)(isv ? vc : kc) + (size_t)row * C + h * 128 + c0, as_uint(a));
#elif defined(KV8)  // (int8 with a scale, neutrino_a.cl's cache)
    const float mx = sub_group_reduce_max(fabs(a));
    if (lane == 0) redm[j] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float8 ma = vload8(0, redm);
    const float4 mb = fmax(ma.lo, ma.hi);
    const float m = fmax(fmax(mb.x, mb.y), fmax(mb.z, mb.w));
    const uchar qv = as_uchar(convert_char_sat_rte(m > 0.0f ? a * (127.0f / m) : 0.0f));
    __global uchar* cb = (__global uchar*)(isv ? vc : kc);
    const size_t blk = ((size_t)h * (cap / 16) + at / 16) * 2048;
    // (V: VAT there)
    cb[blk + (isv ? (l / 16 * 4 + at % 16 / 4) * 64 + l % 16 * 4 + at % 4 : (l / 4 * 16 + at % 16) * 4 + l % 4)] = qv;
    if (l == 0) ((__global float*)(cb + (size_t)HKV * cap * 128))[(size_t)h * cap + at] = m / 127.0f;
#else
    vstore_half(a, ((size_t)h * cap + at) * 128 + l, isv ? vc : kc);
#endif
  }
}

#elif defined(NT_OIN)
// ---- One token's attention put together from its chunks of keys (ops_inkling.cl's ink_attn_merge: part [head][chunk]
// {largest score, sum, 128 values}, from the zero sink logit; the sigmoid gate), then turned (3 blocks of 1,024) and
// quantized for the output projection, with LR its low-rank correction's inner products. 48 sub-groups of 64 values.
// grid (48 * 16, NR), local (48 * 16, 1)
#define NSG 48
#define NCOL 3072
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_oin(__global const float* part, __global const float* gate, int nch, __global const uint* rot,
                     __global uchar* aq, __global float* asc, __global const uint* bl, __global const float* bs,
                     __global float* lc) {
  __local float tr[NCOL], red[NSG * 32];
  __local uchar bytes[NSG][64];
  const int j = get_sub_group_id(), lane = get_sub_group_local_id(), h = j / 2, d = (j & 1) * 64, row = get_group_id(1);
  part += (size_t)row * (NSG / 2) * nch * 130, gate += (size_t)row * NCOL, aq += (size_t)row * NCOL, asc += row, lc +=
      row * 32;
  float x[4], mm = 0.0f, zz = 1.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = 0.0f;
  // (the largest score of all chunks first, 16 of their heads a load, then each chunk's weight, and four chunks' values
  //  asked for before the first is waited for. Added in the chunks' order, an empty one as zeros: the same sums however
  //  many empty chunks a pass over several rows has beside a row's own)
  part += (size_t)h * nch * 130;
  __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < nch; k += 16) {
    const float2 e = vload2(0, part + (size_t)min(k + lane, nch - 1) * 130);
    mm = fmax(mm, sub_group_reduce_max(select(0.0f, e.x, (int)(e.y != 0.0f))));
  }
  zz = native_exp(-mm);
  __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < nch; k += 16) {
    const float2 e = vload2(0, part + (size_t)min(k + lane, nch - 1) * 130);
    const float w = select(0.0f, native_exp(e.x - mm), (int)((e.y != 0.0f) & (k + lane < nch))), wz = w * e.y;
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < min(16, nch - k); c += 4) {
      float4 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = as_float4(intel_sub_group_block_read4((__global const uint*)(part
          + (size_t)min(k + c + i, nch - 1) * 130 + 2 + d)));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = intel_sub_group_shuffle(w, c + i);
        zz += intel_sub_group_shuffle(wz, c + i);
        x[0] = mad(v[i].s0, a, x[0]), x[1] = mad(v[i].s1, a, x[1]), x[2] = mad(v[i].s2, a, x[2]), x[3] = mad(v[i].s3, a,
            x[3]);
      }
    }
  }
  {
    const float4 g = as_float4(intel_sub_group_block_read4((__global const uint*)(gate + j * 64)));
    const float iz = native_recip(zz);
    x[0] *= iz * native_recip(1.0f + native_exp(-g.s0)), x[1] *= iz * native_recip(1.0f + native_exp(-g.s1));
    x[2] *= iz * native_recip(1.0f + native_exp(-g.s2)), x[3] *= iz * native_recip(1.0f + native_exp(-g.s3));
  }
  {
    const uint2 sg = vload2(0, rot + j * 2);  // (the signs, a bit a column)
    x[0] = as_float(as_uint(x[0]) ^ ((sg.x >> lane) << 31)), x[1] = as_float(as_uint(x[1]) ^ ((sg.x >> (16 + lane))
        << 31));
    x[2] = as_float(as_uint(x[2]) ^ ((sg.y >> lane) << 31)), x[3] = as_float(as_uint(x[3]) ^ ((sg.y >> (16 + lane))
        << 31));
  }
#pragma unroll
  for (int s = 1; s < 16; s <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = intel_sub_group_shuffle_xor(x[i], s);
      x[i] = (lane & s) ? o - x[i] : x[i] + o;
    }
#pragma unroll
  for (int s = 1; s < 4; s <<= 1)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if ((i & s) == 0) {
        const float a = x[i], b = x[i + s];
        x[i] = a + b, x[i + s] = a - b;
      }
#pragma unroll
  for (int i = 0; i < 4; ++i) intel_sub_group_block_write((__local uint*)(tr + j * 64 + i * 16), as_uint(x[i]));
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const float* Q = (__global const float*)(rot + NCOL / 32) + j / 16 * 3;
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = 0.0f;
  for (int k = 0; k < NSG; ++k) {
    const float f = popcount((j & 15) & (k & 15)) & 1 ? -Q[k / 16] : Q[k / 16];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] += f * as_float(intel_sub_group_block_read((__local const uint*)(tr + k * 64 + i
        * 16)));
  }
  float am = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) am = fmax(am, fabs(x[i]));
  red[j] = sub_group_reduce_max(am);
  barrier(CLK_LOCAL_MEM_FENCE);
  am = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) am = fmax(am, as_float(intel_sub_group_block_read((__local const uint*)(red + k * 16))));
  am = sub_group_reduce_max(am);
  const float inv = am > 0.0f ? 127.0f / am : 0.0f, sc = am / 127.0f / 32.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) bytes[j][i * 16 + lane] = as_uchar(convert_char_sat_rte(x[i] * inv));
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  const uint dw = intel_sub_group_block_read((__local const uint*)bytes[j]);
  intel_sub_group_block_write((__global uint*)aq + j * 16, dw);
  if (get_local_id(0) == 0) asc[0] = sc;
#ifdef LR
  int s[2] = {0, 0};
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    __global const uint* bp = bl + ((size_t)g * (NCOL / 4) + j * 16) * 16;
    const uint8 b0 = intel_sub_group_block_read8(bp), b1 = intel_sub_group_block_read8(bp + 128);
    const uint b[16] = {b0.s0, b0.s1, b0.s2, b0.s3, b0.s4, b0.s5, b0.s6, b0.s7, b1.s0, b1.s1, b1.s2, b1.s3, b1.s4,
        b1.s5, b1.s6, b1.s7};
#pragma unroll
    for (int e = 0; e < 16; ++e) s[g] += dot_4x8packed_ss_int(b[e], sub_group_broadcast(dw, e));
  }
  barrier(CLK_LOCAL_MEM_FENCE);  // (red is read above)
#pragma unroll
  for (int g = 0; g < 2; ++g) red[j * 32 + g * 16 + lane] = convert_float(s[g]);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (j < 2) {
    float z = 0.0f;
    for (int k = 0; k < NSG; ++k) z += red[k * 32 + j * 16 + lane];
    lc[j * 16 + lane] = z * bs[j * 16 + lane] * sc;
  }
#endif
}

#elif defined(NT_FRONT)
// ---- One token: everything between a layer's large products, in one launch (Inkling 2's own steps, ops_inkling.cl's
// ink_mix, ink_rms2, ink_ctrl_*, ink_rmsnorm, ink_conv1k, moe.cl's moe_route1, then nt_in's rotation). A work-group of
// 36 sub-groups holds one row of 2,304 values, 64 a sub-group (NV 4 registers of 16 lanes), and passes partial sums
// through local memory: about 20 launches of a few microseconds each before.
// Attention inputs (no FFN): work-group j of up to 3 makes input j: the depth mix (NS states, the stream the last;
// query j of nq), its controller with the bank's message j (NB bank states; 0: none), the norm's weight, the rotation,
// int8.
// FFN: the attention's output through its convolution into the stream (PUSH: a block's first layer, the old stream
// pushed), the mix, controller 3, the norm, the router and its choice of NU experts, the rotation, int8.
#if 2 * (NS + NB) > 16
#error "nt_front: more states than a register has lanes for"
#endif
#define NSG 36
#define NV 4
#define NW 64
#define NCOL 2304
#define NQ 9
#ifndef FR_RU
#define FR_RU 4
#endif
#ifdef FR_TS
inline uint fr_clock(void) {
  uint t;
  __asm__ volatile("mov (M1_NM, 16) %0(0,0)<1> %%tsc(0,0)<0;1,0>\n" : "=rw"(t));
  return t;
}
#endif
typedef __global const float* gfp;
typedef __global const uint* gup;
#ifdef FR_HELP
// 512 bytes at p asked for into the big cache alone, nothing waits for them (uncached in the core's own: another core
// reads them)
inline void fr_ask(__global const void* p) {
  ulong a = sub_group_broadcast((ulong)p, 0);
  __asm__ volatile("lsc_load.ugm.uc.ca (M1_NM, 1) %%null:d64x64t flat[%0]:a64\n" ::"rw"(a));
}
#endif

// R registers a sub-group summed over the work-group (lanes from `mx` on: the largest instead, register 0)
#define FR_SUM(v, R, mx)                                                                                           \
  {                                                                                                                \
    FR_UNROLL for (int i = 0; i < (R); ++i)                                                                        \
        intel_sub_group_block_write((__local uint*)(red + (i * NSG + j) * 16), as_uint((v)[i]));                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                  \
    float fr_s[R], fr_m = -INFINITY;                                                                               \
    FR_UNROLL for (int i = 0; i < (R); ++i) {                                                                      \
      fr_s[i] = 0.0f;                                                                                              \
      FR_UNROLL for (int k = 0; k < NSG; k += 4) {                                                                 \
        const float4 q_ = as_float4(intel_sub_group_block_read4((__local const uint*)(red + (i * NSG + k) * 16))); \
        fr_s[i] += q_.s0 + q_.s1 + q_.s2 + q_.s3;                                                                  \
        if (i == 0) fr_m = fmax(fr_m, fmax(fmax(q_.s0, q_.s1), fmax(q_.s2, q_.s3)));                               \
      }                                                                                                            \
    }                                                                                                              \
    FR_UNROLL for (int i = 0; i < (R); ++i) (v)[i] = fr_s[i];                                                      \
    if (lane >= (mx)) (v)[0] = fr_m;                                                                               \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                  \
  }
// The same in two steps: sub-group i sums register i of all, then every one reads the R sums (all-to-all: 36 R reads
// each)
#define FR_SUM2(v, R)                                                                                              \
  {                                                                                                                \
    FR_UNROLL for (int i = 0; i < (R); ++i)                                                                        \
        intel_sub_group_block_write((__local uint*)(red + (i * NSG + j) * 16), as_uint((v)[i]));                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                  \
    if (j < (R)) {                                                                                                 \
      float s_ = 0.0f;                                                                                             \
      FR_UNROLL for (int k = 0; k < NSG; k += 4) {                                                                 \
        const float4 q_ = as_float4(intel_sub_group_block_read4((__local const uint*)(red + (j * NSG + k) * 16))); \
        s_ += q_.s0 + q_.s1 + q_.s2 + q_.s3;                                                                       \
      }                                                                                                            \
      intel_sub_group_block_write((__local uint*)(red2 + j * 16), as_uint(s_));                                    \
    }                                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                  \
    FR_UNROLL for (int i = 0; i < (R); ++i) (v)[i] = as_float(intel_sub_group_block_read((__local const uint*)(red2 \
        + i * 16))); \
  }
#define FR_UNROLL _Pragma("unroll")
#define FR_LOAD(d, p) FR_UNROLL for (int i = 0; i < NV; ++i) (d)[i] = as_float(intel_sub_group_block_read((gup)(p) + j \
    * NW + i * 16))
inline float fr_dot(const float* a, const float* b) {
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < NV; ++i) s += a[i] * b[i];
  return sub_group_reduce_add(s);
}
inline float fr_max(const float* a) {
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < NV; ++i) s = fmax(s, fabs(a[i]));
  return sub_group_reduce_max(s);
}
// tanh without jumps (OpenCL's: ~50 instructions and 7 jumps each; to 1e-7 of 1, not of the value)
inline float fr_tanh(float x) {
  const float e = native_exp(-2.0f * clamp(x, -20.0f, 20.0f));
  return (1.0f - e) * native_recip(1.0f + e);
}
// n of at most N states' squares (lane o + s of t) and dot products (lane o + N + s) -> their weights, softmax of the
// scores (0 for the ones that are not there)
inline void fr_mix(float t, int o, const int N, int n, float* w) {
  // (state s in lane s: one by one it was 600 instructions with 40 jumps)
  const uint l = get_sub_group_local_id();
  const bool in = l < (uint)n;
  const float rs = native_rsqrt(intel_sub_group_shuffle(t, (o + l) & 15) * (1.0f / NCOL) + 1e-6f);
  // (48: NCOL's root)
  const float v = select(-INFINITY, intel_sub_group_shuffle(t, (o + N + l) & 15) * rs * (1.0f / 48.0f), (int)in);
  const float e = select(0.0f, native_exp(v - sub_group_reduce_max(v)), (int)in);
  const float x = e * native_recip(sub_group_reduce_add(e)) * rs;
#pragma unroll
  for (int s = 0; s < N; ++s) w[s] = sub_group_broadcast(x, s);
}
// 64 values of the sub-group as int8 (times inv), four a dword, the 16 dwords in the lanes (b: 64 bytes of its own)
inline uint fr_pack(const float* v, float inv, __local uchar* b) {
#pragma unroll
  for (int i = 0; i < NV; ++i) b[i * 16 + get_sub_group_local_id()] = as_uchar(convert_char_sat_rte(v[i] * inv));
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  return intel_sub_group_block_read((__local const uint*)b);
}
// 16 dwords d times int8 rows, 64 rows side by side [16][64 rows]: the rows' sums, 16 a register
inline void fr_i8(gup p, uint d, int* s) {
#pragma unroll
  for (int i = 0; i < 4; ++i) s[i] = 0;
#pragma unroll
  for (int u = 0; u < 16; ++u) {
    const uint4 w = intel_sub_group_block_read4(p + u * 64);
    const uint a = sub_group_broadcast(d, u);
    s[0] += dot_4x8packed_ss_int(w.s0, a), s[1] += dot_4x8packed_ss_int(w.s1, a);
    s[2] += dot_4x8packed_ss_int(w.s2, a), s[3] += dot_4x8packed_ss_int(w.s3, a);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_front(
    // the states: blocks [NS - 1 (- 1 with PUSH)] bstride apart, the stream; the mix's queries; the bank and its
    // queries
    gfp blocks, long bstride, __global float* cur, gfp query, int nq, gfp bank, gfp bank_out, gfp msg_q,
    gup ctrl,  // the controllers' matrices as int8, one after another (engine_neutrino.h nt_load_ctrl)
    gfp w0, gfp w1, gfp w2, gup rot, __global uchar* aq, __global float* asc, gup bl, gfp bs, __global float* lc,
    int4 cnt  // (the states there are, of at most NS; the bank's, of at most NB; push; the rows, + 256 times how far
              //  apart the inputs' first rows lie in aq, asc and lc)
#ifdef FFN
    , gfp ao, gfp cw, __global float* cstate, float cscale, __global float* keep, __global float* chain, int mode,
        gfp old,
    __global const ushort* router, gfp ebias, gfp escale, __global int* tiles, __global int* stok, __global float* swt,
    __global int* minv, float drop
#endif
) {
  __local float red[NSG * 16 * 9], red2[16 * 9], tr[NCOL];
  __local uchar bytes[NSG][64];
#ifdef FFN
  __local int best_i[NU];
  __local float best_p[NU];
#endif
  const int j = get_sub_group_id(), lane = get_sub_group_local_id();
#ifdef FR_TS  // (a measurement: the cycle counter at each step, sub-group FR_TS's)
#define TS(n) if (j == FR_TS && lane == 0 && get_group_id(1) == 0) ((__global uint*)lc)[128 + (n)] = fr_clock();
#else
#define TS(n)
#endif
  TS(0)
  const int ns = cnt.s0, nb = cnt.s1, push = cnt.s2, nr = cnt.s3 & 255, rs = cnt.s3 >> 8;
#ifdef FFN
  const int r = 0, c = 3, row = get_group_id(1);
#else
  const int r = get_group_id(1) / nr, c = r, row = get_group_id(1) % nr;  // (input by input, its rows)
#endif
  blocks += (size_t)row * NCOL, cur += (size_t)row * NCOL, bank += (size_t)row * NCOL, bank_out += (size_t)row * NCOL;
  aq += (size_t)row * NCOL, asc += row, lc += row * 32;
#ifdef FFN
  keep += (size_t)row * NCOL, chain += (size_t)row * NCOL, old += (size_t)row * NCOL;
#endif
#ifdef FR_HELP
  // (helpers: the controllers' and the router's matrices, 0.6 - 0.9 MB, all pass through the one Xe-core of this
  //  work-group; FR_HELP more groups on the idle ones bring them from memory into the big cache meanwhile)
  if (get_group_id(0) > 0) {
    const int q = (get_group_id(0) - 1) * NSG + j, nq_ = (get_num_groups(0) - 1) * NSG;
#if NB > 0
    for (int b = q; b < NSG * 4 * (1024 + 64) / 128; b += nq_) fr_ask(ctrl + (size_t)c * (NSG * 4 * (1024 + 64)) + b
        * 128);
#endif
#ifdef FFN
    for (int b = q; b < NSG * (2048 + 128) / 128; b += nq_) fr_ask((gup)router + b * 128);
#endif
    return;
  }
#endif
  float x[NV];
// (the small buffers needed later asked for now: each lies in a page of its own, a long wait at its first use)
#ifdef FR_EARLY
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable
  {
#ifdef FFN
    intel_sub_group_block_prefetch_ui4((gup)ao + (size_t)row * NCOL + j * NW);
    intel_sub_group_block_prefetch_ui8((gup)cw + j * NW * 4), intel_sub_group_block_prefetch_ui8((gup)cw + j * NW * 4
        + 128);
    intel_sub_group_block_prefetch_ui8((gup)cstate + j * NW * 3), intel_sub_group_block_prefetch_ui4((gup)cstate + j
        * NW * 3 + 128);
#endif
    intel_sub_group_block_prefetch_ui4((gup)cur + j * NW);
    if (ns > 0) intel_sub_group_block_prefetch_ui4((gup)query + min(r, nq - 1) * NCOL + j * NW);
    for (int s = 0; s < ns - 1; ++s) intel_sub_group_block_prefetch_ui4((gup)blocks + s * bstride + j * NW);
#if NB > 0
    intel_sub_group_block_prefetch_ui4((gup)msg_q + c * NCOL + j * NW), intel_sub_group_block_prefetch_ui4((gup)bank_out
        + j * NW);
    for (int s = 0; s < nb - 1; ++s) intel_sub_group_block_prefetch_ui4((gup)bank + s * bstride + j * NW);
#endif
    intel_sub_group_block_prefetch_ui4((gup)(r == 0 ? w0 : r == 1 ? w1 : w2) + j * NW);
#ifdef FFN
    if (j < 8) intel_sub_group_block_prefetch_ui((gup)ebias + j * 16), intel_sub_group_block_prefetch_ui((gup)escale + j
        * 16);
#endif
#if NB > 0
    intel_sub_group_block_prefetch_ui((gup)ctrl + (size_t)c * (NSG * 4 * (1024 + 64)) + j * 4 * (1024 + 64));
#endif
#ifdef FFN
    intel_sub_group_block_prefetch_ui((gup)router + j * (2048 + 128));
#endif
    if (j == 0) intel_sub_group_block_prefetch_ui8(rot);
  }
#endif
// (the controllers' and the router's matrices asked for at once: all of them pass through this one Xe-core)
#ifdef FR_PF
#pragma OPENCL EXTENSION cl_intel_subgroup_buffer_prefetch : enable
#if NB > 0
  {
    gup cp = ctrl + (size_t)c * (NSG * 4 * (1024 + 64)) + j * 4 * (1024 + 64);
#pragma unroll
    for (int i = 0; i < 34; ++i) intel_sub_group_block_prefetch_ui8(cp + i * 128);
  }
#endif
#ifdef FFN
#ifdef FR_R8
#pragma unroll
  for (int i = 0; i < 17; ++i) intel_sub_group_block_prefetch_ui8((gup)router + j * (2048 + 128) + i * 128);
#else
#pragma unroll
  for (int i = 0; i < 32; ++i) intel_sub_group_block_prefetch_ui8((gup)router + j * NW * 64 + i * 128);
#endif
#endif
#endif
#ifdef FFN
  {  // (the convolution of each of its channels, the stream moved on; push: the old stream to its block first.
     //  nt_conv16's sums, 64 channels: every load asked for before the first is waited for)
    float4 cv[NV];
    float3 cs[NV];
    float ax[4][NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) cv[i] = vload4(j * NW + i * 16 + lane, cw), cs[i] = vload3(j * NW + i * 16 + lane,
        cstate);
#pragma unroll
    for (int k = 0; k < 4; ++k) FR_LOAD(ax[k], ao + max(row - 3 + k, 0) * NCOL);
    FR_LOAD(x, cur);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      // (the inputs 3, 2, 1 rows back: the state's for what lies before row 0)
      // (select(): with ?: each was a jump)
      const float b3 = select(select(select(cs[i].s2, cs[i].s1, (int)(row == 1)), cs[i].s0, (int)(row == 0)), ax[0][i],
          (int)(row >= 3));
      const float b2 = select(select(cs[i].s2, cs[i].s1, (int)(row == 0)), ax[1][i], (int)(row >= 2));
      const float b1 = select(cs[i].s2, ax[2][i], (int)(row >= 1)), b0 = ax[3][i];
      const float o = (b0 + mad(cv[i].s3, b0, mad(cv[i].s2, b1, mad(cv[i].s1, b2, cv[i].s0 * b3)))) * cscale;
      x[i] = select(x[i], 0.0f, push) + o;
      cs[i] = (float3)(cs[i].s1, cs[i].s2, b0);
    }
    if (nr == 1)
#pragma unroll
      for (int i = 0; i < NV; ++i) vstore3(cs[i], j * NW + i * 16 + lane, cstate);
    if (push && mode >= 2) {
      float kv[NV];
      FR_LOAD(kv, keep);
#pragma unroll
      for (int i = 0; i < NV; ++i) intel_sub_group_block_write((__global uint*)chain + j * NW + i * 16, as_uint(kv[i]));
    }
  }
#else
  FR_LOAD(x, cur);
#endif
#if NS > 0 || NB > 0
  float st[NS + 1][NV], bk[NB + 1][NV], t = 0.0f;
#if NS > 0
  if (ns > 0) {  // (state ns - 1 is the stream; with push, ns - 2 the old one, its block not written yet)
    float qv[NV];
    FR_LOAD(qv, query + min(r, nq - 1) * NCOL);
#pragma unroll
    // (all asked for before the first is waited for; the ones that are not there: any, then 0)
    for (int s = 0; s < NS; ++s) {
#ifdef FFN
      FR_LOAD(st[s], s >= ns - 1 ? cur : push && s == ns - 2 ? old : blocks + s * bstride);
#else
      FR_LOAD(st[s], s >= ns - 1 ? cur : blocks + s * bstride);
#endif
    }
#pragma unroll
    for (int s = 0; s < NS; ++s) {
#pragma unroll
      for (int i = 0; i < NV; ++i) st[s][i] = select(select(0.0f, x[i], (int)(s == ns - 1)), st[s][i], (int)(s < ns
          - 1));
      const float a = fr_dot(st[s], st[s]), b = fr_dot(st[s], qv);
      if (lane == s) t = a;
      if (lane == NS + s) t = b;
    }
  }
#endif
#if NB > 0
  {
    float qv[NV];
    FR_LOAD(qv, msg_q + c * NCOL);
#pragma unroll
    for (int s = 0; s < NB; ++s) FR_LOAD(bk[s], s >= nb - 1 ? bank_out : bank + s * bstride);
#pragma unroll
    for (int s = 0; s < NB; ++s) {
#pragma unroll
      for (int i = 0; i < NV; ++i) bk[s][i] = select(0.0f, bk[s][i], (int)(s < nb));
      const float a = fr_dot(bk[s], bk[s]), b = fr_dot(bk[s], qv);
      if (lane == 2 * NS + s) t = a;
      if (lane == 2 * NS + NB + s) t = b;
    }
  }
#endif
#ifdef FFN  // (every sub-group has read its columns of the old stream and block: now the new ones)
  if (push && mode >= 1) {
    float ov[NV];
    FR_LOAD(ov, old);
#pragma unroll
    for (int i = 0; i < NV; ++i) intel_sub_group_block_write((__global uint*)keep + j * NW + i * 16, as_uint(ov[i]));
  }
#pragma unroll
  for (int i = 0; i < NV; ++i) intel_sub_group_block_write((__global uint*)cur + j * NW + i * 16, as_uint(x[i]));
#endif
  TS(1)
  {
    float tv[1] = {t};
    FR_SUM(tv, 1, 16);
    t = tv[0];
  }
  TS(2)
#if NS > 0
  if (ns > 0) {
    float w[8];
    fr_mix(t, 0, NS, ns, w);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      x[i] = 0.0f;
#pragma unroll
      for (int s = 0; s < NS; ++s) x[i] += w[s] * st[s][i];
    }
  }
#endif
#if NB > 0
  {  // the controller c: x - tanh(forget) x + tanh(gain) m, gain and forget from down [rms(x), rms(m)]
    float w[8], m[NV], lo[4];
    fr_mix(t, 2 * NS, NB, nb, w);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      m[i] = 0.0f;
#pragma unroll
      for (int s = 0; s < NB; ++s) m[i] += w[s] * bk[s][i];
    }
    float tv[1];
    const float sa = fr_dot(x, x), sb = fr_dot(m, m), ma = fr_max(x), mb = fr_max(m);
    tv[0] = lane == 0 ? sa : lane == 1 ? sb : lane == 14 ? ma : lane == 15 ? mb : 0.0f;
    FR_SUM(tv, 1, 14);
    TS(3)
    const float ra = rsqrt(sub_group_broadcast(tv[0], 0) / (float)NCOL + 1e-6f), rb = rsqrt(sub_group_broadcast(tv[0],
        1) / (float)NCOL + 1e-6f);
    const float ax = fmax(sub_group_broadcast(tv[0], 14), 1e-30f), am = fmax(sub_group_broadcast(tv[0], 15), 1e-30f);
    // (down: per 64 columns of x then m [16 dwords][64 rows] int8 and 64 f32 scales; gain and forget: per 64 outputs
    //  [16 dwords][64 outputs] and 64 scales each)
    gup cp = ctrl + (size_t)c * (NSG * 4 * (1024 + 64)) + j * 4 * (1024 + 64);
    int s0[4], s1[4];
    fr_i8(cp, fr_pack(x, 127.0f / ax, bytes[j]), s0);
    fr_i8(cp + 1088, fr_pack(m, 127.0f / am, bytes[j]), s1);
    const float4 k0 = as_float4(intel_sub_group_block_read4(cp + 1024)), k1 = as_float4(intel_sub_group_block_read4(cp
        + 1088 + 1024));
    const float fx = ax / 127.0f * ra, fm = am / 127.0f * rb;
    lo[0] = convert_float(s0[0]) * k0.s0 * fx + convert_float(s1[0]) * k1.s0 * fm;
    lo[1] = convert_float(s0[1]) * k0.s1 * fx + convert_float(s1[1]) * k1.s1 * fm;
    lo[2] = convert_float(s0[2]) * k0.s2 * fx + convert_float(s1[2]) * k1.s2 * fm;
    lo[3] = convert_float(s0[3]) * k0.s3 * fx + convert_float(s1[3]) * k1.s3 * fm;
    TS(4)
#ifdef FR_S1
    FR_SUM(lo, 4, 16);
#else
    FR_SUM2(lo, 4);
#endif
    const float al = fmax(fr_max(lo), 1e-30f);
    const uint ld = fr_pack(lo, 127.0f / al, bytes[j]);
    fr_i8(cp + 2 * 1088, ld, s0);
    fr_i8(cp + 3 * 1088, ld, s1);
    const float4 g0 = as_float4(intel_sub_group_block_read4(cp + 2 * 1088 + 1024)), f0 =
        as_float4(intel_sub_group_block_read4(cp + 3 * 1088 + 1024));
    const float gs[4] = {g0.s0, g0.s1, g0.s2, g0.s3}, fs[4] = {f0.s0, f0.s1, f0.s2, f0.s3};
#pragma unroll
    for (int i = 0; i < NV; ++i)
      x[i] = x[i] - fr_tanh(convert_float(s1[i]) * fs[i] * (al / 127.0f)) * x[i] + fr_tanh(convert_float(s0[i]) * gs[i]
          * (al / 127.0f)) * m[i];
  }
#endif
#endif
  TS(5)
  // the norm (its factor from the sum of squares, below) and its weight
  float sq = fr_dot(x, x), wv[NV];
  FR_LOAD(wv, r == 0 ? w0 : r == 1 ? w1 : w2);
#pragma unroll
  for (int i = 0; i < NV; ++i) x[i] *= wv[i];
#ifdef FFN
  // the router, int8 [16 dwords of columns][128 experts] a sub-group with a scale each; then its choice, moe_route1's
  {
    float lg[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) lg[i] = 0.0f;
#ifdef FR_R8
    const float xm = fmax(fr_max(x), 1e-30f);
    const uint xd = fr_pack(x, 127.0f / xm, bytes[j]);
    int rs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) rs[i] = 0;
    gup rq = (gup)router + j * (2048 + 128);
#pragma unroll FR_RU
    for (int u = 0; u < 16; ++u) {
      const uint8 w = intel_sub_group_block_read8(rq + u * 128);
      const uint a = sub_group_broadcast(xd, u);
      rs[0] += dot_4x8packed_ss_int(w.s0, a), rs[1] += dot_4x8packed_ss_int(w.s1, a), rs[2] +=
          dot_4x8packed_ss_int(w.s2, a);
      rs[3] += dot_4x8packed_ss_int(w.s3, a), rs[4] += dot_4x8packed_ss_int(w.s4, a), rs[5] +=
          dot_4x8packed_ss_int(w.s5, a);
      rs[6] += dot_4x8packed_ss_int(w.s6, a), rs[7] += dot_4x8packed_ss_int(w.s7, a);
    }
    const float8 rk = as_float8(intel_sub_group_block_read8(rq + 2048)) * (xm / 127.0f);
    lg[1] = convert_float(rs[0]) * rk.s0, lg[2] = convert_float(rs[1]) * rk.s1, lg[3] = convert_float(rs[2]) * rk.s2;
    lg[4] = convert_float(rs[3]) * rk.s3, lg[5] = convert_float(rs[4]) * rk.s4, lg[6] = convert_float(rs[5]) * rk.s5;
    lg[7] = convert_float(rs[6]) * rk.s6, lg[8] = convert_float(rs[7]) * rk.s7;
#else
    __global const ushort* rp = router + j * NW * 128;
#pragma unroll 4
    for (int u = 0; u < NW; ++u) {
      const half8 f = as_half8(intel_sub_group_block_read_us8(rp + u * 128));
      const float a = sub_group_broadcast(x[u / 16], u % 16);
      lg[1] += convert_float(f.s0) * a, lg[2] += convert_float(f.s1) * a, lg[3] += convert_float(f.s2) * a, lg[4] +=
          convert_float(f.s3) * a;
      lg[5] += convert_float(f.s4) * a, lg[6] += convert_float(f.s5) * a, lg[7] += convert_float(f.s6) * a, lg[8] +=
          convert_float(f.s7) * a;
    }
#endif
    TS(6)
    lg[0] = lane == 0 ? sq : 0.0f;
#ifdef FR_S1
    FR_SUM(lg, 9, 16);
#else
    FR_SUM2(lg, 9);
#endif
    TS(7)
    sq = sub_group_broadcast(lg[0], 0);
    // (the NU largest, the lower expert first when equal: every sub-group ranks four of the 128 against all of them. In
    //  short loops: this kernel's code runs once a launch, so its length is time: ~90 clocks for each 64 bytes of it to
    //  arrive)
    if (j < 8) {
      float t_ = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i == j) t_ = lg[1 + i];
      t_ = 1.0f / (1.0f + native_exp(-t_ * rsqrt(sq / (float)NCOL + FEPS)));
      intel_sub_group_block_write((__local uint*)(red + 128 + j * 16), as_uint(t_));
      intel_sub_group_block_write((__local uint*)(red + j * 16), as_uint(t_
          + as_float(intel_sub_group_block_read((gup)ebias + j * 16))));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j < 32) {
      const float own = as_float(intel_sub_group_block_read((__local const uint*)(red + j / 4 * 16)));
      int above[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) above[c] = 0;
      __attribute__((opencl_unroll_hint(1))) for (int i = 0; i < 8; ++i) {
        const float v = as_float(intel_sub_group_block_read((__local const uint*)(red + i * 16)));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float x = intel_sub_group_shuffle(own, j % 4 * 4 + c);
          // (& and |: && and || became ~100 jumps, 7,000 clocks)
          above[c] += (v > x) | ((v == x) & (i * 16 + lane < j * 4 + c));
        }
      }
      const float pown = as_float(intel_sub_group_block_read((__local const uint*)(red + 128 + j / 4 * 16)));
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int a = sub_group_reduce_add(above[c]);
        if (a < NU && lane == j % 4 * 4 + c) best_i[a] = j * 4 + c, best_p[a] = pown;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (j == 0) {  // (lane k: the k-th choice, all at once: each expert's scale is a wait for memory)
      const bool in = lane < NU;
      const int e = in ? best_i[lane] : 0;
      float p = in ? best_p[lane] : 0.0f;
      const float sum = sub_group_reduce_add(p);
      // (experts with less than `drop` of the weights are left out: weight 0 and no tile. The others keep theirs:
      //  sharing the rest out among them made the KL worse)
      p = p < drop * sum ? 0.0f : p;
      const int kept = p > 0.0f, tl = sub_group_scan_exclusive_add(kept), all = sub_group_reduce_add(kept);
      if (in) {
        // (several rows: nt_group makes the tiles of all their choices: stok the experts, swt their weights, [row][NU])
        swt[row * NU + lane] = p / (sum + 1e-20f) * RSCALE * escale[e];
        stok[row * NU + lane] = nr > 1 ? e : 0;
        if (nr == 1) minv[lane] = lane;
        if (nr == 1 && kept) tiles[1 + 3 * tl] = e, tiles[2 + 3 * tl] = lane, tiles[3 + 3 * tl] = 1;
      }
      if (lane == 0 && nr == 1) tiles[0] = all;
    }
  }
#endif
  TS(8)
  // the rotation (nt_turn's steps with a block's 256 values over four sub-groups), int8 with one scale
#pragma unroll
  for (int i = 0; i < NV; ++i)
    if ((rot[(j * NW + i * 16) >> 5] >> (((i * 16) & 31) + lane)) & 1u) x[i] = -x[i];
#pragma unroll
  for (int h = 1; h < 16; h <<= 1)
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      const float o = intel_sub_group_shuffle_xor(x[i], h);
      x[i] = (lane & h) ? o - x[i] : x[i] + o;
    }
#pragma unroll
  for (int h = 1; h < NV; h <<= 1)
#pragma unroll
    for (int i = 0; i < NV; ++i)
      if ((i & h) == 0) {
        const float a = x[i], b = x[i + h];
        x[i] = a + b, x[i + h] = a - b;
      }
#pragma unroll
  for (int i = 0; i < NV; ++i) intel_sub_group_block_write((__local uint*)(tr + j * NW + i * 16), as_uint(x[i]));
  barrier(CLK_LOCAL_MEM_FENCE);
  {
    gfp Q = (gfp)(rot + NCOL / 32) + j / 4 * NQ;
#pragma unroll
    for (int i = 0; i < NV; ++i) x[i] = 0.0f;
#pragma unroll
    for (int k = 0; k < NQ; ++k) {  // (block k's quarters first, with this quarter's signs; then its factor)
      const float f = Q[k];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float g = popcount((j & 3) & q) & 1 ? -f : f;
#ifndef FR_S1
        const float4 z = as_float4(intel_sub_group_block_read4((__local const uint*)(tr + (k * 4 + q) * NW))) * g;
        x[0] += z.s0, x[1] += z.s1, x[2] += z.s2, x[3] += z.s3;
        continue;
#endif
#pragma unroll
        for (int i = 0; i < NV; ++i) x[i] += g * as_float(intel_sub_group_block_read((__local const uint*)(tr + (k * 4
            + q) * NW + i * 16)));
      }
    }
  }
  TS(9)
  const float am = fr_max(x);
  float tv[1] = {lane == 0 ? sq : lane == 15 ? am : 0.0f};
  barrier(CLK_LOCAL_MEM_FENCE);
  FR_SUM(tv, 1, 15);
#ifndef FFN
  sq = sub_group_broadcast(tv[0], 0);
#endif
  const float a = sub_group_broadcast(tv[0], 15), sc = a / 127.0f / 16.0f * rsqrt(sq / (float)NCOL + FEPS);
  const uint d = fr_pack(x, a > 0.0f ? 127.0f / a : 0.0f, bytes[j]);
  intel_sub_group_block_write((__global uint*)aq + (r * rs * NCOL + j * NW) / 4, d);
  if (get_local_id(0) == 0) asc[r * rs] = sc;
  TS(10)
#ifdef LR
  if (r == 0) {  // (the low-rank corrections' B x: nt_in's)
    int s[2] = {0, 0};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      gup bp = bl + ((size_t)g * (NCOL / 4) + j * NW / 4) * 16;
      const uint8 b0 = intel_sub_group_block_read8(bp), b1 = intel_sub_group_block_read8(bp + 128);
      const uint b[16] = {b0.s0, b0.s1, b0.s2, b0.s3, b0.s4, b0.s5, b0.s6, b0.s7, b1.s0, b1.s1, b1.s2, b1.s3, b1.s4,
          b1.s5, b1.s6, b1.s7};
#pragma unroll
      for (int e = 0; e < 16; ++e) s[g] += dot_4x8packed_ss_int(b[e], sub_group_broadcast(d, e));
    }
    float z[2] = {convert_float(s[0]), convert_float(s[1])};
    FR_SUM(z, 2, 16);
    if (j == 0)
#pragma unroll
      for (int g = 0; g < 2; ++g) lc[g * 16 + lane] = z[g] * bs[g * 16 + lane] * sc;
  }
#endif
}

#else
// ---- The rotation of an input vector: R^T x, R = diag(sign) (Q^T kron H): the signs, a Hadamard transform of each of
// the NQ blocks of NH values, then the blocks mixed by the small orthogonal matrix Q (src/neutrino.h Rotation::apply).
// A work-group of NSG sub-groups turns one vector: sub-group j holds NW values, 16 i + lane of them in v[i]: a whole
// block, or a quarter of one of 1,024 (NP 4).
// rot: the signs, a bit a column (set: -1), then Q row by row as floats.
#ifndef NH
#define NH 256
#endif
#ifndef NQ
#define NQ 9
#endif
#if NH > 256
#define NP (NH / 256)
#else
#define NP 1
#endif
#define NW (NH / NP)
#define NV (NW / 16)
#define NSG (NQ * NP)
#define NCOL (NQ * NH)
// A prompt chunk's states between the products (the stream, its blocks, the messages, what the products give): halves
// with -DHST. Half the memory to pass through, which is what these steps wait for; their rounding is ~50 times finer
// than the int8 inputs'
#ifdef HST
#define ST ushort
#define RS1(p) convert_float(as_half(intel_sub_group_block_read_us(p)))
#define RS4(p) convert_float4(as_half4(intel_sub_group_block_read_us4(p)))
#define RS8(p) convert_float8(as_half8(intel_sub_group_block_read_us8(p)))
#define CS4(p) intel_sub_group_block_read_us4(p)
#define PS4(p, v) intel_sub_group_block_write_us4(p, v)
#define WS4(p, v) intel_sub_group_block_write_us4(p, as_ushort4(convert_half4(v)))
#define WS8(p, v) intel_sub_group_block_write_us8(p, as_ushort8(convert_half8(v)))
#define VS(p, i) vload_half(i, (__global const half*)(p))
#else
#define ST uint
#define RS1(p) as_float(intel_sub_group_block_read(p))
#define RS4(p) as_float4(intel_sub_group_block_read4(p))
#define RS8(p) as_float8(intel_sub_group_block_read8(p))
#define CS4(p) intel_sub_group_block_read4(p)
#define PS4(p, v) intel_sub_group_block_write4(p, v)
#define WS4(p, v) intel_sub_group_block_write4(p, as_uint4(v))
#define WS8(p, v) intel_sub_group_block_write8(p, as_uint8(v))
#define VS(p, i) (((__global const float*)(p))[i])
#endif

inline void nt_turn(float* v, __global const uint* rot, __local float* t) {
  const int j = get_sub_group_id();
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (int i = 0; i < NV; ++i)
    if ((rot[(j * NW + i * 16) >> 5] >> (((i * 16) & 31) + l)) & 1u) v[i] = -v[i];
#pragma unroll
  for (uint h = 1; h < 16; h <<= 1)
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      const float o = intel_sub_group_shuffle_xor(v[i], h);
      v[i] = (l & h) ? o - v[i] : v[i] + o;
    }
#pragma unroll
  for (int h = 1; h < NV; h <<= 1)
#pragma unroll
    for (int i = 0; i < NV; ++i)
      if ((i & h) == 0) {
        const float a = v[i], c = v[i + h];
        v[i] = a + c, v[i + h] = a - c;
      }
#pragma unroll
  for (int i = 0; i < NV; ++i) intel_sub_group_block_write((__local uint*)(t + j * NW + i * 16), as_uint(v[i]));
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const float* Q = (__global const float*)(rot + NCOL / 32) + j / NP * NQ;
#pragma unroll
  for (int i = 0; i < NV; ++i) v[i] = 0.0f;
#pragma unroll
  for (int k = 0; k < NSG; ++k) {  // (a block's NP parts: the transform's last stages, a sign each)
    const float c = popcount((j % NP) & (k % NP)) & 1 ? -Q[k / NP] : Q[k / NP];
#pragma unroll
    for (int i = 0; i < NV; ++i) v[i] += c * as_float(intel_sub_group_block_read((__local const uint*)(t + k * NW + i
        * 16)));
  }
}
// The turned vector as int8 with one scale (which takes the transform's 1 / sqrt(NH) in). Its place: one row after
// another, or with -DPIECES cut into pieces of 32 bytes, [piece][row of S][32] (nt_mm's)
#ifdef PIECES
#define NT_AQ(aq, r, S, c) ((aq) + ((size_t)((c) / 32) * (S) + (r)) * 32 + (c) % 32)
#else
#define NT_AQ(aq, r, S, c) ((aq) + (size_t)(r) * NCOL + (c))
#endif
inline void nt_quant(const float* v, __global char* aq, int r, int S, __global float* asc, __local float* m) {
  const int j = get_sub_group_id();
  float a = 0.0f;
#pragma unroll
  for (int i = 0; i < NV; ++i) a = fmax(a, fabs(v[i]));
  a = sub_group_reduce_max(a);
  if (get_sub_group_local_id() == 0) m[j] = a;
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int k = 0; k < NSG; ++k) a = fmax(a, m[k]);
  const float inv = a > 0.0f ? 127.0f / a : 0.0f;
#pragma unroll
  for (int i = 0; i < NV; ++i)
    intel_sub_group_block_write_uc((__global uchar*)NT_AQ(aq, r, S, j * NW + i * 16), as_uchar(convert_char_sat_rte(v[i]
        * inv)));
  if (get_local_id(0) == 0) asc[r] = a / 127.0f / sqrt((float)NH);
}

// The tiles of several rows' experts (moe.cl's list: the count, then expert, first slot, slots of up to TM), from each
// row's choice ids [row][NU] and weights: a slot for each, the slots of an expert side by side. n: ids. One work-group
// of 64 items, an id each. stok: slot -> row, swt: its weight, inv: (row, k) -> slot
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_group(__global const int* ids, __global const float* w, int n, int NUX, __global int* tiles,
    __global int* stok,
                       __global float* swt, __global int* inv, int TMX) {
  __local uint keys[64], first[64];
  const int j = get_sub_group_id(), i = get_local_id(0), at = min(i, n - 1);
  const float wt = w[at];
  const int id = ids[at], in = (i < n) & (wt != 0.0f);
  // (an expert nt_front left out: a slot behind the others, in no tile)
  const uint e = select((1 << 20) + i, id, in), key = e * 64 + i;  // (all different: a slot is a key's rank)
  intel_sub_group_block_write((__local uint*)(keys + j * 16), key);
  barrier(CLK_LOCAL_MEM_FENCE);
  int slot = 0, lo = 0, hi = 0;  // (the keys before this one, before its expert's first, up to its last)
  __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < 4; ++k) {
    const uint r = intel_sub_group_block_read((__local const uint*)(keys + k * 16));
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const uint o = sub_group_broadcast(r, c);
      slot += o < key, lo += o < e * 64, hi += o < e * 64 + 64;
    }
  }
  const int q = slot - lo, start = in & (q % TMX == 0);
  intel_sub_group_block_write((__local uint*)(first + j * 16), select(UINT_MAX, key, (uint)start));
  barrier(CLK_LOCAL_MEM_FENCE);
  int tile = 0, total = 0;
  __attribute__((opencl_unroll_hint(1))) for (int k = 0; k < 4; ++k) {
    const uint r = intel_sub_group_block_read((__local const uint*)(first + k * 16));
    total += sub_group_reduce_add((int)(r != UINT_MAX));
#pragma unroll
    for (int c = 0; c < 16; ++c) tile += sub_group_broadcast(r, c) < key;
  }
  if (i == 0) tiles[0] = total;
  if (i < n) {
    if (start) tiles[1 + 3 * tile] = e, tiles[2 + 3 * tile] = slot, tiles[3 + 3 * tile] = min(TMX, hi - slot);
    stok[slot] = i / NUX, swt[slot] = wt, inv[i] = slot;
  }
}

// The draft head's mix of a token's four states: out[r] = RMS(sum_t f[which][t] * RMS(tap_t[r0 + r]), w), the weights f
// a channel each ([4][4][E]), the taps ts floats apart. grid (256, rows), local (256, 1)
__kernel void ntd_mix(__global const ST* taps, long ts, int r0, __global const float* f, int which,
                      __global const float* w,
#ifdef HALF_OUT
                      __global half* outh,
#else
                      __global float* out,
#endif
                      int E, float eps) {
#ifdef HALF_OUT
  __local float keep[2304];
#endif
  __local float4 red4[256];
  __local float red[256];
  const int r = get_group_id(1), l = get_local_id(0), n = get_local_size(0);
  __global const ST* x = taps + (size_t)(r0 + r) * E;
  float4 s = 0.0f;
  for (int i = l; i < E; i += n) {
    const float4 v = (float4)(VS(x, i), VS(x, ts + i), VS(x, 2 * ts + i), VS(x, 3 * ts + i));
    s += v * v;
  }
  red4[l] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  s = 0.0f;
  for (int k = 0; k < n; ++k) s += red4[k];
  s = rsqrt(s / (float)E + eps);
  float ss = 0.0f;
  f += (size_t)which * 4 * E;
  for (int i = l; i < E; i += n) {
    const float v = VS(x, i) * s.s0 * f[i] + VS(x, ts + i) * s.s1 * f[E + i] + VS(x, 2 * ts + i) * s.s2 * f[2 * E + i]
        + VS(x, 3 * ts + i) * s.s3 * f[3 * E + i];
#ifdef HALF_OUT
    keep[i] = v;
#else
    out[(size_t)r * E + i] = v;
#endif
    ss += v * v;
  }
  red[l] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  ss = 0.0f;
  for (int k = 0; k < n; ++k) ss += red[k];
  ss = rsqrt(ss / (float)E + eps);
#ifdef HALF_OUT
  for (int i = l; i < E; i += n) vstore_half(keep[i] * ss * w[i], (size_t)r * E + i, outh);
#else
  for (int i = l; i < E; i += n) out[(size_t)r * E + i] *= ss * w[i];
#endif
}

// The same a tile at a time, its slots' pieces side by side (nt_mm's SPAN): out + r0 NCOL: [piece][slot of the
// tile][32], and span [slot] {the tile's first slot, its slots} for nt_act. A work-group makes eight slots, TG a tile,
// their pieces side by side in one message (half lines cost as much as whole ones). grid (16, tiles there can be * TG)
#ifdef TG
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_gathert(__global const uchar* act, __global const int* stok, __global uchar* out,
    __global const int* tiles,
                         __global int2* span) {
  const int ti = get_global_id(1) / TG, i0 = get_global_id(1) % TG * 8;
  if (ti >= tiles[0]) return;
  const int r0 = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti];
  out += (size_t)r0 * NCOL;
  if (i0 + 8 <= nr) {
    const int l = min((int)get_sub_group_local_id(), 7), row = stok[r0 + i0 + l];
    if (get_sub_group_local_id() < 8) span[r0 + i0 + l] = (int2)(r0, nr);
    __global const ushort* p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = (__global const ushort*)(act + (size_t)sub_group_broadcast(row, i) * NCOL);
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < NCOL / 32; c += 8) {
      ushort8 v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = intel_sub_group_block_read_us8(p[i] + c * 16);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        ushort8 w;
#pragma unroll
        for (int i = 0; i < 8; ++i) ((ushort*)&w)[i] = ((ushort*)&v[i])[j];
        intel_sub_group_block_write_us8((__global ushort*)(out + ((size_t)(c + j) * nr + i0) * 32), w);
      }
    }
    return;
  }
  for (int i = i0; i < nr; ++i) {
    __global const ushort* p = (__global const ushort*)(act + (size_t)stok[r0 + i] * NCOL);
    if (get_sub_group_local_id() == 0) span[r0 + i] = (int2)(r0, nr);
    for (int c = 0; c < NCOL / 32; c += 8) {
      const ushort8 v = intel_sub_group_block_read_us8(p + c * 16);
      const ushort q[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};
#pragma unroll
      for (int j = 0; j < 8; ++j) intel_sub_group_block_write_us((__global ushort*)(out + ((size_t)(c + j) * nr + i)
          * 32), q[j]);
    }
  }
}
#endif

#ifdef MS
// ---- The mix over depth of a chunk's rows (ops_inkling.cl ink_mix): MS states (the last `cur`) of a row, RMS-normed,
// for each of MQ queries a softmax over (state . query) / sqrt(E), out its weighted sum. A work-group makes a row: MG
// sub-groups of 128 channels load all of it at once and share their part of the MS (1 + MQ) sums in one exchange
// (ink_mix: a pass and a barrier for each sum). sep 0: out [row][query][E]; 1: query j into out, out1, out2; 2: the one
// query into all three grid (MG * 16, T), local (MG * 16, 1)
#define MG 18
#define MR (MS * (1 + MQ))
#ifdef OUTF  // (the head's input: floats)
#define MT uint
#define MW8(p, v) intel_sub_group_block_write8(p, as_uint8(v))
#else
#define MT ST
#define MW8(p, v) WS8(p, v)
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_mixn(__global const ST* blocks, long bstride, __global const ST* cur, __global const uint* q,
                      __global MT* out, __global MT* out1, __global MT* out2, int sep) {
  __local float red[MG * 32];
  const int j = get_sub_group_id(), l = get_sub_group_local_id(), t = get_group_id(1);
  const size_t at = (size_t)t * (MG * 128) + j * 128;
  float8 x[MS], qv[MQ];
#pragma unroll
  for (int s = 0; s < MS; ++s) x[s] = RS8((s < MS - 1 ? blocks + s * bstride : cur) + at);
#pragma unroll
  for (int k = 0; k < MQ; ++k) qv[k] = as_float8(intel_sub_group_block_read8(q + k * (MG * 128) + j * 128));
  float v[2] = {0.0f, 0.0f};  // (sum r in lane r % 16 of v[r / 16]: the states' squares, then each query's products)
#define MIX_SUM(r, a, b) \
  { \
    const float8 p_ = (a) * (b); \
    v[(r) / 16] = select(v[(r) / 16], sub_group_reduce_add(p_.s0 + p_.s1 + p_.s2 + p_.s3 + p_.s4 + p_.s5 + p_.s6 \
        + p_.s7), \
                         (int)(l == (r) % 16)); \
  }
#pragma unroll
  for (int s = 0; s < MS; ++s) MIX_SUM(s, x[s], x[s])
#pragma unroll
  for (int k = 0; k < MQ; ++k)
#pragma unroll
    for (int s = 0; s < MS; ++s) MIX_SUM(MS + k * MS + s, x[s], qv[k])
#pragma unroll
  for (int i = 0; i < 2; ++i) intel_sub_group_block_write((__local uint*)(red + (j * 2 + i) * 16), as_uint(v[i]));
  barrier(CLK_LOCAL_MEM_FENCE);
  v[0] = v[1] = 0.0f;
#pragma unroll
  for (int g = 0; g < MG; ++g) {
    const float2 r = as_float2(intel_sub_group_block_read2((__local const uint*)(red + g * 32)));
    v[0] += r.x, v[1] += r.y;
  }
  const int in = l < MS;  // (state s in lane s)
  const float rs = native_rsqrt(select(1.0f, v[0], in) * (1.0f / (MG * 128)) + 1e-6f);
#pragma unroll
  for (int k = 0; k < MQ; ++k) {
    const int r = MS + k * MS + l;
    const float d = select(intel_sub_group_shuffle(v[0], r & 15), intel_sub_group_shuffle(v[1], r & 15), (int)(r >=
        16));
    const float c = select(-INFINITY, d * rs * (1.0f / 48.0f), in);  // (48: E's root)
    const float e = select(0.0f, native_exp(c - sub_group_reduce_max(c)), in);
    const float w = e * native_recip(sub_group_reduce_add(e)) * rs;
    float8 o = 0.0f;
#pragma unroll
    for (int s = 0; s < MS; ++s) o = mad(x[s], (float8)(sub_group_broadcast(w, s)), o);
    if (sep == 0) MW8(out + ((size_t)t * MQ + k) * (MG * 128) + j * 128, o);
    else if (sep == 1) MW8((k == 0 ? out : k == 1 ? out1 : out2) + at, o);
    else MW8(out + at, o), MW8(out1 + at, o), MW8(out2 + at, o);
  }
}
#endif

// ---- A chunk's short convolution of 4 (no input-dependent part), ops_inkling.cl's ink_conv / ink_convk: o[t] = (x[t]
// + sum w[k] x[t - 3 + k]) scale, the rows before the chunk from the state [channel][3] (moved on after it,
// ink_conv_state). A sub-group takes 64 channels down CONV_R rows, the last three inputs in registers, so each row is
// read once, not four times. mode 0: out = o; 1: out += o (ink_add's launch saved); 2: the stream pushed too: keep =
// s0, out = o; 3: chain = keep before that. grid (C / 64 * 16, ceil(T / CONV_R)), local (16, 1)
#define CONV_R 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_convn(__global const ST* x, __global const float* w, __global const float* state, __global ST* out,
    int C,
                       int T, float scale, int mode, __global const ST* s0, __global ST* keep, __global ST* chain) {
  const int c0 = get_group_id(0) * 64, t0 = get_group_id(1) * CONV_R, l = get_sub_group_local_id();
  float4 cw[4], b1, b2, b3;  // (the inputs 1, 2, 3 rows back, 16 channels a component)
#pragma unroll
  for (int i = 0; i < 4; ++i) cw[i] = vload4(c0 + i * 16 + l, w);
  if (t0 > 0) {
    __global const ST* p = x + (size_t)t0 * C + c0;
    b1 = RS4(p - C), b2 = RS4(p - 2 * C), b3 = RS4(p - 3 * C);
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float3 s = vload3(c0 + i * 16 + l, state);
      ((float*)&b3)[i] = s.s0, ((float*)&b2)[i] = s.s1, ((float*)&b1)[i] = s.s2;
    }
  }
  const float4 w0 = (float4)(cw[0].s0, cw[1].s0, cw[2].s0, cw[3].s0), w1 = (float4)(cw[0].s1, cw[1].s1, cw[2].s1,
      cw[3].s1);
  const float4 w2 = (float4)(cw[0].s2, cw[1].s2, cw[2].s2, cw[3].s2), w3 = (float4)(cw[0].s3, cw[1].s3, cw[2].s3,
      cw[3].s3);
  __attribute__((opencl_unroll_hint(1))) for (int t = t0; t < min(t0 + CONV_R, T); ++t) {
    const size_t at = (size_t)t * C + c0;
    const float4 b0 = RS4(x + at);
    float4 o = (b0 + mad(w3, b0, mad(w2, b1, mad(w1, b2, w0 * b3)))) * scale;
    if (mode == 1) o += RS4(out + at);
    if (mode == 3) PS4(chain + at, CS4(keep + at));
    if (mode >= 2) PS4(keep + at, CS4(s0 + at));
    WS4(out + at, o);
    b3 = b2, b2 = b1, b1 = b0;
  }
}

// The convolution's state after a chunk: its last three inputs, [channel][3] (ops_inkling.cl ink_conv_state). grid (C)
__kernel void nt_convs(__global const ST* x, __global float* state, int C, int T) {
  const int c = get_global_id(0);
  vstore3((float3)(VS(x, (size_t)(T - 3) * C + c), VS(x, (size_t)(T - 2) * C + c), VS(x, (size_t)(T - 1) * C + c)), c,
      state);
}

// Rows x [T][NCOL] of floats over their RMS (eps), times w, as states. grid (NQ * 16, T), local (NQ * 16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_norm(__global const uint* x, __global const uint* w, __global ST* out, float eps) {
  const int j = get_sub_group_id();
  const size_t at = (size_t)get_group_id(1) * NCOL + j * 256;
  const float8 a = as_float8(intel_sub_group_block_read8(x + at)), b = as_float8(intel_sub_group_block_read8(x + at
      + 128));
  const float f = rsqrt(work_group_reduce_add(dot(a.lo, a.lo) + dot(a.hi, a.hi) + dot(b.lo, b.lo) + dot(b.hi,
      b.hi)) / (float)NCOL + eps);
  WS8(out + at, a * f * as_float8(intel_sub_group_block_read8(w + j * 256)));
  WS8(out + at + 128, b * f * as_float8(intel_sub_group_block_read8(w + j * 256 + 128)));
}

// The slots' rows of a chunk's int8 input, cut into pieces: act [token][NCOL] -> out [piece][slot][32]. grid (16,
// slots)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_gather(__global const uchar* act, __global const int* stok, __global uchar* out, int S) {
  const int s = get_global_id(1);
  __global const ushort* p = (__global const ushort*)(act + (size_t)stok[s] * NCOL);
  for (int c = 0; c < NCOL / 32; c += 8) {
    const ushort8 v = intel_sub_group_block_read_us8(p + c * 16);
    const ushort q[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};
#pragma unroll
    for (int i = 0; i < 8; ++i) intel_sub_group_block_write_us((__global ushort*)(out + ((size_t)(c + i) * S + s) * 32),
        q[i]);
  }
}

// Rows as int8 with one scale each, their RMS norm (eps 1e-6) in the scale: a chunk's controller inputs. Input i of n:
// the first nx of them the rows of x0, x1, x2, the others the messages c0 + i - nx of m [row][4][NCOL]. aq [input][S
// rows][NCOL], asc [input][S]. grid (NQ * 16, T, n), local (NQ * 16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_q1(__global const ST* x0, __global const ST* x1, __global const ST* x2, __global const ST* m, int nx,
                    int c0, __global char* aq, __global float* asc, int S) {
  __local float2 red[NSG];
  const int i = get_group_id(2), r = get_group_id(1), j = get_sub_group_id();
  __global const ST* p = (i >= nx ? m + ((size_t)r * 4 + c0 + i - nx) * NCOL : (i == 0 ? x0 : i == 1 ? x1 : x2)
      + (size_t)r * NCOL) + j * NW;
  float v[NV], ss = 0.0f, a = 0.0f;
#pragma unroll
  for (int k = 0; k < NV; ++k) v[k] = RS1(p + k * 16);
#pragma unroll
  for (int k = 0; k < NV; ++k) ss += v[k] * v[k], a = fmax(a, fabs(v[k]));
  const float2 mine = (float2)(sub_group_reduce_add(ss), sub_group_reduce_max(a));
  if (get_sub_group_local_id() == 0) red[j] = mine;
  barrier(CLK_LOCAL_MEM_FENCE);
  ss = 0.0f, a = 0.0f;
#pragma unroll
  for (int k = 0; k < NSG; ++k) ss += red[k].x, a = fmax(a, red[k].y);
  const float inv = select(0.0f, native_divide(127.0f, a), (int)(a > 0.0f));
  __global uchar* d = (__global uchar*)aq + ((size_t)i * S + r) * NCOL + j * NW;
#pragma unroll
  for (int k = 0; k < NV; ++k) intel_sub_group_block_write_uc(d + k * 16, as_uchar(convert_char_sat_rte(v[k] * inv)));
  if (get_local_id(0) == 0) asc[i * S + r] = a * (1.0f / 127.0f) * native_rsqrt(ss * (1.0f / NCOL) + 1e-6f);
}

// The FFN input's rows x [T][NQ NH], turned and quantized. grid (NQ * 16, T), local (NQ * 16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_rot(__global const float* x, __global const uint* rot, __global char* aq, __global float* asc) {
  __local float t[NCOL], m[NSG];
  const int r = get_group_id(1), j = get_sub_group_id();
  __global const uint* p = (__global const uint*)(x + ((size_t)r * NQ + j) * NH);
  float v[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) v[i] = as_float(intel_sub_group_block_read(p + i * 16));
  nt_turn(v, rot, t);
  nt_quant(v, aq, r, 0, asc, m);
}

// One token's inputs of the matrices nf_mv multiplies: up to three rows x_j, each its RMS norm with a weight w_j
// (NORM), turned and quantized (aq [j][NCOL], asc [j]), and with LR c_j = B x_j for the low-rank corrections: B's 32
// rows turned like the matrices, as int8, 16 rows side by side (bl [2][NCOL / 4 dwords][16]), a scale a row (bs).
// grid (NSG * 16, inputs), local (NSG * 16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_in(__global const ST* x0, __global const ST* x1, __global const ST* x2,
                    __global const float* w0, __global const float* w1, __global const float* w2, float eps,
                    __global const uint* rot, __global char* aq, __global float* asc, __global const uint* bl,
                    __global const float* bs, __global float* lc, int xo
// (the rows a mix of four states instead: each over its RMS, times the weights tf [which][4][NCOL]; ts: states apart)
#ifdef TAPS
                    , __global const float* tf, int which, long ts
#endif
                    ) {
  __local float t[NCOL], m[NSG], n[NSG];
#ifdef LR
  __local int c[NSG][32];
#endif
  const int r = get_group_id(1), j = get_sub_group_id(), lane = get_sub_group_local_id();
#ifdef ROWSX  // (the rows of one input, one weight)
  __global const ST* p = x0 + xo + (size_t)r * NCOL + j * NW;
  w1 = w2 = w0;
#else
  __global const ST* p = (r == 0 ? x0 + xo : r == 1 ? x1 : x2) + j * NW;
#endif
  float v[NV];
#ifdef TAPS
  __local float4 n4[NSG];
  {
    float u[4][NV];
    float4 q = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
      for (int i = 0; i < NV; ++i) u[k][i] = RS1(p + k * ts + i * 16), ((float*)&q)[k] += u[k][i] * u[k][i];
    q = (float4)(sub_group_reduce_add(q.x), sub_group_reduce_add(q.y), sub_group_reduce_add(q.z),
        sub_group_reduce_add(q.w));
    if (lane == 0) n4[j] = q;
    barrier(CLK_LOCAL_MEM_FENCE);
    q = 0.0f;
#pragma unroll
    for (int k = 0; k < NSG; ++k) q += n4[k];
    q = rsqrt(q / (float)NCOL + eps);
    __global const uint* fp = (__global const uint*)tf + (size_t)which * 4 * NCOL + j * NW;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      v[i] = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) v[i] += u[k][i] * ((float*)&q)[k] * as_float(intel_sub_group_block_read(fp + k * NCOL
          + i * 16));
    }
  }
#else
#pragma unroll
  for (int i = 0; i < NV; ++i) v[i] = RS1(p + i * 16);
#endif
#ifdef NORM
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < NV; ++i) ss += v[i] * v[i];
  ss = sub_group_reduce_add(ss);
  __global const uint* w = (__global const uint*)((r == 0 ? w0 : r == 1 ? w1 : w2) + j * NW);
#pragma unroll
  for (int i = 0; i < NV; ++i) v[i] *= as_float(intel_sub_group_block_read(w + i * 16));
  if (lane == 0) n[j] = ss;  // (read after nt_turn's barrier)
#endif
  nt_turn(v, rot, t);
  float f = 1.0f / sqrt((float)NH), a = 0.0f;
#ifdef NORM
  ss = 0.0f;
#pragma unroll
  for (int k = 0; k < NSG; ++k) ss += n[k];
  f *= rsqrt(ss / (float)NCOL + eps);
#endif
#pragma unroll
  for (int i = 0; i < NV; ++i) a = fmax(a, fabs(v[i]));
  a = sub_group_reduce_max(a);
  if (lane == 0) m[j] = a;
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int k = 0; k < NSG; ++k) a = fmax(a, m[k]);
  const float inv = a > 0.0f ? 127.0f / a : 0.0f, sc = a / 127.0f * f;
  char q[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    q[i] = convert_char_sat_rte(v[i] * inv);
    intel_sub_group_block_write_uc((__global uchar*)NT_AQ(aq, r, ((int)get_global_size(1) + 31) / 32 * 32, j * NW + i
        * 16), as_uchar(q[i]));
  }
  if (get_local_id(0) == 0) asc[r] = sc;
#ifdef LR
  __local uchar* tb = (__local uchar*)t;  // (the int8 row, to read it back as dwords)
#pragma unroll
  for (int i = 0; i < NV; ++i) tb[j * NW + i * 16 + lane] = as_uchar(q[i]);
  sub_group_barrier(CLK_LOCAL_MEM_FENCE);
  int s[2] = {0, 0};
#pragma unroll
  for (int u = 0; u < NW / 64; ++u) {
    const uint d = intel_sub_group_block_read((__local const uint*)(tb + j * NW + u * 64));
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      __global const uint* bp = bl + ((size_t)g * (NCOL / 4) + (j * NW + u * 64) / 4) * 16;
      const uint8 b0 = intel_sub_group_block_read8(bp), b1 = intel_sub_group_block_read8(bp + 128);
      const uint b[16] = {b0.s0, b0.s1, b0.s2, b0.s3, b0.s4, b0.s5, b0.s6, b0.s7, b1.s0, b1.s1, b1.s2, b1.s3, b1.s4,
          b1.s5, b1.s6, b1.s7};
#pragma unroll
      for (int e = 0; e < 16; ++e) s[g] += dot_4x8packed_ss_int(b[e], sub_group_broadcast(d, e));
    }
  }
  c[j][lane] = s[0], c[j][16 + lane] = s[1];
  barrier(CLK_LOCAL_MEM_FENCE);
  if (j < 2) {
    int z = 0;
#pragma unroll
    for (int k = 0; k < NSG; ++k) z += c[k][j * 16 + lane];
    lc[r * 32 + j * 16 + lane] = convert_float(z) * bs[j * 16 + lane] * sc;
  }
#endif
}

#ifdef SITU_B
// (Inkling's activation, as decode_moe.cl situ_act)
// B tanh(g / B) sigmoid(g) LB tanh(u / LB), from two exponentials (three when B is not 4) and one reciprocal: the exact
// form's divisions took a third of the prompt's gate / up time. Its error, ~1e-5 of the value, is far below the int8
// rounding's after it
inline float nt_situ(float g, float u) {
  const float x = clamp(g, -24.0f, 24.0f), e = native_exp(x * (2.0f / SITU_B)), s = SITU_B == 4.0f ? e * e
      : native_exp(x);
  if (SITU_LB <= 0.0f) return SITU_B * u * ((e - 1.0f) * s) * native_recip((e + 1.0f) * (s + 1.0f));
  const float v = native_exp(clamp(u * (2.0f / SITU_LB), -24.0f, 24.0f));
  return (SITU_B * SITU_LB) * ((e - 1.0f) * s) * (v - 1.0f) * native_recip((e + 1.0f) * (s + 1.0f) * (v + 1.0f));
}
// Each slot's activation from its gate / up sums, turned and quantized for the down projection. scale: f16 [expert][2
// F]; asc: the tokens' activation scales (nt_rot's); esc: the experts' gate-up scales; hq [slot][F], or in PIECES, hsc
// [slot]. The sums are zero afterwards (not with PIECES: nt_mm writes them). grid (NQ * 16, slots S), local (NQ * 16,
// 1); F = NQ * NH
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_act(__global int* sum, __global const int* sexp, __global const int* stok,
    __global const ushort* scale,
                     __global const float* asc, __global const float* esc, __global const uint* rot, __global char* hq,
                     __global float* hsc, int S
#ifdef SPAN
                     , __global const int2* span
#endif
                     ) {
  __local float t[NCOL], m[NSG];
  const int s = get_group_id(1), j = get_sub_group_id(), F = NQ * NH, e = sexp[s];
  const float f = asc[stok[s]] * esc[e] * NT_BOOK;
  // (the rows are 16 of the gate, then the 16 of up that go with them)
  __global uint* gp = (__global uint*)sum + (size_t)s * 2 * F + j * 2 * NH;
  __global const ushort* sp = scale + (size_t)e * 2 * F + j * 2 * NH;
  float v[NV];
#ifdef HOUT  // (Xe2: nt_mm has computed the activation, [slot][F] halves)
  __global const ushort* hp = (__global const ushort*)sum + (size_t)s * F + j * NH;
#pragma unroll
  for (int i = 0; i < NV; ++i) v[i] = convert_float(as_half(intel_sub_group_block_read_us(hp + i * 16)));
#else
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const float g = convert_float(as_int(intel_sub_group_block_read(gp + i * 32))) *
                    convert_float(as_half(intel_sub_group_block_read_us(sp + i * 32))) * f;
    const float u = convert_float(as_int(intel_sub_group_block_read(gp + i * 32 + 16))) *
                    convert_float(as_half(intel_sub_group_block_read_us(sp + i * 32 + 16))) * f;
    v[i] = nt_situ(g, u);
  }
#endif
#ifndef PIECES
#pragma unroll
  for (int i = 0; i < NV; ++i) intel_sub_group_block_write2(gp + i * 32, (uint2)(0u));
#endif
  nt_turn(v, rot, t);
#ifdef SPAN  // (into its tile's block: row s - r0 of nr)
  const int2 sp2 = span[s];
  nt_quant(v, hq + (size_t)sp2.x * NCOL - (size_t)sp2.x * 32, s, sp2.y, hsc, m);
#else
  nt_quant(v, hq, s, S, hsc, m);
#endif
}
#endif

// ---- The experts' outputs, each times its token's weight (swt, the expert's down scale in it), summed.
#ifdef NU
// One token, or several rows (nr): then the FFN's convolution and the residual, as ops_inkling.cl ink_moe_out. The sums
// are zero afterwards. inv: (row, k) -> slot; mo [row][C] keeps the convolution's inputs; one row moves its state on. A
// work-group makes 64 columns, a sub-group a row. grid (nr * 16, C / 64), local (nr * 16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_outr(__global int* sum, __global const int* sexp, __global const float* swt, __global const float* hsc,
                      __global const ushort* scale, __global const int* inv, __global float* mo,
                          __global const float* w,
                      __global float* state, __global float* cur, int C, float cs, int nr) {
  __local float vs[8 * 64];
  const int t = get_sub_group_id(), lane = get_sub_group_local_id(), c0 = get_group_id(1) * 64;
  const int sl = inv[t * NU + min(lane, NU - 1)];  // (lane k: the row's k-th expert)
  float4 cw[4];
  float3 xs[4];
  float v[4], x[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    cw[i] = vload4(c0 + i * 16 + lane, w), xs[i] = vload3(c0 + i * 16 + lane, state), v[i] = 0.0f;
    x[i] = as_float(intel_sub_group_block_read((__global const uint*)(cur + (size_t)t * C + c0 + i * 16)));
  }
  const int ex = sexp[sl];
  const float f = swt[sl] * hsc[sl] * NT_BOOK;
  uint4 q[NU];
  ushort4 h[NU];
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    q[k] = intel_sub_group_block_read4((__global const uint*)sum + (size_t)sub_group_broadcast(sl, k) * C + c0);
    h[k] = intel_sub_group_block_read_us4(scale + (size_t)sub_group_broadcast(ex, k) * C + c0);
  }
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    const float fk = sub_group_broadcast(f, k);
    const float4 p = convert_float4(as_int4(q[k])) * convert_float4(as_half4(h[k]));
    v[0] = mad(p.s0, fk, v[0]), v[1] = mad(p.s1, fk, v[1]), v[2] = mad(p.s2, fk, v[2]), v[3] = mad(p.s3, fk, v[3]);
  }
#pragma unroll
  for (int k = 0; k < NU; ++k) intel_sub_group_block_write4((__global uint*)sum + (size_t)sub_group_broadcast(sl, k) * C
      + c0, (uint4)(0));
  if (nr > 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) intel_sub_group_block_write((__local uint*)(vs + t * 64 + i * 16), as_uint(v[i]));
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float b1 = xs[i].s2, b2 = xs[i].s1, b3 = xs[i].s0;  // (the inputs 1, 2, 3 rows back)
    if (nr > 1) {
      const float r1 = as_float(intel_sub_group_block_read((__local const uint*)(vs + max(t - 1, 0) * 64 + i * 16)));
      const float r2 = as_float(intel_sub_group_block_read((__local const uint*)(vs + max(t - 2, 0) * 64 + i * 16)));
      const float r3 = as_float(intel_sub_group_block_read((__local const uint*)(vs + max(t - 3, 0) * 64 + i * 16)));
      b3 = select(select(select(b1, b2, (int)(t == 1)), b3, (int)(t == 0)), r3, (int)(t >= 3));
      b2 = select(select(b1, b2, (int)(t == 0)), r2, (int)(t >= 2));
      b1 = select(b1, r1, (int)(t >= 1));
    }
    const float acc = mad(cw[i].s3, v[i], mad(cw[i].s2, b1, mad(cw[i].s1, b2, cw[i].s0 * b3)));
    x[i] = mad(v[i] + acc, cs, x[i]);
    intel_sub_group_block_write((__global uint*)(cur + (size_t)t * C + c0 + i * 16), as_uint(x[i]));
    intel_sub_group_block_write((__global uint*)(mo + (size_t)t * C + c0 + i * 16), as_uint(v[i]));
    if (nr == 1) vstore3((float3)(xs[i].s1, xs[i].s2, v[i]), c0 + i * 16 + lane, state);
  }
}
// Several tokens: the sum alone, mo [T][C]; inv: (token, k) -> slot (moe.cl moe_scatter). clear: zeros left behind.
// grid (C rounded up, T)
__kernel void nt_sum(__global int* sum, __global const int* sexp, __global const float* swt, __global const float* hsc,
                     __global const ushort* scale, __global const int* inv, __global float* mo, int C, int clear) {
  const int c = get_global_id(0), t = get_global_id(1);
  if (c >= C) return;
  float v = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    const int s = inv[t * NU + k];
    v += convert_float(sum[(size_t)s * C + c]) * vload_half((size_t)sexp[s] * C + c, (__global const half*)scale) *
         (swt[s] * hsc[s] * NT_BOOK);
    if (clear) sum[(size_t)s * C + c] = 0;
  }
  mo[(size_t)t * C + c] = v;
}
// The same for nt_mm's halves on Xe2: a sub-group 128 columns of a row. grid (C / 8, T), local (C / 8, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_sumh(__global const ushort* sum, __global const float* swt, __global const int* inv, __global ST* mo,
    int C) {
  const int t = get_group_id(1), c0 = get_sub_group_id() * 128, l = min((int)get_sub_group_local_id(), NU - 1);
  const int s = inv[t * NU + l];  // (lane k: the row's k-th expert)
  const float w = swt[s];
  float8 v = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k)
    v = mad(convert_float8(as_half8(intel_sub_group_block_read_us8(sum + (size_t)sub_group_broadcast(s, k) * C + c0))),
        (float8)(sub_group_broadcast(w, k)), v);
  WS8(mo + (size_t)t * C + c0, v);
}
#endif
#endif
