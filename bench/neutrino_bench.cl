// Neutrino-2's trellis experts, a matrix times 1 to 8 vectors: the decoder's forms, timed by bench/neutrino_bench.cpp.
// The code (docs/neutrino2.md): tiles of 576 weights, 144 steps of RATE (4..8) bits, 4 weights a step; a step's state is
// the 16 bits of the stream that end with its own; scrambled, it picks one of 1,024 codebook entries (4 int8), a turn of
// the four values and their signs.
//
// The stream is read as 16-bit words, 9 * rate a tile, the words of 32 consecutive rows side by side (64 bytes, a
// register): 16 steps take `rate` whole words, so every shift is a constant whatever the rate. A lane is a row.
//
// An item is one tile of 32 (SG 32) or 16 (SG 16) rows; its sums go to `out`, a row of N floats a tile, and the next
// kernel adds a row's tiles. So a launch is many equal items: work-groups stay for the whole launch, stage the table once
// and take the items in turn.
//
//   SG    sub-group lanes: 32 (two rows of 16-bit integers an instruction) or 16 (the matrix units need it)
//   DOT   0 DP4a, 1 the matrix units (8 steps a time; SG 16)
//   TM    vectors a launch (an expert's tokens)
//   SGN   how the signs (bits 10-13 of the scrambled state) reach the products. The entry e as the codebook has it, turned
//         (a table of all four turns, 16 KB of local memory):
//         0  e with the negated bytes flipped (a mask made with two 32-bit multiplies), and the +1 of a negation as a
//            second product
//         1  flipped only, no second product: ~x = -(x + 1/2) - 1/2, so the table holds value - 1/2, rounded (not exact)
//         5  as 0, the mask in 16-bit steps (JOIN2: its halves joined with shifts)
//         8  as 0, the mask's first multiply as shifts
//         6  as 0, the mask from a table (1 KB, a copy for each bank of local memory)
//         4  the entry's two halves looked up apart, already turned and signed (one table of 32 KB instead)
//         7  the activations' 16 sign patterns a step in local memory (a work-group stays with one expert): a second
//            lookup, then one product (one vector)
//   CK    chunks an item: 9 the whole tile, its sums as floats of its own; 3 or 1 a part of it, its integer sums added
//         into one row a slot with atomics (exact whatever the order; the row must start at zero, and all its tiles
//         have one activation scale, applied by the next kernel)
//   PROBE a measurement, wrong results: 1 no lookups, 2 every item reads the first item's weights, 3 no scramble
// Measured (the Arc 140V, one token's 48 passes of 8 experts, ms, 2026-12-25; docs/neutrino2.md): SGN 0 at CK 3 9.7-10.5, at
// CK 9 10.1-10.6 (1-4 % slower in the same run); SGN 1 9.9-10.1; 5, 7 and 8 10.4-10.9; 6 12.8; 4 13.8; the matrix units
// 12.0-12.5. No lookups at all 9.0, every weight from the cache 9.8: mostly arithmetic, not memory; what else holds it
// is for the hardware counters. Dropped from this file: the codebook with a turn after
// the lookup 11.9, a copy of it for each bank 12.0; the activations' sign patterns in a register, each lane picking its
// own 21.2; the weights prefetched 1 / 2 chunks ahead 10.8 / 10.9; DP4a with 16 lanes 12.7. (SGN 3, the second multiply
// as a shift and a difference: the compiler makes it a multiply again.)

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef SG
#define SG 32
#endif
#ifndef SGN
#define SGN 0
#endif
#ifndef DOT
#define DOT 0
#endif
#ifndef TM
#define TM 1
#endif
#ifndef CK
#define CK 3
#endif
#ifndef PROBE
#define PROBE 0
#endif

#if SGN == 1 && CK != 9
#error "SGN 1 adds half the activations' sum a tile: CK 9"
#endif
#if SGN == 7 && TM != 1
#error "SGN 7 takes one vector"
#endif
#define CHUNK 16  // steps
#define CHUNKS 9  // a tile's
#define TILE_B 576

typedef __local const uchar* lptr;

inline ushort nt_scramble(ushort m) {
#if PROBE == 3
  return m;
#else
  m ^= m >> 8;
  m = (ushort)(m * (ushort)0x88B5);
  m ^= m >> 7;
  m = (ushort)(m * (ushort)0xDB2D);
  m ^= m >> 9;
  return m;
#endif
}
// The codebook entry c turned by r, at word 4 c + r: bits 0-9 and 14-15 of m side by side after a turn by 4
inline uint nt_entry(ushort m, lptr kt) {
#if PROBE == 1
  return m * 0x10001u;
#else
  return *(__local const uint*)(kt + (ushort)(rotate(m, (ushort)4) & (ushort)0x3FFC));
#endif
}
// 0xFF in each byte whose value is negated (nt_neg: 1)
inline uint nt_neg(ushort m) { return (((uint)(ushort)(m >> 10) & 15u) * 0x00204081u) & 0x01010101u; }
inline uint nt_mask(ushort m, lptr mt, ushort lane4) {
#if SGN == 5  // (bits 10-11 to bytes 0-1, bits 12-13 to bytes 2-3: b * 0x81 has bit 0 at 0 and bit 1 at 8)
  const ushort lo = (ushort)((ushort)((ushort)((ushort)(m >> 10) * (ushort)0x81) & (ushort)0x101) * (ushort)0xFF);
  const ushort hi = (ushort)((ushort)((ushort)((ushort)(m >> 12) * (ushort)0x81) & (ushort)0x101) * (ushort)0xFF);
#ifdef JOIN2
  return (uint)lo | ((uint)hi << 16);
#else
  return as_uint((ushort2)(lo, hi));
#endif
#elif SGN == 6
  return *(__local const uint*)(mt + (ushort)((ushort)((m >> 4) & (ushort)0x3C0) | lane4));
#elif SGN == 8  // (shifts for the first multiply)
  uint t = (uint)(ushort)(m >> 10) & 15u;
  t |= t << 14;
  t |= t << 7;
  return (t & 0x01010101u) * 255u;
#else
  return nt_neg(m) * 255u;
#endif
}

// Step s's state from the chunk's words, h[0] the word before the chunk
#define NT_STATE(h, s, R)                                                                              \
  ((((s) + 1) * (R)) % 16 == 0 ? (h)[((s) + 1) * (R) / 16]                                             \
                               : (ushort)(((h)[((s) + 1) * (R) / 16] << ((((s) + 1) * (R)) % 16)) |    \
                                          ((h)[((s) + 1) * (R) / 16 + 1] >> (16 - (((s) + 1) * (R)) % 16))))

// A chunk's R words into h[1 .. R]. They are 32 rows wide: a 16-lane sub-group reads its half of each
inline void nt_load(__global const ushort* p, const int R, ushort* h) {
#if SG == 32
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
#else
#pragma unroll
  for (int k = 0; k < R; ++k) h[1 + k] = intel_sub_group_block_read_us(p + 32 * k);
#endif
}

#if TM == 1
typedef int acc_t;
typedef short xa_t;
#elif TM == 2
typedef int2 acc_t;
typedef short2 xa_t;
#elif TM == 4
typedef int4 acc_t;
typedef short4 xa_t;
#else
typedef int8 acc_t;
typedef short8 xa_t;
#endif

// 16 steps: sum += the products with each vector's activations (ap[t], the tile's); neg: what comes off at the end
inline __attribute__((always_inline)) void nt_chunk(const ushort* h, const int R, int c, __global const uchar* const* ap,
                                                    lptr kt, lptr mt, ushort lane4, int* sum, int* neg) {
#if DOT == 1
#pragma unroll
  for (int o = 0; o < CHUNK; o += 8) {
    int8 w, g;
    uint* wp = (uint*)&w;
    uint* gp = (uint*)&g;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const ushort m = nt_scramble(NT_STATE(h, o + s, R));
      gp[s] = nt_mask(m, mt, lane4);
      wp[s] = nt_entry(m, kt) ^ gp[s];
    }
    xa_t a;
    short* as = (short*)&a;
#pragma unroll
    for (int t = 0; t < TM; ++t)
      as[t] = (short)intel_sub_group_block_read_us((__global const ushort*)(ap[t] + (size_t)(c * CHUNK + o) * 4));
    *(acc_t*)sum = intel_sub_group_i8_i8_matrix_mad_k32(a, w, *(acc_t*)sum);
#if SGN != 1
    *(acc_t*)neg = intel_sub_group_i8_i8_matrix_mad_k32(a, g, *(acc_t*)neg);
#endif
  }
#else
  // (SG 16: lane s holds step s's four activations; SG 32: lanes 16-31 the next chunk's, not used)
  uint a[TM];
#if SGN != 7
#pragma unroll
  for (int t = 0; t < TM; ++t) a[t] = intel_sub_group_block_read((__global const uint*)(ap[t] + (size_t)c * CHUNK * 4));
#endif
#pragma unroll
  for (int s = 0; s < CHUNK; ++s) {
    const ushort m = nt_scramble(NT_STATE(h, s, R));
#if SGN == 4
    // (values 0-1: the entry turned by r, signs in bits 10-11; values 2-3: turned by r + 2, signs in bits 12-13. The
    //  index: 4 c + r, then the two signs)
    const ushort ct = rotate(m, (ushort)2) & (ushort)0xFFF;
    const ushort i0 = (ushort)((ushort)(ct << 3) | (ushort)((m >> 9) & (ushort)6));
    const ushort i1 = (ushort)((ushort)((ushort)(ct ^ (ushort)2) << 3) | (ushort)((m >> 11) & (ushort)6));
    const uint w = as_uint((ushort2)(*(__local const ushort*)(kt + i0), *(__local const ushort*)(kt + i1)));
#pragma unroll
    for (int t = 0; t < TM; ++t) sum[t] += dot_4x8packed_ss_int(w, sub_group_broadcast(a[t], s));
#elif SGN == 7
    const uint as = *(__local const uint*)(mt + (uint)((c * CHUNK + s) * 64) + (ushort)((m >> 8) & (ushort)0x3C));
    sum[0] += dot_4x8packed_ss_int(nt_entry(m, kt), as);
#else
    const uint k = nt_mask(m, mt, lane4), w = nt_entry(m, kt) ^ k;
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const uint as = sub_group_broadcast(a[t], s);
      sum[t] += dot_4x8packed_ss_int(w, as);
#if SGN != 1
      neg[t] += dot_4x8packed_ss_int(k, as);  // (the mask's bytes are -1)
#endif
    }
#endif
  }
#endif
}

// One tile of rate R at p: the word before its first is its last (the stream is a circle)
#define NT_TILE(R)                                                                                                        \
  inline void nt_tile##R(__global const ushort* p, __global const uchar* const* ap, lptr kt, lptr mt, ushort lane4,       \
                         int c0, int* sum, int* neg) {                                                                   \
    ushort h[10];                                                                                                         \
    h[0] = intel_sub_group_block_read_us(p + (size_t)((c0 ? c0 : CHUNKS) * R - 1) * 32);                                  \
    for (int c = c0; c < c0 + CK; ++c) {                                                                                  \
      nt_load(p + (size_t)c * R * 32, R, h);                                                                              \
      nt_chunk(h, R, c, ap, kt, mt, lane4, sum, neg);                                                                     \
      h[0] = h[R];                                                                                                        \
    }                                                                                                                     \
  }
NT_TILE(4)
NT_TILE(5)
NT_TILE(6)
NT_TILE(7)
NT_TILE(8)

// data: the layer's experts; scale: an f16 a row and expert ([expert][N]); tiles: per expert tile {expert, rate, first
// 16-bit word / 32, first slot, slots, 0, 0, 0}; arow: slot -> its activation row; act: rows of tpr * 576 int8; asc:
// [row][tpr] {scale, half the activations' sum}; out: [slot][tpr][N]
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void nt_mv(__global const ushort* data, __global const ushort* scale, __global const uint* book,
                    __global const int8* tiles, __global const int* arow, __global const uchar* act,
                    __global const float2* asc, __global float* out, int ntiles, int N, int tpr) {
  const int lid = get_local_id(0), lsz = get_local_size(0), gid = get_group_id(0), ng = get_num_groups(0);
#if SGN == 4
  __local uint kt[8192];
  for (int i = lid; i < 8192; i += lsz) {  // (word i: the pairs 2 i and 2 i + 1; pair: 4 c + r, sign 1, sign 0)
    const uint e = book[i >> 3], s = 8 * ((i >> 1) & 3);
    const char4 v = as_char4((e >> s) | (e << ((32 - s) & 31)));
    const char y = (char)(i & 1 ? -v.y : v.y);
    kt[i] = as_uint((char4)(v.x, y, (char)-v.x, y));
  }
#else
  __local uint kt[4096];
  for (int i = lid; i < 4096; i += lsz) {
    const uint e = book[i >> 2], s = 8 * (i & 3);
    kt[i] = (e >> s) | (e << ((32 - s) & 31));
  }
#endif
#if SGN == 6
  __local uint mk[256];
  for (int i = lid; i < 256; i += lsz) mk[i] = nt_neg((ushort)((i >> 4) << 10)) * 255u;
#elif SGN == 7  // (this group's expert: its activations, each step's four values under the 16 sign patterns)
  __local uint mk[4 * 144 * 16];
  const int wt = gid % ntiles;
  {
    __global const uint* x = (__global const uint*)(act + (size_t)arow[tiles[wt].s3] * tpr * TILE_B);
    for (int i = lid; i < tpr * 144 * 16; i += lsz) {
      const uint n = nt_neg((ushort)((i & 15) << 10));
      const uint e = x[i >> 4] ^ (n * 255u);  // (then + 1 in the flipped bytes, no carry between bytes)
      mk[i] = ((e & 0x7F7F7F7Fu) + n) ^ (e & 0x80808080u);
    }
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  const ushort lane4 = (ushort)((get_sub_group_local_id() & 15) * 4);
  const int nsg = get_num_sub_groups(), sgi = get_sub_group_id(), per = N / SG * tpr * (CHUNKS / CK);
#if SGN == 7  // (an expert's groups share its items)
  const int gpe = max(1, ng / ntiles), end = (wt + 1) * per, step = gpe * nsg;
  if (gid / ntiles >= gpe) return;  // (a group left over: its items would be added twice)
  for (int vi = wt * per + sgi * gpe + gid / ntiles; vi < end; vi += step) {
#else  // (the last, partial turn falls on every group, so on every Xe-core)
  const int end = ntiles * per, step = ng * nsg;
  for (int vi = sgi * ng + gid; vi < end; vi += step) {
#endif
    const int ti = vi / per, q0 = vi % per, c0 = q0 % (CHUNKS / CK) * CK, q = q0 / (CHUNKS / CK), b = q / tpr, k = q % tpr;
    const int8 tl = tiles[ti];
    const int e = tl.s0, R = tl.s1, r0 = tl.s3, nr = tl.s4, b32 = b * SG / 32;
#if PROBE == 2
    __global const ushort* p = data;
#else
    __global const ushort* p = data + ((size_t)tl.s2 + (size_t)(b32 * tpr + k) * CHUNKS * R) * 32 + (b * SG) % 32;
#endif
    __global const uchar* ap[TM];
    int rows[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      rows[t] = arow[r0 + min(t, nr - 1)];
      ap[t] = act + ((size_t)rows[t] * tpr + k) * TILE_B;
    }
#if SGN == 6
    lptr mt = (lptr)mk;
#elif SGN == 7
    lptr mt = (lptr)(mk + k * 144 * 16);
#else
    lptr mt = (lptr)kt;
#endif
#if TM == 1
    int sum[1] = {0}, neg[1] = {0};
#else
    acc_t sumv = 0, negv = 0;
    int* sum = (int*)&sumv;
    int* neg = (int*)&negv;
#endif
    switch (R) {
      case 4: nt_tile4(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      case 5: nt_tile5(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      case 6: nt_tile6(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      case 7: nt_tile7(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      default: nt_tile8(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
    }
#if CK < 9
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t >= nr) break;  // (uniform)
      atomic_fetch_add_explicit((volatile __global atomic_int*)out + (size_t)(r0 + t) * N + b * SG + get_sub_group_local_id(),
                                sum[t] - neg[t], memory_order_relaxed);
    }
#else
    const float sc = convert_float(as_half(intel_sub_group_block_read_us(scale + (size_t)e * N + b * SG))) * (1.0f / 36.0f);
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t >= nr) break;  // (uniform)
      const float2 a = asc[rows[t] * tpr + k];
      float v = convert_float(sum[t] - neg[t]);
#if SGN == 1
      v += a.y;
#endif
      intel_sub_group_block_write((__global uint*)(out + ((size_t)(r0 + t) * tpr + k) * N + b * SG), as_uint(v * a.x * sc));
    }
#endif
  }
}
