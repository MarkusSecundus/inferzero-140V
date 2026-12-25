// Neutrino-2's trellis decoder for GPUs with 64-byte registers and 128 KB of local memory (Xe2: the Arc 140V, B-series),
// its inner loop in the GPU's own instructions (inline vISA). The code and the other GPUs' kernels: neutrino.cl; the
// forms tried and their times: bench/neutrino_bench.cl; why it looks like this: docs/neutrino2.md.
//  - A step is one lookup: the table (128 KB a Xe-core) holds an entry turned and with its first three signs, so only the
//    fourth sign is left. Its index takes in the scramble's last step (nt_x_book in engine_neutrino.h).
//  - Sub-groups of 16, but every instruction works on 32 rows: a work-group is limited to 1,024 items, which with 16
//    lanes are all 64 threads of a Xe-core, and there is room for one table a core.
// Local memory serves about 8 lookups a clock and core whatever the table's size or layout: that is what limits it now.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define NT_BOOK (1.0f / 36.0f)  // (the codebook's int8 values are 36 times the weight before its row's scale)
#define CHUNK 16   // steps
#define CHUNKS 9   // a tile's
#define ITEM_CH 3  // an item's (nt_mv)
#define TILE_B 576
#ifndef TM
#define TM 1
#endif
#ifndef DP
#define DP (TM > 1)  // (several vectors: their products on the matrix units)
#endif

// ---- One step for 32 rows. %1 / %4: the registers of 32 words its state lies in, from bit K of the first's
// (x ^= x >> 8, * 0x88B5, ^= >> 7, * 0xDB2D; the index is (y rol 2) ^ (y >> 7), its bit 15 the fourth sign.
//  The multiplies are signed ones: an unsigned one the compiler puts into the accumulator, which keeps more than 16 bits
//  for the shift that follows: wrong indices)
#ifdef NG
#define NT_L "16"  // (rows an instruction)
#else
#define NT_L "32"
#endif
#define NT_DECL                                                                                                 \
  "{\n.decl NX v_type=G type=uw num_elts=32 align=GRF\n.decl NXS v_type=G type=w num_elts=32 alias=<NX,0>\n"    \
  ".decl NXB v_type=G type=ub num_elts=64 alias=<NX,0>\n.decl NY v_type=G type=uw num_elts=32 align=GRF\n"      \
  ".decl NYS v_type=G type=w num_elts=32 alias=<NY,0>\n.decl NZ v_type=G type=uw num_elts=32 align=GRF\n"       \
  ".decl NO v_type=G type=ud num_elts=32 align=GRF\n"                                                 \
  ".decl NP v_type=P num_elts=32\n"
#define NT_INDEX                                                                                                \
  "mul (M1_NM, " NT_L ") NXS(0,0)<1> NYS(0,0)<1;1,0> -30539:w\n"                                                      \
  "shr (M1_NM, " NT_L ") NY(0,0)<1> NX(0,0)<1;1,0> 0x7:uw\n"                                                          \
  "xor (M1_NM, " NT_L ") NX(0,0)<1> NX(0,0)<1;1,0> NY(0,0)<1;1,0>\n"                                                  \
  "mul (M1_NM, " NT_L ") NYS(0,0)<1> NXS(0,0)<1;1,0> -9427:w\n"                                                       \
  "rol (M1_NM, " NT_L ") NX(0,0)<1> NY(0,0)<1;1,0> 0x2:uw\n"                                                          \
  "shr (M1_NM, " NT_L ") NZ(0,0)<1> NY(0,0)<1;1,0> 0x7:uw\n"                                                          \
  "bfn.x60 (M1_NM, " NT_L ") NY(0,0)<1> NX(0,0)<1;1,0> NZ(0,0)<1;1,0> 0x7FFF:uw\n"  /* ((x ^ z) & 0x7FFF) */          \
  "shl (M1_NM, " NT_L ") NO(0,0)<1> NY(0,0)<1;1,0> 0x2:uw\n"                                                          \
  "cmp.lt (M1_NM, " NT_L ") NP NXS(0,0)<1;1,0> 0x0:w\n"
#define NT_STATE_K(K, K1)                                                                                       \
  ".decl N0 v_type=G type=uw num_elts=32 alias=<%1,0>\n.decl N1 v_type=G type=uw num_elts=32 alias=<%4,0>\n"    \
  "shl (M1_NM, " NT_L ") NX(0,0)<1> N0(0,0)<1;1,0> " #K ":uw\n"                                                       \
  "shr (M1_NM, " NT_L ") NY(0,0)<1> N1(0,0)<1;1,0> " #K1 ":uw\n"                                                      \
  "or (M1_NM, " NT_L ") NX(0,0)<1> NX(0,0)<1;1,0> NY(0,0)<1;1,0>\n"                                                   \
  "xor (M1_NM, " NT_L ") NY(0,0)<1> NX(0,0)<1;1,0> NXB(0,1)<2;1,0>\n"  /* (the high byte as an operand: >> 8) */
#define NT_STATE_0                                                                                              \
  ".decl N0 v_type=G type=uw num_elts=32 alias=<%1,0>\n.decl N0B v_type=G type=ub num_elts=64 alias=<%1,0>\n"   \
  "xor (M1_NM, " NT_L ") NY(0,0)<1> N0(0,0)<1;1,0> N0B(0,1)<2;1,0>\n"

#if defined(NG) || DP  // (a step's register in 8 of them)
#define NT_AT_0 "0"
#define NT_AT_1 "64"
#define NT_AT_2 "128"
#define NT_AT_3 "192"
#define NT_AT_4 "256"
#define NT_AT_5 "320"
#define NT_AT_6 "384"
#define NT_AT_7 "448"
#define NT_AT_8 "0"
#define NT_AT_9 "64"
#define NT_AT_10 "128"
#define NT_AT_11 "192"
#define NT_AT_12 "256"
#define NT_AT_13 "320"
#define NT_AT_14 "384"
#define NT_AT_15 "448"
#endif
#ifdef NG
// (the matrix units' layout, 8 steps deep: w[half of the chunk], a register a step; the fourth sign on the entry's top byte)
#define NT_LOOK(S)                                                                                              \
  ".decl NV v_type=G type=d num_elts=128 alias=<%0,0>\n"                                                        \
  ".decl NWL v_type=G type=d num_elts=16 alias=<NV," NT_AT_##S ">\n.decl NWLB v_type=G type=b num_elts=64 alias=<NWL,0>\n" \
  "lsc_load.slm (M1_NM, 16) NWL:d32 flat[NO]:a32\n"                                                             \
  "(NP) mov (M1_NM, 16) NWLB(0,3)<4> (-)NWLB(0,3)<4;1,0>\n}\n"
#define NT_OUT(S) "+rw"(w[(S) >> 3])
#define NT_IN "rw"(0), "rw"(0)
#define NT_THEN(S)
#elif TM == 1
// (one vector: the sign chooses between the step's activations a and a3, the same with the last value negated)
#define NT_LOOK(S)                                                                                              \
  ".decl NW v_type=G type=d num_elts=32 align=GRF\n.decl NA v_type=G type=d num_elts=32 align=GRF\n"             \
  "lsc_load.slm (M1_NM, 32) NW:d32 flat[NO]:a32\n"                                                              \
  "(NP) sel (M1_NM, 32) NA(0,0)<1> %3(0," #S ")<0;1,0> %2(0," #S ")<0;1,0>\n"                                    \
  "dp4a (M1_NM, 32) %0(0,0)<1> %0(0,0)<1;1,0> NW(0,0)<1;1,0> NA(0,0)<1;1,0>\n}\n"
#define NT_OUT(S) "+rw"(sum[0])
#define NT_IN "rw"(a[0]), "rw"(a3)
#define NT_THEN(S)
#elif DP
// (several vectors: the products on the matrix units, their 8 steps' entries side by side: w[half of the chunk], rows 0-15
//  in its registers 0-7, rows 16-31 in 8-15)
#define NT_LOOK(S)                                                                                              \
  ".decl NV v_type=G type=d num_elts=256 alias=<%0,0>\n.decl NU v_type=G type=d num_elts=128 alias=<NV,512>\n"  \
  ".decl NWL v_type=G type=d num_elts=16 alias=<NV," NT_AT_##S ">\n.decl NWLB v_type=G type=b num_elts=64 alias=<NWL,0>\n" \
  ".decl NWH v_type=G type=d num_elts=16 alias=<NU," NT_AT_##S ">\n.decl NWHB v_type=G type=b num_elts=64 alias=<NWH,0>\n" \
  ".decl NOH v_type=G type=ud num_elts=16 alias=<NO,64>\n"                                                      \
  "lsc_load.slm (M1_NM, 16) NWL:d32 flat[NO]:a32\n"                                                             \
  "lsc_load.slm (M1_NM, 16) NWH:d32 flat[NOH]:a32\n"                                                            \
  "(NP) mov (M1_NM, 16) NWLB(0,3)<4> (-)NWLB(0,3)<4;1,0>\n"                                                     \
  "(NP) mov (M5_NM, 16) NWHB(0,3)<4> (-)NWHB(0,3)<4;1,0>\n}\n"
#define NT_OUT(S) "+rw"(w[(S) >> 3])
#define NT_IN "rw"(0), "rw"(0)
#define NT_THEN(S)
#else
#define NT_LOOK(S)                                                                                              \
  ".decl NWB v_type=G type=b num_elts=128 alias=<%0,0>\n"                                                       \
  "lsc_load.slm (M1_NM, 32) %0:d32 flat[NO]:a32\n"                                                              \
  "(NP) mov (M1_NM, 32) NWB(0,3)<4> (-)NWB(0,3)<4;1,0>\n}\n"
#define NT_OUT(S) "=rw"(w)
#define NT_IN "rw"(0), "rw"(0)
#define NT_THEN(S)                                                                                              \
  _Pragma("unroll") for (int t = 0; t < TM; ++t)                                                                \
    __asm__("dp4a (M1_NM, 32) %0(0,0)<1> %0(0,0)<1;1,0> %1(0,0)<1;1,0> %2(0," #S ")<0;1,0>\n"                    \
            : "+rw"(sum[t]) : "rw"(w), "rw"(a[t]))
#endif
#define NT_S(S, A0, A1, K, K1) __asm__(NT_DECL NT_STATE_K(K, K1) NT_INDEX NT_LOOK(S) : NT_OUT(S) : "rw"(A0), NT_IN, "rw"(A1)); NT_THEN(S)
#define NT_S0(S, A0) __asm__(NT_DECL NT_STATE_0 NT_INDEX NT_LOOK(S) : NT_OUT(S) : "rw"(A0), NT_IN); NT_THEN(S)

// ---- The 16 steps of a chunk at each rate: h[0] the word before the chunk, h[1 .. rate] its words; step s's state ends
// with bit (s + 1) * rate of them. MID: what is done with the first 8 steps
#define NT_CH4(h, MID)                                                                                          \
  NT_S(0, h[0], h[1], 4, 12); NT_S(1, h[0], h[1], 8, 8); NT_S(2, h[0], h[1], 12, 4); NT_S0(3, h[1]);              \
  NT_S(4, h[1], h[2], 4, 12); NT_S(5, h[1], h[2], 8, 8); NT_S(6, h[1], h[2], 12, 4); NT_S0(7, h[2]); MID;         \
  NT_S(8, h[2], h[3], 4, 12); NT_S(9, h[2], h[3], 8, 8); NT_S(10, h[2], h[3], 12, 4); NT_S0(11, h[3]);            \
  NT_S(12, h[3], h[4], 4, 12); NT_S(13, h[3], h[4], 8, 8); NT_S(14, h[3], h[4], 12, 4); NT_S0(15, h[4])
#define NT_CH5(h, MID)                                                                                          \
  NT_S(0, h[0], h[1], 5, 11); NT_S(1, h[0], h[1], 10, 6); NT_S(2, h[0], h[1], 15, 1); NT_S(3, h[1], h[2], 4, 12); \
  NT_S(4, h[1], h[2], 9, 7); NT_S(5, h[1], h[2], 14, 2); NT_S(6, h[2], h[3], 3, 13); NT_S(7, h[2], h[3], 8, 8); MID; \
  NT_S(8, h[2], h[3], 13, 3); NT_S(9, h[3], h[4], 2, 14); NT_S(10, h[3], h[4], 7, 9); NT_S(11, h[3], h[4], 12, 4); \
  NT_S(12, h[4], h[5], 1, 15); NT_S(13, h[4], h[5], 6, 10); NT_S(14, h[4], h[5], 11, 5); NT_S0(15, h[5])
#define NT_CH6(h, MID)                                                                                          \
  NT_S(0, h[0], h[1], 6, 10); NT_S(1, h[0], h[1], 12, 4); NT_S(2, h[1], h[2], 2, 14); NT_S(3, h[1], h[2], 8, 8);  \
  NT_S(4, h[1], h[2], 14, 2); NT_S(5, h[2], h[3], 4, 12); NT_S(6, h[2], h[3], 10, 6); NT_S0(7, h[3]); MID;        \
  NT_S(8, h[3], h[4], 6, 10); NT_S(9, h[3], h[4], 12, 4); NT_S(10, h[4], h[5], 2, 14); NT_S(11, h[4], h[5], 8, 8); \
  NT_S(12, h[4], h[5], 14, 2); NT_S(13, h[5], h[6], 4, 12); NT_S(14, h[5], h[6], 10, 6); NT_S0(15, h[6])
#define NT_CH7(h, MID)                                                                                          \
  NT_S(0, h[0], h[1], 7, 9); NT_S(1, h[0], h[1], 14, 2); NT_S(2, h[1], h[2], 5, 11); NT_S(3, h[1], h[2], 12, 4);  \
  NT_S(4, h[2], h[3], 3, 13); NT_S(5, h[2], h[3], 10, 6); NT_S(6, h[3], h[4], 1, 15); NT_S(7, h[3], h[4], 8, 8); MID; \
  NT_S(8, h[3], h[4], 15, 1); NT_S(9, h[4], h[5], 6, 10); NT_S(10, h[4], h[5], 13, 3); NT_S(11, h[5], h[6], 4, 12); \
  NT_S(12, h[5], h[6], 11, 5); NT_S(13, h[6], h[7], 2, 14); NT_S(14, h[6], h[7], 9, 7); NT_S0(15, h[7])
#define NT_CH8(h, MID)                                                                                          \
  NT_S(0, h[0], h[1], 8, 8); NT_S0(1, h[1]); NT_S(2, h[1], h[2], 8, 8); NT_S0(3, h[2]);                          \
  NT_S(4, h[2], h[3], 8, 8); NT_S0(5, h[3]); NT_S(6, h[3], h[4], 8, 8); NT_S0(7, h[4]); MID;                      \
  NT_S(8, h[4], h[5], 8, 8); NT_S0(9, h[5]); NT_S(10, h[5], h[6], 8, 8); NT_S0(11, h[6]);                        \
  NT_S(12, h[6], h[7], 8, 8); NT_S0(13, h[7]); NT_S(14, h[7], h[8], 8, 8); NT_S0(15, h[8])

// A chunk's R registers (32 rows' words each) into h[1 .. R]
inline void nt_load(__global const uint* p, const int R, uint* h) {
  if (R == 8) {
    const uint8 v = intel_sub_group_block_read8(p);
    h[1] = v.s0, h[2] = v.s1, h[3] = v.s2, h[4] = v.s3, h[5] = v.s4, h[6] = v.s5, h[7] = v.s6, h[8] = v.s7;
    return;
  }
  const uint4 v = intel_sub_group_block_read4(p);
  h[1] = v.s0, h[2] = v.s1, h[3] = v.s2, h[4] = v.s3;
  if (R == 5) h[5] = intel_sub_group_block_read(p + 64);
  if (R >= 6) {
    const uint2 w = intel_sub_group_block_read2(p + 64);
    h[5] = w.s0, h[6] = w.s1;
  }
  if (R == 7) h[7] = intel_sub_group_block_read(p + 96);
}
// The table into local memory, by the 64 (WGS = 1024) or 32 threads of the group
#define NT_STAGE(book)                                                                                          \
  __local uint kt[32768];                                                                                       \
  {                                                                                                             \
    const int n = 32768 / 128 / get_num_sub_groups();                                                           \
    for (int i = get_sub_group_id() * n; i < (get_sub_group_id() + 1) * n; ++i)                                 \
      intel_sub_group_block_write8(kt + i * 128, intel_sub_group_block_read8((book) + i * 128));                \
  }                                                                                                             \
  barrier(CLK_LOCAL_MEM_FENCE);
// (kt must be a kernel's only local variable: the lookups take it to lie at offset 0)

#ifdef NG
// ---- An expert matrix times a prompt chunk's int8 rows on the matrix units: as neutrino.cl's nt_mm, an item 16 rows (32 with
// 256 registers: fewer lookups but half the threads, slower). grid (groups * lws), local (lws): 16 lanes
inline void nt_loadh(__global const uint* p, const int R, ushort* h) {
#pragma unroll
  for (int k = 0; k < R; ++k) h[1 + k] = intel_sub_group_block_read_us((__global const ushort*)p + 32 * k);
}
#define NT_LAST(p) intel_sub_group_block_read_us((__global const ushort*)(p))
#ifndef GB
#define GB 4  // (groups of 8 slots between two branches: their loads go out together. Rows past nr: other slots' or the
#endif        //  buffer's slack, their sums not written)
inline __attribute__((always_inline)) void nt_acts(size_t pc, __global const uchar* act, short8* a) {
#pragma unroll
  for (int g = 0; g < GB; ++g) a[g] = as_short8(intel_sub_group_block_read_us8((__global const ushort*)(act + (pc + g * 8) * 32)));
}
#ifdef LATE
#define NT_PRE(half)
#else
#define NT_PRE(half) nt_acts(pc + (half) * S, act, af)  // (the first groups' before the steps that decode their weights)
#endif
#define NT_MID(half) nt_dpas(&w[half], pc + (half) * S, act, nr, S, acc, af)
inline __attribute__((always_inline)) void nt_dpas(const int8* w, size_t pc, __global const uchar* act, int nr, int S, int8* acc, short8* af) {
#pragma unroll
  for (int g0 = 0; g0 < NG; g0 += GB)
    if (g0 * 8 < nr) {  // (uniform)
      short8 a[GB];
#ifndef LATE
      if (g0 == 0) {
#pragma unroll
        for (int g = 0; g < GB; ++g) a[g] = af[g];
      } else
#endif
        nt_acts(pc + g0 * 8, act, a);
#pragma unroll
      for (int g = 0; g < GB; ++g) acc[g0 + g] = intel_sub_group_i8_i8_matrix_mad_k32(a[g], *w, acc[g0 + g]);
    }
}
#define NT_TILE(R)                                                                                              \
  inline void nt_tile##R(__global const uint* p, __global const uchar* act, size_t pc0, int nr, int S, int8* acc) { \
    ushort h[10];                                                                                                 \
    h[0] = NT_LAST(p + (size_t)(CHUNKS * R - 1) * 16);                                                          \
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < CHUNKS; ++c) {                                   \
      nt_loadh(p + (size_t)c * R * 16, R, h);                                                                   \
      const size_t pc = pc0 + (size_t)c * 2 * S;                                                                \
      int8 w[2];                                                                                                \
      short8 af[GB];                                                                                            \
      NT_PRE(0);                                                                                                \
      NT_CH##R(h, NT_MID(0); NT_PRE(1));                                                                        \
      NT_MID(1);                                                                                                \
      h[0] = h[R];                                                                                              \
    }                                                                                                           \
  }
NT_TILE(4)
NT_TILE(5)
NT_TILE(6)
NT_TILE(7)
NT_TILE(8)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_mm(__global const uint* data, __global const int2* tab, __global const uint* book,
                    __global const int* tiles, __global const uchar* act, __global int* sum_out, __global int* sexp,
                    int N, int tpr, int S
#ifdef HOUT  // (the products themselves, as halves, not the integer sums: half the memory a chunk's slots pass through.
             //  scale: f16 [expert][N]; a slot's activation scale fa[ix[slot]], or fa[slot] without IX; es: the expert's)
                    , __global const ushort* scale, __global const float* fa, __global const int* ix, __global const float* es
#endif
                    ) {
  NT_STAGE(book)
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id(), nb = N / 16;
  for (int vi = get_sub_group_id() * ng + get_group_id(0); vi < tiles[0] * nb; vi += ng * nsg) {
    const int ti = vi / nb, b = vi % nb;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2], R = tab[e].y;
    if (b == 0)
      for (int t = lane; t < nr; t += 16) sexp[r0 + t] = e;
    int8 acc[NG];
#pragma unroll
    for (int g = 0; g < NG; ++g) acc[g] = 0;
    for (int k = 0; k < tpr; ++k) {
      __global const uint* p = data + ((size_t)tab[e].x + (size_t)(b / 2 * tpr + k) * CHUNKS * R) * 16 + b % 2 * 8;
      // (SPAN: a tile's inputs side by side, [piece][slot of the tile][32]; else [piece][slot of all S][32], where a tile's 72
      //  pieces lie a megabyte apart, a memory page each)
#ifdef SPAN
      const int Sx = nr;
      const size_t pc = (size_t)r0 * tpr * 18 + (size_t)(k * 18) * nr;
#else
      const int Sx = S;
      const size_t pc = (size_t)(k * 18) * S + r0;
#endif
      switch (R) {
        case 4: nt_tile4(p, act, pc, nr, Sx, acc); break;
        case 5: nt_tile5(p, act, pc, nr, Sx, acc); break;
        case 6: nt_tile6(p, act, pc, nr, Sx, acc); break;
        case 7: nt_tile7(p, act, pc, nr, Sx, acc); break;
        default: nt_tile8(p, act, pc, nr, Sx, acc); break;
      }
    }
#ifdef HOUT
    const float sc = convert_float(as_half(intel_sub_group_block_read_us(scale + (size_t)e * N + b * 16))) * NT_BOOK
#ifdef IX
                     * es[e]
#endif
        ;
#endif
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (g * 8 + i < nr) {
          const int slot = r0 + g * 8 + i;
#ifdef HOUT
#ifdef IX
          const float f = fa[ix[slot]];
#else
          const float f = fa[slot];
#endif
          intel_sub_group_block_write_us((__global ushort*)sum_out + (size_t)slot * N + b * 16,
                                         as_ushort(convert_half(convert_float(((int*)&acc[g])[i]) * sc * f)));
#else
          intel_sub_group_block_write((__global uint*)sum_out + (size_t)slot * N + b * 16, ((uint*)&acc[g])[i]);
#endif
        }
  }
}
#else
// ---- Chunks c0 .. c0 + n - 1 of the tile of rate R at p, for 32 rows and up to TM vectors (ap[t]: the tile's 576 int8);
// the word before the tile's first is its last (the stream is a circle)
#if TM == 1
#define NT_W
#define NT_A3 const uint a3 = (a[0] ^ 0xFF000000u) + 0x01000000u;  /* (the last of each four negated: ~x + 1) */
#elif DP
#define NT_W uint16 w[2];
#define NT_A3
#else
#define NT_W uint2 w;
#define NT_A3
#endif
#if DP  // (a systolic product takes 2, 4 or 8 vectors: the last again for the missing ones)
#if TM == 2
#define DPM 2
#elif TM <= 4
#define DPM 4
#else
#define DPM 8
#endif
#define DPT_(t, n) t##n
#define DPT(t, n) DPT_(t, n)
#define NT_ACC DPT(int, DPM) acl = 0, ach = 0;
#define NT_DP                                                                                                   \
  _Pragma("unroll") for (int f = 0; f < 2; ++f) {                                                               \
    DPT(short, DPM) av;                                                                                         \
    _Pragma("unroll") for (int t = 0; t < DPM; ++t)                                                             \
      ((short*)&av)[t] = as_short(intel_sub_group_block_read_us((__global const ushort*)(ap[min(t, TM - 1)] + c * 64 + f * 32))); \
    acl = intel_sub_group_i8_i8_matrix_mad_k32(av, as_int8(w[f].lo), acl);                                      \
    ach = intel_sub_group_i8_i8_matrix_mad_k32(av, as_int8(w[f].hi), ach);                                      \
  }
#define NT_ACCOUT                                                                                               \
  _Pragma("unroll") for (int t = 0; t < TM; ++t) sum[t] += (int2)(((int*)&acl)[t], ((int*)&ach)[t]);
#define NT_ALOAD
#else
#define NT_ACC
#define NT_DP
#define NT_ACCOUT
#define NT_ALOAD                                                                                                \
      uint a[TM];                                                                                               \
      _Pragma("unroll") for (int t = 0; t < TM; ++t) a[t] = intel_sub_group_block_read((__global const uint*)ap[t] + c * 16);
#endif
#define NT_ITEM(R)                                                                                              \
  inline void nt_item##R(__global const uint* p, __global const uchar* const* ap, int c0, int n, int2* sum) {      \
    uint h[10];                                                                                                 \
    h[0] = intel_sub_group_block_read(p + (size_t)((c0 ? c0 : CHUNKS) * R - 1) * 16);                           \
    NT_ACC                            \
    __attribute__((opencl_unroll_hint(1))) for (int c = c0; c < c0 + n; ++c) {                                  \
      nt_load(p + (size_t)c * R * 16, R, h);                                                                    \
      NT_ALOAD NT_A3 NT_W                                                                                                       \
      NT_CH##R(h, );                                                                                                    \
      NT_DP                                                                                                           \
      h[0] = h[R];                                                                                              \
    }                                                                                                           \
    NT_ACCOUT                                                                                                            \
  }
#ifdef NT_TAIL
// The output head's trellis rows, as neutrino.cl's nt_tail, for TM int8 rows at once (nl: logits a row)
#define NT_CAT(a, b) a##b
#define NT_ITEMR(R) NT_CAT(nt_item, R)
#define NT_ITEM2(R) NT_ITEM(R)
NT_ITEM2(NT_TAIL)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_tail(__global const uint* data, __global const ushort* scale, __global const uint* book,
                      __global const uchar* act, __global const float* asc, __global const int* tok, __global float* out,
                      int rows, int tpr, float cap, int oo, int nl) {
  NT_STAGE(book)
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0);
  for (int b = get_sub_group_id() * ng + get_group_id(0); b < rows / 32; b += ng * nsg) {
    int2 sum[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) sum[t] = 0;
    for (int k = 0; k < tpr; ++k) {
      __global const uchar* ap[TM];
#pragma unroll
      for (int t = 0; t < TM; ++t) ap[t] = act + (size_t)(t * tpr + k) * TILE_B;
      NT_ITEMR(NT_TAIL)(data + (size_t)(b * tpr + k) * CHUNKS * NT_TAIL * 16, ap, 0, CHUNKS, sum);
    }
    const float2 rs = convert_float2(as_half2(intel_sub_group_block_read_us2(scale + b * 32))) * NT_BOOK;
    const int2 id = as_int2(intel_sub_group_block_read2((__global const uint*)tok + b * 32));
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const float2 v = convert_float2(sum[t]) * (rs * asc[t]), o = cap * tanh(v / cap);
      out[oo + t * nl + id.x] = o.x;
      out[oo + t * nl + id.y] = o.y;
    }
  }
}
#else
NT_ITEM(4)
NT_ITEM(5)
NT_ITEM(6)
NT_ITEM(7)
NT_ITEM(8)
// An expert matrix times up to TM int8 vectors, as neutrino.cl's nt_mv (its arguments, but the table `book`)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_mv(__global const uint* data, __global const int2* tab, __global const uint* book,
                    __global const int* tiles, __global const int* stok, __global const uchar* act, int by_slot,
                    __global int* sum_out, __global int* sexp, int N, int tpr) {
  NT_STAGE(book)
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), tp = tpr * (CHUNKS / ITEM_CH), per = N / 32 * tp;
  const int end = tiles[0] * per, step = ng * nsg, lane = get_sub_group_local_id();
  for (int vi = get_sub_group_id() * ng + get_group_id(0); vi < end; vi += step) {
    const int ti = vi / per, q = vi % per, b = q / tp, k = q % tp / (CHUNKS / ITEM_CH), c0 = q % (CHUNKS / ITEM_CH) * ITEM_CH;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2], R = tab[e].y;
    __global const uint* p = data + ((size_t)tab[e].x + (size_t)(b * tpr + k) * CHUNKS * R) * 16;
    __global const uchar* ap[TM];
    int2 sum[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const int slot = r0 + min(t, nr - 1);
      ap[t] = act + ((size_t)(by_slot ? slot : stok[slot]) * tpr + k) * TILE_B;
      if (q == 0 && lane == 0) sexp[slot] = e;
      sum[t] = 0;
    }
    switch (R) {
      case 4: nt_item4(p, ap, c0, ITEM_CH, sum); break;
      case 5: nt_item5(p, ap, c0, ITEM_CH, sum); break;
      case 6: nt_item6(p, ap, c0, ITEM_CH, sum); break;
      case 7: nt_item7(p, ap, c0, ITEM_CH, sum); break;
      default: nt_item8(p, ap, c0, ITEM_CH, sum); break;
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t >= nr) break;  // (uniform)
      volatile __global atomic_int* o = (volatile __global atomic_int*)sum_out + (size_t)(r0 + t) * N + b * 32 + lane;
      atomic_fetch_add_explicit(o, sum[t].x, memory_order_relaxed);
      atomic_fetch_add_explicit(o + 16, sum[t].y, memory_order_relaxed);
    }
  }
}
#endif
#endif

