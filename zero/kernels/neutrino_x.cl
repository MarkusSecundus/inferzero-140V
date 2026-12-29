// Neutrino-2's trellis decoder for GPUs with 64-byte registers and 128 KB of local memory (Xe2: the Arc 140V,
// B-series), its inner loop in the GPU's own instructions (inline vISA). The code and the other GPUs' kernels:
// neutrino.cl; the forms tried and their times: bench/neutrino_bench.cl; why it looks like this: docs/neutrino2.md.
//  - A step is one lookup: the table (128 KB a Xe-core) holds an entry turned and with its first three signs, so only
//    the fourth sign is left. Its index takes in the scramble's last step (nt_x_book in engine_neutrino.h).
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
//  The multiplies are signed ones: an unsigned one the compiler puts into the accumulator, which keeps more than 16
//  bits for the shift that follows: wrong indices)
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
// (the matrix units' layout, 8 steps deep: w[half of the chunk], a register a step; the fourth sign on the entry's top
//  byte)
#define NT_LOOK(S)                                                                                              \
  ".decl NV v_type=G type=d num_elts=128 alias=<%0,0>\n"                                                        \
  ".decl NWL v_type=G type=d num_elts=16 alias=<NV," NT_AT_##S \
      ">\n.decl NWLB v_type=G type=b num_elts=64 alias=<NWL,0>\n" \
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
// (several vectors: the products on the matrix units, their 8 steps' entries side by side: w[half of the chunk], rows
//  0-15 in its registers 0-7, rows 16-31 in 8-15)
#define NT_LOOK(S)                                                                                              \
  ".decl NV v_type=G type=d num_elts=256 alias=<%0,0>\n.decl NU v_type=G type=d num_elts=128 alias=<NV,512>\n"  \
  ".decl NWL v_type=G type=d num_elts=16 alias=<NV," NT_AT_##S \
      ">\n.decl NWLB v_type=G type=b num_elts=64 alias=<NWL,0>\n" \
  ".decl NWH v_type=G type=d num_elts=16 alias=<NU," NT_AT_##S \
      ">\n.decl NWHB v_type=G type=b num_elts=64 alias=<NWH,0>\n" \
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
#define NT_S(S, A0, A1, K, K1) __asm__(NT_DECL NT_STATE_K(K, K1) NT_INDEX NT_LOOK(S) : NT_OUT(S) : "rw"(A0), NT_IN, \
    "rw"(A1)); NT_THEN(S)
#define NT_S0(S, A0) __asm__(NT_DECL NT_STATE_0 NT_INDEX NT_LOOK(S) : NT_OUT(S) : "rw"(A0), NT_IN); NT_THEN(S)

// ---- The 16 steps of a chunk at each rate: h[0] the word before the chunk, h[1 .. rate] its words; step s's state
// ends with bit (s + 1) * rate of them. MID: what is done with the first 8 steps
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

#ifdef PG
// ---- C [M][ldc] = asc[m] wh[n] (A W^T), A int8 rows in pieces [K / 32][row of M][32] (nt_in -DPIECES), W int8 rows as
// gemm_xw.cl takes them (16 rows side by side in words of 4 values). gemm_xw.cl's sums bit for bit, a fifth faster (32
// -> 41 TOPS, 59 with everything in the core's cache): the registers pinned as in nt_mm above, inputs and weights asked
// for as soon as the products have read the ones before, whole pieces of 16 rows in one message. A sub-group makes 32
// rows x 16 NC outputs (NC 4 or 2).
// -DHC: C as halves. 256 registers. grid and local as gemm_xw.cl's: (16 NB' rows', WGY), local (16 WGX, WGY)
#define PG_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define PG_LD1(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" : "=rw"(v) \
    : "rw"((ulong)(p)));
#define PG_LD(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" :: "rw"(v), \
    "rw"((ulong)(p)));
// 16 rows' inputs (8 registers) by 16 outputs
#define PG_MUL(c0, c1, a, w)                                                                                    \
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
                   ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n"                                               \
          "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n"                                              \
          :: "rw"(c0), "rw"(c1), "rw"(a), "rw"(w));
#define PG_COL(c, A, o) PG_MUL(c##0, c##1, A##0, w##c) PG_MUL(c##2, c##3, A##1, w##c) PG_LD(w##c, v##c, o)
#define PG_FLT(v, c)                                                                                            \
    __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
                     ".decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
      "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                 \
      "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#if NC == 4
#define PG_EACH(M, x, y) M(p, 0, x, y) M(q, 1, x, y) M(r, 2, x, y) M(s, 3, x, y)
#else
#define PG_EACH(M, x, y) M(p, 0, x, y) M(q, 1, x, y)
#endif
#define PG_VARS(c, k, x, y) int8 c##0, c##1, c##2, c##3, w##c; PG_DEF(c##0) PG_DEF(c##1) PG_DEF(c##2) PG_DEF(c##3) \
  __global const uchar* v##c = (__global const uchar*)wd + (size_t)(g0 + k) * K * 16; PG_LD1(w##c, v##c, "0x0")
#define PG_STEP(c, k, A, o) PG_COL(c, A, o)
#define PG_NEXT(c, k, x, y) v##c += 1024;
#ifdef HC
#define PG_PUT(at, v) intel_sub_group_block_write_us((__global ushort*)C + at, as_ushort(convert_half(v)));
#else
#define PG_PUT(at, v) intel_sub_group_block_write((__global uint*)C + at, as_uint(v));
#endif
#define PG_OUT8(c, k, t)                                                                                        \
  {                                                                                                             \
    float8 v;                                                                                                   \
    PG_FLT(v, c##t)                                                                                             \
    _Pragma("unroll") for (int i = 0; i < 8; ++i)                                                               \
      PG_PUT((size_t)(m0 + 8 * t + i) * ldc + (g0 + k) * 16, sub_group_broadcast(av[t / 2], (t & 1) * 8 + i) * dc \
          * ((float*)&v)[i]) \
  }
#define PG_OUT(c, k, x, y) { const float dc = as_float(intel_sub_group_block_read(wh + (size_t)(g0 + k) * 16)); \
    PG_OUT8(c, k, 0) PG_OUT8(c, k, 1) PG_OUT8(c, k, 2) PG_OUT8(c, k, 3) }
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_pgemm(__global const uint* wd, __global const uint* wh, __global const uchar* aq,
    __global const float* asc,
                       __global float* C, int M, int N, int K, int ldc, int rgroup) {
  // (which rows and outputs: gemm_xw.cl's sweep, rgroup work-groups of rows together, output block by output block)
  const int wgx = get_local_size(0) / 16, sx = get_local_id(0) / 16, NB = N / (16 * NC * wgx), rows = M / (32
      * (int)get_local_size(1));
  const int w = get_group_id(0), grp = w / (rgroup * NB), rem = w % (rgroup * NB), rin = min(rgroup, rows - grp
      * rgroup);
  const int cb = rem / rin, row = grp * rgroup + rem % rin;
  const int m0 = (row * (int)get_local_size(1) + (int)get_local_id(1)) * 32, g0 = (cb * wgx + sx) * NC, SS = M * 32;
  __global const uchar* ap = aq + (size_t)m0 * 32;
  PG_EACH(PG_VARS, 0, 0)
  ushort16 a0, a1, b0, b1;  // (the 32 rows' inputs of a piece and of the next)
  PG_LD1(a0, ap, "0x0") PG_LD1(a1, ap, "0x200") PG_LD1(b0, ap + SS, "0x0") PG_LD1(b1, ap + SS, "0x200")
  __attribute__((opencl_unroll_hint(1))) for (int h = 0; h < K / 64; ++h) {
    ap += 2 * SS;
    PG_EACH(PG_STEP, a, "0x200")
    PG_LD(a0, ap, "0x0") PG_LD(a1, ap, "0x200")
    PG_EACH(PG_STEP, b, "0x400")
    PG_LD(b0, ap + SS, "0x0") PG_LD(b1, ap + SS, "0x200")
    PG_EACH(PG_NEXT, 0, 0)
  }
  float av[2];
  av[0] = as_float(intel_sub_group_block_read((__global const uint*)(asc + m0))), av[1] =
      as_float(intel_sub_group_block_read((__global const uint*)(asc + m0 + 16)));
  PG_EACH(PG_OUT, 0, 0)
}
#elif defined(NG)
// ---- An expert matrix times a prompt chunk's int8 rows on the matrix units, as neutrino.cl's nt_mm: the products as
// halves (a slot's activation scale fa[ix[slot]], or fa[slot] without IX; es: the experts'; scale: f16 [expert][N]),
// the inputs a tile after the other
// (nt_gathert): [piece][slot of the tile][32]. grid (groups * 512), local (512): 16 lanes
// ---- An item is 32 output rows of a tile of up to 64 slots (8 groups of 8), 256 registers: a load of the slots'
// inputs serves two products. They are always asked for half a chunk ahead: as soon as the products have read their
// registers, the same registers wait for the groups' next 32 inputs, and the weights in between are decoded meanwhile.
// The sums c, the inputs a and the weights w are defined once and then changed in place by the inline code: to the
// compiler they are only read, so it keeps no second copies of them (with outputs it did, and arrays it kept in memory)
#undef NT_L
#define NT_L "32"
// (the state of two words with a multiply-add: the shifted second word + the first times 2^K)
#undef NT_STATE_K
#define NT_P2_1 "0x2"
#define NT_P2_2 "0x4"
#define NT_P2_3 "0x8"
#define NT_P2_4 "0x10"
#define NT_P2_5 "0x20"
#define NT_P2_6 "0x40"
#define NT_P2_7 "0x80"
#define NT_P2_8 "0x100"
#define NT_P2_9 "0x200"
#define NT_P2_10 "0x400"
#define NT_P2_11 "0x800"
#define NT_P2_12 "0x1000"
#define NT_P2_13 "0x2000"
#define NT_P2_14 "0x4000"
#define NT_P2_15 "-32768"
#define NT_STATE_K(K, K1)                                                                                       \
  ".decl N0 v_type=G type=w num_elts=32 alias=<%1,0>\n.decl N1 v_type=G type=uw num_elts=32 alias=<%4,0>\n"     \
  "shr (M1_NM, 32) NY(0,0)<1> N1(0,0)<1;1,0> " #K1 ":uw\n"                                                      \
  "mad (M1_NM, 32) NXS(0,0)<1> N0(0,0)<1;1,0> " NT_P2_##K ":w NYS(0,0)<1;1,0>\n"                                \
  "xor (M1_NM, 32) NY(0,0)<1> NX(0,0)<1;1,0> NXB(0,1)<2;1,0>\n"
#undef NT_LOOK
#define NT_LOOK(S)                                                                                              \
  ".decl NV v_type=G type=d num_elts=256 alias=<%0,0>\n.decl NU v_type=G type=d num_elts=128 alias=<NV,512>\n"  \
  ".decl NWL v_type=G type=d num_elts=16 alias=<NV," NT_AT_##S \
      ">\n.decl NWLB v_type=G type=b num_elts=64 alias=<NWL,0>\n" \
  ".decl NWH v_type=G type=d num_elts=16 alias=<NU," NT_AT_##S \
      ">\n.decl NWHB v_type=G type=b num_elts=64 alias=<NWH,0>\n" \
  ".decl NOH v_type=G type=ud num_elts=16 alias=<NO,64>\n"                                                      \
  "lsc_load.slm (M1_NM, 16) NWL:d32 flat[NO]:a32\n"                                                             \
  "lsc_load.slm (M1_NM, 16) NWH:d32 flat[NOH]:a32\n"                                                            \
  "(NP) mov (M1_NM, 16) NWLB(0,3)<4> (-)NWLB(0,3)<4;1,0>\n"                                                     \
  "(NP) mov (M5_NM, 16) NWHB(0,3)<4> (-)NWHB(0,3)<4;1,0>\n}\n"
#define NT_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// (all of it: registers written in parts count as live from the kernel's start, in each of the loops)
#define NT_DEF2(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=256 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(8,0)<1> 0x0:d\nmov (M1_NM, 32) DV(10,0)<1> 0x0:d\nmov (M1_NM, 32) DV(12,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(14,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define NT_HEX(g) NT_HEX_(g)
#define NT_HEX_(g) NT_HEX##g
#define NT_HEX0 "0x0"
#define NT_HEX2 "0x200"
#define NT_HEX4 "0x400"
#define NT_HEX6 "0x600"
#define NT_ASK1(g, g1, half) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" NT_HEX(g) "]:a64\n" \
    : "=rw"(a##g) : "rw"((ulong)ap));
#define NT_ASK(g, g1, \
    half) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" NT_HEX(g) "]:a64\n" :: "rw"(a##g), \
    "rw"((ulong)ap));
// two groups' products with 16 rows' weights (at byte W of the 32 rows')
#define NT_MUL_(cx, cy, g, half, W)                                                                             \
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
                   ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%3," W ">\n"                                           \
          "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n"                                              \
          :: "rw"(cx), "rw"(cy), "rw"(a##g), "rw"(w##half));
#define NT_LO(g, g1, half) NT_MUL_(c##g, c##g1, g, half, "0")
#define NT_HI(g, g1, half) NT_MUL_(d##g, d##g1, g, half, "512")
#define NT_G2(M, x) M(0, 1, x)
#define NT_G4(M, x) NT_G2(M, x) M(2, 3, x)
#define NT_G6(M, x) NT_G4(M, x) M(4, 5, x)
#define NT_G8(M, x) NT_G6(M, x) M(6, 7, x)
#define NT_HALF(G, half) NT_G##G(NT_LO, half) NT_G##G(NT_HI, half) ap += SS; NT_G##G(NT_ASK, half)
#define NT_ACCS int8 c0, int8 c1, int8 c2, int8 c3, int8 c4, int8 c5, int8 c6, int8 c7, int8 d0, int8 d1, int8 d2, \
    int8 d3, int8 d4, int8 d5, int8 d6, int8 d7
#define NT_REFS c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7
#undef NT_S
#undef NT_S0
#define NT_S(S, A0, A1, K, K1) if ((S) < 8) { __asm__ volatile(NT_DECL NT_STATE_K(K, \
    K1) NT_INDEX NT_LOOK(S) :: "rw"(w0), "rw"(A0), NT_IN, "rw"(A1)); } \
  else { __asm__ volatile(NT_DECL NT_STATE_K(K, K1) NT_INDEX NT_LOOK(S) :: "rw"(w1), "rw"(A0), NT_IN, "rw"(A1)); }
#define NT_S0(S, A0) if ((S) < 8) { __asm__ volatile(NT_DECL NT_STATE_0 NT_INDEX NT_LOOK(S) :: "rw"(w0), "rw"(A0), \
    NT_IN); } \
  else { __asm__ volatile(NT_DECL NT_STATE_0 NT_INDEX NT_LOOK(S) :: "rw"(w1), "rw"(A0), NT_IN); }
#define NT_TILEG(R, G)                                                                                          \
  inline __attribute__((always_inline)) void nt_tile##R##_##G(__global const uint* p, __global const uchar* ap, \
      int nr, int tpr, NT_ACCS) { \
    uint h[10];                                                                                                 \
    ushort16 a0, a2, a4, a6;                                                                                    \
    uint16 w0, w1;                                                                                              \
    const int SS = nr * 32;                                                                                     \
    NT_DEF2(w0) NT_DEF2(w1) \
    NT_G##G(NT_ASK1, 0)                                                                                         \
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < tpr * CHUNKS; ++c) {                             \
      if (c % CHUNKS == 0) h[0] = intel_sub_group_block_read(p + (CHUNKS * R - 1) * 16);                        \
      nt_load(p, R, h);                                                                                         \
      p += R * 16;                                                                                              \
      NT_CH##R(h, NT_HALF(G, 0));                                                                               \
      NT_HALF(G, 1)                                                                                             \
      h[0] = h[R];                                                                                              \
    }                                                                                                           \
  }
#define NT_TILES(G) NT_TILEG(4, G) NT_TILEG(5, G) NT_TILEG(6, G) NT_TILEG(7, G) NT_TILEG(8, G)
#define NT_RUN(G)                                                                                               \
  switch (R) {                                                                                                  \
    case 4: nt_tile4_##G(p, ap, nr, tpr, NT_REFS); break;                                                       \
    case 5: nt_tile5_##G(p, ap, nr, tpr, NT_REFS); break;                                                       \
    case 6: nt_tile6_##G(p, ap, nr, tpr, NT_REFS); break;                                                       \
    case 7: nt_tile7_##G(p, ap, nr, tpr, NT_REFS); break;                                                       \
    default: nt_tile8_##G(p, ap, nr, tpr, NT_REFS); break;                                                      \
  }
NT_TILES(2)
NT_TILES(4)
NT_TILES(6)
NT_TILES(8)
#ifdef IX
#define NT_FA(slot) fa[ix[slot]]
#else
#define NT_FA(slot) fa[slot]
#endif
// (the gate / up side, a block 16 gate rows and their 16 up rows: the activation, as neutrino.cl nt_situ)
#ifdef SITU_B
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
#define NT_PUT(row, x, y) intel_sub_group_block_write_us(op + (size_t)(row) * (N / 2), \
    as_ushort(convert_half(nt_situ(x, y))));
#else
#define NT_PUT(row, x, y) intel_sub_group_block_write_us2(op + (size_t)(row) * N, as_ushort2(convert_half2((float2)(x, \
    y))));
#endif
// (a group's 8 rows: the sums as floats, read by inline code after the loops' in the order written)
#define NT_FLT(v, c)                                                                                            \
    __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
                     ".decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
      "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                 \
      "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#define NT_GOUT(g, g1, x) NT_GOUT1(g) NT_GOUT1(g1)
#define NT_GOUT1(g)                                                                                             \
  if (g * 8 < nr) {                                                                                             \
    float8 v, u;                                                                                                \
    NT_FLT(v, c##g) NT_FLT(u, d##g)                                                                             \
    const float f = NT_FA(r0 + g * 8 + min(lane, min(7, nr - 1 - g * 8)));                                      \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) if (g * 8 + i < nr) {                                         \
      const float fi = sub_group_broadcast(f, i);                                                               \
      NT_PUT(g * 8 + i, ((float*)&v)[i] * sc.x * fi, ((float*)&u)[i] * sc.y * fi)                               \
    }                                                                                                           \
  }
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_mm(__global const uint* data, __global const int2* tab, __global const uint* book,
                    __global const int* tiles, __global const uchar* act, __global int* sum_out, __global int* sexp,
                    int N, int tpr, __global const ushort* scale, __global const float* fa, __global const int* ix,
                        __global const float* es) {
  NT_STAGE(book)
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id(), nb = N / 32;
  // (a core takes 24 items of a tile at a time: its threads share the tile's inputs in its cache)
  for (int q = get_sub_group_id();; q += nsg) {
    const int vi = (q / 24 * ng + get_group_id(0)) * 24 + q % 24;
    if (vi >= tiles[0] * nb) break;
    const int ti = vi / nb, b = vi % nb;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2], R = tab[e].y;
    if (b == 0)
      for (int t = lane; t < nr; t += 16) sexp[r0 + t] = e;
    int8 c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7;
    NT_DEF(c0) NT_DEF(c1) NT_DEF(c2) NT_DEF(c3) NT_DEF(c4) NT_DEF(c5) NT_DEF(c6) NT_DEF(c7)
    NT_DEF(d0) NT_DEF(d1) NT_DEF(d2) NT_DEF(d3) NT_DEF(d4) NT_DEF(d5) NT_DEF(d6) NT_DEF(d7)
    // (a row block's tpr tiles lie one after another)
    __global const uint* p = data + ((size_t)tab[e].x + (size_t)(b * tpr) * CHUNKS * R) * 16;
    __global const uchar* ap = act + (size_t)r0 * tpr * 576;
    if (nr > 48) { NT_RUN(8) } else if (nr > 32) { NT_RUN(6) } else if (nr > 16) { NT_RUN(4) } else { NT_RUN(2) }
    const float2 sc = convert_float2(as_half2(intel_sub_group_block_read_us2(scale + (size_t)e * N + b * 32))) * NT_BOOK
#ifdef IX
                     * es[e]
#endif
        ;
#ifdef SITU_B
    __global ushort* op = (__global ushort*)sum_out + (size_t)r0 * (N / 2) + b * 16;
#else
    __global ushort* op = (__global ushort*)sum_out + (size_t)r0 * N + b * 32;
#endif
    NT_G8(NT_GOUT, 0)
  }
}
#else
// ---- Chunks c0 .. c0 + n - 1 of the tile of rate R at p, for 32 rows and up to TM vectors (ap[t]: the tile's 576
// int8); the word before the tile's first is its last (the stream is a circle)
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
      ((short*)&av)[t] = as_short(intel_sub_group_block_read_us((__global const ushort*)(ap[min(t, TM - 1)] + c * 64 \
          + f * 32))); \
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
      _Pragma("unroll") for (int t = 0; t < TM; ++t) a[t] = intel_sub_group_block_read((__global const uint*)ap[t] + c \
          * 16);
#endif
#define NT_ITEM(R)                                                                                              \
  inline void nt_item##R(__global const uint* p, __global const uchar* const* ap, int c0, int n, int2* sum) {      \
    uint h[10];                                                                                                 \
    h[0] = intel_sub_group_block_read(p + (size_t)((c0 ? c0 : CHUNKS) * R - 1) * 16);                           \
    NT_ACC                            \
    __attribute__((opencl_unroll_hint(1))) for (int c = c0; c < c0 + n; ++c) {                                  \
      nt_load(p + (size_t)c * R * 16, R, h);                                                                    \
      NT_ALOAD NT_A3 NT_W \
      NT_CH##R(h, ); \
      NT_DP                                                                                                           \
      h[0] = h[R];                                                                                              \
    }                                                                                                           \
    NT_ACCOUT \
  }
#ifdef NT_TAIL
// The output head's trellis rows, as neutrino.cl's nt_tail, for TM int8 rows at once (nl: logits a row)
#define NT_CAT(a, b) a##b
#define NT_ITEMR(R) NT_CAT(nt_item, R)
#define NT_ITEM2(R) NT_ITEM(R)
NT_ITEM2(NT_TAIL)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_tail(__global const uint* data, __global const ushort* scale, __global const uint* book,
                      __global const uchar* act, __global const float* asc, __global const int* tok,
                          __global float* out,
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
    const int ti = vi / per, q = vi % per, b = q / tp, k = q % tp / (CHUNKS / ITEM_CH), c0 = q % (CHUNKS / ITEM_CH)
        * ITEM_CH;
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

