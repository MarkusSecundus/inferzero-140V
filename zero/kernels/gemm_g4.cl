// Dense prompt products on 4-bit weights as Meta's INT4 files have them (Q4_K whose superblocks have one scale d and
// one offset m each): the matrix units take the codes as they are (dpas.s4.s8), nothing is unpacked. How it came to be,
// what did not work and the rules for its inline code: docs/glimmer-prefill-log.md. Engine side:
// zero/gemm/strategies/g4.h.
//   y = asc[t] * sum over the groups of 256 columns (gs[t] * d * sum((code - 8) * a) + (8 d - m) * ag[t])
// The operands (KG = K / 256 groups, KH = KG / 16 rounded up):
//   w   [N / 16][KG][32][16]   uint, 8 codes minus 8 each         wd  [N / 16][KG][16]   halves, d
//   wm  [N / 16][KH][8][16][2] halves, 8 d - m, zeros past KG     aq  [M / 32][K / 32][32 tokens][32]   int8
//   gs  [M / 32][KG][32]       floats, a group's input scale relative to the token's largest, asc [M]
//   ag  [M / 32][KH][32][16]   halves, the group's sum of a times its gs, zeros past KG
// g4_turn makes the weights' form from raw Q4_K rows, g4_act the inputs' from the engine's int8 rows, g4_swi from a
// SwiGLU's gate and up in halves; g4_post adds a product in halves to the residual through its norm.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifdef G4_MM
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
// -DHALF: the outputs as halves, else floats, rows of ldc. -DNP=n (with HALF): the columns in n pieces, a core over all
// its output blocks for one piece before the next, so that a piece's inputs stay in the L2 cache; the partial sums wait
// in C. A work-group is a whole core: 32 threads of 256 registers, 8 tiles of 32 tokens by 4 blocks of 32 outputs.
// Inputs and weights come through the L1 cache, each thread fetches its share two windows of 64 columns ahead for all.
// The inline code changes registers in place, which the compiler does not know: each is defined once, before the loop,
// read by inline code only, and the kernel must not spill (g4.h checks it).
#ifndef NP
#define NP 1
#endif
#define FENCE __asm__ volatile("fence_sw\n");  // (no code: nothing moves across it)
#define ZERO_ "{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\nmov (M1_NM, 32) DV(0,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\nmov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n"
#define DEF0(v) __asm__ volatile(ZERO_ : "=rw"(v));  // (8 registers defined as zeros)
#define SET0(v) __asm__ volatile(ZERO_ :: "rw"(v));  // (cleared in place)
// loads from a group's base address and a fixed offset through L1 (C8, C4: 8, 4 registers); PF: into the cache only
#define LD_(n) "lsc_load.ugm.ca.ca (M1_NM, 1) %0:d64x" #n "t flat[%1+"
#define C8(v, p, o) __asm__ volatile(LD_(64) #o "]:a64\n" :: "rw"(v), "rw"(p));
#define C4(v, p, o) __asm__ volatile(LD_(32) #o "]:a64\n" :: "rw"(v), "rw"(p));
#define C8_1(v, p, o) __asm__ volatile(LD_(64) #o "]:a64\n" : "=rw"(v) : "rw"(p));
#define C4_1(v, p, o) __asm__ volatile(LD_(32) #o "]:a64\n" : "=rw"(v) : "rw"(p));
#define PF(px, py, oa, ow) __asm__ volatile("lsc_load.ugm.ca.ca (M1_NM, 1) %%null:d64x64t flat[%0+" #oa "]:a64\n" \
  "lsc_load.ugm.ca.ca (M1_NM, 1) %%null:d64x16t flat[%1+" #ow "]:a64\n" :: "rw"(px), "rw"(py));
#define G8_1(v, p) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" : "=rw"(v) : "rw"((ulong)(p)));
#define G8(v, p) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" :: "rw"(v), "rw"((ulong)(p)));

// 16 tokens' inputs (8 registers) by 16 outputs, 32 columns (the codes: 4 registers, two depths each); MUL0: a block's
// first product of a group, its sums start from zero
#define MDECL "{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n.decl AH v_type=G type=ud num_elts=64 " \
  "alias=<%2,256>\n.decl WU v_type=G type=ud num_elts=64 alias=<%3,0>\n"
#define MUL(c0, c1, a, w) __asm__ volatile(MDECL "dpas.s4.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n" \
  "dpas.s4.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n" :: "rw"(c0), "rw"(c1), "rw"(a), "rw"(w));
#define MUL0(c0, c1, a, w) __asm__ volatile(MDECL "dpas.s4.s8.8.8 (M1_NM, 16) %0.0 %%null.0 WU.0 AL(0,0)\n" \
  "dpas.s4.s8.8.8 (M1_NM, 16) %1.0 %%null.0 WU.0 AH(0,0)\n}\n" :: "rw"(c0), "rw"(c1), "rw"(a), "rw"(w));
// the offsets' product: 16 tokens' sums of 16 groups (8 registers) by 16 outputs
#define HMUL(f0, f1, a, m) __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
  ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n.decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n" \
  ".decl F0 v_type=G type=f num_elts=128 alias=<%0,0>\n.decl F1 v_type=G type=f num_elts=128 alias=<%1,0>\n" \
  "dpas.hf.hf.8.8 (M1_NM, 16) F0.0 F0.0 WU.0 AL(0,0)\ndpas.hf.hf.8.8 (M1_NM, 16) F1.0 F1.0 WU.0 AH(0,0)\n}\n" \
  :: "rw"(f0), "rw"(f1), "rw"(a), "rw"(m));

// a group's end for 8 tokens by 16 outputs: f += d * s * c; s: the tokens' scales for the group, from byte so of gv
#define FM(i) "mul (M1_NM, 16) TV(" #i ",0)<1> TV(" #i ",0)<1;1,0> SV(0," #i ")<0;1,0>\n" \
  "mad (M1_NM, 16) FV(" #i ",0)<1> TV(" #i ",0)<1;1,0> DD(0,0)<1;1,0> FV(" #i ",0)<1;1,0>\n"
#define FCVT(i) "mov (M1_NM, 32) TV(" #i ",0)<1> CV(" #i ",0)<1;1,0>\n"
#define FOLD(f, c, d, s, so) __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
  ".decl TV v_type=G type=f num_elts=128 alias=<%1,0>\n.decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
  ".decl DD v_type=G type=f num_elts=16 alias=<%2,0>\n.decl SV v_type=G type=f num_elts=8 alias=<%3," #so ">\n" \
  FCVT(0) FCVT(2) FCVT(4) FCVT(6) FM(0) FM(1) FM(2) FM(3) FM(4) FM(5) FM(6) FM(7) "}\n" \
  :: "rw"(f), "rw"(c), "rw"(d), "rw"(s));

// 16 outputs c (p or q) by a thread's 32 tokens: their sums of a group (ints) and in all (floats), a half window's
// products with buffer e, a group's end
#define SUMS(c) int8 c##0, c##1, c##2, c##3; float8 f##c##0, f##c##1, f##c##2, f##c##3; \
  DEF0(f##c##0) DEF0(f##c##1) DEF0(f##c##2) DEF0(f##c##3) DEF0(c##0) DEF0(c##1) DEF0(c##2) DEF0(c##3)
#define RUN(c, e) MUL(c##0, c##1, a0##e, w##c##e) MUL(c##2, c##3, a1##e, w##c##e)
#define RUN0(c, e) MUL0(c##0, c##1, a0##e, w##c##e) MUL0(c##2, c##3, a1##e, w##c##e)
#define LAST(c) FOLD(f##c##0, c##0, d##c, gv, 0) FOLD(f##c##1, c##1, d##c, gv, 32) \
  FOLD(f##c##2, c##2, d##c, gv, 64) FOLD(f##c##3, c##3, d##c, gv, 96)
// a half window into buffer e: o0, o1 its inputs' offsets, ow its weights'
#define LD(e, pa, pp, pq, o0, o1, ow) C8(a0##e, pa, o0) C8(a1##e, pa, o1) C4(wp##e, pp, ow) C4(wq##e, pq, ow)
#define TURN intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE); intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);

// the outputs of 4 tokens (row j of the 8 in block t, scale k of av) by 32: the sums times the tokens' scales
#define OMUL(r, j, k) "mul (M1_NM, 16) OV(" #r ",0)<1> FP(" #j ",0)<1;1,0> AS(0," #k ")<0;1,0>\n"
#define OMULQ(r, j, k) "mul (M1_NM, 16) OV(" #r ",0)<1> FQ(" #j ",0)<1;1,0> AS(0," #k ")<0;1,0>\n"
#define FDECL ".decl OH v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
  ".decl FP v_type=G type=f num_elts=128 alias=<%1,0>\n.decl FQ v_type=G type=f num_elts=128 alias=<%2,0>\n"
#define ODECL "{\n.decl OV v_type=G type=f num_elts=128 alias=<%0,0>\n" FDECL \
  ".decl AS v_type=G type=f num_elts=16 alias=<%3,0>\n"
#ifdef HALF
#define OH2(r, i, j) "mov (M1_NM, 16) OH(" #r ",0)<1> OV(" #i ",0)<1;1,0>\n" \
  "mov (M1_NM, 16) OH(" #r ",16)<1> OV(" #j ",0)<1;1,0>\n"
#define OCVT OH2(0, 0, 1) OH2(1, 2, 3) OH2(2, 4, 5) OH2(3, 6, 7)
#define OTYPE ushort
#define OROW "8"
#define O1 "64"
#define O2 "128"
#define O3 "192"
#else
#define OCVT
#define OTYPE float
#define OROW "16"
#define O1 "128"
#define O2 "256"
#define O3 "384"
#endif
#define OCALC(t, j0, j1, j2, j3, k0, k1, k2, k3) __asm__ volatile(ODECL OMUL(0, j0, k0) OMULQ(1, j0, k0) \
  OMUL(2, j1, k1) OMULQ(3, j1, k1) OMUL(4, j2, k2) OMULQ(5, j2, k2) OMUL(6, j3, k3) OMULQ(7, j3, k3) OCVT "}\n" \
  :: "rw"(ov), "rw"(fp##t), "rw"(fq##t), "rw"(av[t / 2]));
#define ROW4 ".decl S1 v_type=G type=ud num_elts=16 alias=<%1," O1 ">\n" \
  ".decl S2 v_type=G type=ud num_elts=16 alias=<%1," O2 ">\n.decl S3 v_type=G type=ud num_elts=16 alias=<%1," O3 ">\n"
#define ST(a, v) "lsc_store.ugm (M1_NM, 1) flat[" a "]:a64 " v ":d64x" OROW "t\n"
#define OSTORE(t, j) { const ulong p_ = (ulong)((__global OTYPE*)C + (size_t)(t1 + 8 * t + j) * ldc + n1), \
    l_ = (ulong)ldc * sizeof(OTYPE); \
  __asm__ volatile("{\n" ROW4 ST("%0", "%1") ST("%2", "S1") ST("%3", "S2") ST("%4", "S3") "}\n" \
    :: "rw"(p_), "rw"(ov), "rw"(p_ + l_), "rw"(p_ + 2 * l_), "rw"(p_ + 3 * l_)); }
#define OL(t, a, b, c, d) FENCE OCALC(t, 0, 1, 2, 3, a, b, c, d) OSTORE(t, 0) FENCE
#define OH(t, a, b, c, d) FENCE OCALC(t, 4, 5, 6, 7, a, b, c, d) OSTORE(t, 4) FENCE
#define OUT0 OL(0, 0, 1, 2, 3)
#define OUT1 OH(0, 4, 5, 6, 7)
#define OUT2 OL(1, 8, 9, 10, 11)
#define OUT3 OH(1, 12, 13, 14, 15)
#define OUT4 OL(2, 0, 1, 2, 3)
#define OUT5 OH(2, 4, 5, 6, 7)
#define OUT6 OL(3, 8, 9, 10, 11)
#define OUT7 OH(3, 12, 13, 14, 15)

// a core's tiles in turn: token groups G (rgroup rows of 256), in each the pieces J of the columns, in each its output
// blocks T. In pieces the same core and thread has a block in every piece: its partial sums need no synchronisation.
// (one piece: one run over all tiles, or a narrow matrix would leave cores idle in every group)
#define RIN(G) min(rgroup, rows - (G) * rgroup)
#if NP > 1
#define CNT(G) ((NB * RIN(G) - wg + ng - 1) / ng)
#define TILE(G, T, cb, m0) { const int ix_ = wg + (T) * ng, ri_ = RIN(G); \
    cb = ix_ / ri_, m0 = (((G) * rgroup + ix_ % ri_) * 8 + y) * 32; }
#else
#define CNT(G) ((NB * rows - wg + ng - 1) / ng)
#define TILE(G, T, cb, m0) { const int ix_ = wg + (T) * ng, gr_ = ix_ / (rgroup * NB), re_ = ix_ % (rgroup * NB), \
    ri_ = RIN(gr_); cb = re_ / ri_, m0 = ((gr_ * rgroup + re_ % ri_) * 8 + y) * 32; }
#endif
#define NEXT_(G, J, T) { if (++T >= CNT(G)) { T = 0; \
    if (++J >= NP) { J = 0; ++G; while (G < NG && CNT(G) <= 0) ++G; } } }
#define SEEK(G, J, T, cb, m0) while (G < NG) { TILE(G, T, cb, m0) if (m0 < M) break; NEXT_(G, J, T) }
// a tile's addresses: its inputs, its two panels of weights, this thread's share of both to fetch ahead for the core
#define BASES(A, P, Q, X, Y, cb, m0, J) A = (ulong)aq + (ulong)(m0) * K + (ulong)(J) * KP * 32, \
  P = (ulong)w + (ulong)((cb) * 8 + x * 2) * KW + (ulong)(J) * KP * 8, Q = P + KW, X = A + x * 512, \
  Y = P + (y % 2) * (ulong)KW + y / 2 * 128
// a group of 256 columns, 8 half windows: each is loaded during the products of the one before; the last loads the next
// group's first (at a tile's end the next tile's, l_)
#define GROUP(LASTG, H0, H1, H2, H3, H4, H5, H6, H7, MID) { \
    const bool l_ = LASTG; \
    const ulong A2 = l_ ? uA : bA + 0x2000, P2 = l_ ? uP : bP + 0x800, Q2 = l_ ? uQ : bQ + 0x800, \
                X2 = l_ ? uX : bX + 0x2000, Y2 = l_ ? uY : bY + 0x800; \
    PF(bX, bY, 0x1000, 0x400) \
    LD(B, bA, bP, bQ, 0x400, 0x600, 0x100) LAST(p) RUN0(p, A) FENCE LAST(q) RUN0(q, A) FENCE \
    LD(A, bA, bP, bQ, 0x800, 0xA00, 0x200) RUN(p, B) H0 RUN(q, B) H1 PF(bX, bY, 0x1800, 0x600) \
    LD(B, bA, bP, bQ, 0xC00, 0xE00, 0x300) RUN(p, A) H2 RUN(q, A) H3 \
    LD(A, bA, bP, bQ, 0x1000, 0x1200, 0x400) RUN(p, B) H4 RUN(q, B) H5 PF(X2, Y2, 0x0, 0x0) \
    LD(B, bA, bP, bQ, 0x1400, 0x1600, 0x500) RUN(p, A) H6 RUN(q, A) H7 \
    LD(A, bA, bP, bQ, 0x1800, 0x1A00, 0x600) RUN(p, B) RUN(q, B) MID PF(X2, Y2, 0x800, 0x200) \
    LD(B, bA, bP, bQ, 0x1C00, 0x1E00, 0x700) RUN(p, A) RUN(q, A) \
    { const float ep = convert_float(as_half(intel_sub_group_block_read_us(gd))), \
                  eq = convert_float(as_half(intel_sub_group_block_read_us(gd + KG * 16))); \
      dp = ep, dq = eq, gv = as_float2(intel_sub_group_block_read2((__global const uint*)gp)); } \
    LD(A, A2, P2, Q2, 0x0, 0x200, 0x0) RUN(p, B) RUN(q, B) TURN \
    bA = A2, bP = P2, bQ = Q2, bX = X2, bY = Y2, gd += 16, gp += 32; }
// a tile's sums start with the offsets' product
#define OFFSETS { SET0(fp0) SET0(fp1) SET0(fp2) SET0(fp3) SET0(fq0) SET0(fq1) SET0(fq2) SET0(fq3) \
    for (int h = 0; h < KH; ++h) { \
      __global const uchar *pa = ag + ((size_t)(t0 / 32) * KH + h) * 1024, *pm = wm + ((size_t)pn * KH + h) * 512; \
      ushort16 ha, hm; \
      G8_1(ha, pa) G8_1(hm, pm) HMUL(fp0, fp1, ha, hm) FENCE \
      G8(hm, pm + (size_t)KH * 512) HMUL(fq0, fq1, ha, hm) FENCE \
      G8(ha, pa + 512) HMUL(fq2, fq3, ha, hm) FENCE G8(hm, pm) HMUL(fp2, fp3, ha, hm) FENCE } }
#if NP > 1
// or with the pieces before: 4 rows of 32 halves of C back into the sums
#define PROW(r, j) "mov (M1_NM, 16) FP(" #j ",0)<1> OH(" #r ",0)<1;1,0>\n" \
  "mov (M1_NM, 16) FQ(" #j ",0)<1> OH(" #r ",16)<1;1,0>\n"
#define GT(v, a) "lsc_load.ugm (M1_NM, 1) " v ":d64x8t flat[" a "]:a64\n"
#define PART4(t, j, j0, j1, j2, j3) { \
  const ulong p_ = (ulong)((__global ushort*)C + (size_t)(t0 + 8 * t + j) * ldc + n0), \
    l_ = (ulong)ldc * 2; \
  __asm__ volatile("{\n" FDECL ".decl L1 v_type=G type=ud num_elts=16 alias=<%0,64>\n" \
    ".decl L2 v_type=G type=ud num_elts=16 alias=<%0,128>\n.decl L3 v_type=G type=ud num_elts=16 alias=<%0,192>\n" \
    GT("%0", "%3") GT("L1", "%4") GT("L2", "%5") GT("L3", "%6") PROW(0, j0) PROW(1, j1) PROW(2, j2) PROW(3, j3) "}\n" \
    :: "rw"(ov), "rw"(fp##t), "rw"(fq##t), "rw"(p_), "rw"(p_ + l_), "rw"(p_ + 2 * l_), "rw"(p_ + 3 * l_)); }
#define PART8(t) PART4(t, 0, 0, 1, 2, 3) PART4(t, 4, 4, 5, 6, 7)
#define FIRST if (J == 0) OFFSETS else { PART8(0) PART8(1) PART8(2) PART8(3) }
#else
#define FIRST OFFSETS
#endif
// (the scales of the tile whose outputs are due; a partial sum is stored as it is)
#define SCALES if (j1 == NP - 1) \
      av[0] = as_float(intel_sub_group_block_read((__global const uint*)(asc + t1))), \
      av[1] = as_float(intel_sub_group_block_read((__global const uint*)(asc + t1 + 16))); \
    else av[0] = av[1] = 1.0f;

// grid (512 a core), local 512; M a multiple of 32, N of 128, K of 256 NP; rgroup: rows of 256 tokens that share a
// block of weights
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void g4_mm(__global const uchar* w, __global const ushort* wd, __global const uchar* wm,
                    __global const uchar* aq, __global const uchar* ag, __global const float* gs,
                    __global const float* asc, __global float* C, int M, int N, int K, int ldc, int rgroup) {
  const int NB = N / 128, rows = (M + 255) / 256, ng = get_num_groups(0), wg = get_group_id(0),
            th = get_sub_group_id(), y = th / 4, x = th % 4, KG = K / 256, KH = (KG + 15) / 16, KW = K * 8,
            KP = K / NP, S = KP / 64, NG = NP > 1 ? (rows + rgroup - 1) / rgroup : 1;
  int G = 0, J = 0, T = 0, cb = 0, m0 = 0;
  while (G < NG && CNT(G) <= 0) ++G;
  const int G0 = G;
  if (G >= NG) return;
  ushort16 a0A, a1A, a0B, a1B;
  int4 wpA, wqA, wpB, wqB;
  float8 ov;  // (the outputs on their way)
  DEF0(ov)
  SUMS(p) SUMS(q)
  float dp = 0, dq = 0, av[2];
  float2 gv = 0;
  SEEK(G, J, T, cb, m0)
  if (G >= NG) cb = 0, m0 = 0;  // (no tokens for this thread at all: it only takes part in the barriers)
  ulong bA, bP, bQ, bX, bY, uA, uP, uQ, uX, uY;
  BASES(bA, bP, bQ, bX, bY, cb, m0, 0);
  C8_1(a0A, bA, 0x0) C8_1(a1A, bA, 0x200) C4_1(wpA, bP, 0x0) C4_1(wqA, bQ, 0x0)
  C8_1(a0B, bA, 0x0) C8_1(a1B, bA, 0x200) C4_1(wpB, bP, 0x0) C4_1(wqB, bQ, 0x0)
  bool was = false;
  int t1 = 0, n1 = 0, j1 = 0;
  // (loose split barriers, one a group, every thread the same number, those without tokens too: without any the threads
  //  drift apart and lose the shared cache)
  intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
  for (G = G0, J = 0, T = 0; G < NG;) {
    TILE(G, T, cb, m0)
    if (m0 >= M) {  // (a tile past the last token)
      __attribute__((opencl_unroll_hint(1))) for (int s = 0; s < S; s += 4) { TURN }
      NEXT_(G, J, T)
      continue;
    }
    int G2 = G, J2 = J, T2 = T, cb2 = cb, m2 = m0;
    NEXT_(G2, J2, T2)
    SEEK(G2, J2, T2, cb2, m2)
    if (G2 >= NG) cb2 = cb, m2 = m0, J2 = J;  // (none: this one again, so that every address stays inside the buffers)
    BASES(uA, uP, uQ, uX, uY, cb2, m2, J2);
    const int t0 = m0, n0 = cb * 128 + x * 32, pn = cb * 8 + x * 2;
    __global const ushort* gd = wd + ((size_t)pn * KG + J * (KP / 256)) * 16;
    __global const float* gp = gs + ((size_t)(t0 / 32) * KG + J * (KP / 256)) * 32;
    // the tile before this one: its sums are finished by this one's first folds, its outputs written during this one's
    // first group (the first tile has none before it and writes to its own outputs, which it writes again at its end)
    if (!was) t1 = t0, n1 = n0, j1 = J;
    SCALES
    GROUP(S == 4, OUT0, OUT1, OUT2, OUT3, OUT4, OUT5, OUT6, OUT7, FIRST)
    __attribute__((opencl_unroll_hint(1))) for (int s = 4; s < S; s += 4) GROUP(s + 4 >= S, , , , , , , , , )
    was = true, t1 = t0, n1 = n0, j1 = J;
    NEXT_(G, J, T)
  }
  if (was) {
    LAST(p) LAST(q)
    SCALES
    OUT0 OUT1 OUT2 OUT3 OUT4 OUT5 OUT6 OUT7
  }
  intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
}
#endif

#ifdef G4_AUX
#define SG16 __attribute__((intel_reqd_sub_group_size(16)))
// the low halves of 8 bytes, the first in a's lowest
inline uint pack8(uint a, uint b) {
  a &= 0x0F0F0F0Fu, b &= 0x0F0F0F0Fu;
  a = (a | a >> 4) & 0x00FF00FFu, b = (b | b >> 4) & 0x00FF00FFu;
  return ((a | a >> 8) & 0xFFFFu) | (b | b >> 8) << 16;
}

// Raw Q4_K rows [N][KG] of 144 bytes (every superblock with one scale and one minimum, checked when the file is loaded)
// into w, wd and wm. A sub-group: 16 rows by one superblock. grid (16 KG, N / 16), local (16, 1)
SG16 __kernel void g4_turn(__global const uint* raw, __global uint* w, __global half* wd, __global half* wm, int N,
                           int K) {
  const int KG = K / 256, KH = (KG + 15) / 16, g = get_group_id(0), l = get_sub_group_local_id();
  const size_t p = get_group_id(1);
  __global const uint* r = raw + ((p * 16 + l) * KG + g) * 36;
  const float d = vload_half(0, (__global const half*)r) * (float)(r[1] & 63),
              m = vload_half(1, (__global const half*)r) * (float)(r[2] & 63);
  __global uint* o = w + (p * KG + g) * 512;
#pragma unroll
  for (int b = 0; b < 4; ++b) {  // (64 values: 32 bytes, the first 32 values in their low halves)
    const uint8 v = vload8(0, r + 4 + 8 * b);
    const uint8 q = (uint8)(pack8(v.s0, v.s1), pack8(v.s2, v.s3), pack8(v.s4, v.s5), pack8(v.s6, v.s7),
                            pack8(v.s0 >> 4, v.s1 >> 4), pack8(v.s2 >> 4, v.s3 >> 4), pack8(v.s4 >> 4, v.s5 >> 4),
                            pack8(v.s6 >> 4, v.s7 >> 4)) ^ 0x88888888u;  // (minus 8 in 4 bits)
    intel_sub_group_block_write8(o + b * 128, q);
  }
  vstore_half(d, (p * KG + g) * 16 + l, wd);
  for (int h = g; h < (g == KG - 1 ? KH * 16 : g + 1); ++h)
    vstore_half(h == g ? 8.0f * d - m : 0.0f, (p * KH + h / 16) * 256 + h % 16 / 2 * 32 + 2 * l + h % 2, wm);
}

// The engine's int8 values v of row m, group g (lane l has words l, 16 + l, ..) with the group's scale: asc0 [KG][M];
// with -DA32 its scales are for 32 values, [K / 32][M]: the largest is the group's, the values rounded again to it
inline float row_scale(__global const float* asc0, int g, int m, int M) {
#ifdef A32
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s = fmax(s, asc0[(size_t)(g * 8 + j) * M + m]);
  return s;
#else
  return asc0[(size_t)g * M + m];
#endif
}
inline uint4 row_values(__global const uint* aq0, __global const float* asc0, int g, int m, int M, int K, float s) {
  uint4 v = intel_sub_group_block_read4(aq0 + ((size_t)m * K + g * 256) / 4);
#ifdef A32
  const float inv = s > 0.0f ? 1.0f / s : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = 2 * i + (get_sub_group_local_id() >> 3);
    const float r = asc0[(size_t)(g * 8 + j) * M + m] * inv;
    ((uint*)&v)[i] = as_uint(convert_char4_rte(convert_float4(as_char4(((uint*)&v)[i])) * r));
  }
#endif
  return v;
}

// 256 int8 values of token m, group g (lane l has words l, 16 + l, 32 + l, 48 + l) into the tiles; their sum
inline int put_tiles(__global uint* aq, int m, int g, int K, uint4 v) {
  const int l = get_sub_group_local_id();
  __global uint* o = aq + (size_t)(m / 32) * 8 * K + (size_t)g * 2048 + (m % 32) * 8 + (l >> 3) * 256 + (l & 7);
  o[0] = v.s0, o[512] = v.s1, o[1024] = v.s2, o[1536] = v.s3;
  const char16 c = as_char16(v);
  int s = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) s += ((const char*)&c)[i];
  return sub_group_reduce_add(s);
}
// the group's relative scale r and its sum, zeros past the last group
inline void put_scale(__global float* gs, __global half* ag, int m, int g, int KG, float r, int sum) {
  const int KH = (KG + 15) / 16;
  gs[((size_t)(m / 32) * KG + g) * 32 + m % 32] = r;
  for (int h = g; h < (g == KG - 1 ? KH * 16 : g + 1); ++h)
    vstore_half(h == g ? r * sum : 0.0f, ((size_t)(m / 32) * KH + h / 16) * 512 + m % 32 * 16 + h % 16, ag);
}

// The engine's int8 rows (aq0 [M][K], scales asc0 [KG][M]) as g4_mm takes them; rows from T on are zeros. grid (256, M
// rounded up to 32), local (256, 1)
SG16 __kernel void g4_act(__global const uint* aq0, __global const float* asc0, __global uint* aq, __global half* ag,
                          __global float* gs, __global float* asc, int M, int K, int T) {
  const int KG = K / 256, m = get_group_id(1), l = get_sub_group_local_id();
  float e = 0.0f;
  if (m < T)
    for (int i = l; i < KG; i += 16) e = fmax(e, row_scale(asc0, i, m, M));
  e = sub_group_reduce_max(e);
  if (get_local_id(0) == 0) asc[m] = e;
  for (int g = get_sub_group_id(); g < KG; g += get_num_sub_groups()) {
    const float sg = m < T ? row_scale(asc0, g, m, M) : 0.0f;
    const uint4 v = m < T ? row_values(aq0, asc0, g, m, M, K, sg) : (uint4)(0);
    const int s = put_tiles(aq, m, g, K, v);
    if (l == 0) put_scale(gs, ag, m, g, KG, e > 0.0f ? sg / e : 0.0f, s);
  }
}

#ifdef FEW
// The same for a pass of FEW rows (1, 2, 4, 8, 16) as g4_mv takes them, a scale for every 32 columns: rows in blocks
// of RB (8 of 16, else all): aq [block][KG][8][RB][32], gs [KG][8][16] (row t in place t), ag [block][KH][RB][16];
// rows from T on are zeros. Without -DA32 the 8 scales of a group are its one. grid (256, FEW), local (256, 1)
#if FEW == 16
#define RB 8
#else
#define RB FEW
#endif
SG16 __kernel void g4_act_few(__global const uint* aq0, __global const float* asc0, __global uint* aq,
                              __global half* ag, __global float* gs, __global float* asc, int M, int K, int T) {
  const int KG = K / 256, KH = (KG + 15) / 16, m = get_group_id(1), l = get_sub_group_local_id();
  const int b = m / RB, r = m % RB;
  float e = 0.0f;
  if (m < T)
    for (int i = l; i < KG; i += 16) e = fmax(e, row_scale(asc0, i, m, M));
  e = sub_group_reduce_max(e);
  if (get_local_id(0) == 0) asc[m] = e;
  const float inv = e > 0.0f ? 1.0f / e : 0.0f;
  for (int g = get_sub_group_id(); g < KG; g += get_num_sub_groups()) {
    const uint4 v = m < T ? intel_sub_group_block_read4(aq0 + ((size_t)m * K + g * 256) / 4) : (uint4)(0);
    __global uint* o = aq + (size_t)b * K * RB / 4 + (size_t)g * 64 * RB + r * 8 + (l >> 3) * 8 * RB + (l & 7);
    o[0] = v.s0, o[16 * RB] = v.s1, o[32 * RB] = v.s2, o[48 * RB] = v.s3;
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = 2 * i + (l >> 3);  // (32 columns: 8 lanes of 4 bytes)
#ifdef A32
      const float q = m < T ? asc0[(size_t)(g * 8 + j) * M + m] * inv : 0.0f;
#else
      const float q = m < T ? asc0[(size_t)g * M + m] * inv : 0.0f;
#endif
      const int4 c = convert_int4(as_char4(((const uint*)&v)[i]));
      s += q * (c.x + c.y + c.z + c.w);
      if ((l & 7) == 0) gs[((size_t)g * 8 + j) * 16 + m] = q;
    }
    s = sub_group_reduce_add(s);
    if (l) continue;
    for (int h = g; h < (g == KG - 1 ? KH * 16 : g + 1); ++h)
      vstore_half(h == g ? s : 0.0f, (((size_t)b * KH + h / 16) * RB + r) * 16 + h % 16, ag);
  }
}
#endif

// The kernels below make a product's input tiles from the product before it. -DFEW: for a pass of 1 - 16 rows, as
// g4_act_few lays them out, a scale for every 32 columns; -DTF: the products they read are floats, not halves
#ifdef TF
#define TT float
#define LOAD8(p) as_float8(intel_sub_group_block_read8((__global const uint*)(p)))
#else
#define TT ushort
#define LOAD8(p) convert_float8(as_half8(intel_sub_group_block_read_us8(p)))
#endif
#ifdef FEW
#define SCALES 8  // (of 256 columns)
// 8 values a lane over the 16 lanes at once (kernels/gemm/tile.h.cl's reduction): every lane gets all 8
#define RED8(T8, T, name, OP)                                                                                  \
  inline T8 name(T8 v) {                                                                                      \
    const uint l = get_sub_group_local_id();                                                                  \
    const bool b3 = (l & 8) != 0, b2 = (l & 4) != 0, b1 = (l & 2) != 0;                                       \
    T c[4], d[2];                                                                                             \
    c[0] = OP(b3 ? v.s4 : v.s0, intel_sub_group_shuffle_xor(b3 ? v.s0 : v.s4, 8));                            \
    c[1] = OP(b3 ? v.s5 : v.s1, intel_sub_group_shuffle_xor(b3 ? v.s1 : v.s5, 8));                            \
    c[2] = OP(b3 ? v.s6 : v.s2, intel_sub_group_shuffle_xor(b3 ? v.s2 : v.s6, 8));                            \
    c[3] = OP(b3 ? v.s7 : v.s3, intel_sub_group_shuffle_xor(b3 ? v.s3 : v.s7, 8));                            \
    d[0] = OP(b2 ? c[2] : c[0], intel_sub_group_shuffle_xor(b2 ? c[0] : c[2], 4));                            \
    d[1] = OP(b2 ? c[3] : c[1], intel_sub_group_shuffle_xor(b2 ? c[1] : c[3], 4));                            \
    T e = OP(b1 ? d[1] : d[0], intel_sub_group_shuffle_xor(b1 ? d[0] : d[1], 2));                             \
    e = OP(e, intel_sub_group_shuffle_xor(e, 1));                                                             \
    return (T8)(intel_sub_group_shuffle(e, 0), intel_sub_group_shuffle(e, 2), intel_sub_group_shuffle(e, 4),  \
                intel_sub_group_shuffle(e, 6), intel_sub_group_shuffle(e, 8), intel_sub_group_shuffle(e, 10), \
                intel_sub_group_shuffle(e, 12), intel_sub_group_shuffle(e, 14));                              \
  }
#define PLUS(a, b) ((a) + (b))
RED8(float8, float, few_max8, fmax)
RED8(int8, int, few_sum8, PLUS)
// 256 values of row m, group g (value 16 i + l in lane l's v[i]) in int8 into the tiles; the 8 largest and sums to SLM
inline void quant_few(const float* v, __global uint* aq, int m, int g, int K, __local float* mx, __local int* sm) {
  float8 a;
#pragma unroll
  for (int j = 0; j < 8; ++j) ((float*)&a)[j] = fmax(fabs(v[2 * j]), fabs(v[2 * j + 1]));
  a = few_max8(a);
  const float8 inv = select((float8)(0.0f), 127.0f / a, isgreater(a, (float8)(0.0f)));
  int8 s;
  __global uchar* o = (__global uchar*)aq + (size_t)(m / RB) * RB * K + (size_t)g * 256 * RB + (m % RB) * 32;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const char c0 = convert_char_rte(v[2 * j] * ((const float*)&inv)[j]);
    const char c1 = convert_char_rte(v[2 * j + 1] * ((const float*)&inv)[j]);
    ((int*)&s)[j] = c0 + c1;
    intel_sub_group_block_write_uc(o + j * 32 * RB, as_uchar(c0));
    intel_sub_group_block_write_uc(o + j * 32 * RB + 16, as_uchar(c1));
  }
  s = few_sum8(s);
  const int l = get_sub_group_local_id();
  if (l < 8) mx[g * 8 + l] = ((const float*)&a)[l], sm[g * 8 + l] = ((const int*)&s)[l];
}
inline void row_scales_few(__local const float* mx, __local const int* sm, __global half* ag, __global float* gs,
                           __global float* asc, int m, int KG) {
  const int KH = (KG + 15) / 16;
  float e = 0.0f;
  for (int i = get_local_id(0); i < KG * 8; i += get_local_size(0)) e = fmax(e, mx[i]);
  e = work_group_reduce_max(e);
  if (get_local_id(0) == 0) asc[m] = e / 127.0f;
  for (int g = get_local_id(0); g < KH * 16; g += get_local_size(0)) {
    float s = 0.0f;
    if (g < KG && e > 0.0f)
      for (int j = 0; j < 8; ++j) s += mx[g * 8 + j] / e * sm[g * 8 + j];
    if (g < KG)
      for (int j = 0; j < 8; ++j) gs[((size_t)g * 8 + j) * 16 + m] = e > 0.0f ? mx[g * 8 + j] / e : 0.0f;
    vstore_half(s, (((size_t)(m / RB) * KH + g / 16) * RB + m % RB) * 16 + g % 16, ag);
  }
}
#else
#define SCALES 1
#endif

// silu(gate) * up of rows of halves [M][F], in int8 with a scale for 256 values, as the down product takes it; rows
// from T on are zeros. grid (256, M), local (256, 1)
// (-DSWLD=2: rows [gate | up], 2 F apart)
#ifndef SWLD
#define SWLD 1
#endif
SG16 __kernel void g4_swi(__global const TT* G, __global const TT* U, __global uint* aq, __global half* ag,
                          __global float* gs, __global float* asc, int M, int F, int T) {
  __local float mx[128 * SCALES];
  __local int sm[128 * SCALES];
  const int KG = F / 256, m = get_group_id(1), sg = get_sub_group_id(), nsg = get_num_sub_groups();
  const bool on = m < T;
  for (int g = sg; g < KG; g += nsg) {
    const size_t at = (size_t)m * F * SWLD + g * 256;
#ifdef FEW
    float v[16] = {0.0f};
    if (on)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float8 x = LOAD8(G + at + 128 * j), u = LOAD8(U + at + 128 * j), y = x / (1.0f + native_exp(-x)) * u;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[8 * j + i] = ((const float*)&y)[i];
      }
    quant_few(v, aq, m, g, F, mx, sm);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  row_scales_few(mx, sm, ag, gs, asc, m, KG);
}
#else
    float v[16];
    float a = 0.0f;
    if (on) {
      const ushort8 g0 = intel_sub_group_block_read_us8(G + at), g1 = intel_sub_group_block_read_us8(G + at + 128),
                    u0 = intel_sub_group_block_read_us8(U + at), u1 = intel_sub_group_block_read_us8(U + at + 128);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const ushort gh = i < 8 ? ((const ushort*)&g0)[i] : ((const ushort*)&g1)[i - 8],
                     uh = i < 8 ? ((const ushort*)&u0)[i] : ((const ushort*)&u1)[i - 8];
        const float x = convert_float(as_half(gh)), u = convert_float(as_half(uh));
        v[i] = x / (1.0f + native_exp(-x)) * u;
        a = fmax(a, fabs(v[i]));
      }
    }
    a = sub_group_reduce_max(a);
    const float inv = a > 0.0f ? 127.0f / a : 0.0f;
    // (value 16 i + l is lane l's v[i]; a byte of the tiles' word needs 4 neighbouring lanes: written as bytes)
    char16 q = 0;
    if (on)
#pragma unroll
      for (int i = 0; i < 16; ++i) ((char*)&q)[i] = convert_char_rte(v[i] * inv);
    __global char* o = (__global char*)aq + (size_t)(m / 32) * 32 * F + (size_t)g * 8192 + (m % 32) * 32;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const char c = ((const char*)&q)[i];
      s += c;
      intel_sub_group_block_write_uc((__global uchar*)o + (i / 2) * 1024 + (i % 2) * 16, as_uchar(c));
    }
    s = sub_group_reduce_add(s);
    if (get_sub_group_local_id() == 0) mx[g] = a, sm[g] = s;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float e = 0.0f;
  for (int i = get_sub_group_local_id(); i < KG; i += 16) e = fmax(e, mx[i]);
  e = sub_group_reduce_max(e);
  if (get_local_id(0) == 0) asc[m] = e / 127.0f;
  for (int g = get_local_id(0); g < KG; g += get_local_size(0))
    put_scale(gs, ag, m, g, KG, e > 0.0f ? mx[g] / e : 0.0f, sm[g]);
}
#endif

// 256 values of row m, group g (value 16 i + l in lane l's v[i]) rounded to int8 at their largest, into the tiles;
// their sum
inline float quant_tiles(const float* v, __global uint* aq, int m, int g, int K, int* sum) {
  float a = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) a = fmax(a, fabs(v[i]));
  a = sub_group_reduce_max(a);
  const float inv = a > 0.0f ? 127.0f / a : 0.0f;
  __global uchar* o = (__global uchar*)aq + (size_t)(m / 32) * 32 * K + (size_t)g * 8192 + (m % 32) * 32;
  int s = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const char c = convert_char_rte(v[i] * inv);
    s += c;
    intel_sub_group_block_write_uc(o + (i / 2) * 1024 + (i % 2) * 16, as_uchar(c));
  }
  *sum = sub_group_reduce_add(s);
  return a;
}
// a row's scales from its groups' largest values mx and sums sm (after a barrier), by the whole work-group
inline void row_scales(__local const float* mx, __local const int* sm, __global half* ag, __global float* gs,
                       __global float* asc, int m, int KG) {
  float e = 0.0f;
  for (int i = get_sub_group_local_id(); i < KG; i += 16) e = fmax(e, mx[i]);
  e = sub_group_reduce_max(e);
  if (get_local_id(0) == 0) asc[m] = e / 127.0f;
  for (int g = get_local_id(0); g < KG; g += get_local_size(0))
    put_scale(gs, ag, m, g, KG, e > 0.0f ? mx[g] / e : 0.0f, sm[g]);
}

#ifdef PK
// One pass over a row between two products (K = PK, at most 32 groups): the product t (halves) through its output norm
// into the residual x, x += w * t / rms(t) (eps), then x through the next norm (w2, eps2) as the next product's input
// tiles. -DNOADD: the norm and the tiles only (t, w unread). Rows from T on: zeros in the tiles. grid (256, M), local
// (256, 1): a sub-group has groups g and g + 16 of the row in registers
SG16 __kernel void g4_pnq(__global float* x, __global const TT* t, __global const float* w, float eps,
                          __global const float* w2, float eps2, __global uint* aq, __global half* ag,
                          __global float* gs, __global float* asc, int T) {
  __local float mx[32 * SCALES];
  __local int sm[32 * SCALES];
  const int KG = PK / 256, m = get_group_id(1), sg = get_sub_group_id();
  __global float* xr = x + (size_t)m * PK;
  float v[2][16];
  float ss = 0.0f;
  if (m < T) {
#ifndef NOADD
    float y[2][16];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int at = (sg + 16 * c) * 256;
      if (at >= PK) continue;
      const float8 a = LOAD8(t + (size_t)m * PK + at), b = LOAD8(t + (size_t)m * PK + at + 128);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        y[c][i] = i < 8 ? ((const float*)&a)[i] : ((const float*)&b)[i - 8];
        ss += y[c][i] * y[c][i];
      }
    }
    const float r = rsqrt(work_group_reduce_add(ss) / PK + eps);
    ss = 0.0f;
#endif
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int at = (sg + 16 * c) * 256;
      if (at >= PK) continue;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        __global uint* xp = (__global uint*)(xr + at + 128 * j);
        float8 a = as_float8(intel_sub_group_block_read8(xp));
#ifndef NOADD
        const float8 wa = as_float8(intel_sub_group_block_read8((__global const uint*)(w + at + 128 * j)));
        a += (float8)(y[c][8 * j], y[c][8 * j + 1], y[c][8 * j + 2], y[c][8 * j + 3], y[c][8 * j + 4], y[c][8 * j + 5],
                      y[c][8 * j + 6], y[c][8 * j + 7]) * r * wa;
        intel_sub_group_block_write8(xp, as_uint8(a));
#endif
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float u = ((const float*)&a)[i];
          v[c][8 * j + i] = u, ss += u * u;
        }
      }
    }
    ss = rsqrt(work_group_reduce_add(ss) / PK + eps2);
  }
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int g = sg + 16 * c;
    if (g >= KG) continue;
    float z[16];
    const float8 a = as_float8(intel_sub_group_block_read8((__global const uint*)(w2 + g * 256))),
                 b = as_float8(intel_sub_group_block_read8((__global const uint*)(w2 + g * 256 + 128)));
#pragma unroll
    for (int i = 0; i < 16; ++i)
      z[i] = m < T ? v[c][i] * ss * (i < 8 ? ((const float*)&a)[i] : ((const float*)&b)[i - 8]) : 0.0f;
#ifdef FEW
    quant_few(z, aq, m, g, PK, mx, sm);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  row_scales_few(mx, sm, ag, gs, asc, m, KG);
#else
    int s;
    const float e = quant_tiles(z, aq, m, g, PK, &s);
    if (get_sub_group_local_id() == 0) mx[g] = e, sm[g] = s;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  row_scales(mx, sm, ag, gs, asc, m, KG);
#endif
}
#endif

// The attention's output o [M][K] (floats) times the sigmoid of its gate (halves [M][K]) as the output product's tiles;
// (-DGLD: the gate's rows so far apart, not K)
#ifndef GLD
#define GLD K
#endif
// rows from T on: zeros. grid (256, M), local (256, 1)
SG16 __kernel void g4_gate(__global const float* o, __global const TT* gt, __global uint* aq, __global half* ag,
                           __global float* gs, __global float* asc, int M, int K, int T) {
  __local float mx[128 * SCALES];
  __local int sm[128 * SCALES];
  const int KG = K / 256, m = get_group_id(1);
  for (int g = get_sub_group_id(); g < KG; g += get_num_sub_groups()) {
    const size_t at = (size_t)m * K + g * 256;
    float v[16];
    if (m < T) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#ifdef OH  // (o as halves)
        const float8 a =
            convert_float8(as_half8(intel_sub_group_block_read_us8((__global const ushort*)o + at + 128 * j)));
#else
        const float8 a = as_float8(intel_sub_group_block_read8((__global const uint*)(o + at + 128 * j)));
#endif
        const float8 b = LOAD8(gt + (size_t)m * GLD + g * 256 + 128 * j);
#pragma unroll
        for (int i = 0; i < 8; ++i)
          v[8 * j + i] = ((const float*)&a)[i] / (1.0f + native_exp(-((const float*)&b)[i]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }
#ifdef FEW
    quant_few(v, aq, m, g, K, mx, sm);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  row_scales_few(mx, sm, ag, gs, asc, m, KG);
#else
    int s;
    const float e = quant_tiles(v, aq, m, g, K, &s);
    if (get_sub_group_local_id() == 0) mx[g] = e, sm[g] = s;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  row_scales(mx, sm, ag, gs, asc, m, KG);
#endif
}

// A product t [M][N] into C [M][ldc]: added (mode 1), or C = silu(C) * t (mode 2, a SwiGLU's up). grid (N, M)
SG16 __kernel void g4_into(__global const float* t, __global float* C, int N, int ldc, int mode) {
  const size_t n = get_global_id(0), m = get_global_id(1), at = m * ldc + n;
  const float c = C[at], v = t[m * N + n];
  C[at] = mode == 1 ? c + v : c / (1.0f + native_exp(-c)) * v;
}

// x += w * t / rms(t), the rows t of halves (ops.cl post_norm_add's sums). grid (256, T), local (256, 1)
#ifdef TF
#define VAL(p) (p)
#else
#define VAL(p) convert_float(as_half(p))
#endif
SG16 __kernel void g4_post(__global float* x, __global const TT* t, __global const float* w, int K, float eps) {
  const size_t m = get_group_id(1);
  float ss = 0.0f;
  for (int i = get_local_id(0); i < K; i += get_local_size(0)) {
    const float v = VAL(t[m * K + i]);
    ss += v * v;
  }
  const float r = rsqrt(work_group_reduce_add(ss) / K + eps);
  for (int i = get_local_id(0); i < K; i += get_local_size(0))
    x[m * K + i] += VAL(t[m * K + i]) * r * w[i];
}
#endif

#ifdef G4_MV
// Passes of TR rows (1, 2, 4, 8: generation, a check of drafts) from g4_mm's panels. aq [KG][8][TR][32] int8; gs
// [KG][16] floats, a group's scale for row t in place t, relative to the
// row's asc; ag [KH][TR][16] halves; w, wd, wm as g4_mm. A work-group is a core with pw panels, whose groups its
// threads share evenly: thread th reads groups
// u0 .. u1 - 1 of them, one stretch of memory. A panel read by several threads: its parts wait in local memory
// and are added in the threads' order (the same
// result every time). C [TR][ldc] floats. -DPFD: groups fetched ahead into L2 (0: none). grid (16 x threads a
// core x groups), local (16 x threads)
#ifndef PFD
#define PFD 8
#endif
#define S_(x) #x
#define S(x) S_(x)
#if TR == 1
#define FT float
#define IT int
#define AT_ uint4
#define ALOAD "d64x32t"
#define AI(i) "AL(" AR##i ")"
#define AR0 "0,0"
#define AR1 "0,8"
#define AR2 "1,0"
#define AR3 "1,8"
#define AR4 "2,0"
#define AR5 "2,8"
#define AR6 "3,0"
#define AR7 "3,8"
#define EACH(X) X(0)
#elif TR == 2
#define FT float2
#define IT int2
#define AT_ uint8
#define ALOAD "d64x64t"
#define AI(i) "AL(" #i ",0)"
#define EACH(X) X(0) X(1)
#elif TR == 4
#define FT float4
#define IT int4
#define AT_ uint16
#define AI(i) "AL(" AR##i ")"
#define AR0 "0,0"
#define AR1 "2,0"
#define AR2 "4,0"
#define AR3 "6,0"
#define AR4 "8,0"
#define AR5 "10,0"
#define AR6 "12,0"
#define AR7 "14,0"
#define EACH(X) X(0) X(1) X(2) X(3)
#elif TR == 8
#define FT float8
#define IT int8
#define EACH(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#endif
#define FENCE __asm__ volatile("fence_sw\n");
#define DEF0(v, n) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=" S(n) " alias=<%0,0>\n" EACH(DZ) "}\n" \
  : "=rw"(v));
#define SET0(v, n) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=" S(n) " alias=<%0,0>\n" EACH(DZ) "}\n" \
  :: "rw"(v));
#define DZ(t) "mov (M1_NM, 16) DV(" #t ",0)<1> 0x0:d\n"
#define DP(i, s0) "dpas.s4.s8.8." S(TR) " (M1_NM, 16) %0.0 " s0 " W" #i ".0 " AI(i) "\n"
#define WD(i, o) ".decl W" #i " v_type=G type=ud num_elts=64 alias=<" o ">\n"
// a group: its 8 products, then f += d * s * c
#define CVT(t) "mov (M1_NM, 16) T(" #t ",0)<1> CI(" #t ",0)<1;1,0>\nmul (M1_NM, 16) T(" #t ",0)<1> T(" #t \
  ",0)<1;1,0> SC(0," #t ")<0;1,0>\n" \
  "mad (M1_NM, 16) FV(" #t ",0)<1> T(" #t ",0)<1;1,0> DD(0,0)<1;1,0> FV(" #t ",0)<1;1,0>\n"
#define CPY(t) "mov (M1_NM, 16) OV(" #t ",0)<1> FV(" #t ",0)<1;1,0>\n"
#define GROUP __asm__ volatile("{\n" WD(0, "%2,0") WD(1, "%2,256") WD(2, "%3,0") WD(3, "%3,256") WD(4, "%4,0") \
  WD(5, "%4,256") WD(6, "%5,0") WD(7, "%5,256") \
  ".decl AL v_type=G type=ud num_elts=" S(ALN) " alias=<%6,0>\n.decl CI v_type=G type=d num_elts=" S(CN) \
  " alias=<%0,0>\n.decl T v_type=G type=f num_elts=" S(CN) " alias=<%0,0>\n" \
  ".decl FV v_type=G type=f num_elts=" S(CN) \
  " alias=<%1,0>\n.decl DD v_type=G type=f num_elts=16 alias=<%7,0>\n" \
  ".decl SC v_type=G type=f num_elts=16 alias=<%8,0>\n" \
  DP(0, "%%null.0") DP(1, "%0.0") DP(2, "%0.0") DP(3, "%0.0") DP(4, "%0.0") DP(5, "%0.0") DP(6, "%0.0") DP(7, \
  "%0.0") EACH(CVT) "}\n" \
  :: "rw"(c), "rw"(f), "rw"(q0), "rw"(q1), "rw"(q2), "rw"(q3), "rw"(a), "rw"(d), "rw"(s));
#if TR == 1
#define CN 16
#define ALN 64
#elif TR == 2
#define CN 32
#define ALN 128
#elif TR == 4
#define CN 64
#define ALN 256
#else
#define CN 128
#endif
#if TR == 8
// (the group in two halves of 128 columns: 8 rows by 32 columns are 4 registers)
#define DP8(i, s0, a) "dpas.s4.s8.8.8 (M1_NM, 16) %0.0 " s0 " W" #i ".0 " a "\n"
#define AD8(n, o) ".decl A" #n " v_type=G type=ud num_elts=64 alias=<" o ">\n"
#define GDECL ".decl CI v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  ".decl T v_type=G type=f num_elts=128 alias=<%0,0>\n.decl FV v_type=G type=f num_elts=128 alias=<%1,0>\n"
#define HALF8(s0, qa, qb, aa, ab) __asm__ volatile("{\n" WD(0, "%1,0") WD(1, "%1,256") WD(2, "%2,0") WD(3, \
  "%2,256") AD8(0, "%3,0") AD8(1, "%3,256") AD8(2, "%4,0") AD8(3, "%4,256") \
  DP8(0, s0, "A0(0,0)") DP8(1, "%0.0", "A1(0,0)") DP8(2, "%0.0", "A2(0,0)") DP8(3, "%0.0", "A3(0,0)") "}\n" :: \
  "rw"(c), "rw"(qa), "rw"(qb), "rw"(aa), "rw"(ab));
#define FOLD8 __asm__ volatile("{\n" GDECL \
  ".decl DD v_type=G type=f num_elts=16 alias=<%2,0>\n.decl SC v_type=G type=f num_elts=16 alias=<%3,0>\n" \
  EACH(CVT) "}\n" :: "rw"(c), "rw"(f), "rw"(d), "rw"(s));
#endif
// -DS32: an input scale for every 32 columns, gs [KG][8][16 rows]: each product has sums of its own, PB of them
// at a time in c
#ifdef S32
#if TR <= 2
#define PB 8
#elif TR == 4
#define PB 4
#else
#define PB 2
#endif
#define S32C(i, j, t, r) "mov (M1_NM, 16) T(" #r ",0)<1> CI(" #r ",0)<1;1,0>\nmul (M1_NM, 16) T(" #r ",0)<1> T(" \
  #r ",0)<1;1,0> SC(" #i "," #t ")<0;1,0>\n" \
  "mad (M1_NM, 16) FV(" #t ",0)<1> T(" #r ",0)<1;1,0> DD(0,0)<1;1,0> FV(" #t ",0)<1;1,0>\n"
#define S32D(n) ".decl CI v_type=G type=d num_elts=" #n " alias=<%0,0>\n.decl T v_type=G type=f num_elts=" #n \
  " alias=<%0,0>\n.decl FV v_type=G type=f num_elts=" S(CN) " alias=<%1,0>\n" \
  ".decl DD v_type=G type=f num_elts=16 alias=<%2,0>\n.decl SC v_type=G type=f num_elts=128 alias=<%3,0>\n"
#define DPX(o, w, a) "dpas.s4.s8.8." S(TR) " (M1_NM, 16) CI" #o ".0 %%null.0 " w ".0 " a "\n"
#define CX(o, b) ".decl CI" #o " v_type=G type=d num_elts=" S(CN) " alias=<%0," #b ">\n"
#endif
#define G8_1(v, p, o) __asm__ volatile("lsc_load.ugm.ca.ca (M1_NM, 1) %0:d64x64t flat[%1+" #o "]:a64\n" : "=rw"(v) \
  : "rw"(p));
#define P8(p, o) "lsc_load.ugm.uc.ca (M1_NM, 1) %%null:d64x64t flat[%0+" #o "]:a64\n"

// -DTWO (with TR 8): 16 rows, the second eight in blocks of their own: aq [2][KG][8][8][32], ag [2][KH][8][16],
// gs row t in place t
// -DSOFTCAP=c: the output head's soft cap, c tanh(v / c)
#ifdef SOFTCAP
#define G4_OUT(v) (SOFTCAP * tanh((v) * (1.0f / SOFTCAP)))
#else
#define G4_OUT(v) (v)
#endif
#ifdef TWO
#define NR 16
#else
#define NR TR
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void g4_mv(__global const uchar* w, __global const ushort* wd, __global const uchar* wm, __global const
    uchar* aq, __global const float* gs,
                    __global const uchar* ag, __global const float* asc, __global float* C, int N, int K, int ldc,
                        int pw) {
  __local float part[NTH * 2 * 16 * NR];  // (a thread's first and last piece: [thread][which][row][16])
  const int KG = K / 256, KH = (KG + 15) / 16, l = get_sub_group_local_id(), th = get_sub_group_id(), p0 =
      get_group_id(0) * pw, np = min(pw, N / 16 - p0);
  if (np <= 0) return;
  const int U = np * KG;
#define U0(t) (int)((long)U * (t) / NTH)
  const int u1 = U0(th + 1);
  int u = U0(th);
  IT c;
  FT f;
  DEF0(c, CN) DEF0(f, CN)
#ifdef TWO
  FT fb;
  DEF0(fb, CN)
#endif
#ifdef S32
#if TR == 1
  int8 cb0;
  __asm__ volatile("mov (M1_NM, 16) %0(0,0)<1> 0x0:d\n" : "=rw"(cb0));
#else
  int16 cb1;
  __asm__ volatile("mov (M1_NM, 16) %0(0,0)<1> 0x0:d\n" : "=rw"(cb1));
#endif
#endif
  float e[NR];
  for (int t = 0; t < NR; ++t) e[t] = asc[t];
  int which = 0;
  while (u < u1) {
    const int p = u / KG, g0 = u % KG, g1 = min(KG, g0 + u1 - u);
    SET0(f, CN)
#ifdef TWO
    SET0(fb, CN)
#endif
    if (g0 == 0)  // (the thread with a panel's first group: the offsets' product)
      for (int h = 0; h < KH; ++h) {
        ushort16 m;
        const ulong mp = (ulong)(wm + ((size_t)(p0 + p) * KH + h) * 512);
        G8_1(m, mp, 0x0)
        const __global uint* bp = (const __global uint*)(ag + (size_t)h * 32 * TR);
#if TR == 1
        const uint b0 = intel_sub_group_block_read(bp);  // (32 bytes and 32 more, not read by the product)
        __asm__ volatile("{\n.decl BL v_type=G type=ud num_elts=16 alias=<%1,0>\n"
            ".decl MU v_type=G type=ud num_elts=128 alias=<%2,0>\n"
                "dpas.hf.hf.8.1 (M1_NM, 16) %0.0 %0.0 MU.0 BL(0,0)\n}\n" :: "rw"(f), "rw"(b0), "rw"(m));
#elif TR == 2
        const uint b0 = intel_sub_group_block_read(bp);
        __asm__ volatile("{\n.decl BL v_type=G type=ud num_elts=16 alias=<%1,0>\n"
            ".decl MU v_type=G type=ud num_elts=128 alias=<%2,0>\n"
                "dpas.hf.hf.8.2 (M1_NM, 16) %0.0 %0.0 MU.0 BL(0,0)\n}\n" :: "rw"(f), "rw"(b0), "rw"(m));
#elif TR == 8
        const uint4 b0 = intel_sub_group_block_read4(bp);
        __asm__ volatile("{\n.decl BL v_type=G type=ud num_elts=64 alias=<%1,0>\n"
            ".decl MU v_type=G type=ud num_elts=128 alias=<%2,0>\n"
                "dpas.hf.hf.8.8 (M1_NM, 16) %0.0 %0.0 MU.0 BL(0,0)\n}\n" :: "rw"(f), "rw"(b0), "rw"(m));
#ifdef TWO
        {
          const uint4 b1 = intel_sub_group_block_read4(bp + KH * 64);
          __asm__ volatile("{\n.decl BL v_type=G type=ud num_elts=64 alias=<%1,0>\n"
              ".decl MU v_type=G type=ud num_elts=128 alias=<%2,0>\n"
                  "dpas.hf.hf.8.8 (M1_NM, 16) %0.0 %0.0 MU.0 BL(0,0)\n}\n" :: "rw"(fb), "rw"(b1), "rw"(m));
        }
#endif
#else
        const uint2 b0 = intel_sub_group_block_read2(bp);
        __asm__ volatile("{\n.decl BL v_type=G type=ud num_elts=32 alias=<%1,0>\n"
            ".decl MU v_type=G type=ud num_elts=128 alias=<%2,0>\n"
                "dpas.hf.hf.8.4 (M1_NM, 16) %0.0 %0.0 MU.0 BL(0,0)\n}\n" :: "rw"(f), "rw"(b0), "rw"(m));
#endif
      }
    __global const ushort* dp = wd + ((size_t)(p0 + p) * KG + g0) * 16;
    __attribute__((opencl_unroll_hint(1))) for (int g = g0; g < g1; ++g, dp += 16) {
      const ulong wp = (ulong)(w + ((size_t)(p0 + p) * KG + g) * 2048), ap = (ulong)(aq + (size_t)g * 256 * TR);
#if PFD
      if (u + (g - g0) + PFD < u1) __asm__ volatile(P8(, 0x0) P8(, 0x200) P8(, 0x400) P8(, 0x600) :: "rw"(wp + PFD
          * 2048));
#endif
      ushort16 q0, q1, q2, q3;
      G8_1(q0, wp, 0x0) G8_1(q1, wp, 0x200) G8_1(q2, wp, 0x400) G8_1(q3, wp, 0x600)
#if TR == 8
      ushort16 a0, a1, a2, a3;
      G8_1(a0, ap, 0x0) G8_1(a1, ap, 0x200) G8_1(a2, ap, 0x400) G8_1(a3, ap, 0x600)
#elif TR == 4
      uint16 a;
      __asm__ volatile("{\n.decl A1 v_type=G type=ud num_elts=128 alias=<%0,512>\n"
          "lsc_load.ugm.ca.ca (M1_NM, 1) %0:d64x64t flat[%1]:a64\n"
                       "lsc_load.ugm.ca.ca (M1_NM, 1) A1:d64x64t flat[%1+0x200]:a64\n}\n" : "=rw"(a) : "rw"(ap));
#else
      AT_ a;
      __asm__ volatile("lsc_load.ugm.ca.ca (M1_NM, 1) %0:" ALOAD " flat[%1]:a64\n" : "=rw"(a) : "rw"(ap));
#endif
      const float d = convert_float(as_half(intel_sub_group_block_read_us(dp)));
#ifdef S32
      const float8 s = as_float8(intel_sub_group_block_read8((__global const uint*)gs + g * 128));
#if TR == 1
      __asm__ volatile("{\n" S32D(128) WD(0, "%4,0") WD(1, "%4,256") WD(2, "%5,0") WD(3, "%5,256") WD(4, "%6,0")
          WD(5, "%6,256") WD(6, "%7,0") WD(7, "%7,256")
        ".decl AL v_type=G type=ud num_elts=64 alias=<%8,0>\n" CX(0, 0) CX(1, 64) CX(2, 128) CX(3, 192) CX(4, 256)
            CX(5, 320) CX(6, 384) CX(7, 448)
        DPX(0, "W0", AI(0)) DPX(1, "W1", AI(1)) DPX(2, "W2", AI(2)) DPX(3, "W3", AI(3)) DPX(4, "W4", AI(4)) DPX(5,
            "W5", AI(5)) DPX(6, "W6", AI(6)) DPX(7, "W7", AI(7))
        S32C(0, 0, 0, 0) S32C(1, 1, 0, 1) S32C(2, 2, 0, 2) S32C(3, 3, 0, 3) S32C(4, 4, 0, 4) S32C(5, 5, 0, 5)
            S32C(6, 6, 0, 6) S32C(7, 7, 0, 7) "}\n"
        :: "rw"(cb0), "rw"(f), "rw"(d), "rw"(s), "rw"(q0), "rw"(q1), "rw"(q2), "rw"(q3), "rw"(a));
#elif TR == 2
      __asm__ volatile("{\n" S32D(256) WD(0, "%4,0") WD(1, "%4,256") WD(2, "%5,0") WD(3, "%5,256") WD(4, "%6,0")
          WD(5, "%6,256") WD(6, "%7,0") WD(7, "%7,256")
        ".decl AL v_type=G type=ud num_elts=128 alias=<%8,0>\n" CX(0, 0) CX(1, 128) CX(2, 256) CX(3, 384) CX(4,
            512) CX(5, 640) CX(6, 768) CX(7, 896)
        DPX(0, "W0", AI(0)) DPX(1, "W1", AI(1)) DPX(2, "W2", AI(2)) DPX(3, "W3", AI(3)) DPX(4, "W4", AI(4)) DPX(5,
            "W5", AI(5)) DPX(6, "W6", AI(6)) DPX(7, "W7", AI(7))
        S32C(0, 0, 0, 0) S32C(0, 0, 1, 1) S32C(1, 1, 0, 2) S32C(1, 1, 1, 3) S32C(2, 2, 0, 4) S32C(2, 2, 1, 5)
            S32C(3, 3, 0, 6) S32C(3, 3, 1, 7)
        S32C(4, 4, 0, 8) S32C(4, 4, 1, 9) S32C(5, 5, 0, 10) S32C(5, 5, 1, 11) S32C(6, 6, 0, 12) S32C(6, 6, 1, 13)
            S32C(7, 7, 0, 14) S32C(7, 7, 1, 15) "}\n"
        :: "rw"(cb1), "rw"(f), "rw"(d), "rw"(s), "rw"(q0), "rw"(q1), "rw"(q2), "rw"(q3), "rw"(a));
#elif TR == 4
#define S4(i, b) S32C(i, i, 0, b##0) S32C(i, i, 1, b##1) S32C(i, i, 2, b##2) S32C(i, i, 3, b##3)
#define R00 0
#define HALF4(i0, i1, i2, i3, qa, qb) __asm__ volatile("{\n" S32D(256) \
  ".decl W0 v_type=G type=ud num_elts=64 alias=<%4,0>\n.decl W1 v_type=G type=ud num_elts=64 alias=<%4,256>\n" \
        ".decl W2 v_type=G type=ud num_elts=64 alias=<%5,0>\n" \
  ".decl W3 v_type=G type=ud num_elts=64 alias=<%5,256>\n" \
  ".decl AL v_type=G type=ud num_elts=256 alias=<%6,0>\n" CX(0, 0) CX(1, 256) CX(2, 512) CX(3, 768) \
        DPX(0, "W0", AI(i0)) DPX(1, "W1", AI(i1)) DPX(2, "W2", AI(i2)) DPX(3, "W3", AI(i3)) \
        S32C(i0, i0, 0, 0) S32C(i0, i0, 1, 1) S32C(i0, i0, 2, 2) S32C(i0, i0, 3, 3) S32C(i1, i1, 0, 4) S32C(i1, \
  i1, 1, 5) S32C(i1, i1, 2, 6) S32C(i1, i1, 3, 7) \
        S32C(i2, i2, 0, 8) S32C(i2, i2, 1, 9) S32C(i2, i2, 2, 10) S32C(i2, i2, 3, 11) S32C(i3, i3, 0, 12) S32C(i3, \
  i3, 1, 13) S32C(i3, i3, 2, 14) S32C(i3, i3, 3, 15) "}\n" \
        :: "rw"(cb1), "rw"(f), "rw"(d), "rw"(s), "rw"(qa), "rw"(qb), "rw"(a));
      HALF4(0, 1, 2, 3, q0, q1) HALF4(4, 5, 6, 7, q2, q3)
#else
#define ROW8(i, b0, b1, b2, b3, b4, b5, b6, b7) S32C(i, i, 0, b0) S32C(i, i, 1, b1) S32C(i, i, 2, b2) S32C(i, i, \
  3, b3) S32C(i, i, 4, b4) S32C(i, i, 5, b5) S32C(i, i, 6, b6) S32C(i, i, 7, b7)
#define PAIR8(i0, i1, qa, aa) __asm__ volatile("{\n" S32D(256) \
  ".decl W0 v_type=G type=ud num_elts=64 alias=<%4,0>\n.decl W1 v_type=G type=ud num_elts=64 alias=<%4,256>\n" \
        ".decl A0 v_type=G type=ud num_elts=64 alias=<%5,0>\n" \
  ".decl A1 v_type=G type=ud num_elts=64 alias=<%5,256>\n" CX(0, 0) CX(1, 512) \
  DPX(0, "W0", "A0(0,0)") DPX(1, "W1", "A1(0,0)") \
        ROW8(i0, 0, 1, 2, 3, 4, 5, 6, 7) ROW8(i1, 8, 9, 10, 11, 12, 13, 14, 15) "}\n" :: "rw"(cb1), "rw"(f), \
  "rw"(d), "rw"(s), "rw"(qa), "rw"(aa));
      PAIR8(0, 1, q0, a0) PAIR8(2, 3, q1, a1) PAIR8(4, 5, q2, a2) PAIR8(6, 7, q3, a3)
#ifdef TWO
#define S32E(i, t, u, r) "mov (M1_NM, 16) T(" #r ",0)<1> CI(" #r ",0)<1;1,0>\nmul (M1_NM, 16) T(" #r ",0)<1> T(" \
  #r ",0)<1;1,0> SC(" #i "," #u ")<0;1,0>\n" \
        "mad (M1_NM, 16) FV(" #t ",0)<1> T(" #r ",0)<1;1,0> DD(0,0)<1;1,0> FV(" #t ",0)<1;1,0>\n"
#define ROWB(i, b0, b1, b2, b3, b4, b5, b6, b7) S32E(i, 0, 8, b0) S32E(i, 1, 9, b1) S32E(i, 2, 10, b2) S32E(i, 3, \
  11, b3) S32E(i, 4, 12, b4) S32E(i, 5, 13, b5) S32E(i, 6, 14, b6) S32E(i, 7, 15, b7)
#define PAIRB(i0, i1, qa, aa) __asm__ volatile("{\n" S32D(256) \
  ".decl W0 v_type=G type=ud num_elts=64 alias=<%4,0>\n.decl W1 v_type=G type=ud num_elts=64 alias=<%4,256>\n" \
        ".decl A0 v_type=G type=ud num_elts=64 alias=<%5,0>\n" \
  ".decl A1 v_type=G type=ud num_elts=64 alias=<%5,256>\n" CX(0, 0) CX(1, 512) \
  DPX(0, "W0", "A0(0,0)") DPX(1, "W1", "A1(0,0)") \
        ROWB(i0, 0, 1, 2, 3, 4, 5, 6, 7) ROWB(i1, 8, 9, 10, 11, 12, 13, 14, 15) "}\n" :: "rw"(cb1), "rw"(fb), \
  "rw"(d), "rw"(s), "rw"(qa), "rw"(aa));
      {
        const ulong bp = ap + (ulong)K * 8;
        ushort16 b0, b1, b2, b3;
        G8_1(b0, bp, 0x0) G8_1(b1, bp, 0x200) G8_1(b2, bp, 0x400) G8_1(b3, bp, 0x600)
        PAIRB(0, 1, q0, b0) PAIRB(2, 3, q1, b1) PAIRB(4, 5, q2, b2) PAIRB(6, 7, q3, b3)
      }
#endif
#endif
#else
      const float s = as_float(intel_sub_group_block_read((__global const uint*)gs + g * 16));
#if TR == 8
      HALF8("%%null.0", q0, q1, a0, a1) HALF8("%0.0", q2, q3, a2, a3) FOLD8
#else
      GROUP
#endif
#endif
    }
    // the piece: a whole panel or one shared with other threads
    FT o;
    __asm__ volatile("{\n.decl OV v_type=G type=f num_elts=" S(CN)
        " alias=<%0,0>\n.decl FV v_type=G type=f num_elts=" S(CN) " alias=<%1,0>\n" EACH(CPY) "}\n" : "=rw"(o) :
        "rw"(f));
#ifdef TWO
    FT ob;
    __asm__ volatile("{\n.decl OV v_type=G type=f num_elts=" S(CN)
        " alias=<%0,0>\n.decl FV v_type=G type=f num_elts=" S(CN) " alias=<%1,0>\n" EACH(CPY) "}\n" : "=rw"(ob) :
        "rw"(fb));
#endif
    const bool whole = g0 == 0 && g1 == KG;
#pragma unroll
    for (int t = 0; t < NR; ++t) {
#ifdef TWO
      const float v = t < 8 ? ((const float*)&o)[t] : ((const float*)&ob)[t - 8];
#else
      const float v = ((const float*)&o)[t];
#endif
      if (whole)
        intel_sub_group_block_write((__global uint*)(C + (size_t)t * ldc + (p0 + p) * 16), as_uint(G4_OUT(v * e[t])));
      else intel_sub_group_block_write((__local uint*)(part + ((th * 2 + which) * NR + t) * 16), as_uint(v));
    }
    if (!whole) which = 1;
    u += g1 - g0;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // the shared panels: each added up by one thread
  for (int p = th; p < np; p += NTH) {
    const int a = p * KG, b = a + KG;
    int t0 = (int)((long)a * NTH / U);
    while (U0(t0 + 1) <= a) ++t0;
    if (U0(t0) <= a && U0(t0 + 1) >= b) continue;  // (whole)
    float v[NR];
#pragma unroll
    for (int t = 0; t < NR; ++t) v[t] = 0.0f;
    for (int q = t0; q < NTH && U0(q) < b; ++q) {
      if (U0(q) == U0(q + 1)) continue;
      // (its slot 1 when a shared panel came before this one in its stretch)
      const int first = U0(q) / KG, wh = first == p ? 0 : (U0(q) % KG != 0 ? 1 : 0);
#pragma unroll
      for (int t = 0; t < NR; ++t) v[t] += as_float(intel_sub_group_block_read((__local const uint*)(part + ((q *
          2 + wh) * NR + t) * 16)));
    }
#pragma unroll
    for (int t = 0; t < NR; ++t)
      intel_sub_group_block_write((__global uint*)(C + (size_t)t * ldc + (p0 + p) * 16), as_uint(G4_OUT(v[t] * e[t])));
  }
}
#endif
