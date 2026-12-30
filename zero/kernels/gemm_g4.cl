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

// The engine's int8 rows (aq0 [M][K], scales asc0 [KG][M]) as g4_mm takes them. grid (256, M), local (256, 1)
SG16 __kernel void g4_act(__global const uint* aq0, __global const float* asc0, __global uint* aq, __global half* ag,
                          __global float* gs, __global float* asc, int M, int K) {
  const int KG = K / 256, m = get_group_id(1), l = get_sub_group_local_id();
  float e = 0.0f;
  for (int i = l; i < KG; i += 16) e = fmax(e, asc0[(size_t)i * M + m]);
  e = sub_group_reduce_max(e);
  if (get_local_id(0) == 0) asc[m] = e;
  for (int g = get_sub_group_id(); g < KG; g += get_num_sub_groups()) {
    const int s = put_tiles(aq, m, g, K, intel_sub_group_block_read4(aq0 + ((size_t)m * K + g * 256) / 4));
    if (l == 0) put_scale(gs, ag, m, g, KG, e > 0.0f ? asc0[(size_t)g * M + m] / e : 0.0f, s);
  }
}

// silu(gate) * up of rows of halves [M][F], in int8 with a scale for 256 values, as the down product takes it; rows
// from T on are zeros. grid (256, M), local (256, 1)
SG16 __kernel void g4_swi(__global const ushort* G, __global const ushort* U, __global uint* aq, __global half* ag,
                          __global float* gs, __global float* asc, int M, int F, int T) {
  __local float mx[128];
  __local int sm[128];
  const int KG = F / 256, m = get_group_id(1), sg = get_sub_group_id(), nsg = get_num_sub_groups();
  const bool on = m < T;
  for (int g = sg; g < KG; g += nsg) {
    const size_t at = (size_t)m * F + g * 256;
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

// x += w * t / rms(t), the rows t of halves (ops.cl post_norm_add's sums). grid (256, T), local (256, 1)
SG16 __kernel void g4_post(__global float* x, __global const ushort* t, __global const float* w, int K, float eps) {
  const size_t m = get_group_id(1);
  float ss = 0.0f;
  for (int i = get_local_id(0); i < K; i += get_local_size(0)) {
    const float v = convert_float(as_half(t[m * K + i]));
    ss += v * v;
  }
  const float r = rsqrt(work_group_reduce_add(ss) / K + eps);
  for (int i = get_local_id(0); i < K; i += get_local_size(0))
    x[m * K + i] += convert_float(as_half(t[m * K + i])) * r * w[i];
}
#endif
