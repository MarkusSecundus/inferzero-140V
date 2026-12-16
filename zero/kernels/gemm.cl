// C[M][ldc] (+)= A[M][K] * W[N][K]^T (written at column offset c_off): quantized weights x int8 activations,
// DP4a on Intel Xe-LPG. Compiled once per weight layout with -DQTYPE=<id> (and optionally -DACT32).
// -DXMX (GPUs with XMX matrix engines and 16-lane DPAS: Xe2 / Xe3, chosen at start by the engine and checked against
// the DP4a kernel on random data): the int8 dot products of 8 tokens x 16 columns x 32 values per instruction
// (cl_intel_subgroup_matrix_multiply_accumulate). Integer sums are exact either way, and the scales are applied by
// the same code in the same order, so the results are the DP4a kernel's bit for bit.
//
// Weight layouts (see src/quants.h and kernels/decode.cl), per 16-column group g and 256-superblock s:
//   native Q4_K(12) / Q5_K(13) / Q6_K(14) / Q8_0(8): repacked GGUF blocks
//   W8 (100..103): int8 q + per-16 int8 scales (+ per-16 mins), decoded just in time from any GGUF type.
//     100 = per-16 scales, 101 = per-32 scales, 102 = per-16 scales + mins, 103 = per-32 scales + mins
// Activations: aq [M][K] int8; asc [K/256][M] f32 (or [K/32][M] with -DACT32); absum [K/16][M] int16.
// accumulate: 0 = store, 1 = add to C, 2 = C = silu(C) * result (fused SwiGLU).
//
// -DMOE_TILES (mixture-of-experts prompt chunks, -DACT32 only): W holds the decoded experts [e0, e1) stacked
// (N rows each); the work is the slot tiles (expert, first slot, rows) of those experts, tiles tstart[e0] ..
// tstart[e1] of the tile list (kernels/moe.cl moe_scan), one 16-column group x one tile per work-group, looping
// over the tiles with the launch's y size as stride. Activation row of slot r: rowmap[r] (use_map) or r itself;
// C row r (row stride ldc); rowscale[r] multiplies the result (use_scale: the routing weight).

#define SG 16
#ifndef TM
#define TM 16  // tokens per sub-group (16 or 32)
#endif
#if TM != 16 && TM != 32
#error "TM must be 16 or 32"
#endif
#define TMV (TM / 16)
#ifndef CG
#define CG 1  // 16-column groups per work-group
#endif
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))
#ifdef DBG_NOBCAST
#define BCASTA(x, i) (x)
#else
#define BCASTA(x, i) BCAST(x, i)
#endif

#define Q4_K 12
#define Q5_K 13
#define Q6_K 14
#define Q8_0 8
// Q8_16 (QTYPE 9, 2026-11-24, -DACT32 only): the Q8_0 form with a scale per 16 values: int8 q as Q8_0's, a header of 16
// f32 per superblock (decode.cl -DW8_NV16: NVFP4 decoded exactly per 16, each 16-value half's UE4M3 scale as it is,
// no fold per 32). Each 64-value chunk's four exact int32 DP4a sums, each times its own weight scale and the 32-block's
// activation scale, added in K order. The expert tiles (MOE_TILES) and the dense GEMM alike
#define Q8_16 9
#define F32S (QTYPE == Q8_0 || QTYPE == Q8_16)  // (float weight scales in the header, applied per block)

#if QTYPE == 110 || QTYPE == 111
// H8 (QUEUE 31.12, kernels/h8.cl): weights and activations Hadamard-rotated, int8 with one scale per superblock each:
// the W8 values layout, a header of one float per superblock, no per-16 / per-32 scales or mins; activations with
// per-256 scales (never ACT32). The superblock's 256-value dot product is one integer sum.
// 111 (H8R): one scale per column (wh[column]) and per token (asc[token]) over the whole of K, so a split's whole dot
// product is one integer sum (|sum| <= 127 * 127 * K, within int32 up to K = 133,000); on XMX the DPAS accumulates it
// itself, with no add of its own per token.
#define W8 1
#define H8 1
#if QTYPE == 111
#define H8R 1
#endif
#define SC32 1
#define HAS_MIN 0
#define DPJ 16
#define HDR 1
#ifdef ACT32
#error "H8 takes per-256 activation scales"
#endif
#elif QTYPE >= 100
#define W8 1
#define SC32 (QTYPE & 1)
#define HAS_MIN (QTYPE >= 102)
#define DPJ 16
#define HDR 10
#elif QTYPE == Q4_K
#define SC32 1
#define HAS_MIN 1
#define DPJ 8
#define HDR 6
#elif QTYPE == Q5_K
#define SC32 1
#define HAS_MIN 1
#define DPJ 10
#define HDR 6
#elif QTYPE == Q6_K
#define SC32 0
#define HAS_MIN 0
#define DPJ 12
#define HDR 5
#elif QTYPE == Q8_0
#define SC32 1
#define HAS_MIN 0
#define DPJ 16
#define HDR 8
#elif QTYPE == Q8_16
#define SC32 0
#define HAS_MIN 0
#define DPJ 16
#define HDR 16
#ifndef ACT32
#error "Q8_16 needs -DACT32"
#endif
#else
#error "unsupported QTYPE"
#endif

#ifndef TP  // tokens per step of the dot-product loop (divides TM)
#if defined(W8) && HAS_MIN && !defined(W8M_TP_KEEP)
// (the layouts with mins, 102 / 103, carry the min sums too (tmn[TM], the per-16 activation sums): at TP 16 103 spilled
//  86 scratch messages with -DACT32 and 46 without, at 256 registers (the laptop's driver 32.0.101.9175; a Q4_K / Q5_K
//  prompt chunk, 2026-12-07), and 102 -DACT32 at TP 8 89. TP 8 / 4 spill nothing. Each token's sums keep their terms
//  and order, so the results are the same bit for bit. -DW8M_TP_KEEP (the host, on the kinds with 64-byte registers,
//  where they never spilled): the former TP below)
// (MOE_TILES, the two-pass down's expert tile, TP 2: at TP 4 103 / 102 spilled 132 / 115 scratch messages on mtl-h and
//  128 / 97 on arl-h at 256 registers, TP 2 none (ocloc 26.40, 2026-12-09); the same sums, bit for bit)
#if defined(MOE_TILES)
#define TP 2
#elif SC32
#define TP 8
#elif defined(ACT32)
#define TP 4
#else
#define TP 8
#endif
#elif defined(W8)
#define TP (SC32 && TM >= 16 ? 16 : 8)  // 27B prompt GEMM, IQ3: TP 16 +3-7 % vs one token at a time; 8 for 4 scales (16 spills)
#else
#define TP 1  // native types: Q8_0 is already scheduled well, the K types spill with TP > 1
#endif
#endif

#if QTYPE == Q4_K || QTYPE == Q5_K
#define DOT(a, w) dot_4x8packed_su_int((a), (w))
#else
#define DOT(a, w) dot_4x8packed_ss_int((a), (w))
#endif

#ifdef XMX
#if TP != 8
#error "XMX: 8 tokens per step (the DPAS tile's rows)"
#endif
// A: 8 token rows x 32 int8 (lane l holds values 2l, 2l + 1 of each row); B: 32 x 16 (lane n = column n = weight row
// n, its 32 values as 8 words of 4); C: int32, component r = token r, lane = column
#if QTYPE == Q4_K || QTYPE == Q5_K
#define XMAD(a, b) intel_sub_group_i8_u8_matrix_mad_k32((a), (b), (int8)(0))
#else
#define XMAD(a, b) intel_sub_group_i8_i8_matrix_mad_k32((a), as_int8(b), (int8)(0))
#endif
#define XMADA(a, b, c) intel_sub_group_i8_i8_matrix_mad_k32((a), as_int8(b), (c))
#define XUNPACK(v, c) { c[0] = v.s0; c[1] = v.s1; c[2] = v.s2; c[3] = v.s3; c[4] = v.s4; c[5] = v.s5; c[6] = v.s6; c[7] = v.s7; }
#endif

// W8: int32 sum x weight scale (int8), activation sum (|b| <= 2048) x min (0..255) as 32x16 and 16x16-bit
// multiplies: one instruction each, where the 32x32-bit multiply is emulated (mul + mach). Same products.
// The native types keep the plain multiply (their compiled schedule depends on it; not measured yet).
#if defined(W8)
#define MULS(x, sc) ((x) * (short)(sc))
#define MULMIN(b, mn) ((short)(b) * (short)(mn))
#else
#define MULS(x, sc) ((sc) * (x))
#define MULMIN(b, mn) ((mn) * (b))
#endif

#define SBYTE(u, k) ((int)(char)(((u) >> (8 * (k))) & 0xFF))
#define UBYTE(u, k) ((int)(((u) >> (8 * (k))) & 0xFF))

// Per-byte (q - 32) for 6-bit unsigned values packed in a uint, without cross-byte borrows.
inline uint sub32_bytes(uint q) { return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u; }

// (MOE_TILES: one tile slot per lane, the tokens broadcast from it, and no m0 for the min terms)
// (-DMOE_SITU with MOE_TILES, Inkling 2, I1.7 step 3: the fused up pass takes situ instead of SwiGLU, after the
//  expert's gate-up scale esc_gu[e] on both the stored gate and the up output: kernels/decode_moe.cl says the same for
//  moe_rg and moe_gateup_q. -DSITU_B / -DSITU_LB as float literals; the table the last argument)
#if defined(MOE_SITU) && defined(MOE_TILES)
#if !defined(SITU_B) || !defined(SITU_LB)
#error "MOE_SITU needs -DSITU_B and -DSITU_LB"
#endif
#define GEMM_SITU_ARG , __global const float* esc_gu
inline float gemm_situ(float g, float u) {
  const float a = SITU_B * tanh(g / SITU_B) * (1.0f / (1.0f + exp(-g)));
  return a * (SITU_LB > 0.0f ? SITU_LB * tanh(u / SITU_LB) : u);
}
#else
#define GEMM_SITU_ARG
#endif
// (MOE_TILES with mins, 102 / 103, 2026-12-09: a two-pass model's Q4_K / Q5_K down projection, the per-16 sums gathered
//  per lane by its slot as the scales are (moe_quant -DMSUM); DP4a only, no XMX check covers that tile)
#if defined(MOE_TILES) && (TM != 16 || !defined(ACT32))
#error "MOE_TILES needs TM 16 and -DACT32"
#endif
#if defined(MOE_TILES) && HAS_MIN && defined(XMX)
#error "MOE_TILES with mins: DP4a only"
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef MOE_TILES
__kernel void gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                   __global const char* restrict aq, __global const float* restrict asc,
                   __global const ushort* restrict absum, __global float* restrict C,
                   int M, int N, int K, int ldc, int accumulate, __global const int* restrict tiles,
                   __global const int* restrict tstart, int e0, int e1, __global const int* restrict rowmap,
                   int use_map, __global const float* restrict rowscale, int use_scale GEMM_SITU_ARG) {
  const int nsb = K / 256, s_begin = 0, s_end = nsb, lane = get_sub_group_local_id();
  // (a work-group may hold several sub-groups: along x the next column groups of the same tile (its activation rows
  //  shared through L1), along y the next tiles (mostly the same expert's: its weight columns shared). Each output is
  //  computed as with one sub-group per work-group, bit for bit)
  const int gc = get_global_id(0) / SG, t_end = tstart[e1];
  for (int t = tstart[e0] + get_global_id(1); t < t_end; t += get_global_size(1)) {
  const int e = tiles[1 + 3 * t], r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
  const int g = (e - e0) * (N / SG) + gc;  // column group in the stacked decoded experts
  const int rl = r0 + min(lane, nr - 1);   // this lane's slot (rows past the tile repeat its last slot)
  const int tokl = use_map ? rowmap[rl] : rl;
#else
__kernel void gemm(__global const uint* restrict wq, __global const uint* restrict wh,
                   __global const char* restrict aq, __global const float* restrict asc,
                   __global const ushort* restrict absum, __global float* restrict C,
                   int M, int N, int K, int ldc, int c_off, int accumulate, int rgroup, int s_begin, int s_end) {
  // Work-group w covers CG*16 columns x (WGY * TM) tokens: its sub-groups share weight columns (along y) and
  // activation rows (along x) through L1. Groups of `rgroup` token rows are swept together column block by
  // column block, so a weight slice is reused by rgroup rows while it is still in L3.
  // grid (N * rows, WGY), local (16 * CG, WGY), rows = M / (TM * WGY); N/16 must be a multiple of CG.
  const int NC = N / (SG * CG), rows = M / (TM * (int)get_local_size(1));
  const int w = get_group_id(0), grp = w / (rgroup * NC), rem = w % (rgroup * NC);
  const int rin = min(rgroup, rows - grp * rgroup);
  const int g = (rem / rin) * CG + (int)get_local_id(0) / SG, row = grp * rgroup + rem % rin;
  const int m0 = (row * (int)get_local_size(1) + (int)get_local_id(1)) * TM;
  const int nsb = K / 256;
#endif

#ifdef KREP
  // (two int8 passes over the same weights in one launch, hc_up (zero/engine_flashnext.h hc_up_one): superblocks
  //  [0, KREP) of the activation rows hold the values, [KREP, 2 KREP) their rounding residual, both against the
  //  weights' KREP superblocks; the two sums are kept apart and added at the end as the second pass's accumulate
  //  (v += C) added them: the same bits, C written once)
  const int nsbw = KREP;
  float res1[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) res1[m] = 0.0f;
#else
  const int nsbw = nsb;
#endif
  __global const uint* wqp = wq + (size_t)g * nsbw * (4 * DPJ * SG);
  __global const uint* whp = wh + (size_t)g * nsbw * (HDR * SG);
#ifndef MOE_TILES
  __global const char* ap = aq + (size_t)m0 * K;
#endif

  float res[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) res[m] = 0.0f;
#if defined(H8R) && defined(XMX)
  int8 xacc[TM / 8];
#pragma unroll
  for (int v = 0; v < TM / 8; ++v) xacc[v] = (int8)(0);
#elif defined(H8R)
  int isum[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) isum[m] = 0;
#endif

  // superblocks [s_begin, s_end) of K (split-K: later splits accumulate into C)
  for (int s = s_begin; s < s_end; ++s) {
#ifdef KREP
    if (s == KREP) {
#pragma unroll
      for (int m = 0; m < TM; ++m) {
        res1[m] = res[m];
        res[m] = 0.0f;
      }
    }
    const int sw = s < KREP ? s : s - KREP;  // (the weights' superblock)
#else
    const int sw = s;
#endif
    __global const uint* hp = whp + sw * HDR * SG;
    // ---- per-superblock weight header
#if defined(H8R)
    // (none: one scale per column, read after the loop)
#elif defined(H8)
    const float d = as_float(intel_sub_group_block_read(hp));
#elif defined(W8)
    const uint2 hd = intel_sub_group_block_read2(hp);
    const float d = as_float(hd.s0), dmin = as_float(hd.s1);
    const uint4 hs4 = intel_sub_group_block_read4(hp + 2 * SG);
    const uint hsc[4] = {hs4.s0, hs4.s1, hs4.s2, hs4.s3};
#if HAS_MIN
    const uint4 hm4 = intel_sub_group_block_read4(hp + 6 * SG);
    const uint hmn[4] = {hm4.s0, hm4.s1, hm4.s2, hm4.s3};
#endif
#elif QTYPE == Q4_K || QTYPE == Q5_K
    const uint4 h = intel_sub_group_block_read4(hp);
    const uint2 h2 = intel_sub_group_block_read2(hp + 4 * SG);
    const float d = as_float(h.s0), dmin = as_float(h.s1);
#elif QTYPE == Q6_K
    const float d = as_float(intel_sub_group_block_read(hp));
    const uint4 h = intel_sub_group_block_read4(hp + SG);
    const uint hsc[4] = {h.s0, h.s1, h.s2, h.s3};
#elif QTYPE == Q8_16
    const uint8 ha = intel_sub_group_block_read8(hp), hb = intel_sub_group_block_read8(hp + 8 * SG);
    const float d16[16] = {as_float(ha.s0), as_float(ha.s1), as_float(ha.s2), as_float(ha.s3),
                           as_float(ha.s4), as_float(ha.s5), as_float(ha.s6), as_float(ha.s7),
                           as_float(hb.s0), as_float(hb.s1), as_float(hb.s2), as_float(hb.s3),
                           as_float(hb.s4), as_float(hb.s5), as_float(hb.s6), as_float(hb.s7)};
#else
    const uint8 h = intel_sub_group_block_read8(hp);
    const float d8[8] = {as_float(h.s0), as_float(h.s1), as_float(h.s2), as_float(h.s3),
                         as_float(h.s4), as_float(h.s5), as_float(h.s6), as_float(h.s7)};
#endif

#if defined(ACT32) && !F32S
    // activation-scaled partial sums of this superblock; the weight scale d (and dmin) is applied once at the end
    float tq[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) tq[m] = 0.0f;
#if HAS_MIN
    float tmn[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) tmn[m] = 0.0f;
#endif
#endif
#if !defined(ACT32) && !defined(H8R)
#if QTYPE == Q8_0
    float isum[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) isum[m] = 0.0f;
#else
    int isum[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) isum[m] = 0;
#endif
#endif

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __global const uint* dp = wqp + (sw * 4 + j) * DPJ * SG;
      // ---- decode this 64-element chunk into 16 int8x4 words: lo = elements 0..31, hi = 32..63
      uint lo[8], hi[8];
#if defined(W8) || F32S
#ifdef DBG_NOWLOAD
      const uint8 r0 = (uint8)(s * 7 + j) ^ (uint8)(get_sub_group_local_id()), r1 = r0 * 3u;
#else
      const uint8 r0 = intel_sub_group_block_read8(dp), r1 = intel_sub_group_block_read8(dp + 8 * SG);
#endif
#if defined(WPF) && defined(XMX) && !defined(KREP)  // (KREP: the weights' superblocks are not s)
      // (ARC_GEMM_WPF=n, zero/xe2/engine_xe2.h: the weights n 64-value chunks ahead into the cache, within this column
      //  group's own superblocks [.., s_end); the loads above unchanged, so the results too)
      if (s * 4 + j + WPF < s_end * 4) {
        intel_sub_group_block_prefetch_ui8(dp + WPF * DPJ * SG);
        intel_sub_group_block_prefetch_ui8(dp + WPF * DPJ * SG + 8 * SG);
      }
#endif
      lo[0] = r0.s0; lo[1] = r0.s1; lo[2] = r0.s2; lo[3] = r0.s3; lo[4] = r0.s4; lo[5] = r0.s5; lo[6] = r0.s6; lo[7] = r0.s7;
      hi[0] = r1.s0; hi[1] = r1.s1; hi[2] = r1.s2; hi[3] = r1.s3; hi[4] = r1.s4; hi[5] = r1.s5; hi[6] = r1.s6; hi[7] = r1.s7;
#else
      const uint8 raw = intel_sub_group_block_read8(dp);
      const uint r[8] = {raw.s0, raw.s1, raw.s2, raw.s3, raw.s4, raw.s5, raw.s6, raw.s7};
#if QTYPE == Q5_K
      const uint2 hb = intel_sub_group_block_read2(dp + 8 * SG);
#elif QTYPE == Q6_K
      const uint4 hb4 = intel_sub_group_block_read4(dp + 8 * SG);
      const uint hb[4] = {hb4.s0, hb4.s1, hb4.s2, hb4.s3};
#endif
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        lo[w] = r[w] & 0x0F0F0F0Fu;
        hi[w] = (r[w] >> 4) & 0x0F0F0F0Fu;
#if QTYPE == Q5_K
        lo[w] |= ((hb.s0 >> w) & 0x01010101u) << 4;
        hi[w] |= ((hb.s1 >> w) & 0x01010101u) << 4;
#elif QTYPE == Q6_K
        lo[w] = sub32_bytes(lo[w] | (((hb[w >> 2] >> (2 * (w & 3))) & 0x03030303u) << 4));
        hi[w] = sub32_bytes(hi[w] | (((hb[2 + (w >> 2)] >> (2 * (w & 3))) & 0x03030303u) << 4));
#endif
      }
#endif

      // ---- integer weight scales for the 16-blocks 4j..4j+3 (or the 32-blocks 2j, 2j+1)
#if QTYPE == Q4_K || QTYPE == Q5_K
      const uint scw = (j < 2) ? h.s2 : h.s3;
      const int sc0 = UBYTE(scw, 2 * (j & 1)), sc2 = UBYTE(scw, 2 * (j & 1) + 1);
      const uint mnw = (j < 2) ? h2.s0 : h2.s1;
      const int mn0 = UBYTE(mnw, 2 * (j & 1)), mn2 = UBYTE(mnw, 2 * (j & 1) + 1);
      const int mn1 = mn0, mn3 = mn2;
#elif QTYPE == Q8_0
      const float dlo = d8[2 * j], dhi = d8[2 * j + 1];
#elif QTYPE == Q8_16
      const float dq0 = d16[4 * j], dq1 = d16[4 * j + 1], dq2 = d16[4 * j + 2], dq3 = d16[4 * j + 3];
#elif defined(H8)
      // (no scales inside a superblock)
#else
      const int sc0 = SBYTE(hsc[j], 0), sc1 = SBYTE(hsc[j], 1), sc2 = SBYTE(hsc[j], 2), sc3 = SBYTE(hsc[j], 3);
#if HAS_MIN
      const int mn0 = UBYTE(hmn[j], 0), mn1 = UBYTE(hmn[j], 1), mn2 = UBYTE(hmn[j], 2), mn3 = UBYTE(hmn[j], 3);
#endif
#endif

#ifdef ACT32
      // per-32 activation scales (lane = token) and, for min types, per-16 activation sums
      float avl[TMV], avh[TMV];
#pragma unroll
      for (int v = 0; v < TMV; ++v) {
#ifdef MOE_TILES
        avl[v] = asc[((size_t)s * 8 + 2 * j) * M + tokl];
        avh[v] = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl];
#else
        avl[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j) * M + m0 + 16 * v)));
        avh[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + ((size_t)s * 8 + 2 * j + 1) * M + m0 + 16 * v)));
#endif
      }
#if HAS_MIN
      // per-16 activation sums as int (shuffling 16-bit values is emulated and slow)
      int b0[TMV], b1[TMV], b2[TMV], b3[TMV];
#pragma unroll
      for (int v = 0; v < TMV; ++v) {
#ifdef MOE_TILES  // (moe_quant -DMSUM's [K / 64][M][4]: the lane's slot's four sums in one 8-byte read)
        const ushort4 q4 = vload4(0, absum + (((size_t)s * 4 + j) * M + tokl) * 4);
        b0[v] = (short)q4.s0;
        b1[v] = (short)q4.s1;
        b2[v] = (short)q4.s2;
        b3[v] = (short)q4.s3;
#else
        b0[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 0) * M + m0 + 16 * v);
        b1[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 1) * M + m0 + 16 * v);
        b2[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 2) * M + m0 + 16 * v);
        b3[v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + 4 * j + 3) * M + m0 + 16 * v);
#endif
      }
#endif
#endif

      // TP tokens at a time: their activation words are loaded first, then their dot products run side by side
      // (2 or 4 * TP independent DP4a chains). Written out explicitly because for some kernels the compiler keeps
      // this source order, and one token at a time leaves 2 chains and 1-3 loads in flight (3x slower).
#pragma unroll
      for (int mg = 0; mg < TM; mg += TP) {
#ifdef XMX
#if defined(H8R)
      // (the sums stay in the DPAS accumulators)
#elif SC32
      int c0[TP], c1[TP];
#else
      int c0[TP], c1[TP], c2[TP], c3[TP];
#endif
      {
#if defined(X2D) && (!defined(MOE_TILES) || defined(MOE_X2D))
        // (QUEUE 31.8: the 8 rows x 64 bytes in one 2D block load, two 32-byte blocks: d[0..7] the rows' bytes 0..31,
        //  d[8..15] bytes 32..63, each lane the 2 bytes at 2 * lane, as the DPAS A operand takes them. The surface is
        //  aq itself: K bytes wide and its pitch, M rows; X2D_PF also asks for the next 64 bytes of those rows)
        // (gyro-s5, -DMOE_X2D: an expert tile whose slot rows are contiguous in aq (the down projection's mhq_, use_map
        //  0) loads them so too, rows r0 + mg ..: the same bytes as the 16 one-row reads below; rows past the tile's nr
        //  are the next slots' (or zeros past M), whose sums are not stored. -DMOE_X2D_ABL: timing only, WRONG results:
        //  gate / up's token rows read as if contiguous, to measure what gathering them first would gain)
#ifdef MOE_TILES
        const int tr0 = tiles[2 + 3 * t];  // (the tile's first slot: r0 is the weight words' name here)
#ifdef MOE_X2D_ABL
        const int x2r = tr0 % max(1, M - TM) + mg;
#else
        const int x2r = tr0 + mg;
#endif
#else
        const int x2r = m0 + mg;
#endif
        ushort d[16];
        intel_sub_group_2d_block_read_8b_8r32x2c(aq, K, M, K, (int2)(s * 256 + j * 64, x2r), d);
#ifdef X2D_PF
        intel_sub_group_2d_block_prefetch_8b_8r32x2c(aq, K, M, K, (int2)(s * 256 + j * 64 + 64, x2r));
#endif
        const short8 al = as_short8((ushort8)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
        const short8 ah = as_short8((ushort8)(d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]));
#else
        short ta[8], tb[8];  // this chunk's values 0..31 and 32..63 of the 8 tokens' rows
#pragma unroll
        for (int p = 0; p < 8; ++p) {
#if defined(MOE_TILES)
          __global const char* rp = aq + (size_t)BCAST(tokl, mg + p) * K + s * 256 + j * 64;
#else
          __global const char* rp = ap + (size_t)(mg + p) * K + s * 256 + j * 64;
#endif
          ta[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
          tb[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
        }
        const short8 al = (short8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
        const short8 ah = (short8)(tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]);
#endif
#if defined(H8R)
        xacc[mg / 8] = XMADA(ah, ((uint8)(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7])),
                             XMADA(al, ((uint8)(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])), xacc[mg / 8]));
#elif SC32
        const int8 r0 = XMAD(al, ((uint8)(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7])));
        const int8 r1 = XMAD(ah, ((uint8)(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7])));
        XUNPACK(r0, c0)
        XUNPACK(r1, c1)
#else
        // (per-16 scales: each half of a 32-block alone, the other half's weights zero)
        const int8 r0 = XMAD(al, ((uint8)(lo[0], lo[1], lo[2], lo[3], 0u, 0u, 0u, 0u)));
        const int8 r1 = XMAD(al, ((uint8)(0u, 0u, 0u, 0u, lo[4], lo[5], lo[6], lo[7])));
        const int8 r2 = XMAD(ah, ((uint8)(hi[0], hi[1], hi[2], hi[3], 0u, 0u, 0u, 0u)));
        const int8 r3 = XMAD(ah, ((uint8)(0u, 0u, 0u, 0u, hi[4], hi[5], hi[6], hi[7])));
        XUNPACK(r0, c0)
        XUNPACK(r1, c1)
        XUNPACK(r2, c2)
        XUNPACK(r3, c3)
#endif
      }
#else
      uint aw[TP];
#pragma unroll
      for (int p = 0; p < TP; ++p) {
        const int m = mg + p;
#ifdef DBG_NOALOAD
        aw[p] = (uint)(m * 0x01010101 + s + j) ^ get_sub_group_local_id();
#elif defined(MOE_TILES)
        aw[p] = intel_sub_group_block_read((__global const uint*)(aq + (size_t)BCAST(tokl, m) * K + s * 256 + j * 64));
#else
        aw[p] = intel_sub_group_block_read((__global const uint*)(ap + (size_t)m * K + s * 256 + j * 64));
#endif
      }
#if SC32
      int c0[TP], c1[TP];
#pragma unroll
      for (int p = 0; p < TP; ++p) c0[p] = c1[p] = 0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
#pragma unroll
        for (int p = 0; p < TP; ++p) {
          c0[p] += DOT(BCASTA(aw[p], w), lo[w]);
          c1[p] += DOT(BCASTA(aw[p], w + 8), hi[w]);
        }
#else
      int c0[TP], c1[TP], c2[TP], c3[TP];
#pragma unroll
      for (int p = 0; p < TP; ++p) c0[p] = c1[p] = c2[p] = c3[p] = 0;
#pragma unroll
      for (int w = 0; w < 4; ++w)
#pragma unroll
        for (int p = 0; p < TP; ++p) {
          c0[p] += DOT(BCAST(aw[p], w), lo[w]);
          c1[p] += DOT(BCAST(aw[p], w + 4), lo[w + 4]);
          c2[p] += DOT(BCAST(aw[p], w + 8), hi[w]);
          c3[p] += DOT(BCAST(aw[p], w + 12), hi[w + 4]);
        }
#endif
#endif  // XMX
#if !(defined(H8R) && defined(XMX))
#pragma unroll
      for (int p = 0; p < TP; ++p) {
        const int m = mg + p;
#if SC32
        const int acc0 = c0[p], acc1 = c1[p];
#if QTYPE == Q8_0
#ifdef ACT32
        res[m] = fma(BCAST(avl[m / 16], m % 16) * dlo, (float)acc0, fma(BCAST(avh[m / 16], m % 16) * dhi, (float)acc1, res[m]));
#else
        isum[m] = fma(dlo, (float)acc0, fma(dhi, (float)acc1, isum[m]));
#endif
#elif defined(H8)
        const int plo = acc0, phi = acc1;
#else
        const int plo = MULS(acc0, sc0), phi = MULS(acc1, sc2);
#endif
#elif QTYPE == Q8_16
        // (each 16-value sum exact in int32, times its own weight scale and the 32-block's activation scale)
        const float al = BCAST(avl[m / 16], m % 16), ah = BCAST(avh[m / 16], m % 16);
        res[m] = fma(al * dq0, (float)c0[p], fma(al * dq1, (float)c1[p],
                 fma(ah * dq2, (float)c2[p], fma(ah * dq3, (float)c3[p], res[m]))));
#else
        const int acc0 = c0[p], acc1 = c1[p], acc2 = c2[p], acc3 = c3[p];
        const int plo = MULS(acc0, sc0) + MULS(acc1, sc1), phi = MULS(acc2, sc2) + MULS(acc3, sc3);
#endif
#if !F32S
#if defined(DBG_NOPOST)
        tq[m] += as_float(plo + phi);
#elif defined(ACT32)
        tq[m] = fma(BCAST(avl[m / 16], m % 16), (float)plo, fma(BCAST(avh[m / 16], m % 16), (float)phi, tq[m]));
#if HAS_MIN
        const int mlo = MULMIN(BCAST(b0[m / 16], m % 16), mn0) + MULMIN(BCAST(b1[m / 16], m % 16), mn1);
        const int mhi = MULMIN(BCAST(b2[m / 16], m % 16), mn2) + MULMIN(BCAST(b3[m / 16], m % 16), mn3);
        tmn[m] = fma(BCAST(avl[m / 16], m % 16), (float)mlo, fma(BCAST(avh[m / 16], m % 16), (float)mhi, tmn[m]));
#endif
#else
        isum[m] += plo + phi;
#endif
#endif
      }
#endif  // !(H8R && XMX)
      }
    }

#if defined(ACT32) && !F32S
#pragma unroll
    for (int m = 0; m < TM; ++m) {
#if HAS_MIN
      res[m] = fma(d, tq[m], fma(-dmin, tmn[m], res[m]));
#else
      res[m] = fma(d, tq[m], res[m]);
#endif
    }
#endif
#if !defined(ACT32) && !defined(H8R)
    // ---- superblock epilogue: activation scale (and the min term)
    float av[TMV];
#pragma unroll
    for (int v = 0; v < TMV; ++v) av[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + (size_t)s * M + m0 + 16 * v)));
#if HAS_MIN
    int bs[16][TMV];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
      for (int v = 0; v < TMV; ++v) bs[b][v] = (short)intel_sub_group_block_read_us(absum + ((size_t)s * 16 + b) * M + m0 + 16 * v);
    int mnv[16];
#if QTYPE == Q4_K || QTYPE == Q5_K
#pragma unroll
    for (int b = 0; b < 16; ++b) mnv[b] = UBYTE((b < 8) ? h2.s0 : h2.s1, (b / 2) & 3);
#else
#pragma unroll
    for (int b = 0; b < 16; ++b) mnv[b] = UBYTE(hmn[b / 4], b & 3);
#endif
#endif
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const float a_s = BCAST(av[m / 16], m % 16);
#if QTYPE == Q8_0
      res[m] = fma(a_s, isum[m], res[m]);
#else
      res[m] = fma(a_s * d, (float)isum[m], res[m]);
#if HAS_MIN
      int msum = 0;
#pragma unroll
      for (int b = 0; b < 16; ++b) msum += mnv[b] * BCAST(bs[b][m / 16], m % 16);
      res[m] = fma(-a_s * dmin, (float)msum, res[m]);
#endif
#endif
    }
#endif
  }
#ifdef KREP
#pragma unroll
  for (int m = 0; m < TM; ++m) res[m] += res1[m];  // (the residual's sum + the values' sum, as accumulate == 1 did)
#endif

#ifdef H8R
  // ---- the one epilogue: the column's scale x each token's
  const float dcol = as_float(intel_sub_group_block_read(wh + (size_t)g * SG));
  float av[TMV];
#pragma unroll
  for (int v = 0; v < TMV; ++v)
    av[v] = as_float(intel_sub_group_block_read((__global const uint*)(asc + m0 + 16 * v)));
#ifdef XMX
  int isum[TM];
#pragma unroll
  for (int v = 0; v < TM / 8; ++v) {
    const int8 x = xacc[v];
    isum[8 * v + 0] = x.s0; isum[8 * v + 1] = x.s1; isum[8 * v + 2] = x.s2; isum[8 * v + 3] = x.s3;
    isum[8 * v + 4] = x.s4; isum[8 * v + 5] = x.s5; isum[8 * v + 6] = x.s6; isum[8 * v + 7] = x.s7;
  }
#endif
#pragma unroll
  for (int m = 0; m < TM; ++m) res[m] = BCAST(av[m / 16], m % 16) * dcol * (float)isum[m];
#endif

#ifdef MOE_TILES
  const float rsc = use_scale ? rowscale[rl] : 1.0f;
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    if (m >= nr) break;
    __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * ldc + gc * SG);
    float v = res[m] * BCAST(rsc, m);
#else
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    __global uint* cp = (__global uint*)(C + c_off + (size_t)(m0 + m) * ldc + g * SG);
    float v = res[m];
#endif
    if (accumulate == 1) {
      v += as_float(intel_sub_group_block_read(cp));
    } else if (accumulate == 2) {  // fused SwiGLU: C holds the gate projection, v the up projection
      const float gate = as_float(intel_sub_group_block_read(cp));  // (not g: the column group's index above)
#if defined(MOE_SITU) && defined(MOE_TILES)  // (Inkling 2: the gate-up scale on both, then situ)
      const float es = esc_gu[e];
      v = gemm_situ(gate * es, v * es);
#else
      v *= gate / (1.0f + exp(-gate));
#endif
    }
    intel_sub_group_block_write(cp, as_uint(v));
  }
#ifdef MOE_TILES
  }
#endif
}

#if defined(MOE_XS) && defined(XMX) && defined(ACT32) && QTYPE == 101
// (gyro-s5, ARC_MOE_XS) The experts' gate / up with the IQ4_XS experts decoded inside the GEMM. A work-group owns one
// expert and XS_CG 16-column groups (XS_CG x 16 weight rows); superblock by superblock it decodes them from the expert
// cache's record into local memory as decode_w8_sl writes the W8 form (the int8 words of each 32-block, its scale
// ls - 32, the superblock's d), and its sub-groups add that superblock to their tiles of the expert's slots, as gemm
// -DMOE_TILES -DQTYPE=101 -DXMX -DACT32 does from the W8 copy in global memory: each tile's activation rows loaded once
// for all XS_CG column groups. No decode_w8 launch, no W8 round trip; each weight row decoded once a chunk. The same
// int8 values, scales and sums in the same order, column by column: bit for bit. Local memory in two buffers: superblock
// s used from one while s + 1 is decoded into the other (its raw bytes loaded before s's products), one barrier a
// superblock. A sub-group keeps XS_TPS tiles' sums; an expert with more tiles than XS_WY x XS_TPS takes more passes.
// grid (N / XS_CG, NE * XS_WY), local (16, XS_WY); K = 256 * XS_NSB. xaddr / xoff: the expert cache's table and this
// part's offset in a record (decode.cl XROW); tabs: the engine's tables, IQ4_XS's 16 values at decode.cl's TAB_KVAL.
// -DMOE_XT: the activations gathered and tiled by moe.cl moe_gather_t (use_map 0, M its slot count), two block reads
// per 8 rows. -DMOE_XA2D: rows gathered by moe_gather_a, one 2D block load per 8 rows; only with XS_TPS 1 (with 2 the
// compiler wrote the 2D header's x only in the second tile's code: the first tile read the wrong superblock)
// -DXS_Q4K (ARC_MOE_XSD): the down projection's Q4_K experts, requantized to int8 as decode.cl decode_w8_sb does for
// QT Q4_K (one float D a superblock from its 8 scales and mins, an int8 scale a 32-block, each value rounded): each unit
// (a row's 32-block) loads the superblock's 16-byte header and its block's 32 quant bytes and repeats those steps, so
// the same int8 words, scales and D reach local memory. rowscale / use_scale: the routing weights the down's rows take.
// -DXS_Q4KX (ARC_MOE_XSD=3): the Q4_K values themselves (0..15, no requantization) on the int8 DPAS, each 32-block's
// d sc and dmin m as floats in local memory, and its activation sums from one more DPAS against ones: each block adds
// a (d sc sum(a q) - dmin m sum(a)) to the sums. The file's weights exactly, not bit for bit with the paths above
#ifdef XS_Q4KX
#define XS_Q4K
#endif
#ifndef XS_WY
#define XS_WY 8
#endif
#ifndef XS_TPS
#define XS_TPS 2
#endif
#ifndef XS_CG
#define XS_CG 1
#endif
#ifdef XS_Q4K
#define XS_BB 144         // (a Q4_K superblock: d, dmin, scales[12], qs[128])
#else
#define XS_BB 136         // (an IQ4_XS superblock: d, scales_h, scales_l[4], qs[128]; 136 is already 8-aligned)
#endif
#define XS_TAB_KVAL 8480  // (decode.cl TAB_KVAL)
#define XS_UNITS (SG * 8 * XS_CG)  // (32-blocks of a superblock: rows x blocks)
#define XS_U ((XS_UNITS + SG * XS_WY - 1) / (SG * XS_WY))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_xs(__global const ulong* restrict xaddr, int xoff, __global const uint* restrict tabs,
                     __global const char* restrict aq, __global const float* restrict asc, __global float* restrict C,
                     int M, int N, int ldc, int accumulate, __global const int* restrict tiles,
                     __global const int* restrict tstart, __global const int* restrict rowmap, int use_map,
                     __global const float* restrict rowscale, int use_scale
#ifdef XS_CHK  // (debug, ARC_MOE_XS_CHK=1: each global index against its buffer's size; a violation is recorded, not made)
                     , __global uint* chk, ulong lim_a, ulong lim_s, ulong lim_c, int lim_r
#endif
                     ) {
#ifdef XS_CHK
#define XS_CK(cond, bit, val) if (cond) { atomic_or(chk, 1u << (bit)); atomic_max(chk + 1 + (bit), (uint)(val)); }
#else
#define XS_CK(cond, bit, val)
#endif
  const int K = 256 * XS_NSB;
  const int e = get_group_id(1), gc0 = get_group_id(0) * XS_CG, lane = get_sub_group_local_id(), sgi = get_local_id(1);
  const int lid = sgi * SG + lane;
  const int t_begin = tstart[e], t_end = tstart[e + 1];
  if (t_begin >= t_end) return;  // (the same for the whole work-group: no barrier reached)
#ifdef XS_CHK
  if (xaddr[e] == 0ul) {  // (no record for a routed expert: recorded, the work-group leaves before any barrier)
    if (get_local_id(0) == 0 && get_local_id(1) == 0) { XS_CK(true, 7, (uint)e + 1u) }
    return;
  }
#endif
  __local uint kt[64];  // (the 16 values pre-shifted into bytes 0..3: decode.cl vb_tables)
  // (buffer bf, column group c: wl [bf][c][j][word 0..15][row], words 0..7 the 32-block 2j, 8..15 2j + 1; scl
  //  [bf][c][block][row] = ls - 32; dl [bf][c][row] = d)
  __local uint wl[2 * XS_CG * 64 * SG];
  __local int scl[2 * XS_CG * 8 * SG];
  __local float dl[2 * XS_CG * SG];
#ifdef XS_Q4KX
  // ([bf][c][pair j][4][row]: d sc of blocks 2j, 2j + 1, then dmin m of both; one 4-word block read a pair)
  __local float sdm[2 * XS_CG * 4 * 4 * SG];
#endif
#ifndef XS_Q4K
  if (lid < 64) {
    const int tt = lid / 16, v = lid % 16;
    kt[lid] = ((tabs[XS_TAB_KVAL + v / 4] >> (8 * (v % 4))) & 0xFFu) << (8 * tt);
  }
#endif
  // (a work-item's units: u = lid + a x the work-group's size; row u % 16, block (u / 16) % 8, column group u / 128. A
  //  whole sub-group takes one block of 16 rows, so its local writes are block writes)
#ifdef XS_Q4K
  uint rq[XS_U][8], rh[XS_U][4];
#define XS_LOAD(sb)                                                                                                    \
  _Pragma("unroll") for (int a = 0; a < XS_U; ++a) {                                                                   \
    const int u = lid + a * SG * XS_WY;                                                                                \
    if (u < XS_UNITS) {                                                                                                \
      const int r = u % SG, ib = (u / SG) % 8, c = u / (SG * 8);                                                       \
      __global const uint* p =                                                                                         \
          (__global const uint*)((__global const uchar*)xaddr[e] + xoff +                                              \
                                 ((size_t)((gc0 + c) * SG + r) * XS_NSB + (sb)) * XS_BB);                              \
      const uint4 h4 = vload4(0, p), q0 = vload4(0, p + 4 + 8 * (ib / 2)), q1 = vload4(1, p + 4 + 8 * (ib / 2));        \
      rh[a][0] = h4.s0; rh[a][1] = h4.s1; rh[a][2] = h4.s2; rh[a][3] = h4.s3;                                          \
      rq[a][0] = q0.s0; rq[a][1] = q0.s1; rq[a][2] = q0.s2; rq[a][3] = q0.s3;                                          \
      rq[a][4] = q1.s0; rq[a][5] = q1.s1; rq[a][6] = q1.s2; rq[a][7] = q1.s3;                                          \
    }                                                                                                                  \
  }
#ifdef XS_Q4KX
// (the exact values: the block's nibbles as int8 words, d sc and dmin m (get_scale_min_k4) as floats)
#define XS_DEC(bf)                                                                                                     \
  _Pragma("unroll") for (int a = 0; a < XS_U; ++a) {                                                                   \
    const int u = lid + a * SG * XS_WY;                                                                                \
    if (u < XS_UNITS) {                                                                                                \
      const int ib = (u / SG) % 8, c = u / (SG * 8), bc = (bf) * XS_CG + c;                                            \
      uint hd0 = rh[a][0] & 0xFFFFu, hm0 = rh[a][0] >> 16;                                                             \
      const float d = vload_half(0, (const __private half*)&hd0), dmin = vload_half(0, (const __private half*)&hm0);   \
      const uint mx4 = rh[a][3];                                                                                       \
      const uint bj = (rh[a][1] >> (8 * (ib & 3))) & 0xFF;                               /* scales[ib & 3] */         \
      const uint bj4 = (rh[a][2] >> (8 * (ib & 3))) & 0xFF;                              /* scales[(ib & 3) + 4] */   \
      const uint bj8 = (mx4 >> (8 * (ib & 3))) & 0xFF;                                   /* scales[(ib & 3) + 8] */   \
      const int sc = ib < 4 ? (int)(bj & 63) : (int)((bj8 & 0xF) | ((bj >> 6) << 4));                                  \
      const int mn = ib < 4 ? (int)(bj4 & 63) : (int)((bj8 >> 4) | ((bj4 >> 6) << 4));                                \
      __local uint* sq4 = (__local uint*)(sdm + ((bc * 4 + ib / 2) * 4 + ib % 2) * SG);                                 \
      intel_sub_group_block_write(sq4, as_uint(d * sc));                                                              \
      intel_sub_group_block_write(sq4 + 2 * SG, as_uint(dmin * mn));                                                  \
      __local uint* dst = wl + (bc * 64 + (ib / 2) * 16 + (ib % 2) * 8) * SG;                                          \
      const int sh = 4 * (ib % 2);                                                                                     \
      _Pragma("unroll") for (int k = 0; k < 8; ++k) intel_sub_group_block_write(dst + k * SG, (rq[a][k] >> sh) & 0x0F0F0F0Fu); \
    }                                                                                                                  \
  }
#else
// (decode_w8_sb's steps for QT Q4_K: d, dmin from the header's halves as f16(rd16()); get_scale_min_k4's scale and min
//  of each 32-block; am = max(|fm|, |fs 15 - fm|), D = their max / 127^2; this block's sq and step; each value
//  fs q - fm times 1 / step, rounded to even and clamped to +-127)
#define XS_DEC(bf)                                                                                                     \
  _Pragma("unroll") for (int a = 0; a < XS_U; ++a) {                                                                   \
    const int u = lid + a * SG * XS_WY;                                                                                \
    if (u < XS_UNITS) {                                                                                                \
      const int ib = (u / SG) % 8, c = u / (SG * 8), bc = (bf) * XS_CG + c;                                            \
      uint hd0 = rh[a][0] & 0xFFFFu, hm0 = rh[a][0] >> 16;                                                             \
      const float d = vload_half(0, (const __private half*)&hd0), dmin = vload_half(0, (const __private half*)&hm0);   \
      uchar sq8[12];                                                                                                   \
      _Pragma("unroll") for (int b = 0; b < 12; ++b) sq8[b] = (uchar)(rh[a][1 + b / 4] >> (8 * (b % 4)));              \
      float D = 0.0f, fsb = 0.0f, fmb = 0.0f, amb = 0.0f;                                                              \
      _Pragma("unroll") for (int jb = 0; jb < 8; ++jb) {                                                               \
        int sc, mn;                                                                                                    \
        if (jb < 4) {                                                                                                  \
          sc = sq8[jb] & 63;                                                                                           \
          mn = sq8[jb + 4] & 63;                                                                                       \
        } else {                                                                                                       \
          sc = (sq8[jb + 4] & 0xF) | ((sq8[jb - 4] >> 6) << 4);                                                        \
          mn = (sq8[jb + 4] >> 4) | ((sq8[jb] >> 6) << 4);                                                             \
        }                                                                                                              \
        const float fs = d * sc, fm = dmin * mn;                                                                       \
        const float am = fmax(fabs(fm), fabs(fs * 15.0f - fm));                                                        \
        D = fmax(D, am);                                                                                               \
        if (jb == ib) fsb = fs, fmb = fm, amb = am;                                                                    \
      }                                                                                                                \
      D /= 127.0f * 127.0f;                                                                                            \
      const int sq = D > 0.0f ? clamp((int)ceil(amb / (127.0f * D) - 1e-4f), 1, 127) : 1;                             \
      const float step = D * sq;                                                                                       \
      const float inv = step > 0.0f ? 1.0f / step : 0.0f;                                                              \
      intel_sub_group_block_write((__local uint*)(scl + (bc * 8 + ib) * SG), (uint)sq);                               \
      if (ib == 0) intel_sub_group_block_write((__local uint*)(dl + bc * SG), as_uint(D));                             \
      __local uint* dst = wl + (bc * 64 + (ib / 2) * 16 + (ib % 2) * 8) * SG;                                          \
      const int sh = 4 * (ib % 2);                                                                                     \
      _Pragma("unroll") for (int k = 0; k < 8; ++k) {                                                                  \
        const uint wv = (rq[a][k] >> sh) & 0x0F0F0F0Fu;                                                                \
        uint o = 0;                                                                                                    \
        _Pragma("unroll") for (int b = 0; b < 4; ++b) {                                                                \
          const float v = fsb * (float)((wv >> (8 * b)) & 0xFF) - fmb;                                                 \
          o |= (uint)(clamp(convert_int_rte(v * inv), -127, 127) & 0xFF) << (8 * b);                                   \
        }                                                                                                              \
        intel_sub_group_block_write(dst + k * SG, o);                                                                  \
      }                                                                                                                \
    }                                                                                                                  \
  }
#endif  // XS_Q4KX
#else
  uint rq[XS_U][4];
  int rls[XS_U];
  float rd[XS_U];
#define XS_LOAD(sb)                                                                                                    \
  _Pragma("unroll") for (int a = 0; a < XS_U; ++a) {                                                                   \
    const int u = lid + a * SG * XS_WY;                                                                                \
    if (u < XS_UNITS) {                                                                                                \
      const int r = u % SG, ib = (u / SG) % 8, c = u / (SG * 8);                                                       \
      __global const uchar* p =                                                                                        \
          (__global const uchar*)xaddr[e] + xoff + ((size_t)((gc0 + c) * SG + r) * XS_NSB + (sb)) * XS_BB;              \
      const uint sh = (uint)p[2] | ((uint)p[3] << 8);                                                                  \
      rls[a] = (((p[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;                       \
      rd[a] = ib == 0 ? vload_half(0, (__global const half*)p) : 0.0f;                                                 \
      const uint4 w4 = vload4(0, (__global const uint*)(p + 8 + 16 * ib)); /* (8-byte aligned rows: vload4) */          \
      rq[a][0] = w4.s0; rq[a][1] = w4.s1; rq[a][2] = w4.s2; rq[a][3] = w4.s3;                                          \
    }                                                                                                                  \
  }
#define XS_DEC(bf)                                                                                                     \
  _Pragma("unroll") for (int a = 0; a < XS_U; ++a) {                                                                   \
    const int u = lid + a * SG * XS_WY;                                                                                \
    if (u < XS_UNITS) {                                                                                                \
      const int ib = (u / SG) % 8, c = u / (SG * 8), bc = (bf) * XS_CG + c;                                            \
      intel_sub_group_block_write((__local uint*)(scl + (bc * 8 + ib) * SG), (uint)rls[a]);                           \
      if (ib == 0) intel_sub_group_block_write((__local uint*)(dl + bc * SG), as_uint(rd[a]));                         \
      __local uint* dst = wl + (bc * 64 + (ib / 2) * 16 + (ib % 2) * 8) * SG;                                          \
      _Pragma("unroll") for (int k = 0; k < 4; ++k) {                                                                  \
        const uint b = rq[a][k];                                                                                       \
        intel_sub_group_block_write(dst + k * SG, kt[b & 0xF] | kt[16 + ((b >> 8) & 0xF)] |                           \
                                                      kt[32 + ((b >> 16) & 0xF)] | kt[48 + ((b >> 24) & 0xF)]);        \
        intel_sub_group_block_write(dst + (4 + k) * SG, kt[(b >> 4) & 0xF] | kt[16 + ((b >> 12) & 0xF)] |             \
                                                            kt[32 + ((b >> 20) & 0xF)] | kt[48 + ((b >> 28) & 0xF)]);  \
      }                                                                                                                \
    }                                                                                                                  \
  }
#endif
#ifdef XS_ONCE
  // (-DXS_ONCE, K of at most 2 superblocks (the down projection): both decoded once into the two buffers, then every
  //  tile of the expert runs against them with no barrier; before, each batch of XS_WY x XS_TPS tiles decoded them again
  //  behind two barriers a superblock)
#if XS_NSB > 2
#error "XS_ONCE: at most 2 superblocks"
#endif
  barrier(CLK_LOCAL_MEM_FENCE);  // (the tables written)
  XS_LOAD(0)
  XS_DEC(0)
#if XS_NSB > 1
  XS_LOAD(1)
  XS_DEC(1)
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  for (int tb0 = t_begin; tb0 < t_end; tb0 += XS_WY * XS_TPS) {
    float res[XS_TPS][XS_CG][16];
#pragma unroll
    for (int q = 0; q < XS_TPS; ++q)
#pragma unroll
      for (int c = 0; c < XS_CG; ++c)
#pragma unroll
        for (int m = 0; m < 16; ++m) res[q][c][m] = 0.0f;
#ifndef XS_ONCE
    barrier(CLK_LOCAL_MEM_FENCE);  // (the tables written; a previous batch of tiles done with both buffers)
    XS_LOAD(0)
    XS_DEC(0)
#endif
    for (int s = 0; s < XS_NSB; ++s) {
#ifndef XS_ONCE
      // (buffer s % 2 written by all; every sub-group done with buffer (s + 1) % 2's last use, superblock s - 1)
      barrier(CLK_LOCAL_MEM_FENCE);
      if (s + 1 < XS_NSB) { XS_LOAD(s + 1) }  // (in flight during this superblock's products)
#endif
      const int bf = s % 2;
#pragma unroll
      for (int q = 0; q < XS_TPS; ++q) {
        const int t = tb0 + q * XS_WY + sgi;
        if (t >= t_end) break;
        const int r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
#ifdef XS_CHK
        XS_CK(nr <= 0 || nr > 16, 0, (uint)nr + 1000u)
        XS_CK(r0 < 0 || r0 + nr > M, 1, (uint)r0)
        XS_CK(xaddr[e] == 0ul, 2, (uint)e + 1u)
        const int rl = clamp(r0 + min(lane, nr - 1), 0, M - 1);
#else
        const int rl = r0 + min(lane, nr - 1);
#endif
        const int tokl = use_map ? rowmap[rl] : rl;
        float tq[XS_CG][16];
#pragma unroll
        for (int c = 0; c < XS_CG; ++c)
#pragma unroll
          for (int m = 0; m < 16; ++m) tq[c][m] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#ifdef XS_CHK
          XS_CK(((size_t)s * 8 + 2 * j + 1) * M + tokl >= lim_s, 3, (uint)tokl)
#endif
          const float avl = asc[((size_t)s * 8 + 2 * j) * M + tokl], avh = asc[((size_t)s * 8 + 2 * j + 1) * M + tokl];
#pragma unroll
          for (int mg = 0; mg < 16; mg += 8) {
#ifdef MOE_XT
            __global const ushort* ab = (__global const ushort*)aq + (((size_t)(s * 4 + j) * 2) * M + r0 + mg) * 16;
            const short8 al = as_short8(intel_sub_group_block_read_us8(ab));
            const short8 ah = as_short8(intel_sub_group_block_read_us8(ab + (size_t)M * 16));
#elif defined(MOE_XA2D)
            // (-DMOE_XA2D, a check (ARC_MOE_XS=3): aq gathered into slot order by moe.cl moe_gather_a, the 8 rows' 64
            //  bytes in one 2D block load as gemm -DMOE_TILES -DMOE_X2D reads them)
            ushort dd[16];
            intel_sub_group_2d_block_read_8b_8r32x2c(aq, K, M, K, (int2)(s * 256 + j * 64, r0 + mg), dd);
            const short8 al = as_short8((ushort8)(dd[0], dd[1], dd[2], dd[3], dd[4], dd[5], dd[6], dd[7]));
            const short8 ah = as_short8((ushort8)(dd[8], dd[9], dd[10], dd[11], dd[12], dd[13], dd[14], dd[15]));
#else
            short ta[8], tb[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              __global const char* rp = aq + (size_t)BCAST(tokl, mg + p) * K + s * 256 + j * 64;
#ifdef XS_CHK
              XS_CK((size_t)BCAST(tokl, mg + p) * K + s * 256 + j * 64 + 64 > lim_a, 4, (uint)BCAST(tokl, mg + p))
#endif
              ta[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
              tb[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
            }
            const short8 al = (short8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
            const short8 ah = (short8)(tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]);
#endif
            // (the same activations against each column group's weights: block reads from local memory, lane l word k
            //  of row l, as the W8 copy's block reads gave it)
#ifdef XS_Q4KX
            // (each slot's activation sums over the two 32-blocks: DPAS against ones, every lane the same sums)
            const int8 so0 = XMAD(al, ((uint8)(0x01010101u))), so1 = XMAD(ah, ((uint8)(0x01010101u)));
            int sa0[8], sa1[8];
            XUNPACK(so0, sa0)
            XUNPACK(so1, sa1)
#endif
#pragma unroll
            for (int c = 0; c < XS_CG; ++c) {
              __local const uint* wb = wl + ((bf * XS_CG + c) * 64 + j * 16) * SG;
              const uint8 lo8 = intel_sub_group_block_read8(wb);
              const uint8 hi8 = intel_sub_group_block_read8(wb + 8 * SG);
              __local const int* sb8 = scl + (bf * XS_CG + c) * 8 * SG;
#ifdef XS_Q4KX
              __local const uint* sdp = (__local const uint*)(sdm + ((bf * XS_CG + c) * 4 + j) * 4 * SG);
              const uint4 sd4 = intel_sub_group_block_read4(sdp);  // (one read; four one-word reads timed the same)
              const float ds0 = as_float(sd4.s0), ds2 = as_float(sd4.s1), dm0 = as_float(sd4.s2), dm2 = as_float(sd4.s3);
#else
              const int sc0 = (int)intel_sub_group_block_read((__local const uint*)(sb8 + (2 * j) * SG));
              const int sc2 = (int)intel_sub_group_block_read((__local const uint*)(sb8 + (2 * j + 1) * SG));
#endif
              const int8 x0 = XMAD(al, lo8);
              const int8 x1 = XMAD(ah, hi8);
              int c0[8], c1[8];
              XUNPACK(x0, c0)
              XUNPACK(x1, c1)
#pragma unroll
              for (int p = 0; p < 8; ++p) {
                const int m = mg + p;
#ifdef XS_Q4KX
                res[q][c][m] = fma(BCAST(avl, m), fma(ds0, (float)c0[p], -dm0 * (float)sa0[p]),
                                   fma(BCAST(avh, m), fma(ds2, (float)c1[p], -dm2 * (float)sa1[p]), res[q][c][m]));
#else
                const int plo = MULS(c0[p], sc0), phi = MULS(c1[p], sc2);
                tq[c][m] = fma(BCAST(avl, m), (float)plo, fma(BCAST(avh, m), (float)phi, tq[c][m]));
#endif
              }
            }
          }
        }
#ifndef XS_Q4KX  // (the exact values' blocks went into res directly)
#pragma unroll
        for (int c = 0; c < XS_CG; ++c) {
          const float d = as_float(intel_sub_group_block_read((__local const uint*)(dl + (bf * XS_CG + c) * SG)));
#pragma unroll
          for (int m = 0; m < 16; ++m) res[q][c][m] = fma(d, tq[c][m], res[q][c][m]);
        }
#endif
      }
      // ---- the next superblock decoded into the other buffer (its loads were issued before the products)
#ifndef XS_ONCE
      if (s + 1 < XS_NSB) { XS_DEC((s + 1) % 2) }
#endif
    }
    // ---- the tiles' rows, as gemm -DMOE_TILES writes them (the row scale: the down's routing weights; 1.0f for gate /
    //  up, use_scale 0, as there)
#pragma unroll
    for (int q = 0; q < XS_TPS; ++q) {
      const int t = tb0 + q * XS_WY + sgi;
      if (t >= t_end) break;
      const int r0 = tiles[2 + 3 * t], nr = tiles[3 + 3 * t];
#ifdef XS_CHK
      XS_CK(use_scale && (r0 + min(lane, nr - 1) < 0 || r0 + min(lane, nr - 1) >= lim_r), 5, (uint)(r0 + min(lane, nr - 1)))
      const float rsc = use_scale ? rowscale[clamp(r0 + min(lane, nr - 1), 0, lim_r - 1)] : 1.0f;
#else
      const float rsc = use_scale ? rowscale[r0 + min(lane, nr - 1)] : 1.0f;  // (gemm -DMOE_TILES's row scale)
#endif
#pragma unroll
      for (int c = 0; c < XS_CG; ++c)
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          // (a condition per row, not break: with break the compiler kept a run-time loop over m that read res through
          //  indirect register addressing (in scratch in one form), and the down kernel faulted or hung at 8K chunks)
          if (m < nr) {
#ifdef XS_CHK
          XS_CK((size_t)(r0 + m) * ldc + (gc0 + c) * SG + SG > lim_c, 6, (uint)(r0 + m))
          if ((size_t)(r0 + m) * ldc + (gc0 + c) * SG + SG > lim_c) continue;
#endif
          __global uint* cp = (__global uint*)(C + (size_t)(r0 + m) * ldc + (gc0 + c) * SG);
          float v = res[q][c][m] * BCAST(rsc, m);
          if (accumulate == 1) {
            v += as_float(intel_sub_group_block_read(cp));
          } else if (accumulate == 2) {
            const float gate = as_float(intel_sub_group_block_read(cp));
            v *= gate / (1.0f + exp(-gate));
          }
          intel_sub_group_block_write(cp, as_uint(v));
          }
        }
    }
  }
}
#endif  // MOE_XS
