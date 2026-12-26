// Mixture-of-experts FFN (Qwen3.5 / Qwen3.6 MoE): routing, grouping the (token, expert) pairs by expert ("slots"),
// the expert GEMMs on GSQ 2-bit weights and the residual update. Compiled with -DNE (experts), -DNU (experts per
// token) and -DTM (slots per tile: rows of one sub-group).
//
// Expert weights (tools/convert_gsq.py): q in {-2,-1,0,1} stored as q + 2 in 2 bits, a bf16 scale per 128 inputs.
// Per expert matrix [N][K]: codes [N/16][K/128][8][16] words (column group, input group, word, lane = output
// column); in a word, the code of input e (of its 16) sits at bit 8 * (e % 4) + 2 * (e / 4), so dec2(w, j) is the
// DP4a operand of inputs 4j .. 4j+3. Scales [N/16][K/128][16].
// Activations: int8 rows (K per row) with per-32 scales sc[(k / 32) * M + row] (rmsnorm_quant's act32 layout).

#define SG 16
#define BCAST(x, i) intel_sub_group_shuffle((x), (i))

inline float bf16f(ushort h) { return as_float((uint)h << 16); }
// the four signed bytes q = code - 2 of inputs 4j .. 4j+3 of a code word (no borrows: every byte stays below 0x82)
inline uint dec2(uint w, int j) { return (((w >> (2 * j)) & 0x03030303u) + 0x7E7E7E7Eu) ^ 0x80808080u; }
#ifdef ROUTE_DS  // (DeepSeek-V4.1: sqrt(softplus(g)), see moe_route)
inline float ds_sp(float g) { return sqrt(g > 20.0f ? g + log1p(exp(-g)) : log1p(exp(g))); }
#endif
#ifdef ROUTE_SIG  // (Inkling 2: the sigmoid router, see moe_route; here, before the kernels' attributes below)
inline float sig_p(float g) { return 1.0f / (1.0f + exp(-g)); }
#endif
// Gyro's rotation (docs/gyro-plan.md 5.3; the Gyro specification 1.1, section 8): v <- H_128 (s * v), unnormalized
// (the 1 / sqrt(128) goes into the int8 scales), on 16 values per lane, lanes 0-7 and 8-15 each holding one 128-value
// block (lane l: its values 16 (l % 8) .. + 15). The index's 4 low bits are the lane's registers, its 3 high bits the
// lane: the butterflies run in src/tq_rotation.h tq_fwht's order (bit 0 first), the lower index taking the sum and the
// higher the difference, so these are the CPU's unnormalized values bit for bit (tests/test_tq_gpu.cpp). signs: a bit a
// column (set: -1), this lane's columns from c0; columns past `width` hold zeros and stay so.
// (only in the builds that use it, -DTQ_ROT / -DTQ_RQ: every other model's moe.cl is the same program as before)
#if defined(TQ_ROT) || defined(TQ_RQ)
#define TQ_RS 0.08838834764831845f  // (1 / sqrt(128))
inline void tq_rot128(float* v, __global const uint* signs, int c0, int width) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = c0 + i;
    if (c < width && ((signs[c >> 5] >> (c & 31)) & 1u)) v[i] = -v[i];
  }
#pragma unroll
  for (int h = 1; h < 16; h <<= 1)
#pragma unroll
    for (int j = 0; j < 16; ++j)
      if ((j & h) == 0) {
        const float a = v[j], c = v[j + h];
        v[j] = a + c;
        v[j + h] = a - c;
      }
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (uint h = 1; h < 8; h <<= 1)
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float o = intel_sub_group_shuffle_xor(v[j], h);
      v[j] = (l & h) ? (o - v[j]) : (v[j] + o);
    }
}
#endif

// -DAS128 (ARC_RG_S128, prompt chunks through moe_rg): one scale per 128 values, a rotation block (8 lanes' 16), stored
// in each of its four per-32 slots, so a reader of the per-32 layout still gets the right one; moe_rg -DRG_S128 then
// scales each 128 values' integer sums once
#ifdef AS128
#define AS128_MAX(a) (a) = fmax((a), intel_sub_group_shuffle_xor((a), 2)), (a) = fmax((a), intel_sub_group_shuffle_xor((a), 4))
#else
#define AS128_MAX(a)
#endif
// Gyro's routed experts' input (-DTQ_RQ): rows of the MoE input x (f32 [T][K], Flash Next's hco_) rotated, x' =
// H_128 (s * x) per 128 values, and quantized as quant_store16's act32 form (int8 aq [M][K], per-32 scales asc
// [K/32][M], with the 1 / sqrt(128) in them) into a copy of their own: the router and the shared expert read the
// unrotated aq_. grid (16 * K / 256, T), local (16, 1).
#ifdef TQ_RQ
// (the body as a function of its work-group's (s, r): tq_rot_quant below, and tq_rot_route1's rotating work-groups)
inline void tq_rot_quant_do(__global const float* x, int K, int M, __global char* aq, __global float* asc,
                            __global const uint* signs, int s, int r) {
  const int lane = get_sub_group_local_id(), c0 = s * 256 + 16 * lane;
  float v[16];
#ifdef VLD16  // (-DVLD16: one vector load a lane, not 16 that touch 16 cache lines each; the same values)
  vstore16(vload16(0, x + (size_t)r * K + c0), 0, v);
#else
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = x[(size_t)r * K + c0 + i];
#endif
  tq_rot128(v, signs, c0, K);
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  AS128_MAX(amax);
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  uint pk[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 16; ++i) pk[i / 4] |= (uint)(convert_int_rte(v[i] * inv) & 0xFF) << (8 * (i % 4));
  vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(aq + (size_t)r * K + c0));
  if ((lane & 1) == 0) asc[((size_t)s * 8 + lane / 2) * M + r] = amax / 127.0f * TQ_RS;
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void tq_rot_quant(__global const float* x, int K, int M, __global char* aq, __global float* asc,
                           __global const uint* signs) {
  tq_rot_quant_do(x, K, M, aq, asc, signs, get_group_id(0), get_group_id(1));
}
#endif

// One sub-group per token: softmax over the NE router logits, top NU (ties: lower expert), weights renormalized
// over the selection; counts the tokens of every expert. Row t of `logits` holds the shared-expert gate logit at
// column NE. grid (16, T), local (16, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
// -DESCALE (Gemma 4): each chosen expert's weight times its scale (escale [NE]), after the normalization
#ifdef ESCALE
#define ESCALE_ARG , __global const float* escale
#define ESCALE_MUL(e) * escale[e]
#else
#define ESCALE_ARG
#define ESCALE_MUL(e)
#endif
#if defined(ROUTE_DS) && defined(ROUTE_SIG)
#error "ROUTE_DS and ROUTE_SIG: one routing form"
#endif
#ifdef ROUTE_DS  // (DeepSeek-V4.1: s = sqrt(softplus(logit)), chosen by s + bias, weights s / (sum + 1e-20) * RSCALE)
#define ROUTE_ARG , __global const float* ebias
#define ROUTE_V(g, e) (ds_sp(g) + ebias[e])
#define ROUTE_PK(gv, mx, lg, gi) ds_sp((lg)[gi])
#define ROUTE_W(pk, sum) ((pk) / ((sum) + 1e-20f) * RSCALE)
#define SGATE(lg) 1.0f
#elif defined(ROUTE_SIG)
// (Inkling 2, I1.7 step 3: p = sigmoid(logit), chosen by p + bias (exp_probs_b), ties to the lower expert, weights
//  p / (sum + 1e-20) * RSCALE (expert_weights_scale, 8), the sum over the choices in their order: ops_inkling.cl
//  ink_route's rule. No shared expert: SGATE 0. With -DESCALE the down projection's per-expert scale joins the weight,
//  w x s_down[e], formed before the expert's output is scaled, as llama.cpp's w x (down x s). sig_p: at the top)
#define ROUTE_ARG , __global const float* ebias
#define ROUTE_V(g, e) (sig_p(g) + ebias[e])
#define ROUTE_PK(gv, mx, lg, gi) sig_p((lg)[gi])
#define ROUTE_W(pk, sum) ((pk) / ((sum) + 1e-20f) * RSCALE)
#define SGATE(lg) 0.0f
#else
#define ROUTE_ARG
#define ROUTE_V(g, e) (g)
#define ROUTE_PK(gv, mx, lg, gi) ROUTE_P(gv, mx)
#define ROUTE_W(pk, sum) ((pk) / (sum))
#define SGATE(lg) (1.0f / (1.0f + exp(-(lg)[NE])))
#endif
#define ROUTE_P(g, mx) exp((g) - (mx))
// Router logits per lane: NEV = ceil(NE / 16) per lane. An expert count that is not a multiple of 16 (a pruned
// model, e.g. 184 of the 35B-A3B's 256) masks the last lanes' ids >= NE to -inf: column NE
// of a logits row is the shared-expert gate, the rest up to router_rows() padding. NE % 16 == 0: both macros expand
// to the code as it was, token for token.
#if NE % SG
#define NEV ((NE + SG - 1) / SG)
#define ROUTE_LOAD(lg, e) ((e) < NE ? ROUTE_V(lg[e], e) : -INFINITY)
#else
#define NEV NE / SG
#define ROUTE_LOAD(lg, e) ROUTE_V(lg[e], e)
#endif
#if NU > 16
#error "moe_route writes choice k from lane k of a 16-lane sub-group: at most 16 experts per token"
#endif
__kernel void moe_route(__global const float* logits, int ldl, int T, __global int* ids, __global float* wts,
                        __global float* sgate, __global int* counts ESCALE_ARG ROUTE_ARG) {
  const int t = get_group_id(1), l = get_sub_group_local_id();
  if (t >= T) return;
  __global const float* lg = logits + (size_t)t * ldl;
  float v[NEV];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < NEV; ++i) {
    v[i] = ROUTE_LOAD(lg, i * SG + l);
    mx = fmax(mx, v[i]);
  }
  mx = sub_group_reduce_max(mx);
  int sel[NU];
  float p[NU], sum = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    float bv = -INFINITY;
    int bi = NE;
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (v[i] > bv) { bv = v[i]; bi = i * SG + l; }
    const float gv = sub_group_reduce_max(bv);
    const int gi = sub_group_reduce_min(bv == gv ? bi : NE);
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (i * SG + l == gi) v[i] = -INFINITY;
    sel[k] = min(gi, NE - 1);  // (a row of NaN logits picks no lane: NE would index past counts and the experts)
    p[k] = ROUTE_PK(gv, mx, lg, sel[k]);
    sum += p[k];
  }
#pragma unroll
  for (int k = 0; k < NU; ++k)
    if (l == k) {
      ids[t * NU + k] = sel[k];
      wts[t * NU + k] = ROUTE_W(p[k], sum) ESCALE_MUL(sel[k]);
      atomic_inc(&counts[sel[k]]);
    }
  if (l == 0) sgate[t] = SGATE(lg);
}

// Single token (TM = 1): routing straight into NU one-slot tiles, slot k = the k-th selected expert (no counts,
// scan or scatter). grid (16), local (16).
// (the body as a function: moe_route1 below, and tq_rot_route1's routing work-group)
inline void moe_route1_do(__global const float* logits, __global float* sgate, __global int* tiles, __global int* stok,
                          __global float* swt, __global int* inv ESCALE_ARG ROUTE_ARG) {
  const int l = get_sub_group_local_id();
  float v[NEV];
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < NEV; ++i) {
    v[i] = ROUTE_LOAD(logits, i * SG + l);
    mx = fmax(mx, v[i]);
  }
  mx = sub_group_reduce_max(mx);
  int sel[NU];
  float p[NU], sum = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    float bv = -INFINITY;
    int bi = NE;
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (v[i] > bv) { bv = v[i]; bi = i * SG + l; }
    const float gv = sub_group_reduce_max(bv);
    const int gi = sub_group_reduce_min(bv == gv ? bi : NE);
#pragma unroll
    for (int i = 0; i < NEV; ++i)
      if (i * SG + l == gi) v[i] = -INFINITY;
    sel[k] = min(gi, NE - 1);  // (as moe_route)
    p[k] = ROUTE_PK(gv, mx, logits, sel[k]);
    sum += p[k];
  }
#pragma unroll
  for (int k = 0; k < NU; ++k)
    if (l == k) {
      tiles[1 + 3 * k] = sel[k];
      tiles[2 + 3 * k] = k;
      tiles[3 + 3 * k] = 1;
      stok[k] = 0;
      swt[k] = ROUTE_W(p[k], sum) ESCALE_MUL(sel[k]);
      inv[k] = k;
    }
  if (l == 0) {
    tiles[0] = NU;
    sgate[0] = SGATE(logits);
  }
}
#ifdef ESCALE
#define ESCALE_PASS , escale
#else
#define ESCALE_PASS
#endif
#if defined(ROUTE_DS) || defined(ROUTE_SIG)
#define ROUTE_PASS , ebias
#else
#define ROUTE_PASS
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_route1(__global const float* logits, __global float* sgate, __global int* tiles,
                         __global int* stok, __global float* swt, __global int* inv ESCALE_ARG ROUTE_ARG) {
  moe_route1_do(logits, sgate, tiles, stok, swt, inv ESCALE_PASS ROUTE_PASS);
}
#ifdef SIDE1
// One token's three steps between the router's product and the experts, which do not need each other, in one launch (Qwen4 on Xe2-LPG): work-group 0
// chooses the experts (moe_route1), group 1 makes their input (moe_xm.cl xm_quant1: x [KI] floats to int8 with one scale), the others are the shared
// expert's down projection (ops_flashnext.cl shdown_swiglu: gu [gate F | up F], w Q8_0 rows). The same sums in the same order.
// grid (256 * (2 + ceil(N / (16 * SHD_R)))), local (256)
#ifndef SHD_R
#define SHD_R 4
#endif
#ifndef KI
#define KI 2048
#endif
inline float side_silu(float x) { return x / (1.0f + exp(-x)); }
inline float side_q8sb_dot(__global const uchar* p, __local const float* x) {
  const int lane = get_sub_group_local_id();
  const float d = vload_half(lane / 2, (__global const half*)p);
  const uint4 q = vload4(0, (__global const uint*)(p + 16 + 16 * lane));
  const uint w[4] = {q.x, q.y, q.z, q.w};
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) acc += (float)(char)((w[j / 4] >> (8 * (j % 4))) & 0xFF) * x[16 * j + lane];
  return d * acc;
}
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_side1(__global const float* logits, __global float* sgate, __global int* tiles, __global int* stok, __global float* swt, __global int* inv,
                        __global const float* x, __global uchar* a1, __global float* f1, __global const float* gu, int F, __global const uchar* w, int N, __global float* out) {
  __local float hs[1024];
  const int grp = get_group_id(0), sg = get_sub_group_id();
  if (grp == 0) {
    if (sg == 0) moe_route1_do(logits, sgate, tiles, stok, swt, inv);
    return;
  }
  if (grp == 1) {  // (KI / 16 values a sub-group)
    float8 v[KI / 2048];
    float m = 0;
#pragma unroll
    for (int c = 0; c < KI / 2048; ++c) {
      v[c] = as_float8(intel_sub_group_block_read8((__global const uint*)x + sg * (KI / 16) + c * 128));
      const float8 b = fabs(v[c]);
      const float4 d = fmax(b.lo, b.hi);
      m = fmax(m, fmax(fmax(d.x, d.y), fmax(d.z, d.w)));
    }
    m = fmax(work_group_reduce_max(m), 1e-30f);
    const float r = 127.0f / m;
    if (get_local_id(0) == 0) f1[0] = m * (1.0f / 127.0f);
#pragma unroll
    for (int c = 0; c < KI / 2048; ++c) intel_sub_group_block_write_uc8(a1 + sg * (KI / 16) + c * 128, as_uchar8(convert_char8_rte(v[c] * r)));
    return;
  }
  const int nsb = F / 256, n0 = ((grp - 2) * 16 + sg) * SHD_R;
  for (int k = get_local_id(0); k < F; k += get_local_size(0)) {
    const int r = k % 256;
    hs[k - r + 16 * (r % 16) + r / 16] = side_silu(gu[k]) * gu[F + k];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (n0 >= N) return;
  float acc[SHD_R];
#pragma unroll
  for (int d = 0; d < SHD_R; ++d) acc[d] = 0.0f;
  for (int sb = 0; sb < nsb; ++sb)
#pragma unroll
    for (int d = 0; d < SHD_R; ++d) acc[d] += side_q8sb_dot(w + ((size_t)min(n0 + d, N - 1) * nsb + sb) * 272, hs + sb * 256);
#pragma unroll
  for (int d = 0; d < SHD_R; ++d) {
    const float a = sub_group_reduce_add(acc[d]);
    if (get_sub_group_local_id() == 0 && n0 + d < N) out[n0 + d] = a;
  }
}
#endif
#if defined(TQ_RQ) && defined(RQ_ROUTE)
#if defined(ESCALE) || defined(ROUTE_DS) || defined(ROUTE_SIG)
#error "RQ_ROUTE: the plain routing only"
#endif
// (-DRQ_ROUTE, a single token of Gyro's experts: tq_rot_quant and moe_route1 in one launch, the first K / 256 work-groups
//  rotating and quantizing the experts' input as tq_rot_quant's, the last routing as moe_route1: independent data,
//  the same code, so the same results; one launch a layer fewer. grid (16 * (K / 256 + 1)), local (16))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void tq_rot_route1(__global const float* x, int K, int M, __global char* aq, __global float* asc,
                            __global const uint* signs, __global const float* logits, __global float* sgate,
                            __global int* tiles, __global int* stok, __global float* swt, __global int* inv) {
  if ((int)get_group_id(0) < K / 256) tq_rot_quant_do(x, K, M, aq, asc, signs, get_group_id(0), 0);
  else moe_route1_do(logits, sgate, tiles, stok, swt, inv);
}
#endif

// Slot offsets per expert (exclusive scan of the counts) and the tile list: tiles[0] = number of tiles, then
// (expert, first slot, rows) per tile of up to TM slots. Resets the counts for the next layer. One work-group of NE.
// (-DTM2=32 / 64, item 7 step 1, 2026-12-08: also the same slots' tiles of up to TM2 into tiles2 / tstart2, for moe_rg's
//  XMX form at -DRG_TM=TM2 (zero/gemm/strategies/expert.h moe_rg); the TM tiles as before, for every other kernel and
//  for the DP4a form that checks the XMX one at its first use)
__kernel void moe_scan(__global int* counts, __global int* offs, __global int* cursor, __global int* tiles,
                       __global int* tstart
#ifdef TM2
                       , __global int* tiles2, __global int* tstart2
#endif
) {
  __local int a[NE], b[NE];
  const int e = get_local_id(0);
  const int c = counts[e], nt = (c + TM - 1) / TM;
  a[e] = c;
  b[e] = nt;
#ifdef TM2
  __local int b2[NE];
  const int nt2 = (c + TM2 - 1) / TM2;
  b2[e] = nt2;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int d = 1; d < NE; d <<= 1) {
    const int x = e >= d ? a[e - d] : 0, y = e >= d ? b[e - d] : 0;
#ifdef TM2
    const int y2 = e >= d ? b2[e - d] : 0;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    a[e] += x;
    b[e] += y;
#ifdef TM2
    b2[e] += y2;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const int off = a[e] - c, toff = b[e] - nt;
  offs[e] = off;
  cursor[e] = off;
  tstart[e] = toff;  // (first tile of each expert; tstart[NE] = the tile count)
  if (e == NE - 1) tiles[0] = tstart[NE] = b[e];
  for (int i = 0; i < nt; ++i) {
    __global int* tp = tiles + 1 + 3 * (toff + i);
    tp[0] = e;
    tp[1] = off + i * TM;
    tp[2] = min(TM, c - i * TM);
  }
#ifdef TM2
  const int toff2 = b2[e] - nt2;
  tstart2[e] = toff2;
  if (e == NE - 1) tiles2[0] = tstart2[NE] = b2[e];
  for (int i = 0; i < nt2; ++i) {
    __global int* tp = tiles2 + 1 + 3 * (toff2 + i);
    tp[0] = e;
    tp[1] = off + i * TM2;
    tp[2] = min(TM2, c - i * TM2);
  }
#endif
  counts[e] = 0;
}

// Places every (token, expert) pair in its expert's slot range. grid (T * NU)
__kernel void moe_scatter(__global const int* ids, __global const float* wts, int n, __global int* cursor,
                          __global int* stok, __global float* swt, __global int* inv) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const int s = atomic_inc(&cursor[ids[i]]);
  stok[s] = i / NU;
  swt[s] = wts[i];
  inv[i] = s;
}

// (gyro-s5) The expert GEMM's gate / up input in slot order: slot r's row is token stok[r]'s int8 row (K bytes) and
// its per-32 scales (act32: sc[(k / 32) * M + row]), now at row r of aqs [S][K] and ascs [(k / 32) * S + r], so an
// expert tile's rows are contiguous for the 2D block loads (gemm.cl -DMOE_X2D): the same bytes and scales the tile read
// through the row map. grid (K / 16, n slots), local (K / 16 rounded, 1)
__kernel void moe_gather_a(__global const uint4* aq, __global const float* asc, int K, int M, __global const int* stok,
                           __global uint4* aqs, __global float* ascs, int S) {
  const int w = get_global_id(0), r = get_global_id(1), tok = stok[r];
  if (w < K / 16) aqs[(size_t)r * (K / 16) + w] = aq[(size_t)tok * (K / 16) + w];
  if (w < K / 32) ascs[(size_t)w * S + r] = asc[(size_t)w * M + tok];
}
// (gyro-s5) The same rows tiled for gemm.cl moe_xs -DMOE_XT: [64-value chunk c][32-byte half h][slot r][32 bytes], so
// 8 consecutive slots' half of a chunk are 256 contiguous bytes, one sub-group block read in the DPAS A layout (lane l
// the row's bytes 2l, 2l + 1). A work-item copies one slot's chunk c (64 bytes, one cache line of its token's row) and
// its two scales; consecutive work-items take consecutive slots, so a work-group's writes are 64 slots' 32-byte pieces
// side by side (2 KB a half). (A work-item a row's 16 bytes before: its writes spread over the chunks' regions.)
// grid (ns rounded up to 64, K / 64), local (64, 1); ns: the chunk's slots
__kernel void moe_gather_t(__global const uint4* aq, __global const float* asc, int K, int M, __global const int* stok,
                           __global uint4* aqs, __global float* ascs, int S, int ns) {
  const int r = get_global_id(0), c = get_global_id(1);
  if (r >= ns) return;
  const int tok = stok[r];
  __global const uint4* src = aq + (size_t)tok * (K / 16) + 4 * c;
  const uint4 w0 = src[0], w1 = src[1], w2 = src[2], w3 = src[3];
  __global uint4* d0 = aqs + (((size_t)c * 2) * S + r) * 2;
  __global uint4* d1 = aqs + (((size_t)c * 2 + 1) * S + r) * 2;
  d0[0] = w0;
  d0[1] = w1;
  d1[0] = w2;
  d1[1] = w3;
  ascs[(size_t)(2 * c) * S + r] = asc[(size_t)(2 * c) * M + tok];
  ascs[(size_t)(2 * c + 1) * S + r] = asc[(size_t)(2 * c + 1) * M + tok];
}

// Dot products of TM activation rows with one 128-input group of 16 expert columns (one per lane): the rows'
// int8 values come in as two uints per row (a0: inputs 0..63, a1: 64..127, lane i holding 4i..4i+3); dw are the
// decoded weights (32 DP4a operands); returns the activation-scaled sum (weight scale not applied).
#define GROUP_DOT(dw, a0, a1, s0, s1, s2, s3, out)                                       \
  {                                                                                      \
    int i0 = 0, i1 = 0, i2 = 0, i3 = 0;                                                  \
    _Pragma("unroll") for (int w = 0; w < 8; ++w) {                                      \
      i0 += dot_4x8packed_ss_int(BCAST(a0, w), (dw)[w]);                                 \
      i1 += dot_4x8packed_ss_int(BCAST(a0, 8 + w), (dw)[8 + w]);                         \
      i2 += dot_4x8packed_ss_int(BCAST(a1, w), (dw)[16 + w]);                            \
      i3 += dot_4x8packed_ss_int(BCAST(a1, 8 + w), (dw)[24 + w]);                        \
    }                                                                                    \
    out = (s0) * (float)i0 + (s1) * (float)i1 + (s2) * (float)i2 + (s3) * (float)i3;    \
  }

// decoded DP4a operands of one lane's 8 code words (128 inputs): index 4 * word + j covers inputs 16 word + 4j ..
#define DECODE_GROUP(cw, dw)                                         \
  _Pragma("unroll") for (int w = 0; w < 8; ++w)                      \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) (dw)[4 * w + j] = dec2((cw)[w], j);

// h[slot][F] = silu(x W_gate^T) * (x W_up^T) for one tile (up to TM slots of one expert) and 16 columns.
// x rows are the tokens of the slots (aq [token][K], asc per-32 scales, row stride M).
// grid (F, max_tiles), local (16, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_gateup(__global const uint* wg, __global const ushort* sg, __global const uint* wu,
                         __global const ushort* su, __global const char* aq, __global const float* asc, int M, int K,
                         int F, __global const int* tiles, __global const int* stok, __global float* h) {
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int g = get_group_id(0), l = get_sub_group_local_id(), KG = K / 128;
  const size_t wo = (size_t)e * F * K / 16 + (size_t)g * KG * 128, so = (size_t)e * F * K / 128 + (size_t)g * KG * 16;
  int tok[TM];
  float rg[TM], ru[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) {
    tok[m] = stok[r0 + min(m, nr - 1)];
    rg[m] = 0.0f;
    ru[m] = 0.0f;
  }
  for (int kg = 0; kg < KG; ++kg) {
    const uint8 G = intel_sub_group_block_read8(wg + wo + kg * 128), U = intel_sub_group_block_read8(wu + wo + kg * 128);
    const uint gw[8] = {G.s0, G.s1, G.s2, G.s3, G.s4, G.s5, G.s6, G.s7};
    const uint uw[8] = {U.s0, U.s1, U.s2, U.s3, U.s4, U.s5, U.s6, U.s7};
    const float gs = bf16f(intel_sub_group_block_read_us(sg + so + kg * 16));
    const float us = bf16f(intel_sub_group_block_read_us(su + so + kg * 16));
    uint dg[32], du[32];
    DECODE_GROUP(gw, dg);
    DECODE_GROUP(uw, du);
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      __global const char* ap = aq + (size_t)tok[m] * K + kg * 128;
      const uint a0 = intel_sub_group_block_read((__global const uint*)ap);
      const uint a1 = intel_sub_group_block_read((__global const uint*)(ap + 64));
      __global const float* sp = asc + (size_t)kg * 4 * M + tok[m];
      const float s0 = sp[0], s1 = sp[M], s2 = sp[2 * M], s3 = sp[3 * M];
      float vg, vu;
      GROUP_DOT(dg, a0, a1, s0, s1, s2, s3, vg);
      GROUP_DOT(du, a0, a1, s0, s1, s2, s3, vu);
      rg[m] = fma(gs, vg, rg[m]);
      ru[m] = fma(us, vu, ru[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < TM; ++m)
    if (m < nr) {
      const float x = rg[m];
      h[(size_t)(r0 + m) * F + g * SG + l] = x / (1.0f + exp(-x)) * ru[m];
    }
}

// int8 rows with per-32 scales of h (slots x F), as rmsnorm_quant's act32 layout with row stride S.
// grid (16 * F / 256, n), local (16, 1): one sub-group per 256 values of a row.
#ifndef FV  // columns that hold values (Flash Next: 640 of each 768-wide row; the rest quantize as zeros)
#define FV F
#endif
// (-DTQ_ROT, Gyro's rotated down experts: h rotated per 128 values first, tq_rot128 with the FV-wide signs tqs, the
//  1 / sqrt(128) in the scales; the residual pass from the rotated values too)
#ifdef TQ_ROT
#define TQ_ROT_ARG , __global const uint* tqs
#define TQ_ROT_SCALE * TQ_RS
#else
#define TQ_ROT_ARG
#define TQ_ROT_SCALE
#endif
__attribute__((intel_reqd_sub_group_size(SG)))
// (-DMSUM, the two-pass down through decode + GEMM with mins, gemm.cl 103: each 16-value block's sum of its int8 codes
//  too, int16 [F / 64][S][4] in hs (a slot's four sums of a 64-value group side by side: the GEMM's tile gathers them
//  per lane by its slot in one 8-byte read), the residual's MSUM shorts further on: the min term's activation sums)
#ifdef MSUM
#define MSUM_ARG , __global short* hs
#else
#define MSUM_ARG
#endif
__kernel void moe_quant(__global const float* h, int F, int S, __global char* hq, __global float* hsc MSUM_ARG TQ_ROT_ARG) {
  const int s = get_group_id(0), r = get_group_id(1), lane = get_sub_group_local_id();
  const int base = s * 256 + 16 * lane;
  float v[16];
#ifdef VLD16  // (-DVLD16: a lane's 16 values with one vector load where all are inside FV; the same values)
  if (base + 16 <= FV) {
    vstore16(vload16(0, h + (size_t)r * F + base), 0, v);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = base + i < FV ? h[(size_t)r * F + base + i] : 0.0f;
  }
#else
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = base + i < FV ? h[(size_t)r * F + base + i] : 0.0f;
#endif
#ifdef TQ_ROT
  tq_rot128(v, tqs, base, FV);
#endif
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmax(amax, fabs(v[i]));
  amax = fmax(amax, intel_sub_group_shuffle_xor(amax, 1));
  AS128_MAX(amax);  // (-DAS128 with -DTQ_ROT: the down rows' input, one scale per 128 values)
  const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
  uint pk[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 16; ++i) pk[i / 4] |= (uint)(convert_int_rte(v[i] * inv) & 0xFF) << (8 * (i % 4));
#ifdef MSUM
  {
    int sm = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) sm += convert_int_rte(v[i] * inv);
    hs[(((size_t)s * 4 + lane / 4) * S + r) * 4 + (lane & 3)] = (short)sm;
  }
#endif
  vstore4((uint4)(pk[0], pk[1], pk[2], pk[3]), 0, (__global uint*)(hq + (size_t)r * F + base));
  if ((lane & 1) == 0) hsc[((size_t)s * 8 + lane / 2) * S + r] = amax / 127.0f TQ_ROT_SCALE;
#ifdef Q2M  // (two-pass mode: the rounding residual, same layout, Q2M bytes / Q2MS floats further on)
  float rmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] -= (float)convert_int_rte(v[i] * inv) * (amax / 127.0f);
    rmax = fmax(rmax, fabs(v[i]));
  }
  rmax = fmax(rmax, intel_sub_group_shuffle_xor(rmax, 1));
  const float rinv = rmax > 0.0f ? 127.0f / rmax : 0.0f;
  uint rk[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 16; ++i) rk[i / 4] |= (uint)(convert_int_rte(v[i] * rinv) & 0xFF) << (8 * (i % 4));
#ifdef MSUM
  {
    int sm = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) sm += convert_int_rte(v[i] * rinv);
    hs[MSUM + (((size_t)s * 4 + lane / 4) * S + r) * 4 + (lane & 3)] = (short)sm;
  }
#endif
  vstore4((uint4)(rk[0], rk[1], rk[2], rk[3]), 0, (__global uint*)(hq + Q2M + (size_t)r * F + base));
  if ((lane & 1) == 0) hsc[Q2MS + ((size_t)s * 8 + lane / 2) * S + r] = rmax / 127.0f TQ_ROT_SCALE;
#endif
}

// (two-pass mode) h = gelu_tanh(gate) * up over the first fv columns of n rows of stride F: the gate in h, the up
// projection in u (moe_rg wrote both in two passes each). grid (F, n).
__kernel void moe_gelu_mul(__global float* h, __global const float* u, int F, int fv) {
  const int c = get_global_id(0), r = get_global_id(1);
  if (c >= fv) return;
  const size_t i = (size_t)r * F + c;
  const float g = h[i];
#ifdef SILU  // (SwiGLU experts: Flash Next's precise mode)
  h[i] = g / (1.0f + exp(-g)) * u[i];
#else
  h[i] = 0.5f * g * (1.0f + tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u[i];
#endif
}

// y[slot][N] = weight(slot) * (h[slot] W_down^T) for one tile and 16 columns. grid (N, max_tiles), local (16, 1)
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void moe_down(__global const uint* wd, __global const ushort* sd, __global const char* hq,
                       __global const float* hsc, int S, int K, int N, __global const int* tiles,
                       __global const float* swt, __global float* y) {
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  __global const int* tp = tiles + 1 + 3 * ti;
  const int e = tp[0], r0 = tp[1], nr = tp[2];
  const int g = get_group_id(0), l = get_sub_group_local_id(), KG = K / 128;
  const size_t wo = (size_t)e * N * K / 16 + (size_t)g * KG * 128, so = (size_t)e * N * K / 128 + (size_t)g * KG * 16;
  float r[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) r[m] = 0.0f;
  for (int kg = 0; kg < KG; ++kg) {
    const uint8 D = intel_sub_group_block_read8(wd + wo + kg * 128);
    const uint cw[8] = {D.s0, D.s1, D.s2, D.s3, D.s4, D.s5, D.s6, D.s7};
    const float ws = bf16f(intel_sub_group_block_read_us(sd + so + kg * 16));
    uint dw[32];
    DECODE_GROUP(cw, dw);
#pragma unroll
    for (int m = 0; m < TM; ++m) {
      const int row = r0 + min(m, nr - 1);
      __global const char* ap = hq + (size_t)row * K + kg * 128;
      const uint a0 = intel_sub_group_block_read((__global const uint*)ap);
      const uint a1 = intel_sub_group_block_read((__global const uint*)(ap + 64));
      __global const float* sp = hsc + (size_t)kg * 4 * S + row;
      float v;
      GROUP_DOT(dw, a0, a1, sp[0], sp[S], sp[2 * S], sp[3 * S], v);
      r[m] = fma(ws, v, r[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < TM; ++m)
    if (m < nr) y[(size_t)(r0 + m) * N + g * SG + l] = swt[r0 + m] * r[m];
}

// x[t] += sigmoid-gated shared expert + the token's NU expert outputs. grid (N, T)
// z (2026-12-03): bit 1 reads x as 0, bit 2 reads sh as 0, in place of the zeroing launch the caller made before
// (Flash Next / DeepSeek-V4.1's block output: z 1; Inkling's ink_mo_, x and sh at once: z 3). The same sum as on a
// zeroed buffer, bit for bit: 0 + (v + g * 0) as before, whatever the buffer held
__kernel void moe_combine(__global float* x, __global const float* sh, __global const float* sgate,
                          __global const float* y, __global const int* inv, int N, int z) {
  const int c = get_global_id(0), t = get_global_id(1);
  if (c >= N) return;
  float v = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) v += y[(size_t)inv[t * NU + k] * N + c];
  const size_t i = (size_t)t * N + c;
  const float x0 = (z & 1) ? 0.0f : x[i], s0 = (z & 2) ? 0.0f : sh[i];
  x[i] = x0 + (v + sgate[t] * s0);
}
// moe_combine with 4 values a work-item (gyro-s4, 2026-12-09; prompt chunks): vector loads and store, each value's
// sum in the same order and expression as moe_combine's. N a multiple of 4. grid (N / 4 rounded, T)
__kernel void moe_combine4(__global float* x, __global const float* sh, __global const float* sgate,
                           __global const float* y, __global const int* inv, int N, int z) {
  const int c = get_global_id(0) * 4, t = get_global_id(1);
  if (c >= N) return;
  float4 v = (float4)(0.0f);
#pragma unroll
  for (int k = 0; k < NU; ++k) v += vload4(0, y + (size_t)inv[t * NU + k] * N + c);
  const size_t i = (size_t)t * N + c;
  const float4 x0 = (z & 1) ? (float4)(0.0f) : vload4(0, x + i), s0 = (z & 2) ? (float4)(0.0f) : vload4(0, sh + i);
  vstore4(x0 + (v + sgate[t] * s0), 0, x + i);
}
// Flash Next (2026-11-25): moe_combine into the block output hco (as on a zeroed hco), then hc_combine's step into the
// HC residual streams (res[t][s] += 2 sigmoid(inject[t][off + s] / HC) * out), in one kernel instead of a fill and two;
// the same expressions: bit-identical. grid (N, T)
__kernel void moe_combine_hc(__global float* hco, __global const float* sh, __global const float* sgate,
                             __global const float* y, __global const int* inv, int N, __global float* res,
                             __global const float* inject, int ld, int off, int HC) {
  const int c = get_global_id(0), t = get_global_id(1);
  if (c >= N) return;
  float v = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) v += y[(size_t)inv[t * NU + k] * N + c];
  float o = 0.0f;
  o += v + sgate[t] * sh[(size_t)t * N + c];
  hco[(size_t)t * N + c] = o;
  for (int s = 0; s < HC; ++s) {
    const float w = 2.0f / (1.0f + exp(-inject[(size_t)t * ld + off + s] / (float)HC));
    res[(size_t)t * HC * N + (size_t)s * N + c] += w * o;
  }
}
