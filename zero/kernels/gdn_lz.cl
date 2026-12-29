// The DeltaNet's step for passes of 1 - 4 rows without writing the state back each time (Qwen4 on the Arc 140V, fast
// mode; ARC_GDN_LZ, zero/gemm/strategies/gdn_lz.h), instead of ops.cl's gdn_recur and gated_norm_quant. A token changes
// a head's state by S <- a S + d k' (a its decay, d 128 values, k its key): reading the state's 2 MB a layer is needed
// for every token, writing them is not. Here the last updates (d, k, a) wait in a list of up to PM = 16 and take part
// in the products; when the list is full they go into the state together (-DGL_FOLD). The same recurrence, its sums in
// another order. Rejected drafts are taken back by dropping their entries.
// With m updates waiting, S = c B + sum_i w_i d_i k_i' (B what is stored; c the product of all their decays, w_i of
// those after i). pend: [PM][32] the decays by head | [NV][8][PM][16] d, a thread's 16 rows of all updates side by side
// | [PM][NK][128] k.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define NV 32
#define NK 16
#define PM 16
#ifndef TR
#define TR 1
#endif
#define GL_DEC(i) (pend + (i) * 32)
#define GL_D(h, sl) (pend + PM * 32 + ((size_t)(h) * 8 + (sl)) * PM * 16)
#define GL_K(i, kh) (pend + PM * 32 + (size_t)PM * NV * 128 + ((size_t)(i) * NK + (kh)) * 128)
#define RD8(p) as_float8(intel_sub_group_block_read8((__global const uint*)(p)))
#define RD1L(p) as_float(intel_sub_group_block_read((__local const uint*)(p)))
#define RD1(p) as_float(intel_sub_group_block_read((__global const uint*)(p)))
inline float sum8(float8 v) { const float4 a = v.lo + v.hi; const float2 b = a.lo + a.hi; return b.x + b.y; }
inline float dot128(float8 a, float8 b) { return sub_group_reduce_add(sum8(a * b)); }
#define EACHR(r) _Pragma("unroll") for (int r = 0; r < 16; ++r)
#define EACHT(t) _Pragma("unroll") for (int t = 0; t < TR; ++t)

// the weights of the m waiting updates, and c
#define GL_WEIGHTS(m) \
  const float dl = lane < (m) ? GL_DEC(lane)[h] : 1.0f; \
  float wl = 0.0f, c = 1.0f;  /* (w_i in lane i) */ \
  _Pragma("unroll") for (int i = PM - 1; i >= 0; --i) { wl = lane == i ? c : wl; c *= sub_group_broadcast(dl, i); }
// the 16 rows of B this thread holds with the m updates in them, and back into S
#define GL_FOLDIN(m) \
  EACHR(r) row[r] *= c; \
  __attribute__((opencl_unroll_hint(1))) for (int i = 0; i < (m); ++i) { \
    const float8 ki = RD8(GL_K(i, kh)); \
    const float dw = RD1(GL_D(h, sl) + i * 16) * intel_sub_group_shuffle(wl, i); \
    EACHR(r) row[r] = fma(ki, sub_group_broadcast(dw, r), row[r]); \
  } \
  EACHR(r) intel_sub_group_block_write8((__global uint*)sp + r * 128, as_uint8(row[r]));

// the sums over the lanes of 8 registers, two lanes each to add: lanes k and 8 + k of the result (three instructions a
// pair of registers less than one by one)
inline float gl_sums(const float8 v) {
  float o;
  __asm__("{\n.decl V v_type=G type=f num_elts=128 alias=<%1,0>\n.decl A v_type=G type=f num_elts=64 align=GRFx2\n"
          ".decl B v_type=G type=f num_elts=32 align=GRFx2\n"
          "add (M1_NM, 16) A(0,0)<1> V(0,0)<2;1,0> V(0,1)<2;1,0>\n"
          "add (M1_NM, 16) A(1,0)<1> V(2,0)<2;1,0> V(2,1)<2;1,0>\n"
          "add (M1_NM, 16) A(2,0)<1> V(4,0)<2;1,0> V(4,1)<2;1,0>\n"
          "add (M1_NM, 16) A(3,0)<1> V(6,0)<2;1,0> V(6,1)<2;1,0>\n"
          "add (M1_NM, 16) B(0,0)<1> A(0,0)<2;1,0> A(0,1)<2;1,0>\n"
          "add (M1_NM, 16) B(1,0)<1> A(2,0)<2;1,0> A(2,1)<2;1,0>\n"
          "add (M1_NM, 16) %0(0,0)<1> B(0,0)<2;1,0> B(0,1)<2;1,0>\n}\n" : "=rw"(o) : "rw"(v));
  return o;  // (lanes 2 k and 2 k + 1: register k's two halves)
}
// a row of 128 values in one message
#define GL_LD(v, p) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" : "=rw"(v) : "rw"((ulong)(p)));
// v: the products of eight registers with each of the pass's keys and queries, summed (lanes 4 t and 4 t + 1 the key's,
// + 2, + 3 the query's)
#define GL_M(y, s) a = fma((y).s, kt[t].s, a), b = fma((y).s, qt[t].s, b);
#define GL_AT(x, t) (TR > (t) ? x[(t) % TR] : 0.0f)
#define GL_DOTS(v, y) float v; { \
    float ka[TR], qa[TR]; \
    EACHT(t) { \
      float a = (y).s0 * kt[t].s0, b = (y).s0 * qt[t].s0; \
      GL_M(y, s1) GL_M(y, s2) GL_M(y, s3) GL_M(y, s4) GL_M(y, s5) GL_M(y, s6) GL_M(y, s7) \
      ka[t] = a, qa[t] = b; \
    } \
    v = gl_sums((float8)(ka[0], qa[0], GL_AT(ka, 1), GL_AT(qa, 1), GL_AT(ka, 2), GL_AT(qa, 2), GL_AT(ka, 3), GL_AT(qa, \
        3))); }
#define GL_KD(v, t) (sub_group_broadcast(v, 4 * (t)) + sub_group_broadcast(v, 4 * (t) + 1))
#define GL_QD(v, t) (sub_group_broadcast(v, 4 * (t) + 2) + sub_group_broadcast(v, 4 * (t) + 3))
#ifndef GL_W
#define GL_W 4  // (rows of the state asked for ahead)
#endif
#ifdef GL_STEP
// x [t][C] the convolution's rows (q | k | v), ab [t][2 NV] (raw), z [t][NV 128] the gates' input, w [128] the norm's
// weights; out aq, asc, absum as gated_norm_quant leaves them. m updates wait; this pass's TR go to the places m .. (0
// .. with -DGL_FOLD, after the m went into S). grid (NV * 128), local 128: a work-group a head, a thread 16 of its 128
// rows
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gl_step(__global const float* x, int C, __global const float* ab, __global const float* dt,
    __global const float* sa, __global float* S, __global float* pend, int m,
                      __global const float* z, __global const float* w, int M, float eps, __global uchar* aq,
                          __global float* asc, __global ushort* absum) {
  __local float os[TR * 128], ps[TR * 8], ks[(PM + TR) * 16];
  const int h = get_group_id(0), sl = get_sub_group_id(), lane = get_sub_group_local_id(), kh = h % NK;
  float8 kt[TR], qt[TR];
  float vt[TR], al[TR], bt[TR];
  EACHT(t) {
    __global const float* xt = x + (size_t)t * C;
    kt[t] = RD8(xt + (NK + kh) * 128), qt[t] = RD8(xt + kh * 128), vt[t] = RD1(xt + (2 * NK + h) * 128 + sl * 16);
    al[t] = ab[t * 2 * NV + h], bt[t] = ab[t * 2 * NV + NV + h];
  }
  const float dth = dt[h], sah = sa[h];
  __global float* sp = S + ((size_t)h * 128 + sl * 16) * 128;
  float P[TR], Q[TR];
  EACHT(t) P[t] = Q[t] = 0;
#ifdef GL_FOLD
  float8 row[16];
  EACHR(r) row[r] = RD8(sp + r * 128);
  GL_WEIGHTS(m)  // (after the loads: before them the compiler spilled 150 - 390 times)
  GL_FOLDIN(m)
  m = 0;
  EACHT(t) EACHR(r) {
    const float a = dot128(row[r], kt[t]), b = dot128(row[r], qt[t]);
    P[t] = lane == r ? a : P[t], Q[t] = lane == r ? b : Q[t];
  }
#else
  GL_WEIGHTS(m)
  // (the state's rows GL_W ahead, the next one asked for when one has been used, the waiting updates worked off beside
  //  the first: with all sixteen asked for at the start the threads stood in line for 15 - 20 us, their messages
  //  waiting to be taken, and everything was there before the first product: no loading beside the arithmetic.
  //  2026-12-29)
  float8 kw[2], dw[2], row[GL_W];
  _Pragma("unroll") for (int j = 0; j < 2; ++j) {
    if (sl + 8 * j < m) GL_LD(kw[j], GL_K(sl + 8 * j, kh))
    if (8 * j < m) GL_LD(dw[j], GL_D(h, sl) + j * 128)
  }
  _Pragma("unroll") for (int r = 0; r < GL_W; ++r) GL_LD(row[r], sp + r * 128)
  // an update's part in the sums is its d times one number, its key's product with this pass's: the group's eight
  // threads make them once
  _Pragma("unroll") for (int j = 0; j < 2; ++j) {
    float v = 0.0f;
    if (sl + 8 * j < m) { GL_DOTS(z_, kw[j]) v = z_; }
    intel_sub_group_block_write((__local uint*)ks + (sl + 8 * j) * 16, as_uint(v));
  }
#endif
  if (sl < TR) {  // (this pass's keys with each other and with the queries)
    float8 y = kt[0];
    _Pragma("unroll") for (int t = 1; t < TR; ++t) if (sl == t) y = kt[t];
    GL_DOTS(v, y)
    intel_sub_group_block_write((__local uint*)ks + (PM + sl) * 16, as_uint(v));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#ifndef GL_FOLD
  float U[TR], V[TR];
  EACHT(t) U[t] = V[t] = 0;
  _Pragma("unroll") for (int j = 0; j < 2; ++j)
    if (8 * j < m) {
      const float8 kp = as_float8(intel_sub_group_block_read8((__local const uint*)ks + j * 128));
      _Pragma("unroll") for (int i = 0; i < 8; ++i) {
        const float e = 8 * j + i < m ? ((const float*)&dw[j])[i] * sub_group_broadcast(wl, 8 * j + i) : 0.0f, v =
            ((const float*)&kp)[i];
        EACHT(t) U[t] = fma(e, GL_KD(v, t), U[t]), V[t] = fma(e, GL_QD(v, t), V[t]);
      }
    }
  EACHR(r) {
    GL_DOTS(v, row[r % GL_W])
    if (r + GL_W < 16) GL_LD(row[r % GL_W], sp + (r + GL_W) * 128)
    const bool me = lane == r;
    EACHT(t) { const float a = GL_KD(v, t), b = GL_QD(v, t); P[t] = me ? a : P[t], Q[t] = me ? b : Q[t]; }
  }
  EACHT(t) P[t] = fma(P[t], c, U[t]), Q[t] = fma(Q[t], c, V[t]);
#endif
  float own[TR];
  EACHT(s) own[s] = RD1L(ks + (PM + s) * 16);
  float d[TR], wn[TR], o[TR], A = 1.0f;
  EACHT(t) {
    const float g = al[t] + dth, a = exp((g > 20.0f ? g : log(1.0f + exp(g))) * sah), b = 1.0f / (1.0f + exp(-bt[t]));
    A *= a;
    float p = P[t] * A, q = Q[t] * A;
    _Pragma("unroll") for (int s = 0; s < t; ++s) {
      wn[s] *= a;
      p = fma(wn[s] * d[s], GL_KD(own[s], t), p), q = fma(wn[s] * d[s], GL_QD(own[s], t), q);
    }
    d[t] = (vt[t] - p) * b, wn[t] = 1.0f;
    o[t] = fma(d[t], GL_QD(own[t], t), q);
    intel_sub_group_block_write((__global uint*)GL_D(h, sl) + (m + t) * 16, as_uint(d[t]));
    if (h < NK) intel_sub_group_block_write((__global uint*)GL_K(m + t, h) + sl * 16,
        intel_sub_group_block_read((__global const uint*)x + (size_t)t * C + (NK + kh) * 128 + sl * 16));
    if (sl == 0 && lane == 0) GL_DEC(m + t)[h] = a;
    const float ss = sub_group_reduce_add(o[t] * o[t]);
    if (lane == 0) ps[t * 8 + sl] = ss;
  }
  // y = o to unit root mean square over the head, times w, times sigmoid(z); int8 with a scale every 32 values
  const float wv = RD1(w + sl * 16);
  float zv[TR];
  EACHT(t) zv[t] = RD1(z + (size_t)t * NV * 128 + h * 128 + sl * 16);
  barrier(CLK_LOCAL_MEM_FENCE);
  EACHT(t) {
    const float8 s8 = vload8(t, ps);
    const float r = rsqrt(((s8.s0 + s8.s1) + (s8.s2 + s8.s3) + ((s8.s4 + s8.s5) + (s8.s6 + s8.s7))) / 128.0f + eps);
    intel_sub_group_block_write((__local uint*)os + t * 128 + sl * 16, as_uint(o[t] * r * wv * (1.0f / (1.0f
        + exp(-zv[t])))));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = sl; i < TR * 4; i += 8) {
    const int t = i / 4, e0 = h * 128 + i % 4 * 32;
    const float2 v = as_float2(intel_sub_group_block_read2((__local const uint*)os + t * 128 + i % 4 * 32));
    const float a = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y))), r = a > 0.0f ? 127.0f / a : 0.0f;
    const int i0 = convert_int_rte(v.x * r), i1 = convert_int_rte(v.y * r), s0 = sub_group_reduce_add(i0), s1 =
        sub_group_reduce_add(i1);
    intel_sub_group_block_write_uc2(aq + (size_t)t * NV * 128 + e0, (uchar2)((uchar)(i0 & 255), (uchar)(i1 & 255)));
    if (lane == 0) absum[(size_t)(e0 / 16) * M + t] = (ushort)(short)s0, absum[(size_t)(e0 / 16 + 1) * M + t] =
        (ushort)(short)s1, asc[(size_t)(e0 / 32) * M + t] = a * (1.0f / 127.0f);
  }
}
#endif

#ifdef GL_FOLDK
// the m waiting updates into S (before anything else reads it). grid (NV * 128), local 128
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gl_fold(__global float* S, __global const float* pend, int m) {
  const int h = get_group_id(0), sl = get_sub_group_id(), lane = get_sub_group_local_id(), kh = h % NK;
  float8 row[16];
  __global float* sp = S + ((size_t)h * 128 + sl * 16) * 128;
  EACHR(r) row[r] = RD8(sp + r * 128);
  GL_WEIGHTS(m)
  GL_FOLDIN(m)
}
#endif
