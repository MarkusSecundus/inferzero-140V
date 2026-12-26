// The DeltaNet's step for passes of 1 - 4 rows without writing the state back each time (Qwen4 on the Arc 140V, fast mode; ARC_GDN_LZ, zero/xe2/engine_gdn_lz.h),
// instead of ops.cl's gdn_recur and gated_norm_quant. A token changes a head's state by S <- a S + d k' (a its decay, d 128 values, k its key): reading the
// state's 2 MB a layer is needed for every token, writing them is not. Here the last updates (d, k, a) wait in a list of up to PM = 16 and take part in the
// products; when the list is full they go into the state together (-DGL_FOLD). The same recurrence, its sums in another order. Rejected drafts are taken
// back by dropping their entries.
// With m updates waiting, S = c B + sum_i w_i d_i k_i' (B what is stored; c the product of all their decays, w_i of those after i).
// pend: [PM][32] the decays by head | [PM][NV][128] d | [PM][NK][128] k. 256 registers.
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
#define GL_D(i, h) (pend + PM * 32 + ((size_t)(i) * NV + (h)) * 128)
#define GL_K(i, kh) (pend + PM * 32 + (size_t)PM * NV * 128 + ((size_t)(i) * NK + (kh)) * 128)
#define RD8(p) as_float8(intel_sub_group_block_read8((__global const uint*)(p)))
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
    const float dw = RD1(GL_D(i, h) + sl * 16) * intel_sub_group_shuffle(wl, i); \
    EACHR(r) row[r] = fma(ki, sub_group_broadcast(dw, r), row[r]); \
  } \
  EACHR(r) intel_sub_group_block_write8((__global uint*)sp + r * 128, as_uint8(row[r]));

#ifdef GL_STEP
// x [t][C] the convolution's rows (q | k | v), ab [t][2 NV] (raw), z [t][NV 128] the gates' input, w [128] the norm's weights; out aq, asc, absum as
// gated_norm_quant leaves them. m updates wait; this pass's TR go to the places m .. (0 .. with -DGL_FOLD, after the m went into S).
// grid (NV * 128), local 128: a work-group a head, a thread 16 of its 128 rows
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gl_step(__global const float* x, int C, __global const float* ab, __global const float* dt, __global const float* sa, __global float* S, __global float* pend, int m,
                      __global const float* z, __global const float* w, int M, float eps, __global uchar* aq, __global float* asc, __global ushort* absum) {
  __local float os[TR * 128], ps[TR * 8];
  const int h = get_group_id(0), sl = get_sub_group_id(), lane = get_sub_group_local_id(), kh = h % NK;
  float8 kt[TR], qt[TR], row[16];
  float vt[TR], al[TR], bt[TR];
  EACHT(t) {
    __global const float* xt = x + (size_t)t * C;
    kt[t] = RD8(xt + (NK + kh) * 128), qt[t] = RD8(xt + kh * 128), vt[t] = RD1(xt + (2 * NK + h) * 128 + sl * 16);
    al[t] = ab[t * 2 * NV + h], bt[t] = ab[t * 2 * NV + NV + h];
  }
  const float dth = dt[h], sah = sa[h];
  __global float* sp = S + ((size_t)h * 128 + sl * 16) * 128;
  EACHR(r) row[r] = RD8(sp + r * 128);
  GL_WEIGHTS(m)
#ifdef GL_FOLD
  GL_FOLDIN(m)
  m = 0, c = 1.0f;
#endif
  float P[TR], Q[TR];
  EACHT(t) {
    P[t] = Q[t] = 0;
    EACHR(r) {
      const float a = dot128(row[r], kt[t]), b = dot128(row[r], qt[t]);
      P[t] = lane == r ? a : P[t], Q[t] = lane == r ? b : Q[t];
    }
    P[t] *= c, Q[t] *= c;
  }
#ifndef GL_FOLD
  __attribute__((opencl_unroll_hint(1))) for (int i = 0; i < m; ++i) {
    const float8 ki = RD8(GL_K(i, kh));
    const float dw = RD1(GL_D(i, h) + sl * 16) * intel_sub_group_shuffle(wl, i);
    EACHT(t) P[t] = fma(dw, dot128(ki, kt[t]), P[t]), Q[t] = fma(dw, dot128(ki, qt[t]), Q[t]);
  }
#endif
  float d[TR], wn[TR], o[TR], A = 1.0f;
  EACHT(t) {
    const float g = al[t] + dth, a = exp((g > 20.0f ? g : log(1.0f + exp(g))) * sah), b = 1.0f / (1.0f + exp(-bt[t]));
    A *= a;
    float p = P[t] * A, q = Q[t] * A;
    _Pragma("unroll") for (int s = 0; s < t; ++s) {
      wn[s] *= a;
      p = fma(wn[s] * d[s], dot128(kt[s], kt[t]), p), q = fma(wn[s] * d[s], dot128(kt[s], qt[t]), q);
    }
    d[t] = (vt[t] - p) * b, wn[t] = 1.0f;
    o[t] = fma(d[t], dot128(kt[t], qt[t]), q);
    intel_sub_group_block_write((__global uint*)GL_D(m + t, h) + sl * 16, as_uint(d[t]));
    if (h < NK) intel_sub_group_block_write((__global uint*)GL_K(m + t, h) + sl * 16, intel_sub_group_block_read((__global const uint*)x + (size_t)t * C + (NK + kh) * 128 + sl * 16));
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
    intel_sub_group_block_write((__local uint*)os + t * 128 + sl * 16, as_uint(o[t] * r * wv * (1.0f / (1.0f + exp(-zv[t])))));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = sl; i < TR * 4; i += 8) {
    const int t = i / 4, e0 = h * 128 + i % 4 * 32;
    const float2 v = as_float2(intel_sub_group_block_read2((__local const uint*)os + t * 128 + i % 4 * 32));
    const float a = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y))), r = a > 0.0f ? 127.0f / a : 0.0f;
    const int i0 = convert_int_rte(v.x * r), i1 = convert_int_rte(v.y * r), s0 = sub_group_reduce_add(i0), s1 = sub_group_reduce_add(i1);
    intel_sub_group_block_write_uc2(aq + (size_t)t * NV * 128 + e0, (uchar2)((uchar)(i0 & 255), (uchar)(i1 & 255)));
    if (lane == 0) absum[(size_t)(e0 / 16) * M + t] = (ushort)(short)s0, absum[(size_t)(e0 / 16 + 1) * M + t] = (ushort)(short)s1, asc[(size_t)(e0 / 32) * M + t] = a * (1.0f / 127.0f);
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
