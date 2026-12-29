// f32 rows to GGUF K-quant blocks (Q4_K, Q5_K, Q6_K) at load: matrices a file keeps in 8 bits, made smaller for GPUs
// whose one-token speed is bound by memory (ARC_DENSE_BITS, zero/engine_load.h). The search for each block's scale and
// minimum is the usual one for these types: a grid of steps around the block's range, for each the least-squares scale
// and minimum of the rounded values, the best kept; errors weighted by the root mean square of the block plus the
// value's own size.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "quants.h"

namespace rqk {

inline uint16_t half_of(float f) { return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f),
    _MM_FROUND_TO_NEAREST_INT), 0); }

// one block of 32 as d q - m, q in 0..nmax, m >= 0: d returned
inline float fit32(const float* x, int nmax, float& m) {
  __m256 v[4], w[4];
  __m256 sq = _mm256_setzero_ps(), lo = _mm256_loadu_ps(x), hi = lo;
  for (int i = 0; i < 4; ++i) {
    v[i] = _mm256_loadu_ps(x + 8 * i);
    sq = _mm256_fmadd_ps(v[i], v[i], sq), lo = _mm256_min_ps(lo, v[i]), hi = _mm256_max_ps(hi, v[i]);
  }
  alignas(32) float t[8];
  auto sum = [&](__m256 a) { _mm256_store_ps(t, a); return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]; };
  _mm256_store_ps(t, lo);
  float mn = *std::min_element(t, t + 8);
  _mm256_store_ps(t, hi);
  const float mx = *std::max_element(t, t + 8);
  const float rms = std::sqrt(sum(sq) / 32.0f);
  mn = std::min(mn, 0.0f);
  if (mx <= mn) { m = -mn; return 0.0f; }
  const __m256 sgn = _mm256_set1_ps(-0.0f), av = _mm256_set1_ps(rms), top = _mm256_set1_ps((float)nmax), zero =
      _mm256_setzero_ps();
  __m256 sw = zero, sx = zero;
  for (int i = 0; i < 4; ++i) w[i] = _mm256_add_ps(av, _mm256_andnot_ps(sgn, v[i])), sw = _mm256_add_ps(sw, w[i]), sx =
      _mm256_fmadd_ps(w[i], v[i], sx);
  const float W = sum(sw), X = sum(sx);
  float best = 1e30f, bd = (mx - mn) / nmax, bm = mn;
  const __m256 vm = _mm256_set1_ps(mn);
  for (int s = 0; s <= 20; ++s) {
    const float id = (-0.5f + 0.1f * s + nmax) / (mx - mn);
    const __m256 vi = _mm256_set1_ps(id);
    __m256 l[4], a = zero, b = zero, c = zero;
    for (int i = 0; i < 4; ++i) {
      l[i] = _mm256_round_ps(_mm256_mul_ps(vi, _mm256_sub_ps(v[i], vm)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      l[i] = _mm256_max_ps(zero, _mm256_min_ps(top, l[i]));
      const __m256 wl = _mm256_mul_ps(w[i], l[i]);
      a = _mm256_add_ps(a, wl), b = _mm256_fmadd_ps(wl, l[i], b), c = _mm256_fmadd_ps(wl, v[i], c);
    }
    const float L = sum(a), L2 = sum(b), XL = sum(c), D = W * L2 - L * L;
    if (D <= 0) continue;
    float d = (W * XL - X * L) / D, mm = (L2 * X - L * XL) / D;
    if (mm > 0) mm = 0, d = XL / L2;
    __m256 e = zero;
    const __m256 vd = _mm256_set1_ps(d), v0 = _mm256_set1_ps(mm);
    for (int i = 0; i < 4; ++i) {
      const __m256 r = _mm256_sub_ps(_mm256_fmadd_ps(vd, l[i], v0), v[i]);
      e = _mm256_fmadd_ps(_mm256_mul_ps(w[i], r), r, e);
    }
    const float E = sum(e);
    if (E < best) best = E, bd = d, bm = mm;
  }
  m = -bm;
  return bd;
}
// one block of 16 as d q, q in -32..31
inline float fit16(const float* x) {
  float am = 0, mx = 0;
  for (int i = 0; i < 16; ++i) if (std::fabs(x[i]) > am) am = std::fabs(x[i]), mx = x[i];
  if (am < 1e-15f) return 0.0f;
  const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), lo = _mm256_set1_ps(-32.0f), hi =
      _mm256_set1_ps(31.0f);
  const __m256 w0 = _mm256_mul_ps(v0, v0), w1 = _mm256_mul_ps(v1, v1);
  alignas(32) float t[8];
  auto sum = [&](__m256 a) { _mm256_store_ps(t, a); return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7]; };
  float best = 0, d = 0;
  for (int s = -9; s <= 9; ++s) {
    const __m256 r = _mm256_set1_ps(-(32.0f + 0.1f * s) / mx);
    const __m256 a = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_round_ps(_mm256_mul_ps(r, v0), _MM_FROUND_TO_NEAREST_INT
        | _MM_FROUND_NO_EXC)));
    const __m256 b = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_round_ps(_mm256_mul_ps(r, v1), _MM_FROUND_TO_NEAREST_INT
        | _MM_FROUND_NO_EXC)));
    const float lx = sum(_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(w0, v0), a), _mm256_mul_ps(_mm256_mul_ps(w1, v1),
        b)));
    const float ll = sum(_mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(w0, a), a), _mm256_mul_ps(_mm256_mul_ps(w1, b), b)));
    if (ll > 0 && lx * lx > best * ll) best = lx * lx / ll, d = lx / ll;
  }
  return d;
}

// a superblock of 256 values; p: 144 (Q4_K), 176 (Q5_K) or 210 bytes (Q6_K)
inline void block(uint32_t type, const float* x, uint8_t* p) {
  if (type == GGML_Q6_K) {
    float d[16], mx = 0;
    for (int b = 0; b < 16; ++b) { d[b] = fit16(x + 16 * b); if (std::fabs(d[b]) > std::fabs(mx)) mx = d[b]; }
    memset(p, 0, 210);
    if (std::fabs(mx) < 1e-15f) return;
    const float is = -128.0f / mx;
    const uint16_t dh = half_of(1.0f / is);
    const float D = fp16_to_f32(dh);
    int8_t* sc = (int8_t*)(p + 192);
    uint8_t q[256];
    for (int b = 0; b < 16; ++b) {
      sc[b] = (int8_t)std::min(127, (int)std::lrintf(is * d[b]));
      const float s = D * sc[b], inv = s != 0 ? 1.0f / s : 0.0f;
      for (int i = 0; i < 16; ++i) q[16 * b + i] = (uint8_t)(std::clamp((int)std::lrintf(x[16 * b + i] * inv), -32, 31)
          + 32);
    }
    for (int j = 0; j < 2; ++j)
      for (int l = 0; l < 32; ++l) {
        const uint8_t a = q[128 * j + l], b = q[128 * j + 32 + l], c = q[128 * j + 64 + l], e = q[128 * j + 96 + l];
        p[64 * j + l] = (uint8_t)((a & 15) | (c & 15) << 4), p[64 * j + 32 + l] = (uint8_t)((b & 15) | (e & 15) << 4);
        p[128 + 32 * j + l] = (uint8_t)(a >> 4 | (b >> 4) << 2 | (c >> 4) << 4 | (e >> 4) << 6);
      }
    memcpy(p + 208, &dh, 2);
    return;
  }
  const bool q5 = type == GGML_Q5_K;
  const int nmax = q5 ? 31 : 15;
  float d[8], m[8], md = 0, mm = 0;
  for (int b = 0; b < 8; ++b) d[b] = fit32(x + 32 * b, nmax, m[b]), md = std::max(md, d[b]), mm = std::max(mm, m[b]);
  memset(p, 0, q5 ? 176 : 144);
  const float id = md > 0 ? 63.0f / md : 0.0f, im = mm > 0 ? 63.0f / mm : 0.0f;
  const uint16_t dh = half_of(md / 63.0f), mh = half_of(mm / 63.0f);
  memcpy(p, &dh, 2), memcpy(p + 2, &mh, 2);
  const float D = fp16_to_f32(dh), M = fp16_to_f32(mh);
  uint8_t* s = p + 4;
  uint8_t q[256];
  for (int b = 0; b < 8; ++b) {
    const int ls = std::clamp((int)std::lrintf(id * d[b]), 0, 63), lm = std::clamp((int)std::lrintf(im * m[b]), 0, 63);
    if (b < 4) s[b] |= (uint8_t)ls, s[b + 4] |= (uint8_t)lm;
    else s[b + 4] = (uint8_t)(ls & 15 | (lm & 15) << 4), s[b - 4] |= (uint8_t)((ls >> 4) << 6), s[b] |=
        (uint8_t)((lm >> 4) << 6);
    const float sd = D * ls, inv = sd > 0 ? 1.0f / sd : 0.0f, off = M * lm;
    for (int i = 0; i < 32; ++i) q[32 * b + i] = (uint8_t)std::clamp((int)std::lrintf((x[32 * b + i] + off) * inv), 0,
        nmax);
  }
  uint8_t *qh = p + 16, *qs = p + (q5 ? 48 : 16);
  for (int j = 0; j < 4; ++j)
    for (int l = 0; l < 32; ++l) {
      const uint8_t a = q[64 * j + l], b = q[64 * j + 32 + l];
      qs[32 * j + l] = (uint8_t)((a & 15) | (b & 15) << 4);
      if (q5) qh[l] |= (uint8_t)((a >> 4) << (2 * j) | (b >> 4) << (2 * j + 1));
    }
}

inline size_t row_bytes(uint32_t type, int K) { return (size_t)(K / 256) * (type == GGML_Q6_K ? 210 : type == GGML_Q5_K
    ? 176 : 144); }

// N rows of K values (a multiple of 256) of any type dequant_row reads, as `to`; *err2 / *sum2: the squared differences
// and the squares
inline std::vector<uint8_t> rows(uint32_t from, const uint8_t* data, size_t nbytes, int N, int K, uint32_t to,
    double* err2 = nullptr, double* sum2 = nullptr) {
  const size_t rb = nbytes / (size_t)N, ro = row_bytes(to, K);
  std::vector<uint8_t> out((size_t)N * ro);
  double e2 = 0, s2 = 0;
#pragma omp parallel reduction(+ : e2, s2)
  {
    std::vector<float> v((size_t)K), u((size_t)K);
#pragma omp for schedule(dynamic, 32)
    for (int n = 0; n < N; ++n) {
      dequant_row(from, data + (size_t)n * rb, K, v.data());
      for (int b = 0; b < K / 256; ++b) block(to, v.data() + 256 * b, out.data() + (size_t)n * ro + (size_t)b
          * (ro / (size_t)(K / 256)));
      if (err2) {
        dequant_row(to, out.data() + (size_t)n * ro, K, u.data());
        for (int i = 0; i < K; ++i) e2 += (double)(u[i] - v[i]) * (u[i] - v[i]), s2 += (double)v[i] * v[i];
      }
    }
  }
  if (err2) *err2 = e2, *sum2 = s2;
  return out;
}

}  // namespace rqk
