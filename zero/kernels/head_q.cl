// The output head in two steps (zero/engine_headq.h, ARC_HEAD2): every token scored by a copy of the head with 2 bits
// a weight, the best ones again from the file's Q6_K rows with the float input. The head is the largest matrix a
// token reads (Qwen4: 418 MB of 2,605); what the sampler takes are a few of its 248,320 logits. The copy (127 MB) is
// rotated (rot.cl, in front of this file: a Walsh-Hadamard transform of blocks of HB values), so its rows' values are
// near a normal distribution and four levels (-3, -1, 1, 3 times a scale a row) hold them; its scores are off by ~0.3
// of the logits' own spread, far less than what separates a likely token from the many. Tokens outside the exact ones
// keep their coarse scores. The drafts' head has one bit a weight (BITS 1), the signs alone. The rotated codes and
// the estimate of a score from them are a known method of vector search, RaBitQ: Jianyang Gao and Cheng Long, 2024,
// https://arxiv.org/abs/2405.12497 (what is theirs and what is ours: zero/engine_headq.h).
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef K
#define K 2048
#endif
#define BINS 1024  // (of an eighth, from -64)
#ifndef BITS
#define BITS 2     // (a weight's in the copy; 1: its sign, the drafts' head: hq_in's values then lie by 32, not by 16)
#endif

// x [t][K] floats, rotated, as int8 with one scale (as [t]) and their sum (sa [t]); a word holds values w * 16 + j + 4
// b in byte b, w * 4 + j its place: what the four codes at bits 2 j + 8 b of a weights' word meet. grid (16 * K / HB,
// T), local (16 * K / HB, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_in(__global const float* x, __global uchar* qa, __global float* as, __global int* sa, __global uint* n,
    __global uint* hist) {
  const int t = get_group_id(1), bk = get_sub_group_id(), l = get_sub_group_local_id();
  float v[ROT_NV];
  __global const float* p = x + (size_t)t * K + bk * HB + 4 * l;
  _Pragma("unroll") for (int r = 0; r < ROT_NV / 4; ++r) {
    const float4 f = vload4(0, p + 64 * r);
    v[4 * r] = f.s0, v[4 * r + 1] = f.s1, v[4 * r + 2] = f.s2, v[4 * r + 3] = f.s3;
  }
  rot_block(v);
  const float m = fmax(work_group_reduce_max(rot_amax(v)), 1e-30f), r = 127.0f / m;
  int s = 0;
  __global uchar* o = qa + (size_t)t * K + bk * HB;
  // (value 64 (i / 4) + 4 l + i % 4: word 16 (i / 4) + 4 (l / 4) + i % 4, byte l % 4)
  _Pragma("unroll") for (int i = 0; i < ROT_NV; ++i) {
    const int q = convert_int_rte(v[i] * r);
    s += q;
#if BITS == 1  // (a word holds values w * 32 + j + 8 b in byte b, w * 8 + j its place)
    o[(i / 4) * 64 + (l / 8) * 32 + ((l % 2) * 4 + i % 4) * 4 + l % 8 / 2] = (uchar)(q & 255);
#else
    o[(i / 4) * 64 + (l / 4) * 16 + (i % 4) * 4 + l % 4] = (uchar)(q & 255);
#endif
  }
  s = work_group_reduce_add(s);
  if (bk == 0 && l == 0) as[t] = rot_scale(m), sa[t] = s, n[t] = 0;
  for (int i = get_local_id(0); i < BINS; i += get_local_size(0)) hist[t * BINS + i] = 0;  // (hq_score adds to it)
}

// lg [t][V] = the coarse logits, hist [t][BINS] added to. w2 [16 rows][K / 16 words][16]: a word 16 codes c of 2
// bits, value 2 c - 3 (BITS 1: [K / 32 words], 32 of one bit, 2 c - 1); rs: the rows' scales. grid (groups * L),
// local L; NT: rows of input
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_score(__global const uint* w2, __global const float* rs, __global const uint* qa,
    __global const float* as, __global const int* sa,
                       __global float* lg, __global uint* hist, int V) {
  __local uint lh[NT * BINS];
  const int L = get_local_size(0), nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id();
  for (int i = get_local_id(0); i < NT * BINS; i += L) lh[i] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  float at[NT], st[NT];
  _Pragma("unroll") for (int t = 0; t < NT; ++t)
    at[t] = 2.0f * as[t], st[t] = (BITS == 1 ? 0.5f : 1.5f) * sa[t];  // (a code c is 2 c - 1 or 2 c - 3)
  for (int g = get_group_id(0) + get_sub_group_id() * ng; g < V / 16; g += ng * nsg) {
    int acc[NT];
    _Pragma("unroll") for (int t = 0; t < NT; ++t) acc[t] = 0;
#if BITS == 1
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < K / 256; ++c) {
      const uint8 w = intel_sub_group_block_read8(w2 + ((size_t)g * (K / 256) + c) * 128);
      uint4 a[NT];
      _Pragma("unroll") for (int t = 0; t < NT; ++t) a[t] = intel_sub_group_block_read4(qa + t * (K / 4) + c * 64);
      _Pragma("unroll") for (int i = 0; i < 8; ++i)
        _Pragma("unroll") for (int j = 0; j < 8; ++j) {
          const uint u = (((uint*)&w)[i] >> j) & 0x01010101u;
          _Pragma("unroll") for (int t = 0; t < NT; ++t)
            acc[t] += dot_4x8packed_us_int(u, sub_group_broadcast(((uint*)&a[t])[i / 2], (i % 2) * 8 + j));
        }
    }
#else
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < K / 128; ++c) {
      const uint8 w = intel_sub_group_block_read8(w2 + ((size_t)g * (K / 128) + c) * 128);
      uint2 a[NT];
      _Pragma("unroll") for (int t = 0; t < NT; ++t) a[t] = intel_sub_group_block_read2(qa + t * (K / 4) + c * 32);
      _Pragma("unroll") for (int i = 0; i < 8; ++i)
        _Pragma("unroll") for (int j = 0; j < 4; ++j) {
          const uint u = (((uint*)&w)[i] >> (2 * j)) & 0x03030303u;
          _Pragma("unroll") for (int t = 0; t < NT; ++t) acc[t] += dot_4x8packed_us_int(u,
              sub_group_broadcast(((uint*)&a[t])[i / 4], (i % 4) * 4 + j));
        }
    }
#endif
    const float r = as_float(intel_sub_group_block_read((__global const uint*)rs + g * 16));
    _Pragma("unroll") for (int t = 0; t < NT; ++t) {
      const float z = (convert_float(acc[t]) - st[t]) * (at[t] * r);
      intel_sub_group_block_write((__global uint*)lg + (size_t)t * V + g * 16, as_uint(z));
      atomic_inc(&lh[t * BINS + clamp(convert_int((z + 64.0f) * 8.0f), 0, BINS - 1)]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int i = get_local_id(0); i < NT * BINS; i += L) if (lh[i]) atomic_add(&hist[i], lh[i]);
}

// the tokens of the highest bins, at most MX a row: id [t][MX], n [t]. grid (groups * L, NT), local (L, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_pick(__global const float* lg, __global uint* hist, __global int* id, __global volatile uint* n,
    int V) {
  const int t = get_group_id(1), li = get_local_id(0), L = get_local_size(0);
  __local int cut;
  __local uint lh[BINS];
  for (int i = li; i < BINS; i += L) lh[i] = hist[t * BINS + i];
  barrier(CLK_LOCAL_MEM_FENCE);
  // (the lowest bin b with no more than MX values from it up, at least 1: 16 bins at a time from the top, then inside
  //  those)
  if (get_sub_group_id() == 0) {
    uint s = 0;
    int at = 0;
    for (int b = BINS / 16 - 1; b >= 0; --b) {
      const uint v = intel_sub_group_block_read(lh + b * 16), q = sub_group_reduce_add(v);
      if (s + q > MX || b == 0) {
        const uint up = s + q - sub_group_scan_exclusive_add(v);  // (from this lane's bin up)
        at = b * 16 + sub_group_reduce_max(up > MX ? (int)get_sub_group_local_id() : 0);
        break;
      }
      s += q;
    }
    if (li == 0) cut = at + 1;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float c = cut * 0.125f - 64.0f;  // (bin b: from b / 8 - 64 up; the last bin all above it)
  for (int g = get_group_id(0) * (L / 16) + get_sub_group_id(); g < V / 128; g += get_num_groups(0) * (L / 16)) {
    const float8 z = as_float8(intel_sub_group_block_read8((__global const uint*)lg + (size_t)t * V + g * 128));
    _Pragma("unroll") for (int i = 0; i < 8; ++i)
      if (((float*)&z)[i] >= c) {
        const uint at = atomic_inc(&n[t]);
        if (at < MX) id[t * MX + at] = g * 128 + i * 16 + get_sub_group_local_id();
      }
  }
}

// the picked tokens' exact logits: row . x [t][K] floats from the Q6_K rows (216 bytes for 256 values: low nibbles,
// upper pairs of bits, 16 scales, d), into lg; LIST (one row of input): lg [MX][2] = the score, the token (-1: no
// such candidate). grid (16 * MX, NT), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hq_exact(__global const uchar* w, __global const float* x, __global const int* id, __global const uint* n,
    __global float* lg, int V) {
  const int t = get_group_id(1), i = get_group_id(0), l = get_sub_group_local_id();
  if (i >= min((int)n[t], MX)) {
#ifdef LIST
    if (l == 0) vstore2((float2)(0.0f, as_float(-1)), i, lg);
#endif
    return;
  }
  const int row = id[t * MX + i];
  __global const uchar* p = w + (size_t)row * (K / 256) * 216;
  __global const uint* xp = (__global const uint*)x + (size_t)t * K;
  float s = 0;
  _Pragma("unroll") for (int b = 0; b < K / 256; ++b, p += 216, xp += 256) {
    const uchar8 lo = intel_sub_group_block_read_uc8(p);       // (nibbles 128 bytes)
    const uchar4 hi = intel_sub_group_block_read_uc4(p + 128);
    const float sc = convert_float(as_char(intel_sub_group_block_read_uc(p + 192)));  // (lane: the scale of 16 values)
    float r = 0;
    _Pragma("unroll") for (int h = 0; h < 2; ++h) {
      const float8 xv = as_float8(intel_sub_group_block_read8(xp + h * 128));
      _Pragma("unroll") for (int q = 0; q < 4; ++q) _Pragma("unroll") for (int e = 0; e < 2; ++e) {
        const uint a = ((uchar*)&lo)[h * 4 + (q & 1) * 2 + e], c = ((uchar*)&hi)[h * 2 + e];
        const int v = (int)(((a >> (q >= 2 ? 4 : 0)) & 15) | (((c >> (2 * q)) & 3) << 4)) - 32;
        r += convert_float(v) * ((float*)&xv)[q * 2 + e] * sub_group_broadcast(sc, h * 8 + q * 2 + e);
      }
    }
    s += r * vload_half(0, (__global const half*)(p + 208));
  }
  s = sub_group_reduce_add(s);
#ifdef LIST
  if (l == 0) vstore2((float2)(s, as_float(row)), i, lg);
#else
  if (l == 0) lg[(size_t)t * V + row] = s;
#endif
}
