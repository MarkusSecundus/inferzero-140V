// The choice of blocks for a prompt chunk's sparse attention on Xe2's matrix units (Qwen4 on the Arc 140V, fast mode; ARC_QSA_XM,
// zero/xe2/engine_attn_xm.h), instead of ops_flashnext.cl's qsa_score_x and qsa_select. A row's score for a block of 4 keys: the sum over the
// indexer's 4 heads of max(q . k, 0); a row keeps the QT blocks (512) with the largest. There the keys were read as floats for each 256 rows and
// every score five times: at 80,000 tokens 465 ms of a 4,096-token chunk. Here queries and keys are int8 with a scale each, made once a layer and chunk;
// the scores halves, 128 rows at a time, which stay in the last-level cache; the choice a maximum, one histogram and one pass for the bits.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define QD 128

#ifdef QS_KEYS
// pk [block][QD] floats to k8 [block / 16][32 dims' step 4][8 words of 4 dims][16 blocks] int8, ks [block] scales. grid (blocks rounded up to 16), local 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qs_keys(__global const float* pk, __global uint* k8, __global float* ks, int nb) {
  const int b = get_global_id(0);
  __global const float* p = pk + (size_t)min(b, nb - 1) * QD;
  float8 v[16];
  float m = 1e-20f;
  _Pragma("unroll") for (int i = 0; i < 16; ++i) {
    v[i] = vload8(i, p);
    const float8 a = fabs(v[i]);
    const float4 c = fmax(a.lo, a.hi);
    m = fmax(m, fmax(fmax(c.x, c.y), fmax(c.z, c.w)));
  }
  const float r = 127.0f / m;
  intel_sub_group_block_write((__global uint*)ks + b / 16 * 16, as_uint(m * (1.0f / 127.0f)));
  _Pragma("unroll") for (int s = 0; s < 4; ++s) {
    uint8 w;
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {
      const char8 c = convert_char8_rte(v[4 * s + j] * r);
      ((uint*)&w)[2 * j] = as_uint(c.lo), ((uint*)&w)[2 * j + 1] = as_uint(c.hi);
    }
    intel_sub_group_block_write8(k8 + (size_t)(b / 16) * 512 + s * 128, w);
  }
}
#endif

#ifdef QS_QUERY
// qx [row][4 heads][QD] floats to q8 [row / 2][step 4][2 rows x 4 heads][32] int8, qs [row / 2][16] scales (lanes 0 - 7). grid (rows / 2 * 16), local 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qs_query(__global const float* qx, __global uchar* q8, __global float* qs, int T) {
  const int t = get_group_id(0), lane = get_sub_group_local_id();
  float sc = 0;
  _Pragma("unroll") for (int r = 0; r < 8; ++r) {
    const int mr = min(t * 8 + r, T * 4 - 1);
    const float8 v = as_float8(intel_sub_group_block_read8((__global const uint*)qx + (size_t)mr * QD));
    const float8 a = fabs(v);
    const float4 c = fmax(a.lo, a.hi);
    const float m = fmax(sub_group_reduce_max(fmax(fmax(c.x, c.y), fmax(c.z, c.w))), 1e-20f);
    const uchar8 b = as_uchar8(convert_char8_rte(v * (127.0f / m)));
    _Pragma("unroll") for (int s = 0; s < 4; ++s) intel_sub_group_block_write_uc2(q8 + ((size_t)t * 4 + s) * 256 + r * 32, (uchar2)(((const uchar*)&b)[2 * s], ((const uchar*)&b)[2 * s + 1]));
    sc = lane == r ? m * (1.0f / 127.0f) : sc;
  }
  intel_sub_group_block_write((__global uint*)qs + t * 16, as_uint(sc));
}
#endif

#ifdef QS_SCORE
// sc [row - r0][lds] halves (lds a multiple of 32). A thread holds 32 blocks' keys and goes through the rows, two at a time. 256 registers.
// grid (groups * 512), local 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qs_score(__global const uchar* q8, __global const float* qs, __global const uint* k8, __global const float* ks, __global ushort* sc, int r0, int R, int lds) {
  const int step = get_num_sub_groups() * get_num_groups(0);
  for (int vi = get_group_id(0) + get_sub_group_id() * get_num_groups(0); vi < lds / 32; vi += step) {
    int8 k[2][4];
    float kv[2];
    _Pragma("unroll") for (int c = 0; c < 2; ++c) {
      _Pragma("unroll") for (int s = 0; s < 4; ++s) k[c][s] = as_int8(intel_sub_group_block_read8(k8 + (size_t)(vi * 2 + c) * 512 + s * 128));
      kv[c] = as_float(intel_sub_group_block_read((__global const uint*)ks + (vi * 2 + c) * 16)) * 0.08838834764831845f;  // (1 / sqrt(128))
    }
    __attribute__((opencl_unroll_hint(1))) for (int t = r0 / 2; t < (r0 + R + 1) / 2; ++t) {
      int8 a[2] = {0, 0};
      _Pragma("unroll") for (int s = 0; s < 4; ++s) {
        const short8 q = as_short8(intel_sub_group_block_read_us8((__global const ushort*)(q8 + ((size_t)t * 4 + s) * 256)));
        a[0] = intel_sub_group_i8_i8_matrix_mad_k32(q, k[0][s], a[0]), a[1] = intel_sub_group_i8_i8_matrix_mad_k32(q, k[1][s], a[1]);
      }
      const float qv = as_float(intel_sub_group_block_read((__global const uint*)qs + t * 16));
      _Pragma("unroll") for (int r = 0; r < 2; ++r) {
        ushort2 o;
        _Pragma("unroll") for (int c = 0; c < 2; ++c) {
          float v = 0;
          _Pragma("unroll") for (int h = 0; h < 4; ++h) v = fma(convert_float(max(((const int*)&a[c])[r * 4 + h], 0)), sub_group_broadcast(qv, r * 4 + h), v);
          ((ushort*)&o)[c] = as_ushort(convert_half(v * kv[c]));
        }
        const int m = t * 2 + r - r0;
        if (m >= 0 && m < R) intel_sub_group_block_write_us2(sc + (size_t)m * lds + vi * 32, o);
      }
    }
  }
}
#endif

#ifdef QS_SELECT
// mask [row][qmw] words, bit b = block b: the QT visible blocks (nv of them, b < (pos + 1) / 4) with the largest scores, all when there are no more. The
// scores' bits sort as the values (all >= 0): a histogram of the two powers of two below the row's largest (steps of 0.2 %), of all of them
// when too few lie there; in the step the cut falls into the lower blocks win. A thread a row. grid (16 * R), local 16
#define BINS 1024
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qs_select(__global const ushort* sc, int lds, int r0, int pos0, int ntop, __global uint* mask, int qmw) {
  __local uint hist[BINS];
  const int i = get_group_id(0), lane = get_sub_group_local_id(), nv = (pos0 + r0 + i + 1) / 4, nw = (nv + 31) / 32;
  __global const ushort* s = sc + (size_t)i * lds;
  __global uint* mk = mask + (size_t)(r0 + i) * qmw;
  if (nv <= ntop) {
    for (int w = lane; w < nw; w += 16) mk[w] = w < nv / 32 ? ~0u : (1u << (nv % 32)) - 1u;
    return;
  }
  int top = 0;
  for (int b = 0; b < nv; b += 128) {
    const ushort8 v = intel_sub_group_block_read_us8(s + b);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) top = max(top, b + 16 * j + lane < nv ? (int)((const ushort*)&v)[j] : 0);
  }
  top = sub_group_reduce_max(top);
  int sh = 1, base = max(top - 2 * BINS + 1, 0), cut = 0;
  uint above = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int b = 0; b < BINS; b += 128) intel_sub_group_block_write8(hist + b, (uint8)0);
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = 0; b < nv; b += 128) {
      const ushort8 v = intel_sub_group_block_read_us8(s + b);
      _Pragma("unroll") for (int j = 0; j < 8; ++j) {
        const int x = ((int)((const ushort*)&v)[j] - base) >> sh;
        if (x >= 0 && b + 16 * j + lane < nv) atomic_inc(&hist[min(x, BINS - 1)]);
      }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    above = 0, cut = -1;
    for (int g = BINS - 16; g >= 0; g -= 16) {  // (from the top bins down: the 16 the QT-th block lies in, then its bin)
      const uint h = intel_sub_group_block_read(hist + g), n = sub_group_reduce_add(h);
      if (above + n >= (uint)ntop) {
        const uint up = n - sub_group_scan_inclusive_add(h);  // (in this group's higher bins)
        const bool here = above + up < (uint)ntop && above + up + h >= (uint)ntop;
        cut = g + sub_group_reduce_max(here ? lane : -1);
        above += sub_group_reduce_add(here ? up : 0u);
        break;
      }
      above += n;
    }
    if (cut >= 0) break;
    sh = 5, base = 0;  // (too few there: every score, steps of 3 %)
  }
  uint need = (uint)ntop - above;  // (of the cut's step)
  for (int w0 = 0; w0 < nw; w0 += 4) {
    uint4 bits = 0;
    const ushort8 v = intel_sub_group_block_read_us8(s + w0 * 32);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      const int b = w0 * 32 + 16 * j + lane, x = b < nv ? min(((int)((const ushort*)&v)[j] - base) >> sh, BINS - 1) : -1;
      bool take = x > cut;
      if (sub_group_any(x == cut) && need > 0) {
        const uint e = x == cut, n = sub_group_scan_exclusive_add(e);
        const bool t = e && n < need;
        take |= t, need -= sub_group_reduce_add((uint)t);
      }
      ((uint*)&bits)[j / 2] |= sub_group_reduce_add(take ? 1u << (lane + 16 * (j % 2)) : 0u);
    }
    if (lane < 4 && w0 + lane < nw) mk[w0 + lane] = lane == 0 ? bits.x : lane == 1 ? bits.y : lane == 2 ? bits.z : bits.w;
  }
}
#endif
