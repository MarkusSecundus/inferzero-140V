// A prompt chunk's attention on the matrix units with P and V in halves (ARC_ATTN_SW; Muse Glimmer on Xe2-LPG,
// zero/gemm/strategies/attn_sw.h; the search and the measurements: docs/glimmer-prefill-log.md). Laid out as
// attn_fx.cl:
// a thread has 8 query tokens of one head and takes the keys 32 at a time with the online softmax (log2 domain), all q
// heads of a K / V head in one core, so that its K and V are read once into the L1 cache for all of them. Different:
//  - attn_vh turns V once a chunk into halves, value times its key's scale, in the product's order;
//  - P goes into the product as the softmax leaves it, its lanes are the operand's keys: no rounding to 8 bits, no
//    packing, and the output adds up in the product itself.
// K, q, their scales and the ring as attn_q8 has them; win: the sliding window (0: every key before the row).
// vh [kv][nv blocks of 16 keys][HD / 16][8][16 dims][2 keys] halves. 16-lane XMX only (kernels/gemm/tile.h.cl in front)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#define DG (HD / 16)
#define KBL (4 * HD)  // (uints of a block of K, and of V's bytes)
#define hmad(a, b, acc) intel_sub_group_f16_f16_matrix_mad_k16((a), (b), (acc))

// blocks b0 .. b0 + n - 1 (slots of the ring) of every K / V head. grid (16 DG, n, nkv), local (16, 1, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_vh(__global const uint4* vq, __global const float* vsc, __global uint* vh, int nbc, int nv, int
    b0) {
  const int i = get_group_id(0), l = get_sub_group_local_id();
  const size_t kv = get_global_id(2), s = (b0 + get_global_id(1)) % nbc, b = kv * nbc + s;
  const char16 v = as_char16(vq[b * HD + 16 * i + l]);  // (dim 16 i + l of the block's 16 keys)
  // (a slot never written may hold anything: its scale 0, or a weight of 0 times it could still be no number)
  float16 sc = vload16(0, vsc + b * 16);
  sc = select((float16)(0.0f), sc, isfinite(sc));
  const half16 h = convert_half16(convert_float16(v) * sc);
  intel_sub_group_block_write8(vh + ((kv * nv + s) * DG + i) * 128, as_uint8(h));
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_sw(__global const char* qi, __global const float* qsc, __global const uint* kq, __global const
    float* ksc, __global const uint4* vq,
                      __global const float* vsc, int cap, int nh, int pos0, int M_valid, __global float* out, int
                          win, int nc_lo, int nc_hi,
                      __global const uint* vh, int nv) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), tg = sg % NT, hh = sg / NT;
  const int wt = (int)get_num_groups(0) - 1 - (int)get_group_id(0);  // (the latest tokens, the most keys, first)
  const int g = (int)get_group_id(1) / (HPG / NH), h = g * HPG + ((int)get_group_id(1) % (HPG / NH)) * NH + hh, m0
      = (wt * NT + tg) * 8;
  if (m0 >= M_valid) return;
  const int nrow = min(8, M_valid - m0), pfirst = pos0 + m0, plast = pos0 + m0 + nrow - 1, nbc = cap / 16;
  const size_t blk0 = (size_t)g * nbc, v0 = (size_t)g * nv;
  short8 qa[HD / 32];
  float8 qsv = 0.0f;
  int8 posv = -1;
  {
    __global const ushort* qr[8];
    float qs_[8];
    int ps_[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const bool act = r < nrow;
      qr[r] = (__global const ushort*)(qi + ((size_t)(m0 + (act ? r : 0)) * nh + h) * HD) + lane;
      qs_[r] = act ? qsc[(size_t)(m0 + r) * nh + h] * M_LOG2E_F : 0.0f, ps_[r] = act ? pfirst + r : -1;
    }
    qsv = (float8)(qs_[0], qs_[1], qs_[2], qs_[3], qs_[4], qs_[5], qs_[6], qs_[7]);
    posv = (int8)(ps_[0], ps_[1], ps_[2], ps_[3], ps_[4], ps_[5], ps_[6], ps_[7]);
#pragma unroll
    for (int kb = 0; kb < HD / 32; ++kb)
      qa[kb] = as_short8((ushort8)(qr[0][kb * 16], qr[1][kb * 16], qr[2][kb * 16], qr[3][kb * 16], qr[4][kb * 16],
          qr[5][kb * 16], qr[6][kb * 16], qr[7][kb * 16]));
  }
  const int8 lov = win > 0 ? posv - win + 1 : (int8)(0);
  const int wlast = win > 0 ? plast - win : -1, bl = plast / 16, nsp = plast / 32 + 1;
  float8 o[DG];
#pragma unroll
  for (int i = 0; i < DG; ++i) o[i] = 0.0f;
  float8 mx = -1e30f, lp = 0.0f;
  for (int s = win > 0 ? max(0, pfirst - win + 1) / 32 : 0; s < nsp; ++s) {
    const int k0 = 32 * s, b1 = min(2 * s + 1, bl);
    const size_t o0 = blk0 + (size_t)(2 * s % nbc), o1 = blk0 + (size_t)(b1 % nbc);
#ifdef PFS  // (the span PFS ahead into L1: K 4 KB, V 8 KB in pieces of 512 bytes, shared by the threads)
    if (s + PFS < nsp) {
      const size_t n0 = blk0 + (size_t)(2 * (s + PFS) % nbc), n1 = blk0 + (size_t)(min(2 * (s + PFS) + 1, bl) %
          nbc);
      for (int p = sg; p < 24; p += NT * NH) {
        const size_t nb = (p & 1) ? n1 : n0;
        const int q = p >> 1;
        if (q < 4) intel_sub_group_block_prefetch_ui8(kq + nb * KBL + q * 128);
        else intel_sub_group_block_prefetch_ui8(vh + ((nb - blk0 + v0) * DG + q - 4) * 128);
      }
    }
#endif
    int8 a0 = 0, a1 = 0;
#pragma unroll
    for (int kb = 0; kb < HD / 32; ++kb) {
      a0 = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kq + o0 * KBL + kb * 128)), a0);
      a1 = tile_i8_r8(qa[kb], as_int8(intel_sub_group_block_read8(kq + o1 * KBL + kb * 128)), a1);
    }
    const float ks0 = as_float(intel_sub_group_block_read((__global const uint*)ksc + o0 * 16)), ks1 =
        as_float(intel_sub_group_block_read((__global const uint*)ksc + o1 * 16));
    float8 s0 = convert_float8(a0) * ks0 * qsv, s1 = convert_float8(a1) * ks1 * qsv;
    if (k0 + 31 > pfirst || b1 != 2 * s + 1) {
      s0 = select((float8)(-INFINITY), s0, (int8)(k0 + lane) <= posv);
      s1 = b1 == 2 * s + 1 ? select((float8)(-INFINITY), s1, (int8)(k0 + 16 + lane) <= posv) : (float8)(-INFINITY);
    }
    if (k0 <= wlast) {
      s0 = select((float8)(-INFINITY), s0, (int8)(k0 + lane) >= lov);
      s1 = select((float8)(-INFINITY), s1, (int8)(k0 + 16 + lane) >= lov);
    }
    const float8 tm = tile_rmax8(fmax(s0, s1));
    if (any(isgreater(tm, mx))) {  // (rare after the first spans)
      const float8 mn = fmax(mx, tm), corr = native_exp2(mx - mn);
      lp *= corr;
#pragma unroll
      for (int i = 0; i < DG; ++i) o[i] *= corr;
      mx = mn;
    }
    const float8 p0 = native_exp2(s0 - mx), p1 = native_exp2(s1 - mx);
    lp += p0 + p1;
    const short8 h0 = as_short8(convert_half8(p0)), h1 = as_short8(convert_half8(p1));
#pragma unroll
    for (int i = 0; i < DG; ++i) {
      o[i] = hmad(h0, as_int8(intel_sub_group_block_read8(vh + ((o0 - blk0 + v0) * DG + i) * 128)), o[i]);
      o[i] = hmad(h1, as_int8(intel_sub_group_block_read8(vh + ((o1 - blk0 + v0) * DG + i) * 128)), o[i]);
    }
  }
  const float8 inv = 1.0f / tile_rsum8(lp);
#pragma unroll
  for (int r = 0; r < 8; ++r)
    if (r < nrow) {
      __global uint* d = (__global uint*)out + ((size_t)(m0 + r) * nh + h) * HD;
      float8 y;
#pragma unroll
      for (int i = 0; i < 8; ++i) ((float*)&y)[i] = ((const float*)&o[i])[r] * ((const float*)&inv)[r];
#ifdef OHALF  // (the output as halves)
      intel_sub_group_block_write_us8((__global ushort*)out + ((size_t)(m0 + r) * nh + h) * HD,
                                      as_ushort8(convert_half8(y)));
#else
      intel_sub_group_block_write8(d, as_uint8(y));
#endif
    }
}
