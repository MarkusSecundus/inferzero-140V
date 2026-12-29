// The attention of a check of 2 - 4 rows of drafts where a row sees chosen key blocks only (Qwen4 on Xe2-LPG, fast
// mode, more than 4,096 tokens deep; zero/gemm/strategies/attn_xm.h ar_run, ARC_ATTN_JOIN). ops_attn.cl attn_decode
// takes one row a launch: the first reads 8 MB of keys and values a layer, the next find most of them in the cache but
// still take three quarters of its time; all four side by side were slower, each reading the same tile at once. Here a
// tile's keys and values are read once for all rows and heads, the products on the matrix units.
//  - ar_union: the tiles that any row sees as one list, each with the blocks of it that each row sees;
//  - ar_attn: a thread takes a share of that list for 16 pairs of (row, head) and half of the dims, with the online
//    softmax and the quantized weights of attn_decode; its partial sums go to attn_combine as before.
// The caches' layout: attn_prep's, 16 keys a tile, one scale a key: K [word of 4 dims][key], V [dim][16 keys' bytes].
// -DTR: rows, 2 or 4.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifdef AR_UNION
// mask [row][qmw]: a bit a block of 4 keys (qs_select). ul: how many tiles, then tile | the rows' blocks in it << (16 +
// 4 row), the incomplete block, if there is one, always seen, among them. A work-item takes 32 tiles; one work-group:
// grid = local = 32 * nw rounded up to 16 (nw words of 32 tiles, up to 512)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ar_union(__global const uint* mask, int qmw, int pos0, __global uint* ul) {
  const int i = get_local_id(0);
  uint4 m[TR];  // (128 blocks of each row)
  _Pragma("unroll") for (int r = 0; r < TR; ++r) {
    m[r] = i * 4 < qmw ? vload4(0, mask + (size_t)r * qmw + i * 4) : (uint4)0;
    const int nb = (pos0 + r + 1) / 4;
    // (words behind the row's last block hold whatever a longer conversation left there)
    _Pragma("unroll") for (int q = 0; q < 4; ++q) {
      const int x = i * 4 + q;
      if (x > nb / 32) ((uint*)&m[r])[q] = 0;
      // (no such block: at the context's end it would lie behind the caches)
      if (x == nb / 32) ((uint*)&m[r])[q] = (((uint*)&m[r])[q] & ((1u << (nb % 32)) - 1u)) | ((pos0 + r + 1) % 4 ? 1u
          << (nb % 32) : 0u);
    }
  }
  uint w = 0;
  _Pragma("unroll") for (int q = 0; q < 4; ++q) {
    uint o = 0;
    _Pragma("unroll") for (int r = 0; r < TR; ++r) o |= ((const uint*)&m[r])[q];
    // (a tile's four bits into its first, then the eight of them side by side)
    o |= o >> 1, o |= o >> 2, o &= 0x11111111u;
    o = (o | o >> 3) & 0x03030303u, o = (o | o >> 6) & 0x000F000Fu, o = (o | o >> 12) & 0xFFu;
    w |= o << (8 * q);
  }
  const int c = popcount(w), at = work_group_scan_exclusive_add(c), all = work_group_reduce_add(c);
  if (i == 0) ul[0] = all;
  for (int k = 0; w; ++k) {
    const int t = ctz(w);
    w &= w - 1;
    uint e = i * 32 + t;
    _Pragma("unroll") for (int r = 0; r < TR; ++r) e |= ((((const uint*)&m[r])[t / 8] >> (t % 8 * 4)) & 15u) << (16 + 4
        * r);
    ul[1 + at + k] = e;
  }
}
#endif

#ifdef AR_ATTN
#define HD 256
#define HPG 8
#define RH 16             // (pairs of row and head a thread)
#define HG (RH / TR)      // (heads)
#define NHG (HPG / HG)    // (groups of heads)
#define DPT 8             // (16s of dims: half of the 256)
#define LSG (NHG * 2)     // (sub-groups a work-group: one share of the list for one kv head)
#define EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); ++i)
// eight rows of 32 int8 (a) by 8 words of 16 keys (w), onto c / eight rows of 32 uint8 (p) by the words of 16 dims of
// two tiles (v), from nothing
#define AR_QK(c, a, \
    w) __asm__ \
    volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n" \
             ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
  "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n}\n" : "+rw"(c) : "rw"(a), "rw"(w));
#define AR_PV(c, p, \
    v) __asm__ \
    volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%1,0>\n" \
             ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
  "dpas.s8.u8.8.8 (M1_NM, 16) %0.0 %%null.0 WU.0 AL(0,0)\n}\n" : "=rw"(c) : "rw"(p), "rw"(v));
#define AR_K(k, a) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" : "=rw"(k) : "rw"((ulong)(a)));
#define AR_V(v, a, at) __asm__ volatile("lsc_load.ugm (M1_NM, 16) %0:d32x4 flat[%1+" at "]:a64\n" : "=rw"(v) : "rw"(a));
// two rows' halves of 16 bytes as one of 32
inline ushort ar_pair(uchar lo, uchar hi) { ushort v;
    __asm__("{\n.decl PB v_type=G type=ub num_elts=32 alias=<%0,0>\nmov (M1_NM, 16) PB(0,0)<1> %1(0,0)<1;1,0>\n"
            "mov (M1_NM, 16) PB(0,16)<1> %2(0,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(lo), "rw"(hi)); return v; }
inline ushort ar_lo(uchar b) { ushort v;
    __asm__("{\n.decl PB v_type=G type=ub num_elts=32 alias=<%0,0>\n.decl PD v_type=G type=ud num_elts=8 alias=<%0,0>\n"
            "mov (M1_NM, 16) PB(0,0)<1> %1(0,0)<1;1,0>\nmov (M1_NM, 4) PD(0,4)<1> 0x0:ud\n}\n" : "=rw"(v) : "rw"(b));
        return v; }
inline ushort ar_hi(uchar b) { ushort v;
    __asm__("{\n.decl PB v_type=G type=ub num_elts=32 alias=<%0,0>\n.decl PD v_type=G type=ud num_elts=8 alias=<%0,0>\n"
            "mov (M1_NM, 16) PB(0,16)<1> %1(0,0)<1;1,0>\nmov (M1_NM, 4) PD(0,0)<1> 0x0:ud\n}\n" : "=rw"(v) : "rw"(b));
        return v; }
// Two threads work together, one for each half of the dims. Of two tiles each makes the scores and weights of one (for
// all of its 16 pairs) and leaves them in local memory; then each multiplies the weights of both with its dims' values,
// in one product, the weights of the two quantized by one bound.
// (Each with the scores of every tile: 105 us a layer; so with 8 pairs a thread and twice the threads: 166, the keys go
// twice as often through a core's load unit, which is the limit: 64 KB a tile against 40, 80,000 tokens deep,
// 2026-12-29)
// qi [row][nh][HD] int8, qsc [row][nh]; part [row][share][nh][HD + 2]: max, sum, the dims. grid (shares * LSG * 16, kv
// heads), local (LSG * 16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ar_attn(__global const uchar* qi, __global const float* qsc, __global const uint* kq,
    __global const float* ksc, __global const uint4* vq,
                      __global const float* vsc, int cap, int nh, int pos0, int T, __global float* part,
                          __global const uint* ul) {
  // (the queries as the products take them: [heads' group][8 rows][32 dims' piece][row][32 bytes])
  __local ushort qa[NHG * (RH / 8) * 8 * 128];
  __local uint xc[LSG * 32];                    // (a thread's largest scores and bounds of the values, by pair)
  __local ushort xp[LSG * 256];                 // (its weights [pair][32 bytes], its tile's half of them)
  const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), g = get_group_id(1), share = get_group_id(0), ns =
      get_num_groups(0);
  const int hg = sg / 2, dj = sg % 2, other = sg ^ 1;
  for (int i = sg; i < NHG * RH; i += LSG) {
    const int x = i % RH, m = min(x / HG, T - 1), h = g * HPG + i / RH * HG + x % HG;
    const uchar16 q = intel_sub_group_block_read_uc16(qi + ((size_t)m * nh + h) * HD);
    EACH(c, 8) intel_sub_group_block_write_us(qa + ((i / 8 * 8 + c) * 8 + i % 8) * 16, ar_pair(((const uchar*)&q)[2
        * c], ((const uchar*)&q)[2 * c + 1]));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int row = lane / HG;  // (vectors by pair: a lane each)
  const float qs = qsc[(size_t)min(row, T - 1) * nh + g * HPG + hg * HG + lane % HG] * M_LOG2E_F;
  float mx = -INFINITY, L = 0.0f, o[RH][DPT];
  EACH(x, RH) EACH(i, DPT) o[x][i] = 0.0f;
  const int n = ul[0], i0 = (int)((long)share * n / ns), i1 = (int)((long)(share + 1) * n / ns);
  __local const ushort* qp = qa + hg * (RH / 8) * 8 * 128;
  __attribute__((opencl_unroll_hint(1))) for (int i = i0; i < i1; i += 2) {
    // (no second tile: the first again, seen by nobody)
    const uint e0 = ul[1 + i], e1 = i + 1 < i1 ? ul[2 + i] : e0 & 0xFFFF;
    const uint e = dj ? e1 : e0;
    const int t = e & 0xFFFF;
    const size_t bg = (size_t)g * (cap / 16), b = bg + t;
    __global const uint* kp = kq + b * (HD / 4) * 16;
    const ulong va0 = (ulong)(vq + (bg + (e0 & 0xFFFF)) * HD + dj * (HD / 2) + lane), va1 = (ulong)(vq + (bg
        + (e1 & 0xFFFF)) * HD + dj * (HD / 2) + lane);
    int8 s[RH / 8];
    EACH(q, RH / 8) s[q] = 0;
    EACH(c, 8) {
      uint8 k;
      AR_K(k, kp + c * 128)
      EACH(q, RH / 8) {
        const ushort8 a = intel_sub_group_block_read_us8(qp + (q * 8 + c) * 128);
        AR_QK(s[q], a, k)
      }
    }
    const float ks = as_float(intel_sub_group_block_read((__global const uint*)ksc + b * 16)), vs =
        as_float(intel_sub_group_block_read((__global const uint*)vsc + b * 16));
    uint4 v0, v1;
    AR_V(v0, va0, "0x0") AR_V(v1, va1, "0x0")
    float vv[TR], vm = 0.0f, tm = -INFINITY;
    bool ok[TR];
    EACH(m, TR) {
      ok[m] = ((e >> (16 + 4 * m + lane / 4)) & 1u) && t * 16 + lane <= pos0 + m;
      vv[m] = ok[m] ? vs : 0.0f;
      const float z = sub_group_reduce_max(vv[m]);
      vm = row == m ? z : vm;
    }
    float sv[RH];
    EACH(x, RH) sv[x] = convert_float(((const int*)&s[x / 8])[x % 8]) * sub_group_broadcast(qs, x);
    EACH(x, RH) sv[x] = ok[x / HG] ? sv[x] * ks : -INFINITY;
    EACH(x, RH) { const float z = sub_group_reduce_max(sv[x]); tm = lane == x ? z : tm; }
    intel_sub_group_block_write2(xc + sg * 32, (uint2)(as_uint(tm), as_uint(vm)));
    barrier(CLK_LOCAL_MEM_FENCE);
    const float2 xo = as_float2(intel_sub_group_block_read2((__local const uint*)xc + other * 32));
    const float mn = fmax(fmax(mx, tm), xo.x);
    if (sub_group_any(mn > mx)) {  // (seldom after the first tiles)
      const float f = mn > mx ? native_exp2(mx - mn) : 1.0f;
      L *= f;
      EACH(x, RH) EACH(j, DPT) o[x][j] *= sub_group_broadcast(f, x);
      mx = mn;
    }
    // (the bound of weight times scale, of both tiles)
    const float pm = fmax(tm > -INFINITY ? native_exp2(tm - mx) * vm : 0.0f, xo.x > -INFINITY ? native_exp2(xo.x - mx)
        * xo.y : 0.0f);
    const float pf = 255.0f * native_recip(fmax(pm, 0x1p-100f)), pq = pm * (1.0f / 255.0f);
    EACH(x, RH) sv[x] = ok[x / HG] ? native_exp2(sv[x] - sub_group_broadcast(mx, x)) : 0.0f;
    EACH(x, RH) { const float z = sub_group_reduce_add(sv[x]); L += lane == x ? z : 0.0f; }
    EACH(x, RH) sv[x] *= vv[x / HG];
    ushort8 p[RH / 8];
    uchar c[RH];
    EACH(x, RH) c[x] = convert_uchar_sat_rte(sv[x] * sub_group_broadcast(pf, x));
    if (dj) { EACH(x, RH) ((ushort*)&p[x / 8])[x % 8] = ar_hi(c[x]); }
    else { EACH(x, RH) ((ushort*)&p[x / 8])[x % 8] = ar_lo(c[x]); }
    EACH(q, RH / 8) intel_sub_group_block_write_us8(xp + sg * 256 + q * 128, p[q]);
    barrier(CLK_LOCAL_MEM_FENCE);
    EACH(q, RH / 8) p[q] |= intel_sub_group_block_read_us8((__local const ushort*)xp + other * 256 + q * 128);
#define AR_DIMS(j, NEXT) { const uint8 w = (uint8)(v0, v1); NEXT \
      EACH(q, RH / 8) { \
        int8 r; \
        AR_PV(r, p[q], w) \
        EACH(x, 8) o[q * 8 + x][j] = fma(convert_float(((const int*)&r)[x]), sub_group_broadcast(pq, q * 8 + x), o[q \
            * 8 + x][j]); \
      } }
#define AR_NV(at) AR_V(v0, va0, at) AR_V(v1, va1, at)
    AR_DIMS(0, AR_NV("0x100")) AR_DIMS(1, AR_NV("0x200")) AR_DIMS(2, AR_NV("0x300")) AR_DIMS(3, AR_NV("0x400"))
    AR_DIMS(4, AR_NV("0x500")) AR_DIMS(5, AR_NV("0x600")) AR_DIMS(6, AR_NV("0x700")) AR_DIMS(7, )
  }
  intel_sub_group_block_write(xc + sg * 32, as_uint(L));
  barrier(CLK_LOCAL_MEM_FENCE);
  L += as_float(intel_sub_group_block_read((__local const uint*)xc + other * 32));
#define AR_PART(m, h) (part + (((size_t)(m) * ns + share) * nh + g * HPG + hg * HG + (h)) * (HD + 2))
  if (dj == 0 && row < T) AR_PART(row, lane % HG)[0] = mx, AR_PART(row, lane % HG)[1] = L;
  EACH(x, RH) if (x / HG < T) {
    float8 y;
    EACH(j, DPT) ((float*)&y)[j] = o[x][j];
    intel_sub_group_block_write8((__global uint*)AR_PART(x / HG, x % HG) + 2 + dj * (HD / 2), as_uint8(y));
  }
}
#endif
