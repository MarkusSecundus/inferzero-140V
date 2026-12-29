// The choice of blocks for a prompt chunk's sparse attention on Xe2's matrix units (Qwen4 on the Arc 140V, fast mode;
// ARC_QSA_XM, zero/gemm/strategies/attn_xm.h), instead of ops_flashnext.cl's qsa_score and qsa_select. A row's score
// for a block of 4 keys: the sum over the indexer's 4 heads of max(q . k, 0); a row keeps the QT blocks (512) with the
// largest. There the keys were read as floats for each 256 rows and every score five times: at 80,000 tokens 465 ms of
// a 4,096-token chunk. Here queries and keys are int8 with a scale each, made once a layer and chunk; the scores
// halves, 128 rows at a time, which stay in the last-level cache; the choice by counting, in registers, how many lie
// above 8 values at a time.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define QD 128

#ifdef QS_KEYS
// pk [block][QD] floats to k8 [block / 16][32 dims' step 4][8 words of 4 dims][16 blocks] int8, ks [block] scales. grid
// (blocks rounded up to 16), local 16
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

#ifdef QS_KEY1
// blocks b0 .. b0 + get_num_groups(0) - 1 of qs_keys' result (a token completes one every 4th time). grid (16 *
// blocks), local 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qs_key1(__global const float* pk, __global uint* k8, __global float* ks, int b0) {
  const int b = b0 + get_group_id(0), lane = get_sub_group_local_id();
  const float8 v = vload8(lane, pk + (size_t)b * QD), a = fabs(v);  // (a lane: two words of 4 dims)
  const float4 c = fmax(a.lo, a.hi);
  const float m = fmax(sub_group_reduce_max(fmax(fmax(c.x, c.y), fmax(c.z, c.w))), 1e-20f), r = 127.0f / m;
  __global uint* o = k8 + (size_t)(b / 16) * 512 + b % 16;
  const char8 q = convert_char8_rte(v * r);
  o[2 * lane * 16] = as_uint(q.lo), o[(2 * lane + 1) * 16] = as_uint(q.hi);
  if (lane == 0) ks[b] = m * (1.0f / 127.0f);
}
#endif

#ifdef QS_QUERY
// qx [row][4 heads][QD] floats to q8 [row / 2][step 4][2 rows x 4 heads][32] int8, qs [row / 2][16] scales (lanes 0 -
// 7). grid (rows / 2 * 16), local 16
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
    _Pragma("unroll") for (int s = 0; s < 4; ++s) intel_sub_group_block_write_uc2(q8 + ((size_t)t * 4 + s) * 256 + r
        * 32, (uchar2)(((const uchar*)&b)[2 * s], ((const uchar*)&b)[2 * s + 1]));
    sc = lane == r ? m * (1.0f / 127.0f) : sc;
  }
  intel_sub_group_block_write((__global uint*)qs + t * 16, as_uint(sc));
}
#endif

#ifdef QS_SCORE
// sc [row - r0][lds] halves (lds a multiple of 32). A thread holds 32 blocks' keys and goes through the rows, two at a
// time. 256 registers. grid (groups * 512), local 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qs_score(__global const uchar* q8, __global const float* qs, __global const uint* k8,
    __global const float* ks, __global ushort* sc, int r0, int R, int lds) {
  const int step = get_num_sub_groups() * get_num_groups(0);
  for (int vi = get_group_id(0) + get_sub_group_id() * get_num_groups(0); vi < lds / 32; vi += step) {
    int8 k[2][4];
    float kv[2];
    _Pragma("unroll") for (int c = 0; c < 2; ++c) {
      _Pragma("unroll") for (int s = 0; s < 4; ++s) k[c][s] = as_int8(intel_sub_group_block_read8(k8 + (size_t)(vi * 2
          + c) * 512 + s * 128));
      // (1 / sqrt(128))
      kv[c] = as_float(intel_sub_group_block_read((__global const uint*)ks + (vi * 2 + c) * 16)) * 0.08838834764831845f;
    }
    __attribute__((opencl_unroll_hint(1))) for (int t = r0 / 2; t < (r0 + R + 1) / 2; ++t) {
      int8 a[2] = {0, 0};
      _Pragma("unroll") for (int s = 0; s < 4; ++s) {
        const short8 q = as_short8(intel_sub_group_block_read_us8((__global const ushort*)(q8 + ((size_t)t * 4 + s)
            * 256)));
        a[0] = intel_sub_group_i8_i8_matrix_mad_k32(q, k[0][s], a[0]), a[1] = intel_sub_group_i8_i8_matrix_mad_k32(q,
            k[1][s], a[1]);
      }
      const float qv = as_float(intel_sub_group_block_read((__global const uint*)qs + t * 16));
      _Pragma("unroll") for (int r = 0; r < 2; ++r) {
        ushort2 o;
        _Pragma("unroll") for (int c = 0; c < 2; ++c) {
          float v = 0;
          _Pragma("unroll") for (int h = 0; h < 4; ++h) v = fma(convert_float(max(((const int*)&a[c])[r * 4 + h], 0)),
              sub_group_broadcast(qv, r * 4 + h), v);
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
// mask [row][qmw] words, bit b = block b: the QT visible blocks (nv of them, b < (pos + 1) / 4) with the largest
// scores, all when there are no more. The scores' bits sort as the values (all >= 0). The cut is narrowed down by
// counting the scores above 8 values at once, from two powers of two below the row's largest score (from 0 when too few
// lie there) to a step of 4 (0.2 - 0.4 % of a score); in that last step the lower blocks win. A work-group a row, its
// threads hold 128 VN scores each in registers and read them once: read again for each count, by one thread a row, they
// came from memory each time (20,000 blocks: 0.43 ms for 128 rows; so did a histogram, 0.69 ms). grid (R * 32 threads),
// local (32 threads), at most 32 threads
#ifndef VN
#define VN 20
#endif
// c - the number of components of v above cut, per lane, in 16 bits (from the compiler: twice the instructions, in 32
// bits)
#define QS_SUB(o, c, v, cut) __asm__ volatile("{\n" \
  ".decl QC v_type=G type=w num_elts=32 alias=<%1,0>\n.decl QO v_type=G type=w num_elts=32 alias=<%0,0>\n" \
  ".decl QV v_type=G type=w num_elts=128 alias=<%2,0>\n" \
  ".decl QX v_type=G type=w num_elts=1 alias=<%3,0>\n.decl QD v_type=G type=w num_elts=128 align=wordx32\n" \
  ".decl QM v_type=G type=w num_elts=32 align=wordx32\n" \
  "cmp.gt (M1_NM, 32) QD(0,0)<1> QV(0,0)<1;1,0> QX(0,0)<0;1,0>\n" \
  "cmp.gt (M1_NM, 32) QD(1,0)<1> QV(1,0)<1;1,0> QX(0,0)<0;1,0>\n" \
  "cmp.gt (M1_NM, 32) QD(2,0)<1> QV(2,0)<1;1,0> QX(0,0)<0;1,0>\n" \
  "cmp.gt (M1_NM, 32) QD(3,0)<1> QV(3,0)<1;1,0> QX(0,0)<0;1,0>\n" \
  "add3 (M1_NM, 32) QM(0,0)<1> QC(0,0)<1;1,0> QD(0,0)<1;1,0> QD(1,0)<1;1,0>\n" \
  "add3 (M1_NM, 32) QO(0,0)<1> QM(0,0)<1;1,0> QD(2,0)<1;1,0> QD(3,0)<1;1,0>\n}\n" \
  : "=rw"(o) : "rw"(c), "rw"(v), "rw"(cut));
#define EACHG(g) _Pragma("unroll") for (int g = 0; g < VN; ++g)
#define EACHV(j) _Pragma("unroll") for (int j = 0; j < 4; ++j)
#define EACH8(x) _Pragma("unroll") for (int x = 0; x < 8; ++x)
__attribute__((intel_reqd_sub_group_size(32)))
// -DQS_LIST (passes of 1 - 8 rows): also the row's tiles of 16 keys that hold a key it sees, tl [row][tls]: how many,
// then their numbers in order (as ops_flashnext.cl qsa_select -DQSA_LIST): the selected blocks' and the incomplete last
// block's. The threads cover block nv too
__kernel void qs_select(__global const ushort* sc, int lds, int r0, int pos0, int ntop, __global uint* mask, int qmw
#ifdef QS_LIST
                        , __global int* tl, int tls
#endif
                        ) {
  __local uint cn[8 * 32];
  const int i = get_group_id(0), nv = (pos0 + r0 + i + 1) / 4, nw = (nv + 31) / 32, t = get_sub_group_id(), nt =
      get_num_sub_groups(), b0 = t * VN * 128;
  const ushort lane = get_sub_group_local_id();
  __global const ushort* s = sc + (size_t)i * lds;
  __global uint* mk = mask + (size_t)(r0 + i) * qmw;
#ifdef QS_LIST
  uint4 sel[VN];
  EACHG(g) sel[g] = 0;
#endif
  if (nv <= ntop) {
    for (int w = t * 32 + lane; w < nw; w += nt * 32) mk[w] = w < nv / 32 ? ~0u : (1u << (nv % 32)) - 1u;
#ifdef QS_LIST
    EACHG(g) EACHV(j) { const int n = nv - (b0 + g * 128 + 32 * j); ((uint*)&sel[g])[j] = n >= 32 ? ~0u : n > 0 ? (1u
        << n) - 1u : 0u; }
#else
    return;
#endif
  } else {
  ushort4 v[VN];  // (past nv: 0, never above a cut)
  ushort tl = 0;
  EACHG(g) {
    const int b = b0 + g * 128;
    v[g] = 0;
    if (b < nv) {
      v[g] = intel_sub_group_block_read_us4(s + b);
      if (b + 128 > nv) EACHV(j) ((ushort*)&v[g])[j] = select((ushort)0, ((ushort*)&v[g])[j], (ushort)(b + 32 * j
          + lane < nv ? 0xFFFF : 0));
    }
    const ushort2 m = max(v[g].lo, v[g].hi);
    tl = max(tl, max(m.x, m.y));
  }
  const int top = work_group_reduce_max((int)tl);
  // (ntop scores or more lie above lo, fewer, `above`, above lo + 8 st)
  int lo = max(top - 2048, 0), st = 256;
  uint above = 0;
  bool zeros = false;
  for (int pass = 0; pass < 8; ++pass) {
    uint n[8], mine = 0;
    EACH8(x) {
      const short cut = (short)(lo + st * x);
      short c = 0;
      EACHG(g) { short o; QS_SUB(o, c, v[g], cut) c = o; }
      const uint q = sub_group_reduce_add(-(int)c);
      mine = lane == x ? q : mine;
    }
    if (lane < 8) cn[lane * 32 + t] = mine;
    barrier(CLK_LOCAL_MEM_FENCE);
    EACH8(x) { const uint a = intel_sub_group_block_read(cn + x * 32); n[x] = sub_group_reduce_add(lane < nt ? a : 0u);
        }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n[0] < (uint)ntop) {
      if (lo == 0) {  // (fewer than ntop scores above 0: blocks of score 0 fill the rest)
        zeros = true, above = n[0], st = 0;
        break;
      }
      lo = 0, st = 4096, above = 0;  // (too few in the two powers of two: the whole range)
      continue;
    }
    int x = 0;
    _Pragma("unroll") for (int y = 1; y < 8; ++y) x += n[y] >= (uint)ntop ? 1 : 0;
    above = x == 0 ? n[1] : x == 1 ? n[2] : x == 2 ? n[3] : x == 3 ? n[4] : x == 4 ? n[5] : x == 5 ? n[6] : x == 6
        ? n[7] : above;
    lo += st * x;
    if (st == 4) break;
    st = max(st / 8, 4);
  }
  const ushort hi = (ushort)min(lo + st, 65535), low = (ushort)lo;
#define INSIDE(g) (short4)(b0 + g * 128 + lane < nv ? -1 : 0, b0 + g * 128 + 32 + lane < nv ? -1 : 0, b0 + g * 128 \
    + 64 + lane < nv ? -1 : 0, b0 + g * 128 + 96 + lane < nv ? -1 : 0)
  // the last step's blocks: how many the threads before this one hold
  uint q = 0;
  if (zeros) {
    short4 c = 0;
    EACHG(g) c += (v[g] == (ushort4)0) & INSIDE(g);
    q = sub_group_reduce_add(-(int)(short)(c.x + c.y + c.z + c.w));
  } else {
    short4 c = 0;
    EACHG(g) c += (v[g] > (ushort4)low) & (v[g] <= (ushort4)hi);
    q = sub_group_reduce_add(-(int)(short)(c.x + c.y + c.z + c.w));
  }
  if (lane == 0) cn[t] = q;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint a = intel_sub_group_block_read(cn), before = sub_group_reduce_add(lane < t ? a : 0u), left = (uint)ntop
      - min(above, (uint)ntop);
  uint need = left - min(before, left);
  EACHG(g) {
    const int b = b0 + g * 128;
    if (b < nv) {
      uint4 o = 0;
      const short4 over = v[g] > (ushort4)hi, at = zeros ? (v[g] == (ushort4)0) & INSIDE(g)
          : (v[g] > (ushort4)low) & (v[g] <= (ushort4)hi);
      EACHV(j) {
        uint m = sub_group_ballot(((const short*)&over)[j] != 0).x;
        if (need) {
          uint e = sub_group_ballot(((const short*)&at)[j] != 0).x, n = popcount(e);
          while (n > need) e &= ~(0x80000000u >> clz(e)), --n;
          m |= e, need -= n;
        }
        ((uint*)&o)[j] = m;
      }
#ifdef QS_LIST
      sel[g] = o;
#endif
      if (b + 128 <= nw * 32) { if (lane == 0) vstore4(o, 0, mk + b / 32); }
      else if (lane < 4 && b / 32 + lane < nw) mk[b / 32 + lane] = lane == 0 ? o.x : lane == 1 ? o.y : o.z;
    }
  }
  }
#ifdef QS_LIST
  __global int* trow = tl + (size_t)(r0 + i) * tls;
  ushort seen[VN];
  uint cnt = 0;
  EACHG(g) {  // (128 blocks = 32 tiles, a lane each)
    const int d = nv - (b0 + g * 128);
    // (the incomplete block, always seen)
    if ((pos0 + r0 + i + 1) % 4 && d >= 0 && d < 128) ((uint*)&sel[g])[d / 32] |= 1u << (d % 32);
    const uint4 o = sel[g];
    const uint w = lane < 8 ? o.x : lane < 16 ? o.y : lane < 24 ? o.z : o.w;
    seen[g] = ((w >> (4 * (lane % 8))) & 15u) != 0;
    cnt += sub_group_reduce_add((uint)seen[g]);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0) cn[t] = cnt;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cs = intel_sub_group_block_read(cn);
  uint at = 1 + sub_group_reduce_add(lane < t ? cs : 0u);
  if (t == 0) { const uint all = sub_group_reduce_add(lane < nt ? cs : 0u); if (lane == 0) trow[0] = (int)all; }
  EACHG(g) {
    const uint to = at + sub_group_scan_exclusive_add((uint)seen[g]);
    if (seen[g]) trow[to] = (b0 + g * 128) / 4 + lane;
    at += sub_group_reduce_add((uint)seen[g]);
  }
#endif
}
#endif
