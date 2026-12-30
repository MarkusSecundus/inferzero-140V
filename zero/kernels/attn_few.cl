// The attention of a small pass, 1 - 16 rows (one token, or a check of drafts), on the matrix units (ARC_ATTN_FEW;
// Muse Glimmer on Xe2-LPG, zero/gemm/strategies/attn_few.h; measurements: docs/glimmer-prefill-log.md). A thread has 8
// rows of one head. The keys, in pieces of 256 counted from key 0, are dealt out to NS partial sums, which a work-group
// makes with NST threads x NHW heads x NB blocks of 8 rows and then adds up itself. Which keys go into a sum, and every
// bound, follow from the row's own position: a row gives the same bits in a pass of any size. The arithmetic is
// attn_fx's: int8 scores, the online softmax 32 keys at a time in the log2 domain, P times V's scale in 8 bits against
// a bound a row.
// K, q, V, their scales and the ring as attn_q8 has them; win: the sliding window (0: every key before the row).
// part [group][row][head of the group][NS][HD + 2]: the largest score, the sum, the output not divided yet.
// grid (16 NST NHW NB, nkv HPG / NHW), local (16 NST NHW NB, 1). 16-lane XMX only (kernels/gemm/tile.h.cl in front)
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#define DG (HD / 16)
#define KBL (4 * HD)  // (uints of a block of 16 keys, K's and V's)
#define NS 8
#define PIECE 8  // (spans of 32 keys)
#define EACH8(M) M(0, s0) M(1, s1) M(2, s2) M(3, s3) M(4, s4) M(5, s5) M(6, s6) M(7, s7)

// the 8 rows' weights 0 .. 255 of 2 x 16 keys (a, b), rounded, as the product's operand: row r's 32 bytes at 32 r
#define PK1(r, S, x, off)                                                                                  \
  "rnde (M1_NM, 16) TF(0,0)<1> " S "(" #r ",0)<1;1,0>\nmov (M1_NM, 16) TB(0,0)<4> TF(0,0)<1;1,0>\n"        \
  "mov (M1_NM, 16) OB(" #x "," #off ")<1> TB(0,0)<16;4,4>\n"
#define PK2(r, x, off0, off1) PK1(r, "SA", x, off0) PK1(r, "SB", x, off1)
#define PACK(o, a, b)                                                                                      \
  {                                                                                                        \
    float t_;                                                                                              \
    __asm__ volatile("{\n.decl TF v_type=G type=f num_elts=16 alias=<%1,0>\n"                              \
                     ".decl TB v_type=G type=ub num_elts=64 alias=<%1,0>\n"                                \
                     ".decl OB v_type=G type=ub num_elts=256 alias=<%0,0>\n"                               \
                     ".decl SA v_type=G type=f num_elts=128 alias=<%2,0>\n"                                \
                     ".decl SB v_type=G type=f num_elts=128 alias=<%3,0>\n"                                \
                     PK2(0, 0, 0, 16) PK2(1, 0, 32, 48) PK2(2, 1, 0, 16) PK2(3, 1, 32, 48)                 \
                     PK2(4, 2, 0, 16) PK2(5, 2, 32, 48) PK2(6, 3, 0, 16) PK2(7, 3, 32, 48) "}\n"           \
                     : "=rw"(o), "=rw"(t_) : "rw"(a), "rw"(b));                                            \
  }

// -DTREE: a check of a tree of drafts. Row m, at position pos0 + tree[m], sees the keys before pos0 and those of its
// branch, tree[16 + 16 m + d] the row at depth d. The rows' keys lie in the cache one after the other from pos0 on;
// attn_tail lays the two blocks from pos0 / 16 on out for every row as they would be had its branch been decoded alone
// (tk, tks, tv, tvs [row][K / V head][2]), and those blocks are read here row by row: the same bits as decoded alone
// -DSPAN: a block of drafts that see each other (DFlash2's): every row sees the keys up to the pass's last one, its
// window from its own position
#ifdef TREE
#define TREE_ARGS                                                                                             \
  , __global const int *tree, __global const uint *tk, __global const float *tks, __global const uint *tv,    \
      __global const float *tvs
#else
#define TREE_ARGS
#endif

inline float block_f(__global const float* p) { return as_float(intel_sub_group_block_read((__global const uint*)p)); }

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_few(__global const char* qi, __global const float* qsc, __global const uint* kq,
                       __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap, int nh,
                       int pos0, int T, __global float* out, int win, __global float* part TREE_ARGS) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), gi = get_group_id(1);
  const int hh = sg / NST % NHW, m0 = sg / (NST * NHW) * 8, g = gi / (HPG / NHW);
  const int h0 = g * HPG + gi % (HPG / NHW) * NHW, h = h0 + hh, nbc = cap / 16, nrow = min(8, T - m0);
  __global float* mine = part + (size_t)gi * (NB * 8 * NHW) * NS * (HD + 2);
#define PART(m, x, s) (mine + ((size_t)((m) * NHW + (x)) * NS + (s)) * (HD + 2))
  if (nrow > 0) {
    const size_t blk0 = (size_t)g * nbc;
#ifdef TREE
    int pfirst = INT_MAX, plast = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < nrow) pfirst = min(pfirst, pos0 + tree[m0 + r]), plast = max(plast, pos0 + tree[m0 + r]);
#define ROWPOS(r) (pos0 + tree[m0 + (r)])
#else
    const int pfirst = pos0 + m0, plast = pfirst + nrow - 1;
#define ROWPOS(r) (pfirst + (r))
#endif
    short8 qa[HD / 32];
    float8 qsv;
    int8 posv;  // (a row past the pass's: -1, it sees no key)
#define QROW(r, c)                                                                                           \
  {                                                                                                          \
    const bool act = r < nrow;                                                                               \
    __global const ushort* qr = (__global const ushort*)(qi + ((size_t)(m0 + (act ? r : 0)) * nh + h) * HD); \
    qsv.c = act ? qsc[(size_t)(m0 + r) * nh + h] * M_LOG2E_F : 0.0f, posv.c = act ? ROWPOS(r) : -1;          \
    _Pragma("unroll") for (int k = 0; k < HD / 32; ++k) qa[k].c = act ? (short)qr[16 * k + lane] : (short)0; \
  }
    EACH8(QROW)
    const int8 lov = win > 0 ? posv - win + 1 : (int8)(0);
    const int wlast = win > 0 ? plast - win : -1, first = win > 0 ? max(0, pfirst - win + 1) / 32 : 0;
#ifdef SPAN
    const int8 seen = select((int8)(pos0 + T - 1), (int8)(-1), posv < 0);
    const int end = (pos0 + T - 1) / 32 + 1;
#else
#define seen posv
    const int end = plast / 32 + 1;
#endif
    for (int sp = sg % NST; sp < NS; sp += NST) {
      float8 o[DG];
#pragma unroll
      for (int i = 0; i < DG; ++i) o[i] = 0.0f;
      float8 mx = -1e30f, lp = 0.0f;
      int pc = first / PIECE;  // (piece k belongs to sum k % NS)
      pc += (sp - pc % NS + NS) % NS;
      for (; pc * PIECE < end; pc += NS) {
        const int s1_ = min(end, (pc + 1) * PIECE);
        for (int s = max(first, pc * PIECE); s < s1_; ++s) {
          const int k0 = 32 * s;
          const size_t o0 = blk0 + (size_t)(2 * s % nbc), o1 = blk0 + (size_t)((2 * s + 1) % nbc);
          if (s + 1 < s1_) {  // (the next span into L1, its 16 pieces of 512 bytes shared by the heads' threads)
            const size_t n0 = blk0 + (size_t)((2 * s + 2) % nbc), n1 = blk0 + (size_t)((2 * s + 3) % nbc);
            for (int p = hh; p < 16; p += NHW) {
              __global const uint* b = ((p & 8) ? (__global const uint*)vq : kq) + ((p & 4) ? n1 : n0) * KBL;
              intel_sub_group_block_prefetch_ui8(b + (p & 3) * 128);
            }
          }
          int8 a0 = 0, a1 = 0;
#ifdef TREE
          const int b0 = pos0 / 16;
          const bool tail = 2 * s + 1 >= b0;  // (a block the rows' branches differ in)
          float8 ks0, ks1, vs0, vs1;
          if (tail) {
#define KROW(r, c)                                                                                           \
  {                                                                                                          \
    const size_t t0 = (((size_t)(m0 + (r < nrow ? r : 0)) * (nh / HPG) + g) * 2 + 2 * s) - b0;               \
    const bool c0 = 2 * s < b0, c1 = 2 * s + 1 > b0 + 1;                                                     \
    __global const uint* p0_ = c0 ? kq + o0 * KBL : tk + t0 * KBL;                                           \
    __global const uint* p1_ = c1 ? kq + o1 * KBL : tk + (t0 + 1) * KBL;                                     \
    int x0 = 0, x1 = 0;                                                                                      \
    _Pragma("unroll") for (int k = 0; k < HD / 32; ++k) {                                                    \
      x0 = intel_sub_group_i8_i8_matrix_mad_k32(qa[k].c, as_int8(intel_sub_group_block_read8(p0_ + k * 128)), x0); \
      x1 = intel_sub_group_i8_i8_matrix_mad_k32(qa[k].c, as_int8(intel_sub_group_block_read8(p1_ + k * 128)), x1); \
    }                                                                                                        \
    a0.c = x0, a1.c = x1;                                                                                    \
    ks0.c = block_f(c0 ? ksc + o0 * 16 : tks + t0 * 16), ks1.c = block_f(c1 ? ksc + o1 * 16 : tks + (t0 + 1) * 16); \
    vs0.c = block_f(c0 ? vsc + o0 * 16 : tvs + t0 * 16), vs1.c = block_f(c1 ? vsc + o1 * 16 : tvs + (t0 + 1) * 16); \
  }
            EACH8(KROW)
          } else {
#pragma unroll
            for (int k = 0; k < HD / 32; ++k) {
              a0 = tile_i8_r8(qa[k], as_int8(intel_sub_group_block_read8(kq + o0 * KBL + k * 128)), a0);
              a1 = tile_i8_r8(qa[k], as_int8(intel_sub_group_block_read8(kq + o1 * KBL + k * 128)), a1);
            }
            ks0 = block_f(ksc + o0 * 16), ks1 = block_f(ksc + o1 * 16);
            vs0 = block_f(vsc + o0 * 16), vs1 = block_f(vsc + o1 * 16);
          }
          vs0 = select((float8)(0.0f), vs0, isfinite(vs0)), vs1 = select((float8)(0.0f), vs1, isfinite(vs1));
#else
#pragma unroll
          for (int k = 0; k < HD / 32; ++k) {
            a0 = tile_i8_r8(qa[k], as_int8(intel_sub_group_block_read8(kq + o0 * KBL + k * 128)), a0);
            a1 = tile_i8_r8(qa[k], as_int8(intel_sub_group_block_read8(kq + o1 * KBL + k * 128)), a1);
          }
          const float ks0 = block_f(ksc + o0 * 16), ks1 = block_f(ksc + o1 * 16);
          float vs0 = block_f(vsc + o0 * 16), vs1 = block_f(vsc + o1 * 16);
          // (a slot never written may hold anything; its key is not seen, but 0 times it must stay a number)
          vs0 = isfinite(vs0) ? vs0 : 0.0f, vs1 = isfinite(vs1) ? vs1 : 0.0f;
#endif
          float8 s0 = convert_float8(a0) * ks0 * qsv, s1 = convert_float8(a1) * ks1 * qsv, vm;
#ifdef TREE  // (a block of the branches: other keys with other scales in every row, though all rows may see all 32)
          const bool apart = tail || k0 + 31 > pfirst || k0 <= wlast;
#else
          const bool apart = k0 + 31 > pfirst || k0 <= wlast;
#endif
          if (apart) {  // (keys not every row sees)
            const int8 no0 = (int8)(k0 + lane) > seen | (int8)(k0 + lane) < lov;
            const int8 no1 = (int8)(k0 + 16 + lane) > seen | (int8)(k0 + 16 + lane) < lov;
            s0 = select(s0, (float8)(-INFINITY), no0), s1 = select(s1, (float8)(-INFINITY), no1);
            vm = tile_rmax8(fmax(select((float8)(vs0), (float8)(0.0f), no0),
                                 select((float8)(vs1), (float8)(0.0f), no1)));
          } else {
#ifdef TREE  // (every row sees every key: no block of the branches, the rows' scales are one)
            vm = sub_group_reduce_max(fmax(vs0.s0, vs1.s0));
#else
            vm = sub_group_reduce_max(fmax(vs0, vs1));
#endif
          }
          const float8 tm = tile_rmax8(fmax(s0, s1)), mn = fmax(mx, tm);
          if (any(isgreater(tm, mx))) {  // (rare after the first spans; times 1 for a row whose largest stayed)
            const float8 corr = native_exp2(mx - mn);
            lp *= corr;
#pragma unroll
            for (int i = 0; i < DG; ++i) o[i] *= corr;
          }
          mx = mn;
          const float8 p0 = native_exp2(s0 - mn), p1 = native_exp2(s1 - mn);
          lp += p0 + p1;
          const float8 pmv = native_exp2(tm - mn) * vm, ps = pmv * (1.0f / 255.0f);
          const float8 inv = select((float8)(0.0f), 255.0f * native_recip(pmv), isgreater(pmv, (float8)(1e-30f)));
          const float8 f0 = p0 * vs0 * inv, f1 = p1 * vs1 * inv;
          ushort8 pa;
          PACK(pa, f0, f1)
#ifdef TREE
          if (tail) {
#define VROW(r, c)                                                                                           \
  if (r < nrow) {                                                                                            \
    const size_t t0 = (((size_t)(m0 + r) * (nh / HPG) + g) * 2 + 2 * s) - b0;                                \
    __global const uint4 *p0_ = 2 * s < b0 ? vq + o0 * HD : (__global const uint4*)tv + t0 * HD;             \
    __global const uint4 *p1_ = 2 * s + 1 > b0 + 1 ? vq + o1 * HD : (__global const uint4*)tv + (t0 + 1) * HD; \
    _Pragma("unroll") for (int i = 0; i < DG; ++i) {                                                         \
      const int8 v = as_int8((uint8)(p0_[16 * i + lane], p1_[16 * i + lane]));                               \
      o[i].c = fma(convert_float(intel_sub_group_u8_i8_matrix_mad_k32(pa.c, v, 0)), ps.c, o[i].c);           \
    }                                                                                                        \
  }
            EACH8(VROW)
            continue;
          }
#endif
          __global const uint4 *vp0 = vq + o0 * HD, *vp1 = vq + o1 * HD;
#pragma unroll
          for (int i = 0; i < DG; ++i) {
            const uint8 v = (uint8)(vp0[16 * i + lane], vp1[16 * i + lane]);
            o[i] = fma(convert_float8(tile_u8_r8(pa, as_int8(v), (int8)(0))), ps, o[i]);
          }
        }
      }
      const float8 L = tile_rsum8(lp);
#define PUT(r, c)                                                               \
  if (r < nrow) {                                                               \
    __global float* d = PART(m0 + r, hh, sp);                                   \
    if (lane == 0) d[0] = mx.c, d[1] = L.c;                                     \
    float8 y;                                                                   \
    _Pragma("unroll") for (int i = 0; i < 8; ++i)((float*)&y)[i] = o[i].c;      \
    intel_sub_group_block_write8((__global uint*)(d + 2), as_uint8(y));         \
  }
      EACH8(PUT)
    }
  }
  barrier(CLK_GLOBAL_MEM_FENCE);
  // each row's and head's NS sums added up by one thread
  for (int x = sg; x < T * NHW; x += NST * NHW * NB) {
    const int m = x / NHW, hx = x % NHW;
    float mxs[NS], M = -1e30f, L = 0.0f;
#pragma unroll
    for (int s = 0; s < NS; ++s) mxs[s] = PART(m, hx, s)[0], M = fmax(M, mxs[s]);
    float8 y = 0.0f;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
      const float f = native_exp2(mxs[s] - M);
      L = fma(PART(m, hx, s)[1], f, L);
      y = fma(as_float8(intel_sub_group_block_read8((__global const uint*)(PART(m, hx, s) + 2))), (float8)(f), y);
    }
    intel_sub_group_block_write8((__global uint*)(out + ((size_t)m * nh + h0 + hx) * HD), as_uint8(y * (1.0f / L)));
  }
}

// -DTREE: every row's two blocks of keys from pos0 / 16 on, of the slots before pos0 and of its own branch (above).
// grid (32, nkv, T): a sub-group a block, a lane a key; local (16, 1, 1)
#ifdef TREE
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_tail(__global const uint* kq, __global const float* ksc, __global const uchar* vq,
                        __global const float* vsc, int cap, int pos0, __global const int* tree, __global uint* tk,
                        __global float* tks, __global uint* tv, __global float* tvs) {
  const int e = get_group_id(0), g = get_group_id(1), m = get_group_id(2), l = get_sub_group_local_id();
  const int nkv = get_num_groups(1), nbc = cap / 16, p = (pos0 / 16 + e) * 16 + l, d = p - pos0;
  const int q = d < 0 || d > tree[m] ? p : pos0 + tree[16 + 16 * m + d], k = q % 16;  // (past the row: not seen)
  const size_t b = (size_t)g * nbc + q / 16 % nbc, t = ((size_t)m * nkv + g) * 2 + e;
#pragma unroll
  for (int w = 0; w < HD / 4; w += 8) {
    uint8 x;
#pragma unroll
    for (int i = 0; i < 8; ++i) ((uint*)&x)[i] = kq[(b * (HD / 4) + w + i) * 16 + k];
    intel_sub_group_block_write8(tk + (t * (HD / 4) + w) * 16, x);
  }
#pragma unroll
  for (int i = 0; i < HD; i += 8) {
    uchar8 x;
#pragma unroll
    for (int j = 0; j < 8; ++j) ((uchar*)&x)[j] = vq[(b * HD + i + j) * 16 + k];
    intel_sub_group_block_write_uc8((__global uchar*)tv + (t * HD + i) * 16, x);
  }
  tks[t * 16 + l] = ksc[b * 16 + k], tvs[t * 16 + l] = vsc[b * 16 + k];
}

// the accepted branch brought together in the cache: the key of row path[i] to slot pos0 + i, i = 1 .. n, path[i] >= i.
// grid (HD / 4 + HD + 1, nkv): a work-item a word of K, a dim of V, the scales
__kernel void attn_move(__global uint* kq, __global float* ksc, __global uchar* vq, __global float* vsc, int cap,
                        int pos0, __global const int* path, int n) {
  const int x = get_global_id(0), nbc = cap / 16;
  const size_t b0 = (size_t)get_global_id(1) * nbc;
#define SLOT(p) (b0 + (p) / 16 % nbc)
  if (x < HD / 4) {
    uint v[16];
    for (int i = 1; i <= n; ++i) v[i] = kq[(SLOT(pos0 + path[i]) * (HD / 4) + x) * 16 + (pos0 + path[i]) % 16];
    for (int i = 1; i <= n; ++i) kq[(SLOT(pos0 + i) * (HD / 4) + x) * 16 + (pos0 + i) % 16] = v[i];
  } else if (x < HD / 4 + HD) {
    const int d = x - HD / 4;
    uchar v[16];
    for (int i = 1; i <= n; ++i) v[i] = vq[(SLOT(pos0 + path[i]) * HD + d) * 16 + (pos0 + path[i]) % 16];
    for (int i = 1; i <= n; ++i) vq[(SLOT(pos0 + i) * HD + d) * 16 + (pos0 + i) % 16] = v[i];
  } else {
    float v[16], u[16];
    for (int i = 1; i <= n; ++i) {
      const size_t s = SLOT(pos0 + path[i]) * 16 + (pos0 + path[i]) % 16;
      v[i] = ksc[s], u[i] = vsc[s];
    }
    for (int i = 1; i <= n; ++i) {
      const size_t s = SLOT(pos0 + i) * 16 + (pos0 + i) % 16;
      ksc[s] = v[i], vsc[s] = u[i];
    }
  }
}
#endif
