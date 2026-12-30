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

inline float block_f(__global const float* p) { return as_float(intel_sub_group_block_read((__global const uint*)p)); }

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void attn_few(__global const char* qi, __global const float* qsc, __global const uint* kq,
                       __global const float* ksc, __global const uint4* vq, __global const float* vsc, int cap, int nh,
                       int pos0, int T, __global float* out, int win, __global float* part) {
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), gi = get_group_id(1);
  const int hh = sg / NST % NHW, m0 = sg / (NST * NHW) * 8, g = gi / (HPG / NHW);
  const int h0 = g * HPG + gi % (HPG / NHW) * NHW, h = h0 + hh, nbc = cap / 16, nrow = min(8, T - m0);
  __global float* mine = part + (size_t)gi * (NB * 8 * NHW) * NS * (HD + 2);
#define PART(m, x, s) (mine + ((size_t)((m) * NHW + (x)) * NS + (s)) * (HD + 2))
  if (nrow > 0) {
    const size_t blk0 = (size_t)g * nbc;
    const int pfirst = pos0 + m0, plast = pfirst + nrow - 1;
    short8 qa[HD / 32];
    float8 qsv;
    int8 posv;  // (a row past the pass's: -1, it sees no key)
#define QROW(r, c)                                                                                           \
  {                                                                                                          \
    const bool act = r < nrow;                                                                               \
    __global const ushort* qr = (__global const ushort*)(qi + ((size_t)(m0 + (act ? r : 0)) * nh + h) * HD); \
    qsv.c = act ? qsc[(size_t)(m0 + r) * nh + h] * M_LOG2E_F : 0.0f, posv.c = act ? pfirst + r : -1;         \
    _Pragma("unroll") for (int k = 0; k < HD / 32; ++k) qa[k].c = act ? (short)qr[16 * k + lane] : (short)0; \
  }
    EACH8(QROW)
    const int8 lov = win > 0 ? posv - win + 1 : (int8)(0);
    const int wlast = win > 0 ? plast - win : -1, first = win > 0 ? max(0, pfirst - win + 1) / 32 : 0;
    const int end = plast / 32 + 1;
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
#pragma unroll
          for (int k = 0; k < HD / 32; ++k) {
            a0 = tile_i8_r8(qa[k], as_int8(intel_sub_group_block_read8(kq + o0 * KBL + k * 128)), a0);
            a1 = tile_i8_r8(qa[k], as_int8(intel_sub_group_block_read8(kq + o1 * KBL + k * 128)), a1);
          }
          const float ks0 = block_f(ksc + o0 * 16), ks1 = block_f(ksc + o1 * 16);
          float vs0 = block_f(vsc + o0 * 16), vs1 = block_f(vsc + o1 * 16);
          // (a slot never written may hold anything; its key is not seen, but 0 times it must stay a number)
          vs0 = isfinite(vs0) ? vs0 : 0.0f, vs1 = isfinite(vs1) ? vs1 : 0.0f;
          float8 s0 = convert_float8(a0) * ks0 * qsv, s1 = convert_float8(a1) * ks1 * qsv, vm;
          if (k0 + 31 > pfirst || k0 <= wlast) {  // (keys not every row sees)
            const int8 no0 = (int8)(k0 + lane) > posv | (int8)(k0 + lane) < lov;
            const int8 no1 = (int8)(k0 + 16 + lane) > posv | (int8)(k0 + 16 + lane) < lov;
            s0 = select(s0, (float8)(-INFINITY), no0), s1 = select(s1, (float8)(-INFINITY), no1);
            vm = tile_rmax8(fmax(select((float8)(vs0), (float8)(0.0f), no0),
                                 select((float8)(vs1), (float8)(0.0f), no1)));
          } else {
            vm = sub_group_reduce_max(fmax(vs0, vs1));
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
