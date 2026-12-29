// The attention of a prompt chunk on Xe2's matrix units, over the keys its rows see (Qwen4 on the Arc 140V, fast mode;
// ARC_ATTN_XM, zero/gemm/strategies/attn_xm.h). Beyond 2,048 keys a row sees 512 blocks of 4 keys (QSA) and its own
// incomplete block. Rows beside each other choose much the same: at 80,000 tokens one row's blocks lie in 258 tiles of
// 16 keys, eight rows' together in 680, of 5,300. So a thread takes eight rows of a head through the tiles any of them
// sees (qx_list), four tiles a step, each row's other keys masked. The same int8 q, K and V, scales and online softmax
// as ops_attn.cl attn_q8 (in the log2 domain); P times V's scales as bytes with a bound a row and step, as attn_fx.cl.
// Not bit for bit theirs.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define HD 256
#ifndef HPG
#define HPG 8  // (q heads a K / V head)
#endif
#ifndef NHG
#define NHG 8  // (of them a work-group's: 8, or 4 (RW 1 only): Flash Next's 12 are a launch of each)
#endif
#ifndef H0
#define H0 0   // (the first)
#endif
#define TS 4   // (tiles a step)
#ifndef RW
#define RW 1   // (groups of 8 rows a work-group: 1 or 2)
#endif
#define NR (8 * RW)
#if RW == 1  // (a list's entry)
typedef uint2 qx_ent_t;
#define EW 2
#else
typedef uint4 qx_ent_t;
#define EW 4
#endif

#ifdef QX_LIST
// tl [row group][stride] {tile, rows 0 - 7's bits; RW 2: rows 8 - 15's, 0}: the tiles that one of the group's 8 RW rows
// sees, in order (bits: 4 blocks a row, row r's from bit 4 (r % 8)); cnt [row group]. qmask [T][qmw]: a row's bit b =
// block b of 4 keys, words past its last complete block's are not its own. grid (16 * groups), local 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qx_list(__global const uint* qmask, int qmw, int pos0, int T, __global qx_ent_t* tl, __global int* cnt,
    int stride) {
  const int g = get_group_id(0), m0 = g * NR, lane = get_sub_group_local_id(), nw = (pos0 + min(m0 + NR - 1, T
      - 1)) / 128 + 1;
  int n = 0;
  for (int w0 = 0; w0 < nw; w0 += 16) {
    uint rb[8][2];  // (the second word: rows 8 - 15, RW 2)
    _Pragma("unroll") for (int j = 0; j < 8; ++j) rb[j][0] = rb[j][1] = 0;
    const int w = w0 + lane;
    _Pragma("unroll") for (int r = 0; r < NR; ++r) {
      const int m = m0 + r;
      if (m < T) {
        const int nv = (pos0 + m + 1) / 4;  // (complete blocks; the row's incomplete one is block nv)
        uint v = intel_sub_group_block_read(qmask + (size_t)m * qmw + w0);
        v = w < (nv + 31) / 32 ? v : 0;
        if ((pos0 + m + 1) % 4 && w == nv / 32) v |= 1u << (nv % 32);
        _Pragma("unroll") for (int j = 0; j < 8; ++j) rb[j][r / 8] |= ((v >> (4 * j)) & 15u) << (4 * (r % 8));
      }
    }
    int c = 0;
    _Pragma("unroll") for (int j = 0; j < 8; ++j) c += (rb[j][0] | rb[j][1]) != 0;
    int at = n + sub_group_scan_exclusive_add(c);
    _Pragma("unroll") for (int j = 0; j < 8; ++j)
      if (rb[j][0] | rb[j][1]) {
#if RW == 1
        tl[(size_t)g * stride + at] = (uint2)(w * 8 + j, rb[j][0]);
#else
        tl[(size_t)g * stride + at] = (uint4)(w * 8 + j, rb[j][0], rb[j][1], 0);
#endif
        ++at;
      }
    n += sub_group_reduce_add(c);
  }
  if (lane == 0) cnt[g] = n;
}
#endif

#ifdef QX_ATTN
#define QX_16(M) M(0, 0) M(1, 1) M(2, 2) M(3, 3) M(4, 4) M(5, 5) M(6, 6) M(7, 7) M(8, 8) M(9, 9) M(10, 10) M(11, \
    11) M(12, 12) M(13, 13) M(14, 14) M(15, 15)
#define QX_R8(M) M("0") M("1") M("2") M("3") M("4") M("5") M("6") M("7")
// (the outputs, 128 registers, are defined once and changed in place by inline code: to the compiler they are only
//  read)
#define QX_ZERO(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// o [8 rows][16] += i (int32) times the rows' b (a value a row in lanes 0 - 7)
#define QX_ADD1(r) "mov (M1_NM, 16) FV(" r ",0)<1> IV(" r ",0)<1;1,0>\nmad (M1_NM, 16) OV(" r ",0)<1> FV(" r \
    ",0)<1;1,0> %2(0," r ")<0;1,0> OV(" r ",0)<1;1,0>\n"
#define QX_OADD(o, i, \
    b) __asm__ \
    volatile("{\n.decl OV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
             ".decl IV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
  ".decl FV v_type=G type=f num_elts=128 align=GRF\n" QX_R8(QX_ADD1) "}\n" :: "rw"(o), "rw"(i), "rw"(b));
#define QX_MUL1(r) "mul (M1_NM, 16) OV(" r ",0)<1> OV(" r ",0)<1;1,0> %1(0," r ")<0;1,0>\n"
#define QX_OMUL(o, \
    c) __asm__ volatile("{\n.decl OV v_type=G type=f num_elts=128 alias=<%0,0>\n" QX_R8(QX_MUL1) "}\n" :: "rw"(o), \
    "rw"(c));
#define QX_CPY1(r) "mov (M1_NM, 16) DV(" r ",0)<1> SV(" r ",0)<1;1,0>\n"
#define QX_CPY(d, \
    s) __asm__ \
    volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
             ".decl SV v_type=G type=d num_elts=128 alias=<%1,0>\n" QX_R8(QX_CPY1) "}\n" : "=rw"(d) : "rw"(s));
// the 8 rows' reduction over their 16 lanes, together: row r's result in lane r
#define QX_TREE(R, A, \
    OP) __asm__("{\n.decl AV v_type=G type=f num_elts=128 alias=<%1,0>\n" \
                ".decl QT1 v_type=G type=f num_elts=64 align=GRF\n.decl QT2 v_type=G type=f num_elts=32 align=GRF\n" \
  ".decl QT3 v_type=G type=f num_elts=16 align=GRF\n"                                                              \
  OP " (M1_NM, 16) QT1(0,0)<1> AV(0,0)<16;8,1> AV(0,8)<16;8,1>\n" OP \
      " (M1_NM, 16) QT1(1,0)<1> AV(2,0)<16;8,1> AV(2,8)<16;8,1>\n" \
  OP " (M1_NM, 16) QT1(2,0)<1> AV(4,0)<16;8,1> AV(4,8)<16;8,1>\n" OP \
      " (M1_NM, 16) QT1(3,0)<1> AV(6,0)<16;8,1> AV(6,8)<16;8,1>\n" \
  OP " (M1_NM, 16) QT2(0,0)<1> QT1(0,0)<8;4,1> QT1(0,4)<8;4,1>\n" OP \
      " (M1_NM, 16) QT2(1,0)<1> QT1(2,0)<8;4,1> QT1(2,4)<8;4,1>\n" \
  OP " (M1_NM, 16) QT3(0,0)<1> QT2(0,0)<4;2,1> QT2(0,2)<4;2,1>\nmov (M1_NM, 16) %0(0,0)<1> 0x0:f\n" OP \
      " (M1_NM, 8) %0(0,0)<1> QT3(0,0)<2;1,0> QT3(0,1)<2;1,0>\n}\n" \
  : "=rw"(R) : "rw"(A));
// loads that keep their place among the products (volatile, in order): LD1 defines the registers, LD fills them again
#define QX_LDK1(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" : "=rw"(v) \
    : "rw"((ulong)(p)));
#define QX_LDK(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" :: "rw"(v), \
    "rw"((ulong)(p)));
#define QX_LDQ1(v, p, o) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d32x64t flat[%1+" o "]:a32\n" : "=rw"(v) \
    : "rw"((uint)(p)));
#define QX_LDQ(v, p, o) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d32x64t flat[%1+" o "]:a32\n" :: "rw"(v), \
    "rw"((uint)(p)));
#define QX_SMUL(a, q, \
    k) __asm__ \
    volatile("{\n.decl QU v_type=G type=ud num_elts=64 alias=<%1,0>\n" \
             ".decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
  "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 QU(0,0)\n}\n" :: "rw"(a), "rw"(q), "rw"(k));
#define QX_FL1(r) "mov (M1_NM, 16) XF(" r ",0)<1> XD(" r ",0)<1;1,0>\nmul (M1_NM, 16) XF(" r ",0)<1> XF(" r \
    ",0)<1;1,0> %2(0,0)<1;1,0>\n"
#define QX_FLT(f, a, \
    s) __asm__ \
    volatile("{\n.decl XF v_type=G type=f num_elts=128 alias=<%0,0>\n" \
             ".decl XD v_type=G type=d num_elts=128 alias=<%1,0>\n" QX_R8(QX_FL1) "}\n" : "=rw"(f) : "rw"(a), \
        "rw"(s));
// two tiles' values of 16 dims: [4 keys' double word, 8][16 dims]
#define QX_LDV1(v, a, b, \
    o) __asm__ \
    volatile("{\n.decl VH v_type=G type=ud num_elts=64 alias=<%0,256>\nlsc_load.ugm (M1_NM, 16) %0:d32x4 flat[%1+" o \
    "]:a64\nlsc_load.ugm (M1_NM, 16) VH:d32x4 flat[%2+" o "]:a64\n}\n" : "=rw"(v) : "rw"(a), "rw"(b));
#define QX_LDV(v, a, b, \
    o) __asm__ \
    volatile("{\n.decl VH v_type=G type=ud num_elts=64 alias=<%0,256>\nlsc_load.ugm (M1_NM, 16) %0:d32x4 flat[%1+" o \
    "]:a64\nlsc_load.ugm (M1_NM, 16) VH:d32x4 flat[%2+" o "]:a64\n}\n" :: "rw"(v), "rw"(a), "rw"(b));
#define QX_PMUL(a, p, v, q, \
    w) __asm__ \
    volatile("{\n.decl PU v_type=G type=ud num_elts=64 alias=<%1,0>\n" \
             ".decl PW v_type=G type=ud num_elts=64 alias=<%3,0>\n" \
  ".decl VU v_type=G type=ud num_elts=128 alias=<%2,0>\n.decl VW v_type=G type=ud num_elts=128 alias=<%4,0>\n"  \
  "dpas.s8.u8.8.8 (M1_NM, 16) %0.0 %%null.0 VU.0 PU(0,0)\ndpas.s8.u8.8.8 (M1_NM, 16) %0.0 %0.0 VW.0 PW(0,0)\n}\n" \
      : "=rw"(a) : "rw"(p), "rw"(v), "rw"(q), "rw"(w));
#define BC(v, r) sub_group_broadcast(v, r)
#define EACH8(r) _Pragma("unroll") for (int r = 0; r < 8; ++r)
#define F8(v, r) ((float*)&v)[r]
// 8 rows by 16 bytes: round(x inv) of floats up to 255, the low bytes after adding 1.5 x 2^23
#define QX_BY1(r) "mad (M1_NM, 16) FV(" r ",0)<1> XV(" r ",0)<1;1,0> %3(0," r ")<0;1,0> MG(0,0)<0;1,0>\n"
#define QX_BYM(r, g, o) "mov (M1_NM, 16) PB(" g "," o ")<1> FB(" r ",0)<4;1,0>\n"
#define QX_BYTES(p, x, y, \
    inv) __asm__("{\n.decl PB v_type=G type=ub num_elts=256 alias=<%0,0>\n" \
                 ".decl FV v_type=G type=f num_elts=128 align=GRF\n" \
    ".decl FB v_type=G type=ub num_elts=512 alias=<FV,0>\n" \
  ".decl XV v_type=G type=f num_elts=128 alias=<%1,0>\n.decl MG v_type=G type=f num_elts=1\n" \
  "mov (M1_NM, 1) MG(0,0)<1> 0x4B400000:f\n" QX_R8(QX_BY1) \
  QX_BYM("0", "0", "0") QX_BYM("1", "0", "32") QX_BYM("2", "1", "0") QX_BYM("3", "1", "32") QX_BYM("4", "2", \
      "0") QX_BYM("5", "2", "32") QX_BYM("6", "3", "0") QX_BYM("7", "3", "32") \
  "}\n{\n.decl PB v_type=G type=ub num_elts=256 alias=<%0,0>\n.decl FV v_type=G type=f num_elts=128 align=GRF\n" \
  ".decl FB v_type=G type=ub num_elts=512 alias=<FV,0>\n" \
  ".decl XV v_type=G type=f num_elts=128 alias=<%2,0>\n.decl MG v_type=G type=f num_elts=1\n" \
  "mov (M1_NM, 1) MG(0,0)<1> 0x4B400000:f\n" QX_R8(QX_BY1) \
  QX_BYM("0", "0", "16") QX_BYM("1", "0", "48") QX_BYM("2", "1", "16") QX_BYM("3", "1", "48") QX_BYM("4", "2", \
      "16") QX_BYM("5", "2", "48") QX_BYM("6", "3", "16") QX_BYM("7", "3", "48") \
  "}\n" : "=rw"(p) : "rw"(x), "rw"(y), "rw"(inv));

// qi [T][nh][HD] int8, qsc [T][nh]; kq [kv head][cap / 16][64 words][16 keys], vq [kv head][cap / 16][HD][16 keys], ksc
// / vsc [kv head][cap]; out [T][nh][HD] floats. tl, cnt: qx_list's; stride 0: every tile up to a row's own key.
// A work-group makes 8 rows (RW 1) of a K / V head's 8 q heads with two kinds of threads: 8, one a head, make the
// scores and the weights, a head's q held in registers; 8 (RW 2:
// 16) the outputs, each 32 of the 256 dims of all the heads' rows, 128 registers of sums (a V byte is loaded once for
// 64 rows of a head). They meet once a step, the outputs a step behind: the weights pass through local memory in two
// buffers. Two work-groups fill a core. (docs/qwen4-xe2lpg-log.md: one thread for all of a row's work loads 8 times the
// V; 16 rows a work-group make the scores' chain too long.) grid (ceil(T / (8 RW)) * L, kv heads), local (L = 128 (1 +
// RW), 1); NHG 4: 4 threads of each kind, L = 128
typedef struct {
  uchar p[8 * RW][2][256];  // [head x RW + group of 8 rows][tiles 0, 1 or 2, 3][8 rows][32 keys]
  float b[8 * RW][16];      // (lanes 0 - 7: what a weight's unit is worth)
  float c[8 * RW][16];      // (lanes 0 - 7: what the outputs so far are multiplied by)
  int grew[8];          // (a head's: whether one of its c is not 1)
} qx_buf_t;
#if RW == 1
#define QX_ENT(d, s) d = stride ? vload8(0, lp + 2 * (s)) : (uint8)((uint)(s), ~0u, (uint)(s) + 1, ~0u, (uint)(s) + 2, \
    ~0u, (uint)(s) + 3, ~0u)
typedef uint8 qx_step_t;
#else
#define QX_ENT(d, s) d = stride ? vload16(0, lp + 4 * (s)) : (uint16)((uint)(s), ~0u, ~0u, 0, (uint)(s) + 1, ~0u, ~0u, \
    0, (uint)(s) + 2, ~0u, ~0u, 0, (uint)(s) + 3, ~0u, ~0u, 0)
typedef uint16 qx_step_t;
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void qx_attn(__global const uchar* qi, __global const float* qsc, __global const uint* kq,
    __global const float* ksc, __global const uint4* vq,
                      __global const float* vsc, int cap, int nh, int pos0, int T, __global float* out,
                          __global const qx_ent_t* tl, __global const int* cnt, int stride) {
  __local qx_buf_t bf[2];
  __local float fin[8 * RW][16];
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), kv = get_group_id(1);
  // (the latest rows, the most keys, first)
  const int g16 = (int)get_num_groups(0) - 1 - (int)get_group_id(0), m0 = g16 * NR;
  const int nrow = min(NR, T - m0), pfirst = pos0 + m0, plast = pfirst + nrow - 1;
  const size_t blk0 = (size_t)kv * (cap / 16);
  __global const uint* lp = (__global const uint*)(tl + (size_t)g16 * stride);
  const int n = BC(stride ? cnt[g16] : plast / 16 + 1, 0), ns = (n + TS - 1) / TS;
  qx_step_t en, nx = 0, n2 = 0;
// (no wrap: a position lies below the cache's end)
#define QX_TL(e, s, t) (blk0 + BC((s) * TS + (t) < n ? ((const int*)&e)[EW * (t)] : ((const int*)&e)[0], 0))
  QX_ENT(nx, 0);
  if (ns > 1) QX_ENT(n2, TS);
  if (sg < NHG) {
    // ---- the scores and the weights of head sg
    const int h = kv * HPG + H0 + sg;
    short8 q[RW][8];  // [group of 8 rows][32 dims' slice]
    float qs[RW], mx[RW], lw[RW];
    int ps[RW];
    _Pragma("unroll") for (int g = 0; g < RW; ++g) {
      EACH8(r) {
        const ushort8 v = intel_sub_group_block_read_us8((__global const ushort*)(qi + ((size_t)(m0 + min(g * 8 + r,
            nrow - 1)) * nh + h) * HD));
        _Pragma("unroll") for (int kb = 0; kb < 8; ++kb) ((ushort*)&q[g][kb])[r] = ((const ushort*)&v)[kb];
      }
      const int mine = min(g * 8 + lane % 8, nrow - 1);
      // (far above a hidden key's -1e30 qs: a row that sees none of a step's keys must get weights of 0, not 2^(the
      //  rounding of 1e30 qs))
      qs[g] = qsc[(size_t)(m0 + mine) * nh + h] * M_LOG2E_F, ps[g] = pfirst + mine, mx[g] = -1e10f, lw[g] = 0.0f;
    }
    float ks[TS], vs[TS], ks2[TS], vs2[TS];
#define QX_SCL(k, v, e, s) _Pragma("unroll") for (int t = 0; t < TS; ++t) { const size_t a = QX_TL(e, s, t) * 16; \
      k[t] = as_float(intel_sub_group_block_read((__global const uint*)ksc + a)), v[t] = \
          as_float(intel_sub_group_block_read((__global const uint*)vsc + a)); }
    QX_SCL(ks2, vs2, nx, 0)
    __attribute__((opencl_unroll_hint(1))) for (int s = 0; s <= ns; ++s) {
      if (s < ns) {
        en = nx, nx = n2;
        _Pragma("unroll") for (int t = 0; t < TS; ++t) ks[t] = ks2[t], vs[t] = vs2[t];
        if (s + 1 < ns) { QX_SCL(ks2, vs2, nx, s + 1) }
        if (s + 2 < ns) QX_ENT(n2, (s + 2) * TS);
        if (s + 1 < ns) _Pragma("unroll") for (int t = 0; t < TS; ++t) intel_sub_group_block_prefetch_ui8(kq + QX_TL(nx,
            s + 1, t) * 1024 + sg * 128);
        const size_t a0 = QX_TL(en, s, 0), a1 = QX_TL(en, s, 1), a2 = QX_TL(en, s, 2), a3 = QX_TL(en, s, 3);
        float8 f[RW][TS];
        {
          __global const uint *k0 = kq + a0 * 1024, *k1 = kq + a1 * 1024, *k2 = kq + a2 * 1024, *k3 = kq + a3 * 1024;
          int8 c0, c1, c2, c3;
          uint8 b0, b1, b2, b3;
          QX_ZERO(c0) QX_ZERO(c1) QX_ZERO(c2) QX_ZERO(c3)
#if RW == 2
          int8 d0, d1, d2, d3;
          QX_ZERO(d0) QX_ZERO(d1) QX_ZERO(d2) QX_ZERO(d3)
#define QX_M2(c, d, kb, b) QX_SMUL(c, q[0][kb], b) QX_SMUL(d, q[1][kb], b)
#else
#define QX_M2(c, d, kb, b) QX_SMUL(c, q[0][kb], b)
#endif
          QX_LDK1(b0, k0, "0x0") QX_LDK1(b1, k0, "0x200") QX_LDK1(b2, k0, "0x400") QX_LDK1(b3, k0, "0x600")
#define QX_LO(c, d, k) QX_M2(c, d, 0, b0) QX_LDK(b0, k, "0x800") QX_M2(c, d, 1, b1) QX_LDK(b1, k, "0xA00") QX_M2(c, d, \
    2, b2) QX_LDK(b2, k, "0xC00") QX_M2(c, d, 3, b3) QX_LDK(b3, k, "0xE00")
#define QX_HI(c, d, k) QX_M2(c, d, 4, b0) QX_LDK(b0, k, "0x0") QX_M2(c, d, 5, b1) QX_LDK(b1, k, "0x200") QX_M2(c, d, \
    6, b2) QX_LDK(b2, k, "0x400") QX_M2(c, d, 7, b3) QX_LDK(b3, k, "0x600")
          QX_LO(c0, d0, k0) QX_HI(c0, d0, k1) QX_LO(c1, d1, k1) QX_HI(c1, d1, k2) QX_LO(c2, d2, k2) QX_HI(c2, d2,
              k3) QX_LO(c3, d3, k3)
          QX_M2(c3, d3, 4, b0) QX_M2(c3, d3, 5, b1) QX_M2(c3, d3, 6, b2) QX_M2(c3, d3, 7, b3)
          QX_FLT(f[0][0], c0, ks[0]) QX_FLT(f[0][1], c1, ks[1]) QX_FLT(f[0][2], c2, ks[2]) QX_FLT(f[0][3], c3, ks[3])
#if RW == 2
          QX_FLT(f[1][0], d0, ks[0]) QX_FLT(f[1][1], d1, ks[1]) QX_FLT(f[1][2], d2, ks[2]) QX_FLT(f[1][3], d3, ks[3])
#endif
        }
        __local qx_buf_t* o = &bf[s & 1];
        int grew = 0;
        _Pragma("unroll") for (int g = 0; g < RW; ++g) {
          _Pragma("unroll") for (int t = 0; t < TS; ++t) {
            // (bit 4 r of bl: row r sees this key's block; the row's own key and those before it only, where the tile
            //  reaches past a row)
            const int tile = BC(((const int*)&en)[EW * t], 0);
            const uint bits = BC(s * TS + t < n ? ((const uint*)&en)[EW * t + 1 + g] : 0u, 0), bl = bits >> (lane / 4);
            const int key = tile * 16 + lane;
            if (tile * 16 + 15 > pfirst) {
              EACH8(r) F8(f[g][t], r) = select(-1e30f, F8(f[g][t], r), (int)(((bl >> (4 * r)) & 1u) & (uint)(key <=
                  BC(ps[g], r))) != 0);
            } else if (bits != ~0u) {
              EACH8(r) F8(f[g][t], r) = select(-1e30f, F8(f[g][t], r), (int)((bl & (1u << (4 * r))) != 0));
            }
          }
          // the online softmax: weights relative to 2^(the rows' largest score so far)
          float tm;
          {
            const float8 m = fmax(fmax(f[g][0], f[g][1]), fmax(f[g][2], f[g][3]));
            QX_TREE(tm, m, "max")
          }
          const float mn = lane < 8 ? fmax(mx[g], tm * qs[g]) : 0.0f, c = lane < 8 && mn > mx[g] ? native_exp2(mx[g]
              - mn) : 1.0f;
          grew |= sub_group_any(lane < 8 && mn > mx[g]);
          lw[g] *= c, mx[g] = lane < 8 ? mn : 0.0f;
          float8 w = 0, vm = 0;
          _Pragma("unroll") for (int t = 0; t < TS; ++t) {
            EACH8(r) F8(f[g][t], r) = native_exp2(fma(F8(f[g][t], r), BC(qs[g], r), -BC(mx[g], r)));
            w += f[g][t], f[g][t] *= vs[t], vm = fmax(vm, f[g][t]);
          }
          float sw, b;
          QX_TREE(sw, w, "add")
          QX_TREE(b, vm, "max")
          lw[g] += sw, b = fmax(b, 1e-20f);
          const float iv = 255.0f * native_recip(b);
          ushort8 p0, p1;
          QX_BYTES(p0, f[g][0], f[g][1], iv)
          QX_BYTES(p1, f[g][2], f[g][3], iv)
          intel_sub_group_block_write_us8((__local ushort*)o->p[sg * RW + g][0], p0);
          intel_sub_group_block_write_us8((__local ushort*)o->p[sg * RW + g][1], p1);
          intel_sub_group_block_write((__local uint*)o->b[sg * RW + g], as_uint(b * (1.0f / 255.0f)));
          intel_sub_group_block_write((__local uint*)o->c[sg * RW + g], as_uint(c));
        }
        if (lane == 0) o->grew[sg] = grew;
      } else {
        _Pragma("unroll") for (int g = 0; g < RW; ++g) intel_sub_group_block_write((__local uint*)fin[sg * RW + g],
            as_uint(1.0f / fmax(lw[g], 1e-30f)));
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  } else {
    // ---- the outputs: dims 32 dg .. of row groups 8 half .. (a row group: 8 rows of a head)
#if NHG == 8
    const int v = sg - 8, half_ = v / 8, dg = v % 8;
#else  // (4 heads' rows by 64 dims a thread: the first four of its row groups are 32 dims, the others the next 32)
    const int v = sg - 4, half_ = 0, dg = v * 2;
#endif
#define QX_O(i, j) float8 o##i; QX_ZERO(o##i)
    QX_16(QX_O)  // [row group][16 dims of the 32]
    __attribute__((opencl_unroll_hint(1))) for (int s = 0; s <= ns; ++s) {
      if (s > 0) {  // (step s - 1: its tiles in en)
        __local qx_buf_t* i_ = &bf[(s - 1) & 1];
        __global const uint4 *v0 = vq + QX_TL(en, s - 1, 0) * 256 + dg * 32 + lane, *v1 = vq + QX_TL(en, s - 1, 1) * 256
            + dg * 32 + lane,
                             *v2 = vq + QX_TL(en, s - 1, 2) * 256 + dg * 32 + lane, *v3 = vq + QX_TL(en, s - 1, 3) * 256
                                 + dg * 32 + lane;
        uint8 xa, xb, ya, yb;  // (tiles 0 and 1, 2 and 3: of the first 16 dims and of the others)
        QX_LDV1(xa, v0, v1, "0x0") QX_LDV1(xb, v2, v3, "0x0") QX_LDV1(ya, v0, v1, "0x100") QX_LDV1(yb, v2, v3, "0x100")
        const int8 gw = vload8(0, i_->grew);
#if NHG == 8
        const int4 g4 = gw.lo | gw.hi;
#else
        const int4 g4 = gw.lo;
#endif
        if (BC(g4.x | g4.y | g4.z | g4.w, 0)) {
#define QX_OM(i, j) QX_OMUL(o##i, as_float(intel_sub_group_block_read((__local const uint*)i_->c[half_ * 8 \
    + i / 2 % NHG])))
          QX_16(QX_OM)
        }
        short8 pa, pb, pc, pd;  // (a row group's weights and the next one's)
        __local const uchar* pp = i_->p[half_ * 8][0];
        QX_LDQ1(pa, pp, "0x0") QX_LDQ1(pb, pp, "0x100") QX_LDQ1(pc, pp, "0x200") QX_LDQ1(pd, pp, "0x300")
#define QX_G2(i, j, g, pa, pb, LA) { const float b = \
    as_float(intel_sub_group_block_read((__local const uint*)i_->b[half_ * 8 + g % NHG])); int8 a_, e_; \
        QX_PMUL(a_, pa, xa, pb, xb) QX_PMUL(e_, pa, ya, pb, yb) LA QX_OADD(o##i, a_, b) QX_OADD(o##j, e_, b) }
        QX_G2(0, 1, 0, pa, pb, QX_LDQ(pa, pp, "0x400") QX_LDQ(pb, pp, "0x500"))
        QX_G2(2, 3, 1, pc, pd, QX_LDQ(pc, pp, "0x600") QX_LDQ(pd, pp, "0x700"))
        QX_G2(4, 5, 2, pa, pb, QX_LDQ(pa, pp, "0x800") QX_LDQ(pb, pp, "0x900"))
#if NHG == 8
        QX_G2(6, 7, 3, pc, pd, QX_LDQ(pc, pp, "0xA00") QX_LDQ(pd, pp, "0xB00"))
        QX_G2(8, 9, 4, pa, pb, QX_LDQ(pa, pp, "0xC00") QX_LDQ(pb, pp, "0xD00"))
        QX_G2(10, 11, 5, pc, pd, QX_LDQ(pc, pp, "0xE00") QX_LDQ(pd, pp, "0xF00"))
        QX_G2(12, 13, 6, pa, pb, )
        QX_G2(14, 15, 7, pc, pd, )
#else
        QX_G2(6, 7, 3, pc, pd, QX_LDQ(pa, pp, "0x0") QX_LDQ(pb, pp, "0x100") QX_LDQ(pc, pp, "0x200") QX_LDQ(pd, pp,
            "0x300"))
        QX_LDV(xa, v0, v1, "0x200") QX_LDV(xb, v2, v3, "0x200") QX_LDV(ya, v0, v1, "0x300") QX_LDV(yb, v2, v3, "0x300")
        QX_G2(8, 9, 4, pa, pb, QX_LDQ(pa, pp, "0x400") QX_LDQ(pb, pp, "0x500"))
        QX_G2(10, 11, 5, pc, pd, QX_LDQ(pc, pp, "0x600") QX_LDQ(pd, pp, "0x700"))
        QX_G2(12, 13, 6, pa, pb, )
        QX_G2(14, 15, 7, pc, pd, )
#endif
      }
      if (s < ns) {
        en = nx, nx = n2;
        if (s + 2 < ns) QX_ENT(n2, (s + 2) * TS);
        if (half_ == 0) _Pragma("unroll") for (int t = 0; t < TS;
            ++t) intel_sub_group_block_prefetch_ui8((__global const uint*)vq + QX_TL(en, s, t) * 1024 + dg * 128);
#if NHG == 4
        _Pragma("unroll") for (int t = 0; t < TS; ++t) intel_sub_group_block_prefetch_ui8((__global const uint*)vq
            + QX_TL(en, s, t) * 1024 + (dg + 1) * 128);
#endif
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
#if NHG == 8
#define QX_RG(i) (half_ * 8 + (i) / 2)
#define QX_DG(i) dg
#else
#define QX_RG(i) ((i) / 2 % 4)
#define QX_DG(i) (dg + (i) / 8)
#endif
#define QX_OUT(i, j) { float8 x; QX_CPY(x, o##i) const int rg = QX_RG(i), h = kv * HPG + H0 + rg / RW; \
    const float il = as_float(intel_sub_group_block_read((__local const uint*)fin[rg])); \
      EACH8(r) if ((rg % RW) * 8 + r < nrow) intel_sub_group_block_write((__global uint*)out + ((size_t)(m0 \
          + (rg % RW) * 8 + r) * nh + h) * HD + QX_DG(i) * 32 + (i & 1) * 16, as_uint(F8(x, r) * BC(il, r))); }
    QX_16(QX_OUT)
  }
}
#endif
