// The attention of a prompt chunk on Xe2's matrix units over the blocks of 4 keys its rows see, packed together (Qwen4
// on the Arc 140V, fast mode; ARC_ATTN_XP, zero/gemm/strategies/attn_xm.h; why and what it gave:
// docs/qwen4-prefill-log.md). attn_xm.cl takes eight rows through whole tiles of 16 keys: at 33,000 tokens half of the
// keys in those tiles are seen by none of the rows, and each product came with 26 other instructions, of which a thread
// issues one in four clocks: the matrix units ran a third of the time. Here
//  - 16 rows share a list of blocks (xp_list), 32 blocks a step, whatever tiles they lie in; the caches stay as they
//    are;
//  - in the scores the rows are the lanes: q is the products' weights, the keys their inputs, so scores come out
//    [key][16 rows] and maxima and sums over the keys need no reductions within a register; a scattered store turns the
//    weights into rows for the second product, whose weights are V's blocks;
//  - a work-group is a whole core: 16 threads make the scores (a head and half of a step's keys each), 16 the outputs
//    (16 of the 256 dims each, of all 8 heads), which also bring the next step's keys into local memory, once for all
//     heads.
// The same int8 q, K and V, scales and online softmax (in the log2 domain) as attn_xm.cl, the weights as bytes with a
// bound a row, step and half. Not bit for bit its results.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_ballot : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_non_uniform_arithmetic : enable
#define HD 256
#define NH 8     // (q heads a K / V head)
#define NR 16    // (rows a work-group)
#define BS 32    // (blocks a step)
#define BC(v, i) sub_group_broadcast(v, i)
#define UNR _Pragma("unroll")

#ifdef XP_LIST
// tl [row group][stride]: the blocks that one of the group's 16 rows sees, in order: the block | the rows' bits << 16;
// filled up to a multiple of BS with the last block and no rows. cnt [row group]: how many without those. qmask
// [T][qmw]: a row's bit b = block b, words past its last complete block's are not its own; its incomplete block is
// seen. grid (16 * groups), local 16
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xp_list(__global const uint* qmask, int qmw, int pos0, int T, __global uint* tl, __global int* cnt,
    int stride) {
  const int g = get_group_id(0), lane = get_sub_group_local_id(), m = g * NR + lane, nw = (pos0 + min(g * NR + NR - 1, T
      - 1)) / 128 + 1;
  // (a row's complete blocks; its incomplete one)
  const int nv = m < T ? (pos0 + m + 1) / 4 : 0, own = m < T && (pos0 + m + 1) % 4 ? nv : -1;
  __global uint* o = tl + (size_t)g * stride;
  int n = 0;
  uint last = 0;
  for (int w = 0; w < nw; ++w) {
    uint v = m < T && w < (nv + 31) / 32 ? qmask[(size_t)m * qmw + w] : 0u;
    if (own >= 0 && w == own / 32) v |= 1u << (own % 32);
    uint u = sub_group_non_uniform_reduce_or(v);
    while (u) {
      const uint b = ctz(u), rows = sub_group_ballot(((v >> b) & 1u) != 0).x & 0xFFFFu;
      u &= u - 1u;
      last = w * 32 + b;
      if (lane == 0) o[n] = last | rows << 16;
      ++n;
    }
  }
  if (lane == 0) cnt[g] = n;
  for (; n % BS; ++n)
    if (lane == 0) o[n] = last;
}
#endif

#ifdef XP_ATTN
#define R8(M) M("0") M("1") M("2") M("3") M("4") M("5") M("6") M("7")
#define XP_ZERO(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// 512 bytes of local memory (LD1 defines the registers, LD fills them again: volatile, so they keep their place among
// the products)
#define XP_LD1(v, p, o) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a32\n" : "=rw"(v) \
    : "rw"((uint)(p)));
#define XP_LD(v, p, o) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a32\n" :: "rw"(v), \
    "rw"((uint)(p)));
#define XP_ST(v, p, o) __asm__ volatile("lsc_store.slm (M1_NM, 1) flat[%1+" o "]:a32 %0:d64x64t\n" :: "rw"(v), \
    "rw"((uint)(p)));
// 8 blocks' weights [block][16 rows][4 keys] into local memory as [16 rows][8 blocks][4 keys]
#define XP_STT(v, a, o) __asm__ volatile("lsc_store.slm (M1_NM, 16) flat[%1+" o "]:a32 %0:d32x8\n" :: "rw"(v), "rw"(a));
// c [8 keys][16 rows] += keys [8][32 dims' bytes] (registers `o` of ka) times q [8 double words][16 rows]
#define XP_SMUL(c, w, ka, \
    o) __asm__ \
    volatile("{\n.decl WU v_type=G type=ud num_elts=128 alias=<%1,0>\n" \
             ".decl AU v_type=G type=ud num_elts=64 alias=<%2," o ">\n" \
  "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AU(0,0)\n}\n" :: "rw"(c), "rw"(w), "rw"(ka));
// 4 keys' 8 double words (words y ..) of the tile at p, keys x .. x + 3, a key a row of 32 bytes: into registers `o`
// (bytes) of v
#define XP_K2D(v, o, p, x, \
    y) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=32 alias=<%0," o \
    ">\nlsc_load_block2d.ugm (M1_NM, 1) DV:d32.4x8tn flat[%1,0x3F,0x3F,0x3F,%2," y "]\n}\n" :: "rw"(v), \
    "rw"((ulong)(p)), "rw"((uint)(x)));
#define XP_K2D1(v, o, p, x, \
    y) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=32 alias=<%0," o \
    ">\nlsc_load_block2d.ugm (M1_NM, 1) DV:d32.4x8tn flat[%1,0x3F,0x3F,0x3F,%2," y "]\n}\n" : "=rw"(v) \
    : "rw"((ulong)(p)), "rw"((uint)(x)));
// a block's values of 16 dims (a lane a dim: four neighbouring cache lines): into register `o` (bytes) of v
#define XP_VG(v, o, \
    a) __asm__ volatile("{\n.decl DV v_type=G type=ud num_elts=16 alias=<%0," o \
    ">\nlsc_load.ugm (M1_NM, 16) DV:d32 flat[%1]:a64\n}\n" :: "rw"(v), "rw"(a));
#define XP_VG1(v, o, \
    a) __asm__ volatile("{\n.decl DV v_type=G type=ud num_elts=16 alias=<%0," o \
    ">\nlsc_load.ugm (M1_NM, 16) DV:d32 flat[%1]:a64\n}\n" : "=rw"(v) : "rw"(a));
// c, d [8 rows][16 dims] = two groups of 32 keys: values v, w [8 blocks][16 dims][4 keys' bytes], weights p, q [16
// rows][32 keys] (c: rows 0 - 7, d: 8 - 15)
#define XP_PMUL(c, p, v, q, w, \
    o) __asm__ \
    volatile("{\n.decl VU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
             ".decl VW v_type=G type=ud num_elts=128 alias=<%4,0>\n" \
  ".decl PU v_type=G type=ud num_elts=64 alias=<%1," o ">\n.decl PW v_type=G type=ud num_elts=64 alias=<%3," o ">\n"  \
  "dpas.s8.u8.8.8 (M1_NM, 16) %0.0 %%null.0 VU.0 PU(0,0)\ndpas.s8.u8.8.8 (M1_NM, 16) %0.0 %0.0 VW.0 PW(0,0)\n}\n" \
      : "=rw"(c) : "rw"(p), "rw"(v), "rw"(q), "rw"(w));
// o [8 rows][16 dims] += c (int32) times b's lanes f, f + 1 .. (a value a row)
#define XP_ADD1(r, \
    l) "mov (M1_NM, 16) FV(" r ",0)<1> IV(" r ",0)<1;1,0>\nmad (M1_NM, 16) OV(" r ",0)<1> FV(" r ",0)<1;1,0> %2(0," l \
    ")<0;1,0> OV(" r ",0)<1;1,0>\n"
#define XP_OA(o, c, b, L0, L1, L2, L3, L4, L5, L6, \
    L7) __asm__ \
    volatile("{\n.decl OV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
             ".decl IV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
  ".decl FV v_type=G type=f num_elts=128 align=GRF\n" XP_ADD1("0", L0) XP_ADD1("1", L1) XP_ADD1("2", L2) XP_ADD1("3", \
      L3) XP_ADD1("4", L4) XP_ADD1("5", L5) XP_ADD1("6", L6) XP_ADD1("7", L7) "}\n" :: "rw"(o), "rw"(c), "rw"(b));
#define XP_OADD0(o, c, b) XP_OA(o, c, b, "0", "1", "2", "3", "4", "5", "6", "7")
#define XP_OADD1(o, c, b) XP_OA(o, c, b, "8", "9", "10", "11", "12", "13", "14", "15")
#define XP_MUL1(r, l) "mul (M1_NM, 16) OV(" r ",0)<1> OV(" r ",0)<1;1,0> %1(0," l ")<0;1,0>\n"
#define XP_OM(o, c, L0, L1, L2, L3, L4, L5, L6, \
    L7) __asm__ volatile("{\n.decl OV v_type=G type=f num_elts=128 alias=<%0,0>\n" XP_MUL1("0", L0) XP_MUL1("1", \
    L1) XP_MUL1("2", L2) XP_MUL1("3", L3) XP_MUL1("4", L4) XP_MUL1("5", L5) XP_MUL1("6", L6) XP_MUL1("7", \
    L7) "}\n" :: "rw"(o), "rw"(c));
#define XP_OMUL0(o, c) XP_OM(o, c, "0", "1", "2", "3", "4", "5", "6", "7")
#define XP_OMUL1(o, c) XP_OM(o, c, "8", "9", "10", "11", "12", "13", "14", "15")
// 8 keys' weights x [8][16 rows], times iv and rounded, as bytes into the double words of blocks (slot, slot + 1) of p:
// the low byte after adding 1.5 x 2^23
#define XP_BY1(r) "mad (M1_NM, 16) FV(" r ",0)<1> XV(" r ",0)<1;1,0> %2(0,0)<1;1,0> MG(0,0)<0;1,0>\n"
#define XP_BM(r, s, k) "mov (M1_NM, 16) PB(" s "," k ")<4> FB(" r ",0)<4;1,0>\n"
#define XP_BYTES(p, o, x, \
    iv) __asm__ volatile("{\n.decl PB v_type=G type=ub num_elts=128 alias=<%0," o \
    ">\n.decl FV v_type=G type=f num_elts=128 align=GRF\n.decl FB v_type=G type=ub num_elts=512 alias=<FV,0>\n" \
  ".decl XV v_type=G type=f num_elts=128 alias=<%1,0>\n.decl MG v_type=G type=f num_elts=1\n" \
  "mov (M1_NM, 1) MG(0,0)<1> 0x4B400000:f\n" R8(XP_BY1) \
  XP_BM("0", "0", "0") XP_BM("1", "0", "1") XP_BM("2", "0", "2") XP_BM("3", "0", "3") XP_BM("4", "1", "0") XP_BM("5", \
      "1", "1") XP_BM("6", "1", "2") XP_BM("7", "1", "3") "}\n" \
  :: "rw"(p), "rw"(x), "rw"(iv));

// Local memory: two steps' keys [2][16 groups of 8 keys][8 slices of 32 dims][8 keys][32], two steps' weights [2][8
// heads][2 halves][2 groups of 8 blocks][8 blocks][16 rows][4 keys], then a score thread's bounds and maxima [2][16][b
// 16, r 16] and at the end its sums [16][lw 16, r 16]
#define SL_P 65536
#define SL_B 98304
#define SL_F 102400
#define SL_N 104448

// qi [T][nh][HD] int8, qsc [T][nh]; kq [kv head][cap / 16][64 words][16 keys], vq [kv head][cap / 16][HD][16 keys], ksc
// / vsc [kv head][cap]; out [T][nh][HD] floats. tl, cnt: xp_list's; stride 0: every block up to a row's own key. grid
// (ceil(T / 16) * 512, kv heads), local (512, 1) A step s: the outputs' threads load step s + 1's keys and add step s -
//  1, the scores' threads make step s; they meet at its end.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void xp_attn(__global const uchar* qi, __global const float* qsc, __global const uchar* kq,
    __global const float* ksc, __global const uchar* vq,
                      __global const float* vsc, int cap, int nh, int pos0, int T, __global float* out,
                          __global const uint* tl, __global const int* cnt, int stride) {
  __local ulong8 sl[SL_N / 64];
  const uint sb = (uint)(ulong)sl;
  // (the latest rows, the most keys, first)
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), kv = get_group_id(1), gr = (int)get_num_groups(0)
      - 1 - (int)get_group_id(0);
  const int m0 = gr * NR, nrow = min(NR, T - m0), pfirst = pos0 + m0, plast = pfirst + nrow - 1, mine = min(lane, nrow
      - 1);
  const size_t kvt = (size_t)kv * (cap / 16) * 4096;  // (a tile of 16 keys: 4,096 bytes in either cache)
  __global const uint* lp = tl + (size_t)gr * stride;
  const int n = BC(stride ? cnt[gr] : plast / 4 + 1, 0), ns = (n + BS - 1) / BS;
#define XP_ENT(d, s) d = stride ? intel_sub_group_block_read2(lp + (s) * BS) \
                                : (uint2)(min((s) * BS + lane, n - 1) | ((s) * BS + lane < n ? 0xFFFF0000u : 0u), \
                                    min((s) * BS + 16 + lane, n - 1) | ((s) * BS + 16 + lane < n ? 0xFFFF0000u : 0u))
  uint2 en;  // (a step's 32 entries)
  if (sg < 16) {
    // ---- the scores and the weights of head sg / 2, blocks 16 half .. of a step
    const int h = kv * NH + sg / 2, half_ = sg & 1;
    const size_t qr = (size_t)(m0 + mine) * nh + h;
    int8 q[8];  // [8 slices of 32 dims][8 double words][16 rows]
    UNR for (int z = 0; z < 8; ++z) q[z] = vload8(z, (__global const int*)(qi + qr * HD));
    const float qs = qsc[qr] * M_LOG2E_F;
    // (the largest score so far; far above a hidden key's -1e30 qs, so that a row that sees none of the keys gets
    //  weights of 0)
    float mx = -1e10f, lw = 0.0f;
    __global const float *kss = ksc + (size_t)kv * cap, *vss = vsc + (size_t)kv * cap;
    XP_ENT(en, 0);
    uint e = half_ ? en.s1 : en.s0;  // (lane l: block l)
    float4 ks1 = vload4(e & 0xFFFFu, kss), vs1 = vload4(e & 0xFFFFu, vss);
    __attribute__((opencl_unroll_hint(1))) for (int s = -1; s <= ns; ++s) {
      if (s >= 0 && s < ns) {
        const uint en0 = e;
        const float4 ks = ks1, vs = vs1;
        if (s + 1 < ns) {
          XP_ENT(en, s + 1);
          e = half_ ? en.s1 : en.s0;
          ks1 = vload4(e & 0xFFFFu, kss), vs1 = vload4(e & 0xFFFFu, vss);
        }
        float8 y[8];  // [8 groups of 8 keys][key][16 rows]
        {
          int8 c0, c1, c2, c3, c4, c5, c6, c7;
          XP_ZERO(c0) XP_ZERO(c1) XP_ZERO(c2) XP_ZERO(c3) XP_ZERO(c4) XP_ZERO(c5) XP_ZERO(c6) XP_ZERO(c7)
          const uint kb = sb + (s & 1) * 32768 + half_ * 16384;
          ushort16 a0, a1, a2, a3, b0, b1, b2, b3;  // (two groups of 8 keys: one in the products, one on its way)
          XP_LD1(a0, kb, "0x0") XP_LD1(a1, kb, "0x200") XP_LD1(a2, kb, "0x400") XP_LD1(a3, kb, "0x600")
          XP_LD1(b0, kb, "0x800") XP_LD1(b1, kb, "0xA00") XP_LD1(b2, kb, "0xC00") XP_LD1(b3, kb, "0xE00")
#define XP_Z2(c, d, z, a, b, o) XP_SMUL(c, q[z], a, o) XP_SMUL(d, q[z], b, o)
#define XP_G2(c, d, L0, L1, L2, L3) XP_Z2(c, d, 0, a0, b0, "0") XP_Z2(c, d, 1, a0, b0, "256") L0 XP_Z2(c, d, 2, a1, \
    b1, "0") XP_Z2(c, d, 3, a1, b1, "256") L1 \
          XP_Z2(c, d, 4, a2, b2, "0") XP_Z2(c, d, 5, a2, b2, "256") L2 XP_Z2(c, d, 6, a3, b3, "0") XP_Z2(c, d, 7, a3, \
              b3, "256") L3
#define XP_GN(c, d, p) XP_G2(c, d, XP_LD(a0, kb, p "000") XP_LD(b0, kb, p "800"), XP_LD(a1, kb, p "200") XP_LD(b1, kb, \
    p "A00"), XP_LD(a2, kb, p "400") XP_LD(b2, kb, p "C00"), XP_LD(a3, kb, p "600") XP_LD(b3, kb, p "E00"))
          XP_GN(c0, c1, "0x1") XP_GN(c2, c3, "0x2") XP_GN(c4, c5, "0x3") XP_G2(c6, c7, , , , )
#define XP_Y(g, c) UNR for (int r = 0; r < 8; ++r) { const int b = (g) * 2 + r / 4; \
            const float v = convert_float(((const int*)&c)[r]) * BC(((const float*)&ks)[r % 4], b); \
                ((float*)&y[g])[r] = ((BC(en0, b) >> (16 + lane)) & 1u) != 0 ? v : -1e30f; }
          XP_Y(0, c0) XP_Y(1, c1) XP_Y(2, c2) XP_Y(3, c3) XP_Y(4, c4) XP_Y(5, c5) XP_Y(6, c6) XP_Y(7, c7)
        }
        if ((BC(en0, 15) & 0xFFFFu) * 4 + 3 > pfirst)  // (blocks that reach past a row's own key)
          UNR for (int k = 0; k < 64; ++k) {
            const int key = (int)(BC(en0, k / 4) & 0xFFFFu) * 4 + k % 4;
            ((float*)&y[k / 8])[k % 8] = key <= pfirst + lane ? ((float*)&y[k / 8])[k % 8] : -1e30f;
          }
        float8 mm = fmax(fmax(fmax(y[0], y[1]), fmax(y[2], y[3])), fmax(fmax(y[4], y[5]), fmax(y[6], y[7])));
        const float4 m4 = fmax(mm.lo, mm.hi);
        const float2 m2 = fmax(m4.lo, m4.hi);
        const float mn = fmax(mx, fmax(m2.x, m2.y) * qs);
        lw *= native_exp2(mx - mn), mx = mn;
        float bm = 1e-20f;
        // (side by side: a sum waits ten clocks for the one before)
        float l4[4] = {0.0f, 0.0f, 0.0f, 0.0f}, b4[4] = {1e-20f, 1e-20f, 1e-20f, 1e-20f};
        UNR for (int k = 0; k < 64; ++k) {
          const float w = native_exp2(fma(((const float*)&y[k / 8])[k % 8], qs, -mn));
          l4[k % 4] += w;
          const float u = w * BC(((const float*)&vs)[k % 4], k / 4);
          b4[k % 4] = fmax(b4[k % 4], u), ((float*)&y[k / 8])[k % 8] = u;
        }
        lw += (l4[0] + l4[1]) + (l4[2] + l4[3]), bm = fmax(fmax(b4[0], b4[1]), fmax(b4[2], b4[3]));
        const float iv = 255.0f * native_recip(bm);
        uint8 p0, p1;
        XP_ZERO(p0) XP_ZERO(p1)
        XP_BYTES(p0, "0", y[0], iv) XP_BYTES(p0, "128", y[1], iv) XP_BYTES(p0, "256", y[2], iv) XP_BYTES(p0, "384",
            y[3], iv)
        XP_BYTES(p1, "0", y[4], iv) XP_BYTES(p1, "128", y[5], iv) XP_BYTES(p1, "256", y[6], iv) XP_BYTES(p1, "384",
            y[7], iv)
        const uint pb = sb + SL_P + (s & 1) * 16384 + sg * 1024;
        const uint pa_ = pb + lane * 32;
        XP_STT(p0, pa_, "0x0") XP_STT(p1, pa_, "0x200")
        intel_sub_group_block_write2((__local uint*)((__local uchar*)sl + SL_B + (s & 1) * 2048 + sg * 128),
            as_uint2((float2)(bm * (1.0f / 255.0f), mx)));
      }
      if (s == ns) intel_sub_group_block_write2((__local uint*)((__local uchar*)sl + SL_F + sg * 128),
          as_uint2((float2)(lw, mx)));
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  } else {
    // ---- the outputs: dims 16 j .. of the 8 heads' rows; before them the keys of blocks 2 j and 2 j + 1 of the next
    // step
    const int j = sg - 16;
    __global const uchar *kt = kq + kvt, *vt = vq + kvt + j * 256;
    float8 o[8][2];  // [head][rows 0 - 7, 8 - 15][row][16 dims]
    float ro[8];
    UNR for (int h = 0; h < 8; ++h) {
      XP_ZERO(o[h][0]) XP_ZERO(o[h][1])
      ro[h] = -1e10f;
    }
    uint2 e0 = 0, e1 = 0;  // (step s's entries, step s - 1's)
    XP_ENT(en, 0);
    __attribute__((opencl_unroll_hint(1))) for (int s = -1; s <= ns; ++s) {
      if (s >= 1) {
        __local const uchar* bs = (__local const uchar*)sl + SL_B + ((s - 1) & 1) * 2048;
        float bf[8][2];  // [head][half]: what a weight's unit is worth in the outputs' scale
        float8 br[4];  // [2 heads][head][half][bound, largest score]
        UNR for (int i = 0; i < 4; ++i) { const uint a_ = (uint)(ulong)bs + i * 512;
            __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1]:a32\n" : "=rw"(br[i]) : "rw"(a_)); }
        UNR for (int h = 0; h < 8; ++h) {
          const float4 q4 = h % 2 ? br[h / 2].hi : br[h / 2].lo;
          const float2 a = q4.lo, b = q4.hi;
          const float r = fmax(a.y, b.y);
          if (sub_group_any(r > ro[h] + 60.0f)) {  // (always at a row's first keys: its sums are zero then)
            const float to = r > ro[h] + 60.0f ? r : ro[h], f = native_exp2(ro[h] - to);
            XP_OMUL0(o[h][0], f) XP_OMUL1(o[h][1], f)
            ro[h] = to;
          }
          bf[h][0] = a.x * native_exp2(a.y - ro[h]), bf[h][1] = b.x * native_exp2(b.y - ro[h]);
        }
        UNR for (int a = 0; a < 2; ++a) {
          int8 v0, v1;  // [8 blocks][16 dims][4 keys]: the first 8 blocks of the half, the others
          {
            // (a block's first dim, from the K / V head's start)
            const uint ex = a ? e1.s1 : e1.s0, tb_ = ((ex & 0xFFFCu) << 10) + (ex & 3u) * 4;
            const ulong vl = (ulong)vt + (ulong)(lane * 16);
#define XP_VB(v, o, i) { const ulong ga = vl + BC(tb_, i); XP_VG(v, o, ga) }
            { const ulong ga = vl + BC(tb_, 0); XP_VG1(v0, "0", ga) }
            XP_VB(v0, "64", 1) XP_VB(v0, "128", 2) XP_VB(v0, "192", 3) XP_VB(v0, "256", 4) XP_VB(v0, "320", 5) XP_VB(v0,
                "384", 6) XP_VB(v0, "448", 7)
            { const ulong ga = vl + BC(tb_, 8); XP_VG1(v1, "0", ga) }
            XP_VB(v1, "64", 9) XP_VB(v1, "128", 10) XP_VB(v1, "192", 11) XP_VB(v1, "256", 12) XP_VB(v1, "320",
                13) XP_VB(v1, "384", 14) XP_VB(v1, "448", 15)
          }
          const uint pb = sb + SL_P + ((s - 1) & 1) * 16384 + a * 1024;
          uint8 p0, p1, p2, p3;  // (a head's weights and the next one's)
          XP_LD1(p0, pb, "0x0") XP_LD1(p1, pb, "0x200") XP_LD1(p2, pb, "0x800") XP_LD1(p3, pb, "0xA00")
#define XP_H(h, pa, pc, LA) { int8 c, d; XP_PMUL(c, pa, v0, pc, v1, "0") XP_PMUL(d, pa, v0, pc, v1, \
    "256") LA XP_OADD0(o[h][0], c, bf[h][a]) XP_OADD1(o[h][1], d, bf[h][a]) }
          XP_H(0, p0, p1, XP_LD(p0, pb, "0x1000") XP_LD(p1, pb, "0x1200"))
          XP_H(1, p2, p3, XP_LD(p2, pb, "0x1800") XP_LD(p3, pb, "0x1A00"))
          XP_H(2, p0, p1, XP_LD(p0, pb, "0x2000") XP_LD(p1, pb, "0x2200"))
          XP_H(3, p2, p3, XP_LD(p2, pb, "0x2800") XP_LD(p3, pb, "0x2A00"))
          XP_H(4, p0, p1, XP_LD(p0, pb, "0x3000") XP_LD(p1, pb, "0x3200"))
          XP_H(5, p2, p3, XP_LD(p2, pb, "0x3800") XP_LD(p3, pb, "0x3A00"))
          XP_H(6, p0, p1, )
          XP_H(7, p2, p3, )
        }
      }
      e1 = e0, e0 = en;
      if (s + 1 < ns) {  // (step s + 1's keys, now e0)
        ushort16 k0, k1, k2, k3;
        const uint ea = BC(j < 8 ? e0.s0 : e0.s1, (j & 7) * 2) & 0xFFFFu, eb = BC(j < 8 ? e0.s0 : e0.s1, (j & 7) * 2
            + 1) & 0xFFFFu;
        __global const uchar *ta = kt + (size_t)(ea / 4) * 4096, *tb = kt + (size_t)(eb / 4) * 4096;
        const uint xa = ea % 4 * 4, xb = eb % 4 * 4;
#define XP_KP(v, y0, y1) XP_K2D1(v, "0", ta, xa, y0) XP_K2D(v, "128", tb, xb, y0) XP_K2D(v, "256", ta, xa, \
    y1) XP_K2D(v, "384", tb, xb, y1)
        XP_KP(k0, "0x0", "0x8") XP_KP(k1, "0x10", "0x18") XP_KP(k2, "0x20", "0x28") XP_KP(k3, "0x30", "0x38")
        const uint kb = sb + ((s + 1) & 1) * 32768 + j * 2048;
        XP_ST(k0, kb, "0x0") XP_ST(k1, kb, "0x200") XP_ST(k2, kb, "0x400") XP_ST(k3, kb, "0x600")
        if (s + 2 < ns) XP_ENT(en, s + 2);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    UNR for (int h = 0; h < 8; ++h) {
      __local const uchar* fs = (__local const uchar*)sl + SL_F + h * 256;
      const float2 a = as_float2(intel_sub_group_block_read2((__local const uint*)fs)), b =
          as_float2(intel_sub_group_block_read2((__local const uint*)(fs + 128)));
      const float il = 1.0f / fmax(a.x * native_exp2(a.y - ro[h]) + b.x * native_exp2(b.y - ro[h]), 1e-30f);
      UNR for (int r = 0; r < 16; ++r)
        if (r < nrow) intel_sub_group_block_write((__global uint*)(out + ((size_t)(m0 + r) * nh + kv * NH + h) * HD + j
            * 16), as_uint(((float*)&o[h][r / 8])[r % 8] * BC(il, r)));
    }
  }
}
#endif
