// A prompt chunk's IQ4_XS / Q4_K experts on the matrix units of Xe2 with one scale a weight row and one an input row (Qwen4 on
// the Arc 140V, fast mode; ARC_MOE_XM). gemm.cl's moe_xs keeps the file's scale of every 32 weights and the input's of every 32
// values beside the sums, ~24 instructions for each product instruction and a table lookup a weight: 7 % of the units' speed. Here
//  - the weights are decoded to int8 with one scale a row (its bound from a table made once, xm_rows), the codebook as a polynomial;
//  - so a product is a chain of int8 products over the whole row, for 32 output rows and a tile of up to 64 slots at once.
// The registers are placed by hand (inline vISA) as in neutrino_x.cl's nt_mm: sums, inputs and codes are defined once and changed
// in place, the next inputs and codes asked for as soon as the ones before have been read (only for what inline code alone reads:
// to the compiler such a register never changes). 256 registers.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// -DXM_GU: gate and up, IQ4_XS, K 2048: an item is 16 gate rows and the same 16 up rows, out silu(gate) up as halves [slot][N].
// else the down projection, Q4_K, K 512: 32 rows, out halves [slot][N] times the slot's routing weight
#ifdef XM_GU
#define KK 2048
#define NN 512
#define SBB 136      // (a superblock: d, scales_h, scales_l[4], qs[128])
#define SBQ 2        // (its codes' first dword)
#define PM1 "0x43F"  // (a row's bytes less one)
#define ROWS 16      // (an item's outputs)
#define PARTS 2
typedef uint2 hdr_t;
#define HDW_ 2
#else
#define KK 512
#define NN 2048
#define SBB 144      // (d, dmin, scales[12], qs[128])
#define SBQ 4
#define PM1 "0x11F"
#define ROWS 32
#define PARTS 1
typedef uint4 hdr_t;
#define HDW_ 4
#endif
#define SBD (SBB / 4)
#define RB (KK / 256 * SBB)

// (a small scale is a denormal half)
inline float xm_half(uint v) { return vload_half(0, (const __private half*)&v); }
#define XM_CAT(a, b) XM_CAT_(a, b)
#define XM_CAT_(a, b) a##b
#ifdef XM_PL  // (records with 16 rows side by side: dword x of row r at x * 16 + r of the rows' block)
#define XM_SZ_2 "16"
#define XM_SZ_4 "32"
#define XM_SZ_8 "64"
#define XM_2D1(v, p, x, n) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x" XM_CAT(XM_SZ_, n) "t flat[%1]:a64\n" : "=rw"(v) : "rw"((ulong)(p) + (ulong)((x) * 64)));
#define XM_2D(v, p, x, n) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x" XM_CAT(XM_SZ_, n) "t flat[%1]:a64\n" :: "rw"(v), "rw"((ulong)(p) + (ulong)((x) * 64)));

#else
#define XM_2D1(v, p, x, n) XM_2D1_(v, p, x, n)
#define XM_2D(v, p, x, n) XM_2D_(v, p, x, n)
#define XM_2D1_(v, p, x, n) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32." #n "x16tn flat[%1," PM1 ",0xF," PM1 ",%2,0x0]\n" : "=rw"(v) : "rw"((ulong)(p)), "rw"(x));
#define XM_2D_(v, p, x, n) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32." #n "x16tn flat[%1," PM1 ",0xF," PM1 ",%2,0x0]\n" :: "rw"(v), "rw"((ulong)(p)), "rw"(x));
#endif
// 64 bytes of 16 rows into the core's cache (x: the first byte)
#define XM_PRE(p, x) { const int x_ = x; __asm__ volatile("lsc_load_block2d.ugm.ca.ca (M1_NM, 1) %%null:d8.64x16nn flat[%0," PM1 ",0xF," PM1 ",%1,0x0]\n" :: "rw"((ulong)(p)), "rw"(x_)); }

// ---- the rows' scales
#ifdef XM_GU
inline float xm_d(hdr_t h) { return xm_half(h.s0); }
inline float xm_ls(hdr_t h, int ib) { return convert_float((int)(((h.s1 >> (4 * ib)) & 15) | (((h.s0 >> (16 + 2 * ib)) & 3) << 4)) - 32); }
inline float xm_bound(hdr_t h, int ib) { return fabs(xm_ls(h, ib) * xm_d(h)) * 1.008f; }  // (d may be negative; code 0 is -127.7: it must not become 128)
inline uint xm_2h(float v) { const ushort h = as_ushort(convert_half(v)); return upsample(h, h); }
inline uint3 xm_m(hdr_t h, int ib, float f) { const float m = xm_ls(h, ib) * f; return (uint3)(xm_2h(m * 11.370617f), xm_2h(m * 0.058629f), xm_2h(m * 0.082371f)); }
#else
// (d sc and dmin m of block ib: 6 bits each, the upper two of blocks 4-7 beside blocks 0-3's)
inline float2 xm_dm(hdr_t h, int ib) {
  const int s = 8 * (ib & 3);
  const uint a = (h.s1 >> s) & 255, b = (h.s2 >> s) & 255, c = (h.s3 >> s) & 255;
  const uint sc = ib < 4 ? a & 63 : (c & 15) | (a >> 6 << 4), mn = ib < 4 ? b & 63 : (c >> 4) | (b >> 6 << 4);
  return (float2)(xm_half(h.s0) * convert_float(sc), xm_half(h.s0 >> 16) * convert_float(mn));
}
inline float xm_d(hdr_t h) { return 1.0f; }
inline float xm_bound(hdr_t h, int ib) { const float2 v = xm_dm(h, ib); return fmax(fabs(v.y), fabs(15.0f * v.x - v.y)) * (1.0f / 127.0f); }
inline uint2 xm_m(hdr_t h, int ib, float f) {  // (the codes come as 16 + q)
  const float2 v = xm_dm(h, ib) * f;
  const ushort a = as_ushort(convert_half(v.x)), b = as_ushort(convert_half(-v.y - 16.0f * v.x));
  return (uint2)(upsample(a, a), upsample(b, b));
}
#endif

#ifdef XM_ROWS
// xs [expert][part][NN]: each row's scale, the largest value a block of it can hold / 127, as halves times 4,096. grid (16 * PARTS * NN / 16, NE), local (16, 1);
// ids: the experts to do, n of them
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_rows(__global const ulong* xaddr, int xo0, int xo1, __global ushort* xs, __global const int* ids) {
  const int g = get_group_id(0), e = ids[get_group_id(1)], pt = g / (NN / 16), b = g % (NN / 16);
  __global const uchar* p = (__global const uchar*)xaddr[e] + (pt ? xo1 : xo0) + (size_t)b * 16 * RB;
  float m = 1e-7f;
  _Pragma("unroll") for (int s = 0; s < KK / 256; ++s) {
    hdr_t h;
    const int x = s * SBD;
    XM_2D1(h, p, x, HDW_)
    _Pragma("unroll") for (int i = 0; i < 8; ++i) m = fmax(m, xm_bound(h, i));
  }
  intel_sub_group_block_write_us(xs + ((size_t)e * PARTS + pt) * NN + b * 16, as_ushort(convert_half(m * (4096.0f * 1.0005f))));
}
#endif

#ifdef XM_MM
// ---- 32 values of 16 rows: R registers of 4-bit codes, W the 8 registers of int8 words. A half's low byte after adding 1536 is the
// rounded value. The codes become halves without a conversion, which takes three instructions: 64 + q is 0x5400 | q << 4. A word of codes
// has four: EL its value 0's low one, EH the high one, FL / FH those of value 1; a register then holds two values of 16 rows
#define XM_DECL                                                                                                 \
  "{\n.decl R v_type=G type=uw num_elts=256 alias=<%1,0>\n.decl WH v_type=G type=hf num_elts=256 alias=<%0,0>\n" \
  ".decl WB v_type=G type=ub num_elts=512 alias=<%0,0>\n"                                                       \
  ".decl X v_type=G type=hf num_elts=256 align=GRFx2\n.decl XW v_type=G type=uw num_elts=256 alias=<X,0>\n.decl XB v_type=G type=ub num_elts=512 alias=<X,0>\n" \
  ".decl T v_type=G type=uw num_elts=32 align=GRF\n"
#ifdef XM_GU
#define XM_CODE(v, r, op, n) op " (M1_NM, 32) T(0,0)<1> R(" r ",0)<1;1,0> " n ":uw\nbfn.xF8 (M1_NM, 32) XW(" v ",0)<1> T(0,0)<1;1,0> 0xF0:uw 0x5400:uw\n"
#define XM_EL(v, r) XM_CODE(v, r, "shl", "0x4")
#define XM_EH(v, r) "bfn.xF8 (M1_NM, 32) XW(" v ",0)<1> R(" r ",0)<1;1,0> 0xF0:uw 0x5400:uw\n"
#define XM_FL(v, r) XM_CODE(v, r, "shr", "0x4")
#define XM_FH(v, r) XM_CODE(v, r, "shr", "0x8")
// (IQ4_XS's 16 values as y (C1 + y (C2 + y C3)), y = q - 7.9375, at most 0.75 of 127 off, 0.5 on average; the rows' factors in the
// coefficients: %2 - %4, each twice)
#define XM_DECC ".decl C1 v_type=G type=hf num_elts=32 alias=<%2,0>\n.decl C2 v_type=G type=hf num_elts=32 alias=<%3,0>\n.decl C3 v_type=G type=hf num_elts=32 alias=<%4,0>\n"
#define XM_3(d, y, p)                                                                                           \
  "add (M1_NM, 32) X(" y ",0)<1> X(" y ",0)<1;1,0> 0xD47F:hf\n"                                                  \
  "mad (M1_NM, 32) X(" p ",0)<1> X(" y ",0)<1;1,0> C3(0,0)<1;1,0> C2(0,0)<1;1,0>\n"                              \
  "mad (M1_NM, 32) X(" p ",0)<1> X(" p ",0)<1;1,0> X(" y ",0)<1;1,0> C1(0,0)<1;1,0>\n"                           \
  "mad (M1_NM, 32) " d "<1> X(" p ",0)<1;1,0> X(" y ",0)<1;1,0> 0x6600:hf\n"
#define XM_JOIN(w, p) "mov (M1_NM, 32) WB(" w ",1)<2> XB(" p ",0)<2;1,0>\n"
// (register r of the codes: words w and w4 = w + 4 of the block: its values 0-15 are in the low codes, 16-31 in the high ones)
#define XM_REG(r, w, w4)                                                                                        \
  XM_EL("0", r) XM_FL("2", r) XM_EH("4", r) XM_FH("6", r)                                                       \
  XM_3("WH(" w ",0)", "0", "1") XM_3("X(3,0)", "2", "3") XM_3("WH(" w4 ",0)", "4", "5") XM_3("X(7,0)", "6", "7") \
  XM_JOIN(w, "3") XM_JOIN(w4, "7")
#define XM_DEC0(w, r, h, f, ib) { const uint3 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC               \
  XM_REG("0", "0", "4") XM_REG("1", "1", "5") XM_REG("2", "2", "6") XM_REG("3", "3", "7") "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1), "rw"(m_.s2)); }
#define XM_DEC1(w, r, h, f, ib) { const uint3 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC               \
  XM_REG("4", "0", "4") XM_REG("5", "1", "5") XM_REG("6", "2", "6") XM_REG("7", "3", "7") "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1), "rw"(m_.s2)); }
#else
// (as 16 + q, 0x4C00 | q << 6: the offset, which takes the 16 out again, keeps a quarter's precision)
#define XM_CODE(v, r, op, n) op " (M1_NM, 32) T(0,0)<1> R(" r ",0)<1;1,0> " n ":uw\nbfn.xF8 (M1_NM, 32) XW(" v ",0)<1> T(0,0)<1;1,0> 0x3C0:uw 0x4C00:uw\n"
#define XM_EL(v, r) XM_CODE(v, r, "shl", "0x6")
#define XM_EH(v, r) XM_CODE(v, r, "shl", "0x2")
#define XM_FL(v, r) XM_CODE(v, r, "shr", "0x2")
#define XM_FH(v, r) XM_CODE(v, r, "shr", "0x6")
#define XM_DECC ".decl M v_type=G type=hf num_elts=32 alias=<%2,0>\n.decl O v_type=G type=hf num_elts=32 alias=<%3,0>\n"
#define XM_1(p) "mad (M1_NM, 32) X(" p ",0)<1> X(" p ",0)<1;1,0> M(0,0)<1;1,0> O(0,0)<1;1,0>\n"
#define XM_REG(w, E, F)  /* (codes of one kind: word w of a block's 32 values) */                              \
  E("0", w) F("1", w) XM_1("0") XM_1("1") "add (M1_NM, 32) WH(" XM_W(w) ",0)<1> X(0,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) X(1,0)<1> X(1,0)<1;1,0> 0x6600:hf\n" \
  "mov (M1_NM, 32) WB(" XM_W(w) ",1)<2> XB(1,0)<2;1,0>\n"
#define XM_W(w) w
#define XM_ALL(E, F) XM_REG("0", E, F) XM_REG("1", E, F) XM_REG("2", E, F) XM_REG("3", E, F) XM_REG("4", E, F) XM_REG("5", E, F) XM_REG("6", E, F) XM_REG("7", E, F)
#define XM_DEC0(w, r, h, f, ib) { const uint2 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC XM_ALL(XM_EL, XM_FL) "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1)); }
#define XM_DEC1(w, r, h, f, ib) { const uint2 m_ = xm_m(h, ib, f); __asm__ volatile(XM_DECL XM_DECC XM_ALL(XM_EH, XM_FH) "}\n" :: "rw"(w), "rw"(r), "rw"(m_.s0), "rw"(m_.s1)); }
#endif

// ---- the sums, inputs and products, as neutrino_x.cl's
#define XM_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\nmov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define XM_HEX(g) XM_HEX_(g)
#define XM_HEX_(g) XM_HEX##g
#define XM_HEX0 "0x0"
#define XM_HEX2 "0x200"
#define XM_HEX4 "0x400"
#define XM_HEX6 "0x600"
#define XM_ASK1(g, g1, w) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" XM_HEX(g) "]:a64\n" : "=rw"(a##g) : "rw"((ulong)ap));
#define XM_ASK(g, g1, w) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" XM_HEX(g) "]:a64\n" :: "rw"(a##g), "rw"((ulong)ap));
#define XM_MUL(cx, cy, g, w)                                                                                    \
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n.decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n"                                               \
          "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n"                                              \
          :: "rw"(cx), "rw"(cy), "rw"(a##g), "rw"(w));
#define XM_LO(g, g1, w) XM_MUL(c##g, c##g1, g, w)
#define XM_HI(g, g1, w) XM_MUL(d##g, d##g1, g, w)
#define XM_G2(M, x) M(0, 1, x)
#define XM_G4(M, x) XM_G2(M, x) M(2, 3, x)
#define XM_G6(M, x) XM_G4(M, x) M(4, 5, x)
#define XM_G8(M, x) XM_G6(M, x) M(6, 7, x)
#define XM_ACCS int8 c0, int8 c1, int8 c2, int8 c3, int8 c4, int8 c5, int8 c6, int8 c7, int8 d0, int8 d1, int8 d2, int8 d3, int8 d4, int8 d5, int8 d6, int8 d7
#define XM_REFS c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7
#ifndef AHEAD
#ifdef XM_PL
#define AHEAD 0
#else
#define AHEAD 4  // (lines of 64 bytes the rows are fetched ahead of their use; a step of 64 columns takes ~half of one)
#endif
#endif
// pa, pb: the item's two blocks of 16 rows; ap: the tile's inputs, SS bytes a piece of 32 columns; ia, ib: the rows' 1 / scale
#define XM_TILEG(G)                                                                                             \
  inline __attribute__((always_inline)) void xm_tile##G(__global const uchar* pa, __global const uchar* pb, __global const uchar* ap, \
                                                        const int nr, const float ia, const float ib, XM_ACCS) { \
    const int SS = nr * 32;                                                                                     \
    ushort16 a0, a2, a4, a6;                                                                                    \
    int8 wa, wb;                                                                                                \
    uint8 ra, rb;                                                                                               \
    hdr_t ha = 0, hb = 0, na, nb;                                                                               \
    float fa_ = 0, fb_ = 0;                                                                                     \
    int x = 0, xq = SBQ;                                                                                        \
    XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_) XM_2D1(ra, pa, xq, 8) XM_2D1(rb, pb, xq, 8)                   \
    _Pragma("unroll") for (int l = 1; l < AHEAD; ++l) { XM_PRE(pa, l * 64) XM_PRE(pb, l * 64) }                  \
    XM_G##G(XM_ASK1, 0)                                                                                         \
    XM_DEF(wa) XM_DEF(wb)                                                                                       \
    __attribute__((opencl_unroll_hint(1))) for (int t = 0; t < KK / 64; ++t) {                                  \
      const int i2 = 2 * (t & 3);                                                                               \
      if (i2 == 0) { /* (a superblock's header: the next one asked for) */                                      \
        ha = na, hb = nb, fa_ = xm_d(ha) * ia, fb_ = xm_d(hb) * ib, x += SBD;                                   \
        XM_2D1(na, pa, x, HDW_) XM_2D1(nb, pb, x, HDW_)                                                           \
      }                                                                                                         \
      if (AHEAD > 0 && (t & 1) == 0) { const int l = t * SBD / 128 + AHEAD; if (l * 64 < RB) { XM_PRE(pa, l * 64) XM_PRE(pb, l * 64) } } \
      XM_DEC0(wa, ra, ha, fa_, i2) XM_DEC0(wb, rb, hb, fb_, i2)                                                  \
      XM_G##G(XM_LO, wa) XM_G##G(XM_HI, wb) ap += SS; XM_G##G(XM_ASK, 0)                                           \
      XM_DEC1(wa, ra, ha, fa_, i2 + 1) XM_DEC1(wb, rb, hb, fb_, i2 + 1)                                          \
      xq += i2 == 6 ? 8 + SBQ : 8;                                                                              \
      XM_2D(ra, pa, xq, 8) XM_2D(rb, pb, xq, 8)                                                                 \
      XM_G##G(XM_LO, wa) XM_G##G(XM_HI, wb) ap += SS; XM_G##G(XM_ASK, 0)                                           \
    }                                                                                                           \
  }
XM_TILEG(2)
XM_TILEG(4)
XM_TILEG(6)
XM_TILEG(8)
#define XM_RUN(G) xm_tile##G(pa, pb, ap, nr, 1.0f / xa, 1.0f / xb, XM_REFS);

// ---- the output, a group's 8 rows in one message
#define XM_FLT(v, c)                                                                                            \
    __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n.decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
      "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                 \
      "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#ifdef XM_GU
typedef ushort8 out_t;
#ifdef XM_DBG
#define XM_SET(o, i, x, y) ((ushort*)&o)[i] = as_ushort(convert_half(XM_DBG ? (y) : (x)));
#else
#define XM_SET(o, i, x, y) { const float g_ = x; ((ushort*)&o)[i] = as_ushort(convert_half(g_ * (y) * native_recip(1.0f + native_exp(-g_)))); }
#endif
#define XM_ST8(o, x, y) __asm__ volatile("lsc_store_block2d.ugm (M1_NM, 1) flat[%0,0x3FF,0xFFFFFF,0x3FF,%1,%2] %3:d16.16x8nn\n" :: "rw"((ulong)out), "rw"(x), "rw"(y), "rw"(o));
#define XM_ST1(o, i, at) intel_sub_group_block_write_us(out + (at), ((ushort*)&o)[i]);
#define XM_FA(slot) fa[ix[slot]]
#else
typedef ushort16 out_t;
#define XM_SET(o, i, x, y) ((ushort*)&o)[2 * i] = as_ushort(convert_half(x)), ((ushort*)&o)[2 * i + 1] = as_ushort(convert_half(y));
#define XM_ST8(o, x, y) __asm__ volatile("lsc_store_block2d.ugm (M1_NM, 1) flat[%0,0xFFF,0xFFFFFF,0xFFF,%1,%2] %3:d16.32x8nn\n" :: "rw"((ulong)out), "rw"(x), "rw"(y), "rw"(o));
#define XM_ST1(o, i, at) intel_sub_group_block_write_us2(out + (at), (ushort2)(((ushort*)&o)[2 * i], ((ushort*)&o)[2 * i + 1]));
#define XM_FA(slot) fa[slot] * fb[slot]
#endif
#define XM_GOUT(g, g1, x) XM_GOUT1(g) XM_GOUT1(g1)
#define XM_GOUT1(g)                                                                                             \
  if (g * 8 < nr) {                                                                                             \
    float8 v, u;                                                                                                \
    out_t o;                                                                                                    \
    const int h = min(8, nr - g * 8), y = r0 + g * 8;                                                           \
    XM_FLT(v, c##g) XM_FLT(u, d##g)                                                                             \
    const float f = XM_FA(y + min(lane, h - 1));                                                                \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                                             \
      const float fi = sub_group_broadcast(f, i);                                                               \
      XM_SET(o, i, ((float*)&v)[i] * (xa * fi), ((float*)&u)[i] * (xb * fi))                                    \
    }                                                                                                           \
    if (h == 8) { XM_ST8(o, x0, y) }                                                                            \
    else _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < h) XM_ST1(o, i, (size_t)(y + i) * NN + x0)        \
  }
// xaddr: the experts' records, xo0 / xo1 where the part (the gate, the up) starts in one; tiles: their number, then expert, first
// slot, slots; act: the tiles' inputs [piece of 32][slot of the tile][32]; fa: the input rows' scales (by ix[slot]), fb the slots' weights;
// xs: the weight rows' scales (xm_rows). grid (groups * 512), local 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_mm(__global const ulong* xaddr, int xo0, int xo1, __global const int* tiles, __global const uchar* act,
                    __global ushort* out, __global const float* fa, __global const int* ix, __global const float* fb,
                    __global const ushort* xs) {
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id(), nbl = NN / ROWS;
  // (a core takes 24 items of a tile at a time: its threads share the tile's inputs in its cache)
  for (int q = get_sub_group_id();; q += nsg) {
    const int vi = (q / 24 * ng + get_group_id(0)) * 24 + q % 24;
    if (vi >= tiles[0] * nbl) break;
    const int ti = vi / nbl, b = vi % nbl, x0 = b * ROWS;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2];
    __global const uchar* rec = (__global const uchar*)xaddr[e];
#ifdef XM_GU
    __global const uchar *pa = rec + xo0 + (size_t)x0 * RB, *pb = rec + xo1 + (size_t)x0 * RB;
    __global const ushort *xp = xs + (size_t)e * 2 * NN + x0, *xq1 = xp + NN;
#else
    __global const uchar *pa = rec + xo0 + (size_t)x0 * RB, *pb = pa + 16 * RB;
    __global const ushort *xp = xs + (size_t)e * NN + x0, *xq1 = xp + 16;
#endif
    const float xa = convert_float(as_half(intel_sub_group_block_read_us(xp))) * (1.0f / 4096.0f), xb = convert_float(as_half(intel_sub_group_block_read_us(xq1))) * (1.0f / 4096.0f);
    int8 c0, c1, c2, c3, c4, c5, c6, c7, d0, d1, d2, d3, d4, d5, d6, d7;
    XM_DEF(c0) XM_DEF(c1) XM_DEF(c2) XM_DEF(c3) XM_DEF(c4) XM_DEF(c5) XM_DEF(c6) XM_DEF(c7)
    XM_DEF(d0) XM_DEF(d1) XM_DEF(d2) XM_DEF(d3) XM_DEF(d4) XM_DEF(d5) XM_DEF(d6) XM_DEF(d7)
    __global const uchar* ap = act + (size_t)r0 * KK;
    if (nr > 48) { XM_RUN(8) } else if (nr > 32) { XM_RUN(6) } else if (nr > 16) { XM_RUN(4) } else { XM_RUN(2) }
    XM_G8(XM_GOUT, 0)
  }
}
#endif

#ifdef XM_SMALL
// ---- Around the products. A chunk's expert input as the norm wrote it (aq [token][KI] int8, asc [KI / 32][M] a scale every 32 values):
// each token's one scale (the largest of its 64: fs [token]) and the others as parts of it (rt [token][KI / 32] halves). grid (T)
#ifndef KI
#define KI 2048
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_scale(__global const float* asc, int M, __global float* fs, __global half* rt) {
  const int t = get_global_id(0);
  float a[KI / 32], m = 1e-30f;
  _Pragma("unroll") for (int b = 0; b < KI / 32; ++b) a[b] = asc[(size_t)b * M + t], m = fmax(m, a[b]);
  fs[t] = m;
  const float r = 1.0f / m;
  _Pragma("unroll") for (int b = 0; b < KI / 32; b += 16) vstore_half16((float16)(a[b], a[b + 1], a[b + 2], a[b + 3], a[b + 4], a[b + 5], a[b + 6],
      a[b + 7], a[b + 8], a[b + 9], a[b + 10], a[b + 11], a[b + 12], a[b + 13], a[b + 14], a[b + 15]) * r, 0, rt + (size_t)t * (KI / 32) + b);
}

// The slots' input rows at their tokens' one scale, a tile (of up to 64 slots) after the other: out + r0 KI: [piece of 32][slot of the
// tile][32], and span [slot] {the tile's first slot, its slots}. A work-group makes eight slots, their pieces side by side in one
// message. grid (16, tiles there can be * 8), local (16, 1)
inline ushort xm_rq(ushort q, half r) { return as_ushort(convert_char2_rte(convert_half2(as_char2(q)) * r)); }
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_gather(__global const uchar* aq, __global const half* rt, __global const int* stok, __global const int* tiles,
                        __global uchar* out, __global int2* span) {
  const int ti = get_global_id(1) / 8, i0 = get_global_id(1) % 8 * 8, lane = get_sub_group_local_id();
  if (ti >= tiles[0]) return;
  const int r0 = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti], n = min(8, nr - i0);
  if (n <= 0) return;
  out += (size_t)r0 * KI;
  const int row = stok[r0 + i0 + min(lane, n - 1)];
  if (lane < n) span[r0 + i0 + lane] = (int2)(r0, nr);
  __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < KI / 32; c += 8) {
    ushort8 v[8];
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {
      const int t = sub_group_broadcast(row, i);
      const ushort8 q = intel_sub_group_block_read_us8((__global const ushort*)(aq + (size_t)t * KI) + c * 16);
      const half8 r = vload8(0, rt + (size_t)t * (KI / 32) + c);
      v[i] = (ushort8)(xm_rq(q.s0, r.s0), xm_rq(q.s1, r.s1), xm_rq(q.s2, r.s2), xm_rq(q.s3, r.s3), xm_rq(q.s4, r.s4), xm_rq(q.s5, r.s5),
                       xm_rq(q.s6, r.s6), xm_rq(q.s7, r.s7));
    }
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      __global ushort* o = (__global ushort*)(out + ((size_t)(c + j) * nr + i0) * 32);
      if (n == 8) {
        ushort8 w;
        _Pragma("unroll") for (int i = 0; i < 8; ++i) ((ushort*)&w)[i] = ((ushort*)&v[i])[j];
        intel_sub_group_block_write_us8(o, w);
      } else {
        _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < n) intel_sub_group_block_write_us(o + i * 16, ((ushort*)&v[i])[j]);
      }
    }
  }
}

// The down projection's input: h [slot][KD] halves to int8 with one scale a slot (fs), laid out as xm_gather's (its tiles, span).
// grid (16, slots / 8), local (16, 1)
#ifndef KD
#define KD 512
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_quant(__global const ushort* h, __global const int2* span, int slots, __global uchar* out, __global float* fs) {
  const int s = get_global_id(1), lane = get_sub_group_local_id();
  if (s >= slots) return;
  h += (size_t)s * KD;
  ushort8 v[KD / 128];
  half m = 0.0h;
  _Pragma("unroll") for (int c = 0; c < KD / 128; ++c) {
    v[c] = intel_sub_group_block_read_us8(h + c * 128);
    const half8 a = fabs(as_half8(v[c]));
    const half4 b = fmax(a.lo, a.hi);
    const half2 d = fmax(b.lo, b.hi);
    m = fmax(m, fmax(d.x, d.y));
  }
  const float am = fmax(convert_float(sub_group_reduce_max(m)), 1e-7f), r = 127.0f / am;
  if (lane == 0) fs[s] = am * (1.0f / 127.0f);
  const int2 sp = span[s];
  out += (size_t)sp.x * KD + (s - sp.x) * 32;
  // (a piece of 32 values: two blocks of 16 lanes, their bytes in order)
  _Pragma("unroll") for (int c = 0; c < KD / 128; ++c)
    _Pragma("unroll") for (int j = 0; j < 4; ++j) {
      const uchar2 q = as_uchar2(convert_char2_rte(convert_float2(as_half2((ushort2)(((ushort*)&v[c])[2 * j], ((ushort*)&v[c])[2 * j + 1]))) * r));
      intel_sub_group_block_write_uc2(out + (size_t)(c * 4 + j) * sp.y * 32, q);
    }
}

// A token's output: its NU slots' halves (their routing weights already in them) and the gated shared expert's. out [token][NO] floats
// grid (16 * NO / 256, T), local (16, 1)
#ifndef NO
#define NO 2048
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xm_combine(__global float* out, __global const float* sh, __global const float* sgate, __global const ushort* y,
                         __global const int* inv) {
  const int c = get_group_id(0) * 256, t = get_global_id(1);
  const float g = sgate[t];
  const int8 s = vload8(0, inv + t * 8);
  float8 a = as_float8(intel_sub_group_block_read8((__global const uint*)sh + (size_t)t * NO + c)) * g,
         b = as_float8(intel_sub_group_block_read8((__global const uint*)sh + (size_t)t * NO + c + 128)) * g;
  _Pragma("unroll") for (int k = 0; k < 8; ++k) {
    __global const ushort* p = y + (size_t)((int*)&s)[k] * NO + c;
    a += convert_float8(as_half8(intel_sub_group_block_read_us8(p))), b += convert_float8(as_half8(intel_sub_group_block_read_us8(p + 128)));
  }
  intel_sub_group_block_write8((__global uint*)out + (size_t)t * NO + c, as_uint8(a));
  intel_sub_group_block_write8((__global uint*)out + (size_t)t * NO + c + 128, as_uint8(b));
}
#endif
