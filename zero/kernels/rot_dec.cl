// A dense matrix's rows for a prompt chunk's rotated products (H8R), decoded and rotated in 16-bit floats, 32 values an
// instruction (Qwen4 on Xe2-LPG in fast mode; ARC_ROT_DEC, zero/engine_h8.h; docs/qwen4-prefill-log.md). decode.cl's
// h8r_decode does the same for every type: a thread a row, in 32-bit floats, 16 values an instruction, its rows copied
// through local memory first; a thread issues one instruction in four clocks, so it ran at 40 - 50 % of the memory's
// rate. Here a thread takes 16 rows by 256 columns: the rows are the lanes, a register holds two columns' values of
// each (columns 4 j + b and 4 j + b + 2, so that the bytes come out in the products' order with one instruction for 64
// of them). Eight of the ten stages of the rotation (rot.cl: blocks of 1,024, any order) run in registers, the last two
// after an exchange with the three threads of the neighbouring columns through local memory. The column scale is in the
// decoding's factors. The values are h8r_decode's but for ties and the last bits: the rounding to int8 is the same one,
// of sums in 16-bit floats (~0.03 of a unit off).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define UNR _Pragma("unroll")
#define X(i) x[i]
#define RD_U8(a, i) (uint8)(a[i], a[(i) + 1], a[(i) + 2], a[(i) + 3], a[(i) + 4], a[(i) + 5], a[(i) + 6], a[(i) + 7])
#define RD_S8(a, i, v) a[i] = v.s0, a[(i) + 1] = v.s1, a[(i) + 2] = v.s2, a[(i) + 3] = v.s3, a[(i) + 4] = v.s4, a[(i) \
    + 5] = v.s5, a[(i) + 6] = v.s6, a[(i) + 7] = v.s7;

inline float rd_half(uint v) { return convert_float(as_half((ushort)v)); }
// (a lane's factor for both of its columns)
inline uint rd_two(float v) { const ushort h = as_ushort(convert_half(v)); return upsample(h, h); }
// (Inline code: a result may be given an input's register, so each piece reads all of its inputs before it writes the
// result.) o = a op c
#define RD_1(o, a, sg, \
    c) __asm__("{\n.decl A v_type=G type=hf num_elts=32 alias=<%1,0>\n" \
               ".decl C v_type=G type=hf num_elts=32 alias=<%2,0>\n" \
    ".decl P v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
  "add (M1_NM, 32) P(0,0)<1> A(0,0)<1;1,0> " sg "C(0,0)<1;1,0>\n}\n" : "=rw"(o) : "rw"(a), "rw"(c));
#define RD_BF(p, q, a, c) RD_1(p, a, "", c) RD_1(q, a, "(-)", c)
// the stage between a register's two columns: (first, first) + (second, second) times (1, -1)
#define RD_BH(p, a, \
    pm) __asm__("{\n.decl A v_type=G type=hf num_elts=32 alias=<%1,0>\n" \
                ".decl S v_type=G type=hf num_elts=32 alias=<%2,0>\n" \
    ".decl P v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
  "mad (M1_NM, 32) P(0,0)<1> A(0,1)<2;2,0> S(0,0)<1;1,0> A(0,0)<2;2,0>\n}\n" : "=rw"(p) : "rw"(a), "rw"(pm));
// two registers rounded (the low byte after adding 1,536) into the four columns' bytes of 16 rows
#define RD_PACK(w, a, \
    c) __asm__("{\n.decl A v_type=G type=hf num_elts=32 alias=<%1,0>\n" \
               ".decl C v_type=G type=hf num_elts=32 alias=<%2,0>\n" \
    ".decl WH v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
  ".decl WB v_type=G type=ub num_elts=64 alias=<%0,0>\n.decl T v_type=G type=hf num_elts=32 align=GRF\n" \
  ".decl TB v_type=G type=ub num_elts=64 alias=<T,0>\n" \
  "add (M1_NM, 32) T(0,0)<1> C(0,0)<1;1,0> 0x6600:hf\nadd (M1_NM, 32) WH(0,0)<1> A(0,0)<1;1,0> 0x6600:hf\n" \
  "mov (M1_NM, 32) WB(0,1)<2> TB(0,0)<2;1,0>\n}\n" : "=rw"(w) : "rw"(a), "rw"(c));

#if RD_QT == 13
// (double words of a row's 256 values: d and dmin, 3 of scales and mins, 8 of fifth bits, 32 of nibbles)
#define SBW 44
// 32 values from a register of nibbles n and one of fifth bits h: 32 + q as a half is 0x5000 | q << 5; less 48 (q -
// 16), times s plus o: so o is near a block's mean, near zero. (With 32 + q times s the o was -32 s and more, its
// rounding the same for all 32 values of a block: the rotation adds such errors up, 0.2 of a unit in every 32nd column,
// and 127 became -128 here and there)
#define RD_Q5(v, n, h, opn, sn, oph, sh, s, \
    o) __asm__("{\n.decl N v_type=G type=uw num_elts=32 alias=<%1,0>\n" \
               ".decl H v_type=G type=uw num_elts=32 alias=<%2,0>\n" \
    ".decl S v_type=G type=hf num_elts=32 alias=<%3,0>\n" \
  ".decl O v_type=G type=hf num_elts=32 alias=<%4,0>\n.decl V v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
  ".decl T v_type=G type=uw num_elts=32 align=GRF\n.decl U v_type=G type=uw num_elts=32 align=GRF\n" \
  ".decl TH v_type=G type=hf num_elts=32 alias=<T,0>\n" \
  opn " (M1_NM, 32) T(0,0)<1> N(0,0)<1;1,0> " sn ":uw\n" oph " (M1_NM, 32) U(0,0)<1> H(0,0)<1;1,0> " sh ":uw\n" \
  "bfn.xB8 (M1_NM, 32) T(0,0)<1> T(0,0)<1;1,0> 0x1E0:uw U(0,0)<1;1,0>\n" \
  "bfn.xF8 (M1_NM, 32) T(0,0)<1> T(0,0)<1;1,0> 0x3E0:uw 0x5000:uw\n" \
  "add (M1_NM, 32) TH(0,0)<1> TH(0,0)<1;1,0> 0xD200:hf\n" \
  "mad (M1_NM, 32) V(0,0)<1> TH(0,0)<1;1,0> S(0,0)<1;1,0> O(0,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(n), "rw"(h), "rw"(s), \
      "rw"(o));
#else
#define SBW 68  // (Q8_0: 8 half scales, 256 values)
// 32 values, the low (shl 2) or high (shr 6) bytes of a register's words: 256 + (q + 128) as a half is 0x5C00 | (q +
// 128) << 2; less 384, times s. (A conversion from words takes four moves and two registers more: it spilled)
#define RD_Q8(v, n, op, sh, \
    s) __asm__ \
    volatile("{\n.decl N v_type=G type=uw num_elts=32 alias=<%1,0>\n" \
             ".decl S v_type=G type=hf num_elts=32 alias=<%2,0>\n.decl V v_type=G type=hf num_elts=32 alias=<%0,0>\n" \
  ".decl T v_type=G type=uw num_elts=32 align=GRF\n.decl TH v_type=G type=hf num_elts=32 alias=<T,0>\n" \
  op " (M1_NM, 32) T(0,0)<1> N(0,0)<1;1,0> " sh \
      ":uw\nbfn.x78 (M1_NM, 32) T(0,0)<1> T(0,0)<1;1,0> 0x3FC:uw 0x5E00:uw\n" \
  "add (M1_NM, 32) TH(0,0)<1> TH(0,0)<1;1,0> 0xDE00:hf\nmul (M1_NM, 32) V(0,0)<1> TH(0,0)<1;1,0> S(0,0)<1;1,0>\n}\n" \
      : "=rw"(v) : "rw"(n), "rw"(s));
#endif

// a stage: registers i and i + m (m: a power of two; pair n of 64: n's bits with a 0 put in at m)
#define RD_STAGE(m) UNR for (int n = 0; n < 64; ++n) { uint p, q; const uint a = x[(n & (m - 1)) + (n & ~(m - 1)) \
    * 2], c = x[(n & (m - 1)) + (n & ~(m - 1)) * 2 + m]; RD_BF(p, q, a, c) \
    x[(n & (m - 1)) + (n & ~(m - 1)) * 2] = p, x[(n & (m - 1)) + (n & ~(m - 1)) * 2 + m] = q; }

// raw: the rows' superblocks, padded to SBW double words: -DTURNED double word w of row r of a group of 16 at w * 16 +
// r (dense_tm.cl), else row by row. wq [N / 16][K / 4 words][16 rows][4 columns' bytes]. col [N]: the rows' scales
// (h8r_colmax). grid (64 * N / 16, K / 1024), local (64, 1): sub-group t the columns 256 t .. of the block
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void rd_decode(__global const uint* raw, int K, __global uint* wq, __global const float* col) {
  __local uint sl[4 * 128 * 16] __attribute__((aligned(64)));
  const int t = get_sub_group_id(), lane = get_sub_group_local_id(), g = get_group_id(0), blk = get_group_id(1), nsb =
      K / 256, sb = blk * 4 + t;
  const float cs = col[g * 16 + lane], iv = cs > 0.0f ? 1.0f / (cs * 32.0f) : 0.0f;
  uint x[128];  // [column / 4 * 2 + b]
  {
#if RD_QT == 13
    uint r[SBW];
#ifdef TURNED
    __global const uint* p = raw + ((size_t)g * nsb + sb) * SBW * 16;
    UNR for (int i = 0; i < SBW / 8; ++i) { const uint8 v = intel_sub_group_block_read8(p + i * 128); RD_S8(r, i * 8,
        v) }
    { const uint4 v = intel_sub_group_block_read4(p + SBW / 8 * 128); r[SBW - 4] = v.s0, r[SBW - 3] = v.s1, r[SBW - 2] =
        v.s2, r[SBW - 1] = v.s3; }
#else
    __global const uint* p = raw + ((size_t)(g * 16 + lane) * nsb + sb) * SBW;
    UNR for (int i = 0; i < SBW / 8; ++i) { const uint8 v = vload8(i, p); RD_S8(r, i * 8, v) }
    { const uint4 v = vload4(0, p + SBW / 8 * 8); r[SBW - 4] = v.s0, r[SBW - 3] = v.s1, r[SBW - 2] = v.s2, r[SBW - 1] =
        v.s3; }
#endif
#define R(i) r[i]
    const float d = rd_half(R(0)) * iv, dm = rd_half(R(0) >> 16) * iv;
    UNR for (int k = 0; k < 4; ++k) {
      uint s[2], o[2];
      UNR for (int e = 0; e < 2; ++e) {
        const int ib = 2 * k + e, sh = 8 * (ib & 3);
        const uint sc = ib < 4 ? (R(1) >> sh) & 63u : ((R(3) >> sh) & 15u) | ((R(1) >> (sh + 2)) & 0x30u), mn = ib < 4
            ? (R(2) >> sh) & 63u : ((R(3) >> (sh + 4)) & 15u) | ((R(2) >> (sh + 2)) & 0x30u);
        const float a = convert_float((int)sc) * d;
        s[e] = rd_two(a), o[e] = rd_two(16.0f * a - convert_float((int)mn) * dm);
      }
      UNR for (int i = 0; i < 8; ++i) {
        const uint n = R(12 + 8 * k + i), h = R(4 + i);
        const int c = 32 * k + 2 * i;  // (register of columns 64 k + 4 i)
#define RD_K(q, o0, n0, o1, n1, o2, n2, o3, n3) if (k == q) { \
        uint v0, v1, v2, v3; const uint sa = s[0], sb_ = s[1], oa = o[0], ob = o[1]; \
        RD_Q5(v0, n, h, "shl", "0x5", o0, n0, sa, oa) RD_Q5(v1, n, h, "shr", "0x3", o1, n1, sa, oa) \
        RD_Q5(v2, n, h, "shl", "0x1", o2, n2, sb_, ob) RD_Q5(v3, n, h, "shr", "0x7", o3, n3, sb_, ob) X(c) = v0, X(c \
            + 1) = v1, X(c + 16) = v2, X(c + 17) = v3; }
        RD_K(0, "shl", "0x9", "shl", "0x1", "shl", "0x8", "shl", "0x0")
        RD_K(1, "shl", "0x7", "shr", "0x1", "shl", "0x6", "shr", "0x2")
        RD_K(2, "shl", "0x5", "shr", "0x3", "shl", "0x4", "shr", "0x4")
        RD_K(3, "shl", "0x3", "shr", "0x5", "shl", "0x2", "shr", "0x6")
      }
    }
#else  // (a block's values loaded as it is decoded: all at once they do not fit beside the results)
#ifdef TURNED
    __global const uint* p = raw + ((size_t)g * nsb + sb) * SBW * 16;
    const uint4 sc = intel_sub_group_block_read4(p);
#define RD_LD(v, ib) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" : "=rw"(v) : "rw"((ulong)(p \
    + (4 + 8 * (ib)) * 16)));
#else
    __global const uint* p = raw + ((size_t)(g * 16 + lane) * nsb + sb) * SBW;
    const uint4 sc = vload4(0, p);
#define RD_LD(v, ib) __asm__ volatile("lsc_load.ugm (M1_NM, 16) %0:d32x8 flat[%1]:a64\n" : "=rw"(v) : "rw"((ulong)(p \
    + 4 + 8 * (ib))));
#endif
    uint8 l0, l1, l2;  // (two blocks on their way while one is decoded)
    RD_LD(l0, 0) RD_LD(l1, 1)
    UNR for (int ib = 0; ib < 8; ++ib) {
      if (ib < 6) { RD_LD(l2, ib + 2) }
      const uint8 l = l0;
      l0 = l1, l1 = l2;
      const uint s = rd_two(rd_half(((const uint*)&sc)[ib / 2] >> (16 * (ib & 1))) * iv);
      UNR for (int i = 0; i < 8; ++i) {
        const uint n = ((const uint*)&l)[i];
        const int c = 16 * ib + 2 * i;
        uint v0, v1;
        RD_Q8(v0, n, "shl", "0x2", s) RD_Q8(v1, n, "shr", "0x6", s)
        X(c) = v0, X(c + 1) = v1;
      }
    }
#endif
  }
  const uint pm = 0xBC003C00u;  // (1, -1)
  UNR for (int i = 0; i < 128; ++i) { uint p; const uint a = X(i); RD_BH(p, a, pm) X(i) = p; }
  RD_STAGE(1) RD_STAGE(2) RD_STAGE(4) RD_STAGE(8) RD_STAGE(16) RD_STAGE(32) RD_STAGE(64)
  UNR for (int i = 0; i < 16; ++i) intel_sub_group_block_write8(sl + (t * 16 + i) * 128, RD_U8(x, i * 8));
  barrier(CLK_LOCAL_MEM_FENCE);
  // registers 32 t .. of the four parts
  UNR for (int c = 0; c < 4; ++c) UNR for (int i = 0; i < 4; ++i) { const uint8 v = intel_sub_group_block_read8(sl + (c
      * 16 + t * 4 + i) * 128); RD_S8(x, (c * 4 + i) * 8, v) }
  RD_STAGE(32) RD_STAGE(64)
  __global uint* w = wq + ((size_t)g * (K / 4) + blk * 256 + t * 16) * 16;
  UNR for (int c = 0; c < 4; ++c)
    UNR for (int h = 0; h < 2; ++h) {
      uint o[8];
      UNR for (int i = 0; i < 8; ++i) { uint v; const uint a = X(c * 32 + h * 16 + 2 * i), b = X(c * 32 + h * 16 + 2 * i
          + 1); RD_PACK(v, a, b) o[i] = v; }
      intel_sub_group_block_write8(w + (c * 64 + h * 8) * 16, RD_U8(o, 0));
    }
}
