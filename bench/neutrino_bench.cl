// Neutrino-2's trellis experts, a matrix times 1 to 8 vectors: the decoder's forms, timed by bench/neutrino_bench.cpp.
// The code (docs/neutrino2.md): tiles of 576 weights, 144 steps of RATE (4..8) bits, 4 weights a step; a step's state is
// the 16 bits of the stream that end with its own; scrambled, it picks one of 1,024 codebook entries (4 int8), a turn of
// the four values and their signs.
//
// The stream is read as 16-bit words, 9 * rate a tile, the words of 32 consecutive rows side by side (64 bytes, a
// register): 16 steps take `rate` whole words, so every shift is a constant whatever the rate. A lane is a row.
//
// An item is one tile of 32 (SG 32) or 16 (SG 16) rows; its sums go to `out`, a row of N floats a tile, and the next
// kernel adds a row's tiles. So a launch is many equal items: work-groups stay for the whole launch, stage the table once
// and take the items in turn.
//
//   SG    sub-group lanes: 32 (two rows of 16-bit integers an instruction) or 16 (the matrix units need it)
//   DOT   0 DP4a, 1 the matrix units (8 steps a time; SG 16)
//   TM    vectors a launch (an expert's tokens)
//   SGN   how the signs (bits 10-13 of the scrambled state) reach the products. The entry e as the codebook has it, turned
//         (a table of all four turns, 16 KB of local memory):
//         0  e with the negated bytes flipped (a mask made with two 32-bit multiplies), and the +1 of a negation as a
//            second product
//         1  flipped only, no second product: ~x = -(x + 1/2) - 1/2, so the table holds value - 1/2, rounded (not exact)
//         5  as 0, the mask in 16-bit steps (JOIN2: its halves joined with shifts)
//         8  as 0, the mask's first multiply as shifts
//         6  as 0, the mask from a table (1 KB, a copy for each bank of local memory)
//         4  the entry's two halves looked up apart, already turned and signed (one table of 32 KB instead)
//         7  the activations' 16 sign patterns a step in local memory (a work-group stays with one expert): a second
//            lookup, then one product (one vector)
//         9  the table of 128 KB (a work-group a Xe-core): an entry turned and with its first three signs, the fourth sign
//            choosing the step's activations or the same with the last one negated: one lookup, one product. The state
//            and the scramble in the GPU's own instructions (inline vISA): the compiler makes 32-bit shifts of them
//   CK    chunks an item: 9 the whole tile, its sums as floats of its own; 3 or 1 a part of it, its integer sums added
//         into one row a slot with atomics (exact whatever the order; the row must start at zero, and all its tiles
//         have one activation scale, applied by the next kernel)
//   PROBE a measurement, wrong results: 1 no lookups, 2 every item reads the first item's weights, 3 no scramble
// Measured (the Arc 140V, one token's 48 passes of 8 experts, ms, 2026-12-25; docs/neutrino2.md): SGN 0 at CK 3 9.7-10.5, at
// CK 9 10.1-10.6 (1-4 % slower in the same run); SGN 1 9.9-10.1; 5, 7 and 8 10.4-10.9; 6 12.8; 4 13.8; the matrix units
// 12.0-12.5. No lookups at all 9.0, every weight from the cache 9.8: mostly arithmetic, not memory; what else holds it
// is for the hardware counters. Dropped from this file: the codebook with a turn after
// the lookup 11.9, a copy of it for each bank 12.0; the activations' sign patterns in a register, each lane picking its
// own 21.2; the weights prefetched 1 / 2 chunks ahead 10.8 / 10.9; DP4a with 16 lanes 12.7. (SGN 3, the second multiply
// as a shift and a difference: the compiler makes it a multiply again.)

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable

#ifndef SG
#define SG 32
#endif
#ifndef SGN
#define SGN 0
#endif
#ifndef DOT
#define DOT 0
#endif
#ifndef TM
#define TM 1
#endif
#ifndef CK
#define CK 3
#endif
#ifndef VI
#define VI 0
#endif
#ifndef PIPE
#define PIPE 0
#endif
#ifndef PROBE
#define PROBE 0
#endif

#if SGN == 1 && CK != 9
#error "SGN 1 adds half the activations' sum a tile: CK 9"
#endif
#if SGN == 7 && TM != 1
#error "SGN 7 takes one vector"
#endif
#define CHUNK 16  // steps
#define CHUNKS 9  // a tile's
#define TILE_B 576

typedef __local const uchar* lptr;

inline ushort nt_scramble(ushort m) {
#if PROBE == 3
  return m;
#else
  m ^= m >> 8;
  m = (ushort)(m * (ushort)0x88B5);
  m ^= m >> 7;
  m = (ushort)(m * (ushort)0xDB2D);
  m ^= m >> 9;
  return m;
#endif
}
// The codebook entry c turned by r, at word 4 c + r: bits 0-9 and 14-15 of m side by side after a turn by 4
inline uint nt_entry(ushort m, lptr kt) {
#if PROBE == 1
  return m * 0x10001u;
#else
  return *(__local const uint*)(kt + (ushort)(rotate(m, (ushort)4) & (ushort)0x3FFC));
#endif
}
// 0xFF in each byte whose value is negated (nt_neg: 1)
inline uint nt_neg(ushort m) { return (((uint)(ushort)(m >> 10) & 15u) * 0x00204081u) & 0x01010101u; }
inline uint nt_mask(ushort m, lptr mt, ushort lane4) {
#if SGN == 5  // (bits 10-11 to bytes 0-1, bits 12-13 to bytes 2-3: b * 0x81 has bit 0 at 0 and bit 1 at 8)
  const ushort lo = (ushort)((ushort)((ushort)((ushort)(m >> 10) * (ushort)0x81) & (ushort)0x101) * (ushort)0xFF);
  const ushort hi = (ushort)((ushort)((ushort)((ushort)(m >> 12) * (ushort)0x81) & (ushort)0x101) * (ushort)0xFF);
#ifdef JOIN2
  return (uint)lo | ((uint)hi << 16);
#else
  return as_uint((ushort2)(lo, hi));
#endif
#elif SGN == 6
  return *(__local const uint*)(mt + (ushort)((ushort)((m >> 4) & (ushort)0x3C0) | lane4));
#elif SGN == 8  // (shifts for the first multiply)
  uint t = (uint)(ushort)(m >> 10) & 15u;
  t |= t << 14;
  t |= t << 7;
  return (t & 0x01010101u) * 255u;
#else
  return nt_neg(m) * 255u;
#endif
}

// Step s's state from the chunk's words, h[0] the word before the chunk
#define NT_STATE(h, s, R)                                                                              \
  ((((s) + 1) * (R)) % 16 == 0 ? (h)[((s) + 1) * (R) / 16]                                             \
                               : (ushort)(((h)[((s) + 1) * (R) / 16] << ((((s) + 1) * (R)) % 16)) |    \
                                          ((h)[((s) + 1) * (R) / 16 + 1] >> (16 - (((s) + 1) * (R)) % 16))))

// A chunk's R words into h[1 .. R]. They are 32 rows wide: a 16-lane sub-group reads its half of each
inline void nt_load(__global const ushort* p, const int R, ushort* h) {
#if SG == 32
  if (R >= 8) {
    const ushort8 a = intel_sub_group_block_read_us8(p);
    h[1] = a.s0, h[2] = a.s1, h[3] = a.s2, h[4] = a.s3, h[5] = a.s4, h[6] = a.s5, h[7] = a.s6, h[8] = a.s7;
    return;
  }
  const ushort4 a = intel_sub_group_block_read_us4(p);
  h[1] = a.s0, h[2] = a.s1, h[3] = a.s2, h[4] = a.s3;
  if (R == 5) h[5] = intel_sub_group_block_read_us(p + 128);
  if (R >= 6) {
    const ushort2 b = intel_sub_group_block_read_us2(p + 128);
    h[5] = b.s0, h[6] = b.s1;
  }
  if (R == 7) h[7] = intel_sub_group_block_read_us(p + 192);
#else
#pragma unroll
  for (int k = 0; k < R; ++k) h[1 + k] = intel_sub_group_block_read_us(p + 32 * k);
#endif
}

#if TM == 1
typedef int acc_t;
typedef short xa_t;
#elif TM == 2
typedef int2 acc_t;
typedef short2 xa_t;
#elif TM == 4
typedef int4 acc_t;
typedef short4 xa_t;
#else
typedef int8 acc_t;
typedef short8 xa_t;
#endif

#if SGN == 9
// (a | b: the state, 16 bits; scrambled as nt_scramble; turned left by 2: bits 0-14 are the table's index: the turn, the
//  entry, three signs; bit 15 the fourth sign)
#define NT_STR_(x) #x
#define NT_STR(x) NT_STR_(x)
#define NT_W "(M1, " NT_STR(SG) ") "
#define NT_S1 "(0,0)<1;1,0> "
// (one instruction each: IGC's inline vISA takes no early-clobber outputs)
#define NT_VI(op, d, a, imm) __asm__(op " " NT_W "%0(0,0)<1> %1" NT_S1 imm "\n" : "=rw"(d) : "rw"(a))
#define NT_VV(op, d, a, b) __asm__(op " " NT_W "%0(0,0)<1> %1" NT_S1 "%2" NT_S1 "\n" : "=rw"(d) : "rw"(a), "rw"(b))
// The last step of the scramble, y ^ (y >> 9), leaves bits 7-15 as they are and only permutes the entries otherwise: the
// table takes it in, with bits 7-8 on top of the turn (idx = (y rol 2) ^ (y >> 7), book9 in neutrino_bench.cpp)
inline ushort nt_scr1(ushort a) {
  ushort x, y, z;
  __asm__("{\n.decl NTHB v_type=G type=ub num_elts=64 alias=<%1,0>\n"  // (x = a ^ (a >> 8): the high byte as an operand)
          "xor " NT_W "%0(0,0)<1> %1" NT_S1 "NTHB(0,1)<2;1,0>\n}\n" : "=rw"(x) : "rw"(a));
  y = (ushort)(x * (ushort)0x88B5);
  y ^= y >> 7;
  y = (ushort)(y * (ushort)0xDB2D);
  NT_VI("rol", x, y, "0x2:uw");
  z = y >> 7;  // (as C: the inline shr of a ushort sees a signed one)
  return x ^ z;
}
inline ushort nt_scr2(ushort a, ushort b) {
  ushort x;
  NT_VV("or", x, a, b);  // (as C: the compiler sees a funnel shift and makes it in 32 bits)
  return nt_scr1(x);
}
inline uint nt_at(ushort x) {  // (the index's byte offset)
  uint o;
  ushort t;
  NT_VI("and", t, x, "0x7FFF:uw");
  NT_VI("shl", o, t, "0x2:uw");
  return o;
}
#define NT_X(h, s, R)                                                                                    \
  ((((s) + 1) * (R)) % 16 == 0 ? nt_scr1((h)[((s) + 1) * (R) / 16])                                      \
                               : nt_scr2((ushort)((h)[((s) + 1) * (R) / 16] << ((((s) + 1) * (R)) % 16)), \
                                         (ushort)((h)[((s) + 1) * (R) / 16 + 1] >> (16 - (((s) + 1) * (R)) % 16))))
#endif

#if VI
// The same with sub-groups of 16 that each work on 32 rows, in instructions of 32 lanes: a work-group of 1,024 items, the
// largest there is, is then all 64 threads of a Xe-core around the one table (32-lane sub-groups: half of them).
// A0, A1: the two registers of 32 words the state lies in, from bit K of A0's; S: the step; a, a3: a chunk's activations
#define NT_VDECL                                                                                                    \
  "{\n.decl NX v_type=G type=uw num_elts=32 align=GRF\n.decl NXS v_type=G type=w num_elts=32 alias=<NX,0>\n"         \
  ".decl NXB v_type=G type=ub num_elts=64 alias=<NX,0>\n.decl NY v_type=G type=uw num_elts=32 align=GRF\n"           \
  ".decl NYS v_type=G type=w num_elts=32 alias=<NY,0>\n"                                                            \
  ".decl NZ v_type=G type=uw num_elts=32 align=GRF\n.decl NO v_type=G type=ud num_elts=32 align=GRF\n"               \
  ".decl NW v_type=G type=d num_elts=32 align=GRF\n.decl NA v_type=G type=d num_elts=32 align=GRF\n"                 \
  ".decl NP v_type=P num_elts=32\n"
#if DBG & 4  // (the fourth value negated in the entry, not in the activations: the same count, the entry then whole)
#define NT_VDOT(S)                                                                                                  \
  ".decl NWB v_type=G type=b num_elts=128 alias=<NW,0>\n"                                                          \
  "(NP) mov (M1_NM, 32) NWB(0,3)<4> (-)NWB(0,3)<4;1,0>\n"                                                          \
  "dp4a (M1_NM, 32) %0(0,0)<1> %0(0,0)<1;1,0> NW(0,0)<1;1,0> %2(0," #S ")<0;1,0>\n"
#else
#define NT_VDOT(S)                                                                                                  \
  "(NP) sel (M1_NM, 32) NA(0,0)<1> %3(0," #S ")<0;1,0> %2(0," #S ")<0;1,0>\n"                                        \
  "dp4a (M1_NM, 32) %0(0,0)<1> %0(0,0)<1;1,0> NW(0,0)<1;1,0> NA(0,0)<1;1,0>\n"
#endif
#if DBG & 1
#define NT_DBG_ROL "shl (M1_NM, 32) NX(0,0)<1> NY(0,0)<1;1,0> 0x2:uw\nshr (M1_NM, 32) NZ(0,0)<1> NY(0,0)<1;1,0> 0xE:uw\nor (M1_NM, 32) NX(0,0)<1> NX(0,0)<1;1,0> NZ(0,0)<1;1,0>\n"
#else
#define NT_DBG_ROL "rol (M1_NM, 32) NX(0,0)<1> NY(0,0)<1;1,0> 0x2:uw\n"
#endif
#if DBG & 2
#define NT_DBG_BFN "xor (M1_NM, 32) NY(0,0)<1> NX(0,0)<1;1,0> NZ(0,0)<1;1,0>\nand (M1_NM, 32) NY(0,0)<1> NY(0,0)<1;1,0> 0x7FFF:uw\n"
#else
#define NT_DBG_BFN "bfn.x60 (M1_NM, 32) NY(0,0)<1> NX(0,0)<1;1,0> NZ(0,0)<1;1,0> 0x7FFF:uw\n"
#endif
#define NT_VREST(S)                                                                                                 \
  "mul (M1_NM, 32) NXS(0,0)<1> NYS(0,0)<1;1,0> -30539:w\n"                                                          \
  "shr (M1_NM, 32) NY(0,0)<1> NX(0,0)<1;1,0> 0x7:uw\n"                                                              \
  "xor (M1_NM, 32) NX(0,0)<1> NX(0,0)<1;1,0> NY(0,0)<1;1,0>\n"                                                      \
  "mul (M1_NM, 32) NYS(0,0)<1> NXS(0,0)<1;1,0> -9427:w\n"                                                           \
  NT_DBG_ROL                                                                                                        \
  "shr (M1_NM, 32) NZ(0,0)<1> NY(0,0)<1;1,0> 0x7:uw\n"                                                              \
  NT_DBG_BFN                                                                                                        \
  "shl (M1_NM, 32) NO(0,0)<1> NY(0,0)<1;1,0> 0x2:uw\n"                                                              \
  "lsc_load.slm (M1_NM, 32) NW:d32 flat[NO]:a32\n"                                                                  \
  "cmp.lt (M1_NM, 32) NP NXS(0,0)<1;1,0> 0x0:w\n"                                                                   \
  NT_VDOT(S) "}\n"
#define NT_VSTEP(S, A0, A1, K, K1)                                                                                  \
  __asm__(NT_VDECL ".decl N0 v_type=G type=uw num_elts=32 alias=<%1,0>\n.decl N1 v_type=G type=uw num_elts=32 alias=<%4,0>\n" \
          "shl (M1_NM, 32) NX(0,0)<1> N0(0,0)<1;1,0> " #K ":uw\n"                                                   \
          "shr (M1_NM, 32) NY(0,0)<1> N1(0,0)<1;1,0> " #K1 ":uw\n"                                                  \
          "or (M1_NM, 32) NX(0,0)<1> NX(0,0)<1;1,0> NY(0,0)<1;1,0>\n"                                               \
          "xor (M1_NM, 32) NY(0,0)<1> NX(0,0)<1;1,0> NXB(0,1)<2;1,0>\n" NT_VREST(S)                                 \
          : "+rw"(sum) : "rw"(A0), "rw"(a), "rw"(a3), "rw"(A1))
#define NT_VSTEP0(S, A0)                                                                                            \
  __asm__(NT_VDECL ".decl N0 v_type=G type=uw num_elts=32 alias=<%1,0>\n.decl N0B v_type=G type=ub num_elts=64 alias=<%1,0>\n" \
          "xor (M1_NM, 32) NY(0,0)<1> N0(0,0)<1;1,0> N0B(0,1)<2;1,0>\n" NT_VREST(S)                                 \
          : "+rw"(sum) : "rw"(A0), "rw"(a), "rw"(a3))
#define NT_V4(S0, S1, S2, S3, A, B)                                                                                 \
  NT_VSTEP(S0, A, B, 4, 12); NT_VSTEP(S1, A, B, 8, 8); NT_VSTEP(S2, A, B, 12, 4); NT_VSTEP0(S3, B)
#define NT_VC4(h) NT_V4(0, 1, 2, 3, h[0], h[1]); NT_V4(4, 5, 6, 7, h[1], h[2]); NT_V4(8, 9, 10, 11, h[2], h[3]); NT_V4(12, 13, 14, 15, h[3], h[4])
#define NT_VC5(h)                                                                                                   \
  NT_VSTEP(0, h[0], h[1], 5, 11); NT_VSTEP(1, h[0], h[1], 10, 6); NT_VSTEP(2, h[0], h[1], 15, 1);                    \
  NT_VSTEP(3, h[1], h[2], 4, 12); NT_VSTEP(4, h[1], h[2], 9, 7); NT_VSTEP(5, h[1], h[2], 14, 2);                     \
  NT_VSTEP(6, h[2], h[3], 3, 13); NT_VSTEP(7, h[2], h[3], 8, 8); NT_VSTEP(8, h[2], h[3], 13, 3);                     \
  NT_VSTEP(9, h[3], h[4], 2, 14); NT_VSTEP(10, h[3], h[4], 7, 9); NT_VSTEP(11, h[3], h[4], 12, 4);                   \
  NT_VSTEP(12, h[4], h[5], 1, 15); NT_VSTEP(13, h[4], h[5], 6, 10); NT_VSTEP(14, h[4], h[5], 11, 5);                 \
  NT_VSTEP0(15, h[5])
#define NT_V6(S0, S1, S2, S3, S4, S5, S6, S7, A, B, C, D)                                                           \
  NT_VSTEP(S0, A, B, 6, 10); NT_VSTEP(S1, A, B, 12, 4); NT_VSTEP(S2, B, C, 2, 14); NT_VSTEP(S3, B, C, 8, 8);         \
  NT_VSTEP(S4, B, C, 14, 2); NT_VSTEP(S5, C, D, 4, 12); NT_VSTEP(S6, C, D, 10, 6); NT_VSTEP0(S7, D)
#define NT_VC6(h) NT_V6(0, 1, 2, 3, 4, 5, 6, 7, h[0], h[1], h[2], h[3]); NT_V6(8, 9, 10, 11, 12, 13, 14, 15, h[3], h[4], h[5], h[6])
#define NT_VC7(h)                                                                                                   \
  NT_VSTEP(0, h[0], h[1], 7, 9); NT_VSTEP(1, h[0], h[1], 14, 2); NT_VSTEP(2, h[1], h[2], 5, 11);                     \
  NT_VSTEP(3, h[1], h[2], 12, 4); NT_VSTEP(4, h[2], h[3], 3, 13); NT_VSTEP(5, h[2], h[3], 10, 6);                    \
  NT_VSTEP(6, h[3], h[4], 1, 15); NT_VSTEP(7, h[3], h[4], 8, 8); NT_VSTEP(8, h[3], h[4], 15, 1);                     \
  NT_VSTEP(9, h[4], h[5], 6, 10); NT_VSTEP(10, h[4], h[5], 13, 3); NT_VSTEP(11, h[5], h[6], 4, 12);                  \
  NT_VSTEP(12, h[5], h[6], 11, 5); NT_VSTEP(13, h[6], h[7], 2, 14); NT_VSTEP(14, h[6], h[7], 9, 7);                  \
  NT_VSTEP0(15, h[7])
#define NT_V8(S0, S1, A, B) NT_VSTEP(S0, A, B, 8, 8); NT_VSTEP0(S1, B)
#define NT_VC8(h)                                                                                                   \
  NT_V8(0, 1, h[0], h[1]); NT_V8(2, 3, h[1], h[2]); NT_V8(4, 5, h[2], h[3]); NT_V8(6, 7, h[3], h[4]);                \
  NT_V8(8, 9, h[4], h[5]); NT_V8(10, 11, h[5], h[6]); NT_V8(12, 13, h[6], h[7]); NT_V8(14, 15, h[7], h[8])

inline void nt_vload(__global const uint* p, const int R, uint* h) {
  if (R == 8) {
    const uint8 v = intel_sub_group_block_read8(p);
    h[1] = v.s0, h[2] = v.s1, h[3] = v.s2, h[4] = v.s3, h[5] = v.s4, h[6] = v.s5, h[7] = v.s6, h[8] = v.s7;
    return;
  }
  const uint4 v = intel_sub_group_block_read4(p);
  h[1] = v.s0, h[2] = v.s1, h[3] = v.s2, h[4] = v.s3;
  if (R == 5) h[5] = intel_sub_group_block_read(p + 64);
  if (R >= 6) {
    const uint2 w = intel_sub_group_block_read2(p + 64);
    h[5] = w.s0, h[6] = w.s1;
  }
  if (R == 7) h[7] = intel_sub_group_block_read(p + 96);
}
#define NT_VTILE(R)                                                                                                 \
  inline int2 nt_vtile##R(__global const uint* p, __global const uint* ap, int c0) {                                \
    int2 sum = 0;                                                                                                   \
    uint h[10];                                                                                                     \
    h[0] = intel_sub_group_block_read(p + (size_t)((c0 ? c0 : CHUNKS) * R - 1) * 16);                               \
    __attribute__((opencl_unroll_hint(1))) for (int c = c0; c < c0 + CK; ++c) {                                     \
      nt_vload(p + (size_t)c * R * 16, R, h);                                                                       \
      const uint a = intel_sub_group_block_read(ap + c * 16), a3 = (a ^ 0xFF000000u) + 0x01000000u;                 \
      NT_VC##R(h);                                                                                                  \
      h[0] = h[R];                                                                                                  \
    }                                                                                                               \
    return sum;                                                                                                     \
  }
NT_VTILE(4)
NT_VTILE(5)
NT_VTILE(6)
NT_VTILE(7)
NT_VTILE(8)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_mv(__global const ushort* data, __global const ushort* scale, __global const uint* book,
                    __global const int8* tiles, __global const int* arow, __global const uchar* act,
                    __global const float2* asc, __global float* out, int ntiles, int N, int tpr,
                    volatile __global atomic_int* ctr, int cs) {
  const int lid = get_local_id(0), gid = get_group_id(0), ng = get_num_groups(0);
  __local uint kt[32768];
#if DBG & 8
#pragma unroll
  for (int i = 0; i < 32; i += 8) vstore8(vload8(0, book + lid * 32 + i), 0, kt + lid * 32 + i);
#else
#pragma unroll
  for (int i = 0; i < 4; ++i)
    intel_sub_group_block_write8(kt + (get_sub_group_id() * 4 + i) * 128, intel_sub_group_block_read8(book + (get_sub_group_id() * 4 + i) * 128));
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsg = get_num_sub_groups(), sgi = get_sub_group_id(), per = N / 32 * tpr * (CHUNKS / CK);
  const int end = ntiles * per, step = ng * nsg;
  for (int vi = sgi * ng + gid; vi < end; vi += step) {
    const int ti = vi / per, q0 = vi % per, c0 = q0 % (CHUNKS / CK) * CK, q = q0 / (CHUNKS / CK), b = q / tpr, k = q % tpr;
    const int8 tl = tiles[ti];
    const int e = tl.s0, R = tl.s1, r0 = tl.s3;
    __global const uint* p = (__global const uint*)data + ((size_t)tl.s2 + (size_t)(b * tpr + k) * CHUNKS * R) * 16;
    const int row = arow[r0];
    __global const uint* ap = (__global const uint*)(act + ((size_t)row * tpr + k) * TILE_B);
    int2 sum;
    switch (R) {
      case 4: sum = nt_vtile4(p, ap, c0); break;
      case 5: sum = nt_vtile5(p, ap, c0); break;
      case 6: sum = nt_vtile6(p, ap, c0); break;
      case 7: sum = nt_vtile7(p, ap, c0); break;
      default: sum = nt_vtile8(p, ap, c0); break;
    }
#if CK < 9
    volatile __global atomic_int* o = (volatile __global atomic_int*)out + (size_t)r0 * N + b * 32 + get_sub_group_local_id();
    atomic_fetch_add_explicit(o, sum.x, memory_order_relaxed);
    atomic_fetch_add_explicit(o + 16, sum.y, memory_order_relaxed);
#else
    const float2 sc = convert_float2(as_half2(intel_sub_group_block_read_us2(scale + (size_t)e * N + b * 32))) * (1.0f / 36.0f);
    intel_sub_group_block_write2((__global uint*)(out + ((size_t)r0 * tpr + k) * N + b * 32), as_uint2(convert_float2(sum) * asc[row * tpr + k].x * sc));
#endif
  }
}
#else

// 16 steps: sum += the products with each vector's activations (ap[t], the tile's); neg: what comes off at the end
inline __attribute__((always_inline)) void nt_chunk(const ushort* h, const int R, int c, __global const uchar* const* ap,
                                                    lptr kt, lptr mt, ushort lane4, int* sum, int* neg) {
#if DOT == 1
#pragma unroll
  for (int o = 0; o < CHUNK; o += 8) {
    int8 w, g;
    uint* wp = (uint*)&w;
    uint* gp = (uint*)&g;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const ushort m = nt_scramble(NT_STATE(h, o + s, R));
      gp[s] = nt_mask(m, mt, lane4);
      wp[s] = nt_entry(m, kt) ^ gp[s];
    }
    xa_t a;
    short* as = (short*)&a;
#pragma unroll
    for (int t = 0; t < TM; ++t)
      as[t] = (short)intel_sub_group_block_read_us((__global const ushort*)(ap[t] + (size_t)(c * CHUNK + o) * 4));
    *(acc_t*)sum = intel_sub_group_i8_i8_matrix_mad_k32(a, w, *(acc_t*)sum);
#if SGN != 1
    *(acc_t*)neg = intel_sub_group_i8_i8_matrix_mad_k32(a, g, *(acc_t*)neg);
#endif
  }
#else
  // (SG 16: lane s holds step s's four activations; SG 32: lanes 16-31 the next chunk's, not used)
  uint a[TM];
#if SGN != 7
#pragma unroll
  for (int t = 0; t < TM; ++t) a[t] = intel_sub_group_block_read((__global const uint*)(ap[t] + (size_t)c * CHUNK * 4));
#endif
#if SGN == 9
  uint a3[TM];  // (the same with the last value of each four negated: ~x + 1 in the top byte)
#pragma unroll
  for (int t = 0; t < TM; ++t) a3[t] = (a[t] ^ 0xFF000000u) + 0x01000000u;
#pragma unroll
  for (int s = 0; s < CHUNK; ++s) {
    const ushort x = NT_X(h, s, R);
#if PROBE == 1 || PROBE == 4
    const uint w = nt_at(x);
#else
    const uint w = *(__local const uint*)(size_t)nt_at(x);  // (kt, the only local variable: at offset 0)
#endif
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const uint u = sub_group_broadcast(a[t], s), v = sub_group_broadcast(a3[t], s);
      sum[t] = dot_acc_sat_4x8packed_ss_int(w, select(u, v, (uint)(as_short(x) < 0 ? 0xFFFFFFFFu : 0u)), sum[t]);
    }
  }
#else
#pragma unroll
  for (int s = 0; s < CHUNK; ++s) {
    const ushort m = nt_scramble(NT_STATE(h, s, R));
#if SGN == 4
    // (values 0-1: the entry turned by r, signs in bits 10-11; values 2-3: turned by r + 2, signs in bits 12-13. The
    //  index: 4 c + r, then the two signs)
    const ushort ct = rotate(m, (ushort)2) & (ushort)0xFFF;
    const ushort i0 = (ushort)((ushort)(ct << 3) | (ushort)((m >> 9) & (ushort)6));
    const ushort i1 = (ushort)((ushort)((ushort)(ct ^ (ushort)2) << 3) | (ushort)((m >> 11) & (ushort)6));
    const uint w = as_uint((ushort2)(*(__local const ushort*)(kt + i0), *(__local const ushort*)(kt + i1)));
#pragma unroll
    for (int t = 0; t < TM; ++t) sum[t] += dot_4x8packed_ss_int(w, sub_group_broadcast(a[t], s));
#elif SGN == 7
    const uint as = *(__local const uint*)(mt + (uint)((c * CHUNK + s) * 64) + (ushort)((m >> 8) & (ushort)0x3C));
    sum[0] += dot_4x8packed_ss_int(nt_entry(m, kt), as);
#else
    const uint k = nt_mask(m, mt, lane4), w = nt_entry(m, kt) ^ k;
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const uint as = sub_group_broadcast(a[t], s);
      sum[t] += dot_4x8packed_ss_int(w, as);
#if SGN != 1
      neg[t] += dot_4x8packed_ss_int(k, as);  // (the mask's bytes are -1)
#endif
    }
#endif
  }
#endif
#endif
}

#if PIPE  // (PIPE: a chunk's words are asked for a chunk ahead, so their way from memory overlaps the chunk before)
#define NT_LOOP(R)                                     \
  ushort g[10];                                        \
  nt_load(p + (size_t)c0 * R * 32, R, g);              \
  for (int c = c0; c < c0 + CK; ++c) {                 \
    _Pragma("unroll") for (int i = 1; i <= R; ++i) h[i] = g[i]; \
    if (c + 1 < c0 + CK) nt_load(p + (size_t)(c + 1) * R * 32, R, g); \
    nt_chunk(h, R, c, ap, kt, mt, lane4, sum, neg);    \
    h[0] = h[R];                                       \
  }
#else
#define NT_LOOP(R)                                     \
  for (int c = c0; c < c0 + CK; ++c) {                 \
    nt_load(p + (size_t)c * R * 32, R, h);             \
    nt_chunk(h, R, c, ap, kt, mt, lane4, sum, neg);    \
    h[0] = h[R];                                       \
  }
#endif
// One tile of rate R at p: the word before its first is its last (the stream is a circle)
#define NT_TILE(R)                                                                                                        \
  inline void nt_tile##R(__global const ushort* p, __global const uchar* const* ap, lptr kt, lptr mt, ushort lane4,       \
                         int c0, int* sum, int* neg) {                                                                   \
    ushort h[10];                                                                                                         \
    h[0] = intel_sub_group_block_read_us(p + (size_t)((c0 ? c0 : CHUNKS) * R - 1) * 32);                                  \
    NT_LOOP(R)                                                                                                            \
  }
NT_TILE(4)
NT_TILE(5)
NT_TILE(6)
NT_TILE(7)
NT_TILE(8)

// data: the layer's experts; scale: an f16 a row and expert ([expert][N]); tiles: per expert tile {expert, rate, first
// 16-bit word / 32, first slot, slots, 0, 0, 0}; arow: slot -> its activation row; act: rows of tpr * 576 int8; asc:
// [row][tpr] {scale, half the activations' sum}; out: [slot][tpr][N]
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void nt_mv(__global const ushort* data, __global const ushort* scale, __global const uint* book,
                    __global const int8* tiles, __global const int* arow, __global const uchar* act,
                    __global const float2* asc, __global float* out, int ntiles, int N, int tpr,
                    volatile __global atomic_int* ctr, int cs) {
  const int lid = get_local_id(0), lsz = get_local_size(0), gid = get_group_id(0), ng = get_num_groups(0);
#if SGN == 4
  __local uint kt[8192];
  for (int i = lid; i < 8192; i += lsz) {  // (word i: the pairs 2 i and 2 i + 1; pair: 4 c + r, sign 1, sign 0)
    const uint e = book[i >> 3], s = 8 * ((i >> 1) & 3);
    const char4 v = as_char4((e >> s) | (e << ((32 - s) & 31)));
    const char y = (char)(i & 1 ? -v.y : v.y);
    kt[i] = as_uint((char4)(v.x, y, (char)-v.x, y));
  }
#elif SGN == 9
  __local uint kt[32768];
#pragma unroll
  for (int i = 0; i < 32768 / 1024; i += 8)  // (32 rows of a register each a sub-group of 32: tab, made by the host)
    vstore8(vload8(0, book + lid * 32 + i), 0, kt + lid * 32 + i);
#else
  __local uint kt[4096];
  for (int i = lid; i < 4096; i += lsz) {
    const uint e = book[i >> 2], s = 8 * (i & 3);
    kt[i] = (e >> s) | (e << ((32 - s) & 31));
  }
#endif
#if SGN == 6
  __local uint mk[256];
  for (int i = lid; i < 256; i += lsz) mk[i] = nt_neg((ushort)((i >> 4) << 10)) * 255u;
#elif SGN == 7  // (this group's expert: its activations, each step's four values under the 16 sign patterns)
  __local uint mk[4 * 144 * 16];
  const int wt = gid % ntiles;
  {
    __global const uint* x = (__global const uint*)(act + (size_t)arow[tiles[wt].s3] * tpr * TILE_B);
    for (int i = lid; i < tpr * 144 * 16; i += lsz) {
      const uint n = nt_neg((ushort)((i & 15) << 10));
      const uint e = x[i >> 4] ^ (n * 255u);  // (then + 1 in the flipped bytes, no carry between bytes)
      mk[i] = ((e & 0x7F7F7F7Fu) + n) ^ (e & 0x80808080u);
    }
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  const ushort lane4 = (ushort)((get_sub_group_local_id() & 15) * 4);
  const int nsg = get_num_sub_groups(), sgi = get_sub_group_id(), per = N / SG * tpr * (CHUNKS / CK);
#if SGN == 7  // (an expert's groups share its items)
  const int gpe = max(1, ng / ntiles), end = (wt + 1) * per, step = gpe * nsg;
  if (gid / ntiles >= gpe) return;  // (a group left over: its items would be added twice)
  for (int vi = wt * per + sgi * gpe + gid / ntiles; vi < end; vi += step) {
#elif defined(DYN)  // (DYN: a thread takes the next DYN items when it is done; ctr [64], this launch's counter cs, the one
  // 32 launches ahead zeroed)
  const int end = ntiles * per;
  if (gid == 0 && sgi == 0 && get_sub_group_local_id() == 0) atomic_store_explicit(ctr + ((cs + 32) & 63) * 16, 0, memory_order_relaxed);
  for (int v0 = sgi * ng + gid, turn = 0;; ++turn) {
    if (turn) v0 = ng * nsg + sub_group_broadcast(get_sub_group_local_id() == 0 ? atomic_fetch_add_explicit(ctr + cs * 16, DYN, memory_order_relaxed) : 0, 0);
    if (v0 >= end) break;
    for (int vi = v0; vi < min(end, turn ? v0 + DYN : v0 + 1); ++vi) {
#else  // (the last, partial turn falls on every group, so on every Xe-core)
  const int end = ntiles * per, step = ng * nsg;
  for (int vi = sgi * ng + gid; vi < end; vi += step) {
#endif
    const int ti = vi / per, q0 = vi % per, c0 = q0 % (CHUNKS / CK) * CK, q = q0 / (CHUNKS / CK), b = q / tpr, k = q % tpr;
    const int8 tl = tiles[ti];
    const int e = tl.s0, R = tl.s1, r0 = tl.s3, nr = tl.s4, b32 = b * SG / 32;
#if PROBE == 2 || PROBE == 4
    __global const ushort* p = data;
#else
    __global const ushort* p = data + ((size_t)tl.s2 + (size_t)(b32 * tpr + k) * CHUNKS * R) * 32 + (b * SG) % 32;
#endif
    __global const uchar* ap[TM];
    int rows[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      rows[t] = arow[r0 + min(t, nr - 1)];
      ap[t] = act + ((size_t)rows[t] * tpr + k) * TILE_B;
    }
#if SGN == 6
    lptr mt = (lptr)mk;
#elif SGN == 7
    lptr mt = (lptr)(mk + k * 144 * 16);
#else
    lptr mt = (lptr)kt;
#endif
#if TM == 1
    int sum[1] = {0}, neg[1] = {0};
#else
    acc_t sumv = 0, negv = 0;
    int* sum = (int*)&sumv;
    int* neg = (int*)&negv;
#endif
    switch (R) {
      case 4: nt_tile4(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      case 5: nt_tile5(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      case 6: nt_tile6(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      case 7: nt_tile7(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
      default: nt_tile8(p, ap, (lptr)kt, mt, lane4, c0, sum, neg); break;
    }
#if CK < 9
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t >= nr) break;  // (uniform)
      atomic_fetch_add_explicit((volatile __global atomic_int*)out + (size_t)(r0 + t) * N + b * SG + get_sub_group_local_id(),
                                sum[t] - neg[t], memory_order_relaxed);
    }
#else
    const float sc = convert_float(as_half(intel_sub_group_block_read_us(scale + (size_t)e * N + b * SG))) * (1.0f / 36.0f);
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t >= nr) break;  // (uniform)
      const float2 a = asc[rows[t] * tpr + k];
      float v = convert_float(sum[t] - neg[t]);
#if SGN == 1
      v += a.y;
#endif
      intel_sub_group_block_write((__global uint*)(out + ((size_t)(r0 + t) * tpr + k) * N + b * SG), as_uint(v * a.x * sc));
    }
#endif
  }
#ifdef DYN
  }
#endif
}
#endif  // VI
