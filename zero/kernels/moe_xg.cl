// A prompt chunk's trellis experts on the matrix units of Xe2 (Qwen3.8 Flash Next Gyro-S on the Arc 140V, fast mode;
// ARC_MOE_XG): TQK6 gate and up, TQK7 down (docs/gyro-plan.md: 128 values share a half scale and a circular stream of 6
// or 7 bits a step; a step's 15-bit state picks four int8 values). decode_moe.cl's moe_rg decodes a row's weights again
// for every 8 tokens and sums in floats every 32 values. Here
//  - the records have 16 rows side by side in memory (ExpertStore::turn): a block's words for 16 rows are 6 or 7 lines
//    in a row;
//  - a block of 16 rows is decoded once, 32 lookups of 16 lanes in a table of all states in local memory, right into
//    the units' layout;
//  - its products with up to 96 tokens run in int8 over the 128 values, 32 tokens at a time; then the sums as floats
//    times the block's scale (exact).
// 256 registers; a work-group is a core (the table takes all of its 128 KB of local memory).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#if defined(XG_MM) || defined(XG_ONE)
#ifdef XG_GU
#define KK 2560     // (inputs)
#define NN 640      // (outputs)
#define NB 20       // (blocks of 128 a row)
#define SK 6        // (bits a step)
#define SW 6        // (double words of a block's stream)
#define SBW 13      // (a superblock: two half scales, two streams)
#define RBD 130     // (double words of a row in the record)
#define NP 80       // (passes a tile: 16 rows of the gate each, then of the up)
#else
#define KK 640
#define NN 2560
#define NB 5
#define SK 7
#define SW 7
#define SBW 15
#define RBD 75      // (of a pair of rows: 10 blocks)
#define NP 160      // (16 rows: the first or the second of 16 pairs)
#endif
#define TQ_CB8_SCALE (3.984375f / 127.0f)
inline float xg_half(uint v) { return vload_half(0, (const __private half*)&v); }
#define XG_LD1(v, p, n) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x" n "t flat[%1]:a64\n" : "=rw"(v) \
    : "rw"((ulong)(p)));
#define XG_LD(v, p) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" :: "rw"(v), "rw"((ulong)(p)));
#define XG_LDA1(v, p) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" : "=rw"(v) \
    : "rw"((ulong)(p)));
#define XG_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
// 16 tokens (a: 8 registers of 32 bytes a token) by 16 rows over 32 values: the first product of a block starts the
// sums, the others add
#define XG_MUL0(cx, cy, a, \
    w) __asm__ \
    volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
             ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
  ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\ndpas.s8.s8.8.8 (M1_NM, 16) %0.0 %%null.0 WU.0 AL(0,0)\n" \
  "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %%null.0 WU.0 AH(0,0)\n}\n" \
  :: "rw"(cx), "rw"(cy), "rw"(a), "rw"(w));
#define XG_MUL(cx, cy, a, \
    w) __asm__ \
    volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
             ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
  ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\ndpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n" \
  "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n" \
  :: "rw"(cx), "rw"(cy), "rw"(a), "rw"(w));
// f [8 tokens][16 rows] += c times the rows' scale
#define XG_FL1(r) "mov (M1_NM, 16) TF(" r ",0)<1> CV(" r ",0)<1;1,0>\n"
#define XG_FL2(r) "mad (M1_NM, 16) FV(" r ",0)<1> TF(" r ",0)<1;1,0> %2(0,0)<1;1,0> FV(" r ",0)<1;1,0>\n"
#define XG_FLUSH(f, c, \
    d) __asm__ \
    volatile("{\n.decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
             ".decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n.decl TF v_type=G type=f num_elts=128 align=GRF\n" \
  XG_FL1("0") XG_FL1("1") XG_FL1("2") XG_FL1("3") XG_FL1("4") XG_FL1("5") XG_FL1("6") XG_FL1("7")                 \
  XG_FL2("0") XG_FL2("1") XG_FL2("2") XG_FL2("3") XG_FL2("4") XG_FL2("5") XG_FL2("6") XG_FL2("7") "}\n" :: "rw"(f), \
      "rw"(c), "rw"(d));
#define XG_CP(v, \
    c) __asm__ \
    volatile("{\n.decl CV v_type=G type=f num_elts=128 alias=<%1,0>\n" \
             ".decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n" \
  "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));

// eight steps of 16 rows: the table's byte offset is 15 stream bits from bit (31 - t) SK, circular, times 4 (shr, shl,
// (a | b) & mask); then the lookup, right into the units' layout. By hand: the compiler makes all 32 offsets of a block
//  first and runs out of registers. (q: the stream's words, m: 0x1FFFC)
#define XG_DECH(w) \
    "{\n.decl QV v_type=G type=ud num_elts=128 alias=<%1,0>\n.decl QO v_type=G type=ud num_elts=128 align=GRF\n" \
    ".decl QU v_type=G type=ud num_elts=16 align=GRF\n" \
  ".decl W0 v_type=G type=ud num_elts=16 alias=<%0,0>\n.decl QA0 v_type=G type=ud num_elts=16 alias=<QO,0>\n" \
  ".decl W1 v_type=G type=ud num_elts=16 alias=<%0,64>\n.decl QA1 v_type=G type=ud num_elts=16 alias=<QO,64>\n" \
  ".decl W2 v_type=G type=ud num_elts=16 alias=<%0,128>\n.decl QA2 v_type=G type=ud num_elts=16 alias=<QO,128>\n" \
  ".decl W3 v_type=G type=ud num_elts=16 alias=<%0,192>\n.decl QA3 v_type=G type=ud num_elts=16 alias=<QO,192>\n" \
  ".decl W4 v_type=G type=ud num_elts=16 alias=<%0,256>\n.decl QA4 v_type=G type=ud num_elts=16 alias=<QO,256>\n" \
  ".decl W5 v_type=G type=ud num_elts=16 alias=<%0,320>\n.decl QA5 v_type=G type=ud num_elts=16 alias=<QO,320>\n" \
  ".decl W6 v_type=G type=ud num_elts=16 alias=<%0,384>\n.decl QA6 v_type=G type=ud num_elts=16 alias=<QO,384>\n" \
  ".decl W7 v_type=G type=ud num_elts=16 alias=<%0,448>\n.decl QA7 v_type=G type=ud num_elts=16 alias=<QO,448>\n"
#if SK == 6
#define XG_DEC0(w) __asm__ volatile(XG_DECH(w) \
  "shr (M1, 16) QA0(0,0)<1> QV(5,0)<1;1,0> 0x18:ud\nshl (M1, 16) QU(0,0)<1> QV(0,0)<1;1,0> 0x8:ud\n" \
  "bfn.xE0 (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(5,0)<1;1,0> 0x12:ud\nshl (M1, 16) QU(0,0)<1> QV(0,0)<1;1,0> 0xe:ud\n" \
  "bfn.xE0 (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(5,0)<1;1,0> 0xc:ud\nand (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(5,0)<1;1,0> 0x6:ud\nand (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(5,0)<1;1,0> 0x0:ud\nand (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(4,0)<1;1,0> 0x1a:ud\nshl (M1, 16) QU(0,0)<1> QV(5,0)<1;1,0> 0x6:ud\n" \
  "bfn.xE0 (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(4,0)<1;1,0> 0x14:ud\nshl (M1, 16) QU(0,0)<1> QV(5,0)<1;1,0> 0xc:ud\n" \
  "bfn.xE0 (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shr (M1, 16) QA7(0,0)<1> QV(4,0)<1;1,0> 0xe:ud\nand (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#define XG_DEC1(w) __asm__ volatile(XG_DECH(w) \
  "shr (M1, 16) QA0(0,0)<1> QV(4,0)<1;1,0> 0x8:ud\nand (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(4,0)<1;1,0> 0x2:ud\nand (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(3,0)<1;1,0> 0x1c:ud\nshl (M1, 16) QU(0,0)<1> QV(4,0)<1;1,0> 0x4:ud\n" \
  "bfn.xE0 (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(3,0)<1;1,0> 0x16:ud\nshl (M1, 16) QU(0,0)<1> QV(4,0)<1;1,0> 0xa:ud\n" \
  "bfn.xE0 (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(3,0)<1;1,0> 0x10:ud\nshl (M1, 16) QU(0,0)<1> QV(4,0)<1;1,0> 0x10:ud\n" \
  "bfn.xE0 (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(3,0)<1;1,0> 0xa:ud\nand (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(3,0)<1;1,0> 0x4:ud\nand (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shl (M1, 16) QA7(0,0)<1> QV(3,0)<1;1,0> 0x2:ud\nand (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#define XG_DEC2(w) __asm__ volatile(XG_DECH(w) \
  "shr (M1, 16) QA0(0,0)<1> QV(2,0)<1;1,0> 0x18:ud\nshl (M1, 16) QU(0,0)<1> QV(3,0)<1;1,0> 0x8:ud\n" \
  "bfn.xE0 (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(2,0)<1;1,0> 0x12:ud\nshl (M1, 16) QU(0,0)<1> QV(3,0)<1;1,0> 0xe:ud\n" \
  "bfn.xE0 (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(2,0)<1;1,0> 0xc:ud\nand (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(2,0)<1;1,0> 0x6:ud\nand (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(2,0)<1;1,0> 0x0:ud\nand (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(1,0)<1;1,0> 0x1a:ud\nshl (M1, 16) QU(0,0)<1> QV(2,0)<1;1,0> 0x6:ud\n" \
  "bfn.xE0 (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(1,0)<1;1,0> 0x14:ud\nshl (M1, 16) QU(0,0)<1> QV(2,0)<1;1,0> 0xc:ud\n" \
  "bfn.xE0 (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shr (M1, 16) QA7(0,0)<1> QV(1,0)<1;1,0> 0xe:ud\nand (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#define XG_DEC3(w) __asm__ volatile(XG_DECH(w) \
  "shr (M1, 16) QA0(0,0)<1> QV(1,0)<1;1,0> 0x8:ud\nand (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(1,0)<1;1,0> 0x2:ud\nand (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(0,0)<1;1,0> 0x1c:ud\nshl (M1, 16) QU(0,0)<1> QV(1,0)<1;1,0> 0x4:ud\n" \
  "bfn.xE0 (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(0,0)<1;1,0> 0x16:ud\nshl (M1, 16) QU(0,0)<1> QV(1,0)<1;1,0> 0xa:ud\n" \
  "bfn.xE0 (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(0,0)<1;1,0> 0x10:ud\nshl (M1, 16) QU(0,0)<1> QV(1,0)<1;1,0> 0x10:ud\n" \
  "bfn.xE0 (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(0,0)<1;1,0> 0xa:ud\nand (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(0,0)<1;1,0> 0x4:ud\nand (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shl (M1, 16) QA7(0,0)<1> QV(0,0)<1;1,0> 0x2:ud\nand (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#else
#define XG_DEC0(w) __asm__ volatile(XG_DECH(w) \
  "shr (M1, 16) QA0(0,0)<1> QV(6,0)<1;1,0> 0x17:ud\nshl (M1, 16) QU(0,0)<1> QV(0,0)<1;1,0> 0x9:ud\n" \
  "bfn.xE0 (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(6,0)<1;1,0> 0x10:ud\nshl (M1, 16) QU(0,0)<1> QV(0,0)<1;1,0> 0x10:ud\n" \
  "bfn.xE0 (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(6,0)<1;1,0> 0x9:ud\nand (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(6,0)<1;1,0> 0x2:ud\nand (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(5,0)<1;1,0> 0x1b:ud\nshl (M1, 16) QU(0,0)<1> QV(6,0)<1;1,0> 0x5:ud\n" \
  "bfn.xE0 (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(5,0)<1;1,0> 0x14:ud\nshl (M1, 16) QU(0,0)<1> QV(6,0)<1;1,0> 0xc:ud\n" \
  "bfn.xE0 (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(5,0)<1;1,0> 0xd:ud\nand (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shr (M1, 16) QA7(0,0)<1> QV(5,0)<1;1,0> 0x6:ud\nand (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#define XG_DEC1(w) __asm__ volatile(XG_DECH(w) \
  "shl (M1, 16) QA0(0,0)<1> QV(5,0)<1;1,0> 0x1:ud\nand (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(4,0)<1;1,0> 0x18:ud\nshl (M1, 16) QU(0,0)<1> QV(5,0)<1;1,0> 0x8:ud\n" \
  "bfn.xE0 (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(4,0)<1;1,0> 0x11:ud\nshl (M1, 16) QU(0,0)<1> QV(5,0)<1;1,0> 0xf:ud\n" \
  "bfn.xE0 (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(4,0)<1;1,0> 0xa:ud\nand (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(4,0)<1;1,0> 0x3:ud\nand (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(3,0)<1;1,0> 0x1c:ud\nshl (M1, 16) QU(0,0)<1> QV(4,0)<1;1,0> 0x4:ud\n" \
  "bfn.xE0 (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(3,0)<1;1,0> 0x15:ud\nshl (M1, 16) QU(0,0)<1> QV(4,0)<1;1,0> 0xb:ud\n" \
  "bfn.xE0 (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shr (M1, 16) QA7(0,0)<1> QV(3,0)<1;1,0> 0xe:ud\nand (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#define XG_DEC2(w) __asm__ volatile(XG_DECH(w) \
  "shr (M1, 16) QA0(0,0)<1> QV(3,0)<1;1,0> 0x7:ud\nand (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(3,0)<1;1,0> 0x0:ud\nand (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(2,0)<1;1,0> 0x19:ud\nshl (M1, 16) QU(0,0)<1> QV(3,0)<1;1,0> 0x7:ud\n" \
  "bfn.xE0 (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(2,0)<1;1,0> 0x12:ud\nshl (M1, 16) QU(0,0)<1> QV(3,0)<1;1,0> 0xe:ud\n" \
  "bfn.xE0 (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(2,0)<1;1,0> 0xb:ud\nand (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(2,0)<1;1,0> 0x4:ud\nand (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(1,0)<1;1,0> 0x1d:ud\nshl (M1, 16) QU(0,0)<1> QV(2,0)<1;1,0> 0x3:ud\n" \
  "bfn.xE0 (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shr (M1, 16) QA7(0,0)<1> QV(1,0)<1;1,0> 0x16:ud\nshl (M1, 16) QU(0,0)<1> QV(2,0)<1;1,0> 0xa:ud\n" \
  "bfn.xE0 (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#define XG_DEC3(w) __asm__ volatile(XG_DECH(w) \
  "shr (M1, 16) QA0(0,0)<1> QV(1,0)<1;1,0> 0xf:ud\nand (M1, 16) QA0(0,0)<1> QA0(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W0:d32 flat[QA0]:a32\n" \
  "shr (M1, 16) QA1(0,0)<1> QV(1,0)<1;1,0> 0x8:ud\nand (M1, 16) QA1(0,0)<1> QA1(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W1:d32 flat[QA1]:a32\n" \
  "shr (M1, 16) QA2(0,0)<1> QV(1,0)<1;1,0> 0x1:ud\nand (M1, 16) QA2(0,0)<1> QA2(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W2:d32 flat[QA2]:a32\n" \
  "shr (M1, 16) QA3(0,0)<1> QV(0,0)<1;1,0> 0x1a:ud\nshl (M1, 16) QU(0,0)<1> QV(1,0)<1;1,0> 0x6:ud\n" \
  "bfn.xE0 (M1, 16) QA3(0,0)<1> QA3(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W3:d32 flat[QA3]:a32\n" \
  "shr (M1, 16) QA4(0,0)<1> QV(0,0)<1;1,0> 0x13:ud\nshl (M1, 16) QU(0,0)<1> QV(1,0)<1;1,0> 0xd:ud\n" \
  "bfn.xE0 (M1, 16) QA4(0,0)<1> QA4(0,0)<1;1,0> QU(0,0)<1;1,0> %2(0,0)<0;1,0>\n" \
  "lsc_load.slm (M1, 16) W4:d32 flat[QA4]:a32\n" \
  "shr (M1, 16) QA5(0,0)<1> QV(0,0)<1;1,0> 0xc:ud\nand (M1, 16) QA5(0,0)<1> QA5(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W5:d32 flat[QA5]:a32\n" \
  "shr (M1, 16) QA6(0,0)<1> QV(0,0)<1;1,0> 0x5:ud\nand (M1, 16) QA6(0,0)<1> QA6(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W6:d32 flat[QA6]:a32\n" \
  "shl (M1, 16) QA7(0,0)<1> QV(0,0)<1;1,0> 0x2:ud\nand (M1, 16) QA7(0,0)<1> QA7(0,0)<1;1,0> 0x1FFFC:ud\n" \
  "lsc_load.slm (M1, 16) W7:d32 flat[QA7]:a32\n" \
  "}\n" :: "rw"(w), "rw"(q), "rw"(m));
#endif

// block b of the item's 16 rows: its stream words; a superblock's scales. As the file has the records, by 2D loads
// turned by the load unit, a lane a row: gate / up: two rows a line of the surface (1,040 bytes: a pitch must be a
// multiple of 16), so an item is the 16 even or the 16 odd rows of 32; down: four pairs of rows a line (1,200 bytes),
// an item pairs c, c + 4, .. of 64. -DXG_PL: records with 16 rows side by side (ExpertStore::turn)
#ifdef XG_PL
#define XG_AT(b) (rows + ((size_t)((b) >> 1) * SBW + 1 + ((b) & 1) * SW) * 16)
#define XG_ASKQ(q, b) { __global const uint* p_ = XG_AT(b); const uint4 l_ = intel_sub_group_block_read4(p_); \
    XG_ASKR(q, p_) q.lo = l_; }
#if SW == 6
#define XG_ASKR(q, p) { const uint2 h_ = intel_sub_group_block_read2(p + 64); q.s45 = h_; }
#else
#define XG_ASKR(q, p) { const uint2 h_ = intel_sub_group_block_read2(p + 64); const uint t_ = \
    intel_sub_group_block_read(p + 96); q.s45 = h_, q.s6 = t_; }
#endif
#define XG_ASKS(s, b) s = intel_sub_group_block_read(rows + (size_t)((b) >> 1) * SBW * 16);
#else
#ifdef XG_GU
#define XG_SURF "0x40F,0xF,0x40F"
#else
#define XG_SURF "0x4AF,0xF,0x4AF"
#endif
#define XG_2D(v, n, \
    x) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d32." n "x16tn flat[%1," XG_SURF ",%2,0x0]\n" : "=rw"(v) \
    : "rw"((ulong)(rows)), "rw"(x));
#define XG_ASKQ(q, b) { const int x_ = xr + ((b) >> 1) * SBW + 1 + ((b) & 1) * SW; uint8 q_; XG_2D(q_, "8", x_) q = \
    q_; }
#define XG_ASKS(s, b) { const int x_ = xr + ((b) >> 1) * SBW; uint s_; XG_2D(s_, "1", x_) s = s_; }
#endif

#ifdef XG_MM
#define XG_FLOATS float8 f0, float8 f1, float8 f2, float8 f3, float8 f4, float8 f5, float8 f6, float8 f7, float8 f8, \
    float8 f9, float8 f10, float8 f11
#define XG_FREFS f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11
// a tile's inputs: [piece of 32 values][slot][32]; here piece p of block b, from 32-token part j on
#define XG_PC(b, p, j) (act + ((b) * 4 + (p)) * SS + (j) * 1024)
// part j (32 tokens) through a block. Inputs are asked for two pieces ahead: a0, a1 (16 tokens each) hold pieces 0 and
// 2, a2, a3 pieces 1 and 3; N0, N1: what they hold after it (pieces 0 and 1 of the next part). D0 - D3: after a piece's
// last use its weights' registers take the next block's (the last part's work)
#define XG_FULL(j, fa, fb, fc, fd, N0, N1, D)                                                                   \
    XG_MUL0(c0, c1, a0, w0) XG_LD(a0, XG_PC(b, 2, j)) XG_MUL0(c2, c3, a1, w0) XG_LD(a1, XG_PC(b, 2, j) + 512) D(0) \
    XG_MUL(c0, c1, a2, w1) XG_LD(a2, XG_PC(b, 3, j)) XG_MUL(c2, c3, a3, w1) XG_LD(a3, XG_PC(b, 3, j) + 512) D(1)   \
    XG_MUL(c0, c1, a0, w2) XG_MUL(c2, c3, a1, w2) N0 D(2)                                                       \
    XG_MUL(c0, c1, a2, w3) XG_MUL(c2, c3, a3, w3) N1 D(3)                                                       \
    XG_FLUSH(fa, c0, d) XG_FLUSH(fb, c1, d) XG_FLUSH(fc, c2, d) XG_FLUSH(fd, c3, d)
#define XG_HALF(j, fa, fb, N0, N1, D)                                                                           \
    XG_MUL0(c0, c1, a0, w0) XG_LD(a0, XG_PC(b, 2, j)) D(0) XG_MUL(c0, c1, a2, w1) XG_LD(a2, XG_PC(b, 3, j)) D(1)   \
    XG_MUL(c0, c1, a0, w2) N0 D(2) XG_MUL(c0, c1, a2, w3) N1 D(3)                                               \
    XG_FLUSH(fa, c0, d) XG_FLUSH(fb, c1, d)
#define XG_DN(p)
#define XG_DW(p) if (more) { XG_DEC##p(w##p) }

#define XG_A1(p) XG_LD(a0, p)
#define XG_A2(p) XG_LD(a0, p) XG_LD(a1, p + 512)
#define XG_B1(p) XG_LD(a2, p)
#define XG_B2(p) XG_LD(a2, p) XG_LD(a3, p + 512)
#define XG_T1 XG_HALF(0, f0, f1, XG_A1(nb), XG_B1(nb + SS), XG_DW)
#define XG_T2 XG_FULL(0, f0, f1, f2, f3, XG_A2(nb), XG_B2(nb + SS), XG_DW)
#define XG_T3 XG_FULL(0, f0, f1, f2, f3, XG_A1(XG_PC(b, 0, 1)), XG_B1(XG_PC(b, 1, 1)), XG_DN) XG_HALF(1, f4, f5, \
    XG_A2(nb), XG_B2(nb + SS), XG_DW)
#define XG_T4 XG_FULL(0, f0, f1, f2, f3, XG_A2(XG_PC(b, 0, 1)), XG_B2(XG_PC(b, 1, 1)), XG_DN) XG_FULL(1, f4, f5, f6, \
    f7, XG_A2(nb), XG_B2(nb + SS), XG_DW)
#define XG_T5 XG_FULL(0, f0, f1, f2, f3, XG_A2(XG_PC(b, 0, 1)), XG_B2(XG_PC(b, 1, 1)), XG_DN) XG_FULL(1, f4, f5, f6, \
    f7, XG_A1(XG_PC(b, 0, 2)), XG_B1(XG_PC(b, 1, 2)), XG_DN) XG_HALF(2, f8, f9, XG_A2(nb), XG_B2(nb + SS), XG_DW)
#define XG_T6 XG_FULL(0, f0, f1, f2, f3, XG_A2(XG_PC(b, 0, 1)), XG_B2(XG_PC(b, 1, 1)), XG_DN) XG_FULL(1, f4, f5, f6, \
    f7, XG_A2(XG_PC(b, 0, 2)), XG_B2(XG_PC(b, 1, 2)), XG_DN) XG_FULL(2, f8, f9, f10, f11, XG_A2(nb), XG_B2(nb + SS), \
    XG_DW)
// before block b: a core's threads wait for each other, then each asks for its share of the inputs of block b + PFD,
// 512 bytes at a time, for all of them
#ifndef BAR
#define BAR NB  // (blocks between two such waits: only at a pass's start)
#endif
#ifndef PFD
#define PFD 2
#endif
#define XG_PRE(p) __asm__ volatile("lsc_load.ugm.ca.ca (M1_NM, 1) %%null:d64x64t flat[%0]:a64\n" :: "rw"((ulong)(p)));
#define XG_SHARE(b) for (int c_ = si; c_ * 4 < nr; c_ += sm) XG_PRE(XG_PC(b, 0, 0) + c_ * 512)
#define XG_STEP(b) if ((b) % BAR == 0) barrier(CLK_LOCAL_MEM_FENCE); if ((b) + PFD < NB) { XG_SHARE((b) + PFD) }
// rows, xr: the item's 16 rows; b0: the first block of theirs. A pair of down rows (640 values, 5 blocks) lies as the
// first row's blocks 0 - 3, the second's 0 - 3
// (b0 = 4), then block 4 of both (src/quants.h tq_raw_matrix)
#ifdef XG_GU
#define XG_PB(b) (b)
#else
#define XG_PB(b) ((b) < 4 ? b0 + (b) : 8 + b0 / 4)
#endif
#define XG_TILE(G)                                                                                              \
  inline __attribute__((always_inline)) void xg_tile##G(__global const uint* rows, const int xr, const int b0, \
      __global const uchar* act, const int nr, const int si, const int sm, XG_FLOATS) { \
    const int SS = nr * 32;                                                                                     \
    ushort16 a0, a1, a2, a3; \
    int8 c0, c1, c2, c3;                                                                                        \
    uint8 w0, w1, w2, w3, q = 0, qn = 0;                                                                        \
    XG_DEF(c0) XG_DEF(c1) XG_DEF(c2) XG_DEF(c3) XG_DEF(w0) XG_DEF(w1) XG_DEF(w2) XG_DEF(w3)                       \
    XG_LDA1(a0, act) XG_LDA1(a1, act + 512) XG_LDA1(a2, act + SS) XG_LDA1(a3, act + SS + 512) \
    uint sn, s;                                                                                                 \
    const uint m = 0x1FFFCu;                                                                                    \
    XG_ASKQ(q, XG_PB(0)) XG_ASKS(sn, XG_PB(0)) \
    s = sn;                                                                                                     \
    XG_DEC0(w0) XG_DEC1(w1) XG_DEC2(w2) XG_DEC3(w3)                                                               \
    XG_ASKQ(q, XG_PB(1)) XG_ASKQ(qn, XG_PB(2)) \
    __attribute__((opencl_unroll_hint(1))) for (int b = 0; b < NB; ++b) {                                       \
      XG_STEP(b)                                                                                                \
      const bool more = b + 1 < NB;                                                                             \
      const float d = xg_half(XG_PB(b) & 1 ? s >> 16 : s) * TQ_CB8_SCALE;                                             \
      if (b & 1) s = sn;                                                                                        \
      __global const uchar* nb = XG_PC(min(b + 1, NB - 1), 0, 0);                                               \
      XG_T##G                                                                                                   \
      q = qn;                                                                                                   \
      if (b + 3 < NB) XG_ASKQ(qn, XG_PB(b + 3))                                                                       \
      if (b + 2 < NB && (b & 1) == 0) XG_ASKS(sn, XG_PB(b + 2))                                                      \
    }                                                                                                           \
  }
XG_TILE(1) XG_TILE(2) XG_TILE(3) XG_TILE(4) XG_TILE(5) XG_TILE(6)

// ---- the output, 8 slots in one message of 16 halves each
#ifdef XG_GU
#define XG_PITCH "0x4FF"
#else
#define XG_PITCH "0x9FF"
#endif
#define XG_ST8(o, p, x, \
    y) __asm__ volatile("lsc_store_block2d.ugm (M1_NM, 1) flat[%0," XG_PITCH ",0xFFFFFF," XG_PITCH \
    ",%1,%2] %3:d16.16x8nn\n" :: "rw"((ulong)(p)), "rw"(x), "rw"(y), "rw"(o));
#define XG_LG8(o, p, x, \
    y) __asm__ volatile("lsc_load_block2d.ugm (M1_NM, 1) %0:d16.16x8nn flat[%1," XG_PITCH ",0xFFFFFF," XG_PITCH \
    ",%2,%3]\n" : "=rw"(o) : "rw"((ulong)(p)), "rw"(x), "rw"(y));
#ifdef XG_GU
#define XG_IN(slot) fa[ix[slot]]
#else
#define XG_IN(slot) (fa[slot] * fb[slot])
#endif
#ifdef XG_GU
#define NO NN
inline float xg_silu(float g) { return g * native_recip(1.0f + native_exp(-g)); }
#define XG_FN(x, i) ((x) * select(1.0f, xg_silu(convert_float(as_half(((ushort*)&gv)[i]))), phm))
// (read in the gate's turn too, for nothing: a branch here cost the compiler its registers)
#define XG_GATE8 ushort8 gv; { ushort8 r_; XG_LG8(r_, to, x0, y) gv = r_; }
#define XG_GATE1 ushort8 gv = 0; _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < h) ((ushort*)&gv)[i] = \
    intel_sub_group_block_read_us(to + (size_t)(y + i) * NO + x0);
#else
#define NO (NN / 2)
#define XG_FN(x, i) (x)
#define XG_GATE8
#define XG_GATE1
#endif
#define XG_VAL(fi) _Pragma("unroll") for (int i = 0; i < 8; ++i) { const float x = ((float*)&v)[i] \
    * sub_group_broadcast(fi, i); ((ushort*)&o)[i] = as_ushort(convert_half(XG_FN(x, i))); }
#define XG_OUT(g, f)                                                                                            \
  if (g * 8 + 8 <= nr) {                                                                                        \
    float8 v;                                                                                                   \
    XG_CP(v, f)                                                                                                 \
    const int y = r0 + g * 8;                                                                                   \
    const float fi = XG_IN(y + min(lane, 7));                                                                   \
    ushort8 o;                                                                                                  \
    XG_GATE8                                                                                                    \
    XG_VAL(fi)                                                                                                  \
    XG_ST8(o, to, x0, y)                                                                                        \
  } else if (g * 8 < nr) { float8 v_; XG_CP(v_, f) rest = v_; }
#define XG_ZF(f) float8 f; { int8 z_; XG_DEF(z_) f = as_float8(z_); }
#define XG_DEFF(f) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(f));

// xaddr: the experts' records, xo0 / xo1 where the part (gate, up) starts in one; tiles: their number, then expert,
// first slot, slots (at most 96); act: the tiles' inputs (first slot x KK on: [piece of 32][slot of the tile][32]); fa:
// the inputs' scales (by ix[slot] for gate / up), fb: the slots' weights (down); tst: the state table. out: gate / up
// [slot][640] halves silu(gate) up; down [half][slot][1280] halves, half h the rows 2 i + h. grid (groups * 512), local
// 512
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_mm(__global const ulong* xaddr, int xo0, int xo1, __global const int* tiles, __global const uchar* act,
    __global ushort* out, int slots,
                    __global const float* fa, __global const int* ix, __global const float* fb,
                        __global const uint* tst) {
  __local uint tab[32768] __attribute__((aligned(64)));
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id(), sg =
      get_sub_group_id();
  for (int i = sg * 128; i < 32768; i += nsg * 128) {
    const uint8 v = intel_sub_group_block_read8(tst + i);
    intel_sub_group_block_write8(tab + i, v);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // A core takes every ng-th tile whole. Its passes (16 rows of the gate, of the up; of the down) go to the threads in
  // rounds of 32, a tile after the other; a tile's gates come first, so a round later than a gate its up reads it.
  // Every thread takes part in every round's waits
  const int gid = get_group_id(0), total = (tiles[0] - gid + ng - 1) / ng * NP;
  for (int rd = 0; rd * nsg < total; ++rd) {
    const int P = rd * nsg + sg;
    if (rd) barrier(CLK_GLOBAL_MEM_FENCE);
    if (P >= total) {
      for (int b = 0; b < NB; b += BAR) barrier(CLK_LOCAL_MEM_FENCE);
      continue;
    }
    const int k = P / NP, p = P % NP, lo = max(0, rd * nsg - k * NP), hi = min(NP, (rd + 1) * nsg - k * NP), si = p
        - lo, sm = hi - lo;
    __global const int* tl = tiles + 1 + 3 * (gid + ng * k);
    const int e = tl[0], r0 = tl[1], nr = tl[2], n16 = (nr + 15) / 16;
    __global const uchar* rec = (__global const uchar*)xaddr[e];
    __global const uchar* act_ = act + (size_t)r0 * KK;
#ifdef XG_GU
    const int ph = p >= NP / 2, it = p % (NP / 2), x0 = it * 16, b0 = 0, phm = -ph;
    __global ushort* to = out;
#ifdef XG_PL
    const int xr = 0;
    __global const uint* rows = (__global const uint*)(rec + (ph ? xo1 : xo0)) + (size_t)it * 16 * RBD;
#else
    const int xr = it % 2 * RBD;
    __global const uint* rows = (__global const uint*)(rec + (ph ? xo1 : xo0)) + (size_t)(it / 2) * 32 * RBD;
#endif
#else
    const int x0 = p / 2 * 16, b0 = p % 2 * 4;
    __global ushort* to = out + (size_t)(p % 2) * slots * NO;
#ifdef XG_PL
    const int xr = 0;
    __global const uint* rows = (__global const uint*)(rec + xo0) + (size_t)(p / 2) * 16 * RBD;
#else
    const int xr = p / 2 % 4 * RBD;
    __global const uint* rows = (__global const uint*)(rec + xo0) + (size_t)(p / 8) * 64 * RBD;
#endif
#endif
    {
      const int SS = nr * 32;
      const __global uchar* act = act_;
      for (int b = 0; b < PFD; ++b) { XG_SHARE(b) }
    }
    float8 f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11;
    XG_DEFF(f0) XG_DEFF(f1) XG_DEFF(f2) XG_DEFF(f3) XG_DEFF(f4) XG_DEFF(f5) XG_DEFF(f6) XG_DEFF(f7) XG_DEFF(f8)
        XG_DEFF(f9) XG_DEFF(f10) XG_DEFF(f11)
    if (n16 > 5) xg_tile6(rows, xr, b0, act_, nr, si, sm, XG_FREFS);
    else if (n16 > 4) xg_tile5(rows, xr, b0, act_, nr, si, sm, XG_FREFS);
    else if (n16 > 3) xg_tile4(rows, xr, b0, act_, nr, si, sm, XG_FREFS);
    else if (n16 > 2) xg_tile3(rows, xr, b0, act_, nr, si, sm, XG_FREFS);
    else if (n16 > 1) xg_tile2(rows, xr, b0, act_, nr, si, sm, XG_FREFS);
    else xg_tile1(rows, xr, b0, act_, nr, si, sm, XG_FREFS);
    float8 rest = 0;
    XG_OUT(0, f0) XG_OUT(1, f1) XG_OUT(2, f2) XG_OUT(3, f3) XG_OUT(4, f4) XG_OUT(5, f5) XG_OUT(6, f6) XG_OUT(7,
        f7) XG_OUT(8, f8) XG_OUT(9, f9) XG_OUT(10, f10) XG_OUT(11, f11)
    if (nr % 8) {  // (the last slots, fewer than 8)
      const float8 v = rest;
      const int h = nr % 8, y = r0 + nr - h;
      const float fi = XG_IN(y + min(lane, h - 1));
      ushort8 o;
      XG_GATE1
      XG_VAL(fi)
      _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < h) intel_sub_group_block_write_us(to + (size_t)(y + i) * NO
          + x0, ((ushort*)&o)[i]);
    }
  }
}
#endif  // XG_MM

#ifdef XG_ONE
// ---- A pass of 1 - 8 rows (generation, a check of drafts): tiles of an expert's rows, up to TMX. An item is 16 rows
// of the weights, block after block: the lookups, a product with the tile's tokens, the sums as floats. All of a core's
// threads (128 registers), or half of them for 8 rows
#define XG_STR_(x) #x
#define XG_STR(x) XG_STR_(x)
#if TMX == 1
typedef ushort xa_t; typedef int xi_t; typedef float xf_t;
#define XG_AN 8
#elif TMX == 2
typedef ushort2 xa_t; typedef int2 xi_t; typedef float2 xf_t;
#define XG_AN 16
#elif TMX == 4
typedef ushort4 xa_t; typedef int4 xi_t; typedef float4 xf_t;
#define XG_AN 32
#else
typedef ushort8 xa_t; typedef int8 xi_t; typedef float8 xf_t;
#define XG_AN 64
#endif
#define XG_M0(c, a, \
    w) __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=" XG_STR(XG_AN) \
    " alias=<%1,0>\n.decl WU v_type=G type=ud num_elts=128 alias=<%2,0>\n" \
  "dpas.s8.s8.8." XG_STR(TMX) " (M1_NM, 16) %0.0 %%null.0 WU.0 AL(0,0)\n}\n" : "=rw"(c) : "rw"(a), "rw"(w));
#define XG_M1(o, c, a, \
    w) __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=" XG_STR(XG_AN) \
    " alias=<%2,0>\n.decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n" \
  "dpas.s8.s8.8." XG_STR(TMX) " (M1_NM, 16) %0.0 %1.0 WU.0 AL(0,0)\n}\n" : "=rw"(o) : "rw"(c), "rw"(a), "rw"(w));
// f [token][16 rows] += block b's products; q: its words, sc its superblock's scales, ap [token]: the tokens' rows of
// int8 inputs
#define XG_BLOCK(f, q, sc, hi)                                                                                  \
  {                                                                                                             \
    uint8 w;                                                                                                    \
    XG_DEF(w)                                                                                                   \
    xi_t c0, c1, c2, c3;                                                                                        \
    xa_t a;                                                                                                     \
    XG_IN1(0) XG_DEC0(w) XG_M0(c0, a, w) XG_IN1(1) XG_DEC1(w) XG_M1(c1, c0, a, w)                                 \
    XG_IN1(2) XG_DEC2(w) XG_M1(c2, c1, a, w) XG_IN1(3) XG_DEC3(w) XG_M1(c3, c2, a, w)                             \
    const float d = xg_half(hi ? sc >> 16 : sc);                                                                \
    _Pragma("unroll") for (int t = 0; t < TMX; ++t) ((float*)&f)[t] = fma(convert_float(((const int*)&c3)[t]), d, \
        ((const float*)&f)[t]); \
  }
// block b's words q, and with an even one its superblock's scales s: one message (raw: 8 double words of 16 rows)
#ifdef XG_PL
#define XG_ASK(q, s, b) { __global const uint* p_ = rows + ((size_t)((b) >> 1) * SBW + ((b) & 1) * (1 + SW)) * 16; \
    const uint4 l_ = intel_sub_group_block_read4(p_); \
  const uint2 h_ = intel_sub_group_block_read2(p_ + 64); if ((b) & 1) { q.lo = l_, q.s45 = h_; XG_ASK7(q.s6, p_ \
      + 96) } else { s = l_.s0, q.s012 = l_.s123, q.s34 = h_; XG_ASK8(q, p_ + 96) } }
#if SW == 6
#define XG_ASK7(d, p)
#define XG_ASK8(q, p) q.s5 = intel_sub_group_block_read(p);
#else
#define XG_ASK7(d, p) d = intel_sub_group_block_read(p);
#define XG_ASK8(q, p) { const uint2 t_ = intel_sub_group_block_read2(p); q.s56 = t_; }
#endif
#else
#define XG_ASK(q, s, b) { const int x_ = xr + ((b) >> 1) * SBW + ((b) & 1) * (1 + SW); uint8 v_; XG_2D(v_, "8", \
    x_) if ((b) & 1) q = v_; else s = v_.s0, q.s0123 = v_.s1234, q.s456 = v_.s567; }
#endif
#define XG_IN1(p) _Pragma("unroll") for (int t = 0; t < TMX; ++t) ((ushort*)&a)[t] = \
    intel_sub_group_block_read_us(ap[t] + b * 64 + p * 16);
// item it's 16 rows (down: pairs): where they start, and which columns they make
#ifdef XG_PL
#define XG_XR(it, n) 0
#define XG_R0(it, n) (size_t)(it) * 16 * RBD
#define XG_COL2(it) (it) * 16
#define XG_LANE2 lane
#define XG_COL4(it) (it) * 16
#define XG_LANE4 lane
#else
#define XG_XR(it, n) (it) % (n) * RBD
#define XG_R0(it, n) (size_t)((it) / (n)) * 16 * (n) * RBD
#define XG_COL2(it) ((it) / 2 * 32 + (it) % 2)
#define XG_LANE2 2 * lane
#define XG_COL4(it) ((it) / 4 * 64 + (it) % 4)
#define XG_LANE4 4 * lane
#endif
#define XG_TABLE                                                                                                \
  __local uint tab[32768] __attribute__((aligned(64)));                                                         \
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), lane = get_sub_group_local_id(), sg = \
      get_sub_group_id(); \
  for (int i = sg * 128; i < 32768; i += nsg * 128) { const uint8 v = intel_sub_group_block_read8(tst + i); \
      intel_sub_group_block_write8(tab + i, v); } \
  barrier(CLK_LOCAL_MEM_FENCE);                                                                                 \
  const uint m = 0x1FFFCu;

#ifdef XG_GU
// h [slot][ldh] floats: silu(gate) up. act [token][2560] int8, fa its scales a token. grid (groups * L), local L
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_gu1(__global const ulong* xaddr, int xo0, int xo1, __global const int* tiles,
    __global const ushort* act, __global const float* fa, __global const int* stok,
                     __global float* out, int ldh, __global const uint* tst) {
  XG_TABLE
  for (int vi = get_group_id(0) + sg * ng; vi < tiles[0] * 40; vi += ng * nsg) {
    const int ti = vi / 40, it = vi % 40, xr = XG_XR(it, 2);
    const int e = tiles[1 + 3 * ti], r0 = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti];
    __global const uchar* rec = (__global const uchar*)xaddr[e];
    __global const ushort* ap[TMX];
    float s[TMX];
    _Pragma("unroll") for (int t = 0; t < TMX; ++t) { const int k = sub_group_broadcast(stok[r0 + min(t, nr - 1)], 0);
        ap[t] = act + (size_t)k * (KK / 2), s[t] = fa[k] * TQ_CB8_SCALE; }
    xf_t g = 0, u = 0;
    uint8 qg = 0, qu = 0, ng_ = 0, nu_ = 0;
    uint sg_ = 0, su_ = 0, tg_ = 0, tu_ = 0;
#define rows rg
    __global const uint *rg = (__global const uint*)(rec + xo0) + XG_R0(it, 2), *ru = (__global const uint*)(rec + xo1)
        + XG_R0(it, 2);
    XG_ASK(qg, sg_, 0) XG_ASK(ng_, tg_, 1)
#undef rows
#define rows ru
    XG_ASK(qu, su_, 0) XG_ASK(nu_, tu_, 1)
#undef rows
    __attribute__((opencl_unroll_hint(1))) for (int b = 0; b < NB; ++b) {
      const uint8 q0 = qg, q1 = qu;
      const uint s0 = sg_, s1 = su_;
      const int hi = b & 1;
      qg = ng_, qu = nu_;
      if (hi) sg_ = tg_, su_ = tu_;  // (block b + 1 begins a superblock: asked for with its words)
      if (b + 2 < NB) {
#define rows rg
        XG_ASK(ng_, tg_, b + 2)
#undef rows
#define rows ru
        XG_ASK(nu_, tu_, b + 2)
#undef rows
      }
      { const uint8 q = q0; XG_BLOCK(g, q, s0, hi) }
      { const uint8 q = q1; XG_BLOCK(u, q, s1, hi) }
    }
    const int col = XG_COL2(it) + XG_LANE2;
    _Pragma("unroll") for (int t = 0; t < TMX; ++t)
      if (t < nr) {
        const float x = ((const float*)&g)[t] * s[t];
        out[(size_t)(r0 + t) * ldh + col] = x / (1.0f + native_exp(-x)) * (((const float*)&u)[t] * s[t]);
      }
  }
}

#else
// y [slot][2560] floats: the down projection times the slots' weights. act [slot][640] int8 (xg_quant1), fa their
// scales, fb the weights
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_dn1(__global const ulong* xaddr, int xo0, __global const int* tiles, __global const ushort* act,
    __global const float* fa, __global const float* fb,
                     __global float* out, __global const uint* tst) {
  XG_TABLE
  for (int vi = get_group_id(0) + sg * ng; vi < tiles[0] * 80; vi += ng * nsg) {
    // (an item: 16 pairs of rows, the first ones, then the second)
    const int ti = vi / 80, it = vi % 80, xr = XG_XR(it, 4);
    const int e = tiles[1 + 3 * ti], r0 = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti];
    __global const uint* rows = (__global const uint*)((__global const uchar*)xaddr[e] + xo0) + XG_R0(it, 4);
    __global const ushort* ap[TMX];
    float s[TMX];
    _Pragma("unroll") for (int t = 0; t < TMX; ++t) { const int k = r0 + min(t, nr - 1); ap[t] = act + (size_t)k
        * (KK / 2), s[t] = fa[k] * fb[k] * TQ_CB8_SCALE; }
    xf_t f = 0;
    uint8 qc, qn, qm;
    uint sc_, sn_;
    XG_ASKQ(qc, 0) XG_ASKS(sc_, 0) XG_ASKQ(qn, 1) XG_ASKQ(qm, 2) XG_ASKS(sn_, 2)
    // (i: the first row's blocks 0 - 4, then the second's)
    __attribute__((opencl_unroll_hint(1))) for (int i = 0; i < 2 * NB; ++i) {
      const int b = i % NB, z = i / NB, pb = b < 4 ? 4 * z + b : 8 + z;
      const uint8 q = qc;
      const uint s0 = sc_;
      qc = qn, qn = qm;
      if (i + 3 < 2 * NB) { const int j = i + 3, bj = j % NB, zj = j / NB; XG_ASKQ(qm, (bj < 4 ? 4 * zj + bj : 8
          + zj)) }
      if (i + 1 < 2 * NB) {
        const int j = i + 1, bj = j % NB, zj = j / NB, pj = bj < 4 ? 4 * zj + bj : 8 + zj;
        if (pj / 2 != pb / 2) sc_ = sn_;
        if (i + 2 < 2 * NB) { const int l = i + 2, bl = l % NB, zl = l / NB, pl = bl < 4 ? 4 * zl + bl : 8 + zl;
            if (pl / 2 != pj / 2) XG_ASKS(sn_, pl) }
      }
      XG_BLOCK(f, q, s0, pb & 1)
      if (b == NB - 1) {
        const int col = 2 * (XG_COL4(it) + XG_LANE4) + z;
        _Pragma("unroll") for (int t = 0; t < TMX; ++t) if (t < nr) out[(size_t)(r0 + t) * NN + col] =
            ((const float*)&f)[t] * s[t];
        f = 0;
      }
    }
  }
}
#endif
#endif  // XG_ONE
#endif  // XG_MM or XG_ONE

#ifdef XG_AROUND
// ---- Around the products. The rotation of 128 values (docs/gyro-plan.md 5.3): signs, then a Hadamard transform, 1 /
// sqrt(128) in the scales
#define XG_RS 0.08838834764831845f
inline float8 xg_lanes(float8 v) {  // (the butterflies over the 16 lanes)
  const uint l = get_sub_group_local_id();
  _Pragma("unroll") for (uint h = 1; h < 16; h <<= 1) _Pragma("unroll") for (int j = 0; j < 8; ++j) {
    const float a = ((float*)&v)[j], o = intel_sub_group_shuffle_xor(a, h);
    ((float*)&v)[j] = l & h ? o - a : a + o;
  }
  return v;
}
inline float8 xg_regs(float8 v) {  // (and over the 8 registers)
  v = (float8)(v.s0 + v.s1, v.s0 - v.s1, v.s2 + v.s3, v.s2 - v.s3, v.s4 + v.s5, v.s4 - v.s5, v.s6 + v.s7, v.s6 - v.s7);
  v = (float8)(v.s0 + v.s2, v.s1 + v.s3, v.s0 - v.s2, v.s1 - v.s3, v.s4 + v.s6, v.s5 + v.s7, v.s4 - v.s6, v.s5 - v.s7);
  return (float8)(v.lo + v.hi, v.lo - v.hi);
}
inline float xg_max8(float8 v) { const float8 a = fabs(v); const float4 b = fmax(a.lo, a.hi); return fmax(fmax(b.x,
    b.y), fmax(b.z, b.w)); }

// The FFN input x [token][2560] floats (-DXG_XT: halves as hc_xm.cl hx_up leaves them, [token / 16][value / 16][16
// tokens][16]) rotated, int8 with one scale a token
// (fs). signs: a bit a value (set: -1). grid (80, T), local (80, 1)
#ifdef XG_XT
#define XG_XTYPE ushort
#else
#define XG_XTYPE float
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_rotq(__global const XG_XTYPE* x, __global uchar* a, __global float* fs, __global const uint* signs) {
  const int t = get_group_id(1), g = get_sub_group_id(), lane = get_sub_group_local_id();
  float8 v[4];
  float m = 0;
  _Pragma("unroll") for (int c = 0; c < 4; ++c) {
    const int at = g * 512 + c * 128;
    float8 r;
#ifdef XG_XT
    _Pragma("unroll") for (int j = 0; j < 8; ++j) ((float*)&r)[j] =
        convert_float(as_half(intel_sub_group_block_read_us(x + ((size_t)(t / 16) * 160 + at / 16 + j) * 256 + t % 16
        * 16)));
#else
    r = as_float8(intel_sub_group_block_read8((__global const uint*)x + (size_t)t * 2560 + at));
#endif
    const uint4 s = vload4(0, signs + at / 32);  // (register j: values 16 j + lane)
    _Pragma("unroll") for (int j = 0; j < 8; ++j) ((uint*)&r)[j] ^= ((((const uint*)&s)[j / 2] >> (16 * (j % 2)
        + lane)) & 1u) << 31;
    v[c] = xg_regs(xg_lanes(r));
    m = fmax(m, xg_max8(v[c]));
  }
  m = fmax(work_group_reduce_max(m), 1e-30f);
  const float r = 127.0f / m;
  if (get_local_id(0) == 0) fs[t] = m * (XG_RS / 127.0f);
  _Pragma("unroll") for (int c = 0; c < 4; ++c) intel_sub_group_block_write_uc8(a + (size_t)t * 2560 + g * 512 + c
      * 128, as_uchar8(convert_char8_rte(v[c] * r)));
}

// The slots' input rows, a tile (of up to 96 slots) after the other: out + r0 KI: [piece of 32 values][slot of the
// tile][32], and span [slot] {the tile's first slot, its slots}. A work-group makes eight slots, their pieces side by
// side in one message. grid (16, tiles there can be * 12), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_gather(__global const uchar* aq, __global const int* stok, __global const int* tiles,
    __global uchar* out, __global int2* span) {
  const int ti = get_global_id(1) / 12, i0 = get_global_id(1) % 12 * 8, lane = get_sub_group_local_id();
  if (ti >= tiles[0]) return;
  const int r0 = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti], n = min(8, nr - i0);
  if (n <= 0) return;
  out += (size_t)r0 * 2560;
  const int row = stok[r0 + i0 + min(lane, n - 1)];
  if (lane < n) span[r0 + i0 + lane] = (int2)(r0, nr);
  __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < 80; c += 8) {
    ushort8 v[8];
    _Pragma("unroll") for (int i = 0; i < 8; ++i) v[i] = intel_sub_group_block_read_us8((__global const ushort*)(aq
        + (size_t)sub_group_broadcast(row, i) * 2560) + c * 16);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) {
      __global ushort* o = (__global ushort*)(out + ((size_t)(c + j) * nr + i0) * 32);
      if (n == 8) {
        ushort8 w;
        _Pragma("unroll") for (int i = 0; i < 8; ++i) ((ushort*)&w)[i] = ((ushort*)&v[i])[j];
        intel_sub_group_block_write_us8(o, w);
      } else {
        _Pragma("unroll") for (int i = 0; i < 7; ++i) if (i < n) intel_sub_group_block_write_us(o + i * 16,
            ((ushort*)&v[i])[j]);
      }
    }
  }
}

// (-DXG_PL: turned records, whose groups are 16 rows, or pairs of rows, beside each other)
#ifdef XG_PL
#define XG_BIT (16 * (j % 2) + lane)
#else
#define XG_BIT (2 * lane + j % 2)
#endif
// The down projection's input: h [slot][640] halves as xg_mm -DXG_GU leaves them (group g of 16: the rows 32 (g / 2) +
// g % 2 + 2 i), rotated, int8 with one scale a slot (fs), laid out as xg_gather's. Lane i, register 2 k + b holds value
// 32 k + 2 i + b of a block: a transform's bits may come in any order. grid (16, slots), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_quant(__global const ushort* h, __global const int2* span, int slots, __global uchar* out,
    __global float* fs, __global const uint* signs) {
  const int s = get_global_id(1), lane = get_sub_group_local_id();
  if (s >= slots) return;
  float8 v[5];
  float m = 0;
  _Pragma("unroll") for (int c = 0; c < 5; ++c) {
    float8 r = convert_float8(as_half8(intel_sub_group_block_read_us8(h + (size_t)s * 640 + c * 128)));
    const uint4 sg = vload4(0, signs + c * 4);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) ((uint*)&r)[j] ^= ((((const uint*)&sg)[j / 2] >> XG_BIT) & 1u) << 31;
    v[c] = xg_regs(xg_lanes(r));
    m = fmax(m, xg_max8(v[c]));
  }
  m = fmax(sub_group_reduce_max(m), 1e-20f);
  const float r = 127.0f / m;
  if (lane == 0) fs[s] = m * (XG_RS / 127.0f);
  const int2 sp = span[s];
  out += (size_t)sp.x * 640 + (s - sp.x) * 32;
  _Pragma("unroll") for (int c = 0; c < 5; ++c)
    _Pragma("unroll") for (int k = 0; k < 4; ++k)
#ifdef XG_PL
      intel_sub_group_block_write_uc2(out + (size_t)(c * 4 + k) * sp.y * 32,
          as_uchar2(convert_char2_rte((float2)(((const float*)&v[c])[2 * k], ((const float*)&v[c])[2 * k + 1]) * r)));
#else
      intel_sub_group_block_write_us((__global ushort*)(out + (size_t)(c * 4 + k) * sp.y * 32),
                                     as_ushort(convert_char2_rte((float2)(((const float*)&v[c])[2 * k],
                                         ((const float*)&v[c])[2 * k + 1]) * r)));
#endif
}

// A small pass's down input: h [slot][ldh] floats in their own order, rotated, int8 [slot][640] with one scale a slot.
// grid (16, slots), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_quant1(__global const float* h, int ldh, __global uchar* out, __global float* fs,
    __global const uint* signs) {
  const int s = get_global_id(1), lane = get_sub_group_local_id();
  float8 v[5];
  float m = 0;
  _Pragma("unroll") for (int c = 0; c < 5; ++c) {
    float8 r = as_float8(intel_sub_group_block_read8((__global const uint*)h + (size_t)s * ldh + c * 128));
    const uint4 sg = vload4(0, signs + c * 4);
    _Pragma("unroll") for (int j = 0; j < 8; ++j) ((uint*)&r)[j] ^= ((((const uint*)&sg)[j / 2] >> (16 * (j % 2)
        + lane)) & 1u) << 31;
    v[c] = xg_regs(xg_lanes(r));
    m = fmax(m, xg_max8(v[c]));
  }
  m = fmax(sub_group_reduce_max(m), 1e-20f);
  const float r = 127.0f / m;
  if (lane == 0) fs[s] = m * (XG_RS / 127.0f);
  _Pragma("unroll") for (int c = 0; c < 5; ++c) intel_sub_group_block_write_uc8(out + (size_t)s * 640 + c * 128,
      as_uchar8(convert_char8_rte(v[c] * r)));
}

// A token's output: its 10 slots' halves (their routing weights already in them) and the gated shared expert's. y:
// xg_mm's [half b][slot][1280], group 4 g + c of 16: the pairs 64 g + c + 4 i, so lane i's 8 values of a block of 128
// are its columns 8 i .. 8 i + 7. out [token][2560] floats; -DXG_OT: halves in tiles of 16 tokens by 128 values, as
// hc_xm.cl reads them. grid (16 * 20, T), local (16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xg_combine(__global float* out, __global const float* sh, __global const float* sgate,
    __global const ushort* y, __global const int* inv, int slots) {
  const int g = get_group_id(0), t = get_global_id(1), lane = get_sub_group_local_id();
  float8 a = 0;  // (component 2 c + b)
  _Pragma("unroll") for (int k = 0; k < 10; ++k) {
    const int s = sub_group_broadcast(inv[(size_t)t * 10 + min(lane, 9)], k);
    _Pragma("unroll") for (int b = 0; b < 2; ++b) {
      const float4 v = convert_float4(as_half4(intel_sub_group_block_read_us4(y + ((size_t)b * slots + s) * 1280 + g
          * 64)));
      _Pragma("unroll") for (int c = 0; c < 4; ++c) ((float*)&a)[2 * c + b] += ((const float*)&v)[c];
    }
  }
#ifdef XG_PL  // (component 2 c + b: column 32 c + 2 lane + b)
  const float gt = sgate[t];
  _Pragma("unroll") for (int c = 0; c < 4; ++c) {
    const int at = g * 128 + c * 32 + lane * 2;
    const float2 r = fma(vload2(0, sh + (size_t)t * 2560 + at), gt, (float2)(((const float*)&a)[2 * c],
        ((const float*)&a)[2 * c + 1]));
#ifdef XG_OT
    intel_sub_group_block_write((__global uint*)((__global ushort*)out + ((size_t)(t / 16) * 20 + g) * 2048 + t % 16
        * 128 + c * 32), as_uint(convert_half2(r)));
#else
    vstore2(r, 0, out + (size_t)t * 2560 + at);
#endif
  }
  return;
#endif
  a = fma(vload8(0, sh + (size_t)t * 2560 + g * 128 + lane * 8), sgate[t], a);
#ifdef XG_OT
  vstore8(as_ushort8(convert_half8(a)), 0, (__global ushort*)out + ((size_t)(t / 16) * 20 + g) * 2048 + t % 16 * 128
      + lane * 8);
#else
  vstore8(a, 0, out + (size_t)t * 2560 + g * 128 + lane * 8);
#endif
}
#endif
