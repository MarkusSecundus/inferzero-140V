// The H8 prompt products on Xe2's matrix units with a tile's inputs side by side in memory (ARC_GEMM_XT,
// zero/gemm/strategies/h8_xt.h): gemm_xw.cl's sums bit for bit from the same rotated weights. There 32 tokens' rows lie
// K bytes apart, a memory page each and more: on a laptop whose memory had become fragmented the products with
// 4,096-byte rows took 3 to 4 times as long (docs/qwen4-xe2lpg-log.md). Here the inputs are [M / 32][K / 32][32
// tokens][32] (h8.cl h8r_act -DXT_OUT), a tile in one piece, and the registers are placed by hand as in neutrino_x.cl
// nt_pgemm: inputs and weights asked for as soon as the products have read the ones before. A sub-group makes 32 tokens
// by 16 NC outputs (NC 4, 2 or 1), 256 registers. C: floats [M][ldc] from column c_off (accumulate 1: added), or
// -DXT_HT: halves in tiles of 16 tokens by 128 outputs, [16][128] at (t / 16) ts + (n / 128) gs tiles.
// grid (16 NB' rows', WGY), local (16 WGX, WGY): as gemm_xw.cl's
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef NC
#define NC 4
#endif
// (the sums, inputs and weights are defined once and changed in place by the inline code: to the compiler they are only
//  read)
#define XT_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define XT_LD1(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" : "=rw"(v) \
    : "rw"((ulong)(p)));
#define XT_LD(v, p, o) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1+" o "]:a64\n" :: "rw"(v), \
    "rw"((ulong)(p)));
// 16 tokens' inputs (8 registers) by 16 outputs
#define XT_MUL(c0, c1, a, w)                                                                                    \
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
                   ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n"                                               \
          "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n"                                              \
          :: "rw"(c0), "rw"(c1), "rw"(a), "rw"(w));
#define XT_FLT(v, c)                                                                                            \
    __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
                     ".decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
      "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                 \
      "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#if NC == 4
#define XT_EACH(M, x, y) M(p, 0, x, y) M(q, 1, x, y) M(r, 2, x, y) M(s, 3, x, y)
#elif NC == 2
#define XT_EACH(M, x, y) M(p, 0, x, y) M(q, 1, x, y)
#else
#define XT_EACH(M, x, y) M(p, 0, x, y)
#endif
#define XT_VARS(c, k, x, y) int8 c##0, c##1, c##2, c##3, w##c; XT_DEF(c##0) XT_DEF(c##1) XT_DEF(c##2) XT_DEF(c##3) \
  __global const uchar* v##c = (__global const uchar*)wd + (size_t)(g0 + k) * K * 16; XT_LD1(w##c, v##c, "0x0")
#define XT_STEP(c, k, A, o) XT_MUL(c##0, c##1, A##0, w##c) XT_MUL(c##2, c##3, A##1, w##c) XT_LD(w##c, v##c, o)
#define XT_NEXT(c, k, x, y) v##c += wn;
#ifdef XT_ROT
// A product's input rotated straight from halves (rot.cl in front): x [t / 16][KR / 16][16 tokens][16] (hc_xm.cl's
// block input), out and asc as h8.cl h8r_act -DXT_OUT makes them, without the int8 rows between. grid (16 * KR / HB,
// T), local (16 * KR / HB, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xt_rot(__global const ushort* x, __global uchar* out, __global float* asc) {
  const int t = get_group_id(1), bk = get_sub_group_id();
  float v[ROT_NV];  // (value 16 j + lane of the block)
  __global const ushort* p = x + ((size_t)(t / 16) * (KR / 16) + bk * (HB / 16)) * 256 + t % 16 * 16;
  _Pragma("unroll") for (int j = 0; j < ROT_NV; ++j) v[j] = convert_float(as_half(intel_sub_group_block_read_us(p + j
      * 256)));
  rot_block(v);
  const float m = work_group_reduce_max(rot_amax(v)), iv = m > 0.0f ? 127.0f / m : 0.0f;
  if (get_local_id(0) == 0) asc[t] = rot_scale(m);
  __global uchar* to = out + ((size_t)(t / 32) * (KR / 32) + bk * (HB / 32)) * 1024 + t % 32 * 32;
  _Pragma("unroll") for (int j = 0; j < ROT_NV; j += 2)
    intel_sub_group_block_write_uc2(to + j / 2 * 1024, as_uchar2(convert_char2_rte((float2)(v[j], v[j + 1]) * iv)));
}
#else
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_xt(__global const uint* wd, __global const uint* wh, __global const uchar* aq,
    __global const float* asc,
                      __global float* C, int M, int N, int K, int ldc, int c_off, int rgroup) {
  // (which tokens and outputs: rgroup work-groups of tokens together, output block by output block)
  const int wgx = get_local_size(0) / 16, sx = get_local_id(0) / 16, NB = N / (16 * NC * wgx), rows = M / (32
      * (int)get_local_size(1));
  const int w = get_group_id(0), grp = w / (rgroup * NB), rem = w % (rgroup * NB), rin = min(rgroup, rows - grp
      * rgroup);
  const int cb = rem / rin, row = grp * rgroup + rem % rin;
  const int m0 = (row * (int)get_local_size(1) + (int)get_local_id(1)) * 32, g0 = (cb * wgx + sx) * NC;
  __global const uchar* ap = aq + (size_t)m0 * K;
  XT_EACH(XT_VARS, 0, 0)
  ushort16 a0, a1, b0, b1;  // (the 32 tokens' inputs of a piece and of the next)
  XT_LD1(a0, ap, "0x0") XT_LD1(a1, ap, "0x200") XT_LD1(b0, ap, "0x400") XT_LD1(b1, ap, "0x600")
  __attribute__((opencl_unroll_hint(1))) for (int h = 0; h < K / 64; ++h) {
    // (the last step asks for its own place again: a load past the end of a buffer with nothing mapped after it resets
    //  the GPU)
    const int more = h + 1 < K / 64, wn = more ? 1024 : 0;
    ap += more ? 2048 : 0;
    XT_EACH(XT_STEP, a, "0x200")
    XT_LD(a0, ap, "0x0") XT_LD(a1, ap, "0x200")
    XT_EACH(XT_NEXT, 0, 0)
    XT_EACH(XT_STEP, b, "0x0")
    XT_LD(b0, ap, "0x400") XT_LD(b1, ap, "0x600")
  }
  float av[2];
  av[0] = as_float(intel_sub_group_block_read((__global const uint*)(asc + m0))), av[1] =
      as_float(intel_sub_group_block_read((__global const uint*)(asc + m0 + 16)));
#define XT_DC(c, k, x, y) const float d##c = as_float(intel_sub_group_block_read(wh + (size_t)(g0 + k) * 16));
  XT_EACH(XT_DC, 0, 0)
#ifdef XT_HT
  // (ldc: tiles from a token tile to the next, c_off: from 128 outputs to the next)
#define XT_OUT8(t)                                                                                              \
  {                                                                                                             \
    XT_EACH(XT_F, t, 0)                                                                                         \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                                             \
      const float s = sub_group_broadcast(av[t / 2], (t & 1) * 8 + i);                                          \
      XT_ROW                                                                                                    \
      XT_WR(op + (size_t)(t / 2) * ldc * 2048 + ((t & 1) * 8 + i) * 128, o);                                    \
    }                                                                                                           \
  }
#define XT_F(c, k, t, y) float8 f##c; XT_FLT(f##c, c##t)
#define XT_H(c) as_ushort(convert_half(s * d##c * ((float*)&f##c)[i]))
#if NC == 4
#define XT_ROW const ushort4 o = (ushort4)(XT_H(p), XT_H(q), XT_H(r), XT_H(s));
#define XT_WR intel_sub_group_block_write_us4
#elif NC == 2
#define XT_ROW const ushort2 o = (ushort2)(XT_H(p), XT_H(q));
#define XT_WR intel_sub_group_block_write_us2
#else
#define XT_ROW const ushort o = XT_H(p);
#define XT_WR intel_sub_group_block_write_us
#endif
  __global ushort* op = (__global ushort*)C + ((size_t)(m0 / 16) * ldc + (size_t)(g0 / 8) * c_off) * 2048 + (g0 % 8)
      * 16;
  XT_OUT8(0) XT_OUT8(1) XT_OUT8(2) XT_OUT8(3)
#else
#define XT_OUT8(c, k, t)                                                                                        \
  {                                                                                                             \
    float8 v;                                                                                                   \
    XT_FLT(v, c##t)                                                                                             \
    _Pragma("unroll") for (int i = 0; i < 8; ++i)                                                               \
      intel_sub_group_block_write((__global uint*)C + (size_t)(m0 + 8 * t + i) * ldc + c_off + (g0 + k) * 16,   \
                                  as_uint(sub_group_broadcast(av[t / 2], (t & 1) * 8 + i) * d##c * ((float*)&v)[i])); \
  }
#define XT_OUT(c, k, x, y) XT_OUT8(c, k, 0) XT_OUT8(c, k, 1) XT_OUT8(c, k, 2) XT_OUT8(c, k, 3)
  XT_EACH(XT_OUT, 0, 0)
#endif
}
#endif  // XT_ROT
