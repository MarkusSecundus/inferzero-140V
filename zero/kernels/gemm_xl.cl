// The rotated prompt products of Xe2-LPG with their operands passed through local memory (ARC_GEMM_XL,
// zero/gemm/strategies/h8_xt.h): gemm_xt.cl's sums and outputs bit for bit. There every thread fetches its 32 tokens'
// inputs for each block of 64 outputs, a gigabyte a launch from the L2 cache, and the matrix unit waits 40 % of the
// time (docs/qwen4-prefill-log.md). Here a work-group is a whole core, 32 threads of 256 registers: 8 tiles of 32
// tokens by 4 blocks of 64 outputs. It brings each window of 64 inputs' columns, 16 KB of the tokens' rows and 16 KB of
// the weights', from the cache once. Four windows fill the local memory, a ring: in step s window s is multiplied,
// window s + 2 stored (1 KB a thread) and window s + 4 asked for, at a tile's end the next tile's first two. The
// barrier is split, arrive after a step, wait after the next: a thread may be a step ahead of the others.
// wd [N / 16][K / 32][8 words][16 rows], aq [M / 32][K / 32][32 tokens][32]; C as gemm_xt's: floats [M][ldc] from
// column c_off, -DXT_HT: halves in tiles grid (512 a core), local 512
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
#define WIN 32768  // (a window's bytes: 8 tiles of 2 KB, then 16 groups of 16 rows, 1 KB each)

// (the sums, inputs and weights are defined once and changed in place by the inline code: to the compiler they are only
//  read)
#define XL_DEF(v) __asm__ volatile("{\n.decl DV v_type=G type=d num_elts=128 alias=<%0,0>\n" \
  "mov (M1_NM, 32) DV(0,0)<1> 0x0:d\nmov (M1_NM, 32) DV(2,0)<1> 0x0:d\nmov (M1_NM, 32) DV(4,0)<1> 0x0:d\n" \
  "mov (M1_NM, 32) DV(6,0)<1> 0x0:d\n}\n" : "=rw"(v));
#define XL_G1(v, p) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" : "=rw"(v) : "rw"((ulong)(p)));
#define XL_G(v, p) __asm__ volatile("lsc_load.ugm (M1_NM, 1) %0:d64x64t flat[%1]:a64\n" :: "rw"(v), "rw"((ulong)(p)));
#define XL_L1(v, a) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1]:a32\n" : "=rw"(v) : "rw"((uint)(a)));
#define XL_L(v, a) __asm__ volatile("lsc_load.slm (M1_NM, 1) %0:d64x64t flat[%1]:a32\n" :: "rw"(v), "rw"((uint)(a)));
#define XL_S(v, a) __asm__ volatile("lsc_store.slm (M1_NM, 1) flat[%1]:a32 %0:d64x64t\n" :: "rw"(v), "rw"((uint)(a)));
// 16 tokens' inputs (8 registers) by 16 outputs
#define XL_MUL(c0, c1, a, w)                                                                                    \
  __asm__ volatile("{\n.decl AL v_type=G type=ud num_elts=64 alias=<%2,0>\n" \
                   ".decl AH v_type=G type=ud num_elts=64 alias=<%2,256>\n" \
          ".decl WU v_type=G type=ud num_elts=128 alias=<%3,0>\n"                                               \
          "dpas.s8.s8.8.8 (M1_NM, 16) %0.0 %0.0 WU.0 AL(0,0)\n"                                                 \
          "dpas.s8.s8.8.8 (M1_NM, 16) %1.0 %1.0 WU.0 AH(0,0)\n}\n"                                              \
          :: "rw"(c0), "rw"(c1), "rw"(a), "rw"(w));
#define XL_FLT(v, c)                                                                                            \
    __asm__ volatile("{\n.decl CV v_type=G type=d num_elts=128 alias=<%1,0>\n" \
                     ".decl FV v_type=G type=f num_elts=128 alias=<%0,0>\n" \
      "mov (M1_NM, 32) FV(0,0)<1> CV(0,0)<1;1,0>\nmov (M1_NM, 32) FV(2,0)<1> CV(2,0)<1;1,0>\n"                 \
      "mov (M1_NM, 32) FV(4,0)<1> CV(4,0)<1;1,0>\nmov (M1_NM, 32) FV(6,0)<1> CV(6,0)<1;1,0>\n}\n" : "=rw"(v) : "rw"(c));
#define XL_EACH(M, x) M(p, 0, x) M(q, 1, x) M(r, 2, x) M(s, 3, x)
#define XL_SUMS(c, k, x) int8 c##0, c##1, c##2, c##3; XL_DEF(c##0) XL_DEF(c##1) XL_DEF(c##2) XL_DEF(c##3)
#define XL_W1(c, k, x) XL_L1(w##c, wl + (k) * 1024)
#define XL_W(c, k, x) XL_L(w##c, x + (k) * 1024)
#define XL_STEP(c, k, x) XL_MUL(c##0, c##1, a0, w##c) XL_MUL(c##2, c##3, a1, w##c)

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemm_xl(__global const uint* wd, __global const uint* wh, __global const uchar* aq,
    __global const float* asc,
                      __global float* C, int M, int N, int K, int ldc, int c_off, int rgroup) {
  __local uchar sl[4 * WIN] __attribute__((aligned(64)));
  const uint sb = (uint)(ulong)sl;
  const int NB = N / 256, rows = (M + 255) / 256, ng = get_num_groups(0), th = get_sub_group_id(), y = th / 4, x =
      th % 4, S = K / 64;
  // ---- a thread's part of a window: 512 bytes of its tokens' tile, 512 of a group of 16 rows
  const uint la = y * 2048 + x * 512, lw = 16384 + th / 2 * 1024 + th % 2 * 512;
  // (which tokens and outputs: rgroup tiles of tokens together, output block by output block)
#define XL_AT(w, cb, m0) { const int grp = (w) / (rgroup * NB), rem = (w) % (rgroup * NB), rin = min(rgroup, rows \
    - grp * rgroup); cb = rem / rin, m0 = ((grp * rgroup + rem % rin) * 8 + y) * 32; }
#define XL_PTR(cb, m0) ga = aq + (size_t)(m0 < M ? m0 : 0) * K + x * 512, gw = (__global const uchar*)wd + (size_t)(cb \
    * 16 + th / 2) * K * 16 + th % 2 * 512;
#define XL_ASK(X, i, s) X(fa##i, ga + (size_t)(s) * 2048) X(fw##i, gw + (size_t)(s) * 1024)
#define XL_KEEP(i, s) { const uint b_ = sb + ((s) & 3) * WIN; XL_S(fa##i, b_ + la) XL_S(fw##i, b_ + lw) }
  ushort16 fa0, fa1, fw0, fw1, a0, a1;
  int8 wp, wq, wr, ws;
  __global const uchar *ga, *gw;
  int w = get_group_id(0), cb, m0;
  if (w >= NB * rows) return;
  XL_AT(w, cb, m0)
  XL_PTR(cb, m0)
  XL_ASK(XL_G1, 0, 0) XL_ASK(XL_G1, 1, 1)
  uint al = sb + y * 2048, wl = sb + 16384 + x * 4 * 1024;
  XL_L1(a0, al) XL_L1(a1, al + 512) XL_EACH(XL_W1, 0)
  for (; w < NB * rows; w += ng) {
  const int g0 = (cb * 4 + x) * 4, t0 = m0, nw = w + ng;
  const bool on = m0 < M;  // (a tile past the last token: its thread only fetches)
  XL_KEEP(0, 0) XL_KEEP(1, 1)
  XL_ASK(XL_G, 0, 2) XL_ASK(XL_G, 1, 3)
  XL_EACH(XL_SUMS, 0)
  barrier(CLK_LOCAL_MEM_FENCE);
#define XL_HALF(i, s)                                                                                           \
    al = sb + ((s) & 3) * WIN + y * 2048, wl = sb + ((s) & 3) * WIN + 16384 + x * 4 * 1024;                       \
    if (on) { XL_L(a0, al) XL_L(a1, al + 512) XL_EACH(XL_W, wl) }                                                 \
    if ((s) + 2 < S) {                                                                                          \
      XL_KEEP(i, (s) + 2)                                                                                       \
      if ((s) + 4 == S && nw < NB * rows) { XL_AT(nw, cb, m0) XL_PTR(cb, m0) }                                    \
      const int n_ = (s) + 4 < S ? (s) + 4 : (s) + 4 - S;                                                         \
      XL_ASK(XL_G, i, n_)                                                                                       \
    }                                                                                                           \
    if (on) {                                                                                                   \
      XL_EACH(XL_STEP, 0)                                                                                       \
      XL_L(a0, al + 1024) XL_L(a1, al + 1536) XL_EACH(XL_W, wl + 512)                                             \
      XL_EACH(XL_STEP, 0)                                                                                       \
    }                                                                                                           \
    if ((s) > 0) intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);                                            \
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
  __attribute__((opencl_unroll_hint(1))) for (int s = 0; s < S; s += 2) {
    XL_HALF(0, s)
    XL_HALF(1, s + 1)
  }
  if (on) {
  const int m0 = t0;
  float av[2];
  av[0] = as_float(intel_sub_group_block_read((__global const uint*)(asc + m0))), av[1] =
      as_float(intel_sub_group_block_read((__global const uint*)(asc + m0 + 16)));
#define XL_DC(c, k, x) const float d##c = as_float(intel_sub_group_block_read(wh + (size_t)(g0 + k) * 16));
  XL_EACH(XL_DC, 0)
#ifdef XT_HT
  // (ldc: tiles from a token tile to the next, c_off: from 128 outputs to the next)
#define XL_F(c, k, t) float8 f##c; XL_FLT(f##c, c##t)
#define XL_H(c) as_ushort(convert_half(e * d##c * ((float*)&f##c)[i]))
#define XL_OUT8(t)                                                                                              \
  {                                                                                                             \
    XL_EACH(XL_F, t)                                                                                            \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) {                                                             \
      const float e = sub_group_broadcast(av[t / 2], (t & 1) * 8 + i);                                          \
      intel_sub_group_block_write_us4(op + (size_t)(t / 2) * ldc * 2048 + ((t & 1) * 8 + i) * 128, (ushort4)(XL_H(p), \
          XL_H(q), XL_H(r), XL_H(s))); \
    }                                                                                                           \
  }
  __global ushort* op = (__global ushort*)C + ((size_t)(m0 / 16) * ldc + (size_t)(g0 / 8) * c_off) * 2048 + (g0 % 8)
      * 16;
  XL_OUT8(0) XL_OUT8(1) XL_OUT8(2) XL_OUT8(3)
#else
#define XL_OUT8(c, k, t)                                                                                        \
  {                                                                                                             \
    float8 v;                                                                                                   \
    XL_FLT(v, c##t)                                                                                             \
    _Pragma("unroll") for (int i = 0; i < 8; ++i)                                                               \
      intel_sub_group_block_write((__global uint*)C + (size_t)(m0 + 8 * t + i) * ldc + c_off + (g0 + k) * 16,   \
                                  as_uint(sub_group_broadcast(av[t / 2], (t & 1) * 8 + i) * d##c * ((float*)&v)[i])); \
  }
#define XL_OUT(c, k, x) XL_OUT8(c, k, 0) XL_OUT8(c, k, 1) XL_OUT8(c, k, 2) XL_OUT8(c, k, 3)
  XL_EACH(XL_OUT, 0)
#endif
  }
  intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);  // (everybody is done with this tile's last windows)
  }
}
