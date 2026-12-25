// Neutrino-2's experts (the compressed Inkling 2 Mini, docs/neutrino2.md): trellis-coded matrices, stored rotated. One
// layer's experts, zero/engine_neutrino.h nt_moe: nt_rot (the FFN input turned and quantized), nt_mv (gate / up), nt_act
// (the activation, its output turned and quantized), nt_mv (down), nt_out1 / nt_sum (the experts' weighted sum).
// Built after ink_conv.h.cl (nt_out1's convolution). nt_mv has a build of its own, -DNT_MV: its five rates are most of
// the compile time.
//
// The sums pass between the kernels as integers, a row of N (2,304) a slot (a token's use of an expert). nt_mv adds to them
// with atomics, so they must be zero before it; nt_act and nt_out1 leave zeros behind.
// A slot's rows: gate 0 .. F - 1, up F .. 2 F - 1; then down's 0 .. E - 1.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define NT_BOOK (1.0f / 36.0f)  // (the codebook's int8 values are 36 times the weight before its row's scale)

#ifdef NT_MV
// ---- An expert matrix times up to TM int8 vectors. The code: tiles of 576 weights, 144 steps of `rate` (4..8) bits, 4
// weights a step; a step's state is the 16 bits of the stream that end with its own; scrambled, it picks one of 1,024
// codebook entries (4 int8), a turn of the four values and their signs. The stream is read as 16-bit words, 9 * rate a
// tile, the words of 32 consecutive rows side by side: 16 steps take `rate` whole words, so every shift is a constant,
// and a lane is a row. 32 lanes: the scramble's 16-bit arithmetic then does 32 rows an instruction.
// An item is 48 steps of 32 rows of one expert tile (its up to TM slots). The work-groups stay for the whole launch,
// stage the codebook once (each entry's four turns: 16 KB of local memory) and take the items in turn. Integer sums, so
// the same whatever the order. The other forms tried: bench/neutrino_bench.cl.
#define CHUNK 16   // steps
#define CHUNKS 9   // a tile's
#define ITEM_CH 3  // an item's
#define TILE_B 576
#ifndef TM
#define TM 1
#endif
typedef __local const uchar* lptr;

inline ushort nt_scramble(ushort m) {
  m ^= m >> 8;
  m = (ushort)(m * (ushort)0x88B5);
  m ^= m >> 7;
  m = (ushort)(m * (ushort)0xDB2D);
  m ^= m >> 9;
  return m;
}
// The codebook entry c turned by r, at word 4 c + r: bits 0-9 and 14-15 of m side by side after a turn by 4
inline uint nt_entry(ushort m, lptr kt) {
  return *(__local const uint*)(kt + (ushort)(rotate(m, (ushort)4) & (ushort)0x3FFC));
}
// 0xFF in each byte whose value is negated: bits 10-13
inline uint nt_mask(ushort m) { return ((((uint)(ushort)(m >> 10) & 15u) * 0x00204081u) & 0x01010101u) * 255u; }

// Step s's state from the chunk's words, h[0] the word before the chunk
#define NT_STATE(h, s, R)                                                                              \
  ((((s) + 1) * (R)) % 16 == 0 ? (h)[((s) + 1) * (R) / 16]                                             \
                               : (ushort)(((h)[((s) + 1) * (R) / 16] << ((((s) + 1) * (R)) % 16)) |    \
                                          ((h)[((s) + 1) * (R) / 16 + 1] >> (16 - (((s) + 1) * (R)) % 16))))

// A chunk's R words into h[1 .. R]
inline void nt_load(__global const ushort* p, const int R, ushort* h) {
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
}

// 16 steps: sum[t] - neg[t] += the products with vector t's activations (ap[t], the tile's)
inline __attribute__((always_inline)) void nt_chunk(const ushort* h, const int R, int c, __global const uchar* const* ap,
                                                    lptr kt, int* sum, int* neg) {
  uint a[TM];  // (lane s holds step s's four activations; lanes 16-31 the next chunk's, not used)
#pragma unroll
  for (int t = 0; t < TM; ++t) a[t] = intel_sub_group_block_read((__global const uint*)(ap[t] + (size_t)c * CHUNK * 4));
#pragma unroll
  for (int s = 0; s < CHUNK; ++s) {
    const ushort m = nt_scramble(NT_STATE(h, s, R));
    const uint k = nt_mask(m), w = nt_entry(m, kt) ^ k;  // (~x = -x - 1: the 1s through the mask, whose bytes are -1)
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const uint as = sub_group_broadcast(a[t], s);
      sum[t] += dot_4x8packed_ss_int(w, as);
      neg[t] += dot_4x8packed_ss_int(k, as);
    }
  }
}
// Chunks c0 .. c0 + 2 of the tile of rate R at p; the word before the tile's first is its last (the stream is a circle)
#define NT_ITEM(R)                                                                                                    \
  inline void nt_item##R(__global const ushort* p, __global const uchar* const* ap, lptr kt, int c0, int* sum, int* neg) { \
    ushort h[10];                                                                                                     \
    h[0] = intel_sub_group_block_read_us(p + (size_t)((c0 ? c0 : CHUNKS) * R - 1) * 32);                              \
    for (int c = c0; c < c0 + ITEM_CH; ++c) {                                                                         \
      nt_load(p + (size_t)c * R * 32, R, h);                                                                          \
      nt_chunk(h, R, c, ap, kt, sum, neg);                                                                            \
      h[0] = h[R];                                                                                                    \
    }                                                                                                                 \
  }
NT_ITEM(4)
NT_ITEM(5)
NT_ITEM(6)
NT_ITEM(7)
NT_ITEM(8)

// data: the layer's experts; tab: per expert its first 16-bit word / 32 and its rate; book: the codebook; tiles: moe.cl's
// list (the count, then expert, first slot, slots); stok: slot -> token; act: int8 rows of tpr * 576, a token's (by_slot
// 0: gate / up) or a slot's (1: down); sum: [slot][N] int; sexp: slot -> expert, written here. N rows, tpr tiles a row.
// grid (groups * 1024), local (1024)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void nt_mv(__global const ushort* data, __global const int2* tab, __global const uint* book,
                    __global const int* tiles, __global const int* stok, __global const uchar* act, int by_slot,
                    __global int* sum_out, __global int* sexp, int N, int tpr) {
  __local uint kt[4096];
  for (int i = get_local_id(0); i < 4096; i += get_local_size(0)) {
    const uint e = book[i >> 2], s = 8 * (i & 3);
    kt[i] = (e >> s) | (e << ((32 - s) & 31));
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const int nsg = get_num_sub_groups(), ng = get_num_groups(0), tp = tpr * (CHUNKS / ITEM_CH), per = N / 32 * tp;
  const int end = tiles[0] * per, step = ng * nsg, lane = get_sub_group_local_id();
  // (the last, partial turn falls on every group, so on every Xe-core)
  for (int vi = get_sub_group_id() * ng + get_group_id(0); vi < end; vi += step) {
    const int ti = vi / per, q = vi % per, b = q / tp, k = q % tp / (CHUNKS / ITEM_CH), c0 = q % (CHUNKS / ITEM_CH) * ITEM_CH;
    __global const int* tl = tiles + 1 + 3 * ti;
    const int e = tl[0], r0 = tl[1], nr = tl[2], R = tab[e].y;
    __global const ushort* p = data + ((size_t)tab[e].x + (size_t)(b * tpr + k) * CHUNKS * R) * 32;
    __global const uchar* ap[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      const int slot = r0 + min(t, nr - 1);
      ap[t] = act + ((size_t)(by_slot ? slot : stok[slot]) * tpr + k) * TILE_B;
      if (q == 0 && lane == 0) sexp[slot] = e;
    }
    int sum[TM], neg[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) sum[t] = neg[t] = 0;
    switch (R) {
      case 4: nt_item4(p, ap, (lptr)kt, c0, sum, neg); break;
      case 5: nt_item5(p, ap, (lptr)kt, c0, sum, neg); break;
      case 6: nt_item6(p, ap, (lptr)kt, c0, sum, neg); break;
      case 7: nt_item7(p, ap, (lptr)kt, c0, sum, neg); break;
      default: nt_item8(p, ap, (lptr)kt, c0, sum, neg); break;
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
      if (t >= nr) break;  // (uniform)
      atomic_fetch_add_explicit((volatile __global atomic_int*)sum_out + (size_t)(r0 + t) * N + b * 32 + lane,
                                sum[t] - neg[t], memory_order_relaxed);
    }
  }
}

#else
// ---- The rotation of an input vector: R^T x, R = diag(sign) (Q^T kron H): the signs, a Hadamard transform of each of the
// NQ blocks of NH values, then the blocks mixed by the small orthogonal matrix Q (src/neutrino.h Rotation::apply). A
// work-group of NQ sub-groups turns one vector; sub-group j holds block j, its value 16 i + lane in v[i].
// rot: the signs, a bit a column (set: -1), then Q row by row as floats.
#ifndef NH
#define NH 256
#endif
#define NQ 9
#define NV (NH / 16)

inline void nt_turn(float* v, __global const uint* rot, __local float* t) {
  const int j = get_sub_group_id();
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (int i = 0; i < NV; ++i)
    if ((rot[(j * NH + i * 16) >> 5] >> (((i * 16) & 31) + l)) & 1u) v[i] = -v[i];
#pragma unroll
  for (uint h = 1; h < 16; h <<= 1)
#pragma unroll
    for (int i = 0; i < NV; ++i) {
      const float o = intel_sub_group_shuffle_xor(v[i], h);
      v[i] = (l & h) ? o - v[i] : v[i] + o;
    }
#pragma unroll
  for (int h = 1; h < NV; h <<= 1)
#pragma unroll
    for (int i = 0; i < NV; ++i)
      if ((i & h) == 0) {
        const float a = v[i], c = v[i + h];
        v[i] = a + c, v[i + h] = a - c;
      }
#pragma unroll
  for (int i = 0; i < NV; ++i) intel_sub_group_block_write((__local uint*)(t + j * NH + i * 16), as_uint(v[i]));
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const float* Q = (__global const float*)(rot + NQ * NH / 32) + j * NQ;
#pragma unroll
  for (int i = 0; i < NV; ++i) v[i] = 0.0f;
#pragma unroll
  for (int k = 0; k < NQ; ++k) {
    const float c = Q[k];
#pragma unroll
    for (int i = 0; i < NV; ++i) v[i] += c * as_float(intel_sub_group_block_read((__local const uint*)(t + k * NH + i * 16)));
  }
}
// The turned vector as int8 with one scale (which takes the transform's 1 / sqrt(NH) in)
inline void nt_quant(const float* v, __global char* aq, __global float* asc, __local float* m) {
  const int j = get_sub_group_id();
  float a = 0.0f;
#pragma unroll
  for (int i = 0; i < NV; ++i) a = fmax(a, fabs(v[i]));
  a = sub_group_reduce_max(a);
  if (get_sub_group_local_id() == 0) m[j] = a;
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (int k = 0; k < NQ; ++k) a = fmax(a, m[k]);
  const float inv = a > 0.0f ? 127.0f / a : 0.0f;
#pragma unroll
  for (int i = 0; i < NV; ++i)
    intel_sub_group_block_write_uc((__global uchar*)aq + j * NH + i * 16, as_uchar(convert_char_sat_rte(v[i] * inv)));
  if (get_local_id(0) == 0) asc[0] = a / 127.0f / sqrt((float)NH);
}

// The FFN input's rows x [T][NQ NH], turned and quantized. grid (NQ * 16, T), local (NQ * 16, 1)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_rot(__global const float* x, __global const uint* rot, __global char* aq, __global float* asc) {
  __local float t[NQ * NH], m[NQ];
  const int r = get_group_id(1), j = get_sub_group_id();
  __global const uint* p = (__global const uint*)(x + ((size_t)r * NQ + j) * NH);
  float v[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) v[i] = as_float(intel_sub_group_block_read(p + i * 16));
  nt_turn(v, rot, t);
  nt_quant(v, aq + (size_t)r * NQ * NH, asc + r, m);
}

#ifdef SITU_B
// (Inkling's activation, as decode_moe.cl situ_act)
inline float nt_situ(float g, float u) {
  const float a = SITU_B * tanh(g / SITU_B) * (1.0f / (1.0f + exp(-g)));
  return a * (SITU_LB > 0.0f ? SITU_LB * tanh(u / SITU_LB) : u);
}
// Each slot's activation from its gate / up sums, turned and quantized for the down projection. scale: f16 [expert][2 F];
// asc: the tokens' activation scales (nt_rot's); esc: the experts' gate-up scales; hq [slot][F], hsc [slot]. The sums are
// zero afterwards. grid (NQ * 16, slots), local (NQ * 16, 1); F = NQ * NH
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void nt_act(__global int* sum, __global const int* sexp, __global const int* stok, __global const ushort* scale,
                     __global const float* asc, __global const float* esc, __global const uint* rot, __global char* hq,
                     __global float* hsc) {
  __local float t[NQ * NH], m[NQ];
  const int s = get_group_id(1), j = get_sub_group_id(), F = NQ * NH, e = sexp[s];
  const float f = asc[stok[s]] * esc[e] * NT_BOOK;
  __global uint* gp = (__global uint*)sum + (size_t)s * 2 * F + j * NH;
  __global const ushort* sp = scale + (size_t)e * 2 * F + j * NH;
  float v[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const float g = convert_float(as_int(intel_sub_group_block_read(gp + i * 16))) *
                    convert_float(as_half(intel_sub_group_block_read_us(sp + i * 16))) * f;
    const float u = convert_float(as_int(intel_sub_group_block_read(gp + F + i * 16))) *
                    convert_float(as_half(intel_sub_group_block_read_us(sp + F + i * 16))) * f;
    v[i] = nt_situ(g, u);
  }
#pragma unroll
  for (int i = 0; i < NV; ++i) intel_sub_group_block_write(gp + i * 16, 0u), intel_sub_group_block_write(gp + F + i * 16, 0u);
  nt_turn(v, rot, t);
  nt_quant(v, hq + (size_t)s * F, hsc + s, m);
}
#endif

// ---- The experts' outputs, each times its token's weight (swt, the expert's down scale in it), summed.
#ifdef NU
// One token (slot k its k-th expert): then the FFN's convolution and the residual, as ops_inkling.cl ink_moe_out. The sums
// are zero afterwards. grid (C rounded up)
__kernel void nt_out1(__global int* sum, __global const int* sexp, __global const float* swt, __global const float* hsc,
                      __global const ushort* scale, __global float* mo, __global const float* w, __global float* state,
                      __global float* cur, int C, int NC, float cs) {
  const int c = get_global_id(0);
  if (c >= C) return;
  float v = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    v += convert_float(sum[(size_t)k * C + c]) * vload_half((size_t)sexp[k] * C + c, (__global const half*)scale) *
         (swt[k] * hsc[k] * NT_BOOK);
    sum[(size_t)k * C + c] = 0;
  }
  mo[c] = v;
  cur[c] += ink_conv1_c(v, w, w, 0, 1, state, c, C, NC, cs);
}
// Several tokens: the sum alone, mo [T][C]; inv: (token, k) -> slot (moe.cl moe_scatter). clear: zeros left behind.
// grid (C rounded up, T)
__kernel void nt_sum(__global int* sum, __global const int* sexp, __global const float* swt, __global const float* hsc,
                     __global const ushort* scale, __global const int* inv, __global float* mo, int C, int clear) {
  const int c = get_global_id(0), t = get_global_id(1);
  if (c >= C) return;
  float v = 0.0f;
#pragma unroll
  for (int k = 0; k < NU; ++k) {
    const int s = inv[t * NU + k];
    v += convert_float(sum[(size_t)s * C + c]) * vload_half((size_t)sexp[s] * C + c, (__global const half*)scale) *
         (swt[s] * hsc[s] * NT_BOOK);
    if (clear) sum[(size_t)s * C + c] = 0;
  }
  mo[(size_t)t * C + c] = v;
}
#endif
#endif
