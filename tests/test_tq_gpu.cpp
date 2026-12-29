// Gyro's trellis experts on the GPU (docs/gyro-plan.md P1), checked against the CPU:
//   - the decoder (zero/kernels/decode.cl tq_words through vblock and decode32, -DTQ_TEST's tq_test_decode) on random
//     blocks of every trellis type in their GPU raw form (src/quants.h tq_raw_matrix, the down rows' pairs included),
//     addressed as the MoE kernels address them: words and scales bit for bit src/quants.h tq_words_ref;
//   - the rotation kernels (zero/kernels/moe.cl tq_rot_quant, moe_quant -DTQ_ROT): int8 values and scales bit for bit
//     a CPU mirror of their arithmetic (src/tq_rotation.h's butterflies, unnormalized);
//   - the expert kernels on synthetic Gyro-like experts (TQK6 gate / up of 640 rows, TQK7 down rows of 640 values):
//     moe_gateup_q and moe_down_q for one token (the down rows' last block over the lanes, DN_PACK) and for 16-slot
//     tiles, and moe_rg (gate, up with the fused SwiGLU, down), against a double-precision computation from the
//     int8 codebook (float sums in another order: compared within 2e-5 of the sum of the terms' sizes).
// usage: test_tq_gpu [kernel_folder]   (default zero/kernels; run from the repository's folder)
#include "../src/clrt.h"
#include "../src/quants.h"
#include "../src/tq_rotation.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int fails = 0;
#define CHECK(c, ...)                     \
  do {                                    \
    if (!(c)) {                           \
      ++fails;                            \
      printf("FAIL line %d: ", __LINE__); \
      printf(__VA_ARGS__);                \
      printf("\n");                       \
    }                                     \
  } while (0)

static std::mt19937 rng(20261118);
static size_t block_bytes(uint32_t t) {
  int blk = 0, bytes = 0;
  ggml_block_info(t, blk, bytes);
  return (size_t)bytes;
}
// rows x K values of a trellis type as GGUF rows: random streams, scales from `dscale` (0: any finite f16)
static std::vector<uint8_t> random_rows(uint32_t type, int rows, int K, float dscale) {
  const size_t bb = block_bytes(type), n = (size_t)rows * (K / 128);
  std::vector<uint8_t> v(n * bb);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<float> u(0.5f, 1.5f);
  for (size_t b = 0; b < n; ++b) {
    uint8_t* p = v.data() + b * bb;
    uint16_t d;
    if (dscale > 0) {
      d = f32_to_fp16(dscale * u(rng) * (byte(rng) & 1 ? -1.0f : 1.0f));
    } else {
      do d = (uint16_t)(byte(rng) | byte(rng) << 8);
      while (((d >> 10) & 0x1F) == 0x1F);
    }
    p[0] = (uint8_t)d;
    p[1] = (uint8_t)(d >> 8);
    for (size_t i = 2; i < bb; ++i) p[i] = (uint8_t)byte(rng);
  }
  return v;
}

struct Gpu {
  ClRt cl;
  std::string dec_src, moe_src;
  cl_mem tabs = nullptr;
  std::string base = "-cl-std=CL3.0 -cl-mad-enable -DNO_SG8";
  // a buffer with the data and 64 KB of slack after it (the kernels' block reads run past a record's end)
  template <typename T> cl_mem buf(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T) + 65536, 0);
    if (!v.empty()) memcpy(b.data(), v.data(), v.size() * sizeof(T));
    return cl.buffer(CL_MEM_READ_WRITE, b.size(), b.data());
  }
  cl_mem zeros(size_t bytes) {
    std::vector<uint8_t> z(bytes + 65536, 0);
    return cl.buffer(CL_MEM_READ_WRITE, z.size(), z.data());
  }
  template <typename T> std::vector<T> get(cl_mem m, size_t n) {
    std::vector<T> v(n);
    CL_CHECK(clEnqueueReadBuffer(cl.queue, m, CL_TRUE, 0, n * sizeof(T), v.data(), 0, nullptr, nullptr));
    return v;
  }
  void run(cl_kernel k, int dims, const size_t* g, const size_t* l) {
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, dims, nullptr, g, l, 0, nullptr, nullptr));
    CL_CHECK(clFinish(cl.queue));
  }
};

// ---------------------------------------------------------------- the decoder, bit for bit
static void check_decode(Gpu& g, uint32_t type, int rows, int K) {
  const std::vector<uint8_t> gg = random_rows(type, rows, K, 0.0f);
  std::vector<uint8_t> raw(tq_raw_bytes(type, rows, K));
  tq_raw_matrix(type, gg.data(), rows, K, raw.data());
  {  // (the regrouping undone gives the GGUF's bytes back)
    std::vector<uint8_t> back(gg.size());
    tq_unraw_matrix(type, raw.data(), rows, K, back.data());
    CHECK(back == gg, "%s K %d: tq_unraw_matrix does not undo tq_raw_matrix", ggml_type_name(type), K);
  }
  std::string opts = g.base + " -DQT=" + std::to_string(type) + " -DTQ_TEST -DMOE_Q -DTM=1 -DGROWS=1";
  if (K % 256) opts += " -DFV=" + std::to_string(K);
  cl_program pr = g.cl.build(g.dec_src, opts);
  cl_kernel k = g.cl.kernel(pr, "tq_test_decode");
  const int nb32 = K / 32, n = rows * nb32;
  cl_mem braw = g.buf(raw), bw = g.zeros((size_t)n * 16 * 4), bd = g.zeros((size_t)n * 2 * 4);
  int N = rows, KK = K;
  set_args(k, 0, braw, N, KK, g.tabs, bw, bd);
  size_t gws = 256 * 8, lws = 256;
  g.run(k, 1, &gws, &lws);
  const std::vector<uint32_t> w = g.get<uint32_t>(bw, (size_t)n * 16);
  const std::vector<float> d = g.get<float>(bd, (size_t)n * 2);
  int bad = 0;
  for (int i = 0; i < n && bad < 4; ++i) {
    const int r = i / nb32, b = i % nb32;
    const uint8_t* blk = gg.data() + ((size_t)r * (K / 128) + b / 4) * block_bytes(type);
    uint32_t want[8];
    const float wd = tq_words_ref(type, blk, b % 4, want);
    for (int path = 0; path < 2; ++path) {
      bool same = d[(size_t)i * 2 + path] == wd || (std::isnan(wd) && std::isnan(d[(size_t)i * 2 + path]));
      for (int q = 0; q < 8; ++q) same = same && w[(size_t)i * 16 + 8 * path + q] == want[q];
      if (!same) {
        ++bad;
        CHECK(false, "%s K %d row %d block %d (%s): words %08x.. want %08x.., scale %g want %g", ggml_type_name(type),
            K, r, b,
              path ? "decode32" : "vblock", w[(size_t)i * 16 + 8 * path], want[0], d[(size_t)i * 2 + path], wd);
      }
    }
  }
  printf("decode %-5s K %4d x %3d rows: %s\n", ggml_type_name(type), K, rows, bad ? "DIFFER" : "bit for bit");
  clReleaseMemObject(braw); clReleaseMemObject(bw); clReleaseMemObject(bd);
  clReleaseKernel(k); clReleaseProgram(pr);
}

// ---------------------------------------------------------------- the rotation kernels
// (OpenCL's single-precision division is not correctly rounded unless asked for, so the kernels' 127 / amax and
//  amax / 127 may differ from the CPU's in the last bit: an int8 value may round one step the other way and a scale may
//  differ by an ulp or two, as the engine's quant_store16 does against src/quants.h quantize_act_cpu. The rotation
//  itself, adds and subtractions in the same order, is exact: compared within those limits, the differences counted)
struct QuantDiff {
  int q1 = 0, qbig = 0, s = 0, sbig = 0;  // (values one step off, more; scales off, past 2 ulps)
  void val(int a, int b) { q1 += std::abs(a - b) == 1; qbig += std::abs(a - b) > 1; }
  void scale(float a, float b) {
    s += a != b;
    sbig += std::fabs(a - b) > 2.5e-7f * std::fabs(b);
  }
  bool ok(int n) const { return qbig == 0 && sbig == 0 && q1 <= n / 200; }
};
static void fwht_unnorm(float* x, int b) {  // (src/tq_rotation.h tq_fwht's butterflies, no 1 / sqrt(b))
  for (int len = 1; len < b; len <<= 1)
    for (int i = 0; i < b; i += len << 1)
      for (int j = i; j < i + len; ++j) {
        const float a = x[j], c = x[j + len];
        x[j] = a + c;
        x[j + len] = a - c;
      }
}
// a row of `width` values (zeros past it, up to K) rotated per 128 and quantized per 32 as the kernels do
static void rot_quant_ref(const float* x, int K, int width, const std::vector<int8_t>& s, int8_t* q, float* sc) {
  std::vector<float> v(K, 0.0f);
  for (int c = 0; c < width; ++c) v[c] = s[c] < 0 ? -x[c] : x[c];
  for (int b = 0; b < K; b += 128) fwht_unnorm(v.data() + b, 128);
  for (int b = 0; b < K; b += 32) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(v[b + i]));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int i = 0; i < 32; ++i) q[b + i] = (int8_t)(int)std::nearbyint(v[b + i] * inv);
    sc[b / 32] = amax / 127.0f * 0.08838834764831845f;
  }
}
static std::vector<uint32_t> sign_bits(const std::vector<int8_t>& s) {
  std::vector<uint32_t> b((s.size() + 31) / 32, 0);
  for (size_t i = 0; i < s.size(); ++i)
    if (s[i] < 0) b[i / 32] |= 1u << (i % 32);
  return b;
}
static std::vector<int8_t> random_signs(int n) {
  std::vector<int8_t> s(n);
  for (auto& x : s) x = (rng() & 1) ? -1 : 1;
  return s;
}
static void check_rotation(Gpu& g) {
  const std::string mopts = g.base + " -DNE=4 -DNU=2 -DTM=16";
  std::normal_distribution<float> nd(0.0f, 1.0f);
  {  // tq_rot_quant: K = 2560, 5 rows of a chunk of M = 8
    const int K = 2560, T = 5, M = 8;
    std::vector<float> x((size_t)T * K);
    for (auto& v : x) v = nd(rng) * 3.0f;
    const std::vector<int8_t> s = random_signs(K);
    cl_program pr = g.cl.build(g.moe_src, mopts + " -DTQ_RQ");
    cl_kernel k = g.cl.kernel(pr, "tq_rot_quant");
    cl_mem bx = g.buf(x), bq = g.zeros((size_t)M * K), bs = g.zeros((size_t)(K / 32) * M * 4), bsg =
        g.buf(sign_bits(s));
    int KK = K, MM = M;
    set_args(k, 0, bx, KK, MM, bq, bs, bsg);
    size_t gws[2] = {(size_t)16 * K / 256, (size_t)T}, lws[2] = {16, 1};
    g.run(k, 2, gws, lws);
    const std::vector<int8_t> q = g.get<int8_t>(bq, (size_t)M * K);
    const std::vector<float> sc = g.get<float>(bs, (size_t)(K / 32) * M);
    QuantDiff df;
    for (int t = 0; t < T; ++t) {
      std::vector<int8_t> rq(K);
      std::vector<float> rs(K / 32);
      rot_quant_ref(&x[(size_t)t * K], K, K, s, rq.data(), rs.data());
      for (int c = 0; c < K; ++c) df.val(q[(size_t)t * K + c], rq[c]);
      for (int b = 0; b < K / 32; ++b) df.scale(sc[(size_t)b * M + t], rs[b]);
    }
    CHECK(df.ok(T * K), "tq_rot_quant: %d values one step off, %d more, %d scales past 2 ulps", df.q1, df.qbig,
        df.sbig);
    printf("tq_rot_quant K %d x %d rows: %s (%d of %d values one step off, %d of %d scales in the last bits)\n", K, T,
           df.ok(T * K) ? "OK" : "FAIL", df.q1, T * K, df.s, T * K / 32);
    // (the dequantized rotated row is the normalized rotation of x, within int8's rounding)
    std::vector<float> xr(x.begin(), x.begin() + K);
    tq_rotate(xr.data(), K, 128, s.data());
    double e = 0, m = 0;
    for (int c = 0; c < K; ++c) {
      e = std::fmax(e, std::fabs(q[c] * sc[(size_t)(c / 32) * M] - xr[c]));
      m = std::fmax(m, std::fabs(xr[c]));
    }
    CHECK(e <= m / 127.0 * 0.51, "tq_rot_quant: the values are %.3g off the rotation (largest %.3g)", e, m);
    clReleaseMemObject(bx); clReleaseMemObject(bq); clReleaseMemObject(bs); clReleaseMemObject(bsg);
    clReleaseKernel(k); clReleaseProgram(pr);
  }
  {  // moe_quant -DTQ_ROT: rows of F = 768 holding FV = 640 values (Flash Next's h), 6 slots, the residual pass too
    const int F = 768, FV = 640, S = 6;
    std::vector<float> h((size_t)S * F);
    for (auto& v : h) v = nd(rng);
    const std::vector<int8_t> s = random_signs(FV);
    cl_program pr = g.cl.build(g.moe_src, mopts + " -DFV=640 -DTQ_ROT");
    cl_kernel k = g.cl.kernel(pr, "moe_quant");
    cl_mem bh = g.buf(h), bq = g.zeros((size_t)S * F), bs = g.zeros((size_t)(F / 32) * S * 4), bsg =
        g.buf(sign_bits(s));
    int FF = F, SS = S;
    set_args(k, 0, bh, FF, SS, bq, bs, bsg);
    size_t gws[2] = {(size_t)16 * F / 256, (size_t)S}, lws[2] = {16, 1};
    g.run(k, 2, gws, lws);
    const std::vector<int8_t> q = g.get<int8_t>(bq, (size_t)S * F);
    const std::vector<float> sc = g.get<float>(bs, (size_t)(F / 32) * S);
    QuantDiff df;
    int pad = 0;  // (columns past FV must stay exact zeros, scale 0)
    for (int r = 0; r < S; ++r) {
      std::vector<int8_t> rq(F);
      std::vector<float> rs(F / 32);
      rot_quant_ref(&h[(size_t)r * F], F, FV, s, rq.data(), rs.data());
      for (int c = 0; c < F; ++c) df.val(q[(size_t)r * F + c], rq[c]), pad += c >= FV && q[(size_t)r * F + c] != 0;
      for (int b = 0; b < F / 32; ++b) df.scale(sc[(size_t)b * S + r], rs[b]), pad += b >= FV / 32 && sc[(size_t)b * S
          + r] != 0;
    }
    CHECK(df.ok(S * FV) && pad == 0,
        "moe_quant -DTQ_ROT: %d values one step off, %d more, %d scales past 2 ulps, %d padding",
          df.q1, df.qbig, df.sbig, pad);
    printf("moe_quant -DTQ_ROT F %d (%d values) x %d slots: %s (%d of %d values one step off, %d scales in the last "
           "bits)\n",
           F, FV, S, df.ok(S * FV) && pad == 0 ? "OK" : "FAIL", df.q1, S * FV, df.s);
    clReleaseMemObject(bh); clReleaseMemObject(bq); clReleaseMemObject(bs); clReleaseMemObject(bsg);
    clReleaseKernel(k); clReleaseProgram(pr);
  }
}

// ---------------------------------------------------------------- the expert kernels on synthetic experts
// the dot of row n of an expert matrix (GGUF rows) with an int8 activation row of per-32 scales, from the int8
// codebook:
// (sum, sum of the terms' sizes)
static void ref_dot(uint32_t type, const uint8_t* rows, int n, int K, int kv, const int8_t* a, const float* asc32,
                    double* sum, double* mag) {
  const size_t bb = block_bytes(type);
  *sum = *mag = 0;
  for (int b32 = 0; b32 < kv / 32; ++b32) {
    const uint8_t* blk = rows + ((size_t)n * (K / 128) + b32 / 4) * bb;
    uint32_t w[8];
    const double d = tq_words_ref(type, blk, b32 % 4, w);
    long dot = 0;
    for (int k = 0; k < 8; ++k)
      for (int q = 0; q < 4; ++q) dot += (long)(int8_t)(w[k] >> (8 * q)) * a[32 * b32 + 4 * k + q];
    const double t = asc32[b32] * d * (double)dot;
    *sum += t;
    *mag += std::fabs(t);
  }
}
static double silu(double x) { return x / (1.0 + std::exp(-x)); }

static void check_experts(Gpu& g) {
  const int NE = 3, E = 512, F = 640, Fp = 768, M = 8;  // (gate / up: F rows of E values; down: E rows of F values)
  const uint32_t tg = GGML_TQK6, td = GGML_TQK7;
  std::vector<std::vector<uint8_t>> gate(NE), upm(NE), down(NE);
  std::vector<uint8_t> rg, ru, rd;
  for (int e = 0; e < NE; ++e) {
    gate[e] = random_rows(tg, F, E, 0.02f);
    upm[e] = random_rows(tg, F, E, 0.02f);
    down[e] = random_rows(td, E, F, 0.02f);
    for (auto* m : {&gate[e], &upm[e]}) {
      std::vector<uint8_t> r(tq_raw_bytes(tg, F, E));
      tq_raw_matrix(tg, m->data(), F, E, r.data());
      (m == &gate[e] ? rg : ru).insert((m == &gate[e] ? rg : ru).end(), r.begin(), r.end());
    }
    std::vector<uint8_t> r(tq_raw_bytes(td, E, F));
    tq_raw_matrix(td, down[e].data(), E, F, r.data());
    rd.insert(rd.end(), r.begin(), r.end());
  }
  std::uniform_int_distribution<int> i8(-127, 127);
  std::uniform_real_distribution<float> us(0.002f, 0.01f);
  // the FFN input: int8 [M][E], scales [E/32][M] (as the rotation kernel writes them)
  std::vector<int8_t> aq((size_t)M * E);
  std::vector<float> asc((size_t)(E / 32) * M);
  for (auto& v : aq) v = (int8_t)i8(rng);
  for (auto& v : asc) v = us(rng);
  // the down input: int8 [S][Fp], zeros past FV with scale 0 (as moe_quant writes them)
  const int S = 6;
  std::vector<int8_t> hq((size_t)S * Fp, 0);
  std::vector<float> hsc((size_t)(Fp / 32) * S, 0.0f), swt(S);
  for (int r = 0; r < S; ++r) {
    for (int c = 0; c < F; ++c) hq[(size_t)r * Fp + c] = (int8_t)i8(rng);
    for (int b = 0; b < F / 32; ++b) hsc[(size_t)b * S + r] = us(rng);
    swt[r] = 0.05f + 0.1f * (float)r;
  }
  cl_mem brg = g.buf(rg), bru = g.buf(ru), brd = g.buf(rd), baq = g.buf(aq), basc = g.buf(asc), bhq = g.buf(hq),
         bhsc = g.buf(hsc), bswt = g.buf(swt);
  auto col = [&](const std::vector<float>& sc, int ld, int t, int nb) {  // (a row's per-32 scales from [nb][ld])
    std::vector<float> v(nb);
    for (int b = 0; b < nb; ++b) v[b] = sc[(size_t)b * ld + t];
    return v;
  };
  auto check_h = [&](const char* what, const std::vector<float>& h, int e, const std::vector<int>& toks, int ldh) {
    double worst = 0;
    for (size_t m = 0; m < toks.size(); ++m) {
      const std::vector<float> s = col(asc, M, toks[m], E / 32);
      for (int n = 0; n < F; ++n) {
        double gs, gm, uu, um;
        ref_dot(tg, gate[e].data(), n, E, E, &aq[(size_t)toks[m] * E], s.data(), &gs, &gm);
        ref_dot(tg, upm[e].data(), n, E, E, &aq[(size_t)toks[m] * E], s.data(), &uu, &um);
        const double want = silu(gs) * uu, tol = 2e-5 * (gm * std::fabs(uu) + std::fabs(silu(gs)) * um) + 1e-12;
        worst = std::fmax(worst, std::fabs(h[m * ldh + n] - want) / tol);
      }
    }
    CHECK(worst <= 1.0, "%s: an output %.2f x the tolerance off", what, worst);
    printf("%-34s %s (worst %.3f of the tolerance)\n", what, worst <= 1.0 ? "OK" : "FAIL", worst);
  };
  auto check_y = [&](const char* what, const std::vector<float>& y, int e, const std::vector<int>& slots) {
    double worst = 0;
    for (size_t m = 0; m < slots.size(); ++m) {
      const int r = slots[m];
      const std::vector<float> s = col(hsc, S, r, Fp / 32);
      for (int n = 0; n < E; ++n) {
        double ys, ym;
        ref_dot(td, down[e].data(), n, F, F, &hq[(size_t)r * Fp], s.data(), &ys, &ym);
        const double want = swt[r] * ys, tol = 2e-5 * swt[r] * ym + 1e-12;
        worst = std::fmax(worst, std::fabs(y[(size_t)r * E + n] - want) / tol);
      }
    }
    CHECK(worst <= 1.0, "%s: an output %.2f x the tolerance off", what, worst);
    printf("%-34s %s (worst %.3f of the tolerance)\n", what, worst <= 1.0 ? "OK" : "FAIL", worst);
  };
  const std::string hld = " -DHLD=" + std::to_string(Fp);
  // one token (TM 1): expert 1, token 3
  {
    cl_program pr = g.cl.build(g.dec_src, g.base + " -DMOE_Q -DQT=145 -DGROWS=1 -DTM=1" + hld);
    cl_kernel k = g.cl.kernel(pr, "moe_gateup_q");
    const std::vector<int> tiles = {1, 1, 0, 1}, stok = {3};
    cl_mem bt = g.buf(tiles), bs = g.buf(stok), bh = g.zeros((size_t)1 * Fp * 4);
    int FF = F, K = E, MM = M;
    set_args(k, 0, brg, bru, FF, K, g.tabs, baq, basc, MM, bt, bs, bh);
    size_t gws[2] = {((size_t)F * 16 + 255) / 256 * 256, 1}, lws[2] = {256, 1};
    g.run(k, 2, gws, lws);
    check_h("moe_gateup_q one token", g.get<float>(bh, Fp), 1, {3}, Fp);
    clReleaseMemObject(bt); clReleaseMemObject(bs); clReleaseMemObject(bh); clReleaseKernel(k); clReleaseProgram(pr);
  }
  {  // a 16-slot tile: expert 2, 5 tokens
    cl_program pr = g.cl.build(g.dec_src, g.base + " -DMOE_Q -DQT=145 -DGROWS=1 -DTM=16" + hld);
    cl_kernel k = g.cl.kernel(pr, "moe_gateup_q");
    const std::vector<int> toks = {0, 2, 4, 5, 7};
    const std::vector<int> tiles = {1, 2, 0, 5};
    cl_mem bt = g.buf(tiles), bs = g.buf(toks), bh = g.zeros((size_t)5 * Fp * 4);
    int FF = F, K = E, MM = M;
    set_args(k, 0, brg, bru, FF, K, g.tabs, baq, basc, MM, bt, bs, bh);
    size_t gws[2] = {((size_t)F * 16 + 255) / 256 * 256, 1}, lws[2] = {256, 1};
    g.run(k, 2, gws, lws);
    check_h("moe_gateup_q tile of 5 slots", g.get<float>(bh, (size_t)5 * Fp), 2, toks, Fp);
    clReleaseMemObject(bt); clReleaseMemObject(bs); clReleaseMemObject(bh); clReleaseKernel(k); clReleaseProgram(pr);
  }
  // down, one token: slot 4, expert 0; GROWS 4 (the last block of 4 rows over the 16 lanes) and GROWS 1
  for (int grows : {4, 1}) {
    cl_program pr = g.cl.build(g.dec_src, g.base + " -DMOE_Q -DQT=146 -DTM=1 -DFV=640 -DGROWS="
        + std::to_string(grows));
    cl_kernel k = g.cl.kernel(pr, "moe_down_q");
    const std::vector<int> tiles = {1, 0, 4, 1};
    cl_mem bt = g.buf(tiles), by = g.zeros((size_t)S * E * 4);
    int NN = E, K = Fp, SS = S;
    set_args(k, 0, brd, NN, K, g.tabs, bhq, bhsc, SS, bt, bswt, by);
    size_t gws[2] = {((size_t)(E + grows - 1) / grows * 16 + 255) / 256 * 256, 1}, lws[2] = {256, 1};
    g.run(k, 2, gws, lws);
    check_y(grows == 4 ? "moe_down_q one token (GROWS 4)" : "moe_down_q one token (GROWS 1)", g.get<float>(by, (size_t)S
        * E), 0,
            {4});
    clReleaseMemObject(bt); clReleaseMemObject(by); clReleaseKernel(k); clReleaseProgram(pr);
  }
  {  // down, a 16-slot tile: expert 1, slots 1..5
    cl_program pr = g.cl.build(g.dec_src, g.base + " -DMOE_Q -DQT=146 -DTM=16 -DFV=640 -DGROWS=1");
    cl_kernel k = g.cl.kernel(pr, "moe_down_q");
    const std::vector<int> tiles = {1, 1, 1, 5};
    cl_mem bt = g.buf(tiles), by = g.zeros((size_t)S * E * 4);
    int NN = E, K = Fp, SS = S;
    set_args(k, 0, brd, NN, K, g.tabs, bhq, bhsc, SS, bt, bswt, by);
    size_t gws[2] = {((size_t)E * 16 + 255) / 256 * 256, 1}, lws[2] = {256, 1};
    g.run(k, 2, gws, lws);
    check_y("moe_down_q tile of 5 slots", g.get<float>(by, (size_t)S * E), 1, {1, 2, 3, 4, 5});
    clReleaseMemObject(bt); clReleaseMemObject(by); clReleaseKernel(k); clReleaseProgram(pr);
  }
  // moe_rg (prompt chunks): one tile of expert 1 (tstart: e0 none, e1 tile 0, e2 none)
  const std::vector<int> rg_tiles = {1, 1, 0, 5}, tstart = {0, 0, 1, 1};
  cl_mem brt = g.buf(rg_tiles), bts = g.buf(tstart);
  {  // gate, then up with the fused SwiGLU (accumulate 2), rows mapped to tokens (use_map) as the engine's gate / up
    const std::vector<int> toks = {1, 3, 4, 6, 7};
    cl_mem bmap = g.buf(toks), bc = g.zeros((size_t)5 * Fp * 4);
    cl_program pr = g.cl.build(g.dec_src, g.base + " -cl-intel-256-GRF-per-thread -DMOE_RG -DQT=145");
    cl_kernel k = g.cl.kernel(pr, "moe_rg");
    for (int i = 0; i < 2; ++i) {
      int N = F, K = E, MM = M, ldc = Fp, acc = i ? 2 : 0, ne = NE, um = 1, usc = 0, kv = E;
      set_args(k, 0, i ? bru : brg, N, K, g.tabs, baq, basc, bc, MM, ldc, acc, brt, bts, ne, bmap, um, bswt, usc, kv);
      size_t gws[2] = {(size_t)F, 1}, lws[2] = {16, 1};
      g.run(k, 2, gws, lws);
    }
    check_h("moe_rg gate + up (SwiGLU)", g.get<float>(bc, (size_t)5 * Fp), 1, toks, Fp);
    clReleaseMemObject(bmap); clReleaseMemObject(bc); clReleaseKernel(k); clReleaseProgram(pr);
  }
  {  // down: the down rows' pairs (-DFV), routing weights (use_scale), slots 0..4
    cl_mem by = g.zeros((size_t)S * E * 4), bnomap = g.buf(std::vector<int>{0});
    cl_program pr = g.cl.build(g.dec_src, g.base + " -cl-intel-256-GRF-per-thread -DMOE_RG -DQT=146 -DFV=640");
    cl_kernel k = g.cl.kernel(pr, "moe_rg");
    int N = E, K = Fp, SS = S, ldc = E, acc = 0, ne = NE, um = 0, usc = 1, kv = F;
    set_args(k, 0, brd, N, K, g.tabs, bhq, bhsc, by, SS, ldc, acc, brt, bts, ne, bnomap, um, bswt, usc, kv);
    size_t gws[2] = {(size_t)E, 1}, lws[2] = {16, 1};
    g.run(k, 2, gws, lws);
    check_y("moe_rg down (row pairs)", g.get<float>(by, (size_t)S * E), 1, {0, 1, 2, 3, 4});
    clReleaseMemObject(by); clReleaseMemObject(bnomap); clReleaseKernel(k); clReleaseProgram(pr);
  }
  for (cl_mem m : {brg, bru, brd, baq, basc, bhq, bhsc, bswt, brt, bts}) clReleaseMemObject(m);
}

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "zero/kernels";
  Gpu g;
  if (!g.cl.init()) {
    printf("test_tq_gpu: no OpenCL GPU\n");
    return 1;
  }
  g.dec_src = read_file(dir + "/decode.cl") + "\n" + read_file(dir + "/decode_moe.cl");
  g.moe_src = read_file(dir + "/moe.cl");
  const std::vector<uint32_t> tabs = build_iq_tables();
  g.tabs = g.buf(tabs);
  for (uint32_t t : {GGML_TQK6, GGML_TQK7, GGML_TQ2_T, GGML_TQK4, GGML_TQK5, GGML_TQP5, GGML_TQP6, GGML_TQP7}) {
    check_decode(g, t, 32, 2560);  // (gate / up rows: whole superblocks)
    check_decode(g, t, 32, 640);   // (down rows: pairs sharing their last superblock)
  }
  check_rotation(g);
  check_experts(g);
  if (fails) {
    printf("test_tq_gpu: %d check(s) failed\n", fails);
    return 1;
  }
  printf("test_tq_gpu: all passed\n");
  return 0;
}
