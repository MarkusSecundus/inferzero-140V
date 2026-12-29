// Gyro's trellis types on the CPU (docs/gyro-plan.md, P0), checked against:
//   - the Gyro specification 1.1: its worked examples (section 10), the bit-level definition of the states (section 3)
//     and the trellis relation between steps (3.4);
//   - agention-gyro's reference decoder (commit 587a526): FNV-1a fingerprints of its output on the same pseudo-random
//     blocks, every type, written by a driver built against its sources (tq_dequantize_row, tq_hadamard_rotate);
//   - the codebook's SHA-256 (section 4), and the int8 copy's error;
//   - the rotation: the specification's example, the dense matrix, the reference's fingerprints, round trip, dot
//     products;
//   - the prism.hadamard.* keys read and refused as section 8.3 says, and agention.trellis.state_bits (small GGUF files
//     written to %TEMP% and deleted).
//   bin\test_tq.exe [model.gguf]   (with a Gyro file: its keys read and rows of blk.0's experts decoded)
#include "../src/pbkdf2.h"
#include "../src/quants.h"
#include "../src/tq_rotation.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>

static int fails = 0;
#define CHECK(c, ...)                                     \
  do {                                                    \
    if (!(c)) {                                           \
      ++fails;                                            \
      printf("FAIL line %d: ", __LINE__);                 \
      printf(__VA_ARGS__);                                \
      printf("\n");                                       \
    }                                                     \
  } while (0)

// the reference driver's generator and hash (splitmix64, FNV-1a 64)
static uint64_t rng;
static uint64_t next64() {
  uint64_t z = (rng += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 0x100000001B3ull;
  }
  return h;
}
static const uint32_t kTypes[8] = {GGML_TQ2_T, GGML_TQK6, GGML_TQK7, GGML_TQP5, GGML_TQP6, GGML_TQP7, GGML_TQK5,
    GGML_TQK4};
static size_t block_bytes(uint32_t t) {
  int blk = 0, bytes = 0;
  ggml_block_info(t, blk, bytes);
  return (size_t)bytes;
}
// nblk pseudo-random blocks: a finite f16 scale of any sign (subnormals too), then random stream bytes
static std::vector<uint8_t> random_blocks(uint32_t type, int nblk, uint64_t seed) {
  const size_t bb = block_bytes(type);
  std::vector<uint8_t> v(bb * nblk);
  rng = seed;
  for (int b = 0; b < nblk; ++b) {
    uint8_t* p = v.data() + (size_t)b * bb;
    uint16_t d;
    do d = (uint16_t)next64();
    while (((d >> 10) & 0x1F) == 0x1F);
    p[0] = (uint8_t)d;
    p[1] = (uint8_t)(d >> 8);
    for (size_t i = 2; i < bb; ++i) p[i] = (uint8_t)next64();
  }
  return v;
}

// ---------------------------------------------------------------- the specification's worked examples (section 10)
struct ExRow {
  int t;
  uint32_t state;
  int i0, i1;  // (i1 -1: the pair trellis uses point 0 only)
  float w[4];
};
// (generated from SPEC.md section 10 by a script, not typed)
static const uint8_t kTqk4Bytes[] = {0x00, 0x3c, 0x07, 0x18, 0x29, 0x3a, 0x4b, 0x5c, 0x6d, 0x7e, 0x8f, 0xa0, 0xb1, 0xc2,
    0xd3, 0xe4, 0xf5, 0x06};
static const ExRow kTqk4Rows[] = {
    {0, 0x8070, 450, 335, {0.986816f, 0.455322f, -0.211914f, 0.653809f}},
    {1, 0x0706, 461, 44, {-0.363281f, -0.655762f, 1.682617f, 0.349121f}},
    {2, 0x706f, 1786, 716, {-1.328125f, -1.093750f, 1.550781f, 0.284668f}},
    {3, 0x06f5, 1471, 1127, {-0.833008f, -0.468506f, -0.644531f, 3.388672f}},
    {4, 0x6f5e, 305, 155, {-0.148438f, -1.610352f, -0.192505f, 1.069336f}},
    {5, 0xf5e4, 544, 401, {0.129639f, 0.837402f, 2.464844f, -1.177734f}},
    {6, 0x5e4d, 1962, 1958, {-0.071106f, 0.053070f, 0.496826f, 0.335449f}},
    {7, 0xe4d3, 154, 156, {1.415039f, -1.458008f, 2.027344f, -2.001953f}},
    {8, 0x4d3c, 1572, 1712, {-0.819824f, -0.303955f, 0.279785f, 0.704590f}},
    {9, 0xd3c2, 1811, 1958, {-0.999023f, -1.158203f, 0.496826f, 0.335449f}},
    {10, 0x3c2b, 1182, 1467, {1.833984f, 1.565430f, 3.314453f, 1.412109f}},
    {11, 0xc2b1, 1421, 1713, {-0.385742f, -2.082031f, -0.431641f, -0.634277f}},
    {12, 0x2b1a, 792, 1221, {-1.070312f, -0.020416f, -1.464844f, -0.658203f}},
    {13, 0xb1a0, 1031, 1467, {-0.682129f, -1.320312f, 3.314453f, 1.412109f}},
    {14, 0x1a08, 1184, 1521, {-0.704102f, 1.626953f, 0.290527f, -1.017578f}},
    {15, 0xa08f, 641, 1222, {0.681152f, -0.107117f, 2.207031f, 0.443115f}},
    {16, 0x08f7, 794, 1276, {-0.064697f, -0.915039f, -0.574707f, -0.947754f}},
    {17, 0x8f7e, 251, 977, {-1.401367f, -0.163696f, -3.265625f, -0.301270f}},
    {18, 0xf7e6, 1915, 551, {-0.219971f, -0.269775f, -0.038788f, -1.349609f}},
    {19, 0x7e6d, 1372, 251, {1.355469f, 1.356445f, -1.401367f, -0.163696f}},
    {20, 0xe6d5, 1525, 305, {0.908691f, 0.213745f, -0.148438f, -1.610352f}},
    {21, 0x6d5c, 982, 6, {0.138916f, 0.248901f, -0.645996f, 1.152344f}},
    {22, 0xd5c4, 1135, 60, {-0.567383f, 0.310791f, 0.065613f, -1.361328f}},
    {23, 0x5c4b, 591, 1808, {0.915527f, -1.282227f, -1.073242f, 0.343506f}},
    {24, 0xc4b3, 744, 1862, {1.282227f, -0.937988f, 1.164062f, -0.139893f}},
    {25, 0x4b3a, 201, 1563, {0.275635f, 2.220703f, 0.523926f, 0.680176f}},
    {26, 0xb3a2, 354, 1617, {0.055969f, -0.081543f, 1.324219f, -0.149170f}},
    {27, 0x3a29, 1859, 1317, {-2.154297f, -0.731934f, 2.232422f, 0.005775f}},
    {28, 0xa291, 2012, 1371, {1.078125f, -2.488281f, 0.814941f, -0.323730f}},
    {29, 0x2918, 1469, 1072, {0.457275f, 0.086792f, 0.069519f, -0.147217f}},
    {30, 0x9180, 1622, 1126, {-1.035156f, -0.640625f, 1.830078f, 0.432617f}},
    {31, 0x1807, 1079, 826, {1.384766f, 2.029297f, 0.327148f, -1.681641f}},
};
static const uint8_t kTq2tBytes[] = {0x00, 0x38, 0x0b, 0x30, 0x55, 0x7a, 0x9f, 0xc4, 0xe9, 0x0e, 0x33, 0x58,
                                     0x7d, 0xa2, 0xc7, 0xec, 0x11, 0x36, 0x5b, 0x80, 0xa5, 0xca, 0xef, 0x14,
                                     0x39, 0x5e, 0x83, 0xa8, 0xcd, 0xf2, 0x17, 0x3c, 0x61, 0x86};
static const ExRow kTq2tRows[] = {
    {0, 0x860b, 201, 1816, {0.137817f, 1.110352f, -0.016190f, 0.334961f}},
    {1, 0x0b30, 101, 91, {0.541016f, -0.452148f, -0.084961f, -0.065308f}},
    {2, 0x3055, 1913, 1829, {0.097473f, 0.123352f, -0.097412f, -0.225952f}},
    {30, 0x3c61, 1948, 678, {0.111755f, 1.028320f, 0.513184f, -0.323975f}},
    {31, 0x6186, 1713, 368, {-0.215820f, -0.317139f, 1.118164f, -0.260742f}},
};
static const uint8_t kTqp5Bytes[] = {0x00, 0xc0, 0x03, 0x68, 0xcd, 0x32, 0x97, 0xfc, 0x61, 0xc6, 0x2b, 0x90, 0xf5, 0x5a,
                                     0xbf, 0x24, 0x89, 0xee, 0x53, 0xb8, 0x1d, 0x82, 0xe7, 0x4c, 0xb1, 0x16, 0x7b, 0xe0,
                                     0x45, 0xaa, 0x0f, 0x74, 0xd9, 0x3e, 0xa3, 0x08, 0x6d, 0xd2, 0x37, 0x9c, 0x01,
                                         0x66};
static const ExRow kTqp5Rows[] = {
    {0, 0x006c, 1531, -1, {0.792969f, -2.251953f, 0, 0}},
    {1, 0x0d98, 1552, -1, {2.339844f, 0.539062f, 0, 0}},
    {2, 0xb300, 105, -1, {-1.109375f, 2.826172f, 0, 0}},
    {62, 0x6b40, 1517, -1, {-0.012222f, -2.412109f, 0, 0}},
    {63, 0x6803, 800, -1, {2.078125f, -1.284180f, 0, 0}},
};

static void check_example(const char* name, uint32_t type, const uint8_t* bytes, size_t nbytes, const ExRow* rows,
    size_t nrows) {
  CHECK(nbytes == block_bytes(type), "%s: %zu bytes, the type's block is %zu", name, nbytes, block_bytes(type));
  const int K = ggml_tq_bits(type), steps = ggml_tq_steps(type), V = steps == 64 ? 2 : 4;
  float w[128];
  dequant_row(type, bytes, 128, w);
  for (size_t r = 0; r < nrows; ++r) {
    const ExRow& e = rows[r];
    const uint32_t s = tq_state(bytes + 2, K, steps, e.t);
    CHECK(s == e.state, "%s step %d: state 0x%04x, the specification 0x%04x", name, e.t, s, e.state);
    CHECK((int)tq_point(s, 0) == e.i0, "%s step %d: point 0 %u, the specification %d", name, e.t, tq_point(s, 0), e.i0);
    if (e.i1 >= 0) CHECK((int)tq_point(s, 1) == e.i1, "%s step %d: point 1 %u, the specification %d", name, e.t,
        tq_point(s, 1), e.i1);
    // (the specification prints 6 decimals)
    for (int j = 0; j < V; ++j)
      CHECK(std::fabs(w[V * e.t + j] - e.w[j]) <= 1e-6f, "%s step %d value %d: %.7f, the specification %.6f", name, e.t,
          j,
            w[V * e.t + j], e.w[j]);
  }
}

// ---------------------------------------------------------------- the states by their bit-level definition (section 3)
static void check_state_definition() {
  for (uint32_t type : kTypes) {
    const int K = ggml_tq_bits(type), steps = ggml_tq_steps(type);
    const size_t bb = block_bytes(type);
    const std::vector<uint8_t> blocks = random_blocks(type, 64, 0x5354415445ull + type);  // ("STATE")
    for (int b = 0; b < 64; ++b) {
      const uint8_t* qs = blocks.data() + (size_t)b * bb + 2;
      const int N = steps * K;
      auto bit = [&](int i) { return (uint32_t)(qs[i >> 3] >> (i & 7)) & 1u; };
      // v_t, the step's K new bits: qs[t] for TQ2_T, else the chunk at stream bit (steps - 1 - t) * K
      auto chunk = [&](int t) {
        if (K == 8) return (uint32_t)qs[t];
        uint32_t v = 0;
        for (int i = 0; i < K; ++i) v |= bit((steps - 1 - t) * K + i) << i;
        return v;
      };
      uint32_t prev = tq_state(qs, K, steps, steps - 1);  // (s_{-1} = s_{steps-1}: tail-biting)
      for (int t = 0; t < steps; ++t) {
        const uint32_t s = tq_state(qs, K, steps, t);
        if (K != 8) {  // (TQ2_T's definition is the code itself; the trellis relation below covers it)
          uint32_t def = 0;
          const int off = (steps - 1 - t) * K;
          for (int i = 0; i < 16; ++i) def |= bit((off + i) % N) << i;
          CHECK(s == def, "%s block %d step %d: state 0x%04x, by definition 0x%04x", ggml_type_name(type), b, t, s,
              def);
        }
        CHECK((s & 0x7FFF) == (((prev << K) | chunk(t)) & 0x7FFF), "%s block %d step %d: not the trellis successor",
              ggml_type_name(type), b, t);
        prev = s;
      }
    }
  }
}

// ---------------------------------------------------------------- agention-gyro's decoder, by fingerprint
static void check_reference_decoder() {
  // (bin\ref_fp.exe of the plan's P0: tq_dequantize_row on these 4,096 blocks a type, FNV-1a of the output bits)
  static const struct { uint32_t type; uint64_t h; } want[] = {
      {144, 0x7e90d291a123e0e0ull}, {145, 0x6e5f2755e7b7a45full}, {146, 0x0be4a178f99d1c4cull},
      {147, 0xe1259d93052ff7d9ull}, {148, 0x1f8ba55f8277b515ull}, {149, 0xa15cfdceddbb2870ull},
      {150, 0xdbac41f3cc533d81ull}, {151, 0x4183896c1286735bull}};
  for (const auto& w : want) {
    const int nblk = 4096;
    const std::vector<uint8_t> src = random_blocks(w.type, nblk, 0x6779726F00000000ull + w.type);  // ("gyro" + type)
    std::vector<float> dst((size_t)128 * nblk);
    dequant_row(w.type, src.data(), 128 * nblk, dst.data());
    const uint64_t h = fnv(0xCBF29CE484222325ull, dst.data(), dst.size() * sizeof(float));
    CHECK(h == w.h, "%s: decoded values differ from agention-gyro's decoder (fingerprint %016llx, want %016llx)",
          ggml_type_name(w.type), (unsigned long long)h, (unsigned long long)w.h);
  }
}

// ---------------------------------------------------------------- the codebook and its int8 copy
static void check_codebook() {
  pbkdf2::Sha256 sh;
  sh.add((const uint8_t*)tq_codebook_f16, sizeof tq_codebook_f16);  // (little-endian in memory, as the hash's bytes)
  uint8_t d[32];
  sh.finish(d);
  char hex[65];
  for (int i = 0; i < 32; ++i) snprintf(hex + 2 * i, 3, "%02x", d[i]);
  CHECK(std::string(hex) == "ee481f151d8947ce8b08817fdf89d0a56d647b6435ceb3df0f079ea748e0e588", "codebook SHA-256 %s",
      hex);
  const int8_t* q = tq_codebook_i8();
  double se = 0, s1 = 0, s2 = 0, emax = 0;
  int qmax = 0;
  for (int i = 0; i < 4096; ++i) {
    const double v = fp16_to_f32(tq_codebook_f16[i]), e = q[i] * (double)kTqCb8Scale - v;
    se += e * e;
    s1 += v;
    s2 += v * v;
    emax = std::fmax(emax, std::fabs(e));
    qmax = std::max(qmax, std::abs((int)q[i]));
  }
  const double sd = std::sqrt(s2 / 4096 - (s1 / 4096) * (s1 / 4096)), rel = std::sqrt(se / 4096) / sd;
  CHECK(qmax == 127, "int8 codebook: largest |value| %d, want 127", qmax);
  CHECK(emax <= kTqCb8Scale * 0.5 + 1e-9, "int8 codebook: an error %.6f past half a step", emax);
  CHECK(rel < 0.01, "int8 codebook: RMS error %.4f of the codebook's spread", rel);
  printf("int8 codebook: RMS error %.2f %% of the codebook's spread, largest %.4f (half a step %.4f)\n", rel * 100,
      emax,
         kTqCb8Scale * 0.5);
}

// ---------------------------------------------------------------- the rotation (section 8)
static void check_rotation() {
  {  // the specification's example (10.4): b = 4, s = (1, -1, 1, 1)
    float v[4] = {1, 2, 3, 4};
    const int8_t s[4] = {1, -1, 1, 1};
    tq_rotate(v, 4, 4, s);
    CHECK(v[0] == 3 && v[1] == 1 && v[2] == -4 && v[3] == 2, "rotation example: (%g, %g, %g, %g), want (3, 1, -4, 2)",
        v[0], v[1],
          v[2], v[3]);
    tq_unrotate(v, 4, 4, s);
    CHECK(v[0] == 1 && v[1] == 2 && v[2] == 3 && v[3] == 4, "rotation example back: (%g, %g, %g, %g)", v[0], v[1], v[2],
        v[3]);
  }
  // agention-gyro's transform on the same values (bin\ref_fp.exe), bit for bit
  static const struct { int n; uint64_t rot, unrot; } want[] = {{2560, 0x4e0c332268fadf2full, 0xa3ee0a22edef9269ull},
                                                                 {640, 0x62017b705efa0facull, 0xcea762365db26e20ull}};
  for (const auto& w : want) {
    std::vector<float> v(w.n), x0;
    std::vector<int8_t> s(w.n);
    rng = 0x726F7461ull + (uint64_t)w.n;  // ("rota" + n)
    for (int i = 0; i < w.n; ++i) {
      v[i] = (float)((int64_t)(next64() >> 40) - (1 << 23)) / (float)(1 << 20);
      s[i] = (next64() >> 63) ? -1 : 1;
    }
    x0 = v;
    tq_rotate(v.data(), w.n, 128, s.data());
    const uint64_t hr = fnv(0xCBF29CE484222325ull, v.data(), v.size() * 4);
    CHECK(hr == w.rot, "rotation of %d values differs from agention-gyro's (%016llx)", w.n, (unsigned long long)hr);
    // against the dense matrix H[r][c] = (-1)^popcount(r & c) / sqrt(128), in double
    double emax = 0;
    for (int k = 0; k < w.n; k += 128)
      for (int r = 0; r < 128; ++r) {
        double acc = 0;
        for (int c = 0; c < 128; ++c) {
          int pc = 0;
          for (int x = r & c; x; x &= x - 1) ++pc;
          acc += (pc & 1 ? -1.0 : 1.0) * s[k + c] * x0[k + c];
        }
        emax = std::fmax(emax, std::fabs(acc / std::sqrt(128.0) - v[k + r]));
      }
    CHECK(emax < 1e-4, "rotation of %d values: %.2e from the dense matrix", w.n, emax);
    tq_unrotate(v.data(), w.n, 128, s.data());
    const uint64_t hu = fnv(0xCBF29CE484222325ull, v.data(), v.size() * 4);
    CHECK(hu == w.unrot, "unrotation of %d values differs from agention-gyro's (%016llx)", w.n, (unsigned long long)hu);
    double back = 0;
    for (int i = 0; i < w.n; ++i) back = std::fmax(back, std::fabs(v[i] - x0[i]));
    CHECK(back < 1e-5, "rotation round trip of %d values: %.2e off", w.n, back);
  }
  {  // w' . x' = w . x (what lets the runtime rotate the input instead of the weights)
    const int n = 640;
    std::vector<float> wv(n), xv(n);
    std::vector<int8_t> s(n);
    rng = 0x444F54ull;  // ("DOT")
    for (int i = 0; i < n; ++i) {
      wv[i] = (float)((int64_t)(next64() >> 40) - (1 << 23)) / (float)(1 << 23);
      xv[i] = (float)((int64_t)(next64() >> 40) - (1 << 23)) / (float)(1 << 23);
      s[i] = (next64() >> 63) ? -1 : 1;
    }
    double d0 = 0, d1 = 0, nn = 0;
    for (int i = 0; i < n; ++i) d0 += (double)wv[i] * xv[i], nn += std::fabs((double)wv[i] * xv[i]);
    tq_rotate(wv.data(), n, 128, s.data());
    tq_rotate(xv.data(), n, 128, s.data());
    for (int i = 0; i < n; ++i) d1 += (double)wv[i] * xv[i];
    CHECK(std::fabs(d1 - d0) < 1e-5 * nn, "dot product after rotation %.8f, before %.8f", d1, d0);
  }
}

// ---------------------------------------------------------------- prism.hadamard.* and agention.trellis.state_bits
// A small GGUF: the keys given, and zero-filled TQ tensors.
struct MiniGguf {
  std::vector<uint8_t> kvs;
  int nkv = 0;
  struct T { std::string name; uint32_t type; std::vector<uint64_t> dims; };
  std::vector<T> ts;
  void raw(std::vector<uint8_t>& b, const void* p, size_t n) { b.insert(b.end(), (const uint8_t*)p, (const uint8_t*)p
      + n); }
  void u32(std::vector<uint8_t>& b, uint32_t v) { raw(b, &v, 4); }
  void u64(std::vector<uint8_t>& b, uint64_t v) { raw(b, &v, 8); }
  void str(std::vector<uint8_t>& b, const std::string& s) { u64(b, s.size()); raw(b, s.data(), s.size()); }
  void key(const std::string& k, uint32_t type) { str(kvs, k); u32(kvs, type); ++nkv; }
  void kv_u32(const std::string& k, uint32_t v) { key(k, 4); u32(kvs, v); }
  void kv_bool(const std::string& k, bool v) { key(k, 7); kvs.push_back(v ? 1 : 0); }
  void kv_str(const std::string& k, const std::string& v) { key(k, 8); str(kvs, v); }
  void kv_i32s(const std::string& k, const std::vector<int>& v) {
    key(k, 9);
    u32(kvs, 5);
    u64(kvs, v.size());
    for (int x : v) raw(kvs, &x, 4);
  }
  void kv_strs(const std::string& k, const std::vector<std::string>& v) {
    key(k, 9);
    u32(kvs, 8);
    u64(kvs, v.size());
    for (const auto& s : v) str(kvs, s);
  }
  void tensor(const std::string& n, uint32_t type, std::vector<uint64_t> dims) { ts.push_back({n, type,
      std::move(dims)}); }
  void write(const std::string& path) {
    std::vector<uint8_t> b, data;
    u32(b, 0x46554747);
    u32(b, 3);
    u64(b, ts.size());
    u64(b, (uint64_t)nkv);
    raw(b, kvs.data(), kvs.size());
    for (const T& t : ts) {
      str(b, t.name);
      u32(b, (uint32_t)t.dims.size());
      for (uint64_t d : t.dims) u64(b, d);
      u32(b, t.type);
      u64(b, data.size());
      uint64_t n = 1;
      for (uint64_t d : t.dims) n *= d;
      data.resize(data.size() + (size_t)(n / 128 * block_bytes(t.type)));
      data.resize((data.size() + 31) / 32 * 32, 0);
    }
    b.resize((b.size() + 31) / 32 * 32, 0);
    raw(b, data.data(), data.size());
    std::ofstream(path, std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size());
  }
};

static void check_metadata() {
  const std::string path = (std::filesystem::temp_directory_path() / ("inferzero_test_tq_"
      + std::to_string(plat::process_id()) + ".gguf")).string();
  std::vector<int> signs(384);
  for (int i = 0; i < 384; ++i) signs[i] = (i * 7 + 3) % 5 < 2 ? -1 : 1;
  // a valid header (two widths, two listed tensors), changed by `edit`; `want` empty: read must succeed
  auto run = [&](const char* what, const std::string& want, std::function<void(MiniGguf&, int&)> edit) -> TqRotation {
    MiniGguf g;
    int part = 0;  // (edit is called once before each key group so it can replace one)
    std::vector<int> widths = {256, 128}, vals = signs;
    std::vector<std::string> names = {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"};
    edit(g, part = 1);
    if (part == 1) g.kv_u32("prism.hadamard.version", 1);
    edit(g, part = 2);
    if (part == 2) g.kv_u32("prism.hadamard.block_size", 128);
    edit(g, part = 3);
    if (part == 3) g.kv_str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    edit(g, part = 4);
    if (part == 4) g.kv_str("prism.hadamard.axis", "input-last-dimension");
    edit(g, part = 5);
    if (part == 5) g.kv_str("prism.hadamard.sign_mode", "explicit");
    edit(g, part = 6);
    if (part == 6) g.kv_i32s("prism.hadamard.sign_widths", widths);
    edit(g, part = 7);
    if (part == 7) g.kv_i32s("prism.hadamard.sign_values", vals);
    edit(g, part = 8);
    if (part == 8) g.kv_strs("prism.hadamard.weight_names", names);
    edit(g, part = 9);
    if (part == 9) g.kv_u32("agention.trellis.state_bits", 15);
    edit(g, part = 10);
    if (part == 10) {
      g.tensor("blk.0.ffn_gate_exps.weight", GGML_TQK6, {256, 4, 2});
      g.tensor("blk.0.ffn_down_exps.weight", GGML_TQK7, {128, 8, 2});
    }
    g.write(path);
    TqRotation r;
    std::string err;
    try {
      GgufFile f(path);
      tq_check_file(f);
      r = TqRotation::read(f);
    } catch (const std::exception& e) {
      err = e.what();
    }
    std::filesystem::remove(path);
    if (want.empty()) CHECK(err.empty(), "%s: refused: %s", what, err.c_str());
    else CHECK(err.find(want) != std::string::npos, "%s: want an error with '%s', got '%s'", what, want.c_str(),
        err.c_str());
    return r;
  };
  auto none = [](MiniGguf&, int&) {};
  {
    const TqRotation r = run("valid", "", none);
    CHECK(r.on() && r.block == 128 && r.names.size() == 2 && r.rotated("blk.0.ffn_down_exps.weight") && !r.rotated("x"),
          "valid: block %d, %zu names", r.block, r.names.size());
    if (r.on()) {
      const int8_t* s256 = r.sign(256);
      const int8_t* s128 = r.sign(128);
      bool same = s256 && s128;
      for (int i = 0; same && i < 256; ++i) same = s256[i] == signs[i];
      for (int i = 0; same && i < 128; ++i) same = s128[i] == signs[256 + i];
      CHECK(same, "valid: the sign vectors are not the values given");
    }
  }
  // (each case replaces one key group: part is set to 0 so the default is not written as well)
  auto replace = [](int which, std::function<void(MiniGguf&)> put) {
    return [which, put](MiniGguf& g, int& part) {
      if (part == which) {
        put(g);
        part = 0;
      }
    };
  };
  run("version 2", "version 2", replace(1, [](MiniGguf& g) { g.kv_u32("prism.hadamard.version", 2); }));
  run("block 96", "block_size 96", replace(2, [](MiniGguf& g) { g.kv_u32("prism.hadamard.block_size", 96); }));
  run("transform", "transform", replace(3, [](MiniGguf& g) { g.kv_str("prism.hadamard.transform", "dct"); }));
  run("axis", "axis", replace(4, [](MiniGguf& g) { g.kv_str("prism.hadamard.axis", "output"); }));
  run("sign mode", "sign_mode", replace(5, [](MiniGguf& g) { g.kv_str("prism.hadamard.sign_mode", "random"); }));
  run("width twice", "given twice", replace(6, [](MiniGguf& g) { g.kv_i32s("prism.hadamard.sign_widths", {128, 128});
      }));
  run("width 192", "sign width 192", replace(6, [](MiniGguf& g) { g.kv_i32s("prism.hadamard.sign_widths", {192, 192});
      }));
  run("sign 0", "sign value 0", replace(7, [&](MiniGguf& g) {
        std::vector<int> v = signs;
        v[5] = 0;
        g.kv_i32s("prism.hadamard.sign_values", v);
      }));
  run("values short", "shorter", replace(7, [&](MiniGguf& g) {
        g.kv_i32s("prism.hadamard.sign_values", std::vector<int>(signs.begin(), signs.begin() + 300));
      }));
  run("values long", "longer", replace(7, [&](MiniGguf& g) {
        std::vector<int> v = signs;
        v.push_back(1);
        g.kv_i32s("prism.hadamard.sign_values", v);
      }));
  run("missing tensor", "not in the file", replace(8, [](MiniGguf& g) {
        g.kv_strs("prism.hadamard.weight_names", {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"});
      }));
  // (only the 256 vector)
  run("width without signs", "no sign vector for input width 128", [&](MiniGguf& g, int& part) {
    if (part == 6) g.kv_i32s("prism.hadamard.sign_widths", {256}), part = 0;
    if (part == 7) g.kv_i32s("prism.hadamard.sign_values", std::vector<int>(signs.begin(), signs.begin() + 256)), part =
        0;
  });
  run("tied output", "tied_output", replace(9, [](MiniGguf& g) {
        g.kv_bool("prism.hadamard.tied_output", true);
        g.kv_u32("agention.trellis.state_bits", 15);
      }));
  run("state bits missing", "state_bits is missing", replace(9, [](MiniGguf&) {}));
  run("state bits 16", "state_bits is 16", replace(9, [](MiniGguf& g) { g.kv_u32("agention.trellis.state_bits", 16);
      }));
  {
    // identity: no sign keys, every width all +1
    auto id = [](MiniGguf& g, int& part) {
      if (part == 5) g.kv_str("prism.hadamard.sign_mode", "identity"), part = 0;
      if (part == 6 || part == 7) part = 0;
    };
    const TqRotation r = run("identity", "", id);
    CHECK(r.on() && r.sign(256) == nullptr && r.sign(128) == nullptr, "identity: sign vectors given");
  }
  {
    // no rotation keys: off, and nothing refused
    auto off = [](MiniGguf&, int& part) {
      if (part >= 1 && part <= 8) part = 0;
    };
    const TqRotation r = run("no rotation", "", off);
    CHECK(!r.on(), "no rotation keys, yet a rotation");
  }
}

// ---------------------------------------------------------------- an optional Gyro file
static void check_file(const char* path) {
  try {
    GgufFile f(path);
    tq_check_file(f);
    const TqRotation r = TqRotation::read(f);
    printf("%s: rotation block %d, %zu tensors rotated, sign widths:", path, r.block, r.names.size());
    for (const auto& kv : r.signs) printf(" %lld", (long long)kv.first);
    printf("\n");
    for (const char* n : {"blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"}) {
      const GgufTensor* t = f.find(n);
      if (!t || !ggml_is_tq(t->type)) continue;
      const int K = (int)t->dims[0];
      std::vector<float> w(K);
      dequant_row(t->type, t->data, K, w.data());
      double ss = 0;
      bool finite = true;
      for (float x : w) ss += (double)x * x, finite = finite && std::isfinite(x);
      CHECK(finite, "%s: a row with a value that is not finite", n);
      const double rms_stored = std::sqrt(ss / K);
      if (r.rotated(n)) tq_unrotate(w.data(), K, r.block, r.sign(K));
      ss = 0;
      for (float x : w) ss += (double)x * x;
      printf("  %s %s [%d x %llu x %llu]: row 0 RMS %.5f stored, %.5f unrotated\n", n, ggml_type_name(t->type), K,
             (unsigned long long)t->dims[1], (unsigned long long)t->dims[2], rms_stored, std::sqrt(ss / K));
      CHECK(std::fabs(std::sqrt(ss / K) - rms_stored) < 1e-4 * (rms_stored + 1e-6),
          "%s: the rotation changed the row's norm", n);
    }
  } catch (const std::exception& e) {
    CHECK(false, "%s: %s", path, e.what());
  }
}

int main(int argc, char** argv) {
  check_example("SPEC 10.1 TQK4", GGML_TQK4, kTqk4Bytes, sizeof kTqk4Bytes, kTqk4Rows,
      sizeof kTqk4Rows / sizeof *kTqk4Rows);
  check_example("SPEC 10.2 TQ2_T", GGML_TQ2_T, kTq2tBytes, sizeof kTq2tBytes, kTq2tRows,
      sizeof kTq2tRows / sizeof *kTq2tRows);
  check_example("SPEC 10.3 TQP5", GGML_TQP5, kTqp5Bytes, sizeof kTqp5Bytes, kTqp5Rows,
      sizeof kTqp5Rows / sizeof *kTqp5Rows);
  {
    static const struct { uint32_t t; int bytes; const char* name; } kb[] = {
        {GGML_TQ2_T, 34, "TQ2_T"}, {GGML_TQK6, 26, "TQK6"}, {GGML_TQK7, 30, "TQK7"}, {GGML_TQP5, 42, "TQP5"},
        {GGML_TQP6, 50, "TQP6"},   {GGML_TQP7, 58, "TQP7"}, {GGML_TQK5, 22, "TQK5"}, {GGML_TQK4, 18, "TQK4"}};
    for (const auto& k : kb) {
      int blk = 0, bytes = 0;
      ggml_block_info(k.t, blk, bytes);
      CHECK(blk == 128 && bytes == k.bytes && std::string(ggml_type_name(k.t)) == k.name,
          "%s: block %d / %d bytes, name %s",
            k.name, blk, bytes, ggml_type_name(k.t));
    }
  }
  check_state_definition();
  check_reference_decoder();
  check_codebook();
  check_rotation();
  check_metadata();
  if (argc > 1) check_file(argv[1]);
  if (fails) {
    printf("test_tq: %d check(s) failed\n", fails);
    return 1;
  }
  printf("test_tq: all passed\n");
  return 0;
}
