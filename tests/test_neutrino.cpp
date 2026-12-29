// Neutrino-2's weight codes on the CPU (src/neutrino.h, docs/neutrino2.md), against definitions written out bit by bit:
// the trellis tiles, the levels, the interleaved words, the rotation. Needs no model.
//   bin\test_neutrino.exe [converted.gguf inkling.gguf]
// With a file of tools/convert_neutrino.cpp and any GGUF of the original Inkling 2 Mini: every kind of tensor in every
// layer against the original's by cosine, which a wrong rotation, order, sign or tensor name brings to about 0.
//   bin\test_neutrino.exe --unpacked converted.gguf unpacked.gguf
// The plain 8-bit file of convert_neutrino --unpack: rows of every tensor against the converted file's, to Q8_0's error
#include "../src/neutrino.h"
#include <algorithm>
#include <cstdio>
#include <map>
#include <random>

namespace nt = neutrino;
static int fails = 0;
#define CHECK(c, ...)                   \
  do {                                  \
    if (!(c)) {                         \
      ++fails;                          \
      printf("FAIL line %d: ", __LINE__); \
      printf(__VA_ARGS__);              \
      printf("\n");                     \
    }                                   \
  } while (0)

static std::mt19937 rng(7);

static void test_tiles() {
  int8_t book[4096];
  for (int8_t& b : book) b = (int8_t)((int)(rng() % 255) - 127);
  for (int rate = 4; rate <= 8; ++rate)
    for (int rep = 0; rep < 50; ++rep) {
      const int nb = nt::tile_bytes(rate);
      uint8_t t[144], back[144];
      uint16_t w[72];
      int8_t v[nt::kTile];
      for (int i = 0; i < nb; ++i) t[i] = (uint8_t)rng();
      nt::tile_to_words(t, rate, w);
      nt::words_to_tile(w, rate, back);
      CHECK(!memcmp(t, back, nb), "rate %d: words back to the tile", rate);
      nt::decode_tile(w, rate, book, v);
      int bad = 0;
      for (int s = 0; s < nt::kSteps; ++s) {
        // (the definition: the 16 bits that end at bit (s + 1) rate of the circular string, most significant first)
        uint32_t m = 0;
        for (int i = 0; i < 16; ++i) {
          const int p = ((s + 1) * rate - 16 + i + nb * 8) % (nb * 8);
          m = m << 1 | (t[p / 8] >> (7 - p % 8) & 1);
        }
        m ^= m >> 8, m = m * 0x88B5 % 65536, m ^= m >> 7, m = m * 0xDB2D % 65536, m ^= m >> 9;
        for (int i = 0; i < 4; ++i) {
          const int e = book[(m % 1024) * 4 + (i + m / 16384) % 4];
          bad += v[4 * s + i] != (m >> (10 + i) & 1 ? -e : e);
        }
      }
      CHECK(!bad, "rate %d: %d values differ", rate, bad);
    }
}

static void test_levels() {
  // the 4-bit levels as Fermion's draft head has them (danslo/neutrino2-vulkan)
  static const float q4[8] = {0.128395006f, 0.388048291f, 0.656759083f, 0.942340493f, 1.256231189f, 1.618046403f,
      2.069017172f, 2.732589483f};
  const std::vector<float> l = nt::levels(4);
  for (int i = 0; i < 8; ++i) CHECK(std::fabs(l[8 + i] - q4[i]) < 1e-4f && l[7 - i] == -l[8 + i],
      "level %d: %.7f, %.7f expected", i, l[8 + i], q4[i]);
  // (3 bits: Max 1960's table, 5 bits: its error, 0.002499)
  const std::vector<float> l3 = nt::levels(3), l5 = nt::levels(5);
  static const float q3[4] = {0.2451f, 0.7560f, 1.3439f, 2.1520f};
  for (int i = 0; i < 4; ++i) CHECK(std::fabs(l3[4 + i] - q3[i]) < 1e-4f, "3-bit level %d: %.5f", i, l3[4 + i]);
  double e = 0, dx = 1e-4;
  for (double x = -8; x < 8; x += dx) {
    double d = 1e9;
    for (float q : l5) d = std::min(d, (x - q) * (x - q));
    e += d * std::exp(-x * x / 2) * 0.3989422804 * dx;
  }
  CHECK(std::fabs(e - 0.002499) < 2e-5, "the 5-bit levels' error %.6f, 0.002499 expected", e);
}

static void test_words() {
  for (int bits = 3; bits <= 5; ++bits) {
    std::vector<uint16_t> w(2304 * bits / 16);
    for (uint16_t& x : w) x = (uint16_t)rng();
    const uint8_t* b = (const uint8_t*)w.data();
    int bad = 0;
    for (int i = 0; i < 2304; ++i) {
      uint32_t c = 0;
      for (int k = 0; k < bits; ++k) c |= (uint32_t)(b[(i * bits + k) / 8] >> ((i * bits + k) % 8) & 1) << k;
      bad += c != nt::code_at([&](int k) { return w.at((size_t)k); }, bits, i);  // (.at: no word past the row's end)
    }
    CHECK(!bad, "%d-bit codes: %d differ", bits, bad);
  }
  std::vector<uint32_t> a(64 * 7), x(64 * 7), y(a.size());
  for (uint32_t& v : a) v = rng();
  nt::interleave(a.data(), 64, 7, x.data());
  nt::deinterleave(x.data(), 64, 7, y.data());
  CHECK(a == y && x[(1 * 7 + 3) * 32 + 5] == a[37 * 7 + 3], "interleaved rows");
  nt::interleave(a.data(), 40, 7, x.data());  // (rows not a multiple: the last block's others untouched)
  nt::deinterleave(x.data(), 40, 7, y.data());
  CHECK(!memcmp(a.data(), y.data(), 40 * 7 * 4) && nt::padded_rows(40, 32) == 64, "a last block of fewer rows");
}

static void test_rotation() {
  // nq 3, nh 8, against the dense R = diag(sign) (Q^T kron H)
  const int nq = 3, nh = 8, n = nq * nh;
  std::vector<float> s(n), q = {2 / 3.f, -1 / 3.f, 2 / 3.f, 2 / 3.f, 2 / 3.f, -1 / 3.f, -1 / 3.f, 2 / 3.f, 2 / 3.f};
  for (float& v : s) v = rng() & 1 ? 1.f : -1.f;
  nt::Rotation r;
  r.set(s, q);
  auto H = [&](int a, int b) { int c = a & b, p = 0; while (c) p ^= c & 1, c >>= 1; return (p ? -1.0
      : 1.0) / std::sqrt((double)nh); };
  auto R = [&](int i, int j) { return s[i] * (double)q[(j / nh) * nq + i / nh] * H(i % nh, j % nh); };
  std::vector<float> x(n), u(n), ap(n), back(n);
  for (float& v : x) v = (float)(rng() % 2001) / 1000 - 1;
  r.undo(x.data(), u.data());
  r.apply(x.data(), ap.data());
  double eu = 0, ea = 0, eb = 0;
  for (int i = 0; i < n; ++i) {
    double a = 0, b = 0;
    for (int j = 0; j < n; ++j) a += R(i, j) * x[j], b += R(j, i) * x[j];  // (x R^T; R^T x)
    eu = std::max(eu, std::fabs(a - u[i])), ea = std::max(ea, std::fabs(b - ap[i]));
  }
  r.undo(ap.data(), back.data());
  for (int i = 0; i < n; ++i) eb = std::max(eb, (double)std::fabs(back[i] - x[i]));
  CHECK(eu < 1e-6 && ea < 1e-6 && eb < 1e-6, "rotation: undo %.2g, apply %.2g, both %.2g", eu, ea, eb);
  int thrown = 0;
  for (int k = 0; k < 3; ++k) {
    std::vector<float> s2 = s, q2 = q;
    if (k == 0) s2[3] = 0.5f;
    if (k == 1) q2[4] = 0.5f;
    if (k == 2) s2.resize(n - 3);
    try { nt::Rotation t; t.set(s2, q2); } catch (const std::exception&) { ++thrown; }
  }
  CHECK(thrown == 3, "a broken rotation accepted");
}

// ---------------------------------------------------------------- the converted file against another
struct Cos {
  double ab = 0, aa = 0, bb = 0, ee = 0;
  void add(const float* a, const float* b, int n) {
    for (int i = 0; i < n; ++i) ab += (double)a[i] * b[i], aa += (double)a[i] * a[i], bb += (double)b[i] * b[i], ee +=
        ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
  }
  double cos() const { return aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : aa == bb ? 1 : 0; }
  double err() const { return bb > 0 ? std::sqrt(ee / bb) : aa > 0; }
};
struct Stat { double lo = 2, hi = -2, err = 0; int n = 0; std::string at; };

static void ref_row(const GgufTensor& t, uint64_t row, int K, float* out) {
  int blk = 1, bytes = 0;
  ggml_block_info(t.type, blk, bytes);
  dequant_row(t.type, t.data + row * (K / blk * bytes), K, out);
}

static void compare(const char* conv, const char* other, bool unpacked) {
  const GgufFile f(conv), g(other);
  const nt::Reader r(f);
  std::map<std::string, Stat> st;
  auto note = [&](const std::string& kind, const std::string& at, const Cos& c) {
    Stat& s = st[kind];
    if (c.cos() < s.lo) s.lo = c.cos(), s.at = at;
    s.hi = std::max(s.hi, c.cos()), s.err = std::max(s.err, c.err()), ++s.n;
  };
  auto tensor = [&](const std::string& name, int K) -> const GgufTensor& {
    const GgufTensor& t = g.get(name);
    if (t.dims.empty() || (int)t.dims[0] != K) throw std::runtime_error(name + ": another shape in " + other);
    return t;
  };
  std::vector<float> a(4096), b(4096);
  const int L = (int)f.get_int("inkling2_loop.block_count", 0), T = (int)f.get("token_embd.row").nelements();
  for (int il = 0; il < L; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const nt::Rotation ri = r.rotation(p + "attn_in"), ro = r.rotation(p + "attn_out");
    for (const char* m : {"attn_q", "attn_k", "attn_v", "attn_gate", "attn_rel", "attn_output"}) {
      const nt::Rotation& rot = !strcmp(m, "attn_output") ? ro : ri;
      const GgufTensor& t = tensor(p + m + ".weight", rot.n);
      Cos c;
      for (int i = 0; i < 24; ++i) {
        const int row = (int)((t.dims[1] - 1) * i / 23);
        r.attn_row(p + m, row, rot, a.data());
        ref_row(t, row, rot.n, b.data());
        c.add(a.data(), b.data(), rot.n);
      }
      note(m, p + m, c);
    }
    for (const char* m : {"ffn_gate_up_exps", "ffn_down_exps"}) {
      const nt::Rotation rot = r.rotation(p + m);
      const GgufTensor &t = tensor(p + m + ".weight", rot.n), &ix = f.get(p + m + ".tc_index");
      for (int e = 0; e < (int)ix.dims[1]; ++e) {
        std::vector<Cos> rows(17);  // (the median row: a few rows are ruled by weights 30 times the average, which
        for (int i = 0; i < 17; ++i) {  //  the codebook cannot reach; their cosines go down to 0.4)
          const int row = (i * 151 + e) % (int)t.dims[1];
          r.expert_row(p + m, e, row, rot, a.data());
          ref_row(t, (uint64_t)e * t.dims[1] + row, rot.n, b.data());
          rows[i].add(a.data(), b.data(), rot.n);
        }
        std::nth_element(rows.begin(), rows.begin() + 8, rows.end(), [](const Cos& x, const Cos& y) {
            return x.cos() < y.cos(); });
        int32_t rate;
        memcpy(&rate, ix.data + (size_t)e * 8 + 4, 4);
        note(std::string(m) + ", rate " + std::to_string(rate), p + m + " expert " + std::to_string(e), rows[8]);
      }
    }
  }
  for (const char* m : {"token_embd", "output"}) {
    const nt::Rotation rot = r.rotation(m);
    const GgufTensor &t = tensor(std::string(m) + ".weight", rot.n), &pos = f.get(std::string(m) + ".row");
    const int n4 = (int)f.get(std::string(m) + ".q4_data").dims[2] * nt::kLanes, n3 = (int)f.get(std::string(m)
        + ".q3_data").dims[2] * nt::kLanes,
              ntc = (int)f.get(std::string(m) + ".tc_scale").nelements();
    Cos c[4];
    for (int i = 0; i < T; i += i < T - 400 ? 97 : 1) {
      int32_t q;
      memcpy(&q, pos.data + (size_t)i * 4, 4);
      r.vocab_row(m, i, rot, a.data());
      ref_row(t, i, rot.n, b.data());
      c[q < n4 ? 0 : q < n4 + n3 ? 1 : q < n4 + n3 + ntc ? 2 : 3].add(a.data(), b.data(), rot.n);
    }
    static const char* what[4] = {" 4-bit rows", " 3-bit rows", " trellis rows", " plain rows"};
    for (int k = 0; k < 4; ++k) note(std::string(m) + what[k], m, c[k]);
  }
  // the small tensors, whole; every one of the other file's must have been found in the converted one
  for (const GgufTensor& t : f.tensors) {
    const GgufTensor* o = g.find(t.name);
    const bool own = t.name.size() < 5 || (t.name.compare(t.name.size() - 7, 7, ".weight")
        && t.name.compare(t.name.size() - 5, 5, ".bias"));
    if (own) continue;
    CHECK(o && o->dims == t.dims, "%s: %s in %s", t.name.c_str(), o ? "another shape" : "missing", other);
    if (!o || o->dims != t.dims) continue;
    const int K = (int)t.dims[0];
    a.resize(std::max<size_t>(a.size(), K)), b.resize(a.size());
    Cos c;
    for (uint64_t i = 0; i < t.nelements() / K; ++i) ref_row(t, i, K, a.data()), ref_row(*o, i, K, b.data()),
        c.add(a.data(), b.data(), K);
    const size_t d = t.name.rfind("blk.", 0) == 0 ? t.name.find('.', 4) + 1 : 0;
    note(t.name.substr(d), t.name, c);
  }
  for (const GgufTensor& t : g.tensors) {
    const std::string s = t.name.size() > 7 ? t.name.substr(0, t.name.size() - 7) : t.name;
    CHECK(f.find(t.name) || f.find(s + ".nf_data") || f.find(s + ".tc_data"), "%s of %s is not in the converted file",
        t.name.c_str(), other);
  }
  // (the lowest cosine each kind may have against the original; the experts by their bits. The compression loses this
  //  much: measured, not chosen; a wrong order or rotation gives about 0)
  const std::map<std::string, double> least = {{", rate 4", 0.70}, {", rate 5", 0.78}, {", rate 6", 0.83}, {", rate 7",
      0.87}, {", rate 8", 0.88}, {" trellis rows", 0.90}};
  printf("%-34s %6s %9s %9s %10s  lowest at\n", "tensors", "count", "least cos", "most", "worst err");
  for (const auto& [k, s] : st) {
    double lim = unpacked ? 0.9999 : 0.95;
    if (!unpacked)
      for (const auto& [e, v] : least)
        if (k.size() > e.size() && !k.compare(k.size() - e.size(), e.size(), e)) lim = v;
    printf("%-34s %6d %9.5f %9.5f %10.5f  %s\n", k.c_str(), s.n, s.lo, s.hi, s.err, s.at.c_str());
    CHECK(s.lo >= lim, "%s: cosine %.4f at %s, %.4f expected", k.c_str(), s.lo, s.at.c_str(), lim);
  }
}

int main(int argc, char** argv) {
  try {
    test_tiles();
    test_levels();
    test_words();
    test_rotation();
    const bool unpacked = argc > 1 && !strcmp(argv[1], "--unpacked");
    if (argc == 3 + unpacked) compare(argv[1 + unpacked], argv[2 + unpacked], unpacked);
    else if (argc != 1) return printf("usage: test_neutrino [[--unpacked] converted.gguf other.gguf]\n"), 2;
  } catch (const std::exception& e) {
    printf("FAIL: %s\n", e.what());
    return 1;
  }
  printf(fails ? "test_neutrino: %d FAILED\n" : "test_neutrino: all passed\n", fails);
  return fails != 0;
}
