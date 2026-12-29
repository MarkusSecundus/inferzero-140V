// Neutrino-2 (Fermion Research's compressed Inkling 2 Mini) on the CPU: its weight codes, and their layout in the GGUF
// that tools/convert_neutrino.cpp writes. The format, the tensors and the keys: docs/neutrino2.md.
//
// The codes were worked out by danslo/neutrino2-vulkan (MIT, NOTICE: FORMAT.md) and checked here on samples against the
// original model's weights. Three kinds of matrix, all but the small ones stored rotated (Rotation below):
//  - trellis ("tc"): tiles of 576 consecutive weights of a row, 144 steps of `rate` (4..8) bits, 4 weights a step; one
//    f16 scale a row. The experts, and the rare tokens' rows of the embedding and the head;
//  - levels ("nf"): 3-, 4- or 5-bit indices of the Lloyd-Max levels of a normal distribution, an f16 scale per group of
//    64 or 128 columns. The attention, and the common tokens' rows of the embedding and the head;
//  - plain (BF16 / F32, and 8 bits with a scale per 64, which is Q8_0 with every scale twice).
//
// In the GGUF the words of consecutive rows are interleaved, so that one sub-group block read gives every lane its
// row's word: word w of row r is at (r / 32 * words_per_row + w) * 32 + r % 32, words of 16 bits. The trellis: 16 steps
// take `rate` whole words, so a kernel's shifts are the same constants all along a tile; the levels: 16 codes take
// `bits` words.
#pragma once
#include "gguf.h"
#include "quants.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace neutrino {

// (key neutrino.layout: raised when the tensors' layout changes; 1: 32-bit words of 16 rows, 2: so the levels)
constexpr int kLayout = 3;
constexpr int kLanes = 32;     // rows whose words are interleaved
constexpr int kTile = 576;     // weights of a trellis tile
constexpr int kSteps = 144;    // its steps, 4 weights each
constexpr float kBookScale = 36.0f;  // codebook entries are int8 / 36

// ---------------------------------------------------------------- trellis tiles
inline int tile_bytes(int rate) { return kSteps * rate / 8; }           // (18 * rate)
inline int tile_words(int rate) { return kSteps * rate / 16; }          // (9 * rate, of 16 bits)
inline void check_rate(int rate) {
  if (rate < 4 || rate > 8) throw std::runtime_error("neutrino: trellis rate " + std::to_string(rate)
      + " (4 to 8 known)");
}

// A tile, a circular bit string with the most significant bit first, as words with the first bit in the top position
// (the first steps' states begin in the last word)
inline void tile_to_words(const uint8_t* t, int rate, uint16_t* w) {
  for (int i = 0; i < tile_words(rate); ++i) w[i] = (uint16_t)(t[2 * i] << 8 | t[2 * i + 1]);
}
inline void words_to_tile(const uint16_t* w, int rate, uint8_t* t) {
  for (int i = 0; i < tile_words(rate); ++i) t[2 * i] = (uint8_t)(w[i] >> 8), t[2 * i + 1] = (uint8_t)w[i];
}

// The state of a step (16 bits of the stream) scrambled: bits 0-9 pick the codebook entry, bits 14-15 rotate its four
// values, bits 10-13 flip their signs
inline uint32_t scramble(uint32_t m) {
  m ^= m >> 8;
  m = m * 0x88B5u & 0xFFFFu;
  m ^= m >> 7;
  m = m * 0xDB2Du & 0xFFFFu;
  return m ^ m >> 9;
}

// The 576 integers of a tile (times kBookScale: the weights before the row's scale). book: 1024 x 4 int8
inline void decode_tile(const uint16_t* w, int rate, const int8_t* book, int8_t* out) {
  const int nw = tile_words(rate);
  for (int t = 0; t < kSteps; ++t) {
    const int end = (t + 1) * rate, k = (end - 1) >> 4;  // (the state: the 16 bits before `end`)
    const uint32_t two = (uint32_t)w[k ? k - 1 : nw - 1] << 16 | w[k];
    const uint32_t m = scramble(two >> (16 * (k + 1) - end) & 0xFFFFu);
    const int8_t* e = book + 4 * (m & 1023);
    for (int i = 0; i < 4; ++i) {
      const int v = e[(i + (m >> 14)) & 3];
      out[4 * t + i] = (int8_t)(m >> (10 + i) & 1 ? -v : v);
    }
  }
}

// ---------------------------------------------------------------- levels
// The 2^bits Lloyd-Max levels of the standard normal distribution, ascending (the best quantizer of so many levels:
// each level the mean of its cell, the cells cut halfway between levels)
inline std::vector<float> levels(int bits) {
  if (bits < 3 || bits > 5) throw std::runtime_error("neutrino: " + std::to_string(bits)
      + "-bit levels (3 to 5 known)");
  const int h = 1 << (bits - 1);  // (the positive half; symmetric)
  auto pdf = [](double x) { return std::exp(-0.5 * x * x) * 0.3989422804014327; };
  auto tail = [](double x) { return 0.5 * std::erfc(x * 0.7071067811865476); };
  std::vector<double> q(h);
  for (int i = 0; i < h; ++i) q[i] = 3.0 * (i + 0.5) / h;
  for (int it = 0; it < 200000; ++it) {
    double lo = 0, d = 0;
    std::vector<double> n(h);
    for (int i = 0; i < h; ++i) {
      const bool last = i + 1 == h;
      const double hi = last ? 0 : 0.5 * (q[i] + q[i + 1]);
      n[i] = (pdf(lo) - (last ? 0 : pdf(hi))) / (tail(lo) - (last ? 0 : tail(hi)));
      d = std::max(d, std::fabs(n[i] - q[i]));
      lo = hi;
    }
    q.swap(n);
    if (d < 1e-13) break;
  }
  std::vector<float> v(2 * h);
  for (int i = 0; i < h; ++i) v[h + i] = (float)q[i], v[h - 1 - i] = (float)-q[i];
  return v;
}

// Code i of a row of `bits`-wide codes, the first in the low bits of the first word; word(k) gives the row's word k
template <typename W> inline uint32_t code_at(W&& word, int bits, int i) {
  const int p = i * bits, k = p >> 4, s = p & 15;
  uint32_t v = (uint32_t)word(k) >> s;
  if (s + bits > 16) v |= (uint32_t)word(k + 1) << (16 - s);
  return v & ((1u << bits) - 1);
}

// ---------------------------------------------------------------- the rows' words, interleaved
// src: rows * words, row by row; dst: the GGUF's order, blocks of `lanes` rows (a last block of fewer: its other places
// are left as they are)
inline int padded_rows(int rows, int lanes) { return (rows + lanes - 1) / lanes * lanes; }
template <typename T> inline void interleave(const T* src, int rows, int words, T* dst, int lanes = kLanes) {
  for (int r = 0; r < rows; ++r)
    for (int w = 0; w < words; ++w) dst[((size_t)(r / lanes) * words + w) * lanes + r % lanes] = src[(size_t)r * words
        + w];
}
template <typename T> inline void deinterleave(const T* src, int rows, int words, T* dst, int lanes = kLanes) {
  for (int r = 0; r < rows; ++r)
    for (int w = 0; w < words; ++w) dst[(size_t)r * words + w] = src[((size_t)(r / lanes) * words + w) * lanes
        + r % lanes];
}

// ---------------------------------------------------------------- the rotation
// The stored matrix S = W R with R = diag(sign) (Q^T kron H): Q a small orthogonal matrix (nq x nq), H the normalized
// Sylvester-Hadamard matrix (nh x nh, a power of two). So W's row = S's row times R^T (undo), or W x = S (R^T x) with
// the input turned instead (apply)
struct Rotation {
  int n = 0, nq = 0, nh = 0;
  std::vector<float> sign, q;  // (n; nq x nq, row by row)
  void set(std::vector<float> s, std::vector<float> Q) {
    sign = std::move(s), q = std::move(Q);
    n = (int)sign.size(), nq = (int)std::lround(std::sqrt((double)q.size()));
    nh = nq ? n / nq : 0;
    if (!n || !nq || (size_t)nq * nq != q.size() || nh * nq != n || (nh & (nh - 1)))
      throw std::runtime_error("neutrino: a rotation of " + std::to_string(sign.size()) + " signs and "
          + std::to_string(q.size()) + " values");
    // (signs, and Q Q^T = 1: anything else would change every weight without an error)
    for (float v : sign)
      if (v != 1.0f && v != -1.0f) throw std::runtime_error("neutrino: a rotation sign that is not 1 or -1");
    for (int a = 0; a < nq; ++a)
      for (int b = 0; b < nq; ++b) {
        double d = 0;
        for (int k = 0; k < nq; ++k) d += (double)q[a * nq + k] * q[b * nq + k];
        if (std::fabs(d - (a ==
            b)) > 1e-4) throw std::runtime_error("neutrino: a rotation matrix that is not orthogonal");
      }
  }
  void hadamard(float* y) const {  // (one block of nh)
    for (int st = 1; st < nh; st *= 2)
      for (int a = 0; a < nh; a += 2 * st)
        for (int b = a; b < a + st; ++b) {
          const float u = y[b], v = y[b + st];
          y[b] = u + v, y[b + st] = u - v;
        }
  }
  // x R^T: a stored row to the matrix's own row (out != x)
  void undo(const float* x, float* out) const {
    const float f = 1.0f / std::sqrt((float)nh);
    memset(out, 0, (size_t)n * 4);
    for (int j = 0; j < nq; ++j) {
      float* y = out + (size_t)j * nh;
      for (int i = 0; i < nq; ++i) {
        const float c = q[i * nq + j] * f;
        const float* s = x + (size_t)i * nh;
        for (int b = 0; b < nh; ++b) y[b] += c * s[b];
      }
      hadamard(y);
    }
    for (int i = 0; i < n; ++i) out[i] *= sign[i];
  }
  // R^T x: an input vector for the stored matrix (out != x)
  void apply(const float* x, float* out) const {
    const float f = 1.0f / std::sqrt((float)nh);
    std::vector<float> t(n);
    for (int i = 0; i < n; ++i) t[i] = x[i] * sign[i] * f;
    for (int j = 0; j < nq; ++j) hadamard(t.data() + (size_t)j * nh);
    memset(out, 0, (size_t)n * 4);
    for (int i = 0; i < nq; ++i)
      for (int j = 0; j < nq; ++j) {
        const float c = q[i * nq + j];
        for (int b = 0; b < nh; ++b) out[i * nh + b] += c * t[(size_t)j * nh + b];
      }
  }
};

// ---------------------------------------------------------------- a converted GGUF's matrices, row by row
class Reader {
 public:
  explicit Reader(const GgufFile& f) : f_(f) {
    const int64_t l = f.get_int("neutrino.layout", 0);
    if (l != kLayout)
      throw std::runtime_error(f.path + (l <= 0 ? ": not a converted Neutrino-2 file (no neutrino.layout)"
                                                : ": Neutrino-2 layout " + std::to_string(l) + ", this version reads " +
                                                      std::to_string(kLayout) + ": convert the .weights file again"));
    exp_book_ = book("neutrino.expert_codebook"), voc_book_ = book("neutrino.vocab_codebook");
    for (int b = 3; b <= 5; ++b) lev_[b] = f32("neutrino.levels_" + std::to_string(b), (size_t)1 << b);
  }
  Rotation rotation(const std::string& p) const {
    const GgufTensor &s = f_.get(p + ".rot_sign"), &q = f_.get(p + ".rot_q");
    Rotation r;
    r.set(f32(s.name, s.nelements()), f32(q.name, q.nelements()));
    return r;
  }
  // Row `row` of expert e of layer il, unrotated by rot (blk.N.ffn_{gate_up,down}_exps's)
  void expert_row(const std::string& p, int e, int row, const Rotation& rot, float* out) const {
    const GgufTensor &ix = f_.get(p + ".tc_index"), &sc = f_.get(p + ".tc_scale"), &d = f_.get(p + ".tc_data");
    if (e < 0 || ix.dims.size() != 2 || (uint64_t)e >= ix.dims[1]) throw std::runtime_error("neutrino: " + p
        + ": expert " + std::to_string(e) + " out of range");
    int32_t first, rate;
    memcpy(&first, ix.data + (size_t)e * 8, 4), memcpy(&rate, ix.data + (size_t)e * 8 + 4, 4);
    check_rate(rate);
    const int rows = (int)sc.dims[0];
    const int tpr = rot.n / kTile;
    if (row < 0 || row >= rows || first < 0 ||
        (uint64_t)first + (uint64_t)rows * tpr * tile_words(rate) > d.nelements())
      throw std::runtime_error("neutrino: " + p + ": expert " + std::to_string(e) + " out of range");
    tc_row(words<uint16_t>(d) + first, row, rate, tpr, exp_book_, half(sc, (size_t)e * rows + row), rot, out);
  }
  // Row `row` of an attention matrix p (blk.N.attn_q ...)
  void attn_row(const std::string& p, int row, const Rotation& rot, float* out) const {
    nf_row(p + ".nf_data", p + ".nf_scale", row, rot, out);
    if (!f_.find(p + ".lr_a")) return;
    const GgufTensor &a = f_.get(p + ".lr_a"), &b = f_.get(p + ".lr_b");  // (the correction, outside the rotation)
    const int rk = (int)a.dims[0];
    for (int k = 0; k < rk; ++k) {
      const float c = half(a, (size_t)row * rk + k);
      for (int j = 0; j < rot.n; ++j) out[j] += c * half(b, (size_t)k * rot.n + j);
    }
  }
  // A token's row of p = "token_embd" or "output"
  void vocab_row(const std::string& p, int token, const Rotation& rot, float* out) const {
    const GgufTensor& pos = f_.get(p + ".row");
    if (token < 0 || (uint64_t)token >= pos.nelements()) throw std::runtime_error("neutrino: token "
        + std::to_string(token));
    int32_t r;
    memcpy(&r, pos.data + (size_t)token * 4, 4);
    const int n4 = (int)(f_.get(p + ".q4_data").dims[2] * kLanes), n3 = (int)(f_.get(p + ".q3_data").dims[2] * kLanes);
    const GgufTensor &t = f_.get(p + ".tc_data"), &ts = f_.get(p + ".tc_scale");
    const int nt = (int)ts.nelements();
    if (r < n4) return nf_row(p + ".q4_data", p + ".q4_scale", r, rot, out);
    if ((r -= n4) < n3) return nf_row(p + ".q3_data", p + ".q3_scale", r, rot, out);
    if ((r -= n3) < nt) {
      const int rate = (int)f_.get_int("neutrino." + p + ".tc_rate");
      check_rate(rate);
      return tc_row(words<uint16_t>(t), r, rate, rot.n / kTile, voc_book_, half(ts, r), rot, out);
    }
    const GgufTensor& raw = f_.get(p + ".raw");
    dequant_row(raw.type, raw.data + (size_t)(r - nt) * rot.n * 2, rot.n, out);
  }

 private:
  const GgufFile& f_;
  const int8_t *exp_book_, *voc_book_;
  std::vector<float> lev_[6];
  const int8_t* book(const std::string& name) const {
    const GgufTensor& t = f_.get(name);
    if (t.type != GGML_I8 || t.nbytes != 4096) throw std::runtime_error("neutrino: unexpected " + name);
    return (const int8_t*)t.data;
  }
  template <typename T> static const T* words(const GgufTensor& t) {
    static_assert(sizeof(T) == 2);
    if (t.type != GGML_I16) throw std::runtime_error("neutrino: unexpected type of " + t.name);
    return (const T*)t.data;
  }
  static float half(const GgufTensor& t, size_t i) {
    uint16_t h;
    memcpy(&h, t.data + i * 2, 2);
    return fp16_to_f32(h);
  }
  std::vector<float> f32(const std::string& name, size_t n) const {
    const GgufTensor& t = f_.get(name);
    if (t.nelements() != n || t.type != GGML_F32) throw std::runtime_error("neutrino: unexpected " + name);
    std::vector<float> v(n);
    memcpy(v.data(), t.data, n * 4);
    return v;
  }
  static void tc_row(const uint16_t* d, int row, int rate, int tpr, const int8_t* book, float scale,
      const Rotation& rot, float* out) {
    const int nw = tile_words(rate);
    uint16_t w[72];
    int8_t v[kTile];
    std::vector<float> x(rot.n);
    const uint16_t* base = d + (size_t)(row / kLanes) * tpr * nw * kLanes + row % kLanes;
    for (int t = 0; t < tpr; ++t) {
      for (int i = 0; i < nw; ++i) w[i] = base[(size_t)(t * nw + i) * kLanes];
      decode_tile(w, rate, book, v);
      for (int i = 0; i < kTile; ++i) x[(size_t)t * kTile + i] = v[i] * (scale / kBookScale);
    }
    rot.undo(x.data(), out);
  }
  void nf_row(const std::string& data, const std::string& scale, int row, const Rotation& rot, float* out) const {
    const GgufTensor &d = f_.get(data), &s = f_.get(scale);  // ([32, words a row, rows / 32], [32, groups, rows / 32])
    const int nw = (int)d.dims[1], ng = (int)s.dims[1], bits = nw * 16 / rot.n, g = rot.n / ng;
    if (bits < 3 || bits > 5 || bits * rot.n != nw * 16 || (uint64_t)row >= d.dims[2] * kLanes || d.dims[2] !=
        s.dims[2])
      throw std::runtime_error("neutrino: unexpected shape of " + data);
    const uint16_t* base = words<uint16_t>(d) + (size_t)(row / kLanes) * nw * kLanes + row % kLanes;
    std::vector<float> x(rot.n);
    for (int i = 0; i < rot.n; ++i)
      x[i] = lev_[bits][code_at([&](int k) { return base[(size_t)k * kLanes]; }, bits, i)] *
             half(s, ((size_t)(row / kLanes) * ng + i / g) * kLanes + row % kLanes);
    rot.undo(x.data(), out);
  }
};

}  // namespace neutrino
