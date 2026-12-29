// Gyro's block-Hadamard rotation (the Gyro specification 1.1, section 8; docs/gyro-plan.md 5.1 and 5.3): the GGUF keys
// prism.hadamard.*, read and checked as the specification asks, and the transform on the CPU (the f32 reference, the
// tests). A listed tensor stores each row w as w' = H_b (s * w), block by block along its input dimension (ne[0]),
// with H_b the normalized Sylvester-Walsh-Hadamard matrix and s a +-1 vector for that input width; a runtime rotates
// the matmul input the same way, x' = H_b (s * x), and w' . x' = w . x.
// Also agention.trellis.state_bits, which a file with trellis tensors must declare as 15 (section 9).
#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gguf.h"

// v <- H_b v on every b-wide slice of v[0 .. n) (b a power of two dividing n): the in-place butterfly, then 1 / sqrt(b)
inline void tq_fwht(float* v, int64_t n, int b) {
  const float scale = 1.0f / std::sqrt((float)b);
  for (int64_t o = 0; o < n; o += b) {
    float* x = v + o;
    for (int len = 1; len < b; len <<= 1)
      for (int i = 0; i < b; i += len << 1)
        for (int j = i; j < i + len; ++j) {
          const float a = x[j], c = x[j + len];
          x[j] = a + c;
          x[j + len] = a - c;
        }
    for (int j = 0; j < b; ++j) x[j] *= scale;
  }
}
// x <- H_b (s * x): what a runtime applies to a rotated weight's input (s: n values of +-1, or nullptr for all +1)
inline void tq_rotate(float* x, int64_t n, int b, const int8_t* s) {
  if (s)
    for (int64_t i = 0; i < n; ++i)
      if (s[i] < 0) x[i] = -x[i];
  tq_fwht(x, n, b);
}
// w <- s * (H_b w): the inverse (H_b is its own inverse), a stored row back in the plain basis
inline void tq_unrotate(float* w, int64_t n, int b, const int8_t* s) {
  tq_fwht(w, n, b);
  if (s)
    for (int64_t i = 0; i < n; ++i)
      if (s[i] < 0) w[i] = -w[i];
}

// A file's rotation: which tensors are stored rotated, the block size and a sign vector per input width.
struct TqRotation {
  int block = 0;                                         // 0: the file declares no rotation
  std::unordered_map<int64_t, std::vector<int8_t>> signs;  // input width -> its +-1 vector (empty: all +1, "identity")
  std::unordered_set<std::string> names;                 // the tensors stored rotated
  bool on() const { return block > 0; }
  bool rotated(const std::string& tensor) const { return names.count(tensor) > 0; }
  // the sign vector for a rotated tensor of input width w (nullptr: all +1)
  const int8_t* sign(int64_t w) const {
    auto it = signs.find(w);
    if (it == signs.end()) throw std::runtime_error("prism.hadamard: no sign vector for input width "
        + std::to_string(w));
    return it->second.empty() ? nullptr : it->second.data();
  }

  // Reads and checks the keys (section 8.3): version 1, a power-of-two block size dividing ne[0] of every listed
  // tensor, the one transform and axis defined, sign mode "explicit" (a vector per width, distinct widths, multiples of
  // the block, values +-1, their lengths summing to the values given) or "identity". Every listed tensor must be in the
  // file and its width must have a vector. Refused with the key's name: anything else, and the keys of section 8.4
  // (inverse_weight_names, tied_output, gdn_v_grouped), which Gyro's released files do not use and this engine does not
  // implement.
  static TqRotation read(const GgufFile& f) {
    TqRotation r;
    if (!f.has("prism.hadamard.version") && !f.has("prism.hadamard.weight_names")) return r;
    auto bad = [](const std::string& what) { throw std::runtime_error("prism.hadamard: " + what); };
    if (f.get_int("prism.hadamard.version", -1) != 1)
      bad("version " + std::to_string(f.get_int("prism.hadamard.version", -1)) + " (only 1 is read)");
    for (const char* k : {"prism.hadamard.inverse_weight_names", "prism.hadamard.tied_output",
        "prism.hadamard.gdn_v_grouped"})
      if (f.has(k)) bad(std::string(k + 15) + " is not supported (Gyro-S does not use it)");
    const int64_t b = f.get_int("prism.hadamard.block_size", 0);
    if (b < 1 || b > (1 << 20) || (b & (b - 1))) bad("block_size " + std::to_string(b) + " (a power of two)");
    if (f.get_str("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard")
      bad("transform '" + f.get_str("prism.hadamard.transform") + "'");
    if (f.get_str("prism.hadamard.axis") != "input-last-dimension") bad("axis '" + f.get_str("prism.hadamard.axis")
        + "'");
    const std::string mode = f.get_str("prism.hadamard.sign_mode");
    const auto* widths = f.get_ints("prism.hadamard.sign_widths");
    const auto* values = f.get_ints("prism.hadamard.sign_values");
    if (mode == "explicit") {
      if (!widths || !values || widths->empty()) bad("sign_mode explicit without sign_widths / sign_values");
      size_t at = 0;
      for (int64_t w : *widths) {
        if (w <= 0 || w % b) bad("sign width " + std::to_string(w) + " (a positive multiple of the block size)");
        if (r.signs.count(w)) bad("sign width " + std::to_string(w) + " given twice");
        if ((uint64_t)w > values->size() - at) bad("sign_values shorter than the sum of sign_widths");
        std::vector<int8_t> s((size_t)w);
        for (size_t i = 0; i < (size_t)w; ++i) {
          const int64_t v = (*values)[at + i];
          if (v != 1 && v != -1) bad("sign value " + std::to_string(v) + " (only +1 and -1)");
          s[i] = (int8_t)v;
        }
        at += (size_t)w;
        r.signs[w] = std::move(s);
      }
      if (at != values->size()) bad("sign_values longer than the sum of sign_widths");
    } else if (mode == "identity") {
      if (widths || values) bad("sign_mode identity with sign keys");
    } else {
      bad("sign_mode '" + mode + "'");
    }
    const auto* names = f.get_strs("prism.hadamard.weight_names");
    if (!names || names->empty()) bad("weight_names missing or empty");
    for (const std::string& n : *names) {
      const GgufTensor* t = f.find(n);
      if (!t) bad("listed tensor " + n + " is not in the file");
      const int64_t w = t->dims.empty() ? 0 : (int64_t)t->dims[0];
      if (w <= 0 || w % b) bad(n + ": input width " + std::to_string(w) + " is not a multiple of the block size");
      if (mode == "explicit" && !r.signs.count(w)) bad(n + ": no sign vector for input width " + std::to_string(w));
      if (mode == "identity") r.signs.emplace(w, std::vector<int8_t>());
      r.names.insert(n);
    }
    r.block = (int)b;
    return r;
  }
};

// A file with any trellis tensor must declare agention.trellis.state_bits = 15 (section 9); throws otherwise.
inline void tq_check_file(const GgufFile& f) {
  bool any = false;
  for (const GgufTensor& t : f.tensors) any = any || ggml_is_tq(t.type);
  if (!any) return;
  const int64_t sb = f.get_int("agention.trellis.state_bits", -1);
  if (sb != 15)
    throw std::runtime_error("agention.trellis.state_bits is " + (sb < 0 ? std::string("missing")
        : std::to_string(sb)) +
                             ": trellis tensors need 15 (the Gyro specification 1.1, section 9)");
}
