// Converts Neutrino-2 (Fermion Research's compressed Inkling 2 Mini, neutrino-2-server.weights) into a GGUF. The
// container, the tensors and the keys it writes: docs/neutrino2.md; the codes: src/neutrino.h.
//
// usage: convert_neutrino <neutrino-2-server.weights> <out.gguf> --rotations <file> --tokenizer <tokenizer.json>
//                         --chat-template <chat_template.jinja>
//          keeps the compressed weights bit for bit (their words in another order) and checks the written file against
//          the source, byte for byte
//        convert_neutrino --draft <neutrino-2-draft-server.weights> <out.gguf>
//          the release's draft head (a repository of its own, FermionResearch/Neutrino-2-Draft), its 4-bit codes as
//          they are, for speculative decoding: runz --dspark, serverz --dspark
//        convert_neutrino --unpack <converted.gguf> <out.gguf>
//          writes the same weights as plain 8-bit tensors (Q8_0), about 28 GB: a GGUF for the ordinary Inkling 2 code,
//          the reference that the kernels for the compressed form are compared with
//
// --rotations: neutrino-2-mac.weights, or only its first 5 MB. The server file holds its matrices rotated and names the
// rotations without giving them; the Mac file of the same release has them as plain numbers at its start.
// Nothing is downloaded. The weights stay under the Fermion Community License 1.1, the converted file too.
// (written to <out.gguf>.tmp, then renamed)
#include "../src/log.h"
#include "../zero/gguf_pack.h"
#include "../src/json.h"
#include "../src/neutrino.h"
#include "../src/pbkdf2.h"
#include "../src/quants.h"
#include "inflate.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ncv {

using Bytes = std::vector<uint8_t>;
namespace nt = neutrino;
[[noreturn]] inline void fail(const std::string& msg) { throw std::runtime_error(msg); }

constexpr int kLayers = 24, kE = 2304, kF = 1152, kExperts = 128, kTokens = 200058, kVocab = 201024;
constexpr int kLoopStart = 6, kLoopEnd = 18;

// f(i) for i in 0..n-1 on all cores; the first exception is thrown after the loop (none may leave an OpenMP region)
template <typename Fn> inline void parallel(int n, Fn&& f) {
  std::atomic<bool> bad{false};
  std::string err;
  std::mutex m;
#pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < n; ++i) {
    if (bad.load()) continue;
    try {
      f(i);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> g(m);
      if (!bad.exchange(true)) err = e.what();
    }
  }
  if (bad) fail(err);
}

inline std::string read_file(const std::string& path) {
  FILE* f = plat::fopen_path(std::filesystem::path(path), "rb");
  if (!f) fail("cannot open " + path);
  std::string s;
  std::vector<char> buf(1 << 20);
  size_t n;
  while ((n = fread(buf.data(), 1, buf.size(), f)) > 0) s.append(buf.data(), n);
  const bool err = ferror(f) != 0;
  fclose(f);
  if (err) fail("cannot read " + path);
  return s;
}
inline std::string hex(const uint8_t* p, size_t n) {
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    char b[3];
    snprintf(b, sizeof b, "%02x", p[i]);
    s += b;
  }
  return s;
}
inline std::string sha256(const uint8_t* p, size_t n) {
  pbkdf2::Sha256 s;
  uint8_t d[32];
  s.add(p, n);
  s.finish(d);
  return hex(d, 32);
}

// ---------------------------------------------------------------- neutrino-2-server.weights
// "FERMV510", the manifest's length (u32), its SHA-256, the manifest (JSON in a zlib stream), then every entry's bytes
// in the manifest's order. An entry: [[scope, name, kind, type, shape or value], bytes, SHA-256]
struct Entry {
  const uint8_t* data = nullptr;
  size_t n = 0;
  std::string kind, dtype, sha;
  Json meta, value;  // (meta: [3] where it is an object; value: [4])
  mutable std::atomic<bool> used{false};
};

class Weights {
 public:
  explicit Weights(const std::string& path) : path_(path) {
    uint64_t size = 0;
    if (!fm_.open(path.c_str()) || !fm_.size(size)) fail("cannot open " + path);
    if (size < 44) fail(path + ": too short (" + std::to_string(size) + " bytes): is the download finished?");
    if (fm_.map() != 0) fail("cannot map " + path);
    const uint8_t* b = fm_.data();
    if (!memcmp(b, "FV51MAC1", 8)) fail(path + " is the Mac file: this program reads neutrino-2-server.weights");
    if (memcmp(b, "FERMV510", 8)) fail(path + ": not a neutrino-2-server.weights (no FERMV510 at its start)");
    uint32_t n;
    memcpy(&n, b + 8, 4);
    if (n > size - 44) fail(path + ": its table of contents is cut off: is the download finished?");
    id = hex(b + 12, 32);
    if (sha256(b + 44, n) != id) fail(path + ": its table of contents is damaged (SHA-256)");
    std::string js;
    if (!infl::zlib(std::string((const char*)b + 44, n), js)) fail(path + ": cannot unpack its table of contents");
    const Json man = Json::parse(js);
    if (man["format"].str() != "fermion_v51_wire_v1") fail(path + ": format \"" + man["format"].str()
        + "\", fermion_v51_wire_v1 expected");
    const uint64_t total = (uint64_t)man["total_bytes"].as_int(-1);
    if (total != size)
      fail(path + ": " + std::to_string(size) + " bytes, " + std::to_string(total)
          + " expected: is the download finished?");
    uint64_t pos = (uint64_t)man["header_bytes"].as_int(-1);
    if (pos < 44 + (uint64_t)n || pos > size) fail(path + ": unexpected header size");
    for (const Json& j : man["entries"].items()) {
      const Json& d = j[0];
      const std::string key = d[0].str() + "|" + d[1].str();
      const int64_t len = j[1].as_int(-1);
      if (len < 0 || (uint64_t)len > size - pos) fail(path + ": entry " + key + " is outside the file");
      auto [it, fresh] = e_.try_emplace(key);
      if (!fresh) fail(path + ": entry " + key + " twice");
      Entry& e = it->second;
      e.data = b + pos, e.n = (size_t)len;
      e.kind = d[2].str(), e.sha = j[2].str();
      if (d[3].is_object()) e.meta = d[3];
      else e.dtype = d[3].str();
      e.value = d[4];
      pos += (uint64_t)len;
    }
    if (pos != size) fail(path + ": " + std::to_string(size - pos) + " bytes after the last entry");
  }
  // every entry's SHA-256 against the manifest's
  void check() const {
    std::vector<std::pair<const std::string*, const Entry*>> v;
    for (const auto& [k, e] : e_)
      if (e.n) v.push_back({&k, &e});
    parallel((int)v.size(), [&](int i) {
      if (sha256(v[i].second->data, v[i].second->n) != v[i].second->sha)
        fail(path_ + ": entry " + *v[i].first + " is damaged (SHA-256): download the file again");
    });
  }
  bool has(const std::string& key) const { return e_.count(key) != 0; }
  const Entry& get(const std::string& key) const {
    auto it = e_.find(key);
    if (it == e_.end()) fail(path_ + ": no entry " + key);
    it->second.used = true;
    return it->second;
  }
  const Entry& array(const std::string& key, const char* dtype, size_t bytes) const {
    const Entry& e = get(key);
    if (e.kind != "array" || e.dtype != dtype || e.n != bytes)
      fail(path_ + ": entry " + key + " is " + e.kind + " " + e.dtype + ", " + std::to_string(e.n) + " bytes; " + dtype
          + ", " + std::to_string(bytes) + " bytes expected");
    return e;
  }
  int64_t num(const std::string& key) const {
    const Entry& e = get(key);
    if (e.kind != "const" || !e.value.is_number()) fail(path_ + ": entry " + key + ": a number expected");
    return e.value.as_int();
  }
  void expect(const std::string& key, const std::string& want) const {
    const Entry& e = get(key);
    if (e.kind != "const" || e.value.str() != want) fail(path_ + ": entry " + key + " is \"" + e.value.str() + "\", \""
        + want + "\" expected");
  }
  std::vector<std::string> unused() const {
    std::vector<std::string> v;
    for (const auto& [k, e] : e_)
      if (!e.used) v.push_back(k);
    return v;
  }
  const std::map<std::string, Entry>& entries() const { return e_; }
  std::string id;  // (the manifest's SHA-256: names the release)

 private:
  std::string path_;
  plat::FileMap fm_;
  std::map<std::string, Entry> e_;
};

// ---------------------------------------------------------------- the rotations, from the start of
// neutrino-2-mac.weights "FV51MAC1", the length of a JSON list (u32 at 8), the list at 16; a tensor at its own offset
// in the file
class Rotations {
 public:
  explicit Rotations(const std::string& path) : path_(path) {
    uint64_t size = 0;
    if (!fm_.open(path.c_str()) || !fm_.size(size) || size < 16) fail("cannot open " + path);
    if (fm_.map() != 0) fail("cannot map " + path);
    b_ = fm_.data(), size_ = size;
    if (memcmp(b_, "FV51MAC1", 8)) fail(path + ": not (the start of) neutrino-2-mac.weights");
    uint32_t n;
    memcpy(&n, b_ + 8, 4);
    if (n > size - 16) fail(path + ": its table of contents is cut off (the file's first 5 MB are needed)");
    const Json j = Json::parse(std::string((const char*)b_ + 16, n));
    for (const Json& e : j["entries"].items()) e_[e["name"].str()] = {(uint64_t)e["offset"].as_int(-1),
        (uint64_t)e["nbytes"].as_int(-1), e["dtype"].str()};
  }
  // (`scope`.sg.`name` and .Q., or `scope`.sg and .Q with no name)
  nt::Rotation get(const std::string& scope, const std::string& name, int n) const {
    const std::string tail = name.empty() ? "" : "." + name;
    nt::Rotation r;
    r.set(f32(scope + ".sg" + tail), f32(scope + ".Q" + tail));
    if (r.n != n) fail(path_ + ": rotation " + scope + tail + " is for " + std::to_string(r.n) + " columns, "
        + std::to_string(n) + " expected");
    return r;
  }

 private:
  struct At { uint64_t off, n; std::string dtype; };
  std::string path_;
  plat::FileMap fm_;
  const uint8_t* b_ = nullptr;
  uint64_t size_ = 0;
  std::map<std::string, At> e_;
  std::vector<float> f32(const std::string& name) const {
    auto it = e_.find(name);
    if (it == e_.end()) fail(path_ + ": no tensor " + name);
    const At& a = it->second;
    if (a.dtype != "<f4" || a.n % 4 || a.n > (1u << 20)) fail(path_ + ": unexpected tensor " + name);
    if (a.off > size_ || a.n > size_ - a.off) fail(path_ + " ends before " + name
        + ": the first 5 MB of neutrino-2-mac.weights are needed");
    std::vector<float> v(a.n / 4);
    memcpy(v.data(), b_ + a.off, a.n);
    return v;
  }
};

// ---------------------------------------------------------------- the output
struct Kv {
  std::string key;
  uint32_t type, etype;
  GgufValue value;
};
inline Kv kv_str(const std::string& k, const std::string& s) { return {k, 8, 0, GgufValue(s)}; }
inline Kv kv_u32(const std::string& k, int64_t v) { return {k, 4, 0, GgufValue(v)}; }
inline Kv kv_f32(const std::string& k, double v) { return {k, 6, 0, GgufValue(v)}; }
inline Kv kv_bool(const std::string& k, bool v) { return {k, 7, 0, GgufValue(v)}; }
inline Kv kv_arr(const std::string& k, uint32_t et, std::vector<int64_t> v) { return {k, 9, et,
    GgufValue(std::move(v))}; }

struct Plan {
  std::string name;
  std::vector<uint64_t> dims;  // (ne0 first)
  uint32_t type;
  uint64_t nbytes;
  std::function<Bytes()> make;
};
struct Plans {
  std::vector<Plan> v;
  void add(const std::string& name, std::vector<uint64_t> dims, uint32_t type, std::function<Bytes()> make) {
    int blk = 1, bytes = 0;
    ggml_block_info(type, blk, bytes);
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    v.push_back({name, std::move(dims), type, n / blk * bytes, std::move(make)});
  }
};
template <typename T> inline Bytes to_bytes(const std::vector<T>& v) {
  Bytes b(v.size() * sizeof(T));
  if (!b.empty()) memcpy(b.data(), v.data(), b.size());
  return b;
}

// Writes the file and checks it with check(tmp) before it takes its name
inline void write_gguf(const std::string& out, const std::vector<Kv>& kv, const Plans& plans,
    const std::function<void(const std::string&)>& check) {
  const auto t0 = std::chrono::steady_clock::now();
  auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  constexpr uint64_t kAlign = 32;
  uint64_t total = 0;
  for (const Plan& p : plans.v) total += (p.nbytes + kAlign - 1) / kAlign * kAlign;
  const std::string tmp = out + ".tmp";
  XBuildStopGuard stop_guard;  // (Ctrl+C: the .tmp removed first)
  plat::KeepAwake awake;
  const plat::BuildLock lock(tmp + ".lock");
  drop_stale_tmp(tmp, lock);
  need_free_space(out, total + (32ull << 20), "the converted model");
  try {
    zpack::Writer f(tmp);
    f.put<uint32_t>(0x46554747);  // "GGUF"
    f.put<uint32_t>(3);
    f.put<uint64_t>(plans.v.size());
    f.put<uint64_t>(kv.size());
    for (const Kv& e : kv) zpack::put_kv(f, e.key, e.type, e.etype, e.value);
    uint64_t off = 0;
    for (const Plan& t : plans.v) {
      f.str(t.name);
      f.put<uint32_t>((uint32_t)t.dims.size());
      for (uint64_t d : t.dims) f.put<uint64_t>(d);
      f.put<uint32_t>(t.type);
      f.put<uint64_t>(off);
      off += (t.nbytes + kAlign - 1) / kAlign * kAlign;
    }
    f.pad(kAlign);
    const uint64_t data0 = f.pos();
    double said = 0;
    for (const Plan& t : plans.v) {
      XBuildStopGuard::check("the conversion to " + out);
      const Bytes b = t.make();
      if (b.size() != t.nbytes) fail(t.name + ": " + std::to_string(b.size()) + " bytes, expected "
          + std::to_string(t.nbytes));
      f.put(b.data(), b.size());
      f.pad(kAlign);
      if (seconds() - said > 5) {
        said = seconds();
        printf("  %.2f of %.2f GB, %.0f s\n", (f.pos() - data0) / 1e9, total / 1e9, said);
        fflush(stdout);
      }
    }
    if (f.pos() - data0 != off) fail("internal error: data size");
    f.close();
    printf("written in %.0f s, checking\n", seconds());
    fflush(stdout);
    check(tmp);
    if (!plat::replace_file(tmp.c_str(), out.c_str()))
      fail("cannot rename " + tmp + " to " + out + " (error " + std::to_string(plat::last_error()) + ")");
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove(std::filesystem::path(tmp), ec);
    throw;
  }
  printf("wrote %s: %zu tensors, %.2f GB, %.0f s\n", out.c_str(), plans.v.size(), total / 1e9, seconds());
}

// ---------------------------------------------------------------- the matrices
struct Attn { const char *src, *dst; int rows, cols; };
const Attn kAttn[6] = {{"self_attn.q_proj.linear", "attn_q", 3072, kE},
                       {"self_attn.k_proj.linear", "attn_k", 1024, kE},
                       {"self_attn.v_proj.linear", "attn_v", 1024, kE},
                       {"self_attn.o_proj.linear", "attn_output", kE, 3072},
                       {"self_attn.o_proj.gate_proj", "attn_gate", 3072, kE},
                       {"self_attn.relative_position_bias.linear", "attn_rel", 384, kE}};
struct Side { const char *src, *dst; int cols; };
const Side kSide[2] = {{"gu", "ffn_gate_up_exps", kE}, {"dn", "ffn_down_exps", kF}};
inline std::string layer2(int il) { return (il < 10 ? "L0" : "L") + std::to_string(il); }
inline std::string blk(int il) { return "blk." + std::to_string(il) + "."; }

// Rows of tiles as the file has them -> the GGUF's words (a last block of fewer rows: zeros in the other places)
inline size_t tiles_words(int rows, int tpr, int rate) {
  return (size_t)nt::padded_rows(rows, nt::kLanes) * tpr * nt::tile_words(rate);
}
inline void pack_tiles(const uint8_t* src, int rows, int tpr, int rate, uint16_t* dst) {
  const int nw = nt::tile_words(rate), tb = nt::tile_bytes(rate);
  std::vector<uint16_t> w((size_t)rows * tpr * nw);
  for (size_t t = 0; t < (size_t)rows * tpr; ++t) nt::tile_to_words(src + t * tb, rate, w.data() + t * nw);
  nt::interleave(w.data(), rows, tpr * nw, dst, nt::kLanes);
}
// ... and back, compared with the file's
inline bool same_tiles(const uint8_t* src, int rows, int tpr, int rate, const uint16_t* words) {
  const int nw = nt::tile_words(rate), tb = nt::tile_bytes(rate);
  std::vector<uint16_t> w((size_t)rows * tpr * nw);
  nt::deinterleave(words, rows, tpr * nw, w.data(), nt::kLanes);
  uint8_t t[144];
  for (size_t i = 0; i < (size_t)rows * tpr; ++i) {
    nt::words_to_tile(w.data() + i * nw, rate, t);
    if (memcmp(t, src + i * tb, tb)) return false;
  }
  return true;
}
template <typename T> inline Bytes interleaved(const uint8_t* src, int rows, int words) {
  std::vector<T> a((size_t)rows * words), b(a.size());
  memcpy(a.data(), src, a.size() * sizeof(T));
  nt::interleave(a.data(), rows, words, b.data());
  return to_bytes(b);
}
template <typename T> inline bool same_interleaved(const uint8_t* src, int rows, int words, const GgufTensor& t) {
  std::vector<T> a((size_t)rows * words), b(a.size());
  if (t.nbytes != a.size() * sizeof(T)) return false;
  memcpy(a.data(), t.data, t.nbytes);
  nt::deinterleave(a.data(), rows, words, b.data());
  return !memcmp(b.data(), src, t.nbytes);
}

// The experts of one layer and side: where each one's tiles are in the file and in the GGUF's words
struct ExpertSet {
  int cols = 0, tpr = 0;
  int rate[kExperts];
  const uint8_t* src[kExperts];
  size_t first[kExperts], words = 0;
  const uint8_t* alpha = nullptr;
};
inline ExpertSet expert_set(const Weights& w, int il, const Side& s) {
  const std::string p = layer2(il) + "|" + s.src + "::";
  w.expect(p + "kind", "v51_hyb_l16_tb");
  w.expect(p + "cb_kind", "hyb_l16_tb");
  w.expect(p + "rot_mode", "r51");
  const Json& sh = w.get(p + "shape").value;
  if (sh[0].as_int() != kExperts || sh[1].as_int() != kE || sh[2].as_int() != s.cols) fail("entry " + p
      + "shape: unexpected dimensions");
  ExpertSet x;
  x.cols = s.cols, x.tpr = s.cols / nt::kTile;
  const uint8_t* r = w.array(p + "rates", "|i1", kExperts).data;
  int n[9] = {}, k[9] = {};
  for (int e = 0; e < kExperts; ++e) nt::check_rate(x.rate[e] = r[e]), ++n[r[e]];
  const uint8_t* base[9] = {};
  for (int q = 4; q <= 8; ++q)  // (one array per rate, its experts in order)
    if (n[q]) base[q] = w.array(p + "p_r" + std::to_string(q), "|u1", (size_t)n[q] * kE * x.tpr
        * nt::tile_bytes(q)).data;
  for (int e = 0; e < kExperts; ++e) {
    const int q = x.rate[e];
    x.src[e] = base[q] + (size_t)k[q]++ * kE * x.tpr * nt::tile_bytes(q);
    x.first[e] = x.words;
    x.words += tiles_words(kE, x.tpr, q);
  }
  x.alpha = w.array(p + "alpha", "<f2", (size_t)kExperts * kE * 2).data;
  return x;
}

struct AttnSet {
  int rows, cols, bits, group;
  const uint8_t *q, *sc, *a = nullptr, *b = nullptr;
  int words() const { return cols * bits / 16; }
  int groups() const { return cols / group; }
};
constexpr int kLowRank = 32;
inline AttnSet attn_set(const Weights& w, int il, const Attn& at) {
  const std::string p = "L" + std::to_string(il) + "." + at.src + "|";
  w.expect(p + "kind", "v51_nf");
  w.expect(p + "quant_kind", "nf");
  w.expect(p + "rot_mode", "r51");
  const Json& sh = w.get(p + "shape").value;
  if (sh[0].as_int() != at.rows || sh[1].as_int() != at.cols) fail("entry " + p + "shape: unexpected dimensions");
  AttnSet x{at.rows, at.cols, (int)w.num(p + "bits"), (int)w.num(p + "gsize"), nullptr, nullptr};
  if (x.bits < 3 || x.bits > 5 || (x.group != 64 && x.group != 128)) fail("entry " + p + "bits: unexpected value");
  x.q = w.array(p + "q", "|u1", (size_t)x.rows * x.cols * x.bits / 8).data;
  x.sc = w.array(p + "sc", "<f2", (size_t)x.rows * x.groups() * 2).data;
  if (w.has(p + "eora_A")) {
    x.a = w.array(p + "eora_A", "<f2", (size_t)x.rows * kLowRank * 2).data;
    x.b = w.array(p + "eora_B", "<f2", (size_t)x.cols * kLowRank * 2).data;
  }
  return x;
}

struct VocabSet {
  int n4, n3, nt, nraw, rate;
  std::vector<int32_t> row;  // token -> row: the 4-bit rows, the 3-bit ones, the trellis ones, the plain ones
  const uint8_t *q4, *s4, *q3, *s3, *tc, *ts, *raw;
};
inline VocabSet vocab_set(const Weights& w, const std::string& key) {
  const Entry& e = w.get(key + "|vocab_v51");
  const Json& m = e.meta;
  auto I = [&](const char* k) { return (int)m[k].as_clamped(-1, -1, 1 << 30); };
  if (I("NV") != kTokens || I("C") != kE || I("q4_g") != 128 || I("q3_g") != 128 || m["cb_kind"].str() !=
      "hyb_l16_tb" ||
      m["quant_kind"].str() != "nf" || m["rot_mode"].str() != "r51")
    fail("entry " + key + "|vocab_v51: unexpected parameters");
  VocabSet v;
  const int start = I("vb_start");
  v.n4 = I("n_q4"), v.n3 = I("n_q3"), v.nt = I("n_tail"), v.rate = I("tail_r"), v.nraw = kTokens - start;
  nt::check_rate(v.rate);
  if (start < 0 || start > kTokens || start % 4 || v.n4 < 0 || v.n3 < 0 || v.nt < 0 || v.n4 + v.n3 + v.nt != start ||
      v.n4 % nt::kLanes || v.n3 % nt::kLanes || v.nt % nt::kLanes)
    fail("entry " + key + "|vocab_v51: unexpected row counts");
  const uint8_t* p = e.data;
  auto take = [&](size_t n) {
    if (n > (size_t)(e.data + e.n - p)) fail("entry " + key + "|vocab_v51: too short");
    p += n;
    return p - n;
  };
  const uint8_t* tier = take((size_t)start / 4);
  v.q4 = take((size_t)v.n4 * kE * 4 / 8), v.s4 = take((size_t)v.n4 * (kE / 128) * 2);
  v.q3 = take((size_t)v.n3 * kE * 3 / 8), v.s3 = take((size_t)v.n3 * (kE / 128) * 2);
  v.tc = take((size_t)v.nt * (kE / nt::kTile) * nt::tile_bytes(v.rate)), v.ts = take((size_t)v.nt * 2);
  v.raw = take((size_t)v.nraw * kE * 2);
  if (p != e.data + e.n) fail("entry " + key + "|vocab_v51: bytes left over");
  const int base[3] = {0, v.n4, v.n4 + v.n3}, count[3] = {v.n4, v.n3, v.nt};
  int n[3] = {};
  v.row.resize(kTokens);
  for (int i = 0; i < kTokens; ++i) {
    if (i >= start) { v.row[i] = i; continue; }
    const int t = tier[i / 4] >> (2 * (i % 4)) & 3;
    if (t > 2) fail("entry " + key + "|vocab_v51: token " + std::to_string(i) + " of an unknown kind");
    v.row[i] = base[t] + n[t]++;
  }
  for (int t = 0; t < 3; ++t)
    if (n[t] != count[t]) fail("entry " + key + "|vocab_v51: its token kinds do not add up");
  return v;
}

// ---------------------------------------------------------------- the small tensors ("side")
struct Small {
  std::string name;  // (the GGUF's)
  std::vector<uint64_t> dims;
  uint32_t type;
  std::function<Bytes()> make;
};
inline std::vector<Small> small_tensors(const Weights& w) {
  static const std::map<std::string, std::string> top = {
      {"embed_tokens.embed_norm.weight", "token_embd_norm"}, {"final_input.query", "output_res_query"}, {"norm.weight",
          "output_norm"}};
  std::map<std::string, std::string> names = {{"input_layernorm.weight", "attn_norm"},
                                              {"q_input_layernorm.weight", "attn_q_inp_norm"},
                                              {"k_input_layernorm.weight", "attn_k_inp_norm"},
                                              {"v_input_layernorm.weight", "attn_v_inp_norm"},
                                              {"attention_input.query", "attn_res_query"},
                                              {"mlp_input.query", "ffn_res_query"},
                                              {"post_attention_layernorm.weight", "ffn_norm"},
                                              {"mlp.gate.weight", "ffn_gate_inp"},
                                              {"post_attention_convolution.conv1d.weight", "attn_post_conv"},
                                              {"post_mlp_convolution.conv1d.weight", "ffn_post_conv"},
                                              {"self_attn.q_proj.norm.scale", "attn_q_clip"},
                                              {"self_attn.sink_proj.weight", "attn_sink_proj"},
                                              {"self_attn.relative_position_bias.norm.scale", "attn_rel_clip"},
                                              {"self_attn.relative_position_bias.proj", "attn_rel_bias"}};
  for (const char* c : {"k", "v"}) {
    const std::string s = std::string("self_attn.") + c + "_proj.sconv.", d = std::string("attn_") + c + "_conv";
    names[s + "conv1d.weight"] = d, names[s + "static_weight"] = d, names[s + "weight_proj.weight"] = d + "_proj";
  }
  for (const char* c : {"q", "k", "v", "mlp"}) {
    const std::string s = std::string(c) + "_message_gate.", d = std::string("loop_") + (c[0] == 'm' ? "ffn" : c)
        + "_ctrl_";
    names[s + "down_proj.weight"] = d + "down", names[s + "message_gate_proj.weight"] = d + "gain", names[s
        + "forget_gate_proj.weight"] = d + "forget";
  }
  auto ends = [](const std::string& s, const std::string& t) { return s.size() >= t.size() && !s.compare(s.size()
      - t.size(), t.size(), t); };

  std::vector<Small> out;
  for (const auto& [key, unused_e] : w.entries()) {
    (void)unused_e;
    if (key.rfind("side|", 0) != 0) continue;
    const Entry& e = w.get(key);
    const std::string src = key.substr(5), mode = e.meta["mode"].str();
    std::vector<uint64_t> sh;
    uint64_t n = 1;
    for (const Json& d : e.meta["shape"].items()) sh.push_back((uint64_t)d.as_clamped(0, 0, 1 << 24)), n *= sh.back();
    if (sh.empty() || sh.size() > 3 || !n) fail("entry " + key + ": unexpected shape");

    if (mode == "q8_g64") {
      // rows x cols bytes (value + 127), then an f16 scale per 64 values: Q8_0 with every scale twice, nothing rounded
      if (sh.size() != 2 || sh[1] % 64 || e.n != n + n / 64 * 2) fail("entry " + key + ": unexpected 8-bit layout");
      const uint8_t* p = e.data;
      auto it = names.find(src.substr(std::min(src.size(), src.find('.', 7) + 1)));
      if (src.rfind("layers.", 0) != 0 || it == names.end()) fail("entry " + key + ": unknown tensor");
      out.push_back({blk(atoi(src.c_str() + 7)) + it->second + ".weight", {sh[1], sh[0]}, GGML_Q8_0, [p, n, key] {
                       Bytes o((size_t)n / 32 * 34);
                       for (size_t b = 0; b < n / 32; ++b) {
                         memcpy(o.data() + b * 34, p + n + b / 2 * 2, 2);
                         for (int i = 0; i < 32; ++i) {
                           const int v = (int)p[b * 32 + i] - 127;
                           if (v > 127) fail("entry " + key + ": a value over 127");
                           o[b * 34 + 2 + i] = (uint8_t)(int8_t)v;
                         }
                       }
                       return o;
                     }});
      continue;
    }
    const std::string dt = e.meta["dtype"].str();
    const bool bf = dt == "torch.bfloat16";
    if (mode != "native" || (!bf && dt != "torch.float32") || e.n != n * (bf ? 2 : 4)) fail("entry " + key
        + ": unexpected layout");
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) {
      if (bf) { uint16_t h; memcpy(&h, e.data + i * 2, 2); x[i] = bf16_to_f32(h); }
      else memcpy(&x[i], e.data + i * 4, 4);
    }
    auto add = [&](const std::string& name, std::vector<uint64_t> dims, std::vector<float> v) {
      out.push_back({name + ".weight", std::move(dims), GGML_F32, [v = std::move(v)] { return to_bytes(v); }});
    };
    if (src == "message_input.query") {  // ([loop layer][q, k, v, ffn][E])
      if (sh != std::vector<uint64_t>{kLoopEnd - kLoopStart, 4, kE}) fail("entry " + key + ": unexpected shape");
      for (int i = 0; i < kLoopEnd - kLoopStart; ++i)
        add(blk(kLoopStart + i) + "loop_msg_query", {kE, 4}, {x.begin() + (size_t)i * 4 * kE, x.begin() + (size_t)(i
            + 1) * 4 * kE});
      continue;
    }
    if (auto t = top.find(src); t != top.end()) {
      add(t->second, {n}, std::move(x));
      continue;
    }
    const size_t dot = src.find('.', 7);
    const auto it = src.rfind("layers.", 0) == 0 && dot != std::string::npos ? names.find(src.substr(dot + 1))
        : names.end();
    if (it == names.end()) fail("entry " + key + ": unknown tensor");
    const std::string name = blk(atoi(src.c_str() + 7)) + it->second;
    if (ends(src, "conv1d.weight")) {  // ([C, 1, taps])
      if (sh.size() != 3 || sh[1] != 1) fail("entry " + key + ": unexpected shape");
      sh = {sh[0], sh[2]};
    } else if (ends(src, "static_weight") || ends(src, "relative_position_bias.proj")) {
      // (transposed; the global layers' taps [taps, C] are listed from the newest token back, a convolution's from the
      //  oldest on: reversed)
      const bool rev = ends(src, "static_weight");
      if (sh.size() != 2) fail("entry " + key + ": unexpected shape");
      std::vector<float> y(n);
      for (size_t i = 0; i < sh[0]; ++i)
        for (size_t j = 0; j < sh[1]; ++j) y[j * sh[0] + i] = x[(rev ? sh[0] - 1 - i : i) * sh[1] + j];
      x.swap(y);
      std::swap(sh[0], sh[1]);
    }
    if (sh.size() == 1) add(name, {sh[0]}, std::move(x));
    else if (sh.size() == 2) add(name, {sh[1], sh[0]}, std::move(x));
    else fail("entry " + key + ": unexpected shape");
  }
  return out;
}

// ---------------------------------------------------------------- metadata
inline std::vector<Kv> model_keys() {
  const std::string a = "inkling2_loop.";
  std::vector<Kv> kv = {kv_str("general.architecture", "inkling2_loop"),
                        kv_str("general.type", "model"),
                        kv_str("general.name", "Neutrino-2"),
                        kv_str("general.basename", "Neutrino-2"),
                        kv_str("general.organization", "Fermion Research"),
                        kv_str("general.description",
                            "Fermion Research's Neutrino-2 (a compressed Inkling 2 Mini) converted to GGUF by "
                                                      "inferzero. Powered by Neutrino, Fermion Research"),
                        kv_str("general.license", "other"),
                        kv_str("general.license.name", "Fermion Community License 1.1"),
                        kv_str("general.license.link",
                            "https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md")};
  const std::pair<const char*, int> u[] = {{"block_count", kLayers}, {"context_length", 131072}, {"embedding_length",
      kE},
      {"feed_forward_length", kF}, {"expert_count", kExperts}, {"expert_used_count", 8}, {"expert_feed_forward_length",
          kF},
      {"attention.key_length", 128}, {"attention.value_length", 128}, {"attention.key_length_swa", 128},
      {"attention.value_length_swa", 128}, {"vocab_size", kVocab}, {"vocab_size_unpadded", kTokens},
          {"rope.dimension_count", 0},
      {"attention.sliding_window", 1024}, {"shortconv.l_cache", 4}, {"attn_res.block_size", 6},
          {"attention.relative_length", 16},
      {"attention.relative_extent", 1024}, {"attention.log_scale_floor", 8192}, {"loop.start", kLoopStart}, {"loop.end",
          kLoopEnd},
      {"loop.count", 3}, {"loop.gate_rank", 64}};
  for (const auto& [k, v] : u) kv.push_back(kv_u32(a + k, v));
  const std::pair<const char*, double> f[] = {{"attention.layer_norm_rms_epsilon", 1e-6}, {"expert_weights_scale", 8},
      {"activation.situ_beta", 4}, {"activation.situ_linear_beta", 25}, {"final_logit_softcapping", 30},
      {"attention.qk_clip", 22.627416997969522}, {"attention.relative_clip", 8}, {"attention.log_scale_alpha", 0.1}};
  for (const auto& [k, v] : f) kv.push_back(kv_f32(a + k, v));
  std::vector<int64_t> sliding;
  for (int i = 0; i < kLayers; ++i) sliding.push_back(i % 6 != 5);
  kv.push_back(kv_arr(a + "attention.head_count", 4, std::vector<int64_t>(kLayers, 24)));
  kv.push_back(kv_arr(a + "attention.head_count_kv", 4, std::vector<int64_t>(kLayers, 8)));
  kv.push_back(kv_arr(a + "attention.sliding_window_pattern", 7, sliding));
  kv.push_back(kv_bool(a + "loop.varying", false));
  kv.push_back(kv_u32("general.quantization_version", 2));
  return kv;
}
inline void tokenizer_keys(std::vector<Kv>& kv, const std::string& tok_path, const std::string& tpl_path) {
  const Json tj = Json::parse(read_file(tok_path));
  std::vector<std::string> toks(kTokens);
  std::vector<int64_t> types(kTokens, 0);
  auto put = [&](const std::string& t, int64_t id, int type) {
    if (id < 0 || id >= kTokens) fail(tok_path + ": token id " + std::to_string(id) + " outside 0.."
        + std::to_string(kTokens - 1));
    toks[(size_t)id] = t, types[(size_t)id] = type;
  };
  for (const auto& [t, id] : tj["model"]["vocab"].entries()) put(t, id.as_int(-1), 1);
  for (const Json& t : tj["added_tokens"].items()) put(t["content"].str(), t["id"].as_int(-1), t["special"].as_bool()
      ? 3 : 4);
  for (int i = 0; i < kTokens; ++i)
    if (!types[i]) fail(tok_path + ": no token " + std::to_string(i));
  if (toks[200006] != "<|content_model_end_sampling|>") fail(tok_path
      + ": token 200006 is not <|content_model_end_sampling|>, the end of a reply");
  std::vector<std::string> merges;
  for (const Json& m : tj["model"]["merges"].items()) merges.push_back(m.is_string() ? m.str() : m[0].str() + " "
      + m[1].str());
  if (merges.empty()) fail(tok_path + ": no merges");
  printf("tokenizer: %d tokens, %zu merges\n", kTokens, merges.size());
  kv.push_back(kv_str("tokenizer.ggml.model", "gpt2"));
  kv.push_back(kv_str("tokenizer.ggml.pre", "inkling2"));
  kv.push_back({"tokenizer.ggml.tokens", 9, 8, GgufValue(std::move(toks))});
  kv.push_back(kv_arr("tokenizer.ggml.token_type", 5, std::move(types)));
  kv.push_back({"tokenizer.ggml.merges", 9, 8, GgufValue(std::move(merges))});
  kv.push_back(kv_u32("tokenizer.ggml.eos_token_id", 200006));
  kv.push_back(kv_u32("tokenizer.ggml.eot_token_id", 200006));
  kv.push_back(kv_u32("tokenizer.ggml.padding_token_id", 199999));
  kv.push_back(kv_bool("tokenizer.ggml.add_bos_token", false));
  kv.push_back(kv_bool("tokenizer.ggml.add_eos_token", false));
  std::string tpl = read_file(tpl_path);
  if (tpl.find("<|content_text|>") == std::string::npos) fail(tpl_path + ": not Neutrino-2's chat template");
  kv.push_back(kv_str("tokenizer.chat_template", tpl));
}

// ---------------------------------------------------------------- convert
// The written file against the source, byte for byte (the codes and scales put back into the source's order)
inline void check_packed(const Weights& w, const std::string& path, const std::vector<Small>& small) {
  const GgufFile f(path);
  auto bad = [&](const std::string& what) { fail("the converted file differs from the source at " + what
      + ": not used"); };
  auto same = [&](const std::string& name, const uint8_t* p, size_t n) {
    const GgufTensor& t = f.get(name);
    if (t.nbytes != n || memcmp(t.data, p, n)) bad(name);
  };
  for (int il = 0; il < kLayers; ++il) {
    for (const Side& s : kSide) {
      const ExpertSet x = expert_set(w, il, s);
      const std::string p = blk(il) + s.dst;
      const GgufTensor &d = f.get(p + ".tc_data"), &ix = f.get(p + ".tc_index");
      if (d.nbytes != x.words * 2) bad(d.name);
      parallel(kExperts, [&](int e) {
        int32_t v[2];
        memcpy(v, ix.data + (size_t)e * 8, 8);
        if (v[0] != (int32_t)x.first[e] || v[1] != x.rate[e]) bad(ix.name);
        if (!same_tiles(x.src[e], kE, x.tpr, x.rate[e], (const uint16_t*)d.data + v[0])) bad(d.name);
      });
      same(p + ".tc_scale", x.alpha, (size_t)kExperts * kE * 2);
    }
    for (const Attn& a : kAttn) {
      const AttnSet x = attn_set(w, il, a);
      const std::string p = blk(il) + a.dst;
      if (!same_interleaved<uint16_t>(x.q, x.rows, x.words(), f.get(p + ".nf_data"))) bad(p + ".nf_data");
      if (!same_interleaved<uint16_t>(x.sc, x.rows, x.groups(), f.get(p + ".nf_scale"))) bad(p + ".nf_scale");
      if (x.a) same(p + ".lr_a", x.a, (size_t)x.rows * kLowRank * 2), same(p + ".lr_b", x.b, (size_t)x.cols * kLowRank
          * 2);
    }
  }
  for (const auto& n : {std::pair<const char*, const char*>{"embed", "token_embd"}, {"head", "output"}}) {
    const VocabSet v = vocab_set(w, n.first);
    const std::string p = n.second;
    same(p + ".row", (const uint8_t*)v.row.data(), v.row.size() * 4);
    if (!same_interleaved<uint16_t>(v.q4, v.n4, kE * 4 / 16, f.get(p + ".q4_data"))) bad(p + ".q4_data");
    if (!same_interleaved<uint16_t>(v.s4, v.n4, kE / 128, f.get(p + ".q4_scale"))) bad(p + ".q4_scale");
    if (!same_interleaved<uint16_t>(v.q3, v.n3, kE * 3 / 16, f.get(p + ".q3_data"))) bad(p + ".q3_data");
    if (!same_interleaved<uint16_t>(v.s3, v.n3, kE / 128, f.get(p + ".q3_scale"))) bad(p + ".q3_scale");
    const GgufTensor& tc = f.get(p + ".tc_data");
    if (tc.nbytes != tiles_words(v.nt, kE / nt::kTile, v.rate) * 2 ||
        !same_tiles(v.tc, v.nt, kE / nt::kTile, v.rate, (const uint16_t*)tc.data))
      bad(tc.name);
    same(p + ".tc_scale", v.ts, (size_t)v.nt * 2);
    same(p + ".raw", v.raw, (size_t)v.nraw * kE * 2);
  }
  for (const Small& s : small) {
    const Bytes b = s.make();
    same(s.name, b.data(), b.size());
  }
  printf("checked: every code and scale is the source's\n");
}

inline void convert(const std::string& in, const std::string& out, const std::string& rot_path, const std::string& tok,
    const std::string& tpl) {
  const Weights w(in);
  const Rotations rot(rot_path);
  printf("%s: release %.16s, checking its %zu entries\n", in.c_str(), w.id.c_str(), w.entries().size());
  fflush(stdout);
  w.check();

  std::vector<Kv> kv = model_keys();
  kv.push_back(kv_u32("neutrino.layout", nt::kLayout));
  kv.push_back(kv_str("neutrino.source_manifest_sha256", w.id));
  Plans pl;
  auto copy = [](const uint8_t* p, size_t n) { return [p, n] { return Bytes(p, p + n); }; };
  auto add_rot = [&](const std::string& name, const nt::Rotation& r) {
    pl.add(name + ".rot_sign", {(uint64_t)r.n}, GGML_F32, [v = r.sign] { return to_bytes(v); });
    pl.add(name + ".rot_q", {(uint64_t)r.nq, (uint64_t)r.nq}, GGML_F32, [v = r.q] { return to_bytes(v); });
  };
  pl.add("neutrino.expert_codebook", {4, 1024}, GGML_I8, copy(w.array("lut|exp_lut_i8", "|i1", 4096).data, 4096));
  pl.add("neutrino.vocab_codebook", {4, 1024}, GGML_I8, copy(w.array("lut|vocab_lut_i8", "|i1", 4096).data, 4096));
  for (int b = 3; b <= 5; ++b)
    pl.add("neutrino.levels_" + std::to_string(b), {1ull << b}, GGML_F32, [b] { return to_bytes(nt::levels(b)); });

  auto nf = [&](const std::string& data, const std::string& scale, const uint8_t* q, const uint8_t* sc, int rows,
      int words, int groups) {
    const uint64_t L = nt::kLanes, blocks = (uint64_t)rows / L;
    pl.add(data, {L, (uint64_t)words, blocks}, GGML_I16, [=] { return interleaved<uint16_t>(q, rows, words); });
    pl.add(scale, {L, (uint64_t)groups, blocks}, GGML_F16, [=] { return interleaved<uint16_t>(sc, rows, groups); });
  };
  for (const auto& n : {std::pair<const char*, const char*>{"embed", "token_embd"}, {"head", "output"}}) {
    const VocabSet v = vocab_set(w, n.first);
    const std::string p = n.second;
    kv.push_back(kv_u32("neutrino." + p + ".tc_rate", v.rate));
    add_rot(p, rot.get(n.first, "", kE));
    pl.add(p + ".row", {kTokens}, GGML_I32, [r = v.row] { return to_bytes(r); });
    nf(p + ".q4_data", p + ".q4_scale", v.q4, v.s4, v.n4, kE * 4 / 16, kE / 128);
    nf(p + ".q3_data", p + ".q3_scale", v.q3, v.s3, v.n3, kE * 3 / 16, kE / 128);
    const int tpr = kE / nt::kTile, rows = v.nt, rate = v.rate;
    const uint8_t* tc = v.tc;
    pl.add(p + ".tc_data", {(uint64_t)tiles_words(rows, tpr, rate)}, GGML_I16, [=] {
      std::vector<uint16_t> o(tiles_words(rows, tpr, rate));
      pack_tiles(tc, rows, tpr, rate, o.data());
      return to_bytes(o);
    });
    pl.add(p + ".tc_scale", {(uint64_t)rows}, GGML_F16, copy(v.ts, (size_t)rows * 2));
    pl.add(p + ".raw", {kE, (uint64_t)v.nraw}, GGML_BF16, copy(v.raw, (size_t)v.nraw * kE * 2));
  }
  const std::vector<Small> small = small_tensors(w);
  std::multimap<std::string, const Small*> by_layer;  // ("blk.N." or "" -> its tensors)
  for (const Small& s : small) by_layer.insert({s.name.rfind("blk.", 0) == 0 ? s.name.substr(0, s.name.find('.', 4) + 1)
      : "", &s});
  auto add_small = [&](const std::string& key) {
    const auto [a, b] = by_layer.equal_range(key);
    for (auto it = a; it != b; ++it) pl.add(it->second->name, it->second->dims, it->second->type, it->second->make);
  };
  add_small("");
  const uint8_t* bias = w.array("bias|e_score_correction_bias", "<f4", (size_t)kLayers * kExperts * 4).data;
  for (int il = 0; il < kLayers; ++il) {
    const std::string b = blk(il), l = layer2(il);
    add_small(b);
    pl.add(b + "exp_probs_b.bias", {kExperts}, GGML_F32, copy(bias + (size_t)il * kExperts * 4, kExperts * 4));
    add_rot(b + "attn_in", rot.get(l, "attn_in", kE));    // (q, k, v, gate and rel)
    add_rot(b + "attn_out", rot.get(l, "o_in", 3072));    // (attn_output)
    for (const Attn& a : kAttn) {
      const AttnSet x = attn_set(w, il, a);
      const std::string p = b + a.dst;
      nf(p + ".nf_data", p + ".nf_scale", x.q, x.sc, x.rows, x.words(), x.groups());
      if (x.a) {
        pl.add(p + ".lr_a", {kLowRank, (uint64_t)x.rows}, GGML_F16, copy(x.a, (size_t)x.rows * kLowRank * 2));
        pl.add(p + ".lr_b", {(uint64_t)x.cols, kLowRank}, GGML_F16, copy(x.b, (size_t)x.cols * kLowRank * 2));
      }
    }
    for (const Side& s : kSide) {
      const ExpertSet x = expert_set(w, il, s);
      const std::string p = b + s.dst;
      add_rot(p, rot.get(l, s.src, s.cols));
      std::vector<int32_t> ix;
      for (int e = 0; e < kExperts; ++e) ix.push_back((int32_t)x.first[e]), ix.push_back(x.rate[e]);
      pl.add(p + ".tc_index", {2, kExperts}, GGML_I32, [ix] { return to_bytes(ix); });
      pl.add(p + ".tc_scale", {kE, kExperts}, GGML_F16, copy(x.alpha, (size_t)kExperts * kE * 2));
      pl.add(p + ".tc_data", {(uint64_t)x.words}, GGML_I16, [x] {
        Bytes o(x.words * 2);
        parallel(kExperts, [&](int e) { pack_tiles(x.src[e], kE, x.tpr, x.rate[e], (uint16_t*)o.data() + x.first[e]);
            });
        return o;
      });
    }
  }
  // (an entry nothing reads: a part of the model this program does not know, and the output would be wrong in silence)
  if (const auto left = w.unused(); !left.empty()) fail(in + ": " + std::to_string(left.size())
      + " entries not understood, the first: " + left[0]);
  std::set<std::string> seen;
  for (const Plan& p : pl.v)
    if (!seen.insert(p.name).second) fail("internal error: tensor " + p.name + " twice");
  tokenizer_keys(kv, tok, tpl);
  write_gguf(out, kv, pl, [&](const std::string& tmp) { check_packed(w, tmp, small); });
}

// ---------------------------------------------------------------- --draft
// neutrino-2-draft-server.weights: "FERMSPC1", then as the main file: the manifest's length, SHA-256 and zlib stream,
// the tensors' bytes in its order. A transformer of 3 layers over 4 states of the model a token (docs/neutrino2.md)
inline void convert_draft(const std::string& in, const std::string& out) {
  plat::FileMap fm;
  uint64_t size = 0;
  if (!fm.open(in.c_str()) || !fm.size(size) || size < 44 || fm.map() != 0) fail("cannot open " + in);
  const uint8_t* b = fm.data();
  if (memcmp(b, "FERMSPC1", 8)) fail(in + ": not a neutrino-2-draft-server.weights (no FERMSPC1 at its start)");
  uint32_t n;
  memcpy(&n, b + 8, 4);
  if (n > size - 44 || sha256(b + 44, n) != hex(b + 12, 32)) fail(in + ": its table of contents is cut off or damaged");
  std::string js;
  if (!infl::zlib(std::string((const char*)b + 44, n), js)) fail(in + ": cannot unpack its table of contents");
  const Json man = Json::parse(js);
  const Json& c = man["config"];
  auto I = [&](const char* k) { return (int)c[k].as_clamped(-1, -1, 1 << 30); };
  if (man["format"].str() != "fermion_fspec_v1" || c["arch"].str() != "eagle3_v2_nf4_g128_v2" || I("hidden_size") != kE
      || I("num_hidden_layers") != 3 ||
      I("num_attention_heads") != 24 || I("num_key_value_heads") != 8 || I("head_dim") != 128 || I("vocab_size") !=
          kTokens)
    fail(in + ": a draft head this program does not know (" + c["arch"].str() + ")");
  struct T { const uint8_t* p; size_t n; std::string scheme; std::vector<int> sh; bool used = false; };
  std::map<std::string, T> ts;
  uint64_t pos = 44 + (uint64_t)n;
  for (const Json& e : man["entries"].items()) {
    const int64_t len = e["size"].as_int(-1);
    if (len < 0 || (uint64_t)len > size - pos) fail(in + ": entry " + e["name"].str() + " is outside the file");
    T t{b + pos, (size_t)len, e["meta"]["scheme"].str(), {}, false};
    for (const Json& d : e["meta"]["shape"].items()) t.sh.push_back((int)d.as_clamped(0, 0, 1 << 24));
    if (sha256(t.p, t.n) != e["sha256"].str()) fail(in + ": entry " + e["name"].str()
        + " is damaged (SHA-256): download the file again");
    ts[e["name"].str()] = t;
    pos += (uint64_t)len;
  }
  if (pos != size) fail(in + ": " + std::to_string(size - pos) + " bytes after the last entry");
  auto get = [&](const std::string& name) -> const T& {
    auto it = ts.find(name);
    if (it == ts.end()) fail(in + ": no entry " + name);
    it->second.used = true;
    return it->second;
  };
  auto vec = [&](const std::string& name, size_t want) {
    const T& t = get(name);
    std::vector<float> v(want);
    if (t.scheme == "fp32" && t.n == want * 4) memcpy(v.data(), t.p, t.n);
    else if (t.scheme == "bf16" && t.n == want * 2) {
      for (size_t i = 0; i < want; ++i) { uint16_t h; memcpy(&h, t.p + i * 2, 2); v[i] = bf16_to_f32(h); }
    } else fail(in + ": entry " + name + ": unexpected layout");
    return v;
  };
  std::vector<Kv> kv = {kv_str("general.architecture", "neutrino2_draft"), kv_str("general.name",
      "Neutrino-2 draft head"),
                        kv_str("general.description",
                            "Fermion Research's Neutrino-2 draft head converted to GGUF by inferzero. Powered by "
                            "Neutrino, Fermion Research"),
                        kv_str("general.license", "other"), kv_str("general.license.name",
                            "Fermion Community License 1.1"),
                        kv_str("general.license.link",
                            "https://huggingface.co/FermionResearch/Neutrino-2-Draft/blob/main/LICENSE.md"),
                        kv_u32("neutrino.layout", nt::kLayout), kv_u32("neutrino2_draft.block_count", 3),
                            kv_u32("neutrino2_draft.embedding_length", kE),
                        kv_u32("neutrino2_draft.feed_forward_length", I("intermediate_size"))};
  std::vector<int64_t> win, taps;
  for (const Json& x : c["layer_windows"].items()) win.push_back(x.as_int());
  for (const Json& x : c["target_layer_ids"].items()) taps.push_back(x.as_int());
  if (win.size() != 3 || taps != std::vector<int64_t>{17, 29, 41, 48}) fail(in + ": unexpected windows or taps");
  kv.push_back(kv_arr("neutrino2_draft.windows", 4, win)), kv.push_back(kv_arr("neutrino2_draft.taps", 4, taps));
  kv.push_back(kv_f32("neutrino2_draft.rope.freq_base", c["rope_theta"].as_number())),
      kv.push_back(kv_f32("neutrino2_draft.rms_norm_eps", c["rms_norm_eps"].as_number()));
  Plans pl;
  auto f32 = [&](const std::string& name, std::vector<uint64_t> dims, std::vector<float> v) {
    pl.add(name, std::move(dims), GGML_F32, [v = std::move(v)] { return to_bytes(v); });
  };
  auto mul = [](std::vector<float> a, const std::vector<float>& f) { for (size_t i = 0; i < a.size(); ++i) a[i] *= f[i];
      return a; };
  pl.add("neutrino.levels_4", {16}, GGML_F32, [] { return to_bytes(nt::levels(4)); });
  // (factors that only scale a norm's output are put into its weight: the taps' norms into the mixes, the gates into
  //  the norms before them)
  std::vector<float> mix = vec("fuse_ch_weight", 4 * 4 * (size_t)kE);  // ([layer 0..2, the first step's state][tap][E])
  for (int t = 0; t < 4; ++t) {
    const std::vector<float> w = vec("tap_norms." + std::to_string(t) + ".weight", kE);
    for (int l = 0; l < 4; ++l)
      for (int i = 0; i < kE; ++i) mix[((size_t)l * 4 + t) * kE + i] *= w[i];
  }
  f32("ctx_mix", {kE, 4, 4}, std::move(mix));
  f32("step_bias", {kE}, vec("step_bias", kE)), f32("output_norm", {kE}, vec("norm.weight", kE));
  f32("state_norm", {kE}, mul(vec("input_dflare_norm.weight", kE), vec("gate_tgt", kE)));
  f32("rec_norm", {kE}, mul(vec("rec_norm.weight", kE), vec("gate_rec", kE)));
  auto nf = [&](const std::string& src, const std::string& dst, int rows, int cols) {
    const T& t = get(src);
    const size_t q = (size_t)rows * cols / 2, sc = (size_t)rows * (cols / 128) * 2;
    if (t.scheme != "nf4_g128" || t.sh != std::vector<int>{rows, cols} || t.n != q + sc) fail(in + ": entry " + src
        + ": unexpected layout");
    const uint8_t* p = t.p;
    const uint64_t L = nt::kLanes, B = (uint64_t)rows / L;
    pl.add(dst + ".nf_data", {L, (uint64_t)cols / 4, B}, GGML_I16, [=] { return interleaved<uint16_t>(p, rows,
        cols / 4); });
    pl.add(dst + ".nf_scale", {L, (uint64_t)cols / 128, B}, GGML_F16, [=] { return interleaved<uint16_t>(p + q, rows,
        cols / 128); });
  };
  const int ff = I("intermediate_size");
  for (int l = 0; l < 3; ++l) {
    const std::string s = "layers." + std::to_string(l) + ".", d = "blk." + std::to_string(l) + ".";
    f32(d + "attn_norm", {kE}, vec(s + "input_layernorm.weight", kE)), f32(d + "ffn_norm", {kE}, vec(s
        + "post_attention_layernorm.weight", kE));
    f32(d + "ctx_norm", {kE}, vec(s + "dflare_norm.weight", kE));
    for (const auto& x : {std::pair<const char*, const char*>{"q_norm", "attn_q_norm"}, {"k_norm", "attn_k_norm"},
        {"k_norm_ctx", "attn_k_ctx_norm"}})
      f32(d + x.second, {128}, vec(s + "self_attn." + x.first + ".weight", 128));
    nf(s + "self_attn.q_proj.weight", d + "attn_q", 3072, kE), nf(s + "self_attn.k_proj.weight", d + "attn_k", 1024,
        kE);
    nf(s + "self_attn.v_proj.weight", d + "attn_v", 1024, kE), nf(s + "self_attn.o_proj.weight", d + "attn_output", kE,
        3072);
    nf(s + "self_attn.k_proj_ctx.weight", d + "attn_k_ctx", 1024, kE), nf(s + "self_attn.v_proj_ctx.weight", d
        + "attn_v_ctx", 1024, kE);
    nf(s + "mlp.gate_proj.weight", d + "ffn_gate", ff, kE), nf(s + "mlp.up_proj.weight", d + "ffn_up", ff, kE);
    nf(s + "mlp.down_proj.weight", d + "ffn_down", kE, ff);
  }
  // (the confidence head, an estimate of whether a guess is right: kept as it is, its inputs are not documented)
  f32("conf_0", {2307, 128}, vec("conf_head.net.0.weight", 128 * 2307)), f32("conf_0_b", {128},
      vec("conf_head.net.0.bias", 128));
  f32("conf_2", {128}, vec("conf_head.net.2.weight", 128)), f32("conf_2_b", {1}, vec("conf_head.net.2.bias", 1));
  for (const auto& [k, t] : ts)
    if (!t.used) fail(in + ": entry " + k + " not understood");
  write_gguf(out, kv, pl, [&](const std::string& tmp) {
    const GgufFile g(tmp);
    for (const Plan& p : pl.v) {
      const Bytes x = p.make();
      const GgufTensor& t = g.get(p.name);
      if (t.nbytes != x.size() || memcmp(t.data, x.data(), x.size())) fail("the written file does not read back");
    }
  });
}

// ---------------------------------------------------------------- --unpack
inline void unpack(const std::string& in, const std::string& out) {
  const GgufFile f(in);
  const nt::Reader r(f);
  std::vector<Kv> kv;
  for (const std::string& k : f.kv_order)
    if (k.rfind("neutrino.", 0) != 0) kv.push_back({k, f.kv_types.at(k).first, f.kv_types.at(k).second, f.kv.at(k)});
  Plans pl;
  // rows of f32 -> Q8_0, the rows on all cores
  auto q8 = [&](const std::string& name, std::vector<uint64_t> dims, nt::Rotation rot, std::function<void(int,
      const nt::Rotation&, float*)> row) {
    const int K = (int)dims[0], N = (int)(dims[1] * (dims.size() > 2 ? dims[2] : 1));
    pl.add(name, std::move(dims), GGML_Q8_0, [=] {
      const size_t rb = (size_t)K / 32 * 34;
      Bytes o(N * rb);
      parallel((N + 255) / 256, [&](int b) {
        std::vector<float> x(K);
        for (int i = b * 256; i < std::min(N, (b + 1) * 256); ++i) {
          row(i, rot, x.data());
          memcpy(o.data() + i * rb, quantize_rows_q8_0(x.data(), 1, K).data(), rb);
        }
      });
      return o;
    });
  };
  for (const char* n : {"token_embd", "output"}) {
    const std::string p = n;
    q8(p + ".weight", {kE, kVocab}, r.rotation(p), [&r, p](int i, const nt::Rotation& rot, float* x) {
      if (i < kTokens) r.vocab_row(p, i, rot, x);
      else memset(x, 0, kE * 4);  // (the padding rows up to the original's vocab_size)
    });
  }
  static const char* own[] = {".nf_data", ".nf_scale", ".lr_a", ".lr_b", ".tc_data", ".tc_scale", ".tc_index",
      ".rot_sign", ".rot_q",
                              ".q4_data", ".q4_scale", ".q3_data", ".q3_scale", ".raw", ".row"};
  for (const GgufTensor& t : f.tensors) {
    bool skip = t.name.rfind("neutrino.", 0) == 0;
    for (const char* s : own) skip |= t.name.size() > strlen(s) && !t.name.compare(t.name.size() - strlen(s), strlen(s),
        s);
    if (!skip) pl.add(t.name, t.dims, t.type, [&t] { return Bytes(t.data, t.data + t.nbytes); });
  }
  for (int il = 0; il < kLayers; ++il) {
    const nt::Rotation ri = r.rotation(blk(il) + "attn_in"), ro = r.rotation(blk(il) + "attn_out");
    for (const Attn& a : kAttn) {
      const std::string p = blk(il) + a.dst;
      q8(p + ".weight", {(uint64_t)a.cols, (uint64_t)a.rows}, a.cols == kE ? ri : ro,
         [&r, p](int i, const nt::Rotation& rot, float* x) { r.attn_row(p, i, rot, x); });
    }
    for (const Side& s : kSide) {
      const std::string p = blk(il) + s.dst;
      q8(p + ".weight", {(uint64_t)s.cols, kE, kExperts}, r.rotation(p),
         [&r, p](int i, const nt::Rotation& rot, float* x) { r.expert_row(p, i / kE, i % kE, rot, x); });
    }
  }
  write_gguf(out, kv, pl, [&](const std::string& tmp) {
    const GgufFile g(tmp);  // (it parses, with every tensor; the values are checked by tests/test_neutrino.cpp)
    if (g.tensors.size() != pl.v.size()) fail("the written file does not read back");
  });
}

}  // namespace ncv

int main(int argc, char** argv) {
  const char* usage =
      "usage: convert_neutrino <neutrino-2-server.weights> <out.gguf> --rotations <file> --tokenizer <tokenizer.json>\n"
      "                        --chat-template <chat_template.jinja>\n"
      "       convert_neutrino --draft <neutrino-2-draft-server.weights> <out.gguf>\n"
      "       convert_neutrino --unpack <converted.gguf> <out.gguf>\n\n"
      "  --rotations      neutrino-2-mac.weights, or only its first 5 MB (the server file lacks the rotation "
      "matrices)\n"
      "  --unpack         the converted weights as plain 8-bit tensors, about 28 GB, for accuracy checks\n";
  std::vector<std::string> pos;
  std::map<std::string, std::string> opt = {{"--rotations", ""}, {"--tokenizer", ""}, {"--chat-template", ""}};
  bool unpack = false, draft = false;
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    if (s == "-h" || s == "--help") return printf("%s", usage), 0;
    if (s == "--unpack") unpack = true;
    else if (s == "--draft") draft = true;
    else if (opt.count(s) && i + 1 < argc) opt[s] = argv[++i];
    else if (s.rfind("--", 0) == 0) return zlog::eprintf("%sconvert_neutrino: %s: unknown, or its value is missing\n",
        usage, s.c_str()), 2;
    else pos.push_back(s);
  }
  if (pos.size() != 2) return zlog::eprintf("%s", usage), 2;
  if (!unpack && !draft)
    for (const auto& [k, v] : opt)
      if (v.empty()) return zlog::eprintf("%sconvert_neutrino: %s is missing\n", usage, k.c_str()), 2;
  try {
    std::error_code ec;
    if (std::filesystem::equivalent(pos[0], pos[1], ec)) throw std::runtime_error("the output is the input");
    if (draft) ncv::convert_draft(pos[0], pos[1]);
    else if (unpack) ncv::unpack(pos[0], pos[1]);
    else ncv::convert(pos[0], pos[1], opt["--rotations"], opt["--tokenizer"], opt["--chat-template"]);
    return 0;
  } catch (const std::exception& e) {
    zlog::eprintf("convert_neutrino: %s\n", e.what());
    return 1;
  }
}
