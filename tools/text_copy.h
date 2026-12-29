// What an answer will most likely write next when it copies text it has seen: guesses for speculative
// decoding that cost no drafter pass (tools/server_chat.h, with Neutrino-2's draft head). An agent's edits
// repeat whole blocks of a file read before, but inside a tool call's JSON, where line ends and quotes are
// escaped, so the tokens differ at every line. This compares the text with its escapes undone, and writes the
// continuation with them again. No GPU, no model: tests/test_text_copy.cpp.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

class TextCopy {
 public:
  // before: the conversation up to the answer (tool results as they were; "\r\n" is taken as "\n")
  explicit TextCopy(const std::string& before) {
    src_.reserve(before.size() + 65536);
    for (size_t i = 0; i < before.size(); ++i)
      if (before[i] != '\r' || i + 1 == before.size() || before[i + 1] != '\n') src_.push_back(before[i]);
    from_ = src_.size();
  }
  // The answer went on with `piece`. json: it is part of a JSON text (a tool call's arguments)
  void add(const std::string& piece, bool json) {
    if (json != json_) json_ = json, str_ = esc_ = false, hex_ = 0;
    for (const char c : piece) {
      if (!json_) { put(c); continue; }
      if (hex_) {  // (\uXXXX: its last digit gives the character; only ASCII ones are undone)
        val_ = val_ * 16 + (c >= 'a' ? c - 'a' + 10 : c >= 'A' ? c - 'A' + 10 : c - '0');
        if (!--hex_) put(val_ < 128 ? (char)val_ : '?');
      } else if (esc_) {
        esc_ = false;
        if (c == 'u') hex_ = 4, val_ = 0;
        else put(c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c == 'b' ? '\b' : c == 'f' ? '\f' : c);
      } else if (str_ && c == '\\') {
        esc_ = true;
      } else {
        if (c == '"') {  // (a string's own quotes: kept apart from quotes in it)
          str_ = !str_;
          put(kQuote);
          if (str_) open_ = src_.size();
          else if (src_.size() - 1 - open_ >= 20) strs_.push_back({open_, src_.size() - 1});  // (not the keys)
          continue;
        }
        put(c);
      }
    }
  }
  // The text expected next, at most `most` characters of the source, as the answer writes it; "" when nothing is
  std::string next(size_t most) {
    if (esc_ || hex_) return "";
    if (at_ == kNone || run_ < kLong) find();
    if (at_ == kNone) return "";
    std::string out;
    const size_t end = std::min(src_.size(), at_ + most);
    bool str = str_;
    for (size_t i = at_; i < end; ++i) {
      const char c = src_[i];
      if (c == kQuote) {
        if (!json_) break;
        str = !str, out.push_back('"');
        continue;
      }
      if (!json_ || !str) { out.push_back(c); continue; }
      if (c == '"' || c == '\\') out.push_back('\\'), out.push_back(c);
      else if (c == '\n') out += "\\n";
      else if (c == '\t') out += "\\t";
      else if (c == '\r') out += "\\r";
      else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); out += b; }
      else out.push_back(c);
    }
    return out;
  }

 private:
  static constexpr size_t kNone = (size_t)-1;
  static constexpr char kQuote = '\x01';
  // (counted without spaces and line ends: indentation repeats everywhere)
  static constexpr size_t kLong = 32;   // characters that must repeat, anywhere in the conversation
  static constexpr size_t kNear = 12;   // close behind the place where a copy of kTrust or more broke off
  static constexpr size_t kTrust = 100;
  static constexpr size_t kReach = 800; // how far behind
  static constexpr size_t kPat = 40;    // (searched for: with its spaces)
  std::string src_;        // the conversation, then the answer, its escapes undone
  size_t from_ = 0;        // (where the answer starts)
  size_t at_ = kNone;      // the place in src_ of the character expected next
  size_t run_ = 0;         // how many characters before it repeat
  size_t lost_ = kNone;    // where the last copy of kTrust or more broke off
  bool json_ = false, str_ = false, esc_ = false;
  int hex_ = 0, val_ = 0;
  size_t open_ = kNone;                             // the JSON string being written: its first character
  std::vector<std::pair<size_t, size_t>> strs_;     // the longer ones before it in this answer: first character, end
  void put(char c) {
    if (at_ != kNone) {
      if (at_ < src_.size() && src_[at_] == c) {
        ++at_, run_ += !space(c);
      } else {
        // (a resumed copy that broke at once: the texts went apart, no more of it)
        if (run_ >= kTrust) lost_ = at_;
        else if (near_) lost_ = kNone;
        at_ = kNone, run_ = 0;
      }
    }
    src_.push_back(c);
  }
  static bool space(char c) { return c == ' ' || c == '\n' || c == '\t'; }
  bool near_ = false;  // (this copy: resumed close behind the last one)
  // how many characters before position p repeat the text's end (at most `cap`, spaces not counted)
  size_t same(size_t p, size_t cap) const {
    const size_t n = src_.size();
    size_t k = 0, r = 0;
    while (r < cap && k < p && k < n && src_[p - 1 - k] == src_[n - 1 - k]) r += !space(src_[n - 1 - k]), ++k;
    return r;
  }
  void find() {
    const size_t n = src_.size();
    size_t best = at_ == kNone ? 0 : run_, place = at_;
    const size_t had = place;
    // close behind the last copy's end: the longest repetition, the nearest of equal ones
    if (lost_ != kNone) {
      for (size_t p = lost_ > 64 ? lost_ - 64 : 1; p < std::min(n, lost_ + kReach); ++p) {
        const size_t k = same(p, kLong);
        if (k >= kNear && k > best) best = k, place = p;
      }
    }
    // a string that starts as one before it did (an edit's new text after its old one)
    if (json_ && str_ && best < kNear && open_ != kNone) {
      const size_t len = n - open_;
      for (size_t i = strs_.size(); i-- > 0 && strs_.size() - i <= 4 && len >= 6;)
        if (len < strs_[i].second - strs_[i].first && !src_.compare(open_, len, src_, strs_[i].first, len)) {
          best = kNear, place = strs_[i].first + len;
          break;
        }
    }
    // anywhere: the latest place where the last kLong characters stand
    bool close = best >= kNear && place != had;
    if (best < kNear && n > kPat + 1) {
      const char* s = src_.data();
      const char* pat = s + n - kPat;
      for (const char* p = s; (p = (const char*)memchr(p, pat[0], (size_t)(s + n - kPat - p))) != nullptr; ++p)
        if (!memcmp(p, pat, kPat)) {
          const size_t at = (size_t)(p - s) + kPat, k = same(at, 4 * kLong);
          if (k >= kLong && k >= best) best = k, place = at, close = false;
        }
    }
    if (best >= kNear && place < n && place != had) at_ = place, run_ = best, near_ = close;
  }
};
