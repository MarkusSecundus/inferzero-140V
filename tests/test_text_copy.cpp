// tools/text_copy.h: the text an answer copies from the conversation, through JSON escapes, predicted piece by piece.
// No GPU, no model: .\build.ps1 tests\test_text_copy.cpp; bin\test_text_copy.exe
#include "../tools/text_copy.h"
#include <cstdio>
#include <string>

static int bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) ++bad;
  printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}
static bool starts(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
// writes `text` in pieces of n characters; how many steps had a guess, and how many of those were wrong
static void write(TextCopy& c, const std::string& text, bool json, size_t n, int& guesses, int& wrong) {
  guesses = wrong = 0;
  for (size_t i = 0; i < text.size(); i += n) {
    const std::string g = c.next(24);
    if (!g.empty()) ++guesses, wrong += !starts(text.substr(i), g.substr(0, std::min(g.size(), text.size() - i)));
    c.add(text.substr(i, n), json);
  }
}

int main() {
  const std::string file =
      "static int parse_header(const char* p, size_t n) {\n  if (n < 8) return -1;  // \"too short\"\n"
       "\tconst int kind = p[0] == '\\\\' ? 1 : 2;\n"
      "  for (size_t i = 8; i < n; ++i) checksum += (unsigned char)p[i];\n  return kind + checksum % 251;\n}\n";
  const std::string esc =
      "static int parse_header(const char* p, size_t n) {\\n  if (n < 8) return -1;  // \\\"too short\\\"\\n"
       "\\tconst int kind = p[0] == '\\\\\\\\' ? 1 : 2;\\n"
      "  for (size_t i = 8; i < n; ++i) checksum += (unsigned char)p[i];\\n  return kind + checksum % 251;\\n}\\n";
  int g = 0, w = 0;
  {
    TextCopy c("Here is the file:\n" + file + "Thanks.");
    write(c, file, false, 5, g, w);
    check(g >= 30 && w == 0, "plain text copied: guessed from the 32nd character on, never wrong");
  }
  {
    TextCopy c("Here is the file:\n" + file + "Thanks.");
    c.add("{\"path\":\"a.cpp\",\"oldText\":\"", true);
    write(c, esc, true, 7, g, w);
    check(g >= 20 && w == 0, "inside a JSON string: the escapes are written again");
  }
  {
    std::string crlf;
    for (char ch : file) crlf += ch == '\n' ? std::string("\r\n") : std::string(1, ch);
    TextCopy c(crlf);
    write(c, file, false, 5, g, w);
    check(g >= 30 && w == 0, "a source with \\r\\n line ends");
  }
  {
    TextCopy c("nothing to see here\n");
    write(c, file, false, 5, g, w);
    check(g == 0, "text not seen before: no guess");
  }
  {
    TextCopy c(file);
    c.add("{\"newText\":\"", true);
    c.add(esc, true);
    c.add("\",\"oldText\":\"", true);
    c.add(esc.substr(0, 12), true);
    check(starts(c.next(20), esc.substr(12, 15)), "a string that starts as the one before it");
    c.add("\\", true);
    check(c.next(20).empty(), "no guess in the middle of an escape");
  }
  {
    TextCopy c(file + file);
    const std::string a = file.substr(0, 150), b = file.substr(153);  // (three characters left out)
    write(c, a, false, 5, g, w);
    write(c, b, false, 5, g, w);
    check(w <= 1 && g * 5 > (int)b.size() - 40, "a copy that broke off goes on close behind");
  }
  printf(bad ? "test_text_copy: %d FAILED\n" : "test_text_copy: all passed\n", bad);
  return bad != 0;
}
