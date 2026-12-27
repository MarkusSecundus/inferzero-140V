// What the engine does when a kernel module has no kernel of the name asked for (src/kcache.h kernel_gone), and the
// cache file it sets aside. No GPU.
// Build: .\build.ps1 tests\test_kcache.cpp   Run: .\bin\test_kcache.exe   (prints ALL OK)
#include "../src/kcache.h"
#include <cstdio>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;
static int bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) printf("FAILED: %s\n", what), ++bad;
}
static std::string text(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
static void put(const fs::path& p, const char* s) { std::ofstream(p, std::ios::binary) << s; }

int main() {
  const std::string src =
      "// in place of moe_scan and moe_scatter\n__kernel void moe_route_rows(__global int* a) {}\n"
      "__kernel void moe_route1 (__global int* a) {}\n__kernel void gemv\n(__global int* a) {}\n";
  check(source_has_kernel(src, "moe_route_rows"), "a kernel of the source");
  check(source_has_kernel(src, "moe_route1"), "a space before the bracket");
  check(source_has_kernel(src, "gemv"), "a line end before the bracket");
  check(!source_has_kernel(src, "moe_route"), "the start of a longer name is not it");
  check(!source_has_kernel(src, "route1"), "nor is its end");
  check(!source_has_kernel(src, "moe_scan"), "nor a name in a comment");
  check(!source_has_kernel(src, "") && !source_has_kernel("", "gemv"), "no name, no source");

  check(kernel_gone(src, "gemv", true) == KernelGone::Recompile, "a cached file without its kernel: compiled again");
  check(kernel_gone(src, "gemv", false) == KernelGone::End, "compiled just now: the end, no second try");
  check(kernel_gone(src, "moe_new", true) == KernelGone::OldFiles, "not in the source: older kernel files");
  check(kernel_gone(src, "moe_new", false) == KernelGone::OldFiles, "the same without the cache");

  const fs::path dir = fs::temp_directory_path() / ("inferzero-test-kcache-" + std::to_string(plat::process_id()));
  fs::create_directories(dir);
  const fs::path file = dir / "0123456789abcdef.bin";
  put(file, "first");
  const fs::path aside = kcache_set_aside(file);
  check(aside.filename() == "0123456789abcdef.bin.bad", "its name");
  check(!fs::exists(file) && text(aside) == "first", "moved, its bytes kept");
  put(file, "second");
  check(kcache_set_aside(file) == aside && text(aside) == "second", "the newest one kept");
  check(kcache_set_aside(file).empty(), "a file that is gone");
  std::error_code ec;
  fs::remove_all(dir, ec);
  puts(bad ? "FAILED" : "ALL OK");
  return bad ? 1 : 0;
}
