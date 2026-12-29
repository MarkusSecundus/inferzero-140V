// Does a kernel see what the host wrote into host memory just before it was appended, while an earlier kernel that
// read the same memory was still running? The expert split (ARC_XSPLIT, zero/engine_moe.h) did that with the expert
// table until 2026-11-20 (QUEUE F30, zero/xcache.h ensure_slots). A kernel A reads a table in host USM, then keeps the
// GPU busy; the host rewrites the table; a kernel B appended after the write copies it to device memory; the host
// checks what B saw. Each trial writes new values. Ways:
//   plain : the host writes while A runs (the split before the fix)
//   idle  : the host waits for the GPU before it writes (ARC_XSPLIT=0, every token's routing wait)
//   early : the host writes before A is appended (the fix: the table row final before the layer's first kernel)
//   evict : as plain, with a 64 MB streaming kernel between A and B
//   copy  : as plain, but A reads a host staging buffer that a GPU copy then moves to device memory for B (the
//           missed experts' records)
//   bin\xcoh_probe.exe [--trials 1000] [--n 512] [--spin 200000] [--wait-us 100]
// Arc 140V (Lunar Lake), driver 32.0.101.9033, 1000 trials of 512 entries: plain 971 trials stale (every entry of
// the trial), idle 0, early 0, evict 0, copy 979 (2026-11-20).
#include "../zero/clrt.h"
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

static const char* kSrc = R"CLC(
__kernel void reader(__global const ulong* tab, __global ulong* out, int n, int spin) {
  ulong s = 0;
  for (int i = 0; i < n; ++i) s += tab[i];
  for (int k = 0; k < spin; ++k) s = s * 6364136223846793005UL + 1442695040888963407UL;
  if (get_global_id(0) == 0) out[0] = s;
}
__kernel void copyout(__global const ulong* tab, __global ulong* out, int n) {
  const int i = get_global_id(0);
  if (i < n) out[i] = tab[i];
}
__kernel void stream(__global const float4* x, __global float* y, int n) {
  float4 s = (float4)(0.0f);
  for (int i = get_global_id(0); i < n; i += get_global_size(0)) s += x[i];
  if (s.x == 1234.5f) y[0] = s.y;
}
)CLC";

int main(int argc, char** argv) {
  int trials = 1000, n = 512, spin = 200000, wait_us = 100;
  for (int i = 1; i < argc; ++i)
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      printf("usage: xcoh_probe [--trials 1000] [--n 512] [--spin 200000] [--wait-us 100]\n"
             "Whether a kernel appended after the host rewrote host memory sees the new values while an earlier "
             "kernel\n"
             "that read that memory is still running (the expert table of the split, QUEUE F30). Ways: plain (write\n"
             "while it runs), idle (host wait first), early (write before the first kernel), evict (64 MB read "
             "between),\n"
             "copy (a GPU copy of the rewritten memory).\n"
             "  --trials N    trials per way (default 1000)\n"
             "  --n N         table entries, 8 bytes each (default 512: a 512-expert layer's row)\n"
             "  --spin N      the first kernel's busy loop after its reads (default 200000)\n"
             "  --wait-us N   the host's wait after appending it, before writing (default 100)\n");
      return 0;
    }
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--trials") trials = atoi(argv[i + 1]);
    else if (a == "--n") n = atoi(argv[i + 1]);
    else if (a == "--spin") spin = atoi(argv[i + 1]);
    else if (a == "--wait-us") wait_us = atoi(argv[i + 1]);
  }
  if (trials < 1 || n < 1) { LOG_ERR("xcoh_probe: --trials and --n must be positive\n"); return 1; }
  ClRt cl;
  if (!cl.init()) return 1;
  cl_program prog = cl.build(kSrc, "-cl-std=CL3.0");
  cl_kernel kr = cl.kernel(prog, "reader"), kc = cl.kernel(prog, "copyout"), ks = cl.kernel(prog, "stream");
  uint64_t* tab = (uint64_t*)zrt::host_alloc((size_t)n * 8);
  uint64_t* stage = (uint64_t*)zrt::host_alloc((size_t)n * 8);
  cl_mem ttab = zrt::wrap(tab, (size_t)n * 8), tstage = zrt::wrap(stage, (size_t)n * 8);
  cl_mem out = cl.buffer(CL_MEM_READ_WRITE, (size_t)n * 8), dum = cl.buffer(CL_MEM_READ_WRITE, 64);
  cl_mem dev = cl.buffer(CL_MEM_READ_WRITE, (size_t)n * 8);
  const int sn = 64 << 20;
  cl_mem big = cl.buffer(CL_MEM_READ_WRITE, (size_t)sn);
  const float zero = 0.0f;
  CL_CHECK(clEnqueueFillBuffer(cl.queue, big, &zero, 4, 0, (size_t)sn, 0, nullptr, nullptr));
  auto run1 = [&](cl_kernel k, size_t g, size_t l) {
    CL_CHECK(clEnqueueNDRangeKernel(cl.queue, k, 1, nullptr, &g, &l, 0, nullptr, nullptr));
  };
  auto busy_wait = [](int us) {
    const auto t = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() < us) {}
  };
  std::vector<uint64_t> got(n);
  for (const char* mode : {"plain", "idle", "early", "evict", "copy"}) {
    const std::string m = mode;
    long stale_trials = 0, stale_entries = 0;
    for (int t = 0; t < trials; ++t) {
      const uint64_t oldv = 0x1000000ull * (2 * (uint64_t)t + 1), newv = 0x1000000ull * (2 * (uint64_t)t + 2);
      uint64_t* h = m == "copy" ? stage : tab;
      cl_mem hm = m == "copy" ? tstage : ttab;
      for (int i = 0; i < n; ++i) h[i] = oldv + i;
      zrt::sync();
      if (m == "early") for (int i = 0; i < n; ++i) h[i] = newv + i;
      set_args(kr, 0, hm, dum, n, spin);
      run1(kr, 64, 64);  // A: reads the table (its lines into the GPU's caches), then keeps the GPU busy
      if (m == "idle") zrt::sync();
      else busy_wait(wait_us);
      if (m != "early") for (int i = 0; i < n; ++i) h[i] = newv + i;
      if (m == "evict") {
        int n4 = sn / 16;
        set_args(ks, 0, big, dum, n4);
        run1(ks, 64 * 1024, 256);
      }
      cl_mem src = hm;
      if (m == "copy") {
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), dev->ptr, stage, (size_t)n * 8, nullptr, 0, nullptr));
        src = dev;
      }
      set_args(kc, 0, src, out, n);
      run1(kc, ((size_t)n + 63) / 64 * 64, 64);  // B
      CL_CHECK(clEnqueueReadBuffer(cl.queue, out, CL_TRUE, 0, (size_t)n * 8, got.data(), 0, nullptr, nullptr));
      int bad = 0, first = -1;
      for (int i = 0; i < n; ++i)
        if (got[i] != newv + i) { ++bad; if (first < 0) first = i; }
      if (bad) ++stale_trials, stale_entries += bad;
      if (bad && stale_trials <= 3)
        printf("  %s trial %d: %d of %d entries stale (entry %d: %llx, the host wrote %llx)\n", mode, t, bad, n, first,
               (unsigned long long)got[first], (unsigned long long)(newv + first));
    }
    printf("%-6s: %ld of %d trials read stale entries (%ld entries)\n", mode, stale_trials, trials, stale_entries);
    fflush(stdout);
  }
  return 0;
}
