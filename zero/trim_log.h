// Windows' requests to give GPU memory back, as this process gets them, with their times (ARC_CRUMBS=1, for looking
// into lost GPUs; docs/gpu-failsafe.md). The driver gets the same kind of request for its own device and evicts memory
// then (Intel compute-runtime, trim_callback.cpp); this one only listens, on a device of its own without any memory
#pragma once
#ifdef _WIN32
#include <dxgi1_4.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

namespace trimlog {
// (d3dkmthk.h's structures, that header wants the driver kit's types)
// flags: 1 periodic, 2 restart of the periods, 4 down to a budget
struct Notification { void* context; UINT flags; UINT64 bytes; };
typedef void(APIENTRY* Callback)(Notification*);
struct Register { LUID luid; UINT device; Callback cb; void* context; void* handle; };
struct OpenLuid { LUID luid; UINT adapter; };
struct CreateDevice { void* adapter; UINT flags; UINT device; void* cmd; UINT cmd_n; void* al; UINT al_n; void* pl;
    UINT pl_n; };
using clock = std::chrono::steady_clock;
// after: the memory in use half a second later (periodic requests); freeing: it fell because an engine ended then
struct Ev { clock::time_point t; UINT flags; UINT64 bytes; uint64_t budget, use, after; bool freeing; };
struct Log {
  std::mutex mx;
  Ev ring[256] = {};
  uint64_t n = 0, kinds[3] = {}, budgets = 0;
  std::atomic<uint64_t> budget{0}, use{0};
  // (the memory that must stay whatever Windows asks: what kernels reach by address, the experts; zrt::table_memory)
  std::atomic<uint64_t> must{0};
  std::string state = "off";
  // (an engine gives its memory back, ~Engine: requests from half a second before to 10 s after are not judged. A
  //  request two seconds before the end of a run read as 3 GiB given away, 2026-12-29)
  clock::time_point end_from{}, end_to{};
  void ending() {
    std::lock_guard<std::mutex> lk(mx);
    end_from = clock::now() - std::chrono::milliseconds(500), end_to = clock::now() + std::chrono::seconds(10);
  }
  void add(UINT flags, UINT64 bytes) {
    std::lock_guard<std::mutex> lk(mx);
    ring[n++ % 256] = Ev{clock::now(), flags, bytes, budget.load(), use.load(), 0, false};
    if (flags & 1) ++kinds[0];
    if (flags & 2) ++kinds[1];
    if (flags & 4) ++kinds[2];
    if (flags & 8) ++budgets;
  }
  std::string report() {
    std::lock_guard<std::mutex> lk(mx);
    const auto now = clock::now();
    char b[200];
    snprintf(b, sizeof b, "trim=%s: %llu periodic, %llu restarts, %llu down to a budget; the budget changed %llu times",
        state.c_str(), (unsigned long long)kinds[0], (unsigned long long)kinds[1],
             (unsigned long long)kinds[2], (unsigned long long)budgets);
    std::string s = b;
    for (uint64_t i = n > 12 ? n - 12 : 0; i < n; ++i) {
      const Ev& e = ring[i % 256];
      snprintf(b, sizeof b, "\ntrim_%.0f_ms_before=%s%s%s%s %.0f MB (budget %.2f GiB, in use %.2f)",
          std::chrono::duration<double, std::milli>(now - e.t).count(), e.flags & 1 ? "periodic " : "",
               e.flags & 2 ? "restart " : "", e.flags & 4 ? "to-budget " : "", e.flags & 8 ? "new budget " : "",
                   e.bytes / 1048576.0, e.budget / 1073741824.0, e.use / 1073741824.0);
      s += b;
      if (e.freeing) {
        s += ", while an engine freed its memory";
      } else if (e.after) {
        snprintf(b, sizeof b, ", half a second later %.2f", e.after / 1073741824.0);
        s += b;
      }
    }
    return s;
  }
};
inline Log& log() { static Log* l = new Log; return *l; }
inline void APIENTRY on_trim(Notification* x) { log().add(x->flags & 7, x->bytes); }
// (the first Intel adapter: a laptop with one GPU is what this is for. Registering makes Windows send the process a
//  "restart": the driver then gives away, at the first request 90 s later, what was loaded before it and not used
//  since, and the rest at the second. Registered again once all was loaded, to need one request only: no request came
//  at the next period, tried 2026-12-28)
inline void start() {
  static IDXGIAdapter3* a3 = nullptr;
  LUID luid{};
  IDXGIFactory4* f = nullptr;
  if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) {
    IDXGIAdapter1* a1 = nullptr;
    for (UINT i = 0; !a3 && f->EnumAdapters1(i, &a1) == S_OK && a1; ++i) {
      DXGI_ADAPTER_DESC1 d{};
      if (SUCCEEDED(a1->GetDesc1(&d)) && d.VendorId == 0x8086 && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
          && SUCCEEDED(a1->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3))) luid = d.AdapterLuid;
      a1->Release(), a1 = nullptr;
    }
    f->Release();
  }
  if (!a3) { log().state = "no Intel adapter"; return; }
  HMODULE g = GetModuleHandleA("gdi32.dll");
  if (!g) g = LoadLibraryA("gdi32.dll");
  auto fn = [g](const char* n) { return g ? GetProcAddress(g, n) : nullptr; };
  auto open_ = (LONG(APIENTRY*)(OpenLuid*))fn("D3DKMTOpenAdapterFromLuid");
  auto make = (LONG(APIENTRY*)(CreateDevice*))fn("D3DKMTCreateDevice");
  auto reg = (LONG(APIENTRY*)(Register*))fn("D3DKMTRegisterTrimNotification");
  char b[96];
  if (!open_ || !make || !reg) { log().state = "no such functions"; return; }
  OpenLuid o{luid, 0};
  LONG r = open_(&o);
  if (r) { snprintf(b, sizeof b, "no adapter (0x%lx)", r); log().state = b; return; }
  CreateDevice d{};
  d.adapter = (void*)(uintptr_t)o.adapter;
  r = make(&d);
  if (r) { snprintf(b, sizeof b, "no device (0x%lx)", r); log().state = b; return; }
  Register x{luid, d.device, &on_trim, nullptr, nullptr};
  r = reg(&x);
  if (r) { snprintf(b, sizeof b, "not registered (0x%lx)", r); log().state = b; return; }
  log().state = "listening";
  std::thread([] {  // (the budget every 50 ms: a change is what makes Windows ask)
    uint64_t last = 0, from = 0, asked = 0;  // (from, asked: since the last line about them)
    clock::time_point said{};
    const bool strict = getenv("ARC_CRUMBS") && atoi(getenv("ARC_CRUMBS")) >= 2;
    for (;;) {
      DXGI_QUERY_VIDEO_MEMORY_INFO m{};
      if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m))) {
        const uint64_t bu = m.Budget, us = m.CurrentUsage;
        log().budget = bu, log().use = us;
        if (last && (bu > last ? bu - last : last - bu) > (256ull << 20)) log().add(8, bu > last ? 0 : last - bu);
        if (!last || (bu > last ? bu - last : last - bu) > (256ull << 20)) last = bu;
        // (a periodic request: what the driver gave away on it. Buffers that are kernels' arguments may go, the driver
        //  brings them back with the next launch that has them: 4.5 GiB of them while kernels were compiled,
        //  2026-12-28. The experts may not: less in use than they alone take is the fault. ARC_CRUMBS=2,
        //  bench/trim_check.ps1: the GPU works without a pause, every buffer is in use, so any fall is)
        uint64_t lost = 0;
        {
          std::lock_guard<std::mutex> lk(log().mx);
          for (uint64_t i = log().n > 256 ? log().n - 256 : 0; i < log().n; ++i) {
            Ev& e = log().ring[i % 256];
            if (!(e.flags & 1) || e.after || clock::now() - e.t < std::chrono::milliseconds(500)) continue;
            e.after = us ? us : 1;
            if ((e.freeing = e.t >= log().end_from && e.t < log().end_to)) continue;
            from = std::max(from, e.use), ++asked;
            if (e.use > e.after + (256ull << 20) && (strict || e.after < log().must.load())) lost = e.use - e.after;
          }
        }
        // (said as it comes, a server is often ended without its last lines; at most one line in 5 s: with the memory
        //  nearly full Windows asks dozens of times a second)
        if (asked && (lost || clock::now() - said > std::chrono::seconds(5))) {
          LOG_INF("inferzero: Windows asked for unused GPU memory (%llu request%s): in use %.2f -> %.2f GiB, budget "
                  "%.2f\n", (unsigned long long)asked, asked > 1 ? "s" : "", from / 1073741824.0, us / 1073741824.0,
                  bu / 1073741824.0);
          said = clock::now(), from = asked = 0;
        }
        if (lost)
          LOG_WRN("inferzero: Windows asked for unused GPU memory and the driver gave %.2f GiB of this process away "
                  "(%.2f are left; the experts alone take %.2f): is a kernel that reaches "
                  "them not declared? The GPU is lost once one is needed (docs/gpu-failsafe.md 8)\n",
                      lost / 1073741824.0, us / 1073741824.0, log().must.load() / 1073741824.0);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }).detach();
}
}  // namespace trimlog
#endif
