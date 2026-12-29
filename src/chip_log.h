// What the chip did during a request, for the server's log (tools/server_chat.h; tests/test_chip_log.cpp): the GPU's
// clock and what held it down, the watts, the CPU's use and how much of it other programs took. Read four times a
// second by a thread of its own, only while a request runs; the request itself reads nothing.
// Why (2026-12-28): a day of real use gave 1,700 tok/s on prompts where benchmarks gave 2,300, and nothing in the log
// could say whether that was heat, the power limit (the CPU and an integrated GPU share one) or another program.
// No administrator rights needed. What a machine does not offer is left out of the line:
//   the clock, its limits, the GPU's energy   Level Zero's sysman (ze_loader)
//   the whole chip's and the CPU's energy     Windows' "Energy Meter" counters (on Linux only root may read them)
//   the CPU's use                             GetSystemTimes / proc/stat
//   the temperatures                          what Core Temp (the CPU) and GPU-Z (the GPU, the CPU too) share while
//                                             they run: Windows gives them to administrators only, sysman and Intel's
//                                             control library have none on an Arc 140V
#pragma once
#include "log.h"
#include "platform.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <pdh.h>
#include <pdhmsg.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace chiplog {

using clock = std::chrono::steady_clock;

// What is known at a moment, everything as a sum since some start: an average is a difference over a time.
enum What { MHZ, POWER_CAP, HEAT_CAP, CHIP_J, CPU_J, GPU_J, CPU_BUSY, CPU_ALL, CPU_OWN, CPU_C, CPU_C_S, GPU_C, GPU_C_S,
            N_WHAT };
struct Sample {
  double t = 0;           // (seconds)
  double v[N_WHAT] = {};  // (MHz x s, s held down, s held down, joules x 3, processor seconds x 3, C x s and its s x 2)
};

// The samples of a stretch of work, oldest first.
class History {
 public:
  static constexpr size_t kKept = 8192;  // (34 minutes)
  void clear() { s_.clear(); }
  void add(const Sample& x) {
    s_.push_back(x);
    if (s_.size() > kKept) s_.pop_front();
  }
  // What happened from a to b, as far as samples cover it; out.t: the seconds covered.
  bool between(double a, double b, Sample& out) const {
    if (s_.size() < 2) return false;
    a = std::max(a, s_.front().t), b = std::min(b, s_.back().t);
    if (!(b > a)) return false;
    const Sample x = at(a), y = at(b);
    out.t = b - a;
    for (int i = 0; i < N_WHAT; ++i) out.v[i] = y.v[i] - x.v[i];
    return true;
  }

 private:
  std::deque<Sample> s_;
  Sample at(double t) const {  // (between two samples: a straight line)
    size_t i = (size_t)(std::lower_bound(s_.begin(), s_.end(), t, [](const Sample& s, double x) { return s.t < x; }) -
                        s_.begin());
    i = std::clamp<size_t>(i, 1, s_.size() - 1);
    const Sample &p = s_[i - 1], &q = s_[i];
    const double f = q.t > p.t ? std::clamp((t - p.t) / (q.t - p.t), 0.0, 1.0) : 1.0;
    Sample r;
    r.t = t;
    for (int k = 0; k < N_WHAT; ++k) r.v[k] = p.v[k] + f * (q.v[k] - p.v[k]);
    return r;
  }
};

// "GPU 1373 of 1950 MHz (power limit 100 % of the time), 17.5 W (GPU 8.0, CPU 2.2), CPU 29 % busy (other programs 21)"
// have: a bit per What that was read; d: from History::between.
inline std::string describe(const Sample& d, unsigned have, double max_mhz) {
  if (!(d.t > 0)) return "";
  auto has = [&](What w) { return (have >> w & 1u) != 0 && d.v[w] >= 0; };  // (below 0: a counter that started again)
  auto pct = [](double part, double all) { return all > 0 ? std::clamp(100 * part / all, 0.0, 100.0) : 0.0; };
  std::string s;
  char b[120];
  if (has(MHZ)) {
    snprintf(b, sizeof b, "GPU %.0f", d.v[MHZ] / d.t);
    s += b;
    if (max_mhz > 0) snprintf(b, sizeof b, " of %.0f", max_mhz), s += b;
    s += " MHz";
    const double p = pct(d.v[POWER_CAP], d.t), h = pct(d.v[HEAT_CAP], d.t);
    if (p >= 0.5) snprintf(b, sizeof b, " (power limit %.0f %% of the time", p), s += b;
    if (h >= 0.5) snprintf(b, sizeof b, "%sheat limit %.0f %% of the time", p >= 0.5 ? ", " : " (", h), s += b;
    if (p >= 0.5 || h >= 0.5) s += ")";
  }
  std::string parts;
  if (has(GPU_J)) snprintf(b, sizeof b, "GPU %.1f", d.v[GPU_J] / d.t), parts += b;
  if (has(CPU_J)) snprintf(b, sizeof b, "%sCPU %.1f", parts.empty() ? "" : ", ", d.v[CPU_J] / d.t), parts += b;
  if (has(CHIP_J)) {
    snprintf(b, sizeof b, "%s%.1f W", s.empty() ? "" : ", ", d.v[CHIP_J] / d.t);
    s += b;
    if (!parts.empty()) s += " (" + parts + ")";
  } else if (!parts.empty()) {
    s += (s.empty() ? "" : ", ") + parts + " W";
  }
  if (has(CPU_ALL) && d.v[CPU_ALL] > 0) {
    snprintf(b, sizeof b, "%sCPU %.0f %% busy (other programs %.0f)", s.empty() ? "" : ", ",
             pct(d.v[CPU_BUSY], d.v[CPU_ALL]), pct(d.v[CPU_BUSY] - d.v[CPU_OWN], d.v[CPU_ALL]));
    s += b;
  }
  for (const What w : {CPU_C, GPU_C})  // (known for most of the time: it comes and goes with the program that reads it)
    if (const double secs = d.v[w + 1]; secs > d.t / 2) {
      snprintf(b, sizeof b, "%s%s %.0f C", s.empty() ? "" : ", ", w == CPU_C ? "CPU" : "GPU", d.v[w] / secs);
      s += b;
    }
  return s;
}

// The machine's own numbers. Used by one thread, which also opens them (Windows' counters take 0.2 s to open).
class Meters {
 public:
  unsigned have = 0;
  double max_mhz = 0;
  // pci: the engine's GPU ("0000:00:02.0"), to find it among several; empty or unknown: only a single GPU is read
  void open(const std::string& pci) {
    open_gpu(pci);
    open_energy();
    Sample x;
    double m = 0;
    bool p = false, h = false;
    const unsigned got = read(x, m, p, h);
    have = got;
  }
  // The energies and CPU times into x (sums already), the clock and its limits of this moment beside it. What cannot be
  // read this time keeps the value it had.
  unsigned read(Sample& x, double& mhz, bool& power, bool& heat) {
    unsigned got = 0;
    if (freq_) {
      FreqState f{};
      f.stype = 0x1b;  // (ZES_STRUCTURE_TYPE_FREQ_STATE)
      if (freq_state_(freq_, &f) == 0 && f.actual > 0) {
        mhz = f.actual;
        // (zes_freq_throttle_reason_flags_t: 1 average, 2 burst power, 4 current, 16 power supply, 512 power;
        //  8 and 256 heat; the others say that somebody set a range)
        power = (f.reasons & (1 | 2 | 4 | 16 | 512)) != 0, heat = (f.reasons & (8 | 256)) != 0;
        got |= 1u << MHZ | 1u << POWER_CAP | 1u << HEAT_CAP;
      }
    }
    if (power_) {
      Energy e{};
      if (energy_(power_, &e) == 0) x.v[GPU_J] = (double)e.uj * 1e-6, got |= 1u << GPU_J;
    }
    got |= read_energy(x);
    got |= read_cpu(x);
    return got;
  }

  // The CPU's hottest core and the GPU, 0: not known. Opened anew each time: shared memory outlives a program that was
  // closed for as long as somebody holds it, and would show the last value for ever.
  static void temperatures(double& cpu, double& gpu) {
    cpu = gpu = 0;
#ifdef _WIN32
    gpu_z(cpu, gpu);
    if (const double t = core_temp(); t > 0) cpu = t;
#endif
  }

 private:
#ifdef _WIN32
  static double core_temp() {
    double t = 0;
    struct CoreTemp {  // (CoreTempSharedDataEx, its first part)
      uint32_t load[256], tj_max[128], cores, cpus;
      float temp[256], vid, speed, bus, multiplier;
      char name[100];
      uint8_t fahrenheit, below_tj_max;
    };
    const HANDLE m = OpenFileMappingA(FILE_MAP_READ, FALSE, "CoreTempMappingObjectEx");
    if (!m) return 0;
    if (const void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, sizeof(CoreTemp))) {
      const CoreTemp c = *(const CoreTemp*)p;
      UnmapViewOfFile(p);
      const uint32_t n = std::min(c.cores, 128u) * std::clamp(c.cpus, 1u, 2u);
      for (uint32_t i = 0; i < n; ++i) {
        double x = c.temp[i];
        if (c.below_tj_max) x = c.tj_max[i / std::max(1u, c.cores)] - x;
        if (c.fahrenheit) x = c.below_tj_max ? x : (x - 32) / 1.8;
        if (x > t && x < 150) t = x;
      }
    }
    CloseHandle(m);
    return t;
  }
  static void gpu_z(double& cpu, double& gpu) {
#pragma pack(push, 1)
    struct Sensor {
      wchar_t name[256], unit[8];
      uint32_t digits;
      double value;
    };
    struct GpuZ {  // (GPUZ_SH_MEM, version 1)
      uint32_t version;
      volatile long busy;
      uint32_t updated;
      wchar_t data[128][2][256];
      Sensor sensors[128];
    };
#pragma pack(pop)
    const HANDLE m = OpenFileMappingA(FILE_MAP_READ, FALSE, "GPUZShMem");
    if (!m) return;
    if (const GpuZ* z = (const GpuZ*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, sizeof(GpuZ))) {
      if (z->version == 1 && !z->busy)
        for (const Sensor& s : z->sensors) {
          if (!s.name[0]) break;
          const double v = s.value;
          if (!(v > 0 && v < 150)) continue;
          if (!wcsncmp(s.name, L"GPU Temperature", 256)) gpu = v;
          if (!wcsncmp(s.name, L"CPU Temperature", 256)) cpu = v;
        }
      UnmapViewOfFile(z);
    }
    CloseHandle(m);
  }
#endif
  // (zes_api.h's structures, as far as they are used)
  struct FreqState {
    uint32_t stype;
    const void* next;
    double volt, request, tdp, efficient, actual;
    uint32_t reasons;
  };
  struct FreqProps {
    uint32_t stype;
    void* next;
    uint32_t type;
    uint8_t on_sub;
    uint32_t sub;
    uint8_t control, event;
    double min, max;
  };
  struct Energy { uint64_t uj, us; };
  struct PciProps {
    uint32_t stype;
    void* next;
    uint32_t domain, bus, device, function;
    int32_t gen, width;
    int64_t bandwidth;
    uint8_t counters[3];
  };
#ifdef _WIN32
#define CHIPLOG_CALL __stdcall
#else
#define CHIPLOG_CALL
#endif
  using Init = uint32_t(CHIPLOG_CALL*)(uint32_t);
  using List0 = uint32_t(CHIPLOG_CALL*)(uint32_t*, void**);
  using List = uint32_t(CHIPLOG_CALL*)(void*, uint32_t*, void**);
  void *freq_ = nullptr, *power_ = nullptr;
  uint32_t(CHIPLOG_CALL* freq_state_)(void*, FreqState*) = nullptr;
  uint32_t(CHIPLOG_CALL* energy_)(void*, Energy*) = nullptr;

  static std::vector<void*> all(List f, void* of) {
    uint32_t n = 0;
    if (!f || f(of, &n, nullptr) != 0 || !n) return {};
    std::vector<void*> v(n, nullptr);
    if (f(of, &n, v.data()) != 0) return {};
    v.resize(std::min<size_t>(n, v.size()));
    return v;
  }
  void open_gpu(const std::string& pci) {
    void* zl = plat::dl_open("ze_loader.dll", "libze_loader.so.1");
    if (!zl) return;
    const auto init = (Init)plat::dl_sym(zl, "zesInit");
    const auto drivers = (List0)plat::dl_sym(zl, "zesDriverGet");
    if (!init || !drivers || init(0) != 0) return;
    uint32_t nd = 0;
    if (drivers(&nd, nullptr) != 0 || !nd) return;
    std::vector<void*> drv(nd, nullptr), dev;
    if (drivers(&nd, drv.data()) != 0) return;
    for (void* d : drv)
      if (d)
        for (void* x : all((List)plat::dl_sym(zl, "zesDeviceGet"), d)) dev.push_back(x);
    void* mine = nullptr;
    const auto where = (uint32_t(CHIPLOG_CALL*)(void*, PciProps*))plat::dl_sym(zl, "zesDevicePciGetProperties");
    for (void* x : dev) {
      PciProps p{};
      p.stype = 0x2;  // (ZES_STRUCTURE_TYPE_PCI_PROPERTIES)
      char b[40];
      if (!where || where(x, &p) != 0) continue;
      snprintf(b, sizeof b, "%04x:%02x:%02x.%x", p.domain, p.bus, p.device, p.function);
      if (pci == b) mine = x;
    }
    if (!mine && dev.size() == 1) mine = dev[0];
    if (!mine) return;
    freq_state_ = (uint32_t(CHIPLOG_CALL*)(void*, FreqState*))plat::dl_sym(zl, "zesFrequencyGetState");
    const auto props = (uint32_t(CHIPLOG_CALL*)(void*, FreqProps*))plat::dl_sym(zl, "zesFrequencyGetProperties");
    if (freq_state_ && props)
      for (void* f : all((List)plat::dl_sym(zl, "zesDeviceEnumFrequencyDomains"), mine)) {
        FreqProps p{};
        p.stype = 0x9;  // (ZES_STRUCTURE_TYPE_FREQ_PROPERTIES)
        if (props(f, &p) != 0 || p.type != 0) continue;  // (0: the GPU's cores; others: memory, media)
        freq_ = f, max_mhz = p.max;
        break;
      }
    energy_ = (uint32_t(CHIPLOG_CALL*)(void*, Energy*))plat::dl_sym(zl, "zesPowerGetEnergyCounter");
    const auto card = (uint32_t(CHIPLOG_CALL*)(void*, void**))plat::dl_sym(zl, "zesDeviceGetCardPowerDomain");
    if (!energy_) return;
    if (!card || card(mine, &power_) != 0) power_ = nullptr;  // (a card's; an integrated GPU has one domain, its own)
    if (!power_)
      if (const auto v = all((List)plat::dl_sym(zl, "zesDeviceEnumPowerDomains"), mine); !v.empty()) power_ = v[0];
  }

#ifdef _WIN32
  PDH_HQUERY query_ = nullptr;
  PDH_HCOUNTER count_[2] = {};  // (the package, its CPU cores)
  decltype(&PdhCollectQueryData) collect_ = nullptr;
  decltype(&PdhGetRawCounterValue) raw_ = nullptr;
  void open_energy() {
    void* pdh = plat::dl_open("pdh.dll", "");
    if (!pdh) return;
    const auto open_q = (decltype(&PdhOpenQueryW))plat::dl_sym(pdh, "PdhOpenQueryW");
    const auto add = (decltype(&PdhAddEnglishCounterW))plat::dl_sym(pdh, "PdhAddEnglishCounterW");
    collect_ = (decltype(&PdhCollectQueryData))plat::dl_sym(pdh, "PdhCollectQueryData");
    raw_ = (decltype(&PdhGetRawCounterValue))plat::dl_sym(pdh, "PdhGetRawCounterValue");
    if (!open_q || !add || !collect_ || !raw_ || open_q(nullptr, 0, &query_) != ERROR_SUCCESS) {
      query_ = nullptr;
      return;
    }
    if (add(query_, L"\\Energy Meter(RAPL_Package0_PKG)\\Energy", 0, &count_[0]) != ERROR_SUCCESS) count_[0] = nullptr;
    if (add(query_, L"\\Energy Meter(RAPL_Package0_PP0)\\Energy", 0, &count_[1]) != ERROR_SUCCESS) count_[1] = nullptr;
    if (!count_[0] && !count_[1]) query_ = nullptr;
  }
  unsigned read_energy(Sample& x) {
    if (!query_ || collect_(query_) != ERROR_SUCCESS) return 0;
    unsigned got = 0;
    for (int i = 0; i < 2; ++i) {
      PDH_RAW_COUNTER r{};
      if (!count_[i] || raw_(count_[i], nullptr, &r) != ERROR_SUCCESS || r.CStatus > PDH_CSTATUS_NEW_DATA) continue;
      const What w = i ? CPU_J : CHIP_J;
      x.v[w] = (double)r.FirstValue * 3.6e-9;  // (the counter is in picowatt hours)
      got |= 1u << w;
    }
    return got;
  }
  static unsigned read_cpu(Sample& x) {
    FILETIME idle, kernel, user, born, died, k, u;
    auto sec = [](const FILETIME& f) { return ((double)f.dwHighDateTime * 4294967296.0 + f.dwLowDateTime) * 1e-7; };
    if (!GetSystemTimes(&idle, &kernel, &user) || !GetProcessTimes(GetCurrentProcess(), &born, &died, &k, &u)) return 0;
    x.v[CPU_ALL] = sec(kernel) + sec(user), x.v[CPU_BUSY] = x.v[CPU_ALL] - sec(idle);  // (kernel holds idle)
    x.v[CPU_OWN] = sec(k) + sec(u);
    return 1u << CPU_ALL | 1u << CPU_BUSY | 1u << CPU_OWN;
  }
#else
  void open_energy() {}
  unsigned read_energy(Sample&) { return 0; }
  static unsigned read_cpu(Sample& x) {
    unsigned long long v[8] = {};
    FILE* f = fopen("/proc/stat", "r");
    if (!f) return 0;
    const int n = fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu", v, v + 1, v + 2, v + 3, v + 4, v + 5, v + 6,
                         v + 7);
    fclose(f);
    rusage r{};
    if (n < 4 || getrusage(RUSAGE_SELF, &r) != 0) return 0;
    const double tick = 1.0 / (double)std::max(1L, sysconf(_SC_CLK_TCK));
    x.v[CPU_ALL] = 0;
    for (int i = 0; i < 8; ++i) x.v[CPU_ALL] += (double)v[i] * tick;
    x.v[CPU_BUSY] = x.v[CPU_ALL] - (double)(v[3] + v[4]) * tick;  // (idle, waiting for a disk)
    x.v[CPU_OWN] = (double)(r.ru_utime.tv_sec + r.ru_stime.tv_sec) +
                   1e-6 * (double)(r.ru_utime.tv_usec + r.ru_stime.tv_usec);
    return 1u << CPU_ALL | 1u << CPU_BUSY | 1u << CPU_OWN;
  }
#endif
};

// The thread. One for the process, never freed: it may be reading while the process ends.
class Watch {
 public:
  static Watch& get() {
    static Watch* w = new Watch;
    return *w;
  }
  // Once the engine has its GPU; again (another model): nothing. ARC_CHIP_LOG=0: never, and no line then.
  void open(const std::string& pci) {
    static const bool on = !getenv("ARC_CHIP_LOG") || atoi(getenv("ARC_CHIP_LOG")) != 0;
    std::lock_guard<std::mutex> g(mx_);
    if (!on || started_) return;
    started_ = true;
    try {
      std::thread([this, pci] { loop(pci); }).detach();
    } catch (...) { LOG_WRN("inferzero: no thread for the chip's clock and watts: not in the log\n"); }
  }
  // A request: samples are taken while one of these lives.
  class Run {
   public:
    Run() { get().count(1); }
    ~Run() { get().count(-1); }
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;
  };
  // "prompt GPU 1373 of ... | generation GPU ..."; a part under half a second is left out (two samples at most)
  std::string line(clock::time_point prompt, clock::time_point gen, clock::time_point end) {
    std::lock_guard<std::mutex> g(mx_);
    const std::string a = part(prompt, gen), b = part(gen, end);
    std::string s = a.empty() ? "" : "prompt " + a;
    if (!b.empty()) s += (s.empty() ? "" : " | ") + ("generation " + b);
    return s;
  }

 private:
  static constexpr double kShort = 0.45;
  static constexpr std::chrono::milliseconds kEvery{250};
  std::mutex mx_;
  std::condition_variable cv_;
  bool started_ = false;
  int runs_ = 0;
  uint64_t stretch_ = 0;  // (counts the stretches of work: the samples of one never join another's)
  History h_;
  unsigned have_ = 0;
  double max_mhz_ = 0;

  static double sec(clock::time_point t) { return std::chrono::duration<double>(t.time_since_epoch()).count(); }
  void count(int d) {
    std::lock_guard<std::mutex> g(mx_);
    if (d > 0 && runs_ == 0) ++stretch_, h_.clear();
    runs_ += d;
    cv_.notify_all();
  }
  std::string part(clock::time_point a, clock::time_point b) const {
    Sample d;
    return h_.between(sec(a), sec(b), d) && d.t >= kShort ? describe(d, have_, max_mhz_) : "";
  }
  void loop(const std::string& pci) {
    Meters m;
    m.open(pci);
    {
      std::lock_guard<std::mutex> g(mx_);
      have_ = m.have, max_mhz_ = m.max_mhz;
    }
    auto has = [&](What w) { return (m.have >> w & 1u) != 0; };
    LOG_INF("inferzero: each answer's line in the log is followed by the chip's: %s%s%s (ARC_CHIP_LOG=0: off)\n",
            has(MHZ) ? "GPU clock, " : "", has(CHIP_J) || has(GPU_J) ? "watts, " : "",
            "CPU use, temperatures where Core Temp or GPU-Z runs");
    double mhz = 0, clock_sum = 0, power_sum = 0, heat_sum = 0, last = 0, temps[4] = {};
    bool power = false, heat = false;
    uint64_t of = 0;
    Sample x;
    std::unique_lock<std::mutex> g(mx_);
    for (;;) {
      cv_.wait(g, [&] { return runs_ > 0; });
      const uint64_t now_of = stretch_;
      g.unlock();
      const double mhz0 = mhz;
      const bool power0 = power, heat0 = heat;
      m.read(x, mhz, power, heat);
      double cpu_c = 0, gpu_c = 0;
      Meters::temperatures(cpu_c, gpu_c);
      x.t = sec(clock::now());
      if (now_of == of) {  // (the middle of two readings for the time between them)
        const double dt = x.t - last;
        clock_sum += dt * (mhz0 + mhz) / 2;
        power_sum += dt * (power0 + power) / 2, heat_sum += dt * (heat0 + heat) / 2;
        if (cpu_c > 0) temps[0] += dt * cpu_c, temps[1] += dt;
        if (gpu_c > 0) temps[2] += dt * gpu_c, temps[3] += dt;
      }
      of = now_of, last = x.t;
      x.v[MHZ] = clock_sum, x.v[POWER_CAP] = power_sum, x.v[HEAT_CAP] = heat_sum;
      for (int i = 0; i < 4; ++i) x.v[CPU_C + i] = temps[i];
      g.lock();
      if (now_of != stretch_) continue;  // (another stretch began meanwhile: this reading is the old one's)
      h_.add(x);
      cv_.wait_for(g, kEvery, [&] { return runs_ == 0 || stretch_ != now_of; });
    }
  }
};

}  // namespace chiplog
