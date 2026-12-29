// The chip's line behind each answer in the server's log (src/chip_log.h): the averages between two moments, the words,
// and this machine's own readings under a load of one core.
// Build: .\build.ps1 tests\test_chip_log.cpp   Run: .\bin\test_chip_log.exe   (prints ALL OK)
#include "../src/chip_log.h"
#include <cmath>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
using namespace chiplog;

int main() {
  const unsigned all = (1u << N_WHAT) - 1;
  // 10 s: 1,900 MHz and 25 W, then from the fifth second on 1,300 MHz held down at 17 W
  {
    History h;
    Sample d;
    CHECK(!h.between(0, 10, d));
    Sample x;
    for (int i = 0; i <= 40; ++i) {
      h.add(x);
      const bool low = i >= 20;
      const double mhz = low ? 1300 : 1900, held = low ? 1 : 0, watts = low ? 17 : 25;
      const double w[N_WHAT] = {mhz, held, 0, watts, 2, 8, 2.4, 8, 0.8};
      x.t += 0.25;
      for (int k = 0; k < N_WHAT; ++k) x.v[k] += 0.25 * w[k];
    }
    CHECK(h.between(0, 5, d) && std::fabs(d.v[MHZ] / d.t - 1900) < 1e-6 && d.v[POWER_CAP] < 1e-9);
    CHECK(describe(d, all, 1950) == "GPU 1900 of 1950 MHz, 25.0 W (GPU 8.0, CPU 2.0), "
                                    "CPU 30 % busy (other programs 20)");
    CHECK(h.between(6.1, 9.3, d) && std::fabs(d.t - 3.2) < 1e-9);
    CHECK(describe(d, all, 1950) == "GPU 1300 of 1950 MHz (power limit 100 % of the time), 17.0 W (GPU 8.0, CPU 2.0), "
                                    "CPU 30 % busy (other programs 20)");
    CHECK(h.between(0, 10, d) && std::fabs(d.v[MHZ] / d.t - 1600) < 1e-6 && std::fabs(d.v[CHIP_J] / d.t - 21) < 1e-6);
    CHECK(h.between(4.9, 5.1, d) && std::fabs(d.v[MHZ] / d.t - 1600) < 1e-6);  // (between samples: a straight line)
    CHECK(h.between(-3, 99, d) && std::fabs(d.t - 10) < 1e-9);  // (cut to what was sampled)
    CHECK(!h.between(11, 12, d) && !h.between(3, 3, d) && !h.between(5, 4, d));
    // what a machine does not offer is left out
    CHECK(h.between(6, 9, d));
    CHECK(describe(d, 0, 0).empty());
    CHECK(describe(d, 1u << GPU_J, 0) == "GPU 8.0 W");
    CHECK(describe(d, 1u << CHIP_J, 0) == "17.0 W");
    CHECK(describe(d, 1u << CPU_ALL | 1u << CPU_BUSY | 1u << CPU_OWN, 0) == "CPU 30 % busy (other programs 20)");
    d.v[HEAT_CAP] = d.t / 4, d.v[POWER_CAP] = 0;
    CHECK(describe(d, 1u << MHZ, 0) == "GPU 1300 MHz (heat limit 25 % of the time)");
    d.v[POWER_CAP] = d.t / 2;
    CHECK(describe(d, 1u << MHZ, 0) == "GPU 1300 MHz (power limit 50 % of the time, heat limit 25 % of the time)");
    d.v[CPU_C] = 84 * d.t, d.v[CPU_C_S] = d.t, d.v[GPU_C] = 56 * d.t, d.v[GPU_C_S] = d.t;
    CHECK(describe(d, 1u << CHIP_J, 0) == "17.0 W, CPU 84 C, GPU 56 C");
    d.v[CPU_C] /= 3, d.v[CPU_C_S] /= 3;  // (known for a third of the time only)
    CHECK(describe(d, 1u << CHIP_J, 0) == "17.0 W, GPU 56 C");
    d.v[CHIP_J] = -1;  // (a counter that started again)
    CHECK(describe(d, 1u << CHIP_J, 0) == "GPU 56 C");
    h.clear();
    CHECK(!h.between(0, 10, d));
  }
  // the ring forgets the oldest
  {
    History h;
    Sample x, d;
    for (size_t i = 0; i < History::kKept + 100; ++i) x.t = (double)i, h.add(x);
    CHECK(h.between(0, 1e9, d) && std::fabs(d.t - (double)(History::kKept - 1)) < 1e-9);
  }
  // this machine: a stretch with one core at work, a gap, a stretch without
  {
    Watch& w = Watch::get();
    w.open("");
    w.open("");
    std::this_thread::sleep_for(std::chrono::milliseconds(700));  // (the counters open)
    std::string busy, quiet;
    for (int k = 0; k < 2; ++k) {
      Watch::Run a, b;  // (two requests at once)
      const auto t0 = chiplog::clock::now(), t1 = t0 + std::chrono::milliseconds(300);
      auto t2 = t0;
      while ((t2 = chiplog::clock::now()) - t0 < std::chrono::milliseconds(1500))
        if (k) std::this_thread::sleep_for(std::chrono::milliseconds(5));
      (k ? quiet : busy) = w.line(t0, t1, t2);
      CHECK(w.line(t1, t2, t2).find("generation") == std::string::npos);
    }
    printf("one core at work: %s\nquiet:            %s\n", busy.c_str(), quiet.c_str());
    CHECK(busy.rfind("generation ", 0) == 0);  // (the first part is too short to say anything)
    CHECK(busy.find("% busy (other programs ") != std::string::npos && quiet.find("% busy") != std::string::npos);
  }
  printf(fails ? "%d FAILED\n" : "ALL OK\n", fails);
  return fails != 0;
}
