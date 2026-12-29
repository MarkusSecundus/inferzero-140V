// Neutrino-2's trellis experts on the GPU: how long a token's expert products take, for each form of the decoder
// (bench/neutrino_bench.cl), before the engine is built around one. The weights are the converted file's own
// (tools/convert_neutrino.cpp); the activations and the experts chosen
// are random. Every form is checked against the CPU decoder (src/neutrino.h) before it is timed: the integer sums of
// every row of one expert of each rate, exactly.
// A token is the model's 48 layer passes (24 layers, 6-17 three times), each 8 experts: a gate / up launch, then a down
// launch. The rotations, the activation and the routing are not here.
// usage: neutrino_bench <Neutrino-2.gguf> [form ...]   from the repository's root; a form is the kernel's options in
//        quotes ("-DSG=16 -DDOT=1"); without any, a list of them
// env: NT_TOKENS (tokens a round, 8), NT_ROUNDS (3), NT_LAYERS (24; fewer: the layers loaded, repeated), NT_ROWS
// (vectors
//      a pass for -DTM > 1), NT_SHARE (1: those vectors choose the same experts), NT_WGS (work-groups a launch),
//      NT_CHECK (1; 0 no check), NT_GAPS=1 (a wait after each launch), NT_TILES (only the first so many expert tiles of
//      a launch: its time against its work gives a launch's fixed cost)
#include "../src/clrt.h"
#include "../src/neutrino.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <thread>

static int env(const char* k, int def) { return getenv(k) ? atoi(getenv(k)) : def; }
static int def_of(const std::string& o, const char* name, int def) {
  const size_t p = o.find(std::string("-D") + name + "=");
  return p == std::string::npos ? def : atoi(o.c_str() + p + strlen(name) + 3);
}
static const std::string kBase = "-cl-std=CL3.0 -cl-mad-enable ";
constexpr int kExperts = 128, kUsed = 8, kRows = 2304, kWide = 32;

// One matrix kind of a layer
struct Mat {
  int tpr = 0;  // tiles a row
  std::vector<int> rate, first;  // (an expert's; first in units of 32 words)
  const GgufTensor *ix = nullptr, *sc = nullptr, *data = nullptr;
  cl_mem b = nullptr, bs = nullptr;
  size_t bytes = 0;
};

static void source_tile(const Mat& m, int e, int row, int tile, uint16_t* w) {
  const int nw = neutrino::tile_words(m.rate[e]);
  const uint16_t* base = (const uint16_t*)m.data->data + ((size_t)m.first[e] + (size_t)(row / kWide) * m.tpr * nw)
      * kWide + row % kWide;
  for (int i = 0; i < nw; ++i) w[i] = base[(size_t)(tile * nw + i) * kWide];
}

static Mat load(ClRt& cl, const GgufFile& f, const std::string& p, int tpr) {
  Mat m;
  m.tpr = tpr;
  m.ix = &f.get(p + ".tc_index"), m.sc = &f.get(p + ".tc_scale"), m.data = &f.get(p + ".tc_data");
  for (int e = 0; e < kExperts; ++e) {
    int32_t v[2];
    memcpy(v, m.ix->data + (size_t)e * 8, 8);
    neutrino::check_rate(v[1]);
    if (v[0] % kWide) throw std::runtime_error(p + ": an expert that starts inside a block of rows");
    m.rate.push_back(v[1]), m.first.push_back(v[0] / kWide);
  }
  m.bytes = m.data->nbytes;
  m.b = cl.buffer(CL_MEM_READ_ONLY, m.bytes, m.data->data);
  m.bs = cl.buffer(CL_MEM_READ_ONLY, m.sc->nbytes, m.sc->data);
  return m;
}

struct Acts {  // rows of tpr * 576 int8 activations, random like a rotated input's
  int rows = 0, tpr = 0;
  std::vector<int8_t> a;
  cl_mem b = nullptr, bs = nullptr;  // (as they are; scale and half sum)
  Acts(ClRt& cl, int rows_, int tpr_, uint32_t seed) : rows(rows_), tpr(tpr_), a((size_t)rows_ * tpr_ * 576) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 33.0f);
    for (auto& v : a) v = (int8_t)std::clamp(std::lround(nd(rng)), -127l, 127l);
    std::vector<float> sc((size_t)rows * tpr * 2);
    for (size_t k = 0; k < sc.size() / 2; ++k) {
      int sum = 0;
      for (int i = 0; i < 576; ++i) sum += a[k * 576 + i];
      sc[2 * k] = 1.0f, sc[2 * k + 1] = 0.5f * sum;
    }
    b = cl.buffer(CL_MEM_READ_ONLY, a.size(), a.data());
    bs = cl.buffer(CL_MEM_READ_ONLY, sc.size() * 4, sc.data());
  }
};

struct Form {
  std::string opts;
  int sg, sgn, tm, ck;
  cl_kernel k;
  cl_mem book;
  size_t gws, lws;
  std::vector<double> tok, gu, dn;
};

struct Pass { cl_mem tiles, arow; int n = 0; };
static Pass make_pass(ClRt& cl, const Mat& m, const std::vector<std::pair<int, int>>& es,
    const std::vector<int>& rows) {
  // (es: the experts and their slots, in slot order; rows: each slot's activation row)
  std::vector<int> t;
  int slot = 0;
  for (auto [e, n] : es) {
    const int v[8] = {e, m.rate[e], m.first[e], slot, n, 0, 0, 0};
    t.insert(t.end(), v, v + 8);
    slot += n;
  }
  Pass p;
  p.n = (int)es.size();
  p.tiles = cl.buffer(CL_MEM_READ_ONLY, t.size() * 4, t.data());
  p.arow = cl.buffer(CL_MEM_READ_ONLY, rows.size() * 4, rows.data());
  return p;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: neutrino_bench <Neutrino-2.gguf> [\"-DSGN=4\" ...]\n");
    return 2;
  }
  try {
    GgufFile f(argv[1]);
    if (f.get_int("neutrino.layout", 0) !=
        neutrino::kLayout) throw std::runtime_error("not a converted Neutrino-2 file of this layout");
    const int8_t* book = (const int8_t*)f.get("neutrino.expert_codebook").data;
    ClRt cl;
    if (!cl.init()) return 1;
    printf("%s\n", cl.device_id.c_str());
    int bmax = 0;  // (the largest value: how far SGN 1's table may be scaled)
    for (int i = 0; i < 4096; ++i) bmax = std::max(bmax, std::abs((int)book[i]));

    // the experts
    const int nl = std::clamp(env("NT_LAYERS", 24), 1, 24);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Mat> gu, dn;
    size_t bytes = 0;
    for (int l = 0; l < nl; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      gu.push_back(load(cl, f, p + "ffn_gate_up_exps", 4)), dn.push_back(load(cl, f, p + "ffn_down_exps", 2));
      bytes += gu.back().bytes + dn.back().bytes;
    }
    CL_CHECK(clFinish(cl.queue));
    printf("%d layers' experts: %.2f GB in %.1f s | codebook's largest value %d\n", nl, bytes / 1e9,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), bmax);

    std::vector<std::string> list(argv + 2, argv + argc);
    if (list.empty())
      list = {"-DCK=3", "-DCK=9", "-DSGN=1 -DCK=9", "-DSGN=5", "-DSGN=8", "-DSGN=7", "-DSG=16 -DDOT=1"};
    // (SGN 1: entries x with x + 1/2 = value * fold, the fold that keeps the rounding error smallest)
    double fold = 1, ferr = 1e9;
    for (double k = 0.8; k * bmax <= 127.4; k += 0.0005) {
      double e = 0;
      for (int i = 0; i < 4096; ++i) { const double v = book[i] * k, d = std::floor(v) + 0.5 - v; e += d * d; }
      e = std::sqrt(e / 4096) / k;
      if (e < ferr) ferr = e, fold = k;
    }
    std::vector<int8_t> book1(4096);
    for (int i = 0; i < 4096; ++i) book1[i] = (int8_t)std::floor(book[i] * fold);
    cl_mem bbook = cl.buffer(CL_MEM_READ_ONLY, 4096, book), bbook1 = cl.buffer(CL_MEM_READ_ONLY, 4096, book1.data());
    // (SGN 9: 32,768 entries: bits 0-1 the turn, with bits 9-10 on top; 2-11 the codebook's entry, 12-14 the signs of
    //  the first three values)
    std::vector<uint32_t> book9(32768);
    for (int x = 0; x < 32768; ++x) {
      const int8_t* e = book + 4 * (x >> 2 & 1023);
      for (int i = 0; i < 4; ++i) {
        const int v = e[(i + (x ^ x >> 9)) & 3];
        book9[x] |= (uint32_t)(uint8_t)(int8_t)(i < 3 && x >> (12 + i) & 1 ? -v : v) << (8 * i);
      }
    }
    cl_mem bbook9 = cl.buffer(CL_MEM_READ_ONLY, book9.size() * 4, book9.data());
    const std::string src = read_file("bench/neutrino_bench.cl");
    std::vector<Form> forms;
    int tmax = 1;
    {  // (the forms compiled side by side, 4 at a time; built again below from the kernel cache)
      std::atomic<size_t> next{0};
      std::vector<std::thread> th;
      for (int i = 0; i < 4; ++i)
        th.emplace_back([&] {
          for (size_t j; (j = next++) < list.size();) clReleaseProgram(cl.build(src, kBase + list[j]));
        });
      for (auto& t : th) t.join();
    }
    for (const auto& o : list) {
      Form fm;
      fm.opts = o, fm.sg = def_of(o, "SG", 32), fm.sgn = def_of(o, "SGN", 0), fm.tm = def_of(o, "TM", 1), fm.ck =
          def_of(o, "CK", 3);
      fm.k = cl.kernel(cl.build(src, kBase + o), "nt_mv");
      fm.book = fm.sgn == 1 ? bbook1 : fm.sgn == 9 ? bbook9 : bbook;  // (-DVI=1: with -DSGN=9)
      fm.lws = 1024;
      fm.gws = fm.lws * (size_t)env("NT_WGS", def_of(o, "WGS", fm.sg == 32 && fm.sgn != 9 ? 16 : 8));
      tmax = std::max(tmax, fm.tm);
      printf("%-46s spill %zu bytes\n", o.c_str(), cl.spill_bytes(fm.k));
      forms.push_back(fm);
    }

    const int M = std::max(1, env("NT_ROWS", tmax));  // (vectors a pass)
    Acts agu(cl, std::max(M, 8), 4, 1), adn(cl, kUsed * std::max(M, 8), 2, 2);
    cl_mem out = cl.buffer(CL_MEM_READ_WRITE, (size_t)kUsed * std::max(M, 8) * 4 * kRows * 4);
    int only = 1 << 30;  // (NT_TILES, once the check is done)
    const std::vector<int> zero(64 * 16, 0);
    // (-DDYN's counters, one a launch, in turn)
    cl_mem bctr = cl.buffer(CL_MEM_READ_WRITE, zero.size() * 4, zero.data());
    int seq = 0;
    auto launch = [&](const Form& fm, const Mat& m, const Acts& a, const Pass& p) {
      int N = kRows, tpr = m.tpr, n = std::min(p.n, only);
      int cs = seq++ & 63;
      set_args(fm.k, 0, m.b, m.bs, fm.book, p.tiles, p.arow, a.b, a.bs, out, n, N, tpr, bctr, cs);
      cl_event ev = nullptr;
      CL_CHECK(clEnqueueNDRangeKernel(cl.queue, fm.k, 1, nullptr, &fm.gws, &fm.lws, 0, nullptr, &ev));
      return ev;
    };

    // ---- each form against the CPU decoder
    if (env("NT_CHECK", 1)) {
      bool all = true;
      for (auto& fm : forms) {
        double worst = 0, rms = 0;
        size_t bad = 0, cnt = 0;
        for (int kind = 0; kind < 2; ++kind) {
          const Mat& m = kind ? dn[0] : gu[0];
          const Acts& a = kind ? adn : agu;
          std::vector<std::pair<int, int>> es;
          std::vector<int> rows;
          for (int r = 4; r <= 8; ++r)
            for (int e = 0; e < kExperts; ++e)
              if (m.rate[e] == r) {
                const int n = std::min(fm.tm, r % fm.tm + 1);  // (full and partly filled tiles)
                es.push_back({e, n});
                for (int i = 0; i < n; ++i) rows.push_back((int)(rows.size() * 3 + 1) % a.rows);
                break;
              }
          const Pass p = make_pass(cl, m, es, rows);
          const size_t slots = rows.size();
          std::vector<float> o(slots * m.tpr * kRows, fm.ck < 9 ? 0.0f : NAN);  // (CK < 9: the rows start at zero)
          CL_CHECK(clEnqueueWriteBuffer(cl.queue, out, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
          clReleaseEvent(launch(fm, m, a, p));
          CL_CHECK(clEnqueueReadBuffer(cl.queue, out, CL_TRUE, 0, o.size() * 4, o.data(), 0, nullptr, nullptr));
          size_t slot = 0;
          for (auto [e, n] : es)
            for (int i = 0; i < n; ++i, ++slot)
              for (int row = 0; row < kRows; ++row) {
                int64_t whole = 0;
                for (int t = 0; t < m.tpr; ++t) {
                  uint16_t w[72];
                  int8_t v[neutrino::kTile];
                  source_tile(m, e, row, t, w);
                  neutrino::decode_tile(w, m.rate[e], book, v);
                  const int8_t* x = a.a.data() + ((size_t)rows[slot] * m.tpr + t) * neutrino::kTile;
                  int s = 0;
                  for (int j = 0; j < neutrino::kTile; ++j) s += (int)v[j] * x[j];
                  whole += s;
                  if (fm.ck < 9) {
                    int32_t g;
                    memcpy(&g, &o[slot * kRows + row], 4);
                    if (t + 1 == m.tpr) bad += g != whole, ++cnt, worst = std::max(worst, std::fabs((double)(g
                        - whole)));
                    continue;
                  }
                  uint16_t h;
                  memcpy(&h, m.sc->data + ((size_t)e * kRows + row) * 2, 2);
                  const float sc = fp16_to_f32(h) * (1.0f / 36.0f);
                  double g = o[(slot * m.tpr + t) * kRows + row] / sc;
                  if (fm.sgn == 1) g /= fold;
                  const double d = std::isfinite(g) ? std::fabs(g - s) : 1e9;
                  worst = std::max(worst, d), rms += d * d, ++cnt;
                  bad += d > (fm.sgn == 1 ? 3000.0 : 0.5 + 1e-5 * std::fabs((double)s));
                }
              }
        }
        printf("check %-46s %zu sums, %zu wrong, largest difference %.2f (rms %.2f)%s\n", fm.opts.c_str(), cnt, bad,
            worst,
               std::sqrt(rms / cnt), fm.opts.find("PROBE") != std::string::npos ? "  (a probe: wrong by design)" : bad
                   ? "  <-- WRONG" : "");
        fflush(stdout);
        if (bad && fm.opts.find("PROBE") == std::string::npos) all = false;
      }
      if (!all) return 1;
    }

    only = env("NT_TILES", only);
    // ---- a token's 48 passes
    const int ntok = env("NT_TOKENS", 8), rounds = env("NT_ROUNDS", 3);
    std::vector<int> order;
    for (int l = 0; l < 6; ++l) order.push_back(l);
    for (int r = 0; r < 3; ++r)
      for (int l = 6; l < 18; ++l) order.push_back(l);
    for (int l = 18; l < 24; ++l) order.push_back(l);
    const bool share = env("NT_SHARE", 0) != 0, gaps = env("NT_GAPS", 0) != 0;
    std::mt19937 rng(11);
    // (the passes of each vectors-a-tile: an expert's vectors in tiles of tm)
    struct Tok { std::vector<Pass> gu, dn; };
    std::vector<int> tms;
    for (auto& fm : forms) if (std::find(tms.begin(), tms.end(), fm.tm) == tms.end()) tms.push_back(fm.tm);
    std::vector<std::vector<Tok>> toks(tms.size(), std::vector<Tok>(ntok));
    double rd = 0, tiles1 = 0;
    for (int t = 0; t < ntok; ++t)
      for (int il0 : order) {
        const int il = il0 % nl;
        std::vector<std::vector<int>> who(kExperts);  // (expert -> its vectors)
        std::vector<int> ids(kExperts);
        std::iota(ids.begin(), ids.end(), 0);
        for (int v = 0; v < M; ++v) {
          if (!v || !share) std::shuffle(ids.begin(), ids.end(), rng);
          for (int j = 0; j < kUsed; ++j) who[ids[j]].push_back(v);
        }
        for (size_t q = 0; q < tms.size(); ++q) {
          std::vector<std::pair<int, int>> es;
          std::vector<int> r0, r1;
          for (int e = 0; e < kExperts; ++e)
            for (size_t i = 0; i < who[e].size(); i += tms[q]) {
              const int n = (int)std::min(who[e].size() - i, (size_t)tms[q]);
              es.push_back({e, n});
              for (int j = 0; j < n; ++j) r0.push_back(who[e][i + j]), r1.push_back((int)r1.size());
              if (!q) rd += (double)kRows / kWide * 9 * 64 * (4 * gu[il].rate[e] + 2 * dn[il].rate[e]), ++tiles1;
            }
          toks[q][t].gu.push_back(make_pass(cl, gu[il], es, r0));
          toks[q][t].dn.push_back(make_pass(cl, dn[il], es, r1));
        }
      }
    printf("\n%d tokens a round, %d vector%s a pass, %.1f expert tiles a pass, %.0f MB of weights a token\n", ntok, M,
           M > 1 ? (share ? "s with the same experts" : "s with experts of their own") : "", tiles1 / ntok / 48,
               rd / ntok / 1e6);
    for (int r = 0; r <= rounds; ++r)  // (round 0: a warm-up)
      for (auto& fm : forms) {
        const size_t q = std::find(tms.begin(), tms.end(), fm.tm) - tms.begin();
        std::vector<cl_event> eg, ed;
        CL_CHECK(clFinish(cl.queue));
        const auto a = std::chrono::steady_clock::now();
        for (int t = 0; t < ntok; ++t)
          for (size_t i = 0; i < order.size(); ++i) {
            const int il = order[i] % nl;
            eg.push_back(launch(fm, gu[il], agu, toks[q][t].gu[i]));
            if (gaps) CL_CHECK(clFinish(cl.queue));
            ed.push_back(launch(fm, dn[il], adn, toks[q][t].dn[i]));
            if (gaps) CL_CHECK(clFinish(cl.queue));
            else if (i % 12 == 11) CL_CHECK(clFlush(cl.queue));
          }
        CL_CHECK(clFinish(cl.queue));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()
            - a).count() / ntok;
        double g = 0, d = 0;
        for (auto e : eg) { g += ClRt::event_ms(e); clReleaseEvent(e); }
        for (auto e : ed) { d += ClRt::event_ms(e); clReleaseEvent(e); }
        if (r) fm.tok.push_back(ms), fm.gu.push_back(g / ntok), fm.dn.push_back(d / ntok);
      }
    printf("%-46s %12s %10s %10s %10s %9s\n", "form", "ms a token", "best", "gate/up", "down", "GB/s");
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (auto& fm : forms)
      printf("%-46s %12.2f %10.2f %10.2f %10.2f %9.1f\n", fm.opts.c_str(), med(fm.tok),
          *std::min_element(fm.tok.begin(), fm.tok.end()),
             med(fm.gu), med(fm.dn), rd / ntok / 1e6 / med(fm.tok));
    return 0;
  } catch (const std::exception& e) {
    LOG_ERR("error: %s\n", e.what());
    return 1;
  }
}
