// runz's --state-save F / --state-load F (gyro-s5): a long prompt's engine state kept in a file, so benchmarks at a
// long context start from it in seconds instead of running the prompt each time. The state is the server's saved
// conversation (zero/engine_sessions.h: every KV cache, QSA's pooled keys, DeltaNet's states, the MTP block's cache):
//   --state-save F  after the prompt (a text prompt: then the run ends; --bench-pp: its last run, then tg as before)
//   --state-load F  the state first, the prompt on top of it: a text prompt is a new turn after it (its prompt speed
//                   is the prefill at that depth, then generation, with --mtp drafted); --bench-pp's N tokens likewise,
//                   each run from the loaded state
// The file holds whether the MTP block was loaded and the attention's layout: save and load with the same --mtp and
// fast / precise mode, else the load is refused. One GPU only. Kept apart from runz.cpp (one-line hooks there) so the
// branch rebases onto upstream's runz easily.
//
// --batch F [--repeats N]: several measurements in one process, the model loaded once. F's lines (# comments):
//   NAME text N FILE     FILE's text as a turn (tokenized without BOS: it continues the loaded state), then N
//                        greedy tokens (drafted with --mtp, as runz's text prompt)
//   NAME pp N TOKENS     TOKENS synthetic tokens as one prompt (as --bench-pp's), then N plain tokens (as its tg)
//   NAME replay N FILE   FILE: a rendered conversation of a Qwen model, its assistant turns written by the model. The
//   rest
//                        runs as prompts; the turns are drafted through, a draft being right where it is what stands
//                        there: real text at its own randomness, the same for every setting. N: tokens at most.
//                        ARC_REPLAY_TURNS=A=1+B=2|A=2: settings taken in turns, 8 steps each, and a line for each;
//                        ARC_REPLAY_TRACE=F: per step its confidences (ARC_MTP_RULE) and the right drafts
//   NAME sample N FILE   FILE: a rendered conversation as replay's. The model writes each assistant turn itself (N
//                        tokens at most; temperature ARC_SAMPLE_T or 1, top-k 20, top-p 0.95, seed ARC_SAMPLE_SEED +
//                        the turn), as the server does, then the file's own turn goes in and the next begins.
//                        ARC_REPLAY_TURNS=A=1|A=2: each turn written once a setting from the same state. With
//                        ARC_DRAFT_NOISE 1 and 2 the text is the same but for rounding, so the
//                        steps compare one to one; the line says where a turn's texts part
//   NAME turns N FILE    FILE: a rendered conversation as replay's. How far this engine's answers are from a
//                        reference's (precise mode, another build): only the assistant's turns count, the text the
//                        model writes. The rest runs as prompts, the turns (N tokens in all, ARC_TURNS_EACH a turn at
//                        most, 128) in checks of ARC_TURNS_ROWS rows (4). ARC_TURNS_SAVE=F writes the reference: each
//                        place's 64 likeliest tokens, and at a turn's start and every 64 tokens 32 tokens written
//                        greedily. ARC_TURNS_REF=F: the KL against it, the same first token, and where the 32 tokens
//                        part. One round, no warm-up. (Counting where 32 greedy tokens part: the idea of Unsloth's
//                        "Divergence-300 @32", https://unsloth.ai/docs/basics/unsloth-dynamic-v3-ggufs; the places
//                        and the KL beside it are ours)
//   NAME[VAR=VALUE,...]  the variables set while that case runs, then put back: an A/B in one process of a switch the
//                        engine reads at each call (a switch read once, a static, keeps its first value)
// Each case starts from --state-load's state (else from position 0). First one untimed round of every case with at
// most 16 tokens generated (kernels and pages warm), then N rounds (default 3), the order reversed every other round
// (A B C, C B A, ...), then the first case once more against its median: the drift over the batch (heat, power).
// The table: each case's median and min-max. Greedy cases make the same tokens every round; the table says if not.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct RunzState {
  std::string save, load, batch;
  int repeats = 3;
  bool any() const { return !save.empty() || !load.empty() || !batch.empty(); }
};
inline RunzState& runz_state() {
  static RunzState s;
  return s;
}

// The position --state-load's file was saved at, 0 without one (its header: version 2 holds it in word 7,
// DeepSeek-V4.1's version 3 in word 6); the context must hold it as well as the prompt and the tokens after it.
inline int runz_state_depth() {
  const std::string& p = runz_state().load;
  if (p.empty()) return 0;
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) return 0;
  int32_t h[8] = {};
  const bool ok = fread(h, 4, 8, f) == 8;
  fclose(f);
  if (!ok || h[0] != 0x53435241) return 0;  // ("ARCS", Engine::kStateMagic)
  return std::max(0, h[1] == 3 ? h[6] : h[7]);
}

// Before a timed prompt: the loaded state (said with its position and time), or the engine reset as before.
template <class E>
bool runz_state_start(E& eng, bool quiet = false) {
  const std::string& p = runz_state().load;
  if (p.empty()) {
    eng.reset();
    // (ARC_BENCH_POS=N, for timing a model at a depth without its prompt: the next token is number N, the caches before
    //  it hold whatever they held. The work is the depth's, the text means nothing)
    if (const char* e = getenv("ARC_BENCH_POS"); e && atoi(e) > 0) eng.pos = std::min(atoi(e), eng.ctx - 1);
    return true;
  }
  const auto t0 = std::chrono::steady_clock::now();
  FILE* f = fopen(p.c_str(), "rb");
  const bool ok = f && eng.load_state(f);
  if (f) fclose(f);
  if (!ok) {
    LOG_ERR("--state-load %s: not loaded (a missing file, another model, or saved with another --mtp / mode)\n",
            p.c_str());
    return false;
  }
  if (!quiet)
    printf("state loaded: position %d from %s (%.1f s)\n", eng.pos, p.c_str(),
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return true;
}

// After the prompt: the state written to --state-save's file (through a temporary file, so a cut run leaves no half
// file).
template <class E>
bool runz_state_save(E& eng) {
  const std::string& p = runz_state().save;
  if (p.empty()) return true;
  const auto t0 = std::chrono::steady_clock::now();
  const std::string tmp = p + ".tmp";
  FILE* f = fopen(tmp.c_str(), "wb");
  bool ok = f && eng.save_state(f, 0);
  if (f) ok = fclose(f) == 0 && ok;
  std::error_code ec;
  if (ok) std::filesystem::rename(tmp, p, ec);
  if (!ok || ec) {
    std::filesystem::remove(tmp, ec);
    LOG_ERR("--state-save %s: not saved (this model's state cannot be saved, or the disk is full)\n",
        p.c_str());
    return false;
  }
  printf("state saved: position %d to %s (%.2f GB, %.1f s)\n", eng.pos, p.c_str(),
         (double)std::filesystem::file_size(p, ec) / 1e9,
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return true;
}

// ---------------------------------------------------------------- --batch
struct RunzCase {
  std::string name, kind;  // kind: "text", "pp", "replay" or "sample"
  std::vector<int> turn, end;  // (replay: the tokens that open an assistant turn and the one that ends it)
  int n = 0;               // tokens generated
  std::vector<int> toks;   // the prompt
  std::vector<std::pair<std::string, std::string>> env;  // NAME[VAR=VALUE,...]: set while the case runs
};
// (a case's variables set for its run, then put back: an A/B of a switch read at each call, in one process)
struct RunzCaseEnv {
  std::vector<std::pair<std::string, std::string>> old;
  explicit RunzCaseEnv(const RunzCase& c) {
    for (const auto& [k, v] : c.env) {
      const char* o = getenv(k.c_str());
      old.push_back({k, o ? o : ""});
      plat::set_env(k.c_str(), v.c_str());
    }
  }
  ~RunzCaseEnv() {
    for (const auto& [k, v] : old) plat::set_env(k.c_str(), v.c_str());  // ("" on Windows: unset)
  }
};
inline std::vector<RunzCase>& runz_cases() {
  static std::vector<RunzCase> c;
  return c;
}

// --batch's cases read and tokenized before the engine loads; the context they need beyond the loaded state, 0
// without --batch. (Vocab, GgufFile: src/tokenizer.h, zero/engine.h, included before this file)
inline int runz_batch_need(const std::string& model) {
  const RunzState& st = runz_state();
  if (st.batch.empty()) return 0;
  std::ifstream f(st.batch, std::ios::binary);
  if (!f) throw std::runtime_error("--batch " + st.batch + ": cannot read it");
  GgufFile g(model);
  Vocab v(g);
  auto& cs = runz_cases();
  cs.clear();
  int need = 0;
  for (std::string line; std::getline(f, line);) {
    if (const size_t h = line.find('#'); h != std::string::npos) line.resize(h);
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
    std::istringstream ss(line);
    RunzCase c;
    if (!(ss >> c.name)) continue;
    std::string arg;
    const bool line_ok = (bool)(ss >> c.kind >> c.n);
    // (kinds that go through a conversation)
    const bool turns = c.kind == "replay" || c.kind == "sample" || c.kind == "turns";
    if (!line_ok || (c.kind != "text" && c.kind != "pp" && !turns) || c.n < 0 || !std::getline(ss >> std::ws, arg))
      throw std::runtime_error("--batch: a line is NAME text N FILE or NAME pp N TOKENS, not: " + line);
    if (const size_t lb = c.name.find('['); lb != std::string::npos) {  // NAME[VAR=VALUE,...]
      if (c.name.back() != ']') throw std::runtime_error("--batch: " + c.name + ": NAME[VAR=VALUE,...]");
      std::stringstream es(c.name.substr(lb + 1, c.name.size() - lb - 2));
      for (std::string kv; std::getline(es, kv, ',');) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0) throw std::runtime_error("--batch: " + c.name + ": VAR=VALUE");
        c.env.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
      }
    }
    if (turns) c.turn = v.encode("<|im_start|>assistant\n<think>"), c.end = v.encode("<|im_end|>");
    if (c.kind != "pp") {
      std::ifstream tf(arg, std::ios::binary);
      std::stringstream text;
      text << tf.rdbuf();
      if (!tf || text.str().empty()) throw std::runtime_error("--batch: " + c.name + ": cannot read " + arg);
      c.toks = v.encode(text.str());
    } else {
      const int t = atoi(arg.c_str());
      if (t < 1) throw std::runtime_error("--batch: " + c.name + ": TOKENS must be 1 or more");
      c.toks.resize(t);
      for (int i = 0; i < t; ++i) c.toks[i] = 1000 + (i * 7919) % 50000;  // (as --bench-pp's)
    }
    need = std::max(need, (int)c.toks.size() + c.n + 16);
    cs.push_back(std::move(c));
  }
  if (cs.empty()) throw std::runtime_error("--batch " + st.batch + ": no cases");
  return need;
}

struct RunzMeas {
  double pp_tps = 0, gen_tps = 0, acc = -1, tpp = 0;  // prompt / generation tok/s; MTP's accepted share, tokens a pass
  uint64_t hash = 0;                                   // the generated tokens' FNV-1a
  int ng = 0;                                          // tokens generated
};

// One case from the loaded state: its prompt timed, then its tokens (the first of them from the prompt's logits).
template <class E>
RunzMeas runz_case_run(E& eng, const RunzCase& c, int n_gen, int eos) {
  RunzMeas m;
  const RunzCaseEnv env(c);
  if (!runz_state_start(eng, true)) throw std::runtime_error("--batch: the state did not load");
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<float>& lg = eng.forward(c.toks.data(), (int)c.toks.size());
  const double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  m.pp_tps = c.toks.size() / pms * 1000.0;
  // (ARC_BATCH_PAUSE_MS, a case's switch: an idle pause between the prompt and the timed generation, to tell the
  //  heat or power budget the prompt used from the generation's own speed)
  if (const char* ps = getenv("ARC_BATCH_PAUSE_MS"); ps && *ps && atoi(ps) > 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(atoi(ps)));
  std::vector<int> gen;
  const auto t1 = std::chrono::steady_clock::now();
  if (c.kind == "pp") {  // (as --bench-pp's tg: one token a step, the GPU's argmax where the engine compacts rows)
    std::vector<typename E::CompactRow> amax;
    std::vector<float> row;
    int tok = 1000;
    for (int i = 0; i < n_gen; ++i) {
      if (!eng.compact_ok()) {
        const auto& l = eng.forward(&tok, 1);
        tok = (int)logit_scan::first_max(l.data(), l.size());
      } else {
        eng.defer_logits = true;
        const auto& l = eng.forward(&tok, 1);
        eng.defer_logits = false;
        int ht = -1;
        if (!eng.compact_pending()) tok = (int)logit_scan::first_max(l.data(), l.size());
        else if (eng.head_argmax(ht)) tok = ht;
        else {
          eng.compact_logits(1, 0.0f, 0, {}, amax);
          if (amax[0].complete && !amax[0].cand.empty()) tok = amax[0].cand[0].first;
          else {
            eng.full_row(0, row);
            tok = (int)logit_scan::first_max(row.data(), row.size());
          }
        }
      }
      gen.push_back(tok);
    }
  } else {
    int tok = (int)logit_scan::first_max(lg.data(), lg.size());
    if (eng.has_mtp) {  // (as runz's text prompt with --mtp)
      eng.draft_none_ok = true;
      std::vector<int> hist(c.toks);
      const MtpRunStats s = run_mtp_generation(
          gen, tok, n_gen, eos, (size_t)eng.hp.n_vocab, nullptr,
          [&](int token, const std::vector<int>& generated) {
            hist.resize(c.toks.size());
            hist.insert(hist.end(), generated.begin(), generated.end() - 1);
            MtpPass pass;
            pass.drafts = eng.mtp_draft(token, eng.opt.mtp_drafts, &hist);
            pass.copied = eng.last_draft_copy();
            pass.logits = pass.drafts.empty() ? &eng.forward(&token, 1) : &eng.verify(token, pass.drafts);
            return pass;
          },
          [&](int accepted) { eng.verify_done(accepted); });
      if (s.steps) m.acc = 100.0 * s.accepted / std::max(1, s.drafted), m.tpp = (double)gen.size() / s.steps;
    } else {
      for (int i = 0; i < n_gen; ++i) {
        gen.push_back(tok);
        if (tok == eos) break;
        const auto& l = eng.forward(&tok, 1);
        tok = (int)logit_scan::first_max(l.data(), l.size());
      }
    }
  }
  const double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
  m.gen_tps = gen.empty() ? 0 : gen.size() / gms * 1000.0;
  m.ng = (int)gen.size();
  m.hash = 1469598103934665603ull;
  for (int t : gen) m.hash = (m.hash ^ (uint32_t)t) * 1099511628211ull;
  return m;
}

// One conversation gone through again (--batch's "replay")
template <class E>
RunzMeas runz_replay(E& eng, const RunzCase& c, int n_gen, bool say) {
  using clock = std::chrono::steady_clock;
  const RunzCaseEnv env(c);
  if (!runz_state_start(eng, true)) throw std::runtime_error("--batch: the state did not load");
  struct Turn {
    RunzCase set;
    double ms = 0, tok = 0, pass_ms[9] = {};
    int steps = 0, made = 0, checked = 0, right = 0, pass_n[9] = {};
  };
  std::vector<Turn> ts;
  {
    std::stringstream es(getenv("ARC_REPLAY_TURNS") ? getenv("ARC_REPLAY_TURNS") : "");
    for (std::string one; std::getline(es, one, '|');) {
      Turn t;
      t.set.name = one;
      std::stringstream vs(one);
      for (std::string kv; std::getline(vs, kv, '+');)
        if (const size_t eq = kv.find('='); eq != std::string::npos) t.set.env.push_back({kv.substr(0, eq), kv.substr(eq
            + 1)});
      ts.push_back(std::move(t));
    }
    if (ts.empty()) ts.resize(1);
  }
  FILE* tr = say && getenv("ARC_REPLAY_TRACE") ? fopen(getenv("ARC_REPLAY_TRACE"), "a") : nullptr;
  const std::vector<int>& P = c.toks;
  eng.draft_none_ok = true;
  RunzMeas m;
  double pms = 0, gms = 0;
  size_t at = 0, pn = 0;
  int drafted = 0, right = 0, steps = 0;
  while (at < P.size() && m.ng < n_gen) {
    const auto it = std::search(P.begin() + at, P.end(), c.turn.begin(), c.turn.end());
    if (it == P.end()) break;
    const size_t from = (size_t)(it - P.begin()) + c.turn.size();
    size_t to = from;
    while (to < P.size() && P[to] != c.end[0]) ++to;
    if (to >= P.size()) break;
    auto t0 = clock::now();
    eng.forward(P.data() + at, (int)(from - at));
    pms += std::chrono::duration<double, std::milli>(clock::now() - t0).count(), pn += from - at;
    std::vector<int> hist;
    for (size_t i = from; i < to && m.ng < n_gen;) {  // (P[i]: chosen, not run yet)
      Turn& t = ts[(size_t)(steps / 8) % ts.size()];
      const RunzCaseEnv te(t.set);
      t0 = clock::now();
      const std::vector<int> d = eng.mtp_draft(P[i], eng.opt.mtp_drafts, &hist);
      const auto tv = clock::now();
      int ok = 0;
      if (d.empty()) eng.forward(&P[i], 1);
      else {
        eng.verify(P[i], d);
        while (ok < (int)d.size() && i + 1 + ok < to && d[ok] == P[i + 1 + ok]) ++ok;
        eng.verify_done(ok);
      }
      const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
      const int T = std::min(8, 1 + (int)d.size());
      t.pass_ms[T] += std::chrono::duration<double, std::milli>(clock::now() - tv).count(), ++t.pass_n[T];
      if (tr) {
        fprintf(tr, "%zu %d", i, ok);
        for (float p : eng.draft_conf) fprintf(tr, " %.4f", p);
        fprintf(tr, "\n");
      }
      t.ms += ms, t.tok += 1 + ok, ++t.steps, t.checked += (int)d.size(), t.right += ok, gms += ms;
      t.made += (int)std::max(d.size(), eng.draft_conf.size());
      drafted += (int)d.size(), right += ok, ++steps;
      i += 1 + ok, m.ng += 1 + ok, at = std::min(i, to);
    }
    if (at < to) break;
  }
  if (tr) fclose(tr);
  if (say)
    for (const Turn& t : ts) {
      if (!t.steps) continue;
      printf("  replay %-34s %6.2f tok/s | %5.0f tokens, %4d steps of %.2f ms, %.2f tokens a step | drafts a step: "
             "made "
             "%.2f, checked %.2f, right %.2f | ms by rows:", t.set.name.empty() ? "(as it is)" : t.set.name.c_str(),
             1000 * t.tok / t.ms, t.tok, t.steps, t.ms / t.steps, t.tok / t.steps, (double)t.made / t.steps,
             (double)t.checked / t.steps, (double)t.right / t.steps);
      for (int T = 1; T <= 8; ++T)
        if (t.pass_n[T]) printf(" %d: %.1f x %d", T, t.pass_ms[T] / t.pass_n[T], t.pass_n[T]);
      printf("\n");
    }
  m.pp_tps = pms > 0 ? pn / pms * 1000 : 0, m.gen_tps = gms > 0 ? m.ng / gms * 1000 : 0;
  m.acc = 100.0 * right / std::max(1, drafted), m.tpp = (double)m.ng / std::max(1, steps);
  return m;
}

// The settings of ARC_REPLAY_TURNS ("A=1+B=2|A=2"), one without a name when there are none
inline std::vector<RunzCase> runz_settings() {
  std::vector<RunzCase> r;
  std::stringstream es(getenv("ARC_REPLAY_TURNS") ? getenv("ARC_REPLAY_TURNS") : "");
  for (std::string one; std::getline(es, one, '|');) {
    RunzCase t;
    t.name = one;
    std::stringstream vs(one);
    for (std::string kv; std::getline(vs, kv, '+');)
      if (const size_t eq = kv.find('='); eq != std::string::npos)
        t.env.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
    r.push_back(std::move(t));
  }
  if (r.empty()) r.resize(1);
  return r;
}

// A conversation's assistant turns written by the model itself (--batch's "sample")
template <class E>
RunzMeas runz_sample(E& eng, const RunzCase& c, int n_gen, bool say) {
  using clock = std::chrono::steady_clock;
  const RunzCaseEnv env(c);
  if (!runz_state_start(eng, true)) throw std::runtime_error("--batch: the state did not load");
  const std::vector<RunzCase> set = runz_settings();
  struct Tot {
    double ms = 0, pass_ms[9] = {};
    int tok = 0, steps = 0, checked = 0, right = 0, pass_n[9] = {};
  };
  std::vector<Tot> tot(set.size());
  const std::vector<int>& P = c.toks;
  const int V = (int)eng.hp.n_vocab;
  const uint64_t seed0 = getenv("ARC_SAMPLE_SEED") ? strtoull(getenv("ARC_SAMPLE_SEED"), nullptr, 10) : 1;
  RunzMeas m;
  double pms = 0;
  size_t pn = 0;
  int turn_no = 0;
  for (size_t at = 0; at < P.size();) {
    const auto it = std::search(P.begin() + at, P.end(), c.turn.begin(), c.turn.end());
    if (it == P.end()) break;
    const size_t from = (size_t)(it - P.begin()) + c.turn.size();
    auto t0 = clock::now();
    const std::vector<float> first = eng.forward(P.data() + at, (int)(from - at));
    pms += std::chrono::duration<double, std::milli>(clock::now() - t0).count(), pn += from - at;
    at = from;
    if ((int)from + n_gen + 16 > eng.ctx) break;
    eng.snapshot(0);
    std::vector<std::vector<int>> texts;
    for (size_t k = 0; k < set.size(); ++k) {
      // (every other turn in the other order: heat)
      const size_t q = turn_no % 2 ? set.size() - 1 - k : k;
      const RunzCaseEnv te(set[q]);
      if (!eng.restore(0)) throw std::runtime_error("--batch: the turn's state cannot be put back");
      Tot& u = tot[q];
      SamplingParams sp;
      sp.seed = seed0 + (uint64_t)turn_no, sp.has_seed = true;
      if (const char* e = getenv("ARC_SAMPLE_T"); e && *e) sp.temperature = std::clamp((float)atof(e), 0.0f, 2.0f);
      Sampler sampler(sp);
      const int mode = eng.draft_noise_mode();
      sampler.set_noise(mode != 0);
      std::vector<int> gen, hist(P.begin(), P.begin() + from);
      int t = sampler.sample(first, gen);
      eng.draft_none_ok = true;
      t0 = clock::now();
      while ((int)gen.size() < n_gen && t != c.end[0]) {
        gen.push_back(t);
        hist.resize(from);
        hist.insert(hist.end(), gen.begin(), gen.end() - 1);
        if (mode == 1) eng.draft_view = sampler.noise_view(gen.size());
        const std::vector<int> d = eng.mtp_draft(t, eng.opt.mtp_drafts, &hist);
        eng.draft_view = {};
        const auto tv = clock::now();
        eng.defer_logits = eng.compact_ok();
        const std::vector<float>& l = d.empty() ? eng.forward(&t, 1) : eng.verify(t, d);
        eng.defer_logits = false;
        std::vector<typename E::CompactRow> rows;
        const bool compact = eng.compact_pending();
        if (compact) eng.compact_logits(1 + (int)d.size(), 64.0f, (uint32_t)sp.top_k + 1, {}, rows);
        int ok = 0;
        for (;; ++ok) {
          int x = -1;
          bool have = false;
          if (compact) {
            Sampler::SparseRow r;
            r.V = rows[ok].V, r.cut = rows[ok].cut, r.complete = rows[ok].complete;
            r.cand = rows[ok].cand, r.extra = rows[ok].extra;
            have = sampler.sample_sparse(r, gen, x);
          }
          if (!have) {
            std::vector<float> full;
            if (compact) eng.full_row(ok, full);
            else full.assign(l.begin() + (size_t)ok * V, l.begin() + (size_t)(ok + 1) * V);
            x = sampler.sample(full, gen);
          }
          t = x;
          if (ok >= (int)d.size() || x != d[ok] || (int)gen.size() >= n_gen || x == c.end[0]) break;
          gen.push_back(x);
        }
        if (!d.empty()) eng.verify_done(ok);
        const int T = std::min(8, 1 + (int)d.size());
        u.pass_ms[T] += std::chrono::duration<double, std::milli>(clock::now() - tv).count(), ++u.pass_n[T];
        ++u.steps, u.checked += (int)d.size(), u.right += ok;
      }
      u.ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count(), u.tok += (int)gen.size();
      if (texts.size() < set.size()) texts.resize(set.size());
      texts[q] = std::move(gen);
    }
    eng.draft_none_ok = false;
    if (!eng.restore(0)) throw std::runtime_error("--batch: the turn's state cannot be put back");
    if (say) {
      printf("  turn %d at %zu: %zu tokens", turn_no + 1, from, texts[0].size());
      for (size_t q = 1; q < texts.size(); ++q) {
        const size_t n = std::min(texts[0].size(), texts[q].size());
        size_t i = 0;
        while (i < n && texts[0][i] == texts[q][i]) ++i;
        if (i == n && texts[0].size() == texts[q].size()) printf(", the same in setting %zu", q + 1);
        else printf(", setting %zu parts at %zu of %zu", q + 1, i, texts[q].size());
      }
      printf("\n");
      fflush(stdout);
    }
    ++turn_no;
    m.ng += (int)texts[0].size();
    if (!say) break;  // (the warm-up: one turn)
  }
  for (size_t q = 0; say && q < set.size(); ++q) {
    const Tot& u = tot[q];
    if (!u.steps) continue;
    printf("  sample %-34s %6.2f tok/s | %5d tokens, %4d steps of %.2f ms, %.3f tokens a step | drafts a step: "
           "checked %.2f, right %.2f | ms by rows:",
           set[q].name.empty() ? "(as it is)" : set[q].name.c_str(), 1000 * u.tok / u.ms, u.tok,
           u.steps, u.ms / u.steps, (double)u.tok / u.steps, (double)u.checked / u.steps, (double)u.right / u.steps);
    for (int T = 1; T <= 8; ++T)
      if (u.pass_n[T]) printf(" %d: %.1f x %d", T, u.pass_ms[T] / u.pass_n[T], u.pass_n[T]);
    printf("\n");
  }
  m.pp_tps = pms > 0 ? pn / pms * 1000 : 0, m.gen_tps = tot[0].ms > 0 ? 1000 * tot[0].tok / tot[0].ms : 0;
  m.acc = 100.0 * tot[0].right / std::max(1, tot[0].checked), m.tpp = (double)tot[0].tok / std::max(1, tot[0].steps);
  return m;
}

// The assistant's turns of a conversation against a reference's (--batch's "turns")
template <class E>
RunzMeas runz_turns(E& eng, const RunzCase& c) {
  static std::set<std::string> done;  // (the warm-up and the drift run would only repeat it)
  RunzMeas m;
  m.ng = 1, m.pp_tps = m.gen_tps = 1;
  if (!done.insert(c.name).second) return m;
  const RunzCaseEnv env(c);
  if (!runz_state_start(eng, true)) throw std::runtime_error("--batch: the state did not load");
  constexpr int KT = 64, NG = 32;
  const char *sv = getenv("ARC_TURNS_SAVE"), *rf = getenv("ARC_TURNS_REF");
  const int rows = std::clamp(getenv("ARC_TURNS_ROWS") ? atoi(getenv("ARC_TURNS_ROWS")) : 4, 1, 4);
  const int each = getenv("ARC_TURNS_EACH") ? std::max(8, atoi(getenv("ARC_TURNS_EACH"))) : 128;
  struct Place { int id[KT]; float lp[KT]; };
  std::map<int, Place> ref;
  std::map<int, std::vector<int>> rgen;
  // (records: 0, place, 64 ids, 64 log-probabilities; 1, place, 32 ids)
  if (rf && *rf) {
    FILE* f = fopen((std::string(rf) + "." + c.name).c_str(), "rb");
    if (!f) throw std::runtime_error("--batch: no reference " + std::string(rf) + "." + c.name);
    int h[2];
    while (fread(h, 4, 2, f) == 2) {
      if (h[0] == 0 && fread(&ref[h[1]], sizeof(Place), 1, f) != 1) break;
      if (h[0] == 1) {
        auto& g = rgen[h[1]];
        g.resize(NG);
        if (fread(g.data(), 4, NG, f) != NG) break;
      }
    }
    fclose(f);
  }
  FILE* out = sv && *sv ? fopen((std::string(sv) + "." + c.name).c_str(), "wb") : nullptr;
  const std::vector<int>& P = c.toks;
  const int V = (int)eng.hp.n_vocab;
  double kl_sum = 0, kl_max = 0, nll = 0;
  int n = 0, top = 0, wide = 0, scored = 0, texts = 0, same = 0, turn_no = 0;
  std::vector<int> part;
  const auto place = [&](const float* l, int at) {  // the scores that choose P[at]
    int ix[KT];
    logit_scan::top_k(l, V, KT, ix);
    const float mx = l[ix[0]];
    const double lz = mx + std::log(logit_scan::exp_sum(l, V, mx));
    nll -= l[P[at]] - lz, ++n;
    if (out) {
      Place p;
      for (int k = 0; k < KT; ++k) p.id[k] = ix[k], p.lp[k] = (float)(l[ix[k]] - lz);
      const int h[2] = {0, at};
      fwrite(h, 4, 2, out), fwrite(&p, sizeof p, 1, out);
    }
    const auto r = ref.find(at);
    if (r == ref.end()) return;
    double kl = 0, a = 0, b = 0;
    for (int k = 0; k < KT; ++k) {
      const double p = std::exp((double)r->second.lp[k]), q = l[r->second.id[k]] - lz;
      kl += p * (r->second.lp[k] - q), a += p, b += std::exp(q);
    }
    const double ta = std::max(1e-12, 1 - a), tb = std::max(1e-12, 1 - b);
    kl += ta * std::log(ta / tb);
    kl_sum += kl, kl_max = std::max(kl_max, kl), wide += kl > 0.3, top += r->second.id[0] == ix[0], ++scored;
  };
  const auto write = [&](const std::vector<float>& l0, int at) {  // 32 tokens from here, then the state put back
    eng.snapshot(0);
    std::vector<int> g;
    int t = (int)logit_scan::first_max(l0.data(), V);
    for (;;) {
      g.push_back(t);
      if ((int)g.size() == NG) break;
      const std::vector<float>& l = eng.forward(&t, 1);
      t = (int)logit_scan::first_max(l.data(), V);
    }
    if (!eng.restore(0)) throw std::runtime_error("--batch: the turn's state cannot be put back");
    if (out) {
      const int h[2] = {1, at};
      fwrite(h, 4, 2, out), fwrite(g.data(), 4, NG, out);
    }
    const auto r = rgen.find(at);
    if (r == rgen.end()) return;
    int i = 0;
    while (i < NG && g[i] == r->second[i]) ++i;
    ++texts, same += i == NG;
    if (i < NG) part.push_back(i);
  };
  for (size_t at = 0; at < P.size() && n < c.n;) {
    const auto it = std::search(P.begin() + at, P.end(), c.turn.begin(), c.turn.end());
    if (it == P.end()) break;
    const size_t from = (size_t)(it - P.begin()) + c.turn.size();
    size_t to = from;
    while (to < P.size() && P[to] != c.end[0]) ++to;
    std::vector<float> l = eng.forward(P.data() + at, (int)(from - at));
    ++turn_no;
    size_t i = from, next = from;  // (P[i]: the next token to go in; l: the scores that choose it)
    const size_t stop = std::min(to, from + (size_t)each);
    while (i < stop) {
      place(l.data(), (int)i);
      if (i >= next) write(l, (int)i), next = i + 64;
      const int T = (int)std::min<size_t>(rows, stop - i);
      if (T == 1) {
        l = eng.forward(&P[i], 1);
      } else {
        const std::vector<float>& r = eng.verify(P[i], std::vector<int>(P.begin() + i + 1, P.begin() + i + T));
        for (int k = 0; k + 1 < T; ++k) place(r.data() + (size_t)k * V, (int)i + k + 1);
        l.assign(r.begin() + (size_t)(T - 1) * V, r.begin() + (size_t)T * V);
        eng.verify_done(T - 1);
      }
      i += T;
    }
    at = i;
  }
  if (out) fclose(out);
  std::sort(part.begin(), part.end());
  printf("  turns %-24s %5d tokens of %d turns, up to place %d, perplexity %.3f", c.name.c_str(), n, turn_no, eng.pos,
         std::exp(nll / std::max(1, n)));
  if (scored)
    printf(" | KL %.4f (max %.2f, %d above 0.3), the same first token %.1f %%", kl_sum / scored, kl_max, wide,
           100.0 * top / scored);
  if (texts)
    printf(" | 32 tokens: %d of %d the same, half of the others part by token %d", same, texts,
           part.empty() ? 0 : part[part.size() / 2] + 1);
  printf("\n");
  fflush(stdout);
  return m;
}

// The whole batch; runz's exit code.
template <class E>
int runz_batch(E& eng, int eos) {
  const auto& cs = runz_cases();
  const int R = std::max(1, runz_state().repeats), C = (int)cs.size();
  const auto runz_case_run = [](E& e, const RunzCase& c, int n, int eos_) {
    if ((c.kind == "replay" || c.kind == "sample" || c.kind == "turns") && !e.has_mtp)
      throw std::runtime_error("--batch: " + c.kind + " needs --mtp");
    if (c.kind == "sample") return runz_sample(e, c, n, n == c.n);
    if (c.kind == "turns") return runz_turns(e, c);
    return c.kind == "replay" ? runz_replay(e, c, n, n == c.n) : ::runz_case_run(e, c, n, eos_);
  };
  // (every draft count's kernels built, as runz's text prompt)
  if (eng.has_mtp) eng.warm_up_once(cs[0].toks[0], false);
  if (!runz_state().load.empty()) {
    if (!runz_state_start(eng)) return 1;  // (said once, with its position)
  }
  auto line = [&](const char* tag, const RunzCase& c, const RunzMeas& m) {
    printf("%-8s %-28s prompt %6zu tok %8.1f tok/s | gen %4d tok %7.2f tok/s", tag, c.name.c_str(), c.toks.size(),
           m.pp_tps, m.ng, m.gen_tps);
    if (m.acc >= 0) printf(" | MTP %.1f %%, %.2f tok/pass", m.acc, m.tpp);
    printf("\n");
    fflush(stdout);
  };
  for (const RunzCase& c : cs) line("warm-up", c, runz_case_run(eng, c, std::min(c.n, 16), eos));
  std::vector<std::vector<RunzMeas>> all(C);
  for (int r = 0; r < R; ++r)
    for (int j = 0; j < C; ++j) {
      const int i = r % 2 ? C - 1 - j : j;
      all[i].push_back(runz_case_run(eng, cs[i], cs[i].n, eos));
      line(("round " + std::to_string(r + 1)).c_str(), cs[i], all[i].back());
    }
  // (not a "sample" case: it compares its settings turn by turn, in both orders)
  const RunzMeas drift = cs[0].kind == "sample" ? all[0][0] : runz_case_run(eng, cs[0], cs[0].n, eos);
  line("drift", cs[0], drift);
  auto stat = [](std::vector<double> v, double& lo, double& hi) {
    std::sort(v.begin(), v.end());
    lo = v.front(), hi = v.back();
    return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
  };
  printf("\nbatch: %d case(s), %d round(s), order reversed every other round; median (min-max)\n", C, R);
  printf("%-28s %8s %-24s %-24s %s\n", "case", "prompt", "prompt tok/s", "gen tok/s", "MTP accepted, same tokens");
  double med0 = 0;  // (the first case's median: generation, or its prompt where it generates nothing)
  const bool by_gen = cs[0].n > 0;
  for (int i = 0; i < C; ++i) {
    std::vector<double> pp, tg;
    bool same = true;
    for (const RunzMeas& m : all[i]) pp.push_back(m.pp_tps), tg.push_back(m.gen_tps), same = same && m.hash ==
        all[i][0].hash;
    double plo, phi, glo, ghi;
    const double pm = stat(pp, plo, phi), gm = stat(tg, glo, ghi);
    if (i == 0) med0 = by_gen ? gm : pm, same = same && drift.hash == all[0][0].hash;
    char a[64], b[64];
    snprintf(a, sizeof a, "%.1f (%.1f-%.1f)", pm, plo, phi);
    snprintf(b, sizeof b, "%.2f (%.2f-%.2f)", gm, glo, ghi);
    char acc[48] = "-";
    if (all[i][0].acc >= 0) snprintf(acc, sizeof acc, "%.1f %%", all[i][0].acc);
    printf("%-28s %8zu %-24s %-24s %s, %s\n", cs[i].name.c_str(), cs[i].toks.size(), a, b, acc, same ? "yes" : "NO");
  }
  const double d = by_gen ? drift.gen_tps : drift.pp_tps;
  if (med0 > 0)
    printf("drift: %s's %s at the end %.2f tok/s against its median %.2f (%+.1f %%)\n", cs[0].name.c_str(),
           by_gen ? "generation" : "prompt", d, med0, 100.0 * (d / med0 - 1));
  return 0;
}
