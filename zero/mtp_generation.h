// Greedy acceptance shared by runz's one-GPU and tensor-split MTP paths.
#pragma once
#include "../src/logits_scan.h"
#include <chrono>
#include <cstdio>
#include <functional>
#include <vector>

struct MtpPass {
  std::vector<int> drafts;
  const std::vector<float>* logits = nullptr;
  std::vector<int> best;  // (each row's first maximum, when the rows stayed on the GPU)
  std::vector<int> parent;  // (a tree of drafts: the row of each one's parent, row 0 the token; empty: a path)
  std::function<void(const std::vector<int>&)> tree_done;  // (then, instead of verify_done: the accepted rows)
  std::function<int(int)> choose;  // (the token drawn from a row; none: its first maximum)
  bool copied = false;
  double draft_ms = 0, verify_ms = 0;
};
struct MtpRunStats {
  int steps = 0, accepted = 0, drafted = 0, copy_steps = 0, copy_drafted = 0, copy_accepted = 0;
  int acc_hist[17] = {};  // (passes by their accepted drafts, 0 .. 16)
  double draft_ms = 0, verify_ms = 0, done_ms = 0;
};

// The paths supply their own draft/verify and rollback calls; token acceptance, generation limits, logits dumps and
// counters stay shared so both paths retain the same greedy behavior.
template <typename DraftVerify, typename VerifyDone>
MtpRunStats run_mtp_generation(std::vector<int>& gen, int& tok, int n_gen, int eos, size_t vocab, FILE* dl,
                               DraftVerify&& draft_verify, VerifyDone&& verify_done) {
  MtpRunStats stats;
  auto argmax_row = [&](const std::vector<float>& logits, int row) {
    return (int)logit_scan::first_max(logits.data() + row * vocab, vocab);
  };
  while ((int)gen.size() < n_gen) {
    gen.push_back(tok);
    if (tok == eos || (int)gen.size() >= n_gen) break;
    MtpPass pass = draft_verify(tok, gen);
    const std::vector<float>& logits = *pass.logits;
    // (the rows' first maxima as found on the GPU, the way the server reads them; else searched for in the rows)
    const auto pick = [&](int row) {
      if (pass.choose) return pass.choose(row);
      return row < (int)pass.best.size() ? pass.best[row] : argmax_row(logits, row);
    };
    stats.draft_ms += pass.draft_ms;
    stats.verify_ms += pass.verify_ms;
    int accepted = 0, next = pick(0);
    if (dl) fwrite(logits.data(), sizeof(float), vocab, dl);
    bool stop = false;
    std::vector<int> rows;  // (a tree's accepted rows)
    int row = 0;
    const auto follow = [&](int t) {  // the row of token t after `row`, -1: not drafted
      if (pass.parent.empty())
        return accepted < (int)pass.drafts.size() && pass.drafts[accepted] == t ? accepted + 1 : -1;
      for (int j = 0; j < (int)pass.parent.size(); ++j)
        if (pass.parent[j] == row && pass.drafts[j] == t) return j + 1;
      return -1;
    };
    for (int to; (to = follow(next)) > 0;) {
      row = to, rows.push_back(to);
      gen.push_back(next);
      ++accepted;
      if (next == eos || (int)gen.size() >= n_gen) { stop = true; break; }
      next = pick(row);
      if (dl) fwrite(logits.data() + row * vocab, sizeof(float), vocab, dl);
    }
    const auto done_start = std::chrono::steady_clock::now();
    if (!pass.parent.empty()) pass.tree_done(rows);
    else if (!pass.drafts.empty()) verify_done(accepted);  // (none worth checking: the token ran alone)
    stats.done_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - done_start).count();
    ++stats.steps;
    stats.drafted += (int)pass.drafts.size();
    stats.accepted += accepted;
    ++stats.acc_hist[std::min(accepted, 16)];
    if (pass.copied) ++stats.copy_steps, stats.copy_drafted += (int)pass.drafts.size(), stats.copy_accepted += accepted;
    if (stop) break;
    tok = next;
  }
  return stats;
}
