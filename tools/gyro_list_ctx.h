// gyro-s5 (2026-12-16): the model list without --ctx auto's dry loads.
//
// Upstream's list (`serverz --list-models`, read by zero-server, zero-pi's Pi model list and the launcher) works out
// each model's automatic context with dry loads, cached in ctx-auto.txt under a key that holds the GPU memory size.
// Every change of the iGPU's memory share (Intel Graphics Software) or a reboot that reports another size threw the
// cache away: the next start re-probed every model on disk, 3 minutes on the laptop (Gyro-S with its MTP head the
// slowest), though the start named its model and its context. Here the list's context of a model is the one it was last
// loaded with (ctx-last.txt, written by the server at each load), else 80,000 tokens, at most the trained context. No
// dry load: a context that does not fit is told at load, where the server's own memory plan sizes the expert cache.
//
// ARC_LIST_CTX_AUTO=1: upstream's automatic contexts in the list again. Hooks (kept to single lines in upstream's
// files, so rebases meet no conflicts): server_catalog.h list_ctx's first line, server_load.h after its "loaded in"
// line.
#pragma once

constexpr int kGyroListCtx = 80000;  // (the list's context of a model never loaded here)

static bool gyro_list_ctx_auto() {
  static const bool on = getenv("ARC_LIST_CTX_AUTO") && atoi(getenv("ARC_LIST_CTX_AUTO")) != 0;
  return on;
}
static std::string gyro_ctx_last_file() { return plat::path_narrow(app_dir()) + ARC_DATA "ctx-last.txt"; }

// the context path was last loaded with (0: never), lines "path\tctx", the last one of a path counting
static int gyro_ctx_last(const std::string& path) {
  std::ifstream f(gyro_ctx_last_file());
  const std::string key = lower_ascii(path);
  int ctx = 0;
  for (std::string line; std::getline(f, line);) {
    const size_t t = line.find('\t');
    if (t != std::string::npos && line.compare(0, t, key) == 0) ctx = atoi(line.c_str() + t + 1);
  }
  return ctx;
}

// the server's load: path's context remembered (the file rewritten without the path's older lines, kept small)
static void gyro_ctx_last_save(const std::string& path, int ctx) {
  if (ctx <= 0) return;
  const std::string key = lower_ascii(path), file = gyro_ctx_last_file();
  std::vector<std::string> keep;
  {
    std::ifstream f(file);
    for (std::string line; std::getline(f, line);)
      if (!line.empty() && line.compare(0, line.find('\t'), key) != 0) keep.push_back(line);
  }
  keep.push_back(key + "\t" + std::to_string(ctx));
  std::error_code ec;
  std::filesystem::create_directories(std::filesystem::path(file).parent_path(), ec);
  const std::string tmp = file + ".tmp";
  {
    std::ofstream o(tmp, std::ios::trunc);
    for (const std::string& l : keep) o << l << "\n";
    if (!o) return;
  }
  std::filesystem::rename(tmp, file, ec);
  if (ec) std::filesystem::remove(tmp, ec);
}

// list_ctx's hook: true with out filled when the list takes no automatic context (the default)
static bool gyro_list_ctx(const std::string& path, AutoCtx& out) {
  if (gyro_list_ctx_auto()) return false;
  out = AutoCtx();
  out.ctx = gyro_ctx_last(path);
  if (out.ctx <= 0) {
    out.ctx = kGyroListCtx;
    try {
      const GgufFile g(path);
      const int64_t trained = g.get_int(g.get_str("general.architecture", "") + ".context_length", 0);
      if (trained > 0 && trained < out.ctx) out.ctx = (int)trained;
    } catch (const std::exception&) {}
  }
  return true;
}
