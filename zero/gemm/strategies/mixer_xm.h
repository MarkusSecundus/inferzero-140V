// The hyper-connection mixers of a prompt chunk in 16-bit floats on the matrix units (zero/kernels/hc_xm.cl;
// ARC_HC_XM): Qwen4 on Xe2-LPG in fast mode, instead of hc_mix's int8 form. A part of class Engine (zero/engine.h),
// included inside the class body, not a header of its own.
//
// From a chunk's first layer to its last its residual streams lie in x_ (or the chunk's view of it) as halves in tiles
// of 16 tokens, in the buffer's first half; the streams' 1 / rms follow in its second half. Whoever reads the streams
// as floats comes after hx_leave (the n-gram block, the end of the layers: the head, the MTP block). hc_gate_, which
// the int8 form fills with gates, holds the small arrays between these kernels.

  cl_mem hx_w_[2][2] = {};             // the staged rows: [attention / FFN mixer][down / up]
  const void* hx_own_[2] = {};         // (whose they are: a layer's chunks after the first find them made)
  std::set<cl_mem> hx_live_;           // the streams that are in halves now
  // (hco_ holds the block's output as halves in tiles, not floats: until hx_add has read it)
  bool hx_outt_ = false;
  // (that output is still to be added: the next mixer's hx_down does it, or hx_flush)
  bool hx_due_ = false;
  int hx_gi_ = 0;                      // (which of the two hx_g the last hx_lo wrote)
  // (the down projection's outputs: the low rank, the 4 inject logits, zeros)
  int hx_n() const { return hp.hc_lr + 16; }
  std::string hx_defs() const { return hp.qwen4 ? std::string() : " -DE=" + std::to_string(hp.n_embd) + " -DLR="
      + std::to_string(hp.hc_lr); }
  // The register file of three of a prompt chunk's kernels on Xe2-LPG that count much and load little: 128 registers,
  // so eight threads an engine instead of four, as a thread issues only one instruction in four clocks
  // (docs/qwen4-prefill-log.md). No spill, the same bits. ARC_G128, a bit each, all on without it: 1 hx_quant, 2
  // xt_rot, 4 gx_nrot
  static std::string g128(int bit) {
    const char* e = getenv("ARC_G128");
    return !e || !*e || (atoi(e) & bit) != 0 ? std::string() : std::string("-cl-intel-256-GRF-per-thread ");
  }
  cl_kernel hx_kernel(const char* name, const std::string& defs, int bit = 0) { return kernel("hcx2", (bit ? g128(bit)
      : std::string("-cl-intel-256-GRF-per-thread ")) + defs + hx_defs(), name); }
  bool hx_on(int T) const {
    const char* e = getenv("ARC_HC_XM");  // (read at each layer; a chunk's first layer decides, hx_live_)
    const bool on = e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG;
    if (hx_turned_ && T > 8) {  // (no other kernel reads its rows)
      if (!xmx_) throw
          std::runtime_error("the mixers' rows are turned for XMX kernels, which did not pass their check: "
                             "ARC_HC_TURN=0");
      return true;
    }
    return on && T > 8 && cl_.xmx && !cl_.sg8 && hp.hc_xm() && !fn_precise() && !q2mm_ && hp.hc_n == 4
        && max_chunk % 64 == 0 && !dbg_rows && !dfl_ && !tp_on() && opt.pp_size <= 1 && hx_rows_ok(layers_[0]) &&
           // (ARC_FN_RT32: an exact router reads the block input as floats, which these mixers do not write)
           !layers_[0].router_bf16;
  }
  // (Qwen4: down Q8_0, up Q8S; Flash Next Gyro-S: both Q8_0, ARC_OURS_HC_REQ8)
  bool hx_rows_ok(const Layer& L) const {
    if (hp.qwen4 ? hp.hc_lr != 256 || hc_lr_pad() != 256 : hp.hc_lr != 320) return false;
    return L.hc_down[0].N == hx_n() && L.hc_down[0].type == GGML_Q8_0 && !L.hc_down[0].host && L.hc_up[0].type ==
        (hp.qwen4 ? (uint32_t)kHcQ8S : (uint32_t)GGML_Q8_0) && !L.hc_up[0].host;
  }
  // hc_gate_'s parts
  // down's sums [T][4][272] halves
  cl_mem hx_p() { return hc_gate_; }
  // the up projection's input [T][256] halves
  cl_mem hx_a() { return from(hc_gate_, (size_t)max_chunk * 4 * hx_n() * 2); }
  // the streams' weights [T][4] floats, the last block's and the next one's
  cl_mem hx_g(int i) { return from(hc_gate_, (size_t)max_chunk * (i ? (4 * hx_n() + hp.hc_lr) * 2 + 16 + hp.n_embd * 2
      : (4 * hx_n() + hp.hc_lr) * 2)); }
  // the block's input [T][E] halves
  cl_mem hx_m() { return from(hc_gate_, (size_t)max_chunk * ((4 * hx_n() + hp.hc_lr) * 2 + 16)); }
  // the streams' 1 / rms [T][4] floats
  cl_mem hx_rinv() { return from(x_, (size_t)max_chunk * hp.hce() * 2); }
  void hx_copy_back(size_t bytes) { CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hc_gate_, x_, 0, 0, bytes, 0, nullptr,
      nullptr)); }
  // x_'s float rows into tiles, with their 1 / rms
  void hx_enter(int T) {
    const size_t tiles = ((size_t)T + 63) / 64 * 4;
    {
      cl_kernel k = hx_kernel("hx_in", "-DHX_CONV");
      set_args(k, 0, x_, hc_gate_, T);
      size_t gws[2] = {64, tiles}, lws[2] = {16, 1};
      run("hc_conv", k, 2, gws, lws);
    }
    hx_copy_back(tiles * 16 * hp.hce() * 2);
    hx_live_.insert(x_), hx_outt_ = hx_due_ = false;
  }
  void hx_leave(int T) {
    hx_flush(T);
    if (!hx_live_.erase(x_)) return;
    const size_t tiles = ((size_t)T + 15) / 16;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hc_gate_, 0, 0, tiles * 16 * hp.hce() * 2, 0, nullptr, nullptr));
    cl_kernel k = hx_kernel("hx_out", "-DHX_CONV");
    int r0 = 0;
    set_args(k, 0, x_, hc_gate_, r0, T, r0);
    size_t gws[2] = {64, tiles}, lws[2] = {16, 1};
    run("hc_conv", k, 2, gws, lws);
  }
  // ---- a prompt chunk's streams as halves from its first row to its last (ARC_HX_ROWS, 2026-12-28;
  // docs/qwen4-prefill-log.md). Before, the CPU made four copies of each embedding and looked up every n-gram row
  // before the GPU got its first launch (50 ms a 4,096-token chunk, 245 for a prompt's first), and the streams went to
  // floats and back at both ends and around the n-gram block. Now
  //  - hx_feed: one row a token, the GPU makes the streams; the n-gram rows are looked up once the layers before their
  //    block are queued;
  //  - hx_ahead: the next chunk's rows are made ready while the GPU works on this one;
  //  - hx_ple: the n-gram block on the tiles;
  //  - after the last layer the streams stay in tiles: hx_rows_out writes the rows somebody asks for as floats (the
  //    output head, the draft block).
  // Passes of up to 8 rows, batched and verification ones (up to 16 rows) keep their float rows in x_.
  bool hx_rows_ = false;  // (set before the buffers are made: alloc_buffers)
  bool hx_rows_want() const {
    static const bool env = !getenv("ARC_HX_ROWS") || atoi(getenv("ARC_HX_ROWS")) != 0;
    if (fn_part("ARC_FN_PLE16")) return false;  // (that block's exact rows: ple_block)
    return env && hx_turned_ && has_ple() && ple_local() > 0 && !fn_precise() && !tp_on() && opt.pp_size <= 1
        && !dbg_rows && !getenv("ARC_DBG_PLE") && opt.dflash.empty();
  }
  bool hx_rows(int T) const { return hx_rows_ && T > 8 && batch_.empty() && !spec_; }
  // What the buffers hold with it (alloc_buffers): a chunk's streams as halves and their 1 / rms; hc_mix's float rows
  // (small passes, a piece of the draft block's prompt) and the n-gram block's a piece at a time; int8 inputs as wide
  //  as a chunk's products are, not as the streams
  int hx_piece() const { return std::min(max_chunk, 768); }
  int hc_cap() const { return hx_rows_ ? std::max(16, mtp_piece_rows()) : max_chunk; }  // (the most rows hc_mix takes)
  int mtp_piece_rows() const { return std::max(1, hx_rows_ ? std::min(max_chunk / hp.hc_n, hx_piece())
      : max_chunk / hp.hc_n); }
  size_t x_bytes() const { return (size_t)max_chunk * (hx_rows_ ? hp.hce() * 2 + 16 : hp.hce() * 4); }
  size_t hc_gate_bytes() const {
    const size_t M = max_chunk, W = hp.hce();
    if (!hx_rows_) return M * W * 4;
    return std::max({M * ((4 * hx_n() + hp.hc_lr) * 2 + 32 + hp.n_embd * 2), (size_t)std::max(hx_piece(), hc_cap()) * W
        * 4});
  }
  int aq_row_k() const {  // (the widest input of a whole chunk's product)
    return std::max({2 * hp.n_embd, hp.ssm_d_inner, std::max(hp.n_head, mtp_g_nh_) * hp.head_dim, hp.n_ff_exp_pad,
        hp.n_ff_shexp});
  }
  // (before a launch of the forms that these sizes left out)
  void hx_fits(size_t need, cl_mem b, const char* what) const {
    if (hx_rows_ && b && need > b->size) throw std::runtime_error(std::string(what)
        + " needs a larger buffer than this load made: ARC_HX_ROWS=0");
  }
  // host memory the GPU copies a chunk's rows from; filled again once that copy has run
  struct CkStage {
    float* p = nullptr;
    size_t cap = 0;
    zrt::HostEvent ev;
    bool busy = false;
  };
  CkStage ck_x_, ck_ple_;  // (freed with host_ptrs_)
  // (the tokens whose rows they hold, made ahead; the n-gram rows' also has the two tokens before them)
  std::vector<int> ck_xt_, ck_pt_;
  float* ck_room(CkStage& s, size_t n) {
    if (s.busy) zrt::event_wait(s.ev), s.busy = false;
    if (n > s.cap) {
      s.cap = std::max(n, (size_t)max_chunk * hp.n_embd + 64);
      s.p = (float*)zrt::host_alloc(s.cap * 4);
      host_ptrs_.push_back(s.p);
    }
    return s.p;
  }
  // (a copy out of the stage, the last one with the event)
  void ck_copy(CkStage& s, cl_mem dst, size_t off, size_t from, size_t bytes, bool last) {
    if (off + bytes > dst->size) throw std::logic_error("ck_copy: past the buffer");
    zrt::Dev& d = zrt::D();
    s.ev.make(d);
    zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);
    const zrt::WhyDefault why_("write");
    zrt::buf_trace_op("W", dst, off, bytes);
    ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), dst->ptr + off, (const char*)s.p + from, bytes, last ? s.ev.ev
        : nullptr, 0, nullptr));
    if (last) s.busy = true;
  }
  void hx_embed_rows(const int* tokens, int T, const float* const* med, const float* embd = nullptr) {
    const int E = hp.n_embd;
    const size_t rb = tok_embd_->nbytes / hp.n_vocab;
    float* const p = ck_room(ck_x_, (size_t)T * E);
#pragma omp parallel for if (T > 64)
    for (int t = 0; t < T; ++t) {
      float* const r = p + (size_t)t * E;
      if (embd) memcpy(r, embd + (size_t)t * E, (size_t)E * 4);
      else if (med && med[t]) memcpy(r, med[t], (size_t)E * 4);
      else if (tokens[t] < 0 || tokens[t] >= hp.n_vocab) std::fill_n(r, E, 0.0f);
      else dequant_row(tok_embd_->type, tok_embd_->data + (size_t)tokens[t] * rb, E, r);
    }
  }
  // the chunk's first rows into the streams' tiles (x_). late: its n-gram rows wait for their block (ple_late_); else
  // (layer by layer over several chunks) they are made now. embd: an image's rows as they are, every token's id the
  //  image's
  void hx_feed(const int* tokens, int T, bool late, const float* embd = nullptr) {
    const int E = hp.n_embd;
    const float* const* med = embd ? nullptr : media_rows(tokens, T);
    if (embd || med || (int)ck_xt_.size() < T || !std::equal(tokens, tokens + T, ck_xt_.begin())) hx_embed_rows(tokens,
        T, med, embd);
    ck_xt_.clear();
    ck_copy(ck_x_, hco_, 0, 0, (size_t)T * E * 4, true);
    cl_kernel k = hx_kernel("hx_in1", "-DHX_PLE -DPDIL=" + std::to_string(hp.ple_ng));
    set_args(k, 0, hco_, x_, T);
    size_t g = ((size_t)T + 63) / 64 * 64, l = 16;
    run("hc_conv", k, 1, &g, &l);
    hx_live_.insert(x_), hx_outt_ = hx_due_ = false;
    // (an image's rows: <|image_pad|> in the n-gram hash)
    std::vector<int> ids(T, hp.ple_img >= 0 ? hp.ple_img : (int)hp.ple_eos);
    if (!embd)
      for (int t = 0; t < T; ++t)
        if (!med || !med[t]) ids[t] = tokens[t];
    ple_late_ = std::move(ids);
    if (!late) hx_ple_feed();
  }
  void hx_ple_rows(const int* tokens, int T, int p0, int p1) {
    const auto h0 = hclk::now();
    float* const p = ck_room(ck_ple_, (size_t)T * hp.n_embd + 2);
    ple_rows(tokens, T, p0, p1, 0, p);
    hst_ple_ms_ += hms(h0);
  }
  // the n-gram rows of ple_late_ into ple_emb_, and the token ids after them into the layer's state (ple_embed's work)
  // (keep: the rows stay in host memory, hx_ple copies them)
  void hx_ple_feed(bool keep = false) {
    const int T = (int)ple_late_.size(), pl = ple_local();
    const int* const tk = ple_late_.data();
    const bool made = (int)ck_pt_.size() >= T + 2 && ck_pt_[0] == ple_prev_[0] && ck_pt_[1] == ple_prev_[1]
        && std::equal(tk, tk + T, ck_pt_.begin() + 2);
    if (!made) hx_ple_rows(tk, T, ple_prev_[0], ple_prev_[1]);
    ck_pt_.clear();
    ple_prev_[1] = T >= 2 ? tk[T - 2] : ple_prev_[0];
    ple_prev_[0] = tk[T - 1];
    const size_t at = (ck_ple_.cap - 2) * 4;  // (the two ids behind the rows)
    const int32_t v[2] = {ple_prev_[0] + 1, ple_prev_[1] + 1};
    memcpy((char*)ck_ple_.p + at, v, 8);
    ck_copy(ck_ple_, layers_[pl].conv_state, ple_tok_off(), at, 8, false);
    if (!keep) ck_copy(ck_ple_, ple_emb_, 0, 0, (size_t)T * hp.n_embd * 4, true);
    ple_known_ = true;
    ple_late_.clear();
  }
  // the rows of the prompt's next T tokens, made while the GPU works on what is queued (their stages' copies have run
  // by then, or are waited for)
  void hx_ahead(const int* tokens, int T) {
    if (!hx_rows_ || T <= 8 || T > max_chunk || !batch_.empty() || media_rows(tokens, T)) return;
    hx_embed_rows(tokens, T, nullptr);
    ck_xt_.assign(tokens, tokens + T);
    ck_pt_.clear();
    hx_ple_rows(tokens, T, ple_prev_[0], ple_prev_[1]);
    ck_pt_.reserve((size_t)T + 2);
    ck_pt_.push_back(ple_prev_[0]), ck_pt_.push_back(ple_prev_[1]);
    ck_pt_.insert(ck_pt_.end(), tokens, tokens + T);
  }
  // the n-gram block on the tiles: its input a piece at a time (the key's rows are the streams' width), the gates, then
  // the convolution over the whole chunk
  cl_mem hx_pl_ = nullptr;  // (the gates [chunk][4][2], the history's new rows [16][HC E])
  void hx_ple(Layer& L, int T) {
    const int E = hp.n_embd, W = hp.hce(), a32 = act32_for(false), PT = hx_piece();
    hx_flush(T);
    const bool host = !ple_late_.empty();  // (its rows are still in host memory: copied a piece at a time)
    if (host) hx_ple_feed(true);
    if (!hx_pl_) hx_pl_ = buf((size_t)max_chunk * hp.hc_n * 8 + (size_t)16 * W * 4);
    cl_mem tail = from(hx_pl_, (size_t)max_chunk * hp.hc_n * 8);
    const std::string defs = "-DHX_PLE -DPDIL=" + std::to_string(hp.ple_ng);
    const int saved = cur_T_;
    for (int r0 = 0; r0 < T; r0 += PT) {
      const int n = std::min(PT, T - r0), Mp = n >= 128 ? (n + 127) / 128 * 128 : (n + 15) / 16 * 16;
      cur_T_ = n;
      cl_mem val = from(hco_, (size_t)r0 * E * 4);
      if (host) ck_copy(ck_ple_, ple_emb_, 0, (size_t)r0 * E * 4, (size_t)n * E * 4, r0 + n == T);
      quant_rows(host ? ple_emb_ : from(ple_emb_, (size_t)r0 * E * 4), E, Mp, n, a32);
      linear("ple_key", L.ple_key, Mp, hc_gate_, W, 0, 0, a32);
      linear("ple_value", L.ple_value, Mp, val, E, 0, 0, a32);
      cl_kernel k = hx_kernel("hx_ple_gate", defs);
      float eps = hp.eps;
      set_args(k, 0, x_, hc_gate_, hco_, L.ple_nk, L.ple_nq, hx_pl_, r0, eps);
      CL_CHECK(clSetKernelArg(k, 8, 64 * 4, nullptr));
      size_t g = ((size_t)n + 15) / 16 * 64, l = 64;
      launch_bytes((uint64_t)n * (W * 6 + E * 4));
      run("ple", k, 1, &g, &l);
    }
    cur_T_ = saved;
    {
      cl_kernel k = hx_kernel("hx_ple_conv", defs);
      set_args(k, 0, x_, hco_, hx_pl_, ple_hist_, L.ple_cw, L.ple_nc, T);
      size_t g[2] = {(size_t)16 * hp.hc_n, ((size_t)T + 15) / 16}, l[2] = {16, 1};
      launch_bytes((uint64_t)T * (W * 4 + E * 4));
      run("ple", k, 2, g, l);
    }
    int hist = ple_hist(), n = std::min(T, hist), w = W;
    cl_kernel kt = hx_kernel("hx_ple_tail", defs);
    set_args(kt, 0, hco_, hx_pl_, L.ple_nc, tail, T, n);
    size_t gt[2] = {(size_t)W, (size_t)n};
    run("ple", kt, 2, gt, nullptr);
    cl_kernel kh = kernel("ops", "", "ple_hist_update");
    set_args(kh, 0, ple_hist_, tail, w, n, hist);
    size_t g1 = W;
    run("ple", kh, 1, &g1, nullptr);
  }
  // rows r0 .. r0 + n - 1 of the last pass's streams as floats into dst's rows `to` ..: out of the tiles, or a copy of
  // x_'s rows
  void hx_rows_out(cl_mem dst, int r0, int n, int to) {
    const size_t W4 = (size_t)hp.hce() * 4;
    if (!hx_live_.count(x_)) {
      CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, dst, (size_t)r0 * W4, (size_t)to * W4, (size_t)n * W4, 0, nullptr,
          nullptr));
      return;
    }
    if ((size_t)(to + n) * W4 > dst->size) throw std::logic_error("hx_rows_out: past the buffer");
    cl_kernel k = hx_kernel("hx_out", "-DHX_CONV");
    const int t0 = r0 / 16;
    int r = r0 - t0 * 16;
    set_args(k, 0, dst, from(x_, (size_t)t0 * 16 * hp.hce() * 2), r, n, to);
    size_t gws[2] = {64, ((size_t)r + n + 15) / 16}, lws[2] = {16, 1};
    run("hc_conv", k, 2, gws, lws);
  }
  cl_mem hx_f_ = nullptr;  // (the output head's rows as floats: up to 16)
  // the streams += their weights times the block's output (hco_): as halves in tiles it waits for the next mixer, which
  // reads the streams anyway
  void hx_add(int T) {
    hx_due_ = true;
    if (!hx_outt_) hx_flush(T);
  }
  void hx_flush(int T) {
    if (!hx_due_) return;
    cl_kernel k = hx_kernel("hx_add", std::string("-DHX_ADD") + (hx_outt_ ? " -DHX_OUTT" : ""));
    set_args(k, 0, x_, hco_, hx_g(hx_gi_));
    size_t gws[2] = {64, ((size_t)T + 15) / 16}, lws[2] = {16, 1};
    launch_bytes((uint64_t)T * hp.hce() * 4 + (uint64_t)T * hp.n_embd * (hx_outt_ ? 2 : 4));
    run("hc_combine", k, 2, gws, lws);
    hx_due_ = hx_outt_ = false;
  }
  // the mixer in front of block b (0 the attention's, 1 the FFN's): its input quantized into aq_ / asc_ (Mp rows)
  void hx_mix(Layer& L, int b, int T, int Mp) {
    const GpuWeight &down = L.hc_down[b], &up = L.hc_up[b];
    if (!hx_w_[b][0]) hx_w_[b][0] = buf((size_t)hx_n() * hp.hce() * 2 + 4096), hx_w_[b][1] = buf((size_t)hp.hce()
        * hp.hc_lr * 2 + 4096);
    if (hx_own_[b] != &L) {
      cl_kernel k = hx_kernel("hx_stage_down", hx_turned_ ? "-DHX_STAGET" : "-DHX_STAGE");
      set_args(k, 0, down.raw, L.hc_norm[b], hx_w_[b][0]);
      size_t gws[2] = {(size_t)hx_n(), (size_t)hp.hce() / 256}, lws[2] = {16, 1};
      run("hc_stage", k, 2, gws, lws);
      cl_kernel u = hx_kernel("hx_stage_up", std::string(hx_turned_ ? "-DHX_STAGET" : "-DHX_STAGE") + (hp.qwen4
          ? std::string() : " -DHX_UQ8=" + std::to_string(hx_turned_ ? 352 : hc_lr_pad() / 256 * 272)));
      set_args(u, 0, up.raw, hx_w_[b][1]);
      size_t g1 = hp.hce(), l1 = 16;
      run("hc_stage", u, 1, &g1, &l1);
      hx_own_[b] = &L;
    }
    int tiles = (T + 63) / 64, MM = Mp;
    size_t g1 = xm_groups() * 512, l1 = 512;
    {
      const bool due = hx_due_;  // (the output of the block before added on the way)
      cl_kernel k = hx_kernel("hx_down", due ? "-DHX_DOWN -DHX_PEND" : "-DHX_DOWN");
      float eps = hp.eps;
      set_args(k, 0, x_, hx_w_[b][0], hx_p(), hco_, hx_g(hx_gi_), hx_rinv(), eps);
      size_t ld = hp.hc_lr / 4, gd = (size_t)tiles * hp.hc_n * ld;  // (LR / 64 threads a group)
      launch_bytes((uint64_t)T * hp.hce() * (due ? 4 : 2) + (due ? (uint64_t)T * hp.n_embd * 2 : 0) + (uint64_t)hx_n()
          * hp.hce() * 2, 2ull * T * hx_n() * hp.hce(), false);
      run("hc_down", k, 1, &gd, &ld);
      hx_due_ = hx_outt_ = false, hx_gi_ ^= 1;
    }
    {
      cl_kernel k = hx_kernel("hx_lo", "-DHX_LO");
      set_args(k, 0, hx_p(), hx_rinv(), hx_a(), hx_g(hx_gi_), T);
      size_t gws[2] = {16, (size_t)tiles * 4}, lws[2] = {16, 1};
      run("hc_lo", k, 2, gws, lws);
    }
    {
      cl_kernel k = hx_kernel("hx_up", "-DHX_UP");
      set_args(k, 0, x_, hx_w_[b][1], hx_a(), hx_rinv(), L.hc_norm[b], hx_m(), tiles);
      launch_bytes((uint64_t)T * (hp.hce() * 2 + hp.n_embd * 2) + (uint64_t)hp.hce() * hp.hc_lr * 2, 2ull * T * hp.hc_lr
          * hp.hce(), false);
      run("hc_up", k, 1, &g1, &l1);
    }
    {
      cl_kernel k = hx_kernel("hx_quant", "-DHX_QUANT", 1);
      set_args(k, 0, hx_m(), aq_, asc_, MM, T);
      size_t gws[2] = {(size_t)16 * hp.n_embd / 128, ((size_t)Mp + 15) / 16}, lws[2] = {16, 1};
      run("hc_quant", k, 2, gws, lws);
    }
    h8_pre_live_ = false;
    // (the attention's or DeltaNet's input rotated from the halves as well, not from the int8 rows:
    //  zero/gemm/strategies/h8_xt.h)
    if (b == 0 && xt_takes(hp.recurrent(L.il) ? L.qkv : L.wq, Mp)) {
      const int hb = h8_block(hp.n_embd);
      cl_kernel k = kernel("xt", g128(2) + "-DXT_ROT -DHB=" + std::to_string(hb) + " -DKR=" + std::to_string(hp.n_embd),
          "xt_rot");
      set_args(k, 0, hx_m(), h8_aq_, h8_asc_);
      const size_t l = 16 * (size_t)(hp.n_embd / hb);
      size_t gws[2] = {l, (size_t)T}, lws[2] = {l, 1};
      run("h8_act", k, 2, gws, lws);
      xt_rest(T, Mp);
      h8_pre_live_ = true, h8_pre_M_ = Mp, h8_pre_K_ = hp.n_embd;
    }
  }
  // ---- The projections' rows 16 side by side (ARC_HC_TURN, at load): what the kernels for passes of 1 - 8 rows read,
  // and hx_stage_* for a chunk's. The layers' own mixers then have no other form: hc_mix's old ones run for the
  // output's and the MTP block's alone. The up rows from the file's Q6_K, so the Q8S rows and the prompts' W8 copy of
  // them (0.5 GB) are not kept
  bool hx_turned_ = false;
  bool hx_pend_ = false;       // (a block's output not yet in the streams: in hco_, its weights in hc_lo_)
  int xm_a1_il_ = -1;          // (the layer whose experts' input hx1_quant made, expert_xm.h)
  cl_mem hx1_b_ = nullptr;
  // (rb: a row's bytes, a multiple of 4)
  void hx_turn_rows(uint32_t* o, const uint8_t* in, size_t rb, int rows) const {
    const size_t nd = rb / 4;
#pragma omp parallel for
    for (int g = 0; g < rows / 16; ++g)
      for (int r = 0; r < 16; ++r) {
        const uint32_t* p = (const uint32_t*)(in + (size_t)(g * 16 + r) * rb);
        uint32_t* q = o + (size_t)g * nd * 16 + r;
        for (size_t x = 0; x < nd; ++x) q[x * 16] = p[x];
      }
  }
  void hx_turn() {
    static const bool env = !getenv("ARC_HC_TURN") || atoi(getenv("ARC_HC_TURN")) != 0;
    if (!env || opt.dry || opt.no_weights || !hp.hc_xm() || layers_.empty() || !cl_.xmx || cl_.sg8
        || !opt.dflash.empty() || opt.slots > 8 || !hx_on(9)) return;
    for (const Layer& L : layers_)
      for (int b = 0; b < 2; ++b) {
        if (!hp.qwen4) {  // (Flash Next Gyro-S: the up rows as they are, Q8_0 without their padding: 88 double words)
          if (L.hc_down[b].type != GGML_Q8_0 || L.hc_down[b].N != hx_n() || !L.hc_down[b].raw || L.hc_down[b].wq
              || L.hc_down[b].host || L.hc_up[b].type != GGML_Q8_0 || !L.hc_up[b].raw || L.hc_up[b].wq
              || L.hc_up[b].host || hc_lr_pad() != 512)
            return;
          continue;
        }
        const GgufTensor* t = f_.find("blk." + std::to_string(L.il) + (b ? ".hc_ffn_up.weight" : ".hc_attn_up.weight"));
        if (L.hc_down[b].type != GGML_Q8_0 || L.hc_down[b].N != 272 || !L.hc_down[b].raw || L.hc_down[b].wq
            || L.hc_down[b].host || L.hc_up[b].type != kHcQ8S || !t || t->type != GGML_Q6_K ||
            !t->data || t->nbytes != (size_t)hp.hce() * 210)
          return;
      }
    const size_t nd = (size_t)hx_n() * (hp.hce() / 256) * 272, nu = (size_t)hp.hce() * (hp.qwen4 ? 216 : 352);
    std::vector<uint8_t> a(std::max(nd, nu));
    std::vector<uint32_t> o(std::max(nd, nu) / 4);
    for (Layer& L : layers_)
      for (int b = 0; b < 2; ++b) {
        GpuWeight &d = L.hc_down[b], &u = L.hc_up[b];
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, d.raw, CL_TRUE, 0, nd, a.data(), 0, nullptr, nullptr));
        // (a superblock at a time: its 68 dwords of the 16 rows together)
        for (int g = 0; g < hx_n() / 16; ++g)
          for (int s = 0; s < hp.hce() / 256; ++s)
            for (int r = 0; r < 16; ++r) {
              const uint32_t* p = (const uint32_t*)(&a[((size_t)(g * 16 + r) * (hp.hce() / 256) + s) * 272]);
              uint32_t* q = &o[((size_t)g * (hp.hce() / 256) + s) * 68 * 16 + r];
              for (int x = 0; x < 68; ++x) q[x * 16] = p[x];
            }
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, d.raw, CL_TRUE, 0, nd, o.data(), 0, nullptr, nullptr));
        if (!hp.qwen4) {
          // (320 values padded with zeros to 512, 544 bytes a row, left each row's last 192 bytes as zero blocks that
          //  memory delivered with the lines around them; a row's first 352 bytes: its full superblock, then the last
          //  one's scales and its 64 values)
          const size_t prs = 544, rs = 352;
          std::vector<uint8_t> pad((size_t)hp.hce() * prs);
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, u.raw, CL_TRUE, 0, pad.size(), pad.data(), 0, nullptr, nullptr));
          for (int n = 0; n < hp.hce(); ++n) memcpy(&a[(size_t)n * rs], &pad[(size_t)n * prs], rs);
          hx_turn_rows(o.data(), a.data(), rs, hp.hce());
          free_buf(u.raw);
          u.raw = buf(nu + kRawSlack);
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
          continue;
        }
        const GgufTensor& t = f_.get("blk." + std::to_string(L.il) + (b ? ".hc_ffn_up.weight" : ".hc_attn_up.weight"));
        for (int n = 0; n < hp.hce(); ++n) memcpy(&a[(size_t)n * 216], t.data + (size_t)n * 210, 210),
            memset(&a[(size_t)n * 216 + 210], 0, 6);
        hx_turn_rows(o.data(), a.data(), 216, hp.hce());
        free_buf(u.raw);
        u.raw = buf(nu + kRawSlack);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
      }
    hx_turned_ = true;
  }
  // ---- The draft block's three mixers (in front of its attention, its experts and its output) for passes of up to 8
  // rows on the same kernels: copies of their rows beside the ones a prompt chunk reads, 12.4 MB. The file has them
  // in Q5_K; down as Q8_0 (as loaded), up as Q6_K made here. ARC_MTP_HX=0: hc_mix
  Layer mtp_fx_[2];  // ([0]: the layer's two, [1]: the output's, in place 0)
  bool mtp_fx_on(int n) const { return mtp_fx_[0].hc_up[0].raw && n <= 8 && batch_.empty() && !dbg_rows; }
  void mtp_fx_build() {
    const char* e = getenv("ARC_MTP_HX");
    if (!hx_turned_ || !hp.qwen4 || !mtp_block_ || mtp_ext_ || (e && *e && atoi(e) == 0)) return;
    const std::string mp = "blk." + std::to_string(hp.n_layer) + ".";
    const GpuWeight* down[3] = {&mtp_.hc_down[0], &mtp_.hc_down[1], &mtp_hc_down_};
    const cl_mem norm[3] = {mtp_.hc_norm[0], mtp_.hc_norm[1], mtp_hc_norm_};
    const GgufTensor* up[3] = {f_.find(mp + "hc_attn_up.weight"), f_.find(mp + "hc_ffn_up.weight"),
                               f_.find(mp + "nextn.hc_head_up.weight")};
    const int W = hp.hce(), nsb = W / 256;
    for (int b = 0; b < 3; ++b) {
      const GpuWeight& d = *down[b];
      const GgufTensor* u = up[b];
      if (d.type != GGML_Q8_0 || !d.raw || d.host || d.N > 272 || d.K != W) return;
      if (!u || (int)u->dims[0] != 256 || (int)u->dims[1] != W) return;
      if (u->type != GGML_Q5_K && u->type != GGML_Q6_K) return;
    }
    const size_t nd = (size_t)272 * nsb * 272, nu = (size_t)W * 216;
    std::vector<uint8_t> a(std::max(nd, nu));
    std::vector<uint32_t> o(std::max(nd, nu) / 4);
    for (int b = 0; b < 3; ++b) {
      Layer& L = mtp_fx_[b / 2];
      const int at = b % 2;
      L.il = mtp_.il, L.hc_norm[at] = norm[b];
      std::fill(a.begin(), a.end(), (uint8_t)0);  // (the output's has no inject rows: 16 rows of zeros)
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, down[b]->raw, CL_TRUE, 0, (size_t)down[b]->N * nsb * 272, a.data(), 0,
                                   nullptr, nullptr));
      for (int g = 0; g < 272 / 16; ++g)
        for (int s = 0; s < nsb; ++s)
          for (int r = 0; r < 16; ++r) {
            const uint32_t* p = (const uint32_t*)(&a[((size_t)(g * 16 + r) * nsb + s) * 272]);
            uint32_t* q = &o[((size_t)g * nsb + s) * 68 * 16 + r];
            for (int x = 0; x < 68; ++x) q[x * 16] = p[x];
          }
      L.hc_down[at].N = 272, L.hc_down[at].K = W, L.hc_down[at].type = GGML_Q8_0;
      L.hc_down[at].raw = buf(nd + kRawSlack);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, L.hc_down[at].raw, CL_TRUE, 0, nd, o.data(), 0, nullptr, nullptr));
      std::vector<uint8_t> q6;
      const uint8_t* src = up[b]->data;
      if (up[b]->type != GGML_Q6_K)
        q6 = rqk::rows(up[b]->type, up[b]->data, up[b]->nbytes, W, 256, GGML_Q6_K), src = q6.data();
      for (int n = 0; n < W; ++n)
        memcpy(&a[(size_t)n * 216], src + (size_t)n * 210, 210), memset(&a[(size_t)n * 216 + 210], 0, 6);
      hx_turn_rows(o.data(), a.data(), 216, W);
      L.hc_up[at].N = W, L.hc_up[at].K = 256, L.hc_up[at].type = GGML_Q6_K;
      L.hc_up[at].raw = buf(nu + kRawSlack);
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, L.hc_up[at].raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
    }
  }
  // ---- Qwen4's one-token step on Xe2-LPG with fewer launches (docs/qwen4-decode-log.md). ARC_STEP1, a bit each, all
  // on without it (0: the launches of before; read at each use, tests switch it): 1 a mixer's sum and quantizing at the
  // end of hx1_up (up to 4 rows), 2 moe_side1 (the choice of experts, their input and the shared down projection side
  // by side), 4 the experts' sum in their down projection (xm_dn1 -DXM_COMB), 8 the DeltaNet's a / b rows and
  // convolution in its big product
  // (dt_mv -DDT_GDN), 16 shorter pieces of keys below 4,096 (attn_dsplit), 32 the attention combined, gated and
  // quantized at once (attn_comb_gate), 64 128 registers for moe_route1 and moe_combine. 1, 2, 4, 32 and 64 give the
  // same bits
  static bool step1(int bit) {
    const char* e = getenv("ARC_STEP1");
    return !e || !*e || (atoi(e) & bit) != 0;
  }
  // ---- a pass of 1 - 8 rows: the mixer in front of block b, with the block output before it still to add (hx_pend_)
  void hx1_mix(Layer& L, int b, int T, int Mp) {
    const size_t KS = hp.hce() / 512, P = 8 * KS * hx_n() * 4, S = (8 * KS * 4 + 63) / 64 * 64, G = 8 * 4 * 4;
    if (!hx1_b_) hx1_b_ = buf(P + S + G + (size_t)8 * hp.hce() * 4 + 192);
    cl_mem p = hx1_b_, sq = from(hx1_b_, P), gw = from(hx1_b_, P + S), mp = from(hx1_b_, P + S + (G + 63) / 64 * 64);
    const std::string d = std::string(T > 4 ? "-cl-intel-256-GRF-per-thread " : "") + "-DTR=" + std::to_string(T)
        + hx_defs() + (hp.qwen4 ? "" : " -DHX_UQ8");
    const size_t l = T > 4 ? 512 : 1024;
    size_t g1 = xm_groups() * l, l1 = l;
    const bool one = b == 1 && xm_turned(L), rot = b == 1 && moe_xg1_on(L, T);  // (the experts' input too)
    // (the up projection's launch makes the block's input too: one row to four, 8 work-groups of 256 outputs. The
    //  experts' input, one scale a row, comes after it: moe_side1 for one row, xm_quant1 for more)
    const bool qend = hp.qwen4 && T <= 4 && xm_eight() && hp.n_embd == 8 * 256 && !rot && step1(1);
    // (a check of 2 - 4 rows: the down projection a core's threads together, hx1_downg; ARC_HX_PG=0: hx1_down. For one
    //  row it gained nothing, 28.1 ms a token either way)
    const char* pge = getenv("ARC_HX_PG");
    const bool pg = hp.qwen4 && T > 1 && T <= 4 && xm_eight() && hp.hce() == 8192 && hx_n() == 272 && !(pge
        && *pge && atoi(pge) == 0);
    int add = hx_pend_ ? 1 : 0;
    float eps = hp.eps;
    {
      cl_kernel k = kernel("hcx2", (pg ? "-DHX1_DOWNG " : "-DHX1_DOWN ") + d, pg ? "hx1_downg" : "hx1_down");
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_down[b].raw, p, sq, gw, add);
      launch_bytes((uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)T * (hp.hce() * 4 + hp.n_embd * 4));
      size_t gd = pg ? 8 * l : g1;
      run("hc_down1", k, 1, &gd, &l1);
    }
    {
      cl_kernel k = kernel("hcx2", (qend ? "-DHX_QEND -DHX1_UP " : "-DHX1_UP ") + d + (pg ? " -DHX_PG" : ""), "hx1_up");
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_up[b].raw, p, sq, gw, mp, eps, add);
      int MM = Mp;
      if (qend) set_args(k, 11, hco_, aq_, asc_, absum_, MM);
      launch_bytes((uint64_t)hp.hce() * (hp.qwen4 ? 216 : 352) + (uint64_t)T * hp.hce() * 12);
      // (Qwen4's form makes 16 outputs a thread and no more: as many groups as all of them take. 8 of 512 for 5 - 8
      //  rows were half of it, the other half was whatever mp held: NaN logits for every such pass, 2026-12-26 03:37 to
      //  12-27. -DHX_UQ8 goes on to the next outputs by itself)
      size_t gu = qend ? 8 * l : hp.qwen4 ? std::max(g1, ((size_t)hp.hce() + l - 1) / l * l) : g1;
      run("hc_up1", k, 1, &gu, &l1);
    }
    if (!qend) {
      cl_kernel k = kernel("hcx2", std::string("-DHX1_QUANT") + hx_defs() + (rot ? " -DHX_ONE -DHX_ROT" : one
          ? " -DHX_ONE" : ""), "hx1_quant");
      int MM = Mp;
      set_args(k, 0, mp, hco_, aq_, asc_, absum_, MM, T);
      if (rot) {
        set_args(k, 7, aqr_, ascr_, tq_sg_e_);
        xg_rot_il_ = L.il;
      } else if (one) {
        if (!xm_a1_) xm_a1_ = buf(8 * (size_t)hp.n_embd + 64);
        set_args(k, 7, xm_a1_, from(xm_a1_, 8 * (size_t)hp.n_embd));
        xm_a1_il_ = L.il;
      }
      const size_t lq = hp.n_embd / 8;
      size_t gws[2] = {lq, (size_t)Mp}, lws[2] = {lq, 1};
      run("quant", k, 2, gws, lws);
    }
    rd_bytes += (uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)hp.hce() * (hp.qwen4 ? 216 : 352);
    hx_pend_ = false;
  }
  void hx1_flush(int T) {
    if (hx_pend_) hc_combine(hx_n(), T);
    hx_pend_ = false;
  }
  // ARC_STEP_LATE (on by default where hx1_layer runs): a small pass hands the GPU its first layer before the CPU looks
  // up the n-gram rows (0.3 - 0.5 ms a token, the GPU idle meanwhile), which the PLE layer alone reads; and only the
  // pass's own input rows are cleared and copied, not 16
  std::vector<int> ple_late_;  // (the pass's tokens until then)
  static int step_late_v() { const char* e = getenv("ARC_STEP_LATE"); return e && *e ? atoi(e) : 1; }
  bool step_late(int T) const { return T <= 8 && hx_turned_ && batch_.empty() && ple_local() > 0 && !tp_on()
      && opt.pp_size <= 1 && step_late_v() != 0; }
  void hx1_layer(Layer& L, int T, int Mp) {
    if (&L == &layers_.front()) hx_pend_ = false;
    if (L.il == hp.ple_layer) {
      hx1_flush(T);
      if (!ple_late_.empty()) {
        ple_embed(ple_late_.data(), T);
        ple_late_.clear();
      }
      ple_block(L, T, Mp);
    }
    hx1_mix(L, 0, T, Mp);
    if (hp.recurrent(L.il)) layer_gdn(L, T, Mp);
    else layer_attn(L, T, Mp);
    hx_pend_ = true;
    if (dbg_rows) hx1_flush(T), dbg_row(T - 1);
    hx1_mix(L, 1, T, Mp);
    layer_moe(L, T, Mp);
    hx_pend_ = true;
    if (&L == &layers_.back() || dbg_rows) hx1_flush(T);
    if (dbg_rows) dbg_row(T - 1);
  }
