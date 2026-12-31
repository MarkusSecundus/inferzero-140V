// A prompt chunk's experts on the matrix units with one scale a row (zero/kernels/moe_xm.cl; ARC_MOE_XM): Qwen4's
// IQ4_XS gate / up and Q4_K down experts on Xe2-LPG in fast mode, instead of the shared tiles (expert.h). A part of
// class Engine (zero/engine.h), included inside the class body, not a header of its own.
//
// What it changes in the numbers: an input row has one int8 scale, not one every 32 values, and a weight row one int8
// scale over the file's 4-bit values (docs/before-after.md 2026-12-26 for the KL). The products, their halves and the
// sum per token otherwise as before. Buffers: none of a chunk's own. The tiles' inputs lie in the first half of my_
// (its outputs are halves now, written after them), mh_ and my_ hold halves, asct_ the tokens' scales; the weight rows'
// scales are kept (xm_rows_, ~1.5 MB a layer), made at an expert's first chunk.

  // layer -> its weight rows' scales: gate and up [NE][2][F], then down [NE][E], halves
  std::vector<cl_mem> xm_rows_;
  std::vector<std::vector<char>> xm_done_;  // layer -> the experts whose scales are there
  // (the tiles' inputs: a view of the packed buffers' start, engine_alloc.h pack_views; else my_)
  cl_mem xm_act_ = nullptr;
  // (what xm_dn1 writes and the combine after it reads: a view of my_'s first 8 rows, engine_alloc.h; else my_)
  cl_mem xm_my8_ = nullptr;
  cl_mem xm_ids_ = nullptr, xm_span_ = nullptr;
  bool moe_xm_env() const {
    const char* e = getenv("ARC_MOE_XM");
    return e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG;
  }
  static int moe_xm_min() {
    static const int v = getenv("ARC_MOE_XM_MIN") ? atoi(getenv("ARC_MOE_XM_MIN")) : 9;
    return v;
  }
  // (records turned for the kernels here: Qwen4's. Flash Next's are turned too, for expert_xg.h's: asking the store
  //  alone sent them here, a GPU hang, 2026-12-26)
  bool xm_turned(const Layer& L) const { return !hp.fnext && xc_ && xc_->st.turned(L.il); }
  // (read at each layer: a batch's cases may switch it, runz --batch)
  bool moe_xm_on(const Layer& L, const gemm::ExpertParams& ex, int T) const {
    if (T > 8 && xm_turned(L)) {  // (no other kernel reads its records)
      if (!xmx_) throw
          std::runtime_error("the experts' records are turned for XMX kernels, which did not pass their check: "
                             "ARC_MOE_TURN=0");
      return true;
    }
    return moe_xm_env() && T >= moe_xm_min() && xc_ && xmx_ && cl_.xmx && !cl_.sg8 && !fn_precise() && hp.hc
        && !hp.inkling && !hp.ds41 && !q2mm_ && !tp_moe() &&
           hp.n_embd == 2048 && hp.n_ff_exp == 512 && hp.n_ff_exp_pad == 512 && hp.n_expert_used == 8 &&
           !ex.q2f && !ex.q2g && L.ex_type[0] == GGML_IQ4_XS &&
           L.ex_type[1] == GGML_IQ4_XS && L.ex_type[2] == GGML_Q4_K;
  }
  cl_kernel xm_kernel(const char* name, const std::string& defs) { return kernel("xm", "-cl-intel-256-GRF-per-thread "
      + defs, name); }
  // the scales of this layer's resident experts that have none yet
  void xm_rows(const Layer& L) {
    const int NE = hp.n_expert;
    if (xm_rows_.size() < layers_.size() + 1) xm_rows_.resize(layers_.size() + 1), xm_done_.resize(layers_.size() + 1);
    auto& done = xm_done_[L.il];
    if (done.empty()) done.assign(NE, 0);
    std::vector<int> ids;
    for (int e = 0; e < NE; ++e)
      if (!done[e] && xc_->cached(L.il, e)) ids.push_back(e);
    if (ids.empty()) return;
    const size_t gu = (size_t)NE * 2 * hp.n_ff_exp * 2, dn = (size_t)NE * hp.n_embd * 2;
    if (!xm_rows_[L.il]) xm_rows_[L.il] = buf(gu + dn);
    if (!xm_ids_) xm_ids_ = buf(NE * 4);
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xm_ids_, CL_TRUE, 0, ids.size() * 4, ids.data(), 0, nullptr, nullptr));
    for (int s = 0; s < 2; ++s) {
      cl_kernel k = xm_kernel("xm_rows", std::string("-DXM_ROWS") + (s ? "" : " -DXM_GU") + xm_pl(L));
      const int o0 = xoff(L, s ? 2 : 0), o1 = xoff(L, 1);
      set_args(k, 0, xc_->xtab[L.il], o0, o1, s ? from(xm_rows_[L.il], gu) : xm_rows_[L.il], xm_ids_);
      size_t gws[2] = {(size_t)(s ? hp.n_embd : 2 * hp.n_ff_exp), ids.size()}, lws[2] = {16, 1};
      run("moe_rows", k, 2, gws, lws);
    }
    for (int e : ids) done[e] = 1;
  }
  std::string xm_pl(const Layer& L) const { return xm_turned(L) ? " -DXM_PL" : ""; }
  // Records with 16 rows side by side in memory (ExpertStore::turn): on where these kernels take every pass of a layer.
  // ARC_MOE_TURN=0: as the file has them (passes of 1 - 8 rows then on decode.cl's kernels). Set before the first
  // record is read
  void moe_turn_setup() {
    static const bool env = !getenv("ARC_MOE_TURN") || atoi(getenv("ARC_MOE_TURN")) != 0;
    if (hp.fnext) return xg_turn_setup(env);
    if (!env || !moe_xm_env() || moe_xm_min() > 9 || !hp.qwen4 || !hp.hc || fn_precise() || !cl_.xmx || cl_.sg8
        || tp_on() || hp.n_embd != 2048 || hp.n_ff_exp != 512 ||
        hp.n_ff_exp_pad != 512 || hp.n_expert_used != 8 || getenv("ARC_XVERIFY") || getenv("ARC_XCPU")
            || getenv("ARC_XHOST"))
      return;
    auto& st = xc_->st;
    int n = 0;
    st.turn_rb.assign(st.layers.size(), {0u, 0u, 0u});
    for (size_t l = 0; l < st.layers.size(); ++l) {
      const auto& i = st.layers[l];
      if (!i.rec || i.type[0] != GGML_IQ4_XS || i.type[1] != GGML_IQ4_XS || i.type[2] != GGML_Q4_K || i.part[0] !=
          512ull * 1088 || i.part[1] != 512ull * 1088 || i.part[2] != 2048ull * 288) continue;
      st.turn_rb[l] = {1088u, 1088u, 288u}, ++n;
    }
    if (!n) st.turn_rb.clear();
  }
  // ---- a pass of 1 - 8 rows on turned records: gate and up as sums (mh_ [slot][2][F] floats), then the down with its
  // input made inside
  cl_mem xm_a1_ = nullptr;  // (the FFN input with one scale a row: 8 rows of int8, then their scales)
  std::string xm_tmx(int T) const { return " -DXM_ONE -DXM_PL -DTMX=" + std::to_string(T > 4 ? 8 : T > 2 ? 4 : T); }
  size_t xm_rows_dn() const { return (size_t)hp.n_expert * 2 * hp.n_ff_exp * 2; }
  void moe_xm_gu1(const Layer& L, int T, cl_mem tiles, cl_mem xtab) {
    xm_rows(L);
    if (!xm_a1_) xm_a1_ = buf(8 * (size_t)hp.n_embd + 64);
    cl_mem fs = from(xm_a1_, 8 * (size_t)hp.n_embd);
    if (xm_a1_il_ == L.il) {  // (made with the mixer's output, hx1_quant)
      xm_a1_il_ = -1;
    } else {
      cl_kernel k = kernel("xm", "-DXM_SMALL", "xm_quant1");
      set_args(k, 0, hco_, xm_a1_, fs);
      size_t gws[2] = {64, (size_t)T}, lws[2] = {64, 1};
      run("moe_quant", k, 2, gws, lws);
    }
    cl_kernel k = kernel("xm", "-DXM_GU" + xm_tmx(T), "xm_gu1");
    const int o0 = xoff(L, 0), o1 = xoff(L, 1);
    set_args(k, 0, xtab, o0, o1, tiles, xm_a1_, mh_, fs, stok_, xm_rows_[L.il]);
    size_t gws[1] = {xm_groups() * 1024}, lws[1] = {1024};
    if (T == 1 && tiles == mtiles_) launch_bytes((uint64_t)hp.n_expert_used * (2ull * 512 * 1088 + 8192));
    else if (tiles == mtiles_) { const ProfX p = prof_x(8); if (p.known) launch_bytes(p.experts * (2ull * 512 * 1088)
        + p.slots * 8192ull); }
    run("moe_gateup", k, 1, gws, lws);
  }
  // comb (one row, moe_side1's launch before it): the experts' sum and the shared expert's made here too, into hco_: no
  // moe_combine
  bool xm_comb_ = false;       // (layer_moe: this pass may)
  bool xm_comb_done_ = false;  // (it did)
  void moe_xm_dn1(const Layer& L, int T, cl_mem tiles, cl_mem xtab) {
    if (xm_comb_ && T > 1 && T <= 4 && tiles == mtiles_ && xm_eight()) {  // (all of it, the sum too)
      cl_kernel k = kernel("xm", xm_tmx(T), "xm_dn4");
      const int o0 = xoff(L, 2);
      set_args(k, 0, xtab, o0, tiles, mh_, swt_, from(xm_rows_[L.il], xm_rows_dn()), msh_, sgate_, minv_, hco_, T);
      const size_t g1 = 8 * 1024, l1 = 1024;
      const ProfX p = prof_x(8);
      if (p.known) launch_bytes(p.experts * (2048ull * 288) + p.slots * 8192ull);
      run("moe_down", k, 1, &g1, &l1);
      xm_comb_done_ = true;
      return;
    }
    const bool comb = xm_comb_ && T == 1 && tiles == mtiles_ && xm_eight();
    xm_comb_done_ = comb;
    const bool big = T > 2;  // (more rows' inputs than 128 registers hold)
    cl_kernel k = kernel("xm", std::string(big ? "-cl-intel-256-GRF-per-thread " : "") + xm_tmx(T) + (comb
        ? " -DXM_COMB" : ""), "xm_dn1");
    const int o0 = xoff(L, 2);
    set_args(k, 0, xtab, o0, tiles, mh_, xm_my8_ ? xm_my8_ : my_, swt_, from(xm_rows_[L.il], xm_rows_dn()));
    if (comb) set_args(k, 7, msh_, sgate_, minv_, hco_);
    const size_t l = big ? 512 : 1024;
    size_t gws[1] = {(comb ? 8 : xm_groups()) * l}, lws[1] = {l};
    if (T == 1 && tiles == mtiles_) launch_bytes((uint64_t)hp.n_expert_used * (2048ull * 288 + 8192));
    else if (tiles == mtiles_) { const ProfX p = prof_x(8); if (p.known) launch_bytes(p.experts * (2048ull * 288)
        + p.slots * 8192ull); }
    run("moe_down", k, 1, gws, lws);
  }
  size_t xm_groups() const { return std::max<size_t>(1, zrt::cores64()); }  // (a work-group a Xe-core)
  // The merged kernels of small passes that are eight fixed parts, a core each (dt_mv -DDT_GDN, xm_dn1 -DXM_COMB,
  // xm_dn4, hx1_downg, hx1_up -DHX_QEND, ar_attn). On other numbers of cores the launches they were merged from run,
  // which share their pieces among any number: with 7 cores reported (ARC_HW_THREADS=448) a check of four rows takes
  // 43.3 ms instead of 40.6. ARC_XM_EIGHT=1: the eight parts there too, the same numbers as on an Arc 140V; on an Arc
  // 130V the eighth waits for a core, so this is for its owners to time (2026-12-31)
  bool xm_eight() const {
    static const bool env = getenv("ARC_XM_EIGHT") && atoi(getenv("ARC_XM_EIGHT")) != 0;
    return xm_groups() == 8 || env;
  }
  void xm_mm(const char* name, Layer& L, bool down, cl_mem act, cl_mem out, cl_mem fa) {
    cl_kernel k = xm_kernel("xm_mm", std::string("-DXM_MM") + (down ? "" : " -DXM_GU") + xm_pl(L));
    const int o0 = xoff(L, down ? 2 : 0), o1 = xoff(L, 1);
    const size_t gu = (size_t)hp.n_expert * 2 * hp.n_ff_exp * 2;
    set_args(k, 0, xc_->xtab[L.il], o0, o1, mtiles_, act, out, fa, stok_, swt_, down ? from(xm_rows_[L.il], gu)
        : xm_rows_[L.il]);
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    const int N = down ? hp.n_embd : 2 * hp.n_ff_exp, K = down ? hp.n_ff_exp : hp.n_embd;
    launch_bytes((uint64_t)hp.n_expert * N * (K / 256) * (down ? 144 : 136) + (uint64_t)cur_T_ * hp.n_expert_used * (K
        + (down ? N * 2 : N)));
    run(name, k, 1, gws, lws);
  }
  // A tile from its tokens' rows to its outputs in one work-group, a whole core (zero/kernels/moe_xe.cl; ARC_MOE_XE):
  // instead of the gathering, gate / up, the quantizing and down, whose results went through memory. Needs turned
  // records and cores of 64 threads
  bool xe_done_ = false;  // (this layer's outputs are in my_ already)
  bool moe_xe_on(const Layer& L) const {
    const char* e = getenv("ARC_MOE_XE");  // (read at each layer: runz --batch compares its settings)
    return (!e || !*e || atoi(e) != 0) && xm_turned(L) && zrt::cores64() > 0;
  }
  void moe_xe(Layer& L, int T, cl_mem fs) {
    const size_t gu = (size_t)hp.n_expert * 2 * hp.n_ff_exp * 2;
    cl_kernel k = kernel("xe", "-cl-intel-256-GRF-per-thread", "xe_mm");
    const int o0 = xoff(L, 0), o1 = xoff(L, 1), o2 = xoff(L, 2);
    set_args(k, 0, xc_->xtab[L.il], o0, o1, o2, mtiles_, aq_, asct_, fs, stok_, swt_, xm_rows_[L.il],
        from(xm_rows_[L.il], gu), my_);
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    launch_bytes((uint64_t)hp.n_expert * (2ull * 512 * 1088 + 2048ull * 288) + (uint64_t)T * hp.n_expert_used
        * hp.n_embd * 3);
    run("moe_xe", k, 1, gws, lws);
    xe_done_ = true;
  }
  // The shared expert of a chunk the same way (moe_xe.cl -DXE_SH; ARC_MOE_XS): its Q8_0 rows staged at one scale a row
  // (in the staging buffers of their roles), then 64 tokens a core from the block's input to its output, halves in
  //  msh_. Without: three products with a scale every 32 values, big_ between them
  bool xe_every() const {  // (no layer's chunk goes another way)
    for (const Layer& L : layers_)
      if (!moe_xe_on(L)) return false;
    // (the draft block: a prompt only fills its caches, and its few rows of drafts take the per-tile kernels, as they
    //  do where a load has no decode buffer)
    return true;
  }
  bool xs_done_ = false;  // (msh_ holds halves: moe_xm_combine)
  bool moe_xs_on(const Layer& L, int T) const {
    const char* e = getenv("ARC_MOE_XS");  // (read at each layer, as ARC_MOE_XE)
    auto ok = [](const GpuWeight& w, int N, int K) { return w.type == GGML_Q8_0 && w.raw && !w.host && w.N == N
        && w.K == K; };
    return (!e || !*e || atoi(e) != 0) && T > 8 && moe_xe_on(L) && !tp_moe() && hp.n_embd == 2048 && hp.n_ff_shexp ==
        512 &&
           ok(L.gate_sh, 512, 2048) && ok(L.up_sh, 512, 2048) && ok(L.down_sh, 2048, 512);
  }
  void moe_xs(Layer& L, int T) {
    const GpuWeight* w[3] = {&L.gate_sh, &L.up_sh, &L.down_sh};
    for (const GpuWeight* p : w) {
      cl_kernel k = kernel("xe", "-cl-intel-256-GRF-per-thread -DXE_SH", "xs_stage");
      const int S = p->K / 256;
      set_args(k, 0, p->raw, S, stage_q_[p->role], stage_h_[p->role]);
      stage_owner_[p->role] = nullptr;  // (not decode_w8's form)
      size_t g1 = p->N, l1 = 16;
      launch_bytes((uint64_t)p->N * (S * 272 + p->K));
      run("moe_sh_stage", k, 1, &g1, &l1);
    }
    cl_kernel k = kernel("xe", "-cl-intel-256-GRF-per-thread -DXE_SH", "xs_mm");
    set_args(k, 0, aq_, asct_, from(asct_, (size_t)max_chunk * (hp.n_embd / 32) * 2), T, stage_q_[w[0]->role],
        stage_q_[w[1]->role], stage_q_[w[2]->role],
             stage_h_[w[0]->role], stage_h_[w[1]->role], stage_h_[w[2]->role], msh_);
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    launch_bytes((uint64_t)T * hp.n_embd * 3 + 3ull * 512 * 2048);
    run("moe_shared", k, 1, gws, lws);
    xs_done_ = true;
  }
  // gate / up: the tiles' inputs, then silu(gate) up into mh_ [slot][F] halves
  void moe_xm_gu(Layer& L, int T, int Mp) {
    xm_rows(L);
    // (asct_: the parts as halves, then the tokens' scales)
    cl_mem fs = from(asct_, (size_t)max_chunk * (hp.n_embd / 32) * 2);
    const bool xe = moe_xe_on(L);
    xe_done_ = false;
    if (!xe && !xm_span_) xm_span_ = buf((size_t)slots_ * 8);
    if (!xe) hx_fits((size_t)T * hp.n_expert_used * hp.n_ff_exp_pad, mhq_, "ARC_MOE_XE=0");
    {
      cl_kernel k = xm_kernel("xm_scale", "-DXM_SMALL");
      const int M = Mp;
      set_args(k, 0, asc_, M, fs, asct_);
      size_t gws[1] = {((size_t)T + 15) / 16 * 16}, lws[1] = {16};
      run("moe_gather", k, 1, gws, lws);
    }
    if (xe) return moe_xe(L, T, fs);
    {
      cl_kernel k = xm_kernel("xm_gather", "-DXM_SMALL");
      set_args(k, 0, aq_, asct_, stok_, mtiles_, xm_act_ ? xm_act_ : my_, xm_span_);
      size_t gws[2] = {16, ((size_t)T * hp.n_expert_used / 64 + hp.n_expert) * 8}, lws[2] = {16, 1};
      launch_bytes(2ull * T * hp.n_expert_used * hp.n_embd);
      run("moe_gather", k, 2, gws, lws);
    }
    xm_mm("moe_gateup", L, false, xm_act_ ? xm_act_ : my_, mh_, fs);
  }
  void moe_xm_quant(int T) {
    if (xe_done_) return;
    cl_kernel k = xm_kernel("xm_quant", "-DXM_SMALL");
    const int n = T * hp.n_expert_used;
    set_args(k, 0, mh_, xm_span_, n, mhq_, mhsc_);
    size_t gws[2] = {16, (size_t)n}, lws[2] = {16, 1};
    run("moe_quant", k, 2, gws, lws);
  }
  void moe_xm_dn(Layer& L) {
    if (!xe_done_) xm_mm("moe_down", L, true, mhq_, my_, mhsc_);
    xe_done_ = false;
  }
  void moe_xm_combine(int T) {
    // (as halves in tiles, for the streams' step: mixer_xm.h hx_add)
    const bool ot = xt_half() && hx_live_.count(x_) != 0;
    cl_kernel k = xm_kernel("xm_combine", std::string(ot ? "-DXM_SMALL -DXM_OT" : "-DXM_SMALL") + (xs_done_
        ? " -DXM_SHH" : ""));
    xs_done_ = false;
    set_args(k, 0, hco_, msh_, sgate_, my_, minv_);
    size_t gws[2] = {(size_t)16 * hp.n_embd / 256, (size_t)T}, lws[2] = {16, 1};
    run("moe_combine", k, 2, gws, lws);
    hx_outt_ = ot;
  }
