// A prompt chunk's experts on the matrix units with one scale a row (zero/kernels/moe_xm.cl; ARC_MOE_XM): Qwen4's IQ4_XS gate / up
// and Q4_K down experts on Xe2-LPG in fast mode, instead of gemm.cl's moe_xs. A part of class Engine (zero/engine.h), included
// inside the class body, not a header of its own.
//
// What it changes in the numbers: an input row has one int8 scale, not one every 32 values, and a weight row one int8 scale over the
// file's 4-bit values (docs/before-after.md 2026-12-26 for the KL). The products, their halves and the sum per token otherwise as before.
// Buffers: none of a chunk's own. The tiles' inputs lie in the first half of my_ (its outputs are halves now, written after them),
// mh_ and my_ hold halves, asct_ the tokens' scales; the weight rows' scales are kept (xm_rows_, ~1.5 MB a layer), made at an
// expert's first chunk.

  std::string xm_src_;
  std::vector<cl_mem> xm_rows_;            // layer -> its weight rows' scales: gate and up [NE][2][F], then down [NE][E], halves
  std::vector<std::vector<char>> xm_done_;  // layer -> the experts whose scales are there
  cl_mem xm_ids_ = nullptr, xm_span_ = nullptr;
  // (read at each layer: a batch's cases may switch it, runz --batch)
  bool moe_xm_on(const Layer& L, const gemm::ExpertParams& ex, int T) const {
    const char* e = getenv("ARC_MOE_XM");
    const bool on = e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG;
    static const int xm_min = getenv("ARC_MOE_XM_MIN") ? atoi(getenv("ARC_MOE_XM_MIN")) : 9;
    return on && T >= xm_min && xc_ && xmx_ && cl_.xmx && !cl_.sg8 && !fn_precise() && hp.hc && !hp.inkling && !hp.ds41 && !hp.gemma && !q2mm_ && !tp_moe() &&
           hp.n_embd == 2048 && hp.n_ff_exp == 512 && hp.n_ff_exp_pad == 512 && hp.n_expert_used == 8 && !moe_hc_fuse_on() &&
           !ex.q2f && !ex.q2g && L.ex_type[0] == GGML_IQ4_XS &&
           L.ex_type[1] == GGML_IQ4_XS && L.ex_type[2] == GGML_Q4_K;
  }
  cl_kernel xm_kernel(const char* name, const std::string& defs) { return kernel("xm", "-cl-intel-256-GRF-per-thread " + defs, name); }
  // the scales of this layer's resident experts that have none yet
  void xm_rows(Layer& L) {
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
      cl_kernel k = xm_kernel("xm_rows", std::string("-DXM_ROWS") + (s ? "" : " -DXM_GU"));
      const int o0 = xoff(L, s ? 2 : 0), o1 = xoff(L, 1);
      set_args(k, 0, xc_->xtab[L.il], o0, o1, s ? from(xm_rows_[L.il], gu) : xm_rows_[L.il], xm_ids_);
      size_t gws[2] = {(size_t)(s ? hp.n_embd : 2 * hp.n_ff_exp), ids.size()}, lws[2] = {16, 1};
      run("moe_rows", k, 2, gws, lws);
    }
    for (int e : ids) done[e] = 1;
  }
  size_t xm_groups() const { return std::max<size_t>(1, zrt::hw_threads() / 64); }  // (a work-group a Xe-core)
  void xm_mm(const char* name, Layer& L, bool down, cl_mem act, cl_mem out, cl_mem fa) {
    cl_kernel k = xm_kernel("xm_mm", std::string("-DXM_MM") + (down ? "" : " -DXM_GU"));
    const int o0 = xoff(L, down ? 2 : 0), o1 = xoff(L, 1);
    const size_t gu = (size_t)hp.n_expert * 2 * hp.n_ff_exp * 2;
    set_args(k, 0, xc_->xtab[L.il], o0, o1, mtiles_, act, out, fa, stok_, swt_, down ? from(xm_rows_[L.il], gu) : xm_rows_[L.il]);
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    const int N = down ? hp.n_embd : 2 * hp.n_ff_exp, K = down ? hp.n_ff_exp : hp.n_embd;
    launch_bytes((uint64_t)hp.n_expert * N * (K / 256) * (down ? 144 : 136) + (uint64_t)cur_T_ * hp.n_expert_used * (K + (down ? N * 2 : N)));
    run(name, k, 1, gws, lws);
  }
  // gate / up: the tiles' inputs, then silu(gate) up into mh_ [slot][F] halves
  void moe_xm_gu(Layer& L, int T, int Mp) {
    xm_rows(L);
    cl_mem fs = from(asct_, (size_t)max_chunk * (hp.n_embd / 32) * 2);  // (asct_: the parts as halves, then the tokens' scales)
    if (!xm_span_) xm_span_ = buf((size_t)slots_ * 8);
    {
      cl_kernel k = xm_kernel("xm_scale", "-DXM_SMALL");
      const int M = Mp;
      set_args(k, 0, asc_, M, fs, asct_);
      size_t gws[1] = {((size_t)T + 15) / 16 * 16}, lws[1] = {16};
      run("moe_gather", k, 1, gws, lws);
    }
    {
      cl_kernel k = xm_kernel("xm_gather", "-DXM_SMALL");
      set_args(k, 0, aq_, asct_, stok_, mtiles_, my_, xm_span_);
      size_t gws[2] = {16, ((size_t)T * hp.n_expert_used / 64 + hp.n_expert) * 8}, lws[2] = {16, 1};
      launch_bytes(2ull * T * hp.n_expert_used * hp.n_embd);
      run("moe_gather", k, 2, gws, lws);
    }
    xm_mm("moe_gateup", L, false, my_, mh_, fs);
  }
  void moe_xm_quant(int T) {
    cl_kernel k = xm_kernel("xm_quant", "-DXM_SMALL");
    const int n = T * hp.n_expert_used;
    set_args(k, 0, mh_, xm_span_, n, mhq_, mhsc_);
    size_t gws[2] = {16, (size_t)n}, lws[2] = {16, 1};
    run("moe_quant", k, 2, gws, lws);
  }
  void moe_xm_dn(Layer& L) { xm_mm("moe_down", L, true, mhq_, my_, mhsc_); }
  void moe_xm_combine(int T) {
    cl_kernel k = xm_kernel("xm_combine", "-DXM_SMALL");
    set_args(k, 0, hco_, msh_, sgate_, my_, minv_);
    size_t gws[2] = {(size_t)16 * hp.n_embd / 256, (size_t)T}, lws[2] = {16, 1};
    run("moe_combine", k, 2, gws, lws);
  }
