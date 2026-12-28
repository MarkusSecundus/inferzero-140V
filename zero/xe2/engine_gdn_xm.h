// The DeltaNet of a prompt chunk on the matrix units, in blocks of 16 tokens and 16-bit floats (zero/kernels/gdn_xm.cl; ARC_GDN_XM): Qwen4 on
// Xe2-LPG in fast mode, instead of gdn_conv, gdn_recur and gated_norm_quant. A part of class Engine (zero/engine.h), included inside the
// class body, not a header of its own.
//
// conv_out_ holds the conv's rows as halves in its first half and the blocks' decays and gates after them; o_ the outputs as halves; then
// conv_out_ the rows of ssm_out's input as floats, which its rotation reads (H8Src).

  std::string gdnx2_src_;
  bool gx_on(const Layer& L, int T, int Mp) const {
    const char* e = getenv("ARC_GDN_XM");  // (read at each layer: runz --batch-cases compares its settings)
    const bool on = e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG;
    return on && T > 8 && cl_.xmx && !cl_.sg8 && hp.hc_xm() && !fn_precise() && !q2mm_ && gdn_fuse_ && !spec_ && batch_.empty() && !dbg_rows && !dfl_ &&
           !tp_on() && opt.pp_size <= 1 && max_chunk % 16 == 0 && hp.ssm_d_state == 128 && hp.ssm_nk == 16 && (hp.ssm_nv == 32 || hp.ssm_nv == 48) &&
           hp.conv_dim() == (32 + hp.ssm_nv) * 128 && L.ssm_out.K == hp.ssm_nv * 128 && h8_row() && h8_takes(L.ssm_out, Mp);
  }
  // (half: qkv and z as halves in tiles, gemm_xt.cl; the last kernel then rotates ssm_out's input itself and the output stays in halves too)
  bool gx_half(const Layer& L, int Mp) const { return xt_takes(L.qkv, Mp) && xt_takes(L.z, Mp) && xt_takes(L.ssm_out, Mp) && hx_live_.count(x_) != 0; }
  // The convolution inside the recurrence (gdn_xm.cl gx_fuse; ARC_GDN_XF): its rows went through memory between the two, 128 of the DeltaNet's 304 MB a layer
  bool gx_fuse_on() const {
    const char* e = getenv("ARC_GDN_XF");  // (read at each layer: tests switch it)
    return (!e || !*e || atoi(e) != 0) && hp.ssm_nv % hp.ssm_nk == 0 && zrt::hw_threads() % 64 == 0;
  }
  void gx_fused(Layer& L, int T, int tiles, int MT, cl_mem qkv, cl_mem ab, cl_mem g, const std::string& dv) {
    float eps = hp.eps;
    {
      cl_kernel k = kernel("gdnx2", "-DGX_GATES" + dv, "gx_gates");
      set_args(k, 0, ab, L.dt_bias, L.ssm_a, g, T, tiles);
      size_t gws[2] = {16, (size_t)tiles}, lws[2] = {16, 1};
      run("gdn_conv", k, 2, gws, lws);
    }
    cl_kernel k = kernel("gdnx2", "-cl-intel-256-GRF-per-thread -DGX_FUSE" + dv, "gx_fuse");
    set_args(k, 0, qkv, L.conv_state, L.conv_w, g, L.S, o_, L.S, T, tiles, MT, eps);
    size_t g1 = (size_t)hp.ssm_nv * 128, l1 = (size_t)hp.ssm_nv / hp.ssm_nk * 128;
    launch_bytes((uint64_t)T * (hp.conv_dim() + hp.ssm_nv * 128) * 2 + 2ull * hp.ssm_nv * 128 * 128 * 4);
    run("gdn_recur", k, 1, &g1, &l1);
  }
  void gx_run(Layer& L, int T, int Mp, cl_mem qkv, cl_mem z, cl_mem ab, int a_out, bool half) {
    int tiles = (T + 15) / 16, C = hp.conv_dim(), MT = Mp / 16;
    const int nv = hp.ssm_nv;
    const std::string dv = nv == 32 ? "" : " -DNV=" + std::to_string(nv);
    float eps = hp.eps;
    cl_mem g = from(conv_out_, (size_t)tiles * 16 * C * 2);
    const bool fuse = half && gx_fuse_on();
    if (fuse) gx_fused(L, T, tiles, MT, qkv, ab, g, dv);
    else {
      cl_kernel k = kernel("gdnx2", (half ? "-DGX_CONV -DGX_HT" : "-DGX_CONV") + dv, "gx_conv");
      set_args(k, 0, qkv, L.conv_state, L.conv_w, ab, L.dt_bias, L.ssm_a, conv_out_, g, T, tiles, eps, MT);
      size_t gws[2] = {(size_t)(C / 128 + 1) * 16, (size_t)tiles}, lws[2] = {16, 1};
      launch_bytes((uint64_t)T * C * (half ? 4 : 6));
      run("gdn_conv", k, 2, gws, lws);
    }
    if (half) {
      cl_kernel k = kernel("gdnx2", "-DGX_STATE" + dv, "gx_state");
      set_args(k, 0, qkv, L.conv_state, T, MT);
      size_t g1 = (size_t)C / 128 * 16, l1 = 16;
      run("conv_state_update", k, 1, &g1, &l1);
    } else {
      cl_kernel k = T > 8 ? k_conv_upd_c_ : k_conv_upd_;
      set_args(k, 0, qkv, L.conv_state, C, T);
      size_t g1 = ((size_t)C + 255) / 256 * 256, l1 = 256;
      run("conv_state_update", k, 1, &g1, &l1);
    }
    if (!fuse) {
      cl_kernel k = kernel("gdnx2", "-cl-intel-256-GRF-per-thread -DGX_RECUR" + dv, "gx_recur");
      set_args(k, 0, conv_out_, g, L.S, o_, L.S, tiles);
      size_t g1 = (size_t)nv * 128, l1 = 128;
      launch_bytes((uint64_t)T * (C + nv * 128) * 2 + 2ull * nv * 128 * 128 * 4);
      run("gdn_recur", k, 1, &g1, &l1);
    }
    if (half) {
      cl_kernel k = kernel("gdnx2", g128(4) + "-DGX_NROT -DHB=1024" + dv, "gx_nrot");
      set_args(k, 0, o_, z, L.ssm_norm, h8_aq_, h8_asc_, tiles, MT, eps);
      size_t gws[2] = {(size_t)nv / 8 * 16, (size_t)T}, lws[2] = {(size_t)nv / 8 * 16, 1};
      launch_bytes((uint64_t)T * nv * 128 * 5);
      run("gated_norm", k, 2, gws, lws);
      xt_rest(T, Mp);
      h8_pre_live_ = true, h8_pre_M_ = Mp, h8_pre_K_ = L.ssm_out.K;
      XtOut xo(this, hco_, hp.n_embd / 128, 1);
      tp_out_hc("gemm_ssm_out", L.ssm_out, Mp, a_out, L.hc_down[0].N);
      xo.made("gemm_ssm_out");
      h8_pre_live_ = false, hx_outt_ = true;
      return;
    }
    {
      cl_kernel k = kernel("gdnx2", "-DGX_NORM" + dv, "gx_norm");
      set_args(k, 0, o_, z, L.ssm_norm, conv_out_, T, tiles, eps);
      size_t gws[2] = {(size_t)nv * 16, (size_t)tiles}, lws[2] = {16, 1};
      launch_bytes((uint64_t)T * nv * 128 * 10);
      run("gated_norm", k, 2, gws, lws);
    }
    H8Src src(this, conv_out_);
    tp_out_hc("gemm_ssm_out", L.ssm_out, Mp, a_out, L.hc_down[0].N);
  }
