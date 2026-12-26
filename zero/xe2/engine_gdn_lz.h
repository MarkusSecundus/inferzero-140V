// The DeltaNet's step for passes of 1 - 4 rows without writing the state back each time (zero/kernels/gdn_lz.cl; ARC_GDN_LZ): Qwen4 on Xe2-LPG in fast
// mode, instead of gdn_recur and gated_norm_quant. The last updates of a layer's state wait in L.gl_b (up to 16, L.gl_n of them); whatever else reads L.S
// asks gl_fold first, whatever replaces it calls gl_drop. A check of drafts leaves its rows' updates behind the waiting ones, and verify_done takes over as
// many as were accepted: no second run of the recurrence, no S_next. A part of class Engine (zero/engine.h), included inside the class body.

  std::string gdlz_src_;
  static constexpr int kGlMax = 16;  // (gdn_lz.cl PM)
  bool gl_wanted() const {
    return cl_.xmx && !cl_.sg8 && gemm_kind() == gemm::Kind::Xe2LPG && hp.qwen4 && hp.hc_xm() && !fn_precise() && hp.ssm_nv == 32 && hp.ssm_nk == 16 && hp.ssm_d_state == 128 && hp.conv_dim() == 8192 &&
           gdn_fuse_ && !q2mm_ && opt.slots <= 1 && !tp_on() && opt.pp_size <= 1 && !gemma_mtp_ && !dsp_;
  }
  bool gl_on(const Layer& L, int T) const {
    const char* e = getenv("ARC_GDN_LZ");  // (read at each layer: tests switch it)
    return T <= 4 && gl_wanted() && batch_.empty() && !dbg_rows && L.ssm_out.K == 4096 && !(e && *e && atoi(e) == 0);
  }
  cl_kernel gl_kernel(const std::string& d, const char* name) { return kernel("gdlz", "-cl-intel-256-GRF-per-thread " + d, name); }
  // the conv's rows x and the raw a / b rows to the output product's input (aq_, asc_, absum_). A check of drafts (spec_): its rows stay open until verify_done
  void gl_step(Layer& L, int T, int Mp, cl_mem x, cl_mem ab, cl_mem z) {
    const int nv = hp.ssm_nv;
    if (!L.gl_b) L.gl_b = buf(((size_t)kGlMax * 32 + (size_t)kGlMax * (nv + hp.ssm_nk) * 128) * 4);
    const bool f = L.gl_n + T > kGlMax;
    int C = hp.conv_dim(), m = L.gl_n, M = Mp;
    float eps = hp.eps;
    cl_kernel k = gl_kernel("-DGL_STEP -DTR=" + std::to_string(T) + (f ? " -DGL_FOLD" : ""), "gl_step");
    set_args(k, 0, x, C, ab, L.dt_bias, L.ssm_a, L.S, L.gl_b, m, z, L.ssm_norm, M, eps, aq_, asc_, absum_);
    size_t g1 = (size_t)nv * 128, l1 = 128;
    launch_bytes((uint64_t)nv * 128 * 128 * 4 * (f ? 2 : 1) + (uint64_t)(m + T) * (nv + hp.ssm_nk) * 128 * 4);
    run("gdn_recur", k, 1, &g1, &l1);
    if (f) L.gl_n = 0;
    L.gl_open = spec_ ? T : 0;
    if (!spec_) L.gl_n += T;
  }
  void gl_fold(Layer& L) {
    L.gl_open = 0;
    if (!L.gl_n) return;
    int m = L.gl_n;
    cl_kernel k = gl_kernel("-DGL_FOLDK", "gl_fold");
    set_args(k, 0, L.S, L.gl_b, m);
    size_t g1 = (size_t)hp.ssm_nv * 128, l1 = 128;
    run("gdn_recur", k, 1, &g1, &l1);
    L.gl_n = 0;
  }
  void gl_fold_all() {
    for (Layer& L : layers_)
      if (L.gl_n || L.gl_open) gl_fold(L);
  }
  void gl_drop_all() {
    for (Layer& L : layers_) L.gl_n = L.gl_open = 0;
  }
