// The H8 prompt products with a tile's inputs side by side in memory (zero/kernels/gemm_xt.cl; ARC_GEMM_XT): Qwen4 on
// Xe2-LPG, instead of gemm_xw.cl, the same sums and results bit for bit. A part of class Engine (zero/engine.h),
// included inside the class body, not a header of its own.

  cl_mem xt_out_ = nullptr;  // (set by XtOut: the next product into it leaves halves in tiles)
  int xt_ts_ = 0, xt_gs_ = 0;
  // (while it lives: a product into C writes halves in tiles of 16 tokens by 128 outputs, tile (t / 16) ts + (n / 128)
  //  gs; made: it did. C null: nothing)
  struct XtOut {
    Engine* e;
    cl_mem C;
    XtOut(Engine* en, cl_mem c, int ts, int gs) : e(en), C(c) { if (C) e->xt_out_ = C, e->xt_ts_ = ts, e->xt_gs_ = gs; }
    ~XtOut() { e->xt_out_ = nullptr; }
    XtOut(const XtOut&) = delete;
    XtOut& operator=(const XtOut&) = delete;
    void made(const char* name) const { if (C && e->xt_out_) throw std::logic_error(std::string("gemm ") + name
        + ": halves in tiles asked of a product that writes floats"); }
  };
  static bool xt_half() {  // (ARC_XT_HALF=0: the chunks' arrays between the products as floats)
    const char* e = getenv("ARC_XT_HALF");
    return !e || !*e || atoi(e) != 0;
  }
  bool xt_takes(const GpuWeight& w, int Mp) const { return xt_half() && w.N % 64 == 0 && xt_on(Mp, w.K) && h8_takes(w,
      Mp); }
  // rows T .. Mp - 1 of a rotated input that was made for T rows: scale 0
  void xt_rest(int T, int Mp) { if (Mp > T) fill(from(h8_asc_, (size_t)T * 4), (size_t)(Mp - T) * 4); }
  // (every product that reads one rotated input must agree on its layout: decided by its shape alone)
  bool xt_on(int Mp, int K) const {
    const char* e = getenv("ARC_GEMM_XT");  // (read at each call: runz --batch-cases compares its settings)
    const bool on = e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG;
    return on && hp.hc_xm() && cl_.xmx && !cl_.sg8 && h8_row() && !h8_q2() && !fn_precise() && !tp_on() && Mp % 32 == 0
        && K % 256 == 0 && K <= 8192;
  }
  // The same products with a window of inputs and weights at a time in a core's local memory (zero/kernels/gemm_xl.cl;
  // ARC_GEMM_XL, the same bits): chunks of 256 rows and more, outputs in blocks of 256, cores of 64 threads
  static bool xl_on(int M, int N, int K) {
    const char* e = getenv("ARC_GEMM_XL");  // (read at each call, as ARC_GEMM_XT)
    return (!e || !*e || atoi(e) != 0) && M >= 256 && N % 256 == 0 && K % 256 == 0 && zrt::hw_threads() % 64 == 0;
  }
  void xt_matmul(const char* name, cl_mem wq, cl_mem hh, int Mp, int N, int K, cl_mem C, int ldc, int c_off, int a) {
    if (a != 0 || N % 16) throw std::logic_error(std::string("gemm ") + name + ": a product gemm_xt does not make");
    const int nc = N % 64 == 0 ? 4 : N % 32 == 0 ? 2 : 1;
    const bool ht = xt_out_ == C && C;
    if (ht) ldc = xt_ts_, c_off = xt_gs_, xt_out_ = nullptr;
    if (xl_on(Mp, N, K)) {
      static const int rx = getenv("ARC_GEMM_XL_RG") ? std::clamp(atoi(getenv("ARC_GEMM_XL_RG")), 1, 64) : 4;
      cl_kernel k = kernel("xl", std::string("-cl-intel-256-GRF-per-thread") + (ht ? " -DXT_HT" : ""), "gemm_xl");
      int M = Mp, rg = rx;
      set_args(k, 0, wq, hh, h8_aq_, h8_asc_, C, M, N, K, ldc, c_off, rg);
      size_t g1 = xm_groups() * 512, l1 = 512;
      launch_bytes((uint64_t)N * (K + 4) + (uint64_t)M * (K + 4) + (uint64_t)M * N * (ht ? 2 : 4), 2ull * M * N * K,
          true);
      run(name, k, 1, &g1, &l1);
      return;
    }
    cl_kernel k = kernel("xt", "-cl-intel-256-GRF-per-thread -DNC=" + std::to_string(nc) + (ht ? " -DXT_HT" : ""),
        "gemm_xt");
    int M = Mp, rg = 4;
    // (small ones: a core shares the inputs too)
    size_t wgy = 1, wgx = N % (64 * nc) == 0 && (M <= 1024 || N <= 1024) ? 4 : 1;
    while (wgy < 8 && (size_t)(M / 32) % (wgy * 2) == 0) wgy *= 2;
    set_args(k, 0, wq, hh, h8_aq_, h8_asc_, C, M, N, K, ldc, c_off, rg);
    size_t gws[2] = {(size_t)16 * (N / (16 * nc)) * (M / 32 / wgy), wgy}, lws[2] = {16 * wgx, wgy};
    launch_bytes((uint64_t)N * (K + 4) + (uint64_t)M * (K + 4) + (uint64_t)M * N * (ht ? 2 : 4), 2ull * M * N * K,
        true);
    run(name, k, 2, gws, lws);
  }
