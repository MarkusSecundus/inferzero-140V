// The dense products of passes of 1 - 8 rows from K-quant rows 16 side by side in memory (zero/kernels/dense_tm.cl; ARC_DENSE_TURN): Qwen4 on
// Xe2-LPG in fast mode. A part of class Engine (zero/engine.h), included inside the class body, not a header of its own.
//
// Only matrices whose prompt form (W8) is resident: nothing else then reads their raw rows, which are turned in place after the load.

  std::string dt_src_;
  static bool dt_type(uint32_t t) { return t == GGML_Q5_K || t == GGML_Q6_K; }
  void dt_turn_rows(const GpuWeight& w) {
    const int S = w.K / 256;
    const size_t sb = raw_padded_sb_bytes(w.type), nd = sb / 4, bytes = (size_t)w.N * S * sb;
    std::vector<uint32_t> a(bytes / 4), o(bytes / 4);
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, w.raw, CL_TRUE, 0, bytes, a.data(), 0, nullptr, nullptr));
#pragma omp parallel for
    for (int g = 0; g < w.N / 16; ++g)
      for (int s = 0; s < S; ++s)
        for (int r = 0; r < 16; ++r) {
          const uint32_t* p = &a[((size_t)(g * 16 + r) * S + s) * nd];
          uint32_t* q = &o[((size_t)g * S + s) * nd * 16 + r];
          for (size_t x = 0; x < nd; ++x) q[x * 16] = p[x];
        }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, w.raw, CL_TRUE, 0, bytes, o.data(), 0, nullptr, nullptr));
  }
  void dt_turn() {
    static const char* e = getenv("ARC_DENSE_TURN");
    if ((e && *e && atoi(e) == 0) || opt.dry || opt.no_weights || !hp.qwen4 || !hp.hc || fn_precise() || q2mm_ || !cl_.xmx || cl_.sg8 || tp_on() || opt.pp_size > 1 ||
        gemm_kind() != gemm::Kind::Xe2LPG)
      return;
    const auto t0 = std::chrono::steady_clock::now();
    auto ok = [&](const GpuWeight& w) { return w.raw && dt_type(w.type) && !w.host && !w.iq3t && w.N % 16 == 0 && w.K % 256 == 0 && w.K <= 4096; };
    int n = 0;
    double mb = 0;
    auto turn = [&](GpuWeight& w) { dt_turn_rows(w), w.turned = true, ++n, mb += (double)w.N * (w.K / 256) * raw_padded_sb_bytes(w.type) / 1e6; };
    for (Layer& L : layers_) {
      if (hp.recurrent(L.il)) {
        if (ok(L.qz) && !L.qz_ab && L.qkv.wq && L.z.wq) turn(L.qz), L.qkv.turned = L.z.turned = true;
        if (ok(L.ssm_out) && L.ssm_out.wq) turn(L.ssm_out);
      } else {
        if (ok(L.wq) && L.wq.wq) turn(L.wq);
        if (ok(L.wo) && L.wo.wq) turn(L.wo);
      }
    }
    if (n) LOG_INF("inferzero: %d dense matrices (%.0f MB) with 16 rows side by side for generation (%.1f s; ARC_DENSE_TURN)\n", n, mb,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  // cur_T_ (1 - 8) rows
  void dt_mv(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32, cl_mem C2 = nullptr, int N0 = 0, int ldc2 = 0) {
    if (!act32 || acc > 1) throw std::logic_error(std::string("gemm ") + name + ": a product dense_tm.cl does not make");
    const int T = cur_T_, add = acc;
    int M = Mp, N = w.N;
    cl_kernel k = kernel("dt", "-cl-intel-256-GRF-per-thread -DQT=" + std::to_string(w.type == GGML_Q5_K ? 5 : 6) + " -DTR=" + std::to_string(T) + " -DKK=" + std::to_string(w.K), "dt_mv");
    if (!C2) C2 = C, N0 = N;
    set_args(k, 0, aq_, asc_, w.raw, C, M, N, ldc, c_off, add, C2, N0, ldc2);
    size_t g1 = xm_groups() * 512, l1 = 512;
    const uint64_t wb = (uint64_t)N * (w.K / 256) * raw_padded_sb_bytes(w.type);
    launch_bytes(wb + (uint64_t)T * (w.K + N * 4));
    rd_bytes += wb;
    run(name, k, 1, &g1, &l1);
  }
