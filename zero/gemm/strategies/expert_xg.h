// A prompt chunk's trellis experts on the matrix units (zero/kernels/moe_xg.cl; ARC_MOE_XG): Qwen3.8 Flash Next Gyro-S
// (TQK6 gate and up, TQK7 down) on Xe2-LPG, instead of moe_rg. The weights are the file's own, exactly; the inputs have
// one scale a token (moe_rg: one every 32 values). Passes of 1 - 8 rows: xg_gu1 and xg_dn1, instead of moe_gateup_q and
// moe_down_q (ARC_MOE_XG1). A part of class Engine (zero/engine.h), included inside the class body, not a header of its
// own.

  static constexpr int kXgTile = 96;  // (slots a tile at most)
  bool xg_turned(const Layer& L) const { return hp.fnext && xc_ && xc_->st.turned(L.il); }
  bool moe_xg_on(const Layer& L, int T) const {
    if (xg_turned(L)) return T > 8;  // (no other kernel reads its records)
    const char* e = getenv("ARC_MOE_XG");  // (read at each layer: runz --batch-cases compares its settings)
    return T > 8 && (e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG) && xg_layer_ok(L);
  }
  bool xg_layer_ok(const Layer& L) const {
    return hp.fnext && xc_ && xmx_ && cl_.xmx && !cl_.sg8 && !fn_precise() && !q2mm_ && !tp_moe() &&
           hp.n_ff_exp == 640 && hp.n_expert_used == 10 && L.ex_type[0] == GGML_TQK6 && L.ex_type[1] == GGML_TQK6
               && L.ex_type[2] == GGML_TQK7 && tq_rot_gu_ && tq_rot_dn_ && zrt::hw_threads() % 64 == 0;
  }
  // Records with 16 rows side by side (ExpertStore::turn; the down's pairs of rows as rows of 300 bytes): on where the
  // kernels here take every pass. The load unit reads 16 of the file's rows in 16 lines or more, in the way of the
  // lookups. ARC_MOE_TURN=0: as the file has them
  void xg_turn_setup(bool env) {
    auto on = [](const char* n) { const char* e = getenv(n); return !e || !*e || atoi(e) != 0; };
    if (!env || !on("ARC_MOE_XG") || !on("ARC_MOE_XG1") || gemm_kind() != gemm::Kind::Xe2LPG || fn_precise() || !cl_.xmx
        || cl_.sg8 || q2mm_ || tp_on() || hp.n_ff_exp != 640 || hp.n_expert_used != 10 ||
        !tq_rot_gu_ || !tq_rot_dn_ || zrt::hw_threads() % 64 != 0 || getenv("ARC_XVERIFY") || getenv("ARC_XCPU")
            || getenv("ARC_XHOST"))
      return;
    auto& st = xc_->st;
    int n = 0;
    st.turn_rb.assign(st.layers.size(), {0u, 0u, 0u});
    for (size_t l = 0; l < st.layers.size(); ++l) {
      const auto& i = st.layers[l];
      if (!i.rec || i.type[0] != GGML_TQK6 || i.type[1] != GGML_TQK6 || i.type[2] != GGML_TQK7 || i.part[0] != 640ull
          * 520 || i.part[1] != 640ull * 520 || i.part[2] != 1280ull * 300) continue;
      st.turn_rb[l] = {520u, 520u, 300u}, ++n;
    }
    if (!n) st.turn_rb.clear();
    else LOG_INF("inferzero: the experts of %d layers with 16 rows side by side in memory (turned after each read; "
                 "ARC_MOE_TURN=0: as in the file)\n", n);
  }
  std::string xg_pl(const Layer& L) const {
    if (!xg_turned(L)) return {};
    if (!xmx_) throw
        std::runtime_error("the experts' records are turned for XMX kernels, which did not pass their check: "
                           "ARC_MOE_TURN=0");
    return " -DXG_PL";
  }
  // ---- a pass of 1 - 8 rows: tiles of an expert's rows, up to 8
  // (the layer whose experts' input, aqr_ and ascr_, is made: by the mixer's last kernel, hx1_quant, or by moe_xg_gu1)
  int xg_rot_il_ = -1;
  bool moe_xg1_on(const Layer& L, int T) const {
    if (xg_turned(L)) return T <= 8;
    const char* e = getenv("ARC_MOE_XG1");
    return T <= 8 && (e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG) && xg_layer_ok(L);
  }
  void xg_small(const char* name, const char* kn, const Layer& L, bool down, int T, cl_mem tiles, cl_mem xtab) {
    const int tm = T > 4 ? 8 : T > 2 ? 4 : T;
    cl_kernel k = kernel("xg", std::string(tm == 8 ? "-cl-intel-256-GRF-per-thread " : "") + "-DXG_ONE -DXCACHE -DTMX="
        + std::to_string(tm) + (down ? "" : " -DXG_GU") + xg_pl(L), kn);
    const int o0 = xoff(L, down ? 2 : 0), o1 = xoff(L, 1), ldh = hp.n_ff_exp_pad;
    if (down) set_args(k, 0, xtab, o0, tiles, mhq_, mhsc_, swt_, my_, from(tabs_, 9512 * 4));
    else set_args(k, 0, xtab, o0, o1, tiles, aqr_, ascr_, stok_, mh_, ldh, from(tabs_, 9512 * 4));
    const size_t l = tm == 8 ? 512 : 1024;
    size_t gws[1] = {xm_groups() * l}, lws[1] = {l};
    const uint64_t ex = down ? 2560ull * 150 : 1280ull * 520, sl = down ? 640 + 2560 * 4 : 2560 + 640 * 4;
    if (T == 1 && tiles == mtiles_) launch_bytes((uint64_t)hp.n_expert_used * (ex + sl));
    else if (tiles == mtiles_) { const ProfX p = prof_x(8); if (p.known) launch_bytes(p.experts * ex + p.slots * sl); }
    run(name, k, 1, gws, lws);
  }
  void moe_xg_gu1(const Layer& L, int T, cl_mem tiles, cl_mem xtab) {
    if (xg_rot_il_ != L.il) {
      cl_kernel k = xg_around("xg_rotq");
      set_args(k, 0, hco_, aqr_, ascr_, tq_sg_e_);
      size_t gws[2] = {80, (size_t)T}, lws[2] = {80, 1};
      run("tq_rot_quant", k, 2, gws, lws);
      xg_rot_il_ = L.il;
    }
    xg_small("moe_gateup", "xg_gu1", L, false, T, tiles, xtab);
  }
  void moe_xg_quant1(int T) {
    cl_kernel k = xg_around("xg_quant1");
    const int ldh = hp.n_ff_exp_pad;
    set_args(k, 0, mh_, ldh, mhq_, mhsc_, tq_sg_f_);
    size_t gws[2] = {16, (size_t)T * hp.n_expert_used}, lws[2] = {16, 1};
    run("moe_quant", k, 2, gws, lws);
  }
  cl_kernel xg_around(const char* name, const char* defs = "") { return kernel("xg", std::string("-DXG_AROUND") + defs,
      name); }
  void xg_mm(const char* name, Layer& L, bool down, int T, cl_mem act, cl_mem out, cl_mem fa) {
    cl_kernel k = kernel("xg", std::string("-cl-intel-256-GRF-per-thread -DXG_MM -DXCACHE") + (down ? "" : " -DXG_GU")
        + xg_pl(L), "xg_mm");
    const int o0 = xoff(L, down ? 2 : 0), o1 = xoff(L, 1), n = T * hp.n_expert_used;
    // (TAB_TQST, src/quants.h build_iq_tables)
    set_args(k, 0, xc_->xtab[L.il], o0, o1, mtiles_, act, out, n, fa, stok_, swt_, from(tabs_, 9512 * 4));
    size_t gws[1] = {xm_groups() * 512}, lws[1] = {512};
    const uint64_t N = down ? hp.n_embd : 2 * hp.n_ff_exp, K = down ? hp.n_ff_exp : hp.n_embd;
    const ProfX p = prof_x(16);
    if (p.known) launch_bytes(p.experts * N * (K / 128) * (down ? 30 : 26) + (uint64_t)n * (K + (down ? N * 2 : N)),
        2ull * p.padded * N * K, true);
    run(name, k, 1, gws, lws);
  }
  // gate / up: the FFN input rotated, laid out by tiles (into xm_act_, the first quarter of my_, which the down writes
  // later: my_ itself reaches over mh_, which is written while these are read, engine_alloc.h pack_views), then
  // silu(gate) up into mh_ [slot][640] halves
  void moe_xg_gu(Layer& L, int T) {
    const cl_mem act = xm_act_ ? xm_act_ : my_;
    if (!xm_span_) xm_span_ = buf((size_t)slots_ * 8);
    {
      const bool xt = hx_live_.count(x_) != 0;  // (the mixer left it as halves in tiles)
      cl_kernel k = xg_around("xg_rotq", xt ? " -DXG_XT" : "");
      set_args(k, 0, xt ? hx_m() : hco_, aqr_, ascr_, tq_sg_e_);
      size_t gws[2] = {80, (size_t)T}, lws[2] = {80, 1};
      launch_bytes((uint64_t)T * hp.n_embd * 5);
      run("tq_rot_quant", k, 2, gws, lws);
    }
    {
      cl_kernel k = xg_around("xg_gather");
      set_args(k, 0, aqr_, stok_, mtiles_, act, xm_span_);
      size_t gws[2] = {16, ((size_t)T * hp.n_expert_used / kXgTile + hp.n_expert) * (kXgTile / 8)}, lws[2] = {16, 1};
      launch_bytes(2ull * T * hp.n_expert_used * hp.n_embd);
      run("moe_gather", k, 2, gws, lws);
    }
    xg_mm("moe_gateup", L, false, T, act, mh_, ascr_);
  }
  void moe_xg_quant(const Layer& L, int T) {
    cl_kernel k = xg_around("xg_quant", xg_pl(L).c_str());
    const int n = T * hp.n_expert_used;
    set_args(k, 0, mh_, xm_span_, n, mhq_, mhsc_, tq_sg_f_);
    size_t gws[2] = {16, (size_t)n}, lws[2] = {16, 1};
    launch_bytes((uint64_t)n * hp.n_ff_exp * 3);
    run("moe_quant", k, 2, gws, lws);
  }
  void moe_xg_dn(Layer& L, int T) { xg_mm("moe_down", L, true, T, mhq_, my_, mhsc_); }
  void moe_xg_combine(const Layer& L, int T) {
    const bool ot = xt_half() && hx_live_.count(x_) != 0;  // (as halves in tiles, for the streams' step: mixer_xm.h)
    cl_kernel k = xg_around("xg_combine", ((ot ? " -DXG_OT" : "") + xg_pl(L)).c_str());
    const int n = T * hp.n_expert_used;
    set_args(k, 0, hco_, msh_, sgate_, my_, minv_, n);
    size_t gws[2] = {(size_t)16 * hp.n_embd / 128, (size_t)T}, lws[2] = {16, 1};
    launch_bytes((uint64_t)n * hp.n_embd * 2 + (uint64_t)T * hp.n_embd * (ot ? 6 : 8));
    run("moe_combine", k, 2, gws, lws);
    hx_outt_ = ot;
  }
