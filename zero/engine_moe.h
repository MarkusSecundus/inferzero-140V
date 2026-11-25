// Mixture-of-experts FFN (qwen35moe, Flash Next, Gemma 4 26B): routing, per-tile kernels, moe_rg, decode + GEMM.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

<<<<<<< HEAD
  // (ARC_OURS_MOE_HC=1, gyro-s4: gyro-s3's moe_combine_hc (2026-11-25, on by default there as ARC_MOE_HC_FUSE): the
  //  MoE block's output and its step into the streams in one kernel. Off by default: upstream's hc_combine after the
  //  block, which computes the next mixer's 1 / rms too (ARC_HC_RINV, hc_combine_rms); with this on, that mixer
  //  computes them itself)
=======
  // (Gyro's state-table kernels, -DTQ_ST: a 128 KiB table in local memory and work-groups of `wg` work-items; a GPU
  //  without them (Meteor Lake's Xe-LPG: 64 KiB) keeps the grid forms, said once)
  bool tq_st_fits(uint32_t wg) {
    static uint32_t slm = 0, maxwg = 0;
    static const bool got = (zrt::group_limits(zrt::D(), slm, maxwg), true);
    (void)got;
    const bool ok = slm >= 131072 && maxwg >= wg;
    static bool said = false;
    if (!ok && !said) {
      said = true;
      zlog::eprintf("inferzero: Gyro's state-table expert kernels off: this GPU gives a work-group %u KiB of local memory "
                    "and %u work-items (128 KiB and %u needed)\n", slm / 1024, maxwg, wg);
    }
    return ok;
  }
>>>>>>> 4d8ae2f0 (Gyro: the state-table kernels only where the GPU gives a work-group 128 KiB of local memory)
  static bool moe_hc_fuse_on() {
    static const bool on = getenv("ARC_OURS_MOE_HC") && atoi(getenv("ARC_OURS_MOE_HC")) != 0;
    return on;
  }
  // (the MoE block's step into the HC streams already done by layer_moe: the caller's hc_combine is skipped once)
  bool take_moe_hc_done() {
    const bool d = moe_hc_done_;
    moe_hc_done_ = false;
    return d;
  }
  // Mixture-of-experts FFN (qwen35moe): x += sigmoid(g . h) * shared(h) + sum_k w_k * expert_k(h), h = norm(x), over
  // the top n_expert_used experts of the router softmax (weights renormalized over the selection). The (token,
  // expert) pairs are grouped by expert into slots; tiles of up to `tm` slots of one expert are the GEMM rows.
  void layer_moe(Layer& L, int T, int Mp) {
    zrt::note_layer = L.il;
    zrt::note_T = T;
    const int E = hp.n_embd, F = hp.n_ff_exp, Fs = hp.n_ff_shexp, NR = hp.router_rows(), NU = hp.n_expert_used;
    const int Fp = hp.n_ff_exp_pad;  // (the experts' h rows and down input width: Flash Next 640 padded to 768)
    const bool g4 = hp.gemma;  // (Gemma 4: no shared expert; the router's input norm of its own, scaled experts)
    // (Inkling 2, I1.7 step 4: ink_layer has quantized the MoE input into aq_ / asc_ and computed the f32 router into
    //  ink_rl_ (stride NE); no shared expert; the combine goes into ink_mo_. engine_inkling.h)
    const bool ink = hp.inkling;
    if (ink) {
    } else if (g4) {  // (the router in f32: its input normed into gmoe_, free until the experts' sum)
      {
        float eps = hp.eps;
        int r0 = 0, EE = E, MM = Mp, TT = T, wh = 1, a32 = 1;
        set_args(k_rmsnorm_, 0, x_, r0, L.rnorm, EE, MM, TT, eps, aq_, asc_, absum_, gmoe_, wh, a32);
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("rmsnorm_quant", k_rmsnorm_, 2, gws, lws);
      }
      linear_f32("gemm_router", [&] {
        // (prompt chunks: 4 rows x 4 tokens per sub-group, gemv_bf16 -DW_F32; single tokens as before)
        static const bool g4_rt = !getenv("ARC_G4_RTILE") || atoi(getenv("ARC_G4_RTILE")) != 0;
        int K = E, N = NR, ld = NR;  // (all the padded rows: the logit past the experts stays 0, not stale)
        if (g4_rt && T > 8) {
          cl_kernel k = kernel("ops", "-DW_F32 -DRT=4 -DTT=4", "gemv_bf16");
          int nt = T;
          set_args(k, 0, gmoe_, K, L.router_f32, N, nt, rl_, ld);
          size_t gws[2] = {(size_t)16 * ((NR + 3) / 4), (size_t)(T + 3) / 4}, lws[2] = {16, 1};
          run("gemm_router", k, 2, gws, lws);
        } else {
          cl_kernel k = kernel("ops", "", "gemv_f32");
          set_args(k, 0, gmoe_, K, L.router_f32, N, rl_, ld);
          size_t gws[2] = {(size_t)16 * NR, (size_t)T}, lws[2] = {16, 1};
          run("gemm_router", k, 2, gws, lws);
        }
      });
      rmsnorm_quant(x_, 0, L.ffn_norm2, E, Mp, T, 1);
    } else if (L.router_bf16) {  // (Flash Next's precise mode: the router in f32 on the mixer's f32 block input, hco_)
      // (prompt chunks: 4 rows x 4 tokens per sub-group, 4K prompt 744 -> 229 ms; single tokens one row each, enough
      //  sub-groups to keep the reads going: 4 rows gave only 68 of them)
      // (the f32 strategy's gemv_bf16 at any rows, zero/gemm/strategies/f32.h)
      gemm::F32In a;
      a.in = hco_, a.ld_in = E, a.K = E, a.w = L.router_bf16, a.wtype = L.router_w32 ? (int)GGML_F32 : (int)GGML_BF16;
      a.N = NR, a.C = rl_, a.ldc = NR, a.T = T, a.Mp = Mp, a.tiles_from = INT_MAX;
      linear_f32("gemm_router", a);
    } else if (!hp.hc && !hp.ds41) {  // (DeepSeek-V4.1: ds_collapse wrote the input, f32 in hco_ and int8 in aq_)
      rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, 1);
    }
    // router + shared expert gate/up (prompt chunks fuse silu(gate) * up into the up GEMM); one token: one GEMV
    // over the stacked rows when the layer has them (router logits at rgu_out_[0], gate / up in rgu_gu_)
    // (two passes: no fused epilogue; DeepSeek-V4.1: none either, its SwiGLU is clamped in swiglu_quant)
    const int fused = cur_T_ > 8 && !q2mm_ && !h8_q2() && !hp.ds41 ? 1 : 0;  // (ARC_H8_Q2: two passes, no fused epilogue)
    cl_mem rl = ink ? ink_rl_ : rl_, gu = big_;
    const int ldl = ink ? hp.n_expert : NR;  // (the router rows' stride: Inkling's f32 logits have no gate column)
    if (g4 || ink) {
      // (done above; Inkling: by ink_layer)
    } else if (T == 1 && L.rgu.raw) {
      linear("gemm_router_sh", L.rgu, Mp, rgu_out_, 0, 0, 0, true);
      rl = L.router_bf16 ? rl_ : rgu_out_;
      gu = rgu_gu_;
    } else if (fused) {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
      linear("gemm_gate_sh", L.gate_sh, Mp, big_, Fs, 0, 0, true);
      linear("gemm_up_sh", L.up_sh, Mp, big_, Fs, 0, 2, true);
    } else {
      if (!L.router_bf16) linear("gemm_router", L.router, Mp, rl_, NR, 0, 0, true);
      // (one token: the shared gate and up in one launch, gemv_gu, the same layout (up at big_ + Fs), bit for bit; the
      //  Arc 140V, Gyro-S: 48 launches fewer a token, gyro-s3 2026-11-24. ARC_SH_GU=0: two launches)
      static const bool sh_gu = !getenv("ARC_SH_GU") || atoi(getenv("ARC_SH_GU")) != 0;
      if (!(sh_gu && T == 1 && gemv_gu(L.gate_sh, L.up_sh, Mp, big_, std::source_location::current(), true))) {
        linear("gemm_gate_sh", L.gate_sh, Mp, big_, 2 * Fs, 0, 0, true);
        linear("gemm_up_sh", L.up_sh, Mp, big_, 2 * Fs, Fs, 0, true);
      }
    }
    if (gc_rl_) gc_route_set(rl, T, ldl);  // (tools/gemm_check.cpp: routings of its own, zero/gemm_check.h; null otherwise)
    // (ARC_XPREDICT: the next layer's router on this layer's input, engine_stream.h xpredict_*. The queue is in
    //  order, so the routing read below waits for it wherever it sits before that read: ~25 us a layer on the laptop)
    if (T == 1) xpredict_launch(L, Mp);
    // routing, then the slots grouped by expert and their tiles
    // (the experts' plan, zero/gemm/strategies/expert.h: the routes of gate / up and down, their tiles, rows and
    //  kernels' options, by today's rules (moved from here unchanged, 2026-12-05); the routes below only read it)
    const gemm::Plan ep = plan_experts(L, T);
    const gemm::ExpertParams& ex = ep.ex;
    const bool q2f = ex.q2f, q2g = ex.q2g;
    const int tm = ex.tm, n = ex.n;
    const std::string defs = "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(hp.n_expert) +
                             " -DNU=" + std::to_string(NU) + " -DTM=" + std::to_string(tm) +
                             (Fp != F ? " -DFV=" + std::to_string(F) : std::string()) + (g4 ? " -DESCALE" : "") +
                             (hp.ds41 ? " -DROUTE_DS -DRSCALE=" + flt_def(ds_.wscale) : std::string()) +
                             (ink ? ink_route_defs() : std::string());
    // (Gyro's trellis experts stored rotated, docs/gyro-plan.md 5.3: their gate / up read the FFN input rotated per 128
    //  values, quantized into a copy of its own, aqr_ / ascr_, from its f32 values in hco_ (the expert kernels take
    //  them: zero/gemm/strategies/expert.h, tq_gu_act); the router and the shared expert read aq_ as it is. Their down
    //  input is rotated by moe_quant, -DTQ_ROT)
    const bool tq_gu = ggml_is_tq(L.ex_type[0]) && tq_rot_gu_, tq_dn = ggml_is_tq(L.ex_type[2]) && tq_rot_dn_;
    if (tq_gu) {
      cl_kernel k = kernel("moe", defs + " -DTQ_RQ", "tq_rot_quant");
      int K = E, MM = Mp;
      set_args(k, 0, hco_, K, MM, aqr_, ascr_, tq_sg_e_);
      size_t gws[2] = {(size_t)16 * E / 256, (size_t)T}, lws[2] = {16, 1};
      run("tq_rot_quant", k, 2, gws, lws);
    }
    if (T == 1 && !q2g) {  // one token: its NU experts are the tiles
      cl_kernel k = kernel("moe", defs, "moe_route1");
      set_args(k, 0, rl, sgate_, mtiles_, stok_, swt_, minv_);
      if (g4) set_args(k, 6, L.escale);
      if (hp.ds41) set_args(k, 6, dsl_[L.il].ebias);
      if (ink) set_args(k, 6, ink_esc_dn(L.il), ink_ebias(L.il));  // (-DESCALE then -DROUTE_SIG's bias)
      size_t g1 = 16, l1 = 16;
      run("moe_route", k, 1, &g1, &l1);
      if (tp_moe()) tp_moe_tiles1();  // (multi-GPU: this GPU's experts' tiles only, zero/mgpu/engine_tp_shard.h)
    } else {
      {
        cl_kernel k = kernel("moe", defs, "moe_route");
        set_args(k, 0, ink ? ink_rl_ : rl_, ldl, T, mids_, mwts_, sgate_, mcount_);
        if (g4) set_args(k, 7, L.escale);
        if (hp.ds41) set_args(k, 7, dsl_[L.il].ebias);
        if (ink) set_args(k, 7, ink_esc_dn(L.il), ink_ebias(L.il));
        size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
        run("moe_route", k, 2, gws, lws);
      }
      if (tp_moe()) tp_moe_mask();  // (multi-GPU: the other GPUs' experts get no slots)
      {
        cl_kernel k = kernel("moe", defs, "moe_scan");
        set_args(k, 0, mcount_, moffs_, mcursor_, mtiles_, mtstart_);
        size_t g1 = hp.n_expert, l1 = hp.n_expert;
        run("moe_scan", k, 1, &g1, &l1);
      }
      if (tp_moe()) {
        tp_moe_scatter(n);
      } else {
        cl_kernel k = kernel("moe", defs, "moe_scatter");
        set_args(k, 0, mids_, mwts_, n, mcursor_, stok_, swt_, minv_);
        size_t g1 = ((size_t)n + 255) / 256 * 256, l1 = 256;
        run("moe_scatter", k, 1, &g1, &l1);
      }
    }
    // (ARC_DUMP_ROUTES=file: append the experts every token chose in this layer, for expert-cache studies:
    //  int32 layer, int32 tokens, then tokens x NU int32 expert ids)
    static FILE* routes = getenv("ARC_DUMP_ROUTES") ? fopen(getenv("ARC_DUMP_ROUTES"), "ab") : nullptr;
    if (routes) {
      std::vector<int> ids((size_t)T * NU);
      if (T == 1) {
        std::vector<int> tl(1 + 3 * NU);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
        for (int k = 0; k < NU; ++k) ids[k] = tl[1 + 3 * k];
      } else {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, ids.size() * 4, ids.data(), 0, nullptr, nullptr));
      }
      const int hdr[2] = {L.il, T};
      fwrite(hdr, 4, 2, routes);
      fwrite(ids.data(), 4, ids.size(), routes);
      fflush(routes);
    }
    // (ARC_CHECK_ROUTES=1, a debug check, 2026-12-04: every layer's routing read back on the host, each expert id
    //  in [0, n_expert) and each weight finite, and before the gate / up kernels each routed expert's cache address
    //  set; a bad one stops the run here with the layer and the token, not as a GPU fault in the expert kernels.
    //  One wait per check; the results unchanged)
    static const bool check_routes = getenv("ARC_CHECK_ROUTES") && atoi(getenv("ARC_CHECK_ROUTES")) != 0;
    std::vector<int> chk_ids;
    if (check_routes && !tp_moe()) {
      std::vector<float> w((size_t)T * NU);
      chk_ids.resize((size_t)T * NU);
      if (T == 1 && !q2g) {
        std::vector<int> tl(1 + 3 * NU);
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl.size() * 4, tl.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, swt_, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
        if (tl[0] != NU) throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ": " +
                                                  std::to_string(tl[0]) + " tiles, not " + std::to_string(NU));
        for (int k = 0; k < NU; ++k) chk_ids[k] = tl[1 + 3 * k];
      } else {
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mids_, CL_TRUE, 0, chk_ids.size() * 4, chk_ids.data(), 0, nullptr, nullptr));
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mwts_, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
      }
      for (size_t j = 0; j < chk_ids.size(); ++j)
        if (chk_ids[j] < 0 || chk_ids[j] >= hp.n_expert || !std::isfinite(w[j]))
          throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ", token " +
                                   std::to_string(j / NU) + " of " + std::to_string(T) + " at position " +
                                   std::to_string(pos) + ": expert id " + std::to_string(chk_ids[j]) + ", weight " +
                                   std::to_string(w[j]));
    }
    if (hp.moe_std && T == 1) {  // (weight bytes read: the token's NU experts, gate + up + down)
      // (multi-GPU: this GPU's share of them on average, its part of the experts)
      const double share = tp_moe() ? (double)(tpe_.second - tpe_.first) / hp.n_expert : 1.0;
      for (int i = 0; i < 3; ++i)
        rd_bytes += (uint64_t)(share * NU * (i == 2 ? E : F) * ((i == 2 ? F : E) / 256) * gguf_sb_bytes(L.ex_type[i]));
    }
    // the per-tile kernels' expert table: the layer's row in host memory, or its copy on the GPU for the missed experts
    // of a split token (ARC_XSPLIT_TAB below)
    cl_mem xtab_l = xc_ ? xc_->xtab[L.il] : nullptr;
<<<<<<< HEAD
=======
    // (NVFP4 experts in the per-tile kernels: exact per 16 since 2026-11-24 (decode.cl NV16, #45); ARC_NVFP4_FOLD=1 folds
    //  the two halves per 32 there too, as the prompt's decode_w8 / moe_rg do, for A/B. UNTESTED HERE: no build or run
    //  on the laptop, the user's rule of 2026-11-24)
    static const bool nv_fold = getenv("ARC_NVFP4_FOLD") && atoi(getenv("ARC_NVFP4_FOLD")) != 0;
    auto nvd = [&](int t) { return t == GGML_NVFP4 && nv_fold ? std::string(" -DNV_FOLD") : std::string(); };
    // (the line once: a member flag checked first, so the per-token path takes no lock and builds no string; the
    //  Researcher's review of f1d38f9)
    // (what takes which path, said as it is (the Researcher's question after skipzx-lab's run): the per-tile kernels run
    //  generation and chunks under rg_min tokens; where decode + GEMM is off for the model (moe_group_ 0: some layer's
    //  experts are not a W8 type, as Inkling 2's BF16 / Q8_0 layers 20-23), they also run every chunk's gate / up, and
    //  only longer chunks' down projection folds, on moe_rg; with decode + GEMM, longer chunks fold in gate / up too)
    if (!nv16_said_ && (L.ex_type[0] == GGML_NVFP4 || L.ex_type[2] == GGML_NVFP4) && (nv16_said_ = true) &&
        first_for_device("nvfp4_per16")) {
      if (nv_fold)
        zlog::eprintf("inferzero: NVFP4 experts: the two scales folded per 32 everywhere (ARC_NVFP4_FOLD=1)\n");
      else if (moe_group_ == 0)
        zlog::eprintf("inferzero: NVFP4 experts: exact per 16 in generation and every prompt chunk's gate / up; the down "
                      "projection of chunks of %d tokens or more (moe_rg) folds the two scales per 32 "
                      "(ARC_NVFP4_FOLD=1: folded everywhere)\n", rg_min);
      else
        zlog::eprintf("inferzero: NVFP4 experts: exact per 16 in generation and prompt chunks under %d tokens; longer "
                      "chunks (moe_rg, decode + GEMM) fold the two scales per 32 (ARC_NVFP4_FOLD=1: folded everywhere)\n",
                      rg_min);
    }
    // standard expert types, per tile (zero/kernels/decode.cl moe_gateup_q / moe_down_q): the tiles in `tiles`
    auto gateup_q = [&](cl_mem tiles) {
      const int grows = gr_gu;
      // (prompt tiles: the activation scales transposed first, a token's 80 scales then one coalesced read instead of
      //  16 lanes in 16 rows; Flash Next 4K prompt: gate / up 8.6 -> 7.0 s with the scales left out entirely)
      static const bool asct_on = !getenv("ARC_MOE_ASCT") || atoi(getenv("ARC_MOE_ASCT")) != 0;
      const bool asct = asct_on && tm > 1 && !q2f;
      // (tried 2026-11-05: the tile's activations loaded once per step into local memory for the work-group's 16
      //  rows, two work-group barriers a step: bit-identical but gate / up 6.2 -> 9.6 s of a Flash Next 4K prompt)
      // (Gyro's TQK / TQ2_T experts, any tile: the persistent state-table form, decode_moe.cl -DTQ_ST; ARC_TQ_ST=0: the
      //  grid form; ARC_TQ_ST_WG=n work-groups of 1,024, default 8: one a Xe-core of the 140V)
      static const bool tq_st_env = !getenv("ARC_TQ_ST") || atoi(getenv("ARC_TQ_ST")) != 0;
      static const int tq_st_wg = getenv("ARC_TQ_ST_WG") ? std::max(1, atoi(getenv("ARC_TQ_ST_WG"))) : 8;
      const uint32_t tqt = L.ex_type[0];
      const bool tq_st = tq_st_env && !q2f && !ink && !hp.ds41 && ggml_is_tq(tqt) && tqt != GGML_TQP5 &&
                         tqt != GGML_TQP6 && tqt != GGML_TQP7 && tq_st_fits(1024);
      static const std::string moe_grf_env = grf_env("ARC_MOE_GRF");  // (read once: every MoE layer of every token)
      cl_kernel k = kernel("decode", (q2f && tm > 1 ? std::string("-cl-intel-256-GRF-per-thread ") : moe_grf_env) +
                                         "-DMOE_Q -DQT=" + std::to_string(L.ex_type[0]) + " -DGROWS=" +
                                         std::to_string(grows) + " -DTM=" + std::to_string(tm) + xdef + hld + q2fd +
                                         (asct ? " -DASCT" : "") + ds_swi_defs() + nvd(L.ex_type[0]) + (tq_st ? " -DTQ_ST" : ""), "moe_gateup_q");
      int M = Mp, K = E, FF = F;
      cl_mem sc = gasc;
      if (asct) {
        cl_kernel t = kernel("ops", "", "asc_transpose");
        int MM = Mp, KB = E / 32;
        set_args(t, 0, gasc, MM, KB, asct_);
        size_t g2[2] = {((size_t)KB + 15) / 16 * 16, (size_t)Mp};
        run("moe_gateup", t, 2, g2, nullptr);
        sc = asct_;
      }
      if (xc_) {
        set_args(k, 0, xtab_l, xtab_l, FF, K, tabs_, gaq, sc, M, tiles, stok_, mh_, xtab_l,
                 xoff(L, 0), xoff(L, 1));
      } else {
        set_args(k, 0, L.ex_q[0], L.ex_q[1], FF, K, tabs_, gaq, sc, M, tiles, stok_, mh_);
      }
      if (ink) set_last_arg(k, ink_esc_gu(L.il));  // (-DMOE_SITU's gate-up scales: the last argument, 11 / 14)
      size_t gws[2] = {((size_t)(F + grows - 1) / grows * 16 + 255) / 256 * 256, max_tiles}, lws[2] = {256, 1};
      if (tq_st) gws[0] = (size_t)tq_st_wg * 1024, gws[1] = 1, lws[0] = 1024;
      run("moe_gateup", k, 2, gws, lws);
    };
>>>>>>> 4d8ae2f0 (Gyro: the state-table kernels only where the GPU gives a work-group 128 KiB of local memory)
    auto quant_h = [&] {
      cl_kernel k = kernel("moe", defs + (q2_ && q2mm_ ? " -DQ2M=" + std::to_string(q2m_hq_) + " -DQ2MS=" + std::to_string(q2m_sc_ / 4)
                                             : std::string()) + (tq_dn ? " -DTQ_ROT" : ""), "moe_quant");
      int FF = Fp;
      set_args(k, 0, mh_, FF, slots_, mhq_, mhsc_);
      if (tq_dn) set_args(k, 5, tq_sg_f_);
      size_t gws[2] = {(size_t)16 * Fp / 256, (size_t)n}, lws[2] = {16, 1};
      run("moe_quant", k, 2, gws, lws);
    };
<<<<<<< HEAD
=======
    auto down_q = [&](cl_mem tiles) {
      // (2..8 rows: 4 rows per sub-group too, Flash Next 2 slots down 27.5 -> 20.7 ms per step; ARC_MOE_GR_DN_S=n)
      static const int gr_dn_s = getenv("ARC_MOE_GR_DN_S") ? std::clamp(atoi(getenv("ARC_MOE_GR_DN_S")), 1, 8) : 4;
      const int grows = T == 1 ? gr_dn : T <= 8 ? gr_dn_s : 1;
      // (Gyro's TQK / TQ2_T down rows, any tile: the persistent state-table form, as gate / up; ARC_TQ_ST=0: the grid form)
      static const bool tq_std_env = !getenv("ARC_TQ_ST") || atoi(getenv("ARC_TQ_ST")) != 0;
      static const int tq_std_wg = getenv("ARC_TQ_ST_WG") ? std::max(1, atoi(getenv("ARC_TQ_ST_WG"))) : 8;
      // (ARC_TQ_SG=0: the down rows' blocks loaded word by word, not one load a lane (vblock_sg, decode.cl))
      static const bool tq_sg_off = getenv("ARC_TQ_SG") && atoi(getenv("ARC_TQ_SG")) == 0;
      const uint32_t tqd = L.ex_type[2];
      const bool tq_std = tq_std_env && !q2f && ggml_is_tq(tqd) && tqd != GGML_TQP5 && tqd != GGML_TQP6 &&
                          tqd != GGML_TQP7 && tq_st_fits(1024);
      // (two passes fused: the 256-register file, as gate / up; with 128 the sums spilled, ocloc: 28-61 scratch messages)
      cl_kernel k = kernel("decode", (q2f ? std::string("-cl-intel-256-GRF-per-thread ") : std::string()) + "-DMOE_Q -DQT=" +
                                         std::to_string(L.ex_type[2]) + " -DGROWS=" + std::to_string(grows) +
                                         " -DTM=" + std::to_string(tm) + xdef +
                                         (Fp != F ? " -DFV=" + std::to_string(F) : std::string()) + q2fd +
                                         nvd(L.ex_type[2]) + (tq_std ? " -DTQ_ST" : "") + (tq_sg_off ? " -DTQ_SG_OFF" : ""), "moe_down_q");
      int NN = E, K = Fp, S = slots_;
      if (xc_)
        set_args(k, 0, xtab_l, NN, K, tabs_, mhq_, mhsc_, S, tiles, swt_, my_, xtab_l, xoff(L, 2));
      else
        set_args(k, 0, L.ex_q[2], NN, K, tabs_, mhq_, mhsc_, S, tiles, swt_, my_);
      size_t gws[2] = {((size_t)(E + grows - 1) / grows * 16 + 255) / 256 * 256, max_tiles}, lws[2] = {256, 1};
      if (tq_std) gws[0] = (size_t)tq_std_wg * 1024, gws[1] = 1, lws[0] = 1024;
      run("moe_down", k, 2, gws, lws);
    };
>>>>>>> 4d8ae2f0 (Gyro: the state-table kernels only where the GPU gives a work-group 128 KiB of local memory)
    // One token whose experts are partly not cached: the cached ones' gate / up and down run while stream_layer reads
    // the others from the SSD, then the others' (the same kernels on per-slot rows: bit-identical). The victims of
    // the reads are never experts of this layer, so the running kernels' experts stay put. Flash Next (22 % cached,
    // 84.5 % hits): 6.6 -> 7.3 tok/s. ARC_XSPLIT=0: all after the reads.
    // (2026-11-20, QUEUE F30: the misses' slots and table entries are set before the cached experts' kernels are
    //  appended, XCache::ensure_slots; ensure() in stream_layer then only reads and copies their records. Before,
    //  their entries were written while those kernels ran, into the table row they had just read, and the GPU could
    //  keep that row's old lines for the missed experts' kernels: an expert's old address, logits apart from run to
    //  run, zero/xcache.h ensure_slots)
    static const bool xsplit = !getenv("ARC_XSPLIT") || atoi(getenv("ARC_XSPLIT")) != 0;
    cl_mem tiles = mtiles_;
    std::vector<int> tl1;
    // (an error between ensure_slots() and ensure(): the misses it entered leave the cache again, XCache::drop_slots)
    struct SlotsGuard {
      XCache* x = nullptr;
      ~SlotsGuard() { if (x) x->drop_slots(); }
    } slots_guard;
    // (a batched step of 2 Flash Next slots split the same way: the same tok/s, 2026-10-27: not kept)
    // (multi-GPU: off. With experts missing, a split model's logits changed from run to run with it (35B over 2 GPUs,
    //  ARC_TP_SIM, 2 GiB caches: up to 1.1 apart from step 7 on), never without it or with ARC_XVERIFY's syncs (QUEUE
    //  F30); likely the same stale table row as above, which ARC_XSPLIT_TP=1 can now test)
    // (ARC_XALL=1: with every expert in the cache, XCache::all_in, checked at each token's first MoE layer, a token's
    //  layers neither read their experts' ids nor call ensure(): ~40 host waits a 35B token fewer, the same kernels
    //  reading the same addresses. On by default on every GPU since 2026-12-03 (discrete cards only before):
    //  xe2_xall, zero/xe2/engine_xe2.h; not multi-GPU)
    const bool xall = xe2_xall();
    // (a pinned layer, the MTP head from a file of its own: every expert resident, its table row fixed, no ensure())
    bool skip_x = xc_ && xc_->pinned(L.il);
    if (!skip_x && xall && xc_ && T == 1 && !ex.use_gemm && hp.moe_std && !tp_moe()) {
      // (a token's first MoE layer: the layer index going down, or for Inkling a new forward, since its loop runs
      //  layers 6-17 three times a token; I1.7 step 2)
      if (hp.inkling ? ink_seq_ != ink_seq_xall_ : L.il <= xall_prev_il_) xc_->all_in();
      xall_prev_il_ = L.il;
      ink_seq_xall_ = ink_seq_;
      skip_x = xc_->all_in_ok;
      if (skip_x) xc_->skip_layer(L.il, NU);
    }
    std::vector<std::pair<int, int>> xmiss;  // (ARC_XCPU: the misses (expert, slot) the CPU computes, zero/cpu/engine_xcpu.h)
    gap_on_ = false;  // (set by the split path's read below; not left over from a layer that threw)
    // (2026-11-24, gyro-s3: verification and batched passes of 2-8 rows split the same way, their per-tile kernels on
    //  the tile lists of their cached and missed experts; before, their misses were read with the GPU idle. Gyro-S on
    //  the Arc 140V with MTP: ensure took 18 % of generation. Each tile computed as before: bit-identical.
    //  ARC_XSPLIT_V=0: off)
    static const bool xsplit_v = !getenv("ARC_XSPLIT_V") || atoi(getenv("ARC_XSPLIT_V")) != 0;
    const int xmt = T * NU;  // (the most tiles of the pass: an expert a tile at T == 1, at most one per (row, expert))
    if (skip_x) {
    } else if (xc_ && (T == 1 || (xsplit_v && T <= 8 && !ex.use_rg && !ex.use_gemm_gu)) && !ex.use_gemm && hp.moe_std &&
               xsplit && !q2g && (!tp_moe() || xsplit_tp())) {
      tl1.resize(1 + 3 * (size_t)xmt);
      const bool xcpu = T == 1 && xcpu_layer_ok(L);
      const auto tr = hclk::now();
      if (xcpu)  // (with the CPU's inputs, one wait: zero/cpu/engine_xcpu.h)
        xcpu_read_tiles(Mp, tl1, q2f && xcpu_q2());  // (two-pass mode: the residual's too, audit 2026-11-20 A2)
      else {
        const zrt::Why why("MoE routing read");  // (ARC_LAUNCH_STATS: its wait by cause)
        CL_CHECK(clEnqueueReadBuffer(cl_.queue, mtiles_, CL_TRUE, 0, tl1.size() * 4, tl1.data(), 0, nullptr, nullptr));
      }
      // (the read waited for the queue: from here the GPU has no kernel queued until this layer's first expert kernel,
      //  gap_end below; the split path's reads and gaps in expert_stats, engine_stream.h)
      gap_t0_ = hclk::now();
      gap_on_ = true;
      split_read_ms_ += std::chrono::duration<double, std::milli>(gap_t0_ - tr).count();
      ++split_reads_;
      if (T == 1) xpredict_after_read(L, tl1);  // (ARC_XPREDICT: its stats, and the next layer's prediction for its read-ahead)
      xt_hit_h_.assign(1, 0);
      xt_miss_h_.assign(1, 0);
      if (xcpu) {  // (the background fills of this layer from earlier tokens: cached from here on, xcache.h fill_commit_at)
        const auto tf = std::chrono::steady_clock::now();
        // (a layer at or below the last one: the next token; Inkling: a new forward, I1.7 step 2)
        if (hp.inkling ? ink_seq_ != ink_seq_xcpu_ : L.il <= xcpu_prev_il_) ++xcpu_tok_;
        xcpu_prev_il_ = L.il;
        ink_seq_xcpu_ = ink_seq_;
        xc_->fill_commit_at(L.il, xcpu_tok_);
        xcpu_fill_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
      }
      for (int t = 0; t < tl1[0] && t < xmt; ++t) {
        const int e = tl1[1 + 3 * t];
        const bool hit = xc_->cached(L.il, e);
        // (ARC_XCPU: a miss whose record is in the RAM tier goes to the CPU; one that is not is read and copied as
        //  before, which puts it in the tier for the next time)
        if (xcpu && !hit && xc_->st.ram_src(L.il, e)) {
          xmiss.emplace_back(e, tl1[2 + 3 * t]);
          continue;
        }
        auto& v = hit ? xt_hit_h_ : xt_miss_h_;
        v.insert(v.end(), tl1.begin() + 1 + 3 * t, tl1.begin() + 4 + 3 * t);
        ++v[0];
      }
      const int nh = xt_hit_h_[0], ng = xt_miss_h_[0];
      // (2026-11-22, #57: the two lists through host memory of their own, copied without a wait. Each blocking write
      //  waited twice (clrt.h's shared bounce buffer), four host waits a split layer: with ARC_XCPU=1 on a B60, ~2 s of
      //  128 tokens. Safe without one: the routing read above has just waited for the queue, so no earlier copy can
      //  still read this memory, and the next write to it comes after the next layer's read. The same lists, the same
      //  results bit for bit; ARC_XLIST_SYNC=1: the blocking writes as before)
      auto write_lists = [&] {
        const size_t nb = (1 + 3 * 8 * (size_t)NU) * 4;  // (room for a pass of up to 8 rows' tiles)
        if (!xt_hit_) {
          xt_hit_ = buf(nb);
          xt_miss_ = buf(nb);
        }
        static const bool list_sync = getenv("ARC_XLIST_SYNC") && atoi(getenv("ARC_XLIST_SYNC")) != 0;
        if (list_sync) {
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_hit_, CL_TRUE, 0, xt_hit_h_.size() * 4, xt_hit_h_.data(), 0,
                                        nullptr, nullptr));
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_miss_, CL_TRUE, 0, xt_miss_h_.size() * 4, xt_miss_h_.data(), 0,
                                        nullptr, nullptr));
          return;
        }
        // (host memory the copies read from after this returns: two halves used in turn, so a second write before the
        //  queue has drained (no caller does one today: each comes after the routing read's wait) still leaves the
        //  first copy's bytes alone. zrt::imm() flushes a recorded batch first (ARC_BATCH), so the copies stay in order
        //  with the kernels that read xt_hit_ / xt_miss_. Freed with the engine's host memory, host_ptrs_)
        if (!xt_lists_h_) {
          xt_lists_h_ = (uint8_t*)zrt::host_alloc(4 * nb);
          host_ptrs_.push_back(xt_lists_h_);
        }
        uint8_t* const h = xt_lists_h_ + (xt_lists_half_ ^= 1) * 2 * nb;
        memcpy(h, xt_hit_h_.data(), xt_hit_h_.size() * 4);
        memcpy(h + nb, xt_miss_h_.data(), xt_miss_h_.size() * 4);
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_hit_->ptr, h, xt_hit_h_.size() * 4, nullptr, 0, nullptr));
        ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_miss_->ptr, h + nb, xt_miss_h_.size() * 4, nullptr, 0,
                                               nullptr));
      };
      if (nh > 0 && ng > 0) {
        write_lists();
        // (ARC_OURS_XSPLIT_EARLY=1, gyro-s4: the table row final before the first kernel that reads it, XCache::ensure_slots
        //  (gyro-s3's fix of 2026-11-20, QUEUE F30): the ids of the ensure() below, the GPU's experts with ARC_XCPU's
        //  misses on the CPU, else every tile's in the routing's order as stream_layer has. Off: upstream's way, the
        //  misses' entries written in ensure() while the hits' kernels run, their row copied for the misses' kernels
        //  (ARC_XSPLIT_TAB below))
        if (ours_xsplit_early()) {
          std::vector<int> ids;
          if (!xmiss.empty())
            for (const auto* v : {&xt_hit_h_, &xt_miss_h_})
              for (int t = 0; t < (*v)[0]; ++t) ids.push_back((*v)[1 + 3 * t]);
          else
            for (int t = 0; t < std::clamp(tl1[0], 0, xmt); ++t) ids.push_back(tl1[1 + 3 * t]);
          const auto h0 = hclk::now();
          xc_->ensure_slots(L.il, ids.data(), ids.size(), false);
          slots_guard.x = xc_.get();
          const double ms = hms(h0);
          hst_ensure_ms_ += ms;
          if (T == 1) gen_ensure_ms_ += ms;
        }
        gap_end(0);  // (the hits' kernels before the misses' reads)
        experts("moe_gateup", ep, gemm::Route::ExpertSmall, [&] { mm_expert_small_gu(L, ex, T, Mp, xt_hit_, xtab_l); });
        quant_h();
        experts("moe_down", ep, gemm::Route::ExpertSmall, [&] { mm_expert_small_dn(L, ex, T, xt_hit_, xtab_l); });
        tiles = xt_miss_;
      } else if (!xmiss.empty() && nh + ng > 0) {  // (the GPU's experts are the hits alone, or the copied misses alone)
        write_lists();
        tiles = nh > 0 ? xt_hit_ : xt_miss_;
      }
    }
    // (decode + GEMM decodes every expert of a group: the layer's experts all resident first)
    // (ARC_XCPU: the GPU's experts, hits and the misses not in the RAM tier, through ensure; the CPU's are not copied)
    const bool xgpu = xmiss.empty() || xt_hit_h_[0] + xt_miss_h_[0] > 0;
    if (!xmiss.empty()) {
      std::vector<int> ids;
      for (const auto* v : {&xt_hit_h_, &xt_miss_h_})
        for (int t = 0; t < (*v)[0]; ++t) ids.push_back((*v)[1 + 3 * t]);
      if (!ids.empty()) xc_->ensure(L.il, ids.data(), ids.size(), false, false);
    } else if (xc_ && !skip_x) {
      stream_layer(L, T, ex.use_gemm_gu, tl1.empty() ? nullptr : tl1.data());
    }
    // ---- (2026-11-19, issue #56) a split token's missed experts read their table from the GPU. Their entries are
    //      written by the host in ensure() just after the cached experts' kernels read that same row of host memory;
    //      on an A770 the missed experts' kernels then read wrong addresses (the 35B's text corrupted, logits changing
    //      from run to run, ARC_XSPLIT=0 right; skipzx-lab). Here the finished row is copied into a GPU buffer,
    //      which the missed experts' kernels read instead: the same addresses, the same results bit for bit; one
    //      host wait more a split layer. ARC_XSPLIT_TAB=1: this; 2: only that wait (the row in host memory, a test);
    //      0: as before. Default 1 on every GPU since 2026-11-21: first only on Alchemist, but a Panther Lake B390 under
    //      Linux showed the same race (issue #74: Flash Next with a cold cache, KL against f32 0.88 mean / 10.3 max,
    //      10 of 13 top tokens; with 1: 0.0075 / 0.026, 13 of 13, as ARC_XSPLIT=0). Nothing in it is Alchemist's: the
    //      read is the same on every GPU. (Also no longer computed from the first engine's GPU for all of a split)
    //      (2026-11-20: the same stale row made the 140V's logits differ from run to run, rarely; the row is now
    //       final before the cached experts' kernels read it (XCache::ensure_slots above), which should make this
    //       copy unneeded: kept on until measured without it)
    if (tiles == xt_miss_ && xt_miss_) {
      static const int xs_tab = getenv("ARC_XSPLIT_TAB") ? atoi(getenv("ARC_XSPLIT_TAB")) : 1;
      if (xs_tab == 1) {
        const size_t nb = (size_t)hp.n_expert * 8;
        if (!xt_tab_) xt_tab_ = buf(nb);
        // (design-step-waits step 1, 2026-12-03: the row copied into pinned host staging, a slot per layer, and an
        //  appended copy from it, as write_lists does, instead of the blocking write's two waits. A slot is written
        //  again only at its layer's next split, after that layer's routing read has waited for the queue, so the
        //  copy has run by then; zrt::imm() keeps it in order with the kernels around it. The same bytes: bit for bit.
        //  ARC_XLIST_SYNC=1: the blocking write as before)
        static const bool tab_sync = getenv("ARC_XLIST_SYNC") && atoi(getenv("ARC_XLIST_SYNC")) != 0;
        const uint64_t* row = xc_->xaddr + (size_t)L.il * hp.n_expert;
        if (tab_sync || L.il < 0 || L.il >= xc_->NL) {
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, xt_tab_, CL_TRUE, 0, nb, row, 0, nullptr, nullptr));
        } else {
          if (!xt_tab_h_) {
            xt_tab_h_ = (uint8_t*)zrt::host_alloc((size_t)xc_->NL * nb);
            host_ptrs_.push_back(xt_tab_h_);
          }
          uint8_t* const h = xt_tab_h_ + (size_t)L.il * nb;
          memcpy(h, row, nb);
          zrt::gpu_writes.fetch_add(1, std::memory_order_relaxed);  // (as clEnqueueWriteBuffer counts it)
          const zrt::WhyDefault why_("write");
          try {
            ZE_CHECK(zeCommandListAppendMemoryCopy(zrt::imm(), xt_tab_->ptr, h, nb, nullptr, 0, nullptr));
          } catch (...) {  // (the queue drained before the error goes on: no copy left reading the slot)
            try { zrt::sync(); } catch (...) {}
            throw;
          }
        }
        xtab_l = xt_tab_;
      } else if (xs_tab == 2) {
        zrt::sync();
      }
    }
    // (ARC_CHECK_ROUTES: each routed expert resident and its table entry its own slot's address; a pinned layer's row
    //  is fixed, and a miss the CPU computes (ARC_XCPU) has no GPU copy)
    if (!chk_ids.empty() && xc_ && L.il >= 0 && L.il < xc_->NL && !xc_->pinned(L.il)) {
      zrt::sync();
      const size_t r0 = (size_t)L.il * hp.n_expert;
      for (size_t j = 0; j < chk_ids.size(); ++j) {
        const int e = chk_ids[j];
        bool cpu = false;
        for (const auto& m : xmiss) cpu = cpu || m.first == e;
        const int s = xc_->where[r0 + e];
        if (!cpu && (s < 0 || xc_->xaddr[r0 + e] != (uint64_t)xc_->pools[xc_->pool_of[L.il]].addr[s]))
          throw std::runtime_error("ARC_CHECK_ROUTES: layer " + std::to_string(L.il) + ", token " +
                                   std::to_string(j / NU) + " at position " + std::to_string(pos) + ": expert " +
                                   std::to_string(e) + (s < 0 ? " not resident" : " with a stale table entry") +
                                   " before its kernels");
      }
    }
    // (a split layer's first expert kernel: all hits (1), or misses read first, on the GPU or the CPU (2))
    if (gap_on_) gap_end(xt_miss_h_[0] == 0 && xmiss.empty() ? 1 : 2);
    // (the experts' gate / up and down through the shared layer, on the plan's routes: zero/gemm/strategies/expert.h)
    experts("moe_gateup", ep, ex.gu, [&] {
      if (ex.gu == gemm::Route::ExpertRg) {
        moe_rg(L, 0, Mp, ex);
      } else if (ex.gu == gemm::Route::ExpertGemm) {
        moe_gemm(L, 0, Mp, ex);
      } else if (ex.gu == gemm::Route::ExpertSmall) {
        if (xgpu) mm_expert_small_gu(L, ex, T, Mp, tiles, xtab_l);  // (ARC_XCPU: none when the CPU takes all of the layer's experts)
      } else {
        mm_expert_tile_gu(L, ex, Mp, defs);
      }
    });
    if (xgpu) quant_h();
    // shared expert down: its quantized input replaces the FFN input in aq_ (the expert GEMM above has read it)
    if (!g4 && !ink) {  // (Inkling: no shared expert)
      int a32 = 1, gelu = 0;
      set_args(k_swiglu_, 0, gu, Fs, Mp, T, aq_, asc_, absum_, a32, fused, gelu);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      if (wide_rows(T)) run_rows_wide("swiglu_quant", k_swiglu_, Fs, T);
      else run("swiglu_quant", k_swiglu_, 2, gws, lws);
      linear("gemm_down_sh", L.down_sh, Mp, msh_, E, 0, 0, true);
    }
    experts("moe_down", ep, ex.dn, [&] {
      if (ex.dn == gemm::Route::ExpertRg) {
        moe_rg(L, 2, Mp, ex);
      } else if (ex.dn == gemm::Route::ExpertGemm) {
        moe_gemm(L, 2, Mp, ex);
      } else if (ex.dn == gemm::Route::ExpertSmall) {
        if (xgpu) mm_expert_small_dn(L, ex, T, tiles, xtab_l);
      } else {
        mm_expert_tile_dn(L, ex, defs);
      }
    });
    // (ARC_XCPU_Q2=0: one pass on the CPU; the CPU's slots copied into my_ ahead of moe_combine)
    if (!xmiss.empty()) experts("moe_cpu", gemm::Route::ExpertCpu, [&] { xcpu_run(L, xmiss, Mp, q2f && xcpu_q2()); });
    if (tp_moe()) {
      tp_moe_combine(T);  // (this GPU's experts + the shared expert on GPU 0, summed over the GPUs)
    } else if (ink && ink_defer_combine_) {
      // (Inkling, one token, I2 step 1: ink_layer sums my_ with its FFN conv and residual in one launch, ink_moe_out)
    } else if (hp.hc && !g4 && !ink && !hp.ds41 && moe_hc_fuse_on()) {
      // (Flash Next: the block output and its step into the residual streams in one kernel, moe.cl moe_combine_hc;
      //  the caller skips its hc_combine, moe_hc_done_. ARC_MOE_HC_FUSE=0: the fill, moe_combine and hc_combine)
      cl_kernel k = kernel("moe", defs, "moe_combine_hc");
      int ld = L.hc_down[1].N, off = hp.hc_lr, hc = hp.hc_n;
      set_args(k, 0, hco_, msh_, sgate_, my_, minv_, E, x_, hc_lo_, ld, off, hc);
      size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};
      run("moe_combine", k, 2, gws, lws);
      moe_hc_done_ = true;
      hc_rinv_tag_ = -1;  // (no hc_combine_rms: the next mixer's norms computed by it)
    } else {
      cl_kernel k = kernel("moe", defs, "moe_combine");
      // (Flash Next, DeepSeek-V4.1: the block output alone, combined into the streams after)
      // (the output read as zero by the kernel itself (z), not zeroed by a launch before it: a launch less a MoE layer,
      //  bit for bit (2026-12-03; a zero_k each layer before, design-step-waits.md step 1). Gemma 4 waits for its
      //  rebuild on the shared layer)
      const int z = ink ? 3 : (hp.hc || hp.ds41) ? 1 : 0;
      if (g4) fill(gmoe_, (size_t)T * E * 4);    // (Gemma 4: the experts' sum alone; msh_ stays zero)
      // (Inkling: the experts' sum alone into ink_mo_; it is also the shared expert's input, read as 0 (z bit 2) times
      //  the zero gate, so no stale buffer enters the sum)
      set_args(k, 0, ink ? ink_mo_ : g4 ? gmoe_ : hp.hc || hp.ds41 ? hco_ : x_, ink ? ink_mo_ : msh_, sgate_, my_, minv_, E, z);
      size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};  // (moe_combine checks c < N)
      run("moe_combine", k, 2, gws, lws);
    }
    if (!xmiss.empty()) {  // (the CPU's experts into the cache in the background, for the next tokens)
      const auto tf = std::chrono::steady_clock::now();
      std::vector<int> ids;
      for (auto& m : xmiss) ids.push_back(m.first);
      xc_->fill(L.il, ids.data(), ids.size(), xcpu_tok_);
      xcpu_fill_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf).count();
    }
    // (debug, ARC_DBG_MOE=layer: that layer's shared-expert output, its gate and the FFN output of the last row)
    static const int dbg_moe = getenv("ARC_DBG_MOE") ? atoi(getenv("ARC_DBG_MOE")) : -1;
    if (L.il == dbg_moe && hp.hc && T > 1) {
      std::vector<float> a(E), b(E), g(1);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, msh_, CL_TRUE, (size_t)(T - 1) * E * 4, E * 4, a.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, sgate_, CL_TRUE, (size_t)(T - 1) * 4, 4, g.data(), 0, nullptr, nullptr));
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, hco_, CL_TRUE, (size_t)(T - 1) * E * 4, E * 4, b.data(), 0, nullptr, nullptr));
      FILE* f = fopen("moe_dbg_gpu.bin", "wb");
      fwrite(a.data(), 4, E, f); fwrite(g.data(), 4, 1, f); fwrite(b.data(), 4, E, f);
      fclose(f);
    }
  }

  // ARC_XSPLIT_TP=1 (2026-11-19, a test): the split above on a split model too. It was turned off there for logits that
  // changed from run to run (QUEUE F30), much like issue #56's on an A770, whose cause was the missed experts reading
  // their table row in host memory just after the hits' kernels read it (ARC_XSPLIT_TAB); this tests whether the
  // table's GPU copy settles F30 as well, before the split comes back for split models
  // (2026-11-20: the row is now final before the hits' kernels read it, XCache::ensure_slots, with or without that
  //  copy: the test to repeat with ARC_TP_SIM)
  // (ARC_OURS_XSPLIT_EARLY=1, gyro-s4: a split token's misses get their slots and table entries before the hits' kernels
  //  are appended, XCache::ensure_slots; see layer_moe)
  static bool ours_xsplit_early() {
    static const bool on = getenv("ARC_OURS_XSPLIT_EARLY") && atoi(getenv("ARC_OURS_XSPLIT_EARLY")) != 0;
    return on;
  }
  static bool xsplit_tp() {
    static const bool on = getenv("ARC_XSPLIT_TP") && atoi(getenv("ARC_XSPLIT_TP")) != 0;
    return on;
  }
<<<<<<< HEAD
=======
  static bool moe_gemm_part_ok(const Layer& L, int i) {
    // (the per-tile GEMM has no min term and no native Q8_0 form)
    return is_w8_type(L.ex_type[i]) && L.ex_type[i] != GGML_Q8_0 && L.ex_type[i] != GGML_Q4_0 && w8_variant(L.ex_type[i]) < 2;
  }
  static bool moe_gemm_layer_ok(const Layer& L) {
    return moe_gemm_part_ok(L, 0) && moe_gemm_part_ok(L, 1) && moe_gemm_part_ok(L, 2);
  }
  // ARC_MOE_GEMM_PAD=1 (2026-11-17, opt-in): decode + GEMM for the gate / up of experts whose width is padded (Flash
  // Next: F 640 in rows of Fp 768), their down projection staying on moe_rg. A Pro B70's Flash Next 4K / 16K prompt
  // spent 45 / 42 % of its GPU time in moe_gateup on the per-tile kernel (DP4a, decoding IQ3_S in the GEMM), where the
  // 35B's experts take decode + the XMX GEMM (joshdev-de, issue #27). Gate / up are N = F rows (a multiple of 16) of K =
  // n_embd values (a multiple of 256): the GEMM takes them as they are, writing h at the row stride Fp; moe_quant
  // reads its first F columns (FV) only. Not bit-identical to the per-tile kernel (another summation order): KL-checked
  // On by default since 2026-11-17 on discrete cards with 16-lane XMX: a Pro B70's Flash Next 4K prompt 1,182 -> 1,414
  // tok/s (moe_gateup 1,504 -> 506 ms; joshdev-de, issue #27, release 2026.11.17.03); the laptop's KL against the
  // per-tile kernel 0.00000. iGPUs and 8-lane GPUs keep the per-tile kernel (slower there without 16-lane XMX: the
  // decode of every expert costs more than the GEMM saves). ARC_MOE_GEMM_PAD=0 / 1 force it
  bool moe_gemm_pad_on() const {
    static const char* e = getenv("ARC_MOE_GEMM_PAD");  // (read once: every MoE layer)
    const bool on = e ? atoi(e) != 0 : (!zrt::integrated() && xmx_ && !cl_.sg8);
    // (not Gemma 4 26B (704 padded to 768): its experts take GELU, which moe_gemm's fused epilogue lacks, and its two
    //  passes go to moe_rg anyway; audit 2026-11-17)
    return on && hp.n_ff_exp_pad != hp.n_ff_exp && !hp.gemma;
  }
  bool moe_gemm_gu_layer_ok(const Layer& L) const {
    return hp.n_ff_exp_pad == hp.n_ff_exp ? moe_gemm_layer_ok(L)
                                          : moe_gemm_pad_on() && moe_gemm_part_ok(L, 0) && moe_gemm_part_ok(L, 1);
  }
  bool moe_gemm_ok() const {
    if (!hp.moe_std) return false;
    for (const Layer& L : layers_)
      if (!moe_gemm_gu_layer_ok(L)) return false;
    return true;
  }
  // moe_rg's types: no per-block mins, not requantized by decode_w8 (IQ1_M: its own scale layout)
  static bool moe_rg_type(uint32_t t) {
    return is_per32_type(t) || t == GGML_IQ4_XS || t == GGML_IQ3_S || t == GGML_IQ3_XXS || t == GGML_IQ2_XXS ||
           t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_Q6_K || t == GGML_Q3_K || ggml_is_tq(t);  // (Gyro: per-32 too)
  }
  static bool moe_rg_layer_ok(const Layer& L) {
    for (int i = 0; i < 3; ++i)
      if (!moe_rg_type(L.ex_type[i])) return false;
    return true;
  }
  // Experts of a prompt chunk through zero/kernels/decode.cl moe_rg (the int8 GEMM of zero/kernels/gemm.cl on the raw rows,
  // decoded in registers): part 0 = gate, then up with the fused SwiGLU into mh_; part 2 = down, routing-weighted,
  // into my_. All the chunk's tiles in one launch per matrix (work-groups past the tile count exit at once).
  void moe_rg(Layer& L, int part, int Mp, size_t max_tiles) {
    const int E = hp.n_embd, F = hp.n_ff_exp, NE = hp.n_expert;
    static const int ny_env = getenv("ARC_MOE_RG_NY") ? atoi(getenv("ARC_MOE_RG_NY")) : 0;
    const std::string xd = xc_ ? " -DXCACHE" : "";
    // (Gyro's trellis experts: gate / up on the rotated FFN input, aqr_ / ascr_; the down rows' pairs need FV in the
    //  kernel's addresses, decode.cl XR)
    const bool tq_gu = ggml_is_tq(L.ex_type[0]) && tq_rot_gu_;
    for (int i = part; i < (part == 0 ? 2 : 3); ++i) {
      static const std::string imul = getenv("ARC_RG_IMUL") && atoi(getenv("ARC_RG_IMUL")) != 0 ? " -DRG_IMUL" : "";
      // (Inkling, I1.7 step 4: the up pass, which applies the activation, with situ and the gate-up scales)
      const bool ink_up = hp.inkling && i == 1;
      const std::string tq_fv = ggml_is_tq(L.ex_type[i]) && i == 2 && hp.n_ff_exp_pad != F ? " -DFV=" + std::to_string(F) : "";
      // (tried 2026-11-23: runs of up to 2 / 4 consecutive tiles of one expert sharing each decoded chunk, bit-identical
      //  but no faster on the 140V: the tile loop was too large to unroll, so its sums went through select chains
      //  (ocloc; docs/arc140v-plan.md step 2)
      // (Gyro's trellis experts: the persistent state-table form, decode_moe.cl moe_rg -DTQ_ST: 8 work-groups of 512, one a
      //  Xe-core of the 140V; ARC_TQ_ST=0: the grid form)
      // (not with the XMX form, ARC_MOE_RG_XMX=1: on 2026-11-25 the two together lost the 140V's GPU (device lost in
      //  moe_rg, right after the TQK6 first-use check had passed bit for bit; not investigated, as no GPU work may follow a
      //  hang before a restart). The XMX form keeps the grid launch it was checked with)
      static const bool rg_st_env = !getenv("ARC_TQ_ST") || atoi(getenv("ARC_TQ_ST")) != 0;
      const uint32_t rgt = L.ex_type[i];
      const bool rg_st = rg_st_env && ggml_is_tq(rgt) && rgt != GGML_TQP5 && rgt != GGML_TQP6 && rgt != GGML_TQP7 && !hp.inkling &&
                         !(q2_ && q2mm_) && rgx_defs(L, i).empty() && tq_st_fits(512);
      const std::string rg_opts = "-cl-intel-256-GRF-per-thread -DMOE_RG -DQT=" + std::to_string(L.ex_type[i]) + xd + imul + tq_fv +
                                  (ink_up ? ink_situ_defs() : std::string()) + (rg_st ? " -DTQ_ST" : "");
      cl_kernel k = kernel("decode", rg_opts, "moe_rg");
      // (ARC_MOE_RG_XMX, zero/xe2/engine_moe_xw.h: the XMX form for this type; at its first use checked against k)
      const std::string xdefs = rgx_defs(L, i);
      cl_kernel kx = xdefs.empty() ? nullptr : rgx_kernel(rgx_key(L, i), rg_opts + xdefs);
      const bool x_check = kx && rgx_state_[rgx_key(L, i)] == 0;
      // (Flash Next: h rows of Fp = 768 for F = 640 values; the down projection's rows padded to Fp with zeros)
      const int Fp = hp.n_ff_exp_pad;
      int N = i == 2 ? E : F, K = i == 2 ? Fp : E, M = i == 2 ? slots_ : Mp, ldc = i == 2 ? E : Fp,
          acc = i == 1 ? 2 : 0, ne = NE,
          um = i == 2 ? 0 : 1, us = i == 2 ? 1 : 0;
      int kv = i == 2 ? F : K;
      // (two-pass mode: the matrix on the values, then on their residual, added; the up projection into mh2_ and
      //  the GELU product after both)
      const int passes = q2_ && q2mm_ ? 2 : 1;
      for (int ps = 0; ps < passes; ++ps) {
        cl_mem a = i == 2 ? (ps ? from(mhq_, q2m_hq_) : mhq_) : tq_gu ? aqr_ : (ps ? from(aq_, q2_aq_) : aq_);
        cl_mem as = i == 2 ? (ps ? from(mhsc_, q2m_sc_) : mhsc_) : tq_gu ? ascr_ : (ps ? from(asc_, q2_sc_) : asc_);
        cl_mem c = i == 2 ? my_ : (q2_ && q2mm_ && i == 1 ? mh2_ : mh_);
        int ac = q2_ && q2mm_ ? ps : acc;
        const size_t ny = ny_env > 0 ? (size_t)ny_env : max_tiles;
        auto launch = [&](cl_kernel kk, cl_mem cc) {
          if (xc_)
            set_args(kk, 0, xc_->xtab[L.il], N, K, tabs_, a, as, cc, M, ldc, ac, mtiles_, mtstart_, ne, stok_, um, swt_, us,
                     kv, xc_->xtab[L.il], xoff(L, i));
          else
            set_args(kk, 0, L.ex_q[i], N, K, tabs_, a, as, cc, M, ldc, ac, mtiles_, mtstart_, ne, stok_, um, swt_, us, kv);
          if (ink_up) set_last_arg(kk, ink_esc_gu(L.il));  // (-DMOE_SITU: the last argument, 18 / 20)
          size_t gws[2] = {(size_t)N, ny}, lws[2] = {16, 1};
          if (rg_st) gws[0] = (size_t)8 * 512, gws[1] = 1, lws[0] = 512;
          run(i == 2 ? "moe_down" : "moe_gateup", kk, 2, gws, lws);
        };
        if (x_check && ps == 0) {
          // (c whole: a row per slot (gate / up mh_ / mh2_, down my_), slots_ x ldc floats, engine_alloc.h)
          rgx_first_use(rgx_key(L, i), c, (size_t)slots_ * ldc * 4, k, kx, launch);
        } else {
          launch(kx && rgx_state_[rgx_key(L, i)] == 1 ? kx : k, c);
        }
      }
      if (q2_ && q2mm_ && i == 1) {
        cl_kernel g = kernel("moe", "-DNE=" + std::to_string(NE) + " -DNU=" + std::to_string(hp.n_expert_used) + " -DTM=16" +
                                        (hp.gemma ? "" : " -DSILU"),  // (Flash Next's precise mode: silu(gate) * up)
                             "moe_gelu_mul");
        int ld = Fp, fv = F;
        set_args(g, 0, mh_, mh2_, ld, fv);
        size_t gws[2] = {(size_t)Fp, (size_t)cur_T_ * hp.n_expert_used};  // (the pass's slots: T x NU rows)
        run("moe_gateup", g, 2, gws, nullptr);
      }
    }
  }
  // Experts of a prompt chunk through the int8 GEMM: part 0 = gate + up (h = silu(x Wg^T) * x Wu^T into mh_),
  // part 2 = down (routing-weighted into my_). Per group of moe_group_ experts: decode to W8, then one GEMM over
  // the group's slot tiles (tiles per expert from moe_scan's tstart).
  void moe_gemm(Layer& L, int part, int Mp) {
    const int E = hp.n_embd, F = hp.n_ff_exp, NE = hp.n_expert, G = moe_group_, Fp = hp.n_ff_exp_pad;
    for (int i = part; i < (part == 0 ? 2 : 3); ++i) {
      const int N = i == 2 ? E : F, K = i == 2 ? F : E;
      const size_t eb = (size_t)N * (K / 256) * raw_padded_sb_bytes(L.ex_type[i]);  // raw bytes per expert
      if (L.ex_sub[i].empty() && !xc_) {
        const size_t total = NE * eb + kRawSlack;  // (upload_padded: the superblocks + the slack)
        for (int e0 = 0; e0 < NE; e0 += G) {
          cl_buffer_region reg{e0 * eb, std::min(total - e0 * eb, G * eb + kRawSlack)};
          cl_int err;
          L.ex_sub[i].push_back(clCreateSubBuffer(L.ex_q[i], CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err));
          CL_CHECK(err);
          mems_.push_back(L.ex_sub[i].back());
        }
      }
      const bool ink_up = hp.inkling && i == 1;  // (Inkling: the up pass with situ and the gate-up scales)
      cl_kernel k = moe_gemm_kernel(100 + w8_variant(L.ex_type[i]), -1, ink_up);
      // tile work-groups per launch: about the average tile count of a group (more loop over the tiles)
      // (ARC_MOE_CG / ARC_MOE_WY: sub-groups per work-group along the columns / the tiles, default 1 x 1; the same
      //  sums in the same order whatever the shape)
      // (at most 32 sub-groups per work-group: CG 1 / 2 / 4, WY up to 32 / CG; self audit 2026-11-08)
      // (a Data Center GPU Max: CG 4 by default, see xehpc_on in zero/xe2/engine_xe2.h)
      static const int mcg_e = getenv("ARC_MOE_CG") ? std::clamp(atoi(getenv("ARC_MOE_CG")), 1, 4) : 0;
      const int mcg = mcg_e ? mcg_e : xehpc_on() ? 4 : 1;
      static const int mwy_e = getenv("ARC_MOE_WY") ? std::max(1, atoi(getenv("ARC_MOE_WY"))) : 1;  // (read once)
      const int mwy = std::min(mwy_e, 32 / (mcg == 3 ? 2 : mcg));
      const int cg = N % (16 * mcg) == 0 ? mcg : 1;
      const size_t ny = (std::max<size_t>(64, (size_t)cur_T_ * hp.n_expert_used / 16 / (NE / G) + G) + mwy - 1) / mwy * mwy;
      for (int e0 = 0; e0 < NE; e0 += G) {
        if (xc_)
          decode_w8_x(L, i, e0, G, N, K);
        else
          decode_w8(L.ex_sub[i][e0 / G], L.ex_type[i], G * N, K, moe_wq_, moe_wh_);
        // (gate / up: h rows of Fp, as the per-tile kernels and moe_rg write them; Fp = F unless the experts are padded)
        int M = i == 2 ? slots_ : Mp, NN = N, KK = K, ldc = i == 2 ? N : Fp, acc = i == 1 ? 2 : 0, e1 = e0 + G, um = i == 2 ? 0 : 1,
            us = i == 2 ? 1 : 0;
        set_args(k, 0, moe_wq_, moe_wh_, i == 2 ? mhq_ : aq_, i == 2 ? mhsc_ : asc_, absum_, i == 2 ? my_ : mh_, M, NN,
                 KK, ldc, acc, mtiles_, mtstart_, e0, e1, stok_, um, swt_, us);
        if (ink_up) set_last_arg(k, ink_esc_gu(L.il));  // (gemm.cl -DMOE_SITU: the last argument, 19)
        size_t gws[2] = {(size_t)N, ny}, lws[2] = {16 * (size_t)cg, (size_t)mwy};
        run(i == 2 ? "moe_down" : "moe_gateup", k, 2, gws, lws);
      }
    }
  }
>>>>>>> 4d8ae2f0 (Gyro: the state-table kernels only where the GPU gives a work-group 128 KiB of local memory)
