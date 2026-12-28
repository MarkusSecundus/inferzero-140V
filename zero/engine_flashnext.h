// Qwen3.8 Flash Next: hyper-connection mixers and the PLE n-gram embeddings.
// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from: not a
// header of its own. Split out of engine.h unchanged on 2026-10-23 (QUEUE F26.3).

  // ---------------------------------------------------------------- Flash Next hyper-connections and PLE
  // (ARC_HC_RINV: the last hc_combine_rms's tag (2 il + block), rows and residual buffer; -1: none since)
  int hc_rinv_tag_ = -1, hc_rinv_T_ = 0;
  cl_mem hc_rinv_x_ = nullptr;
  // The mixer of rows r0 .. r0 + T - 1 of the residual streams x_: per-stream norm, low-rank down (+ inject logits,
  // into hc_lo_), silu(lo / hc_n), up to the stream gates, then the gated mean over the streams = the block input
  // (f32 in hco_, quantized in aq_ / asc_ / absum_ with Mp rows). want: the tag of the combine just before it, whose
  // streams' 1 / rms (ARC_HC_RINV) it may read instead of summing them (-1: none)
  // ARC_HC_FLAT=1 (2026-12-07, opt-in): the single-token and verification mixers (hc_down1 / hc_up1) built with their
  // shape as constants (-DHC_SHAPE), every loop unrolled and hc_up1's gate operands loaded before its dots; bit for
  // bit. ARC_HC_CFUSE=1 (implies it): the combine after the attention block done inside the FFN mixer of one row
  // (-DHC_CMB, hc_cfuse_ok), one launch fewer a layer; bit for bit. For the B60 (#121), whose mixers take 33-45 us a
  // launch for ~2.3 MB: few work-groups for its 20 Xe-cores, each a chain of memory latencies.
  // 2026-12-08: ARC_HC_CFUSE on by default on every GPU kind (=0 off, and FLAT with it unless ARC_HC_FLAT=1):
  // B60 tg128 52.54 -> 53.21 tok/s (+1.3 %; FLAT alone +0.8 %), the laptop +5 %, bit for bit
  // (gyro-s4 2026-12-09: hc_up1 with -DHC_SHAPE at 2-4 rows too (verification passes) on Xe2-LPG (the Arc 140V), whose
  //  64-byte registers hold them: Qwen4 --mtp, 256 tokens, two profiled rounds: hc_up1 681-683 -> 600-601 ms, the same
  //  text; 7 rows spilled 384 bytes a thread (driver 9175). ARC_HC_SHAPE_RT=0: off, =1: on for any GPU kind)
  bool hc_shape_rt(int T) const {
    static const int env = getenv("ARC_HC_SHAPE_RT") ? (atoi(getenv("ARC_HC_SHAPE_RT")) != 0 ? 1 : 0) : -1;
    return T <= 4 && (env >= 0 ? env == 1 : gemm_kind() == gemm::Kind::Xe2LPG);
  }
  bool hc_shape_ok() const {
    const int E = hp.n_embd, HC = hp.hc_n;
    return E % 256 == 0 && (HC * E / 8) % 256 == 0 && HC <= 8;
  }
  bool hc_flat_on() const {
    static const bool flat = getenv("ARC_HC_FLAT") && atoi(getenv("ARC_HC_FLAT")) != 0;
    return (flat || hc_cfuse_on()) && hc_shape_ok();
  }
  // (gyro-s4: the FFN combine deferred into the next layer's attention mixer, run_layer; -1: none pending)
  int pend_cmb_ = -1, pend_T_ = 0, pend_il_ = 0;
  cl_mem pend_x_ = nullptr;
  static bool hc_cfuse2_on() {
    static const bool on = !getenv("ARC_HC_CFUSE2") || atoi(getenv("ARC_HC_CFUSE2")) != 0;
    return on && hc_cfuse_on();
  }
  static bool hc_cfuse_on() {
    static const bool on = !getenv("ARC_HC_CFUSE") || atoi(getenv("ARC_HC_CFUSE")) != 0;
    return on;
  }
  // (whether hc_mix may take the combine before it: one row, the fused path's shape, and nothing reading the streams
  //  between (the debug rows off))
  bool hc_cfuse_ok(int T) const {
    return hc_cfuse_on() && T == 1 && hc_shape_ok() && hp.hce() <= 10240 && hc_lr_pad() <= 1024;
  }
  // ARC_HC_CNORM=1 / 0, else the kind's on Qwen4 (gemm::GpuDefaults::hc_cnorm; Flash Next only with =1: not run
  // there yet, and the fused norm has no check at run time; 2026-12-15): a prompt chunk's combine done inside the next
  // mixer's norm (hc_norm_quant -DHN_ADD). Where hc_upmix runs, xn is not stored: hc_upmix computes it from the
  // streams and their 1 / rms (-DHN_RINV, -DHX_RES), and without the two-pass layout the norm writes the rows' rounding
  // residual too (-DHN_RES). The 1 / rms and those rows lie in hc_gate_, which hc_upmix leaves free. Bit for bit.
  // By default only in the mixers whose hc_upmix reads the streams (hc_mix): a fused norm that stores xn too was slower
  // than the two launches (a B580's precise mode, #123: 280 against 243 ms at 4K); =1 everywhere
  static int hc_cnorm_env() {
    static const int env = getenv("ARC_HC_CNORM") ? (atoi(getenv("ARC_HC_CNORM")) != 0 ? 1 : 0) : -1;
    return env;
  }
  bool hc_cnorm_ok(int T) const {
    const int env = hc_cnorm_env();
    return (env >= 0 ? env == 1 : hp.qwen4 && gemm_defaults().hc_cnorm) && T > 8 && hp.hc_n <= 16;
  }
  bool hc_ctake_ok(int T) const { return hc_cfuse_ok(T) || hc_cnorm_ok(T); }
  // ARC_HC_LFUSE (2026-12-09, default on, =0 off): a layer's FFN combine left to the next layer's attention mixer
  // (run_layer): hc_pend_ld_ its row stride (-1: none), hc_pend_il_ its layer. hc_lfuse_seq_ is false in the chunked
  // prompt loop, where other chunks' layers run between a layer and the next one of the same rows
  int hc_pend_ld_ = -1, hc_pend_il_ = -1;
  bool hc_lfuse_seq_ = true;
  bool hc_lfuse_ok(const Layer& L, int T) const {
    static const bool on = !getenv("ARC_HC_LFUSE") || atoi(getenv("ARC_HC_LFUSE")) != 0;
    return on && hc_lfuse_seq_ && hc_ctake_ok(T) && &L != &layers_.back() && L.il + 1 != hp.ple_layer &&
           (&L + 1)->il == L.il + 1;
  }
  std::string hc_shape_defs(int N) const {
    if (!hc_flat_on()) return std::string();
    return " -DHC_SHAPE -DHC_SE=" + std::to_string(hp.n_embd) + " -DHC_SHC=" + std::to_string(hp.hc_n) +
           " -DHC_SN=" + std::to_string(N) + " -DHC_SKP=" + std::to_string(hc_lr_pad()) +
           " -DHC_SLR=" + std::to_string(hp.hc_lr);
  }
  // ARC_HC_DOWN_WAVE=1 / 0, else the kind's (gemm::GpuDefaults::hc_down_wave): one token's hc_down1
  // without its last work-group a slice, whose 16 rows (Qwen4: 4 inject rows and 12 of padding) go to the other groups
  // (-DHC_TAIL, bit for bit): 2,048 sub-groups instead of 2,176, a B70's 2,048 hardware threads. Needs 16 other groups
  bool hc_tail_ok(int T, int N) const {
    static const int env = getenv("ARC_HC_DOWN_WAVE") ? (atoi(getenv("ARC_HC_DOWN_WAVE")) != 0 ? 1 : 0) : -1;
    return (env >= 0 ? env == 1 : gemm_defaults().hc_down_wave) && T == 1 && hc_flat_on() && N % 16 == 0 && N >= 272;
  }
  // ARC_HC_W8 (1 on, 0 off, -1 the kind's), and whether a chunk's mixer takes its int8 GEMMs (see hc_mix)
  static int hc_w8_env() {
    static const int env = getenv("ARC_HC_W8") ? (atoi(getenv("ARC_HC_W8")) != 0 ? 1 : 0) : -1;
    return env;
  }
  // (gyro-s5: hc_w8_on, engine_load.h: the kind's default or gyro-s4's (Gyro, Qwen4 in fast mode))
  bool hc_w8_ok(const GpuWeight& down, const GpuWeight& up) const {
    return hc_w8_on() && hc_bf16() && down.type == GGML_Q8_0 &&
           (up.type == kHcQ8S || up.type == GGML_Q8_0) && hp.hce() % 256 == 0 && hc_lr_pad() % 256 == 0;
  }
  // ARC_OURS_HC_PROMPT (gyro-s5): a prompt chunk's mixers on gyro-s4's form (hc_mix) rather than upstream's; unset, on
  // Xe2-LPG (the Arc 140V, where it was measured) and for Gyro
  bool ours_hc_prompt() const {
    static const int env = ours_env("ARC_OURS_HC_PROMPT");
    return env >= 0 ? env != 0 : gyro_model() || gemm_kind() == gemm::Kind::Xe2LPG;
  }
  // cmb_ld >= 0: the combine before this mixer (hc_combine(cmb_ld, T)) is still to do; done inside the mixer where it
  // can be (ARC_HC_CFUSE), else first, as hc_combine
  void hc_mix(cl_mem normw, const GpuWeight& down, const GpuWeight& up, int T, int Mp, int act32, int r0, int want = -1,
              int cmb_ld = -1) {
    const int E = hp.n_embd, HC = hp.hc_n, W = hp.hce(), LD = down.N, LR = hp.hc_lr, KP = hc_lr_pad();
    float eps = hp.eps;
    const bool w8 = hc_w8_ok(down, up);
    // (gyro-s5: a prompt chunk on gyro-s4's form (below) takes no combine inside its norm: done first, as there)
    const bool ours_prompt = ours_hc_prompt();
    // (the up projection and the mean in one launch, ARC_HC_UPMIX: zero/gemm/strategies/mixer.h. res: from the streams,
    //  ARC_HC_CNORM, until that form's first-use check says no)
    HcUpmixPlan ux;
    if (w8 && T > 8 && !ours_prompt) {
      ux = plan_hc_upmix(up, KP, Mp);
      ux.res = ux.tm && hc_cnorm_ok(T) && r0 == 0 && hc_upmix_state_[hc_upmix_key(up, ux, true)] >= 0;
    }
    const bool take = hc_cfuse_ok(T) || (!ours_prompt && hc_cnorm_ok(T) && (ux.res || hc_cnorm_env() == 1));
    if (cmb_ld >= 0 && !(take && r0 == 0)) {
      hc_combine(cmb_ld, T, want);
      cmb_ld = -1;
    }
    const bool cmb = cmb_ld >= 0;
    const bool rinv_pre = !cmb && want >= 0 && hc_rinv_tag_ == want && hc_rinv_T_ == T && hc_rinv_x_ == x_ && r0 == 0;
    hc_rinv_tag_ = -1;  // (used once at most)
    // single tokens and up to 8 rows (a verification pass: each row computed exactly as a single token, -DHC_RT): two
    // fused kernels with f32 activations (norm + down + inject, then silu + up + gated mean) and the block input's
    // quantization; prompt chunks below: int8 GEMMs
    if (T <= 8 && W <= 10240 && KP <= 1024) {
      if (!hc_rinv_) hc_rinv_ = buf(64 * 4);
      int rr = r0, e = E, hc = HC, n = down.N, lr = LR, kp = KP;
      const std::string rt = T > 1 ? "-DHC_RT=" + std::to_string(T) : std::string();
      const std::string shp = hc_shape_defs(n), cmbd = cmb ? " -DHC_CMB" : "";
      if (cmb && !hc_cw_) hc_cw_ = buf(64 * 4);
      // (ARC_OURS_HC_KPW=1, gyro-s4: gyro-s3's -DHC_KPW=2 (2026-11-24, on by default there): a work-group takes a
      //  stream's two K slices, one norm and one staging for both, each slice's sum as before: bit-identical. Single
      //  tokens, where a stream holds two whole slices (W / 8 a multiple of 256, E twice it). The Arc 140V, Gyro-S,
      //  64 tokens: hc_down1 403-412 -> 363-366 ms then; a 4-row MTP verification pass was 12 % slower with it. On by
      //  default for Gyro (ours_on): v3, 128 tokens, hc_down1 on f32 rows 2,146 -> 1,994 ms)
      static const int kpw_env = ours_env("ARC_OURS_HC_KPW");
      const int kpw = ours_on(kpw_env) && T == 1 && (W / 8) % 256 == 0 && E == 2 * (W / 8) ? 2 : 1;
      // (ARC_HC_DR=n (gyro-s4 2026-12-09): hc_down1's rows a sub-group, -DHC_DR, every row's loads before the reductions;
      //  4 on Xe2-LPG (the Arc 140V: Qwen4, 256 tokens, two profiled rounds: hc_down1 880 / 934 -> 750 / 738 ms, bit for
      //  bit; 2 rows 809), else 1)
      static const int dr_env = getenv("ARC_HC_DR") ? std::clamp(atoi(getenv("ARC_HC_DR")), 1, 8) : 0;
      //  (verification passes keep 1: their 4 rows x HC_RT sums were slower, MTP hc_down1 383 -> 572-654 ms)
      const int dr = dr_env ? dr_env : T == 1 && down.type == GGML_Q8_0 && gemm_kind() == gemm::Kind::Xe2LPG ? 4 : 1;
      //  (the first 1-4 superblocks of each row loaded into registers before the norm, a test: hc_down1 750 -> 775-929
      //   ms, slower the more, as hc_up1's rows so (1,027 -> 1,180); removed)
      // (upstream's ARC_HC_DOWN_WAVE tail, -DHC_TAIL: with a row a sub-group and a slice a work-group only, the form
      //  without gyro-s4's HC_DR / HC_KPW: hc_down1's two forms are separate bodies, ops_flashnext.cl)
      const bool tail = dr == 1 && kpw == 1 && hc_tail_ok(T, n);
      cl_kernel k1 = kernel("ops", rt + hc_weight_defs(down) + (rinv_pre ? " -DHC_RINV" : "") + shp + cmbd +
                                       (tail ? " -DHC_TAIL=" + std::to_string(n - 16) : std::string()) +
                                       (kpw > 1 ? " -DHC_KPW=2" : "") + (dr > 1 ? " -DHC_DR=" + std::to_string(dr) : std::string()),
                            "hc_down1");
      set_args(k1, 0, x_, rr, normw, e, hc, eps, down.raw, n, hc_xn_, hc_rinv_);
      if (cmb) {  // (the combine's operands, after hc_down1's 10 arguments: hc_combine's but its ld, one row)
        int off = hp.hc_lr;
        set_args(k1, 10, hco_, hc_lo_, off, hc_cw_);
      }
      size_t g1[2] = {(size_t)256 * ((n + 16 * dr - 1) / (16 * dr) - (tail ? 1 : 0)), (size_t)(8 / kpw)}, l1[2] = {256, 1};  // (8 K slices: HC_KS)
      // (each launch's bytes for --prof-gen's rate, every array counted once: the weights, the residual rows and the
      //  norm's weights read, the partial sums written / read, the mixed rows and the block input's int8 rows written;
      //  with the combine inside, the block output read too and the streams written by hc_up1)
      const uint64_t res_b = (uint64_t)4 * W * T, nw_b = (uint64_t)4 * W, part_b = (uint64_t)4 * 8 * n * T;
      launch_bytes(raw_bytes(down) + res_b + nw_b + part_b + (cmb ? (uint64_t)4 * E : 0));
      run("hc_down1", k1, 2, g1, l1);
      // (ARC_HC_UPN, 2026-12-07: hc_up1 with every stream's row loaded before the reductions, -DHC_UPN; bit for bit.
      //  Single tokens only: with 8 rows and Q8S its HC x 8 sums spill on mtl / dg2-g10 (60 scratch messages, ocloc
      //  26.24); the verification passes keep the other form, the same sums. On by default since 2026-12-07 with
      //  ARC_HC_RINV (faster on the laptop's Xe-LPG, a B580 and a B390, see hc_combine); =0 off)
      static const bool upn_env = !getenv("ARC_HC_UPN") || atoi(getenv("ARC_HC_UPN")) != 0;
      std::string upn = upn_env && HC <= 8 && T == 1 ? " -DHC_UPN=" + std::to_string(HC) : std::string();
      // (ARC_OURS_HC_UP_UNROLL=1, gyro-s4: gyro-s3's form of the same (2026-11-21, -DHC_N): HC_UPN with the superblock
      //  count known when built (-DHC_NSB, its loop unrolled), at every row count as gyro-s3 had it. The Arc 140V,
      //  Gyro-S, 64 tokens: hc_up1 525-541 -> 492-496 ms against the loop of then, bit-identical. On by default for Gyro
      //  (ours_on): v3, 128 tokens, against upstream's HC_UPN 1,187 -> 1,167 ms, within the noise but not slower)
      static const int ours_un = ours_env("ARC_OURS_HC_UP_UNROLL");
      if (ours_on(ours_un) && HC <= 8) upn = " -DHC_UPN=" + std::to_string(HC) + " -DHC_NSB=" + std::to_string(KP / 256);
      // (hc_up1 with the shape for one row only: built so for 3-8 rows it spilled on the laptop's driver, 1,056-4,224
      //  bytes a thread, F32 and Q8S alike; hc_down1 did not at any row count)
      const std::string uprs = up.raw_rs ? " -DHC_UPRS=" + std::to_string(up.raw_rs) : std::string();  // (packed rows)
      // (ARC_OURS_HC_UPR=1, gyro-s4: gyro-s3's -DHC_UPR=2 (2026-11-24, on by default there): two outputs a sub-group,
      //  half the work-groups and so half the computations of the shared input; bit-identical, ops_flashnext.cl. The Arc
      //  140V, Gyro-S, 64 tokens: hc_up1 425-433 -> 383-402 ms then. On by default for Gyro (ours_on): v3, 128 tokens,
      //  hc_up1 1,187 -> 1,068 ms)
      static const int upr_env = ours_env("ARC_OURS_HC_UPR");
      // (ARC_HC_UPRI (gyro-s4 2026-12-09): two outputs a sub-group with all their rows' loads before the first reduction,
      //  -DHC_UPRI; one token, the shape build, Q8_0 / Q8S rows. VTune: hc_up1 waits on its loads (SBID 41 % of its stall
      //  samples). On by default on Xe2-LPG (the Arc 140V; Qwen4 UD-IQ4_XS, 128 tokens, four A B pairs: hc_up1 556-561 ->
      //  529-534 ms, bit for bit); =0 / =1 for any GPU kind)
      static const int upri_e = ours_env("ARC_HC_UPRI");
      const bool upri = (upri_e >= 0 ? upri_e != 0 : gemm_kind() == gemm::Kind::Xe2LPG) && T == 1 && !shp.empty() && !upn.empty() && (up.type == kHcQ8S || up.type == GGML_Q8_0) && E % 32 == 0;
      // (ARC_HC_UPRN=n: HC_UPRI outputs a sub-group, 4 by default)
      //  (4: two profiled rounds, hc_up1 1,052 / 1,055 -> 1,032 / 1,041 ms per 256 tokens, bit for bit; 8 inconsistent)
      static const int uprn_env = getenv("ARC_HC_UPRN") ? std::clamp(atoi(getenv("ARC_HC_UPRN")), 2, 8) : 4;
      //  (2-4 rows on Xe2-LPG: 2 outputs a sub-group too; Qwen4 --mtp, two profiled rounds: hc_up1 570 / 573 -> 553 / 552 ms)
      const bool upr_rt = upr_env != 0 && T > 1 && T <= 4 && gemm_kind() == gemm::Kind::Xe2LPG;  // (ARC_OURS_HC_UPR=0 off)
      const int upr = upri && E % (16 * uprn_env) == 0 ? uprn_env : (ours_on(upr_env) || upri || upr_rt) && E % 32 == 0 ? 2 : 1;
      //  (a test: the next block's first 1-4 MiB prefetched into the GPU's cache during hc_up1, -DHC_L2PF: hc_up1 +11 us
      //   a call per MiB, the next GEMV hardly faster (gemm_qkvz 1,442 -> 1,422 ms at 4 MiB); removed)
      // (ARC_HC_Q6R (gyro-s4 2026-12-09): Q8S rows whose file's Q6_K rows are on the GPU too (the prompt's copy,
      //  hc_up_p8_: ARC_HC_W8 on) read from those, -DHC_Q6R: 216 bytes a superblock instead of 320, the same scales and
      //  values (d x sc, q - 32), so the same products: bit for bit. KP = LR (no padded values). On by default (the Arc
      //  140V, Qwen4 UD-IQ4_XS, 256 tokens, three profiled pairs: hc_up1 1,060 / 1,036 / 1,029 -> 1,017 / 1,000 / 991
      //  ms, logits bit for bit, the --mtp text the same; a third of the bytes saved, 4 % of the time: latency-bound);
      //  one row only: a verification pass's rows each decoded the row again, MTP hc_up1 545-554 -> 709 ms, and decoded
      //  once for all its rows 546 / 555 -> 549 / 551, level; =0 off)
      static const int q6r_e = ours_env("ARC_HC_Q6R");
      const GpuWeight* up6 = up.type == kHcQ8S && up.p8 >= 0 && up.p8 < (int)hc_up_p8_.size() ? hc_up_p8_[up.p8].get() : nullptr;
      const bool q6r = q6r_e != 0 && T == 1 && up6 && up6->raw && !up6->host && KP == LR && up6->N == up.N && up6->K == up.K;
      // (gyro-s5: upstream's quantization in a launch of its own after hc_up1 (quant_rows below), not -DHC_UPQ inside it)
      cl_kernel k2 = kernel("ops", rt + (q6r ? std::string(" -DHC_Q6R") : hc_weight_defs(up)) + upn + uprs +
                                       (upr > 1 ? " -DHC_UPR=" + std::to_string(upr) : std::string()) + (upri ? " -DHC_UPRI" : "") +
                                       (T == 1 || hc_shape_rt(T) ? shp : std::string()) + cmbd,
                            "hc_up1");
      set_args(k2, 0, x_, rr, normw, hc_rinv_, hc_xn_, n, hc_lo_, lr, kp, e, hc, q6r ? up6->raw : up.raw, hco_);
      if (cmb) set_args(k2, 13, hc_cw_);  // (the streams' combine weights, hc_down1 wrote them)
      size_t g2 = (size_t)256 * ((E + 16 * upr - 1) / (16 * upr)), l2 = 256;
      launch_bytes((q6r ? (uint64_t)up.N * (up.K / 256) * raw_padded_sb_bytes(GGML_Q6_K) : raw_bytes(up)) + part_b + res_b + nw_b +
                   (uint64_t)4 * E * T + (cmb ? res_b : 0));
      run("hc_up1", k2, 1, &g2, &l2);
      rd_bytes += raw_bytes(down) + raw_bytes(up);
      // (a launch of its own: inside hc_up1 the last work-group to finish quantized a superblock, with fences and a
      //  counter, slower on every kind measured: a B60 7 %, a B70 7.2 %, 3 B50s 3.6 %, the laptop 1.7 %; removed
      //  2026-12-13, docs/before-after.md)
      quant_rows(hco_, E, Mp, T, act32);
      return;
    }
    // (gyro-s5: a prompt chunk's mixers in two forms. gyro-s4's (its int8 W8 path: both down passes in one launch, hc_up_one,
    //  the Q6_K prompt copy of hc_up; the Arc 140V, Qwen4 UD-IQ4_XS fast mode, pp4096 ~680 tok/s against upstream's 221
    //  on 2026-12-15's origin/main, docs/qwen4-140v-report.md) on Xe2-LPG and for Gyro; upstream's (the XMX up + mix,
    //  the combine inside the norm, ARC_HC_UPMIX / ARC_HC_CNORM) on every other GPU kind. ARC_OURS_HC_PROMPT=1 / 0
    //  takes gyro-s4's / upstream's anywhere)
    if (ours_prompt) {
      // (ARC_HC_W8=1, 2026-12-08, opt-in: where the mixers take f32 (Qwen4's both modes, hc_bf16()) and their rows are
      //  exact int8 (ARC_HC_Q8EXACT's Q8_0 down / Q8S or Q8_0 up), both projections as int8 GEMMs with two passes: the
      //  rows' int8 values, then their rounding residual quantized again, added; per-256 activation scales (the model's
      //  other GEMMs may take per 32). A two-pass model (q2mm_, Qwen4's) stores the residual with the values (Q2_AQ) and
      //  its GEMMs take both passes; otherwise the residual is quantized and run as a second, accumulating pass.
      //  KL against f32, Qwen4 UD-IQ4_XS, 480 tokens: precise 0.0038 prose / 0.0017 code (f32 mixers 0.0023 / 0.0012; a
      //  4-pass emulation, the rounding's floor, 0.0039 / 0.0013); one pass, emulated, 0.017 / 0.020: too coarse)
      // (gyro-s4: unset, on for Gyro (ours_on), where it takes the exact rows (ARC_OURS_HC_REQ8=0): Gyro-S v3, a 2,513-token
      //  prompt 242-258 -> 270-315 tok/s, KL prompt 0.0081 -> 0.0081; =0 / =1 for any model as upstream's)
      static const int w8_e = ours_env("ARC_HC_W8");
      const bool w8_env = hc_w8_on();
      // (gyro-s4, 2026-12-08: Q8S down rows too, Gyro's Q6_K hc_down (load_hc_down), through hc_gemm_q8s as the up rows)
      // (exact rows only, hc_exact_rows: not ARC_OURS_HC_REQ8's requantized Q8_0 rows, which keep the int8 mode below)
      const bool w8 = w8_env && hc_bf16() && hc_exact_rows(true) && (down.type == GGML_Q8_0 || down.type == kHcQ8S) &&
                      (up.type == kHcQ8S || up.type == GGML_Q8_0) &&
                      (HC * E) % 256 == 0 && KP % 256 == 0;
      if (w8_e == 1 && !w8) {
        static bool why_logged = false;
        if (!why_logged) {
          why_logged = true;
          zlog::eprintf("ARC_HC_W8: not taken (f32 rows' mode %d, down type %d, up type %u, HC x E %d, K of up %d)\n",
                        (int)hc_bf16(), (int)down.type, (unsigned)up.type, HC * E, KP);
        }
      }
      const int a32m = w8 ? 0 : act32;  // (the mixers' activation scales: per 256 with ARC_HC_W8)
      // (ARC_HC_F32=1: the prompt chunk's mixers with f32 activations as single tokens have them, hc_gemm_f32; Flash Next
      //  is sensitive there: the f32 reference with int8 mixer inputs drifts by KL 0.06 on its own)
      // (1: both projections, 2: the down projection only, 3: the up projection only)
      // (4, the default since 20 Oct: the up projection's input as two int8 passes, the values then their rounding
      //  residual, accumulated: KL 0.0647 -> 0.0483 against the f32 reference, prompts 5-7 % slower; 0: one int8 pass)
      // (BF16 / F32 mixer rows: always the f32 GEMMs, mode 1; a quantized file's rows, Q8_0 (load_hc_down), the mode here)
      // (the environment's mode read once; the rows' kind, which precise mode (a loaded AR4 model turns it on) sets, looked
      //  at every time)
      static const int env_mode = [] {
        const int m = getenv("ARC_HC_F32") ? atoi(getenv("ARC_HC_F32")) : 4;
        if (m < 0 || m > 4) zlog::eprintf("ARC_HC_F32=%d: not 0..4, the int8 mixers\n", m);
        return m < 0 || m > 4 ? 0 : m;
      }();
      // (upstream: hc_bf16() ? 1 : the mode. gyro-s4: rows ARC_OURS_HC_REQ8 requantized to Q8_0 take the int8 mode, as in
      //  gyro-s3; exact rows (BF16, F32, Q8S, a file's Q8_0) the f32 GEMMs, which read every form. The rebase had keyed it
      //  on the rows' type alone, which sent Qwen4's exact Q8_0 down / Q8S up rows to the int8 GEMMs)
      const bool req8_rows = hc_bf16() && !hc_exact_rows(true);
      const int f32_mode = (hc_bf16() && !req8_rows) || hc_f32_rows(down) || hc_f32_rows(up) ? 1 : env_mode;
      static bool hc_logged = false;
      if (!hc_logged && !w8) {  // (ARC_HC_W8 taken: its own line below)
        hc_logged = true;
        static const char* names[] = {"int8", "f32 down + up", "f32 down", "f32 up", "two-pass int8 up"};
        zlog::eprintf("HC mixers of prompt chunks: %s (ARC_HC_F32=%d)\n", f32_mode >= 0 && f32_mode <= 4 ? names[f32_mode] : "int8", f32_mode);
      }
      const bool f32_down = f32_mode == 1 || f32_mode == 2, f32_up = f32_mode == 1 || f32_mode == 3;
      // (the f32 strategy, zero/gemm/strategies/f32.h: hc_gemm_f32's tiles at any rows)
      // (-DHC_NQ1: every stream's sum of squares in one pass, bit-identical, ops_flashnext.cl; ARC_HC_NQ1=0: stream by stream)
      static const bool nq1 = !getenv("ARC_HC_NQ1") || atoi(getenv("ARC_HC_NQ1")) != 0;
      // (-DHC_NV: the second pass's values with vector loads and stores, bit-identical; ARC_HC_NV=0: value by value)
      static const bool nv = !getenv("ARC_HC_NV") || atoi(getenv("ARC_HC_NV")) != 0;
      // (-DHC_NOXN / -DHC_FROMX: where only hc_gate_mean_quant reads the normed streams (not the f32 down projection),
      //  hc_norm_quant writes each row's 1 / rms per stream (into hc_xn_'s first M x HC floats) instead of the M x HC x E
      //  normed floats, and hc_gate_mean_quant forms them again from the residual, x * r * w as hc_norm_quant does: the
      //  same values, 84 MB a 2,048-row block not written. ARC_HC_NOXN=0: written and read back)
      static const bool noxn_env = !getenv("ARC_HC_NOXN") || atoi(getenv("ARC_HC_NOXN")) != 0;
      // (ARC_HC_W8 with Q8_0 down rows (Qwen4's): both passes' inputs from hc_norm_quant -DHC_NRES and one gemm.cl -DKREP
      //  launch (gemm_krep), as hc_up_one; gyro-s4 2026-12-09. ARC_W8_DKREP=0: the two passes as before)
      static const bool dkrep_env = !getenv("ARC_W8_DKREP") || atoi(getenv("ARC_W8_DKREP")) != 0;
      // (ARC_W8_DOWN1 (gyro-s4 2026-12-09): ARC_HC_W8's down projection in one int8 pass, as the int8 modes run it; unset:
      //  on in fast mode (Qwen4, UD-IQ4_XS, the Arc 140V: pp4096 624-632 -> 646-658 tok/s, KL prompt code 0.0299 -> 0.0298,
      //  prose 0.0231 -> 0.0257; the f32 mixers' 0.030 / 0.026), off in precise mode; =0 / =1)
      static const int down1_e = ours_env("ARC_W8_DOWN1");
      const bool down1 = (down1_e >= 0 ? down1_e != 0 : !fn_precise()) && w8 && !q2mm_ && nv;
      const bool dkrep = !down1 && dkrep_env && w8 && !q2mm_ && down.type == GGML_Q8_0 && nv && krep_ok(down, Mp, HC * E);
      // (with ARC_HC_W8, f32_down (the f32 mode's, 1 for exact rows) does not apply: W8's own down decides; before
      //  2026-12-09 it kept the normed f32 rows written for nothing: Qwen4's 4K prompt hc_norm 395 ms, 150 without them)
      const bool noxn = noxn_env && nv && (w8 ? dkrep || down1 : !f32_down);  // (ARC_HC_W8's two launches read them)
      // (ARC_W8_A32=1, a test (gyro-s4 2026-12-09): the one-pass down's input with the model's activation scales (per 32),
      //  as the int8 modes quantize it, not per 256)
      static const bool w8a32_env = getenv("ARC_W8_A32") && atoi(getenv("ARC_W8_A32")) != 0;
      const bool w8a32 = w8a32_env && down1 && down.type == GGML_Q8_0;
      {
        cl_kernel k = kernel("ops", (nq1 && HC <= 8 ? " -DHC_NQ1=" + std::to_string(HC) : std::string()) + (nv ? " -DHC_NV" : "") +
                                        (noxn ? " -DHC_NOXN" : "") + (dkrep ? " -DHC_NRES" : ""),
                             "hc_norm_quant");
        int rr = r0, e = E, hc = HC, mm = Mp, tt = T, a32 = w8a32 ? act32 : a32m;
        set_args(k, 0, x_, rr, normw, e, hc, mm, tt, eps, hc_xn_, aq_, asc_, absum_, a32);
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("hc_norm", k, 2, gws, lws);
      }
      auto gemm_f32 = [&](cl_mem in, int ld_in, int K, int lo_in, const GpuWeight& w, int N, cl_mem C, int ldc) {
        gemm::F32In a;
        a.in = in, a.ld_in = ld_in, a.K = K, a.lo_in = lo_in, a.w = w.raw, a.wtype = (int)w.type, a.N = N, a.C = C;
        a.w_rs = w.raw_rs;
        a.ldc = ldc, a.T = T, a.Mp = Mp, a.tiles_from = 0;
        linear_f32("hc_gemm_f32", a);
      };
      if (w8) {
        static bool w8_logged = false;
        if (!w8_logged) {
          w8_logged = true;
          zlog::eprintf("HC mixers of prompt chunks: int8, two passes, per-256 scales (ARC_HC_W8=1)\n");
        }
        const int K1 = HC * E, npass = q2mm_ ? 1 : 2;  // (a two-pass model: each call takes both)
        if (dkrep) gemm_krep("hc_down", down, Mp, hc_lo_, LD, K1);
        for (int pass = 0; pass < (dkrep ? 0 : down1 ? 1 : npass); ++pass) {
          if (pass) {  // (the residual of hc_norm_quant's rows, quantized the same way)
            cl_kernel k = kernel("ops", "", "hc_xn_quant_res");
            int kk = K1, mm = Mp, tt = T, a32 = 0;
            set_args(k, 0, hc_xn_, kk, mm, tt, aq_, asc_, absum_, a32);
            size_t gws[2] = {(size_t)16 * K1 / 256, (size_t)Mp}, lws[2] = {16, 1};
            run("hc_norm", k, 2, gws, lws);
          }
          if (down.type == GGML_Q8_0) {
            linear("hc_down", down, Mp, hc_lo_, LD, 0, pass, w8a32 && act32 != 0);
          } else {  // (Q8S rows: hc_gemm_q8s, as the up projection's below)
            // (32 rows a work-group: the rows read half as often as at 16; Gyro-S v3, 2,513-token prompt, --prof: hc_down
            //  963-1,020 -> 896-929 ms; 128 work-items a group for its 336 columns: not faster)
            const int qr = 32, ql = 256;
            cl_kernel kq = kernel("ops", "-DHCF_ROWS=" + std::to_string(qr), "hc_gemm_q8s");
            int kk = K1, nn = LD, lc = LD, mm2 = Mp, ac = pass;
            set_args(kq, 0, aq_, asc_, kk, down.raw, nn, hc_lo_, lc, mm2, ac);
            size_t g2[2] = {(size_t)ql * ((LD + ql - 1) / ql), (size_t)(Mp + qr - 1) / qr}, l2[2] = {(size_t)ql, 1};
            run("hc_down", kq, 2, g2, l2);
          }
        }
        // (gyro-s4: Q8_0 up rows' two passes in one launch, hc_up_one (gemm.cl -DKREP), as the int8 mode 4 does: the same
        //  sums as the two launches below, bit for bit (Gyro-S v3: hc_up 753-797 -> 424-462 ms a 2,513-token prompt).
        //  ARC_W8_UP1=0: the two launches)
        static const bool w8_up1 = !getenv("ARC_W8_UP1") || atoi(getenv("ARC_W8_UP1")) != 0;
        // (Q8S up rows with their file's Q6_K rows kept for prompts (GpuWeight::p8, engine_load.h): those, on the same
        //  int8 GEMMs as Q8_0 rows; Qwen4, pp4096: hc_up 889 -> TBD ms)
        const GpuWeight* upw = up.type == GGML_Q8_0 ? &up : up.p8 >= 0 ? hc_up_p8_[up.p8].get() : nullptr;
        const bool up1 = w8_up1 && npass == 2 && upw && hc_up_one(*upw, Mp, LR, LD, KP, HC, W, 0);
        for (int pass = 0; pass < (up1 ? 0 : npass); ++pass) {
          cl_kernel k = kernel("ops", "", pass ? "hc_lo_quant_res" : "hc_lo_quant");
          int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = 0;
          set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
          size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
          run("hc_lo", k, 2, gws, lws);
          if (upw) {
            linear("hc_up", *upw, Mp, hc_gate_, W, 0, pass, false);
          } else {
            cl_kernel kq = kernel("ops", "-DHCF_ROWS=16", "hc_gemm_q8s");
            int kk = KP, nn = W, lc = W, mm2 = Mp, ac = pass;
            set_args(kq, 0, aq_, asc_, kk, up.raw, nn, hc_gate_, lc, mm2, ac);
            size_t g2[2] = {(size_t)256 * ((W + 255) / 256), (size_t)(Mp + 15) / 16}, l2[2] = {256, 1};
            run("hc_up", kq, 2, g2, l2);
          }
        }
      } else if (f32_down) {
        gemm_f32(hc_xn_, HC * E, HC * E, 0, down, LD, hc_lo_, LD);
      } else
        linear("hc_down", down, Mp, hc_lo_, LD, 0, 0, act32);
      if (w8) {
        // (both projections done above)
      } else if (f32_up) {
        gemm_f32(hc_lo_, LD, KP, 1, up, W, hc_gate_, W);
      } else if (f32_mode == 4 && !q2mm_ && hc_up_one(up, Mp, LR, LD, KP, HC, W, act32)) {
        // (both int8 passes in one launch)
      } else {
        {
          cl_kernel k = kernel("ops", "", "hc_lo_quant");
          int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = act32;
          set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
          size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
          run("hc_lo", k, 2, gws, lws);
        }
        linear("hc_up", up, Mp, hc_gate_, W, 0, 0, act32);
        if (f32_mode == 4 && !q2mm_) {  // (two-pass matmuls: hc_lo_quant stored the residual already)
          cl_kernel k = kernel("ops", "", "hc_lo_quant_res");
          int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = act32;
          set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
          size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
          run("hc_lo", k, 2, gws, lws);
          linear("hc_up", up, Mp, hc_gate_, W, 0, 1, act32);
        }
      }
      {
        cl_kernel k = kernel("ops", noxn ? " -DHC_FROMX" : "", "hc_gate_mean_quant");
        int e = E, hc = HC, mm = Mp, tt = T, a32 = act32;
        set_args(k, 0, hc_xn_, hc_gate_, e, hc, mm, tt, hco_, aq_, asc_, absum_, a32);
        if (noxn) {
          int rr = r0;
          set_args(k, 11, x_, rr, normw);
        }
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("hc_mix", k, 2, gws, lws);
      }
    } else {
      // (ARC_HC_W8=1, 2026-12-08, opt-in: where the mixers take f32 (Qwen4's both modes, hc_bf16()) and their rows are
      //  exact int8 (ARC_HC_Q8EXACT's Q8_0 down / Q8S or Q8_0 up), both projections as int8 GEMMs with two passes: the
      //  rows' int8 values, then their rounding residual quantized again, added; per-256 activation scales (the model's
      //  other GEMMs may take per 32). A two-pass model (q2mm_, Qwen4's) stores the residual with the values (Q2_AQ) and
      //  its GEMMs take both passes; otherwise the residual is quantized and run as a second, accumulating pass.
      //  KL against f32, Qwen4 UD-IQ4_XS, 480 tokens: precise 0.0038 prose / 0.0017 code (f32 mixers 0.0023 / 0.0012; a
      //  4-pass emulation, the rounding's floor, 0.0039 / 0.0013); one pass, emulated, 0.017 / 0.020: too coarse)
      //  ARC_HC_W8=0 / 1, else the kind's default: gemm::KindEntry::hc_w8, on the B-series and Xe3-LPG since 2026-12-08;
      //  the line below only where the switch asks for it)
      if (hc_w8_env() == 1 && !w8) {
        static bool why_logged = false;
        if (!why_logged) {
          why_logged = true;
          zlog::eprintf("ARC_HC_W8: not taken (f32 rows' mode %d, down type %d, up type %u, HC x E %d, K of up %d)\n",
                        (int)hc_bf16(), (int)down.type, (unsigned)up.type, HC * E, KP);
        }
      }
      const int a32m = w8 ? 0 : act32;  // (the mixers' activation scales: per 256 with ARC_HC_W8)
      int* ux_state = nullptr;
      cl_kernel kx = nullptr;
      if (w8) {
        ux_state = &hc_upmix_state_[hc_upmix_key(up, ux, ux.res)];
        kx = ux.tm && *ux_state >= 0 ? hc_upmix_kernel(up, ux) : nullptr;
        if (ux.tm && !kx) *ux_state = -1;
      }
      std::optional<zrt::LaunchReal> real_;  // (the first use's check, for real under runz --spill-dry: zero/clrt.h)
      if (kx && !*ux_state) real_.emplace();
      const bool xres = kx && ux.res, nres = xres && !q2mm_;  // (nres: the residual's rows made by the norm too)
      // (hc_gate_'s parts: the residual's rows, scales and sums, then the 1 / rms)
      const size_t gm = hc_cap(), gq = gm * W, gs = gq + gm * (W / 256) * 4, gr = gs + gm * (W / 16) * 2;
      if (Mp > hc_cap()) throw std::logic_error("hc_mix: more rows than its buffers hold");
      {
        const bool noxn = xres && *ux_state > 0;
        const std::string defs = std::string(cmb ? " -DHN_ADD" : "") + (xres ? " -DHN_RINV" : "") +
                                 (noxn ? " -DHN_NOXN" : "") + (nres ? " -DHN_RES" : "");
        cl_kernel k = kernel("ops", defs, "hc_norm_quant");
        int rr = r0, e = E, hc = HC, mm = Mp, tt = T, a32 = a32m, off = LR, a = 13;
        set_args(k, 0, x_, rr, normw, e, hc, mm, tt, eps, hc_xn_, aq_, asc_, absum_, a32);
        if (cmb) set_args(k, a, hco_, hc_lo_, cmb_ld, off), a += 4;
        if (xres) set_args(k, a, from(hc_gate_, gr)), a += 1;
        if (nres) set_args(k, a, hc_gate_, from(hc_gate_, gq), from(hc_gate_, gs));
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run(cmb ? "hc_cnorm" : "hc_norm", k, 2, gws, lws);
      }
      // (ARC_HC_F32=1: the prompt chunk's mixers with f32 activations as single tokens have them, hc_gemm_f32; Flash Next
      //  is sensitive there: the f32 reference with int8 mixer inputs drifts by KL 0.06 on its own)
      // (1: both projections, 2: the down projection only, 3: the up projection only)
      // (4, the default since 20 Oct: the up projection's input as two int8 passes, the values then their rounding
      //  residual, accumulated: KL 0.0647 -> 0.0483 against the f32 reference, prompts 5-7 % slower; 0: one int8 pass)
      // (BF16 mixer rows: always the f32 GEMMs, mode 1)
      // (the environment's mode read once; precise mode, a variant's option, asked every time)
      static const int env_mode = [] {
        const int m = getenv("ARC_HC_F32") ? atoi(getenv("ARC_HC_F32")) : 4;
        if (m < 0 || m > 4) zlog::eprintf("ARC_HC_F32=%d: not 0..4, the int8 mixers\n", m);
        return m < 0 || m > 4 ? 0 : m;
      }();
      const int f32_mode = hc_bf16() ? 1 : env_mode;
      static bool hc_logged = false;
      if (!hc_logged && !w8) {  // (ARC_HC_W8 taken: its own line below)
        hc_logged = true;
        static const char* names[] = {"int8", "f32 down + up", "f32 down", "f32 up", "two-pass int8 up"};
        zlog::eprintf("HC mixers of prompt chunks: %s (ARC_HC_F32=%d)\n", f32_mode >= 0 && f32_mode <= 4 ? names[f32_mode] : "int8", f32_mode);
      }
      const bool f32_down = f32_mode == 1 || f32_mode == 2, f32_up = f32_mode == 1 || f32_mode == 3;
      // (the f32 strategy, zero/gemm/strategies/f32.h: hc_gemm_f32's tiles at any rows)
      auto gemm_f32 = [&](cl_mem in, int ld_in, int K, int lo_in, const GpuWeight& w, int N, cl_mem C, int ldc) {
        gemm::F32In a;
        a.in = in, a.ld_in = ld_in, a.K = K, a.lo_in = lo_in, a.w = w.raw, a.wtype = (int)w.type, a.N = N, a.C = C;
        a.ldc = ldc, a.T = T, a.Mp = Mp, a.tiles_from = 0;
        linear_f32("hc_gemm_f32", a);
      };
      // (hco_ = the mean over the streams of xn * sigmoid(gate), and its int8 rows; fused: hco_ holds it, the rows only)
      auto gate_mean = [&](bool fused) {
        cl_kernel k = kernel("ops", chunk_grf(T) + (fused ? "-DHC_MEAN" : ""), "hc_gate_mean_quant");
        int e = E, hc = HC, mm = Mp, tt = T, a32 = act32;
        set_args(k, 0, hc_xn_, hc_gate_, e, hc, mm, tt, hco_, aq_, asc_, absum_, a32);
        size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
        run("hc_mix", k, 2, gws, lws);
      };
      if (w8) {
        static bool w8_logged = false;
        if (!w8_logged) {
          w8_logged = true;
          zlog::eprintf("HC mixers of prompt chunks: int8, two passes, per-256 scales (ARC_HC_W8=1)\n");
        }
        const int K1 = HC * E, npass = q2mm_ ? 1 : 2;  // (a two-pass model: each call takes both)
        for (int pass = 0; pass < npass; ++pass) {
          struct Rows {  // (the norm made the residual's rows: this pass reads them)
            Engine& e;
            cl_mem a, s, b;
            ~Rows() { e.aq_ = a, e.asc_ = s, e.absum_ = b; }
          } rows{*this, aq_, asc_, absum_};
          if (pass && nres) {
            aq_ = hc_gate_, asc_ = from(hc_gate_, gq), absum_ = from(hc_gate_, gs);
          } else if (pass) {  // (the residual of hc_norm_quant's rows, quantized the same way)
            cl_kernel k = kernel("ops", "", "hc_xn_quant_res");
            int kk = K1, mm = Mp, tt = T, a32 = 0;
            set_args(k, 0, hc_xn_, kk, mm, tt, aq_, asc_, absum_, a32);
            size_t gws[2] = {(size_t)16 * K1 / 256, (size_t)Mp}, lws[2] = {16, 1};
            run("hc_norm", k, 2, gws, lws);
          }
          linear("hc_down", down, Mp, hc_lo_, LD, 0, pass, false);
        }
        // (one pass of the up projection's int8 rows: the values, or with pass 1 their rounding residual)
        auto lo_quant = [&](int pass, cl_mem aq, cl_mem asc, cl_mem absum) {
          cl_kernel k = kernel("ops", "", pass ? "hc_lo_quant_res" : "hc_lo_quant");
          int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = 0;
          set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq, asc, absum, a32);
          size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
          run("hc_lo", k, 2, gws, lws);
        };
        auto up_mean = [&] {  // (the separate launches: each pass's up GEMM, then the gated mean)
          for (int pass = 0; pass < npass; ++pass) {
            lo_quant(pass, aq_, asc_, absum_);
            if (up.type == GGML_Q8_0) {
              linear("hc_up", up, Mp, hc_gate_, W, 0, pass, false);
            } else {
              cl_kernel kq = kernel("ops", "-DHCF_ROWS=16", "hc_gemm_q8s");
              int kk = KP, nn = W, lc = W, mm2 = Mp, ac = pass;
              set_args(kq, 0, aq_, asc_, kk, up.raw, nn, hc_gate_, lc, mm2, ac);
              size_t g2[2] = {(size_t)256 * ((W + 255) / 256), (size_t)(Mp + 15) / 16}, l2[2] = {256, 1};
              run("hc_up", kq, 2, g2, l2);
            }
          }
          gate_mean(false);
        };
        if (!kx) return up_mean();
        // (hc_upmix takes the two passes' rows at once: where the model has no two-pass layout, the residual's go behind
        //  the values', KP bytes a token in buffers of K = HC x E)
        const size_t M = max_chunk;
        const cl_mem a1 = from(aq_, q2mm_ ? q2_aq_ : M * KP), s1 = from(asc_, q2mm_ ? q2_sc_ : M * 4);
        lo_quant(0, aq_, asc_, absum_);
        if (!q2mm_) lo_quant(1, a1, s1, from(absum_, M * 32));
        hc_upmix(kx, up, ux, Mp, aq_, asc_, a1, s1, normw, xres ? from(hc_gate_, gr) : nullptr);
        gate_mean(true);
        if (!*ux_state) hc_upmix_first_use(hc_upmix_key(up, ux, ux.res), Mp, act32, up_mean);
        return;
      } else if (f32_down) {
        gemm_f32(hc_xn_, HC * E, HC * E, 0, down, LD, hc_lo_, LD);
      } else
        linear("hc_down", down, Mp, hc_lo_, LD, 0, 0, act32);
      if (f32_up) {
        gemm_f32(hc_lo_, LD, KP, 1, up, W, hc_gate_, W);
      } else {
        {
          cl_kernel k = kernel("ops", "", "hc_lo_quant");
          int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = act32;
          set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
          size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
          run("hc_lo", k, 2, gws, lws);
        }
        linear("hc_up", up, Mp, hc_gate_, W, 0, 0, act32);
        if (f32_mode == 4 && !q2mm_) {  // (two-pass matmuls: hc_lo_quant stored the residual already)
          cl_kernel k = kernel("ops", "", "hc_lo_quant_res");
          int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = act32;
          set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
          size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
          run("hc_lo", k, 2, gws, lws);
          linear("hc_up", up, Mp, hc_gate_, W, 0, 1, act32);
        }
      }
      gate_mean(false);
    }
  }
  // A prompt chunk's hc_up with its two int8 passes (ARC_HC_F32=4) in one GEMM launch: hc_lo_quant2 writes rows of
  // 2 * KP, the values then their rounding residual, and gemm.cl -DKREP runs the second half against the same weight
  // superblocks, keeping the two sums apart until the end, where it adds them as the second pass's accumulate did:
  // the same bits, and hc_gate_ (Mp x W floats, 84 MB at 2,048 rows) written once instead of written, read and written
  // again. Only on the plain gemm.cl path (not H8, the 140T preset, x16 or 8-lane GPUs). ARC_HC_UP1L=0: two passes.
  bool hc_up_one(const GpuWeight& up, int Mp, int LR, int LD, int KP, int HC, int W, int act32) {
    static const bool on = !getenv("ARC_HC_UP1L") || atoi(getenv("ARC_HC_UP1L")) != 0;
    const int T = cur_T_, tm = gemm_tm();
    if (!on || T <= 8 || cl_.sg8 || p140_ || x16_ || p140_take(up, Mp) || h8_takes(up, Mp) || KP % 256 ||
        up.K != KP || Mp % tm || up.N % 16 || W % 4 || 2 * KP > aq_max_k())
      return false;
    {
      cl_kernel k = kernel("ops", "", "hc_lo_quant2");
      int lr = LR, ld = LD, kp = KP, hc = HC, mm = Mp, tt = T, a32 = act32;
      set_args(k, 0, hc_lo_, lr, ld, kp, hc, mm, tt, aq_, asc_, absum_, a32);
      size_t gws[2] = {(size_t)16 * KP / 256, (size_t)Mp}, lws[2] = {16, 1};
      run("hc_lo", k, 2, gws, lws);
    }
    gemm_krep("hc_up", up, Mp, hc_gate_, W, KP, act32);
    return true;
  }
  // (gyro-s4, 2026-12-09: hc_up_one's tests and GEMM as functions of their own, for ARC_HC_W8's down projection too)
  // Whether gemm.cl -DKREP can take weight w's two passes over rows of 2 Kw: the plain gemm.cl path only
  bool krep_ok(const GpuWeight& w, int Mp, int Kw) {
    const int tm = gemm_tm();
    return !cl_.sg8 && !p140_ && !x16_ && !p140_take(w, Mp) && !h8_takes(w, Mp) && Kw % 256 == 0 && w.K == Kw &&
           Mp % tm == 0 && w.N % 16 == 0 && 2 * Kw <= aq_cap_k();
  }
  // C [Mp][ldc] = both passes of aq_'s rows of 2 Kw (values, then their rounding residual) against w: one launch
  void gemm_krep(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int Kw, int act32 = 0) {
    const int tm = gemm_tm();
    cl_mem wq = w.wq, wh = w.wh;
    w8_stage(w, wq, wh);
    const int cg = tile_cg_for(w.N), nsb = Kw / 256;
    cl_kernel k = gemm_kernel(w.gemm_qtype, act32 != 0, -1, cg, 0, -1, " -DKREP=" + std::to_string(nsb));
    static const int rg_env = getenv("ARC_GEMM_RG") ? std::max(1, atoi(getenv("ARC_GEMM_RG"))) : 4;
    static const int wgy_max = getenv("ARC_GEMM_WGY") ? atoi(getenv("ARC_GEMM_WGY")) : 8;
    int wgy = 1;
    while (wgy < wgy_max && (Mp / tm) % (wgy * 2) == 0) wgy *= 2;
    int M = Mp, N = w.N, K = 2 * Kw, ldc_ = ldc, c_off = 0, ac = 0, rgroup = rg_env, s0 = 0, s1 = 2 * nsb;
    size_t gws[2] = {(size_t)N * (Mp / tm / wgy), (size_t)wgy}, lws[2] = {16 * (size_t)cg, (size_t)wgy};
    set_args(k, 0, wq, wh, aq_, asc_, absum_, C, M, N, K, ldc_, c_off, ac, rgroup, s0, s1);
    run(name, k, 2, gws, lws);
  }
  // x_ streams += 2 sigmoid(inject / hc_n) * block output (hco_), inject = columns hc_lr.. of hc_lo_ (row stride ld)
  // tag: 2 il + block, for the mixer after it (ARC_HC_RINV); -1 none
  void hc_combine(int ld, int T, int tag = -1) {
    int l = ld, off = hp.hc_lr, e = hp.n_embd, hc = hp.hc_n;
    // (ARC_HC_RINV, 2026-12-07: up to 8 rows, the next mixer's streams' 1 / rms computed here, hc_combine_rms, as
    //  hc_down1's prologue computes them: bit for bit; the next hc_mix that names this tag uses them, -DHC_RINV.
    //  On by default since 2026-12-07, measured with ARC_HC_UPN and a third form since removed: the same tokens,
    //  faster on three kinds: the laptop's Xe-LPG +3.6 % tok/s (Qwen4 precise, off / on / on / off); a B580 the mixer kernels' time
    //  -23 % (#123); a B390 with slow RAM 14.7 -> 20.3 tok/s (#126). =0 turns each off)
    static const bool rinv_env = !getenv("ARC_HC_RINV") || atoi(getenv("ARC_HC_RINV")) != 0;
    hc_rinv_tag_ = -1;
    if (rinv_env && tag >= 0 && T <= 8 && hc * T <= 64 && hp.hce() <= 10240 && hc_lr_pad() <= 1024) {
      if (!hc_rinv_) hc_rinv_ = buf(64 * 4);
      cl_kernel k = kernel("ops", "", "hc_combine_rms");
      float eps = hp.eps;
      set_args(k, 0, x_, hco_, hc_lo_, l, off, e, hc, eps, hc_rinv_);
      size_t gws[3] = {256, (size_t)hc, (size_t)T}, lws[3] = {256, 1, 1};
      launch_bytes((uint64_t)4 * hp.hce() * T * 2 + (uint64_t)4 * e * T);
      run("hc_combine_rms", k, 3, gws, lws);
      hc_rinv_tag_ = tag;
      hc_rinv_T_ = T;
      hc_rinv_x_ = x_;
      return;
    }
    // (ARC_HC_COMB4 (gyro-s4 2026-12-09): 4 values a work-item, hc_combine4; =0: one value a work-item as before)
    static const bool comb4 = !getenv("ARC_HC_COMB4") || atoi(getenv("ARC_HC_COMB4")) != 0;
    const bool c4 = comb4 && e % 4 == 0;
    cl_kernel k = kernel("ops", "", c4 ? "hc_combine4" : "hc_combine");
    set_args(k, 0, x_, hco_, hc_lo_, l, off, e, hc);
    size_t gws[2] = {(size_t)hp.hce() / (c4 ? 4 : 1), (size_t)T};
    run("hc_combine", k, 2, gws, nullptr);
  }
  // the token ids before the current position, from the PLE layer's state (restored with snapshots / sessions)
  void ple_sync() {
    if (!has_ple()) return;
    int32_t v[2] = {0, 0};
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, layers_[ple_local()].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                 nullptr));
    ple_prev_[0] = v[0] - 1;  // (stored + 1: a reset state of zeros reads as "no token")
    ple_prev_[1] = v[1] - 1;
    ple_known_ = true;
  }
  // forward()'s refresh of the token ids before pos: the read only when the host's pair may be stale (ple_known_).
  // ARC_PLE_CHECK=1 (a test): the read every time, compared with the host's pair; a difference ends the run
  void ple_refresh() {
    if (!has_ple()) return;
    static const bool check = getenv("ARC_PLE_CHECK") && atoi(getenv("ARC_PLE_CHECK")) != 0;
    if (!ple_known_) return ple_sync();
    if (!check) return;
    const int was[2] = {ple_prev_[0], ple_prev_[1]};
    ple_sync();
    if (was[0] != ple_prev_[0] || was[1] != ple_prev_[1]) {
      LOG_ERR("ARC_PLE_CHECK: the host's PLE token ids (%d, %d) differ from the GPU's (%d, %d) at position %d\n", was[0],
              was[1], ple_prev_[0], ple_prev_[1], pos);
      std::exit(9);
    }
  }
  void ple_embed_tokens(const int* tokens, int T, const float* const* med = nullptr) {
    if (!has_ple()) return;
    if (!med) med = media_rows(tokens, T);
    if (med) {  // (an image's rows: <|image_pad|> in the n-gram hash, as forward_embd)
      std::vector<int> ids(tokens, tokens + T);
      for (int t = 0; t < T; ++t)
        if (med[t]) ids[t] = hp.ple_img >= 0 ? hp.ple_img : (int)hp.ple_eos;
      ple_embed(ids.data(), T);
    } else {
      ple_embed(tokens, T);
    }
  }
  // n-gram rows of the chunk's tokens (host hash, rows read from the table in the GGUF) into ple_emb_; advances the
  // token history (host and the PLE layer's state). llama.cpp qwen4exp: predecessors that are missing (sequence
  // start) or an EOS cut the window; everything at or before the cut reads as EOS. An image's rows (forward_embd)
  // are <|image_pad|> here, ple.image_token_id, as the model's own input ids have them.
  void ple_embed(const int* tokens, int T) {
    if (!has_ple()) return;
    const int pl = ple_local();
    const auto h0 = hclk::now();
    struct Acc { double& t; hclk::time_point a; ~Acc() { t += hms(a); } } acc{hst_ple_ms_, h0};
    if (!batch_.empty()) {  // a batched pass: each sequence's rows after its slot's token ids, into its slot's state
      for (const BatchSeq& q : batch_) {
        SlotHost& h = slot_host_[q.slot];
        ple_rows(tokens + q.row, q.n, h.ple_prev[0], h.ple_prev[1], q.row);
      }
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ple_emb_, CL_TRUE, 0, (size_t)T * hp.n_embd * 4, ple_host_.data(), 0,
                                    nullptr, nullptr));
      for (const BatchSeq& q : batch_) {
        SlotHost& h = slot_host_[q.slot];
        const int* tk = tokens + q.row;
        h.ple_prev[1] = q.n >= 2 ? tk[q.n - 2] : h.ple_prev[0];
        h.ple_prev[0] = tk[q.n - 1];
        const int32_t v[2] = {h.ple_prev[0] + 1, h.ple_prev[1] + 1};
        point_to(q.slot);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, layers_[pl].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                      nullptr));
      }
      ple_known_ = false;  // (the slots' pairs went to their records, not to ple_prev_; the next forward reads)
      return;
    }
    ple_rows(tokens, T, ple_prev_[0], ple_prev_[1], 0);
    // (a one-token step: both writes from staging of their own, no round trip; design-step-waits.md step 2)
    const bool nowait = T == 1 || !ple_late_.empty();
    if (nowait)
      write_nowait(nw_ple_emb_, ple_emb_, 0, ple_host_.data(), (size_t)T * hp.n_embd * 4, (size_t)8 * hp.n_embd * 4);
    else
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, ple_emb_, CL_TRUE, 0, (size_t)T * hp.n_embd * 4, ple_host_.data(), 0, nullptr, nullptr));
    ple_prev_[1] = T >= 2 ? tokens[T - 2] : ple_prev_[0];
    ple_prev_[0] = tokens[T - 1];
    const int32_t v[2] = {ple_prev_[0] + 1, ple_prev_[1] + 1};
    if (nowait)
      write_nowait(nw_ple_st_, layers_[pl].conv_state, ple_tok_off(), v, 8);
    else
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, layers_[pl].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                    nullptr));
    ple_known_ = true;  // (the pair just queued is the host's: in order before any later read)
  }
  // the table's rows for tokens[0 .. T) after the token ids p0 (just before) and p1, (ple_ng - 1) * ple_per a token
  std::vector<const uint8_t*> ple_addr(const int* tokens, int T, int p0, int p1) const {
    const int ng = hp.ple_ng, per = hp.ple_per;
    const int64_t eos = hp.ple_eos;
    const size_t prb = ple_table_->nbytes / ple_table_->dims[1], nh = (size_t)(ng - 1) * per;
    std::vector<const uint8_t*> a((size_t)T * nh);
    for (int t = 0; t < T; ++t) {
      int64_t ctxv[8];
      ctxv[0] = tokens[t];
      bool cut = false;
      for (int sft = 1; sft < ng; ++sft) {
        const int j = t - sft;
        const int64_t tk = cut ? -1 : j >= 0 ? tokens[j] : j == -1 ? p0 : j == -2 ? p1 : -1;
        cut = cut || tk < 0 || tk == eos;
        ctxv[sft] = cut ? eos : tk;
      }
      for (int n = 2; n <= ng; ++n) {
        uint64_t mixed = (uint64_t)ctxv[0] * (uint64_t)hp.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctxv[j] * (uint64_t)hp.ple_mult[j];
        for (int g = 0; g < per; ++g) {
          const int h = (n - 2) * per + g;
          const uint64_t row = mixed % (uint64_t)hp.ple_voc[h] + (uint64_t)hp.ple_off[h];
          a[(size_t)t * nh + h] = ple_table_->data + row * prb;
        }
      }
    }
    return a;
  }
  // those rows into ple_host_ rows r0 .. (asked for in one list first: prefetch_rows, 2026-12-13)
  void ple_rows(const int* tokens, int T, int p0, int p1, int r0, float* to = nullptr) {
    if (!to) to = ple_host_.data();
    const int nh = (hp.ple_ng - 1) * hp.ple_per, dim = hp.ple_dim, E = hp.n_embd;
    const std::vector<const uint8_t*> a = ple_addr(tokens, T, p0, p1);
    plat::prefetch_rows(a, ple_table_->nbytes / ple_table_->dims[1]);
#pragma omp parallel for if (T > 16)
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < nh; ++h)
        dequant_row(ple_table_->type, a[(size_t)t * nh + h], dim, &to[(size_t)(r0 + t) * E + (size_t)h * dim]);
  }
  // The rows of the prompt's next T tokens (two tokens of the prompt before them) read in on a thread while the GPU
  // works on the tokens before: forward's next chunk or segment then finds them in memory
  std::future<void> ple_ahead_;
  void ple_read_ahead(const int* tokens, int T) {
    if (!has_ple() || T <= 0) return;
    try {
      ple_ahead_ = std::async(std::launch::async, [this, tk = std::vector<int>(tokens - 2, tokens + T), T] {
        plat::prefetch_rows(ple_addr(tk.data() + 2, T, tk[1], tk[0]), ple_table_->nbytes / ple_table_->dims[1]);
      });
    } catch (const std::system_error&) {  // (no thread to be had: the rows are read when they are needed)
    }
  }
  // the PLE block on the residual streams (before the layer's first mixer): gates from the key / query match, then
  // the dilated causal conv over the normed gated values (history in the layer's state)
  void ple_block(Layer& L, int T, int Mp) {
    const int E = hp.n_embd, W = hp.hce(), a32 = act32_for(false);
    if (L.ple_key.type == GGML_BF16 || L.ple_key.type == GGML_F32) {
      // (precise mode: the file's rows on f32 inputs, engine_load.h load_exact; 83 tokens of markdown, the block's
      //  value 0.45 % and its key 0.15 % off the two-pass reference with Q8_0 rows)
      // (the f32 strategy, zero/gemm/strategies/f32.h: up to 8 rows gemv_bf16, one read of the rows for all;
      //  hc_gemm_f32's tiles from 9 rows)
      auto f32 = [&](const GpuWeight& w, int N, cl_mem out) {
        gemm::F32In a;
        a.in = ple_emb_, a.ld_in = E, a.K = E, a.w = w.raw, a.wtype = (int)w.type, a.N = N, a.C = out, a.ldc = N;
        a.T = T, a.Mp = Mp, a.tiles_from = 9;
        linear_f32("ple_gemv", a);
      };
      f32(L.ple_key, W, hc_gate_);
      f32(L.ple_value, E, hco_);
    } else {
      quant_rows(ple_emb_, E, Mp, T, a32);
      linear("ple_key", L.ple_key, Mp, hc_gate_, W, 0, 0, a32);
      linear("ple_value", L.ple_value, Mp, hco_, E, 0, 0, a32);
    }
    float eps = hp.eps;
    {
      cl_kernel k = kernel("ops", "", "ple_gate");
      int e = E, hc = hp.hc_n;
      set_args(k, 0, hc_gate_, hco_, x_, L.ple_nk, L.ple_nq, L.ple_nc, e, hc, eps, hc_xn_, big_);
      size_t gws[2] = {(size_t)(T <= 8 ? 256 * hc : 256), (size_t)T}, lws[2] = {256, 1};  // (a small pass: a work-group a stream)
      run("ple", k, 2, gws, lws);
    }
    // (debug, ARC_DBG_PLE=file: the last row's key, value, streams, gated values and their norms, then the streams
    //  after the block; tools/ref_forward REF_DBG_PLE writes the same)
    static const char* dbg_ple = getenv("ARC_DBG_PLE");
    auto dbg_rd = [&](FILE* f, cl_mem b, int ld, int n) {
      std::vector<float> v((size_t)n);
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, b, CL_TRUE, (size_t)(T - 1) * ld * 4, (size_t)n * 4, v.data(), 0, nullptr, nullptr));
      fwrite(v.data(), 4, v.size(), f);
    };
    FILE* fdbg = dbg_ple ? fopen(dbg_ple, "ab") : nullptr;  // (appended: one record a pass)
    if (fdbg) {
      dbg_rd(fdbg, hc_gate_, W, W);
      dbg_rd(fdbg, hco_, E, E);
      dbg_rd(fdbg, x_, W, W);
      dbg_rd(fdbg, hc_xn_, W, W);
      dbg_rd(fdbg, big_, W, W);
    }
    // (the conv over each sequence's rows and its history; a batched pass: per sequence, in its slot's state)
    auto seq = [&](int r0, int Tq) {
      const size_t off = (size_t)r0 * W * 4;
      {
        cl_kernel k = kernel("ops", "", "ple_conv_add");
        int w = W, nt = hp.ple_taps, dil = hp.ple_ng, hist = ple_hist();
        set_args(k, 0, from(x_, off), from(hc_xn_, off), from(big_, off), ple_hist_, L.ple_cw, w, nt, dil, hist);
        size_t gws[2] = {(size_t)W, (size_t)Tq};
        run("ple", k, 2, gws, nullptr);
      }
      {
        cl_kernel k = kernel("ops", "", "ple_hist_update");
        int w = W, tt = Tq, hist = ple_hist();
        set_args(k, 0, ple_hist_, from(big_, off), w, tt, hist);
        size_t g1 = W;
        run("ple", k, 1, &g1, nullptr);
      }
    };
    if (batch_.empty()) seq(0, T);
    else
      for (const BatchSeq& q : batch_) {
        point_to(q.slot);
        seq(q.row, q.n);
      }
    if (fdbg) {
      dbg_rd(fdbg, x_, W, W);
      fclose(fdbg);
    }
    if (spec_) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, big_, ple_sv_, 0, 0, (size_t)T * W * 4, 0, nullptr, nullptr));
  }
  // before a verification pass: the PLE / QSA state and the token ids before it (see hc_rollback)
  void hc_spec_save(int tok) {
    // (a layer-split stage without the PLE layer saves its QSA tails alone into qsa_bak_; token ids live on PLE stage)
    if (!has_ple()) {
      if (stage_qsa_count() > 0 && qsa_bak_) qsa_spec_save();
      return;
    }
    spec_prev_[0] = ple_prev_[0];
    spec_prev_[1] = ple_prev_[1];
    spec_tok_ = tok;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, layers_[ple_local()].conv_state, hc_bak_, ple_hist_off(), 0,
                                 conv_bytes() - ple_hist_off(), 0, nullptr, nullptr));
  }
  // after a verification pass with rejected drafts (pos still after the whole pass): the PLE history, the token ids and
  // every QSA layer's tail as after the pass's first `rows` tokens (the state before the pass, then the same kernels
  // over those rows of the pass)
  void hc_rollback(int rows) {
    // (as hc_spec_save: a stage without the PLE layer rolls its QSA tails back alone)
    if (!has_ple()) {
      if (stage_qsa_count() > 0 && qsa_bak_) qsa_rollback(rows);
      return;
    }
    const int p0 = pos - 1 - (int)last_drafts_.size(), pl = ple_local();
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hc_bak_, layers_[pl].conv_state, 0, ple_hist_off(),
                                 conv_bytes() - ple_hist_off(), 0, nullptr, nullptr));
    {
      cl_kernel k = kernel("ops", "", "ple_hist_update");
      int w = hp.hce(), tt = rows, hist = ple_hist();
      set_args(k, 0, ple_hist_, ple_sv_, w, tt, hist);
      size_t g1 = w;
      run("ple", k, 1, &g1, nullptr);
    }
    qsa_tails_from_pass(p0, rows);  // (engine_qwen.h: the build options and arguments qsa_seq's tail kernel takes)
    auto tk = [&](int i) { return i == 0 ? spec_tok_ : last_drafts_[i - 1]; };
    ple_prev_[0] = tk(rows - 1);
    ple_prev_[1] = rows >= 2 ? tk(rows - 2) : spec_prev_[0];
    const int32_t v[2] = {ple_prev_[0] + 1, ple_prev_[1] + 1};
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, layers_[pl].conv_state, CL_TRUE, ple_tok_off(), 8, v, 0, nullptr,
                                  nullptr));
    ple_known_ = true;  // (the pair rolled back is the host's own)
  }
  // the mean of the residual streams of rows 0 .. T into hco_ (the DFlash2 features of Flash Next)
  void hc_mean(int T) {
    cl_kernel k = kernel("ops", "", "hc_mean");
    int e = hp.n_embd, hc = hp.hc_n;
    set_args(k, 0, x_, e, hc, hco_);
    size_t gws[2] = {(size_t)hp.n_embd, (size_t)T};
    run("hc_mean", k, 2, gws, nullptr);
  }
