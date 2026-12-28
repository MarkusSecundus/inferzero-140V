// The hyper-connection mixers of a prompt chunk in 16-bit floats on the matrix units (zero/kernels/hc_xm.cl; ARC_HC_XM): Qwen4 on
// Xe2-LPG in fast mode, instead of hc_mix's int8 form. A part of class Engine (zero/engine.h), included inside the class body, not
// a header of its own.
//
// From a chunk's first layer to its last its residual streams lie in x_ (or the chunk's view of it) as halves in tiles of 16
// tokens, in the buffer's first half; the streams' 1 / rms follow in its second half. Whoever reads the streams as floats comes
// after hx_leave (the n-gram block, the end of the layers: the head, the MTP block). hc_gate_, which the int8 form fills with
// gates, holds the small arrays between these kernels.

  std::string hcx2_src_;
  cl_mem hx_w_[2][2] = {};             // the staged rows: [attention / FFN mixer][down / up]
  const void* hx_own_[2] = {};         // (whose they are: a layer's chunks after the first find them made)
  std::set<cl_mem> hx_live_;           // the streams that are in halves now
  bool hx_outt_ = false;               // (hco_ holds the block's output as halves in tiles, not floats: until hx_add has read it)
  bool hx_due_ = false;                // (that output is still to be added: the next mixer's hx_down does it, or hx_flush)
  int hx_gi_ = 0;                      // (which of the two hx_g the last hx_lo wrote)
  int hx_n() const { return hp.hc_lr + 16; }  // (the down projection's outputs: the low rank, the 4 inject logits, zeros)
  std::string hx_defs() const { return hp.qwen4 ? std::string() : " -DE=" + std::to_string(hp.n_embd) + " -DLR=" + std::to_string(hp.hc_lr); }
  // The register file of three of a prompt chunk's kernels on Xe2-LPG that count much and load little: 128 registers, so eight threads an engine instead of four, as a thread
  // issues only one instruction in four clocks (docs/qwen4-prefill-log.md). No spill, the same bits. ARC_G128, a bit each, all on without it: 1 hx_quant, 2 xt_rot, 4 gx_nrot
  static std::string g128(int bit) {
    const char* e = getenv("ARC_G128");
    return !e || !*e || (atoi(e) & bit) != 0 ? std::string() : std::string("-cl-intel-256-GRF-per-thread ");
  }
  cl_kernel hx_kernel(const char* name, const std::string& defs, int bit = 0) { return kernel("hcx2", (bit ? g128(bit) : std::string("-cl-intel-256-GRF-per-thread ")) + defs + hx_defs(), name); }
  bool hx_on(int T) const {
    const char* e = getenv("ARC_HC_XM");  // (read at each layer; a chunk's first layer decides, hx_live_)
    const bool on = e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG;
    if (hx_turned_ && T > 8) {  // (no other kernel reads its rows)
      if (!xmx_) throw std::runtime_error("the mixers' rows are turned for XMX kernels, which did not pass their check: ARC_HC_TURN=0");
      return true;
    }
    return on && T > 8 && cl_.xmx && !cl_.sg8 && hp.hc_xm() && !fn_precise() && !q2mm_ && hp.hc_n == 4 && max_chunk % 64 == 0 && !dbg_rows && !dfl_ && !tp_on() && opt.pp_size <= 1 && hx_rows_ok(layers_[0]) &&
           !layers_[0].router_bf16;  // (ARC_FN_RT32: an exact router reads the block input as floats, which these mixers do not write)
  }
  // (Qwen4: down Q8_0, up Q8S; Flash Next Gyro-S: both Q8_0, ARC_OURS_HC_REQ8)
  bool hx_rows_ok(const Layer& L) const {
    if (hp.qwen4 ? hp.hc_lr != 256 || hc_lr_pad() != 256 : hp.hc_lr != 320) return false;
    return L.hc_down[0].N == hx_n() && L.hc_down[0].type == GGML_Q8_0 && !L.hc_down[0].host && L.hc_up[0].type == (hp.qwen4 ? (uint32_t)kHcQ8S : (uint32_t)GGML_Q8_0) && !L.hc_up[0].host;
  }
  // hc_gate_'s parts
  cl_mem hx_p() { return hc_gate_; }                                                                     // down's sums [T][4][272] halves
  cl_mem hx_a() { return from(hc_gate_, (size_t)max_chunk * 4 * hx_n() * 2); }                             // the up projection's input [T][256] halves
  cl_mem hx_g(int i) { return from(hc_gate_, (size_t)max_chunk * (i ? (4 * hx_n() + hp.hc_lr) * 2 + 16 + hp.n_embd * 2 : (4 * hx_n() + hp.hc_lr) * 2)); }  // the streams' weights [T][4] floats, the last block's and the next one's
  cl_mem hx_m() { return from(hc_gate_, (size_t)max_chunk * ((4 * hx_n() + hp.hc_lr) * 2 + 16)); }              // the block's input [T][E] halves
  cl_mem hx_rinv() { return from(x_, (size_t)max_chunk * hp.hce() * 2); }                               // the streams' 1 / rms [T][4] floats
  void hx_copy_back(size_t bytes) { CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hc_gate_, x_, 0, 0, bytes, 0, nullptr, nullptr)); }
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
    set_args(k, 0, x_, hc_gate_, r0, T);
    size_t gws[2] = {64, tiles}, lws[2] = {16, 1};
    run("hc_conv", k, 2, gws, lws);
  }
  // the streams += their weights times the block's output (hco_): as halves in tiles it waits for the next mixer, which reads the streams anyway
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
    if (!hx_w_[b][0]) hx_w_[b][0] = buf((size_t)hx_n() * hp.hce() * 2 + 4096), hx_w_[b][1] = buf((size_t)hp.hce() * hp.hc_lr * 2 + 4096);
    if (hx_own_[b] != &L) {
      cl_kernel k = hx_kernel("hx_stage_down", hx_turned_ ? "-DHX_STAGET" : "-DHX_STAGE");
      set_args(k, 0, down.raw, L.hc_norm[b], hx_w_[b][0]);
      size_t gws[2] = {(size_t)hx_n(), (size_t)hp.hce() / 256}, lws[2] = {16, 1};
      run("hc_stage", k, 2, gws, lws);
      cl_kernel u = hx_kernel("hx_stage_up", std::string(hx_turned_ ? "-DHX_STAGET" : "-DHX_STAGE") + (hp.qwen4 ? std::string() : " -DHX_UQ8=" + std::to_string(up.raw_rs ? up.raw_rs : hc_lr_pad() / 256 * 272)));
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
      launch_bytes((uint64_t)T * hp.hce() * (due ? 4 : 2) + (due ? (uint64_t)T * hp.n_embd * 2 : 0) + (uint64_t)hx_n() * hp.hce() * 2, 2ull * T * hx_n() * hp.hce(), false);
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
      launch_bytes((uint64_t)T * (hp.hce() * 2 + hp.n_embd * 2) + (uint64_t)hp.hce() * hp.hc_lr * 2, 2ull * T * hp.hc_lr * hp.hce(), false);
      run("hc_up", k, 1, &g1, &l1);
    }
    {
      cl_kernel k = hx_kernel("hx_quant", "-DHX_QUANT", 1);
      set_args(k, 0, hx_m(), aq_, asc_, MM, T);
      size_t gws[2] = {(size_t)16 * hp.n_embd / 128, ((size_t)Mp + 15) / 16}, lws[2] = {16, 1};
      run("hc_quant", k, 2, gws, lws);
    }
    h8_pre_live_ = false;
    // (the attention's or DeltaNet's input rotated from the halves as well, not from the int8 rows: xe2/engine_xt.h)
    if (b == 0 && xt_takes(hp.recurrent(L.il) ? L.qkv : L.wq, Mp)) {
      const int hb = h8_block(hp.n_embd);
      cl_kernel k = kernel("xt", g128(2) + "-DXT_ROT -DHB=" + std::to_string(hb) + " -DKR=" + std::to_string(hp.n_embd), "xt_rot");
      set_args(k, 0, hx_m(), h8_aq_, h8_asc_);
      const size_t l = 16 * (size_t)(hp.n_embd / hb);
      size_t gws[2] = {l, (size_t)T}, lws[2] = {l, 1};
      run("h8_act", k, 2, gws, lws);
      xt_rest(T, Mp);
      h8_pre_live_ = true, h8_pre_M_ = Mp, h8_pre_K_ = hp.n_embd;
    }
  }
  // ---- The projections' rows 16 side by side (ARC_HC_TURN, at load): what the kernels for passes of 1 - 8 rows read, and hx_stage_* for a
  // chunk's. The layers' own mixers then have no other form: hc_mix's old ones run for the output's and the MTP block's alone. The up rows
  // from the file's Q6_K, so the Q8S rows and the prompts' W8 copy of them (0.5 GB) are not kept
  bool hx_turned_ = false;
  bool hx_pend_ = false;       // (a block's output not yet in the streams: in hco_, its weights in hc_lo_)
  int xm_a1_il_ = -1;          // (the layer whose experts' input hx1_quant made, engine_moe_xm.h)
  cl_mem hx1_b_ = nullptr;
  void hx_turn_rows(uint32_t* o, const uint8_t* in, size_t rb, int rows) const {  // (rb: a row's bytes, a multiple of 4)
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
    if (!env || opt.dry || opt.no_weights || !hp.hc_xm() || layers_.empty() || !cl_.xmx || cl_.sg8 || !opt.dflash.empty() || opt.slots > 8 || !hx_on(9)) return;
    for (const Layer& L : layers_)
      for (int b = 0; b < 2; ++b) {
        if (!hp.qwen4) {  // (Flash Next Gyro-S: the up rows as they are, Q8_0 without their padding: 88 double words)
          if (L.hc_down[b].type != GGML_Q8_0 || L.hc_down[b].N != hx_n() || !L.hc_down[b].raw || L.hc_down[b].wq || L.hc_down[b].host || L.hc_up[b].type != GGML_Q8_0 || !L.hc_up[b].raw || L.hc_up[b].wq || L.hc_up[b].host ||
              L.hc_up[b].raw_rs != 352)
            return;
          continue;
        }
        const GgufTensor* t = f_.find("blk." + std::to_string(L.il) + (b ? ".hc_ffn_up.weight" : ".hc_attn_up.weight"));
        if (L.hc_down[b].type != GGML_Q8_0 || L.hc_down[b].N != 272 || !L.hc_down[b].raw || L.hc_down[b].wq || L.hc_down[b].host || L.hc_up[b].type != kHcQ8S || !t || t->type != GGML_Q6_K ||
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
          CL_CHECK(clEnqueueReadBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, a.data(), 0, nullptr, nullptr));
          hx_turn_rows(o.data(), a.data(), 352, hp.hce());
          CL_CHECK(clEnqueueWriteBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
          continue;
        }
        const GgufTensor& t = f_.get("blk." + std::to_string(L.il) + (b ? ".hc_ffn_up.weight" : ".hc_attn_up.weight"));
        for (int n = 0; n < hp.hce(); ++n) memcpy(&a[(size_t)n * 216], t.data + (size_t)n * 210, 210), memset(&a[(size_t)n * 216 + 210], 0, 6);
        hx_turn_rows(o.data(), a.data(), 216, hp.hce());
        if (u.p8 >= 0) {
          GpuWeight& w = *hc_up_p8_[u.p8];
          free_buf(w.raw), free_buf(w.wq), free_buf(w.wh);
          u.p8 = -1;
        }
        free_buf(u.raw);
        u.raw = buf(nu + kRawSlack);
        CL_CHECK(clEnqueueWriteBuffer(cl_.queue, u.raw, CL_TRUE, 0, nu, o.data(), 0, nullptr, nullptr));
      }
    hx_turned_ = true;
  }
  // ---- Qwen4's one-token step on Xe2-LPG with fewer launches (docs/qwen4-decode-log.md). ARC_STEP1, a bit each, all on without it (0: the launches of before; read at
  // each use, tests switch it): 1 a mixer's sum and quantizing at the end of hx1_up (up to 4 rows), 2 moe_side1 (the choice of experts, their input and the shared
  // down projection side by side), 4 the experts' sum in their down projection (xm_dn1 -DXM_COMB), 8 the DeltaNet's a / b rows and convolution in its big product
  // (dt_mv -DDT_GDN), 16 shorter pieces of keys below 4,096 (attn_dsplit), 32 the attention combined, gated and quantized at once (attn_comb_gate), 64 128
  // registers for moe_route1 and moe_combine. 1, 2, 4, 32 and 64 give the same bits
  static bool step1(int bit) {
    const char* e = getenv("ARC_STEP1");
    return !e || !*e || (atoi(e) & bit) != 0;
  }
  // ---- a pass of 1 - 8 rows: the mixer in front of block b, with the block output before it still to add (hx_pend_)
  void hx1_mix(Layer& L, int b, int T, int Mp) {
    const size_t KS = hp.hce() / 512, P = 8 * KS * hx_n() * 4, S = (8 * KS * 4 + 63) / 64 * 64, G = 8 * 4 * 4;
    if (!hx1_b_) hx1_b_ = buf(P + S + G + (size_t)8 * hp.hce() * 4 + 192);
    cl_mem p = hx1_b_, sq = from(hx1_b_, P), gw = from(hx1_b_, P + S), mp = from(hx1_b_, P + S + (G + 63) / 64 * 64);
    const std::string d = std::string(T > 4 ? "-cl-intel-256-GRF-per-thread " : "") + "-DTR=" + std::to_string(T) + hx_defs() + (hp.qwen4 ? "" : " -DHX_UQ8");
    const size_t l = T > 4 ? 512 : 1024;
    size_t g1 = xm_groups() * l, l1 = l;
    const bool one = b == 1 && xm_turned(L), rot = b == 1 && moe_xg1_on(L, T);  // (the experts' input too)
    // (the up projection's launch makes the block's input too: one row to four, 8 work-groups of 256 outputs. The experts' input, one scale a row, comes
    //  after it: moe_side1 for one row, xm_quant1 for more)
    const bool qend = hp.qwen4 && T <= 4 && xm_groups() * 256 == (size_t)hp.n_embd && !rot && step1(1);
    int add = hx_pend_ ? 1 : 0;
    float eps = hp.eps;
    {
      cl_kernel k = kernel("hcx2", "-DHX1_DOWN " + d, "hx1_down");
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_down[b].raw, p, sq, gw, add);
      launch_bytes((uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)T * (hp.hce() * 4 + hp.n_embd * 4));
      run("hc_down1", k, 1, &g1, &l1);
    }
    {
      cl_kernel k = kernel("hcx2", (qend ? "-DHX_QEND -DHX1_UP " : "-DHX1_UP ") + d, "hx1_up");
      set_args(k, 0, x_, hco_, hc_lo_, L.hc_norm[b], L.hc_up[b].raw, p, sq, gw, mp, eps, add);
      int MM = Mp;
      if (qend) set_args(k, 11, hco_, aq_, asc_, absum_, MM);
      launch_bytes((uint64_t)hp.hce() * (hp.qwen4 ? 216 : 352) + (uint64_t)T * hp.hce() * 12);
      // (Qwen4's form makes 16 outputs a thread and no more: as many groups as all of them take. 8 of 512 for 5 - 8 rows were half of it, the other half was
      //  whatever mp held: NaN logits for every such pass, 2026-12-26 03:37 to 12-27. -DHX_UQ8 goes on to the next outputs by itself)
      size_t gu = hp.qwen4 ? std::max(g1, ((size_t)hp.hce() + l - 1) / l * l) : g1;
      run("hc_up1", k, 1, &gu, &l1);
    }
    if (!qend) {
      cl_kernel k = kernel("hcx2", std::string("-DHX1_QUANT") + hx_defs() + (rot ? " -DHX_ONE -DHX_ROT" : one ? " -DHX_ONE" : ""), "hx1_quant");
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
      const size_t l = hp.n_embd / 8;
      size_t gws[2] = {l, (size_t)Mp}, lws[2] = {l, 1};
      run("quant", k, 2, gws, lws);
    }
    rd_bytes += (uint64_t)hx_n() * (hp.hce() / 256) * 272 + (uint64_t)hp.hce() * (hp.qwen4 ? 216 : 352);
    hx_pend_ = false;
  }
  void hx1_flush(int T) {
    if (hx_pend_) hc_combine(hx_n(), T);
    hx_pend_ = false;
  }
  // ARC_STEP_LATE (on by default where hx1_layer runs): a small pass hands the GPU its first layer before the CPU looks up the n-gram rows (0.3 - 0.5 ms a
  // token, the GPU idle meanwhile), which the PLE layer alone reads; and only the pass's own input rows are cleared and copied, not 16
  std::vector<int> ple_late_;  // (the pass's tokens until then)
  static int step_late_v() { const char* e = getenv("ARC_STEP_LATE"); return e && *e ? atoi(e) : 1; }
  bool step_late(int T) const { return T <= 8 && hx_turned_ && batch_.empty() && ple_local() > 0 && !tp_on() && opt.pp_size <= 1 && step_late_v() != 0; }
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
    hx_pend_ = !take_mix_hc_done();
    if (dbg_rows) hx1_flush(T), dbg_row(T - 1);
    hx1_mix(L, 1, T, Mp);
    layer_moe(L, T, Mp);
    hx_pend_ = !take_moe_hc_done();
    if (&L == &layers_.back() || dbg_rows) hx1_flush(T);
    if (dbg_rows) dbg_row(T - 1);
  }
