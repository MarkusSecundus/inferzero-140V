// A part of class Engine (zero/engine.h), included inside the class body after engine_dspark.h, not a header of its
// own: Neutrino-2's draft head (FermionResearch/Neutrino-2-Draft), from a GGUF of tools/convert_neutrino.cpp --draft.
// Three transformer layers that guess the next tokens one after another; the model then checks them all in one pass
// (docs/neutrino2.md "The draft head"). The graph follows the open port's (danslo/neutrino2-vulkan, draft-head.patch):
//  - of every token the model has processed the head gets four states: the stream after layer visits 17, 29 and 41 (the
//    ends of the loop's passes) and the output norm's result, each RMS-normed. Each draft layer mixes them with weights
//    of its own per channel and keeps their K and V as its context; a fourth mix, of the last token, is the first
//    step's state;
//  - a step's input is the token's embedding, normed as the model does it, plus a bias, plus the state; its output goes
//    through the model's own head to the next token, and normed another way it is the next step's state.
// It runs through DSpark's hooks (engine_dspark.h: dsp_verify, the convolutions' saved inputs, the snapshots): dsp_ is
// set too, ntd_ says which drafter it is.

  bool ntd_ = false;
  cl_mem ntd_mix_ = nullptr;   // [layer 0-2, first state][tap][E]
  cl_mem ntd_bias_ = nullptr, ntd_snorm_ = nullptr, ntd_rnorm_ = nullptr;  // (the step's bias; the norms of the states)
  std::vector<std::vector<uint8_t>> ntd_plain_;  // (its matrices as Q8_0 rows until they are on the GPU)
  std::vector<float> ntd_host_;

  void load_ntdraft(const std::string& path) {
    GgufFile& d = *dsp_f_;
    const int E = hp.n_embd;
    if (!nt_) throw std::runtime_error("Neutrino-2's draft head " + path + " goes with a converted Neutrino-2 only");
    auto I = [&](const char* k) { return (int)d.get_int(std::string("neutrino2_draft.") + k, -1); };
    const auto *win = d.get_ints("neutrino2_draft.windows"), *taps = d.get_ints("neutrino2_draft.taps");
    const GgufTensor& mix = d.get("ctx_mix");
    if (d.get_int("neutrino.layout", 0) != neutrino::kLayout || I("block_count") != 3 || I("embedding_length") != E
        || !win || win->size() != 3 ||
        !taps || *taps != std::vector<int64_t>{17, 29, 41, 48} || ink_visits() != 48 || mix.nelements() != (uint64_t)16
            * E || hp.head_dim != 128)
      throw std::runtime_error(path
          + " does not match this model or this version (convert it again: convert_neutrino --draft)");
    dsp_H_ = 24, dsp_HKV_ = 8, dsp_F_ = I("feed_forward_length"), dsp_R_ = 1, dsp_B_ = 8;
    dsp_eps_ = (float)d.get_float("neutrino2_draft.rms_norm_eps", 1e-6), dsp_base_ =
        (float)d.get_float("neutrino2_draft.rope.freq_base", 1e6);
    dsp_nvis_ = ink_visits();
    for (int64_t w : *win) dsp_win_ = std::max(dsp_win_, (int)w);
    for (int64_t t : *taps) dsp_taps_.push_back((int)t);
    auto f32 = [&](const char* n) {
      const GgufTensor& t = d.get(n);
      if (t.type != GGML_F32) throw std::runtime_error(path + ": unexpected type of " + n);
      return buf(t.nbytes, t.data);
    };
    ntd_mix_ = f32("ctx_mix"), ntd_bias_ = f32("step_bias"), ntd_snorm_ = f32("state_norm"), ntd_rnorm_ =
        f32("rec_norm"), dsp_onorm_ = f32("output_norm");
    uint32_t slm = 0, wg = 0;
    nt_probe(slm, wg);
    if (ntd_fast()) {
      ntd_load_fast(path);
      ntd_loaded(*win);
      return;
    }
    // the matrices as Q8_0 rows, and the norms under the names dsp_load_layers asks for
    std::vector<float> lev(16);
    memcpy(lev.data(), d.get("neutrino.levels_4").data, 64);
    auto list = [&](GgufTensor t) { d.tensor_index[t.name] = d.tensors.size(), d.tensors.push_back(std::move(t)); };
    for (int il = 0; il < 3; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_output", "attn_k_ctx", "attn_v_ctx", "ffn_gate",
          "ffn_up", "ffn_down"}) {
        const GgufTensor q = d.get(p + n + ".nf_data"), s = d.get(p + n + ".nf_scale");
        const int K = (int)q.dims[1] * 4, N = (int)q.dims[2] * 32;
        if (q.type != GGML_I16 || s.type != GGML_F16 || (int)s.dims[1] * 128 != K) throw std::runtime_error(path
            + ": unexpected shape of " + p + n);
        ntd_plain_.emplace_back((size_t)N * nt_q8_bytes(K));
        uint8_t* out = ntd_plain_.back().data();
        const uint16_t *w = (const uint16_t*)q.data, *sc = (const uint16_t*)s.data;
#pragma omp parallel for
        for (int r = 0; r < N; ++r) {
          std::vector<float> x(K);
          for (int c = 0; c < K; ++c)
            x[c] = lev[w[((size_t)(r / 32) * (K / 4) + c / 4) * 32 + r % 32] >> (4 * (c % 4)) & 15] *
                   fp16_to_f32(sc[((size_t)(r / 32) * (K / 128) + c / 128) * 32 + r % 32]);
          memcpy(out + (size_t)r * nt_q8_bytes(K), quantize_rows_q8_0(x.data(), 1, K).data(), nt_q8_bytes(K));
        }
        GgufTensor t;
        t.name = p + n + ".weight", t.type = GGML_Q8_0, t.dims = {(uint64_t)K, (uint64_t)N}, t.nbytes =
            ntd_plain_.back().size(), t.data = out;
        list(std::move(t));
      }
      for (const char* n : {"attn_norm", "ffn_norm", "ctx_norm", "attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"}) {
        GgufTensor t = d.get(p + n);
        t.name += ".weight";
        list(std::move(t));
      }
    }
    dsp_load_layers(path, 3, {1, 1, 1}, "ctx_norm.weight");
    clFinish(cl_.queue);
    ntd_plain_.clear();
    ntd_loaded(*win);
  }
  void ntd_loaded(const std::vector<int64_t>& win) {
    for (int il = 0; il < 3; ++il) dsp_l_[il].win = (int)win[il];
    has_mtp = dsp_ = ntd_ = true;
    ntd_host_.resize(hp.n_embd);
    LOG_INF("Neutrino-2's draft head: 3 layers, windows of %d, %d and %d tokens, %d drafts a step\n", (int)win[0],
        (int)win[1], (int)win[2],
            opt.mtp_drafts > 0 ? opt.mtp_drafts : dsp_drafts_default());
  }
  // ---- The fast form (Xe2, neutrino_x.cl's GPUs): the matrices in their stored codes, inputs as halves (neutrino.cl
  // nf_mv
  // -DNF_AF), everything between them in a few launches (its ND part), the best token found on the GPU
  struct NtdLayer {
    InkMat kt, vt;  // (the context's matrices turned, a prompt chunk's: ntd_commit_chunk)
    NtNf qkv, o, gu, dn, ctx;
  };
  std::vector<NtdLayer> ntd_l_;
  cl_mem ntd_a_ = nullptr, ntd_y_ = nullptr, ntd_yk_ = nullptr, ntd_yv_ = nullptr, ntd_best_ = nullptr, ntd_hdesc_ =
      nullptr;
  cl_mem ntd_pick_ = nullptr, ntd_list_ = nullptr;  // (a rough score a block of the head, the best blocks)
  int ntd_hnm_ = 0, ntd_hblocks_ = 0;
  bool ntd_fast() const { return nt_x_ && nt_sw("ARC_NT_DFAST", 1) && nt_sw("ARC_NT_POLY", 3) != 0; }
  void ntd_load_fast(const std::string& path) {
    const GgufFile& d = *dsp_f_;
    const int E = hp.n_embd;
    dsp_l_.resize(3), ntd_l_.resize(3);
    for (int il = 0; il < 3; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      auto f32 = [&](const char* n) { const GgufTensor& t = d.get(p + n); return buf(t.nbytes, t.data); };
      DspLayer& L = dsp_l_[il];
      L.local = true;
      L.attn_norm = f32("attn_norm"), L.ffn_norm = f32("ffn_norm"), L.ctx_norm = f32("ctx_norm");
      L.q_norm = f32("attn_q_norm"), L.k_norm = f32("attn_k_norm"), L.kx_norm = f32("attn_k_ctx_norm");
      auto mat = [&](int K, std::initializer_list<const char*> names) {
        NtNfHost h(*this, K, &d);
        int out = 0;
        for (const char* n : names) h.levels(p + n, 0, out), out += (int)d.get(p + n + ".nf_data").dims[2] * 32;
        return nt_nf_upload(h, neutrino::Rotation(), nullptr);
      };
      NtdLayer& X = ntd_l_[il];
      X.qkv = mat(E, {"attn_q", "attn_k", "attn_v"}), X.o = mat(dsp_H_ * hp.head_dim, {"attn_output"});
      X.gu = mat(E, {"ffn_gate", "ffn_up"}), X.dn = mat(dsp_F_, {"ffn_down"}), X.ctx = mat(E, {"attn_k_ctx",
          "attn_v_ctx"});
      if (nt_xw_on()) {
        const neutrino::Rotation r = nt_->rotation("blk.0.attn_in");
        const float* lev = (const float*)d.get("neutrino.levels_4").data;
        auto turned = [&](const char* n) {
          const GgufTensor &q = d.get(p + n + std::string(".nf_data")), &s = d.get(p + n + std::string(".nf_scale"));
          if (q.type != GGML_I16 || s.type != GGML_F16 || (int)q.dims[1] * 4 != E || (int)s.dims[1] * 128 !=
              E) throw std::runtime_error(path + ": unexpected shape of " + p + n);
          const uint16_t *w = (const uint16_t*)q.data, *sc = (const uint16_t*)s.data;
          return nt_tmat((int)q.dims[2] * 32, E, 0, [=, &r](int i, float* out) {
            std::vector<float> x(E);
            for (int c = 0; c < E; ++c)
              x[c] = lev[w[((size_t)(i / 32) * (E / 4) + c / 4) * 32 + i % 32] >> (4 * (c % 4)) & 15]
                  * fp16_to_f32(sc[((size_t)(i / 32) * (E / 128) + c / 128) * 32 + i % 32]);
            r.apply(x.data(), out);
          });
        };
        X.kt = turned("attn_k_ctx"), X.vt = turned("attn_v_ctx");
      }
    }
    const int KG = dsp_HKV_ * hp.head_dim;
    ntd_a_ = buf((size_t)8 * E * 2 + (size_t)dsp_F_ * 2), ntd_y_ = buf((size_t)std::max(2 * dsp_F_, 8 * 2 * KG) * 4),
        ntd_best_ = buf(64);
    ntd_yk_ = ink_sub(ntd_y_, 0, (size_t)8 * KG * 4), ntd_yv_ = ink_sub(ntd_y_, (size_t)8 * KG * 4, (size_t)8 * KG * 4);
    clFinish(cl_.queue);
  }
  // the stream as a pass of the loop leaves it (after visit v)
  void ntd_tap(int v, int T) {
    for (size_t j = 0; j + 1 < dsp_taps_.size(); ++j)
      if (dsp_taps_[j] == v) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, ink_cur_, dsp_tapsub_[j], 0, 0, (size_t)T
          * hp.n_embd * (nt_h_ ? 2 : 4), 0, nullptr, nullptr));
  }
  // a mix of the four states of m rows from r0 on, normed, into out (which: a layer's, or 3 the first step's state)
  void ntd_mix(int which, cl_mem w, int r0, int m, cl_mem out, bool half = false) {
    cl_kernel k = kernel("nt", (half ? "-DHALF_OUT" : "") + nt_hs(), "ntd_mix");
    int64_t ts = (int64_t)max_chunk * hp.n_embd * (nt_h_ ? 2 : 1);
    int E = hp.n_embd;
    float eps = dsp_eps_;
    set_args(k, 0, dsp_tap_, ts, r0, ntd_mix_, which, w, out, E, eps);
    size_t g[2] = {256, (size_t)m}, l[2] = {256, 1};
    run("ntd_mix", k, 2, g, l);
  }
  // rows r0 .. r0 + n - 1 of the states (positions p0 ..) into the layers' context, and the last one's as the next
  // draft's first state (as dsp_commit)
  void ntd_commit(int r0, int n, int p0) {
    if (!ntd_l_.empty()) return ntd_commit_fast(r0, n, p0);
    const int E = hp.n_embd, D = hp.head_dim, KG = dsp_HKV_ * D, saved = cur_T_;
    float eps = dsp_eps_, base = dsp_base_;
    cl_kernel ks = ink_k("dsp_kv_store");
    for (int g = 0; g < n; g += 8) {
      const int m = std::min(8, n - g);
      cur_T_ = m;
      for (int il = 0; il < 3; ++il) {
        DspLayer& L = dsp_l_[il];
        if (g + m <= n - L.win) continue;  // (outside its window already)
        ntd_mix(il, L.ctx_norm, r0 + g, m, dsp_ctx_);
        quant_rows(dsp_ctx_, E, 16, m, 1);
        linear("ntd_kx", L.kx, 16, dsp_kk_, KG, 0, 0, true);
        linear("ntd_vx", L.vx, 16, dsp_vv_, KG, 0, 0, true);
        int nkv = dsp_HKV_, P0 = p0 + g, cap = L.cap;
        set_args(ks, 0, dsp_kk_, dsp_vv_, nkv, L.kx_norm, P0, eps, base, L.kc, L.vc, cap);
        ink_rung("ntd_kv_store", ks, (size_t)m * dsp_HKV_, D);
      }
    }
    cur_T_ = saved;
    ntd_mix(3, ntd_snorm_, r0 + n - 1, 1, dsp_feat_);
    dsp_cn_ = p0 + n;
  }
  // The longest repetition of the text's end (h, then tok) earlier in it, the latest of equal ones: its length (64 at
  // most), and the tokens that followed there, up to `most`
  static int ntd_repeat(const std::vector<int>& h, int tok, int most, std::vector<int>& next) {
    const int L = (int)h.size();
    int best = 0, at = -1;
    for (int j = L - 1; j >= 0 && best < 64; --j) {
      if (h[j] != tok) continue;
      int k = 1;
      while (k < 64 && j - k >= 0 && h[j - k] == h[L - k]) ++k;
      if (k > best) best = k, at = j;
    }
    next.clear();
    for (int i = at + 1; at >= 0 && i < L && (int)next.size() < most; ++i) next.push_back(h[i]);
    return next.empty() ? 0 : best;
  }
  std::vector<int> ntd_draft(int tok, int max_drafts, const std::vector<int>* hist = nullptr) {
    if (!ntd_l_.empty()) return ntd_draft_fast(tok, max_drafts, hist);
    const int E = hp.n_embd, D = hp.head_dim, QW = dsp_H_ * D, KG = dsp_HKV_ * D, F = dsp_F_, saved = cur_T_;
    max_drafts = std::clamp(max_drafts, 1, std::min(dsp_B_ - 1, std::max(1, ctx - pos - 1)));
    float eps = dsp_eps_, base = dsp_base_;
    std::vector<int> drafts;
    cl_kernel kq = ink_k("dsp_qk"), ka = ink_k("dsp_attn"), ks = ink_k("dsp_kv_store");
    cur_T_ = 1;
    // (the state)
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, dsp_feat_, dsp_u_, 0, 0, (size_t)E * 4, 0, nullptr, nullptr));
    for (int s = 0; s < max_drafts; ++s) {
      nt_embed(s ? drafts.back() : tok, ntd_host_.data());
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_x_, CL_TRUE, 0, (size_t)E * 4, ntd_host_.data(), 0, nullptr,
          nullptr));
      ink_rmsnorm(dsp_x_, E, ink_tok_norm_, dsp_x_, 1);
      ink_add(dsp_x_, ntd_bias_, dsp_x_, E);
      ink_add(dsp_x_, dsp_u_, dsp_x_, E);
      const int p = pos + s;
      for (DspLayer& L : dsp_l_) {
        ink_rmsnorm(dsp_x_, E, L.attn_norm, dsp_xn_, 1);
        quant_rows(dsp_xn_, E, 16, 1, 1);
        linear("ntd_q", L.q, 16, dsp_q_, QW, 0, 0, true);
        linear("ntd_k", L.k, 16, dsp_kb_, KG, 0, 0, true);
        linear("ntd_v", L.v, 16, dsp_vb_, KG, 0, 0, true);
        int nh = dsp_H_, nkv = dsp_HKV_, p0 = p, cap = L.cap;
        // (the step's own K and V at its position, for the steps after it; the model's states take the place later)
        set_args(ks, 0, dsp_kb_, dsp_vb_, nkv, L.k_norm, p0, eps, base, L.kc, L.vc, cap);
        ink_rung("ntd_kv_store", ks, dsp_HKV_, D);
        set_args(kq, 0, dsp_q_, nh, L.q_norm, p0, eps, base);
        ink_rung("ntd_qk", kq, dsp_H_, D);
        set_args(kq, 0, dsp_kb_, nkv, L.k_norm, p0, eps, base);
        ink_rung("ntd_qk", kq, dsp_HKV_, D);
        int cn = p, clo = std::max(0, p + 1 - L.win), HH = dsp_H_, HK = dsp_HKV_, BB = 1;
        set_args(ka, 0, dsp_q_, dsp_kb_, dsp_vb_, L.kc, L.vc, cap, clo, cn, dsp_att_, HH, HK, BB);
        ink_rung("ntd_attn", ka, dsp_H_, D);
        quant_rows(dsp_att_, QW, 16, 1, 1);
        linear("ntd_o", L.o, 16, dsp_t_, E, 0, 0, true);
        ink_add(dsp_x_, dsp_t_, dsp_x_, E);
        ink_rmsnorm(dsp_x_, E, L.ffn_norm, dsp_xn_, 1);
        quant_rows(dsp_xn_, E, 16, 1, 1);
        linear("ntd_gate", L.gate, 16, dsp_gu_, 2 * F, 0, 0, true);
        linear("ntd_up", L.up, 16, dsp_gu_, 2 * F, F, 0, true);
        {
          int FF = F, MM = 16, TT = 1, a32 = 1, fused = 0, gelu = 0;
          set_args(k_swiglu_, 0, dsp_gu_, FF, MM, TT, aq_, asc_, absum_, a32, fused, gelu);
          run_rows_quant("ntd_swiglu", F, 1, 16);
        }
        linear("ntd_down", L.down, 16, dsp_t_, E, 0, 0, true);
        ink_add(dsp_x_, dsp_t_, dsp_x_, E);
      }
      nt_head_rows(0, 1, dsp_x_, dsp_onorm_);
      ink_rmsnorm(dsp_x_, E, ntd_rnorm_, dsp_u_, 1);
      if (dsp_lg_.size() < (size_t)n_logits()) dsp_lg_.resize(n_logits());
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)ink_.nv * 4, dsp_lg_.data(), 0, nullptr,
          nullptr));
      drafts.push_back((int)logit_scan::first_max(dsp_lg_.data(), ink_.nv));
    }
    cur_T_ = saved;
    dsp_oracle(drafts);
    collect_profile();
    return drafts;
  }
  // A prompt chunk's rows into the context on the matrix units: a layer's window of them in five launches (8 rows at a
  // time they were ~170 ms a chunk of 8,192 tokens)
  bool ntd_commit_chunk(int r0, int n, int p0) {
    const int KG = dsp_HKV_ * hp.head_dim;
    if (!nt_h_ || n <= 32 || !ntd_l_[0].kt.tw || KG != hp.n_head_kv * hp.head_dim) return false;
    float eps = dsp_eps_, base = dsp_base_;
    cl_kernel ks = ink_k("dsp_kv_store");
    for (int il = 0; il < 3; ++il) {
      DspLayer& L = dsp_l_[il];
      const int m = std::min(n, L.win);
      cl_kernel k = kernel("nt", "-DNH=256 -DROWSX -DNORM -DTAPS" + nt_hs() + (nt_pg_on() ? " -DPIECES" : ""), "nt_in");
      cl_mem no = ink_dummy_;
      int xo = (r0 + n - m) * hp.n_embd, which = il;
      int64_t ts = (int64_t)max_chunk * hp.n_embd * 2;
      set_args(k, 0, dsp_tap_, no, no, L.ctx_norm, no, no, eps, ntv_[0].in.rot, nt_ga_, nt_gs_, no, no, no, xo,
          ntd_mix_, which, ts);
      size_t gws[2] = {(size_t)hp.n_embd / 16, (size_t)m}, lws[2] = {(size_t)hp.n_embd / 16, 1};
      run("ntd_mix", k, 2, gws, lws);
      nt_gx_ = nullptr;
      nt_gemm_run("ntd_ctx", ntd_l_[il].kt, nt_ga_, nt_gs_, ink_k0_, m, 0);
      nt_gemm_run("ntd_ctx", ntd_l_[il].vt, nt_ga_, nt_gs_, ink_v0_, m, 0);
      int nkv = dsp_HKV_, P0 = p0 + n - m, cap = L.cap;
      set_args(ks, 0, ink_k0_, ink_v0_, nkv, L.kx_norm, P0, eps, base, L.kc, L.vc, cap);
      ink_rung("ntd_kv_store", ks, (size_t)m * dsp_HKV_, hp.head_dim);
    }
    return true;
  }
  void ntd_commit_fast(int r0, int n, int p0) {
    if (ntd_commit_chunk(r0, n, p0)) {
      ntd_mix(3, ntd_snorm_, r0 + n - 1, 1, dsp_feat_);
      dsp_cn_ = p0 + n;
      return;
    }
    float eps = dsp_eps_, base = dsp_base_;
    cl_kernel ks = ink_k("dsp_kv_store");
    for (int g = 0; g < n; g += 8) {
      const int m = std::min(8, n - g);
      for (int il = 0; il < 3; ++il) {
        DspLayer& L = dsp_l_[il];
        if (g + m <= n - L.win) continue;  // (outside its window already)
        ntd_mix(il, L.ctx_norm, r0 + g, m, ntd_a_, true);
        nt_nf("ntd_ctx", ntd_l_[il].ctx, true, ntd_y_, m, ntd_a_);
        int nkv = dsp_HKV_, P0 = p0 + g, cap = L.cap;
        if (m == 1 && !ntd_y1_) ntd_y1_ = ink_sub(ntd_y_, (size_t)dsp_HKV_ * hp.head_dim * 4, (size_t)dsp_HKV_
            * hp.head_dim * 4);
        set_args(ks, 0, ntd_yk_, m == 1 ? ntd_y1_ : ntd_yv_, nkv, L.kx_norm, P0, eps, base, L.kc, L.vc, cap);
        ink_rung("ntd_kv_store", ks, (size_t)m * dsp_HKV_, hp.head_dim);
      }
    }
    ntd_mix(3, ntd_snorm_, r0 + n - 1, 1, dsp_feat_);
    dsp_cn_ = p0 + n;
  }
  cl_mem ntd_y1_ = nullptr;  // (one row's V in ntd_y_)
  void ntd_in(const char* name, const std::string& more, cl_mem add, cl_mem w, cl_mem st) {
    cl_kernel k = kernel("nt", "-DND" + more, "nd_in");
    float eps = dsp_eps_, ee = hp.eps;
    set_args(k, 0, dsp_x_, add, w, ntd_a_, eps, dsp_u_, ink_tok_norm_, ntd_bias_, st, ee);
    size_t g[1] = {36 * 16};
    run(name, k, 1, g, g);
  }
  // The head's 4-bit rows and its few plain ones (32,768 common tokens and the special ones: what the draft head was
  // made to guess) on dsp_x_, and the best of them
  int ntd_best_token(float& p) {  // (p: its probability among those rows)
    const bool b3 = nt_sw("ARC_NT_DROWS", 1) != 0;  // (1: the 3-bit rows too, 65,536 less common tokens)
    if (!ntd_hdesc_) {
      std::vector<int32_t> v = nt_head_desc_, d;
      for (size_t i = 0; i < v.size(); i += 8)
        if (v[i + 2] != 3 || b3) d.insert(d.end(), v.begin() + i, v.begin() + i + 8), ntd_hblocks_ += v[i + 6],
            ++ntd_hnm_;
      ntd_hdesc_ = buf(d.size() * 4, d.data());
    }
    nt_in("ntd_head_in", nt_head_, {dsp_x_, nullptr, nullptr}, {dsp_onorm_, nullptr, nullptr}, 1);
    // (ARC_NT_DPICK=N, 0: off: first a rough score from N of the 18 groups of columns, which the rotation makes a fair
    //  sample of a row, then the best ntd_nb blocks of 32 rows in full. A best token missed is a guess lost, no more)
    const int pick = std::clamp(nt_sw("ARC_NT_DPICK", 6), 0, hp.n_embd / 128), nb = std::clamp(nt_sw("ARC_NT_DBLK", 64),
        16, 1024) / 16 * 16;
    if (!ntd_pick_) ntd_pick_ = buf((size_t)ntd_hblocks_ * 4), ntd_list_ = buf((size_t)1025 * 4);
    fill(ntd_best_, 16);
    std::array<float, 4> lev = {nt_lev_[0], nt_lev_[1], nt_lev_[2], 0};
    int K = hp.n_embd, nm = ntd_hnm_, oo = 0, nv = ink_.nv;
    auto rows = [&](const char* name, const std::string& form, cl_mem out, int blocks, bool list) {
      cl_kernel k = kernel("nt", std::string("-DNF_MV -DNF_B4") + (b3 ? " -DNF_B3" : "") + " -DKS=1 -DHEAD="
          + flt_def(hp.softcap) + form + nt_poly(), "nf_mv");
      set_args(k, 0, nt_head_.data, nt_head_.scale, nt_nf_tab_, ntd_hdesc_, nt_naq_, nt_nasc_, nt_lc_, out, K, nm, lev,
          nt_head_tok_, oo, nv);
      if (list) set_args(k, 14, ntd_list_);
      size_t gws[1] = {(size_t)(blocks + 15) / 16 * 512}, lws[1] = {512};
      run(name, k, 1, gws, lws);
    };
    if (!pick) {
      rows("ntd_head", " -DNF_ARG", ntd_best_, ntd_hblocks_, false);
    } else {
      rows("ntd_head", " -DNF_PICK=" + std::to_string(pick), ntd_pick_, ntd_hblocks_, false);
      cl_kernel k = kernel("nt", "-DND", "nd_select");
      set_args(k, 0, ntd_pick_, ntd_hblocks_, ntd_list_, nb);
      size_t g[1] = {256};
      run("ntd_select", k, 1, g, g);
      rows("ntd_head_best", " -DNF_ARG -DNF_LIST", ntd_best_, nb, true);
    }
    struct { uint64_t best; float sum, pad; } r{};
    CL_CHECK(clEnqueueReadBuffer(cl_.queue, ntd_best_, CL_TRUE, 0, 16, &r, 0, nullptr, nullptr));
    uint32_t key = (uint32_t)(r.best >> 32);
    key = key & 0x80000000u ? key ^ 0x80000000u : ~key;
    float v;
    memcpy(&v, &key, 4);
    p = std::exp(hp.softcap * std::tanh(v / hp.softcap)) / std::max(r.sum, 1e-30f);
    return std::clamp((int)(0xFFFFFFFFu - (uint32_t)r.best), 0, ink_.nv - 1);
  }
  // A guess is worth checking while all guesses up to it are right with a probability of at least this: a further row
  // costs a check ~7 ms, a token's worth of plain time a third of that
  float ntd_conf() const { return nt_sw("ARC_NT_DCONF", 40) / 100.0f; }
  std::vector<int> ntd_draft_fast(int tok, int max_drafts, const std::vector<int>* hist) {
    const int E = hp.n_embd;
    max_drafts = std::clamp(max_drafts, 1, std::min(dsp_B_ - 1, std::max(1, ctx - pos - 1)));
    float eps = dsp_eps_, base = dsp_base_;
    std::vector<int> drafts;
    const float conf = ntd_conf();
    float all = 1.0f;
    // (text that repeats, as an edit's old text: where the last tokens stood before, the ones that followed are guesses
    //  that cost nothing. Over 1,980 answers' tokens the next one was right after a repetition of 16 - 23 tokens in 97
    //  %, all of the next 6 in 76 %, after 40 in 99 and 95 %; after 8 - 11 in 83 and 38 %, where the head is better.
    //  ARC_NT_COPY: the shortest one used, 0 none)
    if (!draft_hint.empty()) {
      std::vector<int> d = std::move(draft_hint);
      draft_hint.clear();
      if ((int)d.size() > max_drafts) d.resize(max_drafts);
      copy_used_ = true;
      return d;
    }
    if (const int least = nt_sw("ARC_NT_COPY", 16); hist && least > 0) {
      std::vector<int> rep;
      if (ntd_repeat(*hist, tok, max_drafts, rep) >= least) {
        copy_used_ = true;
        return rep;
      }
    }
    for (int s = 0; s < max_drafts; ++s) {
      nt_embed(s ? drafts.back() : tok, ntd_host_.data());
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_u_, CL_TRUE, 0, (size_t)E * 4, ntd_host_.data(), 0, nullptr,
          nullptr));
      for (int il = 0; il < 3; ++il) {
        const DspLayer& L = dsp_l_[il];
        const NtdLayer& X = ntd_l_[il];
        if (il == 0) ntd_in("ntd_in", s ? " -DFIRST -DNEXT" : " -DFIRST", ink_dummy_, L.attn_norm, s ? ntd_rnorm_
            : dsp_feat_);
        else ntd_in("ntd_in", "", ntd_y_, L.attn_norm, ink_dummy_);
        nt_nf("ntd_qkv", X.qkv, true, ntd_y_, 1, ntd_a_);
        {
          cl_kernel k = kernel("nt", "-DND", "nd_attn");
          int p = pos + s, cap = L.cap, lo = std::max(0, p + 1 - L.win);
          set_args(k, 0, ntd_y_, L.q_norm, L.k_norm, p, base, eps, L.kc, L.vc, cap, lo, ntd_a_);
          size_t g[1] = {8 * 32 * 16}, l[1] = {32 * 16};
          run("ntd_attn", k, 1, g, l);
        }
        nt_nf("ntd_o", X.o, true, ntd_y_, 1, ntd_a_);
        ntd_in("ntd_in", "", ntd_y_, L.ffn_norm, ink_dummy_);
        nt_nf("ntd_gu", X.gu, true, ntd_y_, 1, ntd_a_);
        {
          cl_kernel k = kernel("nt", "-DND", "nd_act");
          int F = dsp_F_;
          set_args(k, 0, ntd_y_, ntd_a_, F);
          ink_run1("ntd_act", k, F);
        }
        nt_nf("ntd_down", X.dn, true, ntd_y_, 1, ntd_a_);
      }
      ntd_in("ntd_in", " -DLAST", ntd_y_, ink_dummy_, ink_dummy_);
      float p = 1.0f;
      const int t = ntd_best_token(p);
      all *= p;

      if (all < conf) break;
      drafts.push_back(t);
    }
    dsp_oracle(drafts);
    collect_profile();
    return drafts;
  }
