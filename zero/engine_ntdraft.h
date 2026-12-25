// A part of class Engine (zero/engine.h), included inside the class body after engine_dspark.h, not a header of its own:
// Neutrino-2's draft head (FermionResearch/Neutrino-2-Draft), from a GGUF of tools/convert_neutrino.cpp --draft. Three
// transformer layers that guess the next tokens one after another; the model then checks them all in one pass
// (docs/neutrino2.md "The draft head"). The graph follows the open port's (danslo/neutrino2-vulkan, draft-head.patch):
//  - of every token the model has processed the head gets four states: the stream after layer visits 17, 29 and 41 (the
//    ends of the loop's passes) and the output norm's result, each RMS-normed. Each draft layer mixes them with weights
//    of its own per channel and keeps their K and V as its context; a fourth mix, of the last token, is the first step's
//    state;
//  - a step's input is the token's embedding, normed as the model does it, plus a bias, plus the state; its output goes
//    through the model's own head to the next token, and normed another way it is the next step's state.
// It runs through DSpark's hooks (engine_dspark.h: dsp_verify, the convolutions' saved inputs, the snapshots): dsp_ is set
// too, ntd_ says which drafter it is.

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
    if (d.get_int("neutrino.layout", 0) != neutrino::kLayout || I("block_count") != 3 || I("embedding_length") != E || !win || win->size() != 3 ||
        !taps || *taps != std::vector<int64_t>{17, 29, 41, 48} || ink_visits() != 48 || mix.nelements() != (uint64_t)16 * E || hp.head_dim != 128)
      throw std::runtime_error(path + " does not match this model or this version (convert it again: convert_neutrino --draft)");
    dsp_H_ = 24, dsp_HKV_ = 8, dsp_F_ = I("feed_forward_length"), dsp_R_ = 1, dsp_B_ = 8;
    dsp_eps_ = (float)d.get_float("neutrino2_draft.rms_norm_eps", 1e-6), dsp_base_ = (float)d.get_float("neutrino2_draft.rope.freq_base", 1e6);
    dsp_nvis_ = ink_visits();
    for (int64_t w : *win) dsp_win_ = std::max(dsp_win_, (int)w);
    for (int64_t t : *taps) dsp_taps_.push_back((int)t);
    auto f32 = [&](const char* n) {
      const GgufTensor& t = d.get(n);
      if (t.type != GGML_F32) throw std::runtime_error(path + ": unexpected type of " + n);
      return buf(t.nbytes, t.data);
    };
    ntd_mix_ = f32("ctx_mix"), ntd_bias_ = f32("step_bias"), ntd_snorm_ = f32("state_norm"), ntd_rnorm_ = f32("rec_norm"), dsp_onorm_ = f32("output_norm");
    // the matrices as Q8_0 rows, and the norms under the names dsp_load_layers asks for
    std::vector<float> lev(16);
    memcpy(lev.data(), d.get("neutrino.levels_4").data, 64);
    auto list = [&](GgufTensor t) { d.tensor_index[t.name] = d.tensors.size(), d.tensors.push_back(std::move(t)); };
    for (int il = 0; il < 3; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_output", "attn_k_ctx", "attn_v_ctx", "ffn_gate", "ffn_up", "ffn_down"}) {
        const GgufTensor q = d.get(p + n + ".nf_data"), s = d.get(p + n + ".nf_scale");
        const int K = (int)q.dims[1] * 4, N = (int)q.dims[2] * 32;
        if (q.type != GGML_I16 || s.type != GGML_F16 || (int)s.dims[1] * 128 != K) throw std::runtime_error(path + ": unexpected shape of " + p + n);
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
        t.name = p + n + ".weight", t.type = GGML_Q8_0, t.dims = {(uint64_t)K, (uint64_t)N}, t.nbytes = ntd_plain_.back().size(), t.data = out;
        list(std::move(t));
      }
      for (const char* n : {"attn_norm", "ffn_norm", "ctx_norm", "attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"}) {
        GgufTensor t = d.get(p + n);
        t.name += ".weight";
        list(std::move(t));
      }
    }
    dsp_load_layers(path, 3, {1, 1, 1}, "ctx_norm.weight");
    for (int il = 0; il < 3; ++il) dsp_l_[il].win = (int)(*win)[il];
    has_mtp = dsp_ = ntd_ = true;
    clFinish(cl_.queue);
    ntd_plain_.clear();
    ntd_host_.resize(E);
    LOG_INF("Neutrino-2's draft head: 3 layers, windows of %d, %d and %d tokens, %d drafts a step\n", (int)(*win)[0], (int)(*win)[1], (int)(*win)[2],
            opt.mtp_drafts > 0 ? opt.mtp_drafts : dsp_drafts_default());
  }
  // the stream as a pass of the loop leaves it (after visit v)
  void ntd_tap(int v, int T) {
    for (size_t j = 0; j + 1 < dsp_taps_.size(); ++j)
      if (dsp_taps_[j] == v) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, ink_cur_, dsp_tapsub_[j], 0, 0, (size_t)T * hp.n_embd * 4, 0, nullptr, nullptr));
  }
  // a mix of the four states of m rows from r0 on, normed, into out (which: a layer's, or 3 the first step's state)
  void ntd_mix(int which, cl_mem w, int r0, int m, cl_mem out) {
    cl_kernel k = kernel("nt", "", "ntd_mix");
    int64_t ts = (int64_t)max_chunk * hp.n_embd;
    int E = hp.n_embd;
    float eps = dsp_eps_;
    set_args(k, 0, dsp_tap_, ts, r0, ntd_mix_, which, w, out, E, eps);
    size_t g[2] = {256, (size_t)m}, l[2] = {256, 1};
    run("ntd_mix", k, 2, g, l);
  }
  // rows r0 .. r0 + n - 1 of the states (positions p0 ..) into the layers' context, and the last one's as the next
  // draft's first state (as dsp_commit)
  void ntd_commit(int r0, int n, int p0) {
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
  std::vector<int> ntd_draft(int tok, int max_drafts) {
    const int E = hp.n_embd, D = hp.head_dim, QW = dsp_H_ * D, KG = dsp_HKV_ * D, F = dsp_F_, saved = cur_T_;
    max_drafts = std::clamp(max_drafts, 1, std::min(dsp_B_ - 1, std::max(1, ctx - pos - 1)));
    float eps = dsp_eps_, base = dsp_base_;
    std::vector<int> drafts;
    cl_kernel kq = ink_k("dsp_qk"), ka = ink_k("dsp_attn"), ks = ink_k("dsp_kv_store");
    cur_T_ = 1;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, dsp_feat_, dsp_u_, 0, 0, (size_t)E * 4, 0, nullptr, nullptr));  // (the state)
    for (int s = 0; s < max_drafts; ++s) {
      nt_embed(s ? drafts.back() : tok, ntd_host_.data());
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, dsp_x_, CL_TRUE, 0, (size_t)E * 4, ntd_host_.data(), 0, nullptr, nullptr));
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
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, logits_, CL_TRUE, 0, (size_t)ink_.nv * 4, dsp_lg_.data(), 0, nullptr, nullptr));
      drafts.push_back((int)logit_scan::first_max(dsp_lg_.data(), ink_.nv));
    }
    cur_T_ = saved;
    dsp_oracle(drafts);
    collect_profile();
    return drafts;
  }
