// A part of class Engine (zero/engine.h), included inside the class body after engine_inkling.h, not a header of its own:
// Neutrino-2, Fermion Research's compressed Inkling 2 Mini, from a GGUF of tools/convert_neutrino.cpp (docs/neutrino2.md).
// The network is Inkling 2's and runs through engine_inkling.h; what differs is how the weights are stored:
//  - the experts: trellis codes of 1 to 2 bits a weight, a rate per expert, stored rotated. All of them stay on the GPU as
//    the file has them (4.1 GB): no expert file, no expert cache. nt_moe runs a layer's (zero/kernels/neutrino.cl);
//  - the attention and the output head: levels of 3 to 5 bits and trellis rows, stored rotated. For now decoded at load
//    to Q8_0, so Inkling's own kernels run them (nt_expand);
//  - the token embedding: a token's row decoded on the CPU when it is read (nt_embed).
// Hooks outside this file, each under nt_: load_hparams_inkling, load_weights_inkling, alloc_inkling, ink_reset, ink_layer
// (engine_inkling.h), load_weights (engine_load.h), embed (engine.h), kernel (engine_setup.h).

  struct NtMat {     // one side (gate / up, or down) of a layer's experts
    cl_mem data = nullptr, scale = nullptr, tab = nullptr, rot = nullptr;  // (words; f16 a row; per expert first / rate; rotation)
    int tpr = 0;     // tiles of 576 weights a row
  };
  struct NtLayer { NtMat gu, dn; };
  std::unique_ptr<neutrino::Reader> nt_;  // (set: this file is Neutrino-2)
  std::vector<NtLayer> ntl_;
  struct NtFree { void operator()(uint8_t* p) const { free(p); } };
  std::unique_ptr<uint8_t, NtFree> nt_plain_;  // (the Q8_0 rows of nt_expand, until they are on the GPU)
  neutrino::Rotation nt_emb_rot_;
  std::string nt_src_;       // (kernels/neutrino.cl, read at its first kernel)
  cl_mem nt_book_ = nullptr;  // the experts' codebook
  cl_mem nt_aq_ = nullptr, nt_asc_ = nullptr;  // the turned FFN input: int8 rows, a scale a row
  cl_mem nt_sexp_ = nullptr;  // slot -> expert
  cl_mem nt_sum1_ = nullptr;  // passes of up to kNtFew rows: the integer sums, zero between launches
  static constexpr int kNtFew = 8;
  int nt_groups_ = 0;         // nt_mv's work-groups: two a Xe-core
  size_t nt_sum_words() const { return (size_t)std::max(2 * hp.n_ff_exp, hp.n_embd); }  // (a slot's row)

  static size_t nt_q8_bytes(int K) { return (size_t)K / 32 * 34; }
  struct NtPlain { std::string name; int N, K; size_t off; };  // (a tensor nt_expand writes)
  std::vector<NtPlain> nt_plains_;

  // The file recognized, its shapes checked, and the tensors Inkling's loader asks for added to the file's list, with
  // room for their Q8_0 rows (load_hparams_inkling, before anything keeps a pointer to a tensor)
  void nt_open() {
    if (!f_.has("neutrino.layout")) return;
    nt_ = std::make_unique<neutrino::Reader>(f_);  // (another layout: its message says to convert again)
    if (!opt.dspark.empty()) throw std::runtime_error("Neutrino-2: drafting with --dspark is not supported yet");
    const int E = hp.n_embd, F = hp.n_ff_exp, NE = hp.n_expert, HD = hp.n_head * hp.head_dim, KG = hp.n_head_kv * hp.head_dim;
    nt_emb_rot_ = nt_->rotation("token_embd");
    for (int il = 0; il < hp.n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      for (int side = 0; side < 2; ++side) {
        const std::string s = p + (side ? "ffn_down_exps" : "ffn_gate_up_exps");
        const neutrino::Rotation r = nt_->rotation(s);
        const GgufTensor &sc = f_.get(s + ".tc_scale"), &ix = f_.get(s + ".tc_index"), &d = f_.get(s + ".tc_data");
        const int K = side ? F : E, N = side ? E : 2 * F;
        if (r.n != K || r.nq != 9 || r.nh != (side ? 128 : 256) || K % neutrino::kTile || N % neutrino::kTileRows ||
            sc.type != GGML_F16 || sc.nelements() != (uint64_t)N * NE || ix.type != GGML_I32 ||
            ix.nelements() != (uint64_t)2 * NE || d.type != GGML_I16)
          throw std::runtime_error("Neutrino-2: unexpected shape of " + s);
        for (int e = 0; e < NE; ++e) {  // (the kernels trust these: each expert inside the tensor)
          int32_t v[2];
          memcpy(v, ix.data + (size_t)e * 8, 8);
          neutrino::check_rate(v[1]);
          if (v[0] < 0 || v[0] % neutrino::kTileRows ||
              (uint64_t)v[0] + (uint64_t)N * (K / neutrino::kTile) * neutrino::tile_words(v[1]) > d.nelements())
            throw std::runtime_error("Neutrino-2: " + s + ": expert " + std::to_string(e) + " out of range");
        }
      }
    }
    size_t off = 0;
    auto add = [&](const std::string& name, int N, int K) {
      nt_plains_.push_back({name, N, K, off});
      off += (N * nt_q8_bytes(K) + 63) / 64 * 64;
    };
    add("output.weight", hp.n_vocab, E);
    for (int il = 0; il < hp.n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      add(p + "attn_q.weight", HD, E), add(p + "attn_k.weight", KG, E), add(p + "attn_v.weight", KG, E);
      add(p + "attn_gate.weight", HD, E), add(p + "attn_rel.weight", ink_.nrel * hp.n_head, E);
      add(p + "attn_output.weight", E, HD);
    }
    // (calloc: pages the system hands out when first written, so a dry run, which writes none, takes no RAM)
    nt_plain_.reset((uint8_t*)calloc(off, 1));
    if (!nt_plain_) throw std::runtime_error("Neutrino-2: out of memory");
    auto list = [&](const std::string& name, int N, int K, const uint8_t* data) {
      if (f_.find(name)) throw std::runtime_error("Neutrino-2: " + name + " in the file already");
      GgufTensor t;
      t.name = name, t.type = GGML_Q8_0, t.dims = {(uint64_t)K, (uint64_t)N}, t.nbytes = N * nt_q8_bytes(K), t.data = data;
      f_.tensor_index[name] = f_.tensors.size();
      f_.tensors.push_back(std::move(t));
    };
    for (const NtPlain& t : nt_plains_) list(t.name, t.N, t.K, nt_plain_.get() + t.off);
    list("token_embd.weight", hp.n_vocab, E, nullptr);  // (its shape only: nt_embed reads the rows)
  }

  // The attention's matrices and the head as Q8_0 rows, the rotation undone (load_weights; 0.6 % error a weight at most)
  void nt_expand() {
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    std::mutex mu;
    for (const NtPlain& t : nt_plains_) {
      const std::string base = t.name.substr(0, t.name.size() - 7);  // (without .weight)
      const bool head = base == "output", out = base.size() > 12 && base.compare(base.size() - 11, 11, "attn_output") == 0;
      const neutrino::Rotation rot = nt_->rotation(head ? base : base.substr(0, base.find('.', 4) + 1) + (out ? "attn_out" : "attn_in"));
      if (rot.n != t.K) throw std::runtime_error("Neutrino-2: unexpected rotation of " + t.name);
      const size_t rb = nt_q8_bytes(t.K);
      uint8_t* dst = nt_plain_.get() + t.off;
#pragma omp parallel for schedule(dynamic, 1)
      for (int b = 0; b < (t.N + 63) / 64; ++b) {
        try {  // (no exception may leave the parallel region)
          std::vector<float> x(t.K);
          for (int i = b * 64; i < std::min(t.N, (b + 1) * 64); ++i) {
            if (!head) nt_->attn_row(base, i, rot, x.data());
            else if (i < ink_.nv) nt_->vocab_row(base, i, rot, x.data());
            else break;  // (the rows past the vocabulary: zero as they are)
            memcpy(dst + i * rb, quantize_rows_q8_0(x.data(), 1, t.K).data(), rb);
          }
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> g(mu);
          err = e.what();
        }
      }
      if (!err.empty()) throw std::runtime_error(err);
    }
    LOG_INF("inferzero: Neutrino-2: attention and output head decoded to Q8_0 in %.1f s\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  // (their rows are on the GPU: the RAM back. The tensors stay listed, without data)
  void nt_expand_done() {
    for (const NtPlain& t : nt_plains_) f_.tensors[f_.tensor_index.at(t.name)].data = nullptr;
    nt_plain_.reset();
  }
  void nt_embed(int token, float* out) const {
    if (token < ink_.nv) nt_->vocab_row("token_embd", token, nt_emb_rot_, out);
    else memset(out, 0, (size_t)hp.n_embd * 4);  // (a row of the original's padding)
  }

  // a rotation for the kernels: the signs, a bit a column, then Q
  cl_mem nt_rot_buf(const neutrino::Rotation& r) {
    std::vector<uint32_t> v((size_t)r.n / 32 + r.q.size(), 0);
    for (int i = 0; i < r.n; ++i)
      if (r.sign[i] < 0) v[i / 32] |= 1u << (i % 32);
    memcpy(v.data() + r.n / 32, r.q.data(), r.q.size() * 4);
    return buf(v.size() * 4, v.data());
  }
  void nt_load_layer(int il) {
    ntl_.resize(hp.n_layer);
    for (int side = 0; side < 2; ++side) {
      const std::string s = "blk." + std::to_string(il) + (side ? ".ffn_down_exps" : ".ffn_gate_up_exps");
      NtMat& m = side ? ntl_[il].dn : ntl_[il].gu;
      m.tpr = (side ? hp.n_ff_exp : hp.n_embd) / neutrino::kTile;
      const GgufTensor &d = f_.get(s + ".tc_data"), &sc = f_.get(s + ".tc_scale"), &ix = f_.get(s + ".tc_index");
      m.data = buf(d.nbytes, d.data);
      loadp::add((double)d.nbytes);
      m.scale = buf(sc.nbytes, sc.data);
      std::vector<int32_t> tab(2 * (size_t)hp.n_expert);
      memcpy(tab.data(), ix.data, tab.size() * 4);
      for (int e = 0; e < hp.n_expert; ++e) tab[2 * e] /= neutrino::kTileRows;
      m.tab = buf(tab.size() * 4, tab.data());
      m.rot = nt_rot_buf(nt_->rotation(s));
    }
  }
  void nt_alloc() {
    const size_t M = max_chunk, S = M * hp.n_expert_used;
    nt_book_ = buf(4096, f_.get("neutrino.expert_codebook").data);
    nt_aq_ = buf(M * hp.n_embd);
    nt_asc_ = buf(M * 4);
    nt_sexp_ = buf(S * 4);
    nt_sum1_ = buf((size_t)kNtFew * hp.n_expert_used * nt_sum_words() * 4);
    uint32_t slm = 0, wg = 0;
    zrt::group_limits(zrt::D(), slm, wg);
    if (!opt.dry && (slm < 65536 || wg < 1024))
      throw std::runtime_error("Neutrino-2: this GPU gives a work-group " + std::to_string(slm / 1024) + " KiB of local memory and " +
                               std::to_string(wg) + " work-items (64 KiB and 1,024 needed)");
    ze_device_properties_t dp{};
    dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
    ZE_CHECK(zeDeviceGetProperties(zrt::D().dev, &dp));
    nt_groups_ = 2 * std::max(1, (int)(dp.numSlices * dp.numSubslicesPerSlice));
  }
  void nt_reset() { fill(nt_sum1_, (size_t)kNtFew * hp.n_expert_used * nt_sum_words() * 4); }

  void nt_rot(cl_mem x, cl_mem rot, int nh, cl_mem aq, cl_mem asc, int T) {
    cl_kernel k = kernel("nt", "-DNH=" + std::to_string(nh), "nt_rot");
    set_args(k, 0, x, rot, aq, asc);
    size_t gws[2] = {9 * 16, (size_t)T}, lws[2] = {9 * 16, 1};
    run("nt_rot", k, 2, gws, lws);
  }
  // one side of the layer's experts over the token's (or the chunk's) tiles, into sum (zero before it)
  void nt_mv(const char* name, const NtMat& m, int N, int tm, cl_mem act, int by_slot, cl_mem sum) {
    cl_kernel k = kernel("nt", "-DNT_MV -DTM=" + std::to_string(tm), "nt_mv");
    int NN = N, tpr = m.tpr, bs = by_slot;
    set_args(k, 0, m.data, m.tab, nt_book_, mtiles_, stok_, act, bs, sum, nt_sexp_, NN, tpr);
    size_t gws[1] = {(size_t)nt_groups_ * 1024}, lws[1] = {1024};
    run(name, k, 1, gws, lws);
  }

  // A layer's experts on the FFN's normed input ink_xm_ and the router's logits ink_rl_. One token: the output's
  // convolution and the residual too, and true returned (ink_layer has nothing left to do); several: the output in ink_mo_
  bool nt_moe(int ip, int T) {
    const InkLayer& L = inkl_[ip];
    const NtLayer& X = ntl_[ip];
    const int E = hp.n_embd, F = hp.n_ff_exp, NU = hp.n_expert_used, NE = hp.n_expert, n = T * NU;
    const int tm = T == 1 ? 1 : T <= 4 ? 4 : 8;
    // the routing, moe.cl as every MoE model's (engine_moe.h layer_moe)
    const std::string rd = "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(NE) + " -DNU=" + std::to_string(NU) + " -DTM=" +
                           std::to_string(tm) + ink_route_defs();
    if (T == 1) {
      cl_kernel k = kernel("moe", rd, "moe_route1");
      set_args(k, 0, ink_rl_, sgate_, mtiles_, stok_, swt_, minv_, ink_esc_dn(ip), ink_ebias(ip));
      size_t g1 = 16, l1 = 16;
      run("moe_route", k, 1, &g1, &l1);
    } else {
      cl_kernel k = kernel("moe", rd, "moe_route");
      int ld = NE, TT = T, nn = n;
      set_args(k, 0, ink_rl_, ld, TT, mids_, mwts_, sgate_, mcount_, ink_esc_dn(ip), ink_ebias(ip));
      size_t gws[2] = {16, (size_t)T}, lws[2] = {16, 1};
      run("moe_route", k, 2, gws, lws);
      cl_kernel k2 = kernel("moe", rd, "moe_scan");
      set_args(k2, 0, mcount_, moffs_, mcursor_, mtiles_, mtstart_);
      size_t g1 = NE, l1 = NE;
      run("moe_scan", k2, 1, &g1, &l1);
      cl_kernel k3 = kernel("moe", rd, "moe_scatter");
      set_args(k3, 0, mids_, mwts_, nn, mcursor_, stok_, swt_, minv_);
      size_t g3 = ((size_t)n + 255) / 256 * 256, l3 = 256;
      run("moe_scatter", k3, 1, &g3, &l3);
    }
    // (few rows: sums of their own, which every layer leaves at zero. A chunk's would take 9 KB a slot more, so they
    //  share my_ with the attention's rows and are zeroed first)
    const bool few = T <= kNtFew;
    cl_mem sum = few ? nt_sum1_ : my_;
    if (!few) zero_k(sum, (size_t)n * nt_sum_words() * 4, "Neutrino-2: the experts' sums");
    nt_rot(ink_xm_, X.gu.rot, 256, nt_aq_, nt_asc_, T);
    nt_mv("nt_gateup", X.gu, 2 * F, tm, nt_aq_, 0, sum);
    const std::string nu = " -DNU=" + std::to_string(NU);
    {
      cl_kernel k = kernel("nt", "-DNH=128 -DSITU_B=" + flt_def(ink_.situ_b) + " -DSITU_LB=" + flt_def(ink_.situ_lb), "nt_act");
      set_args(k, 0, sum, nt_sexp_, stok_, X.gu.scale, nt_asc_, ink_esc_gu(ip), X.dn.rot, mhq_, mhsc_);
      size_t gws[2] = {9 * 16, (size_t)n}, lws[2] = {9 * 16, 1};
      run("nt_act", k, 2, gws, lws);
    }
    nt_mv("nt_down", X.dn, E, tm, mhq_, 1, sum);
    if (T == 1) {
      cl_kernel k = kernel("nt", "-DNH=256" + nu, "nt_out1");
      int C = E, NC = ink_.nc;
      float cs = 1.0f / std::sqrt((float)(NC + 1));
      set_args(k, 0, sum, nt_sexp_, swt_, mhsc_, X.dn.scale, ink_mo_, L.ffn_conv, nt_conv_, ink_cur_, C, NC, cs);
      ink_run1("nt_out", k, E);
      return true;
    }
    cl_kernel k = kernel("nt", "-DNH=256" + nu, "nt_sum");
    int C = E, clear = few;
    set_args(k, 0, sum, nt_sexp_, swt_, mhsc_, X.dn.scale, minv_, ink_mo_, C, clear);
    size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};
    run("nt_out", k, 2, gws, lws);
    return false;
  }
  cl_mem nt_conv_ = nullptr;  // (the visit's FFN convolution state: set by ink_layer before nt_moe)

  // ARC_NT_CHECK=N or N@P, a debug check: the experts' output of N layer visits (from the first pass that reaches position
  // P), a pass's first, middle and last row, against the CPU decoder in f32 (neutrino::Reader): each row's relative
  // error, a line a row. The int8 activations leave about 1 %
  int nt_checks_ = -1, nt_check_from_ = 0;
  void nt_check(int ip, int T) {
    if (nt_checks_ < 0) {
      const char* v = getenv("ARC_NT_CHECK");
      nt_checks_ = v ? std::max(0, atoi(v)) : 0;
      if (const char* a = v ? strchr(v, '@') : nullptr) nt_check_from_ = atoi(a + 1);
    }
    if (nt_checks_ <= 0 || pos + T <= nt_check_from_) return;
    --nt_checks_;
    const int E = hp.n_embd, F = hp.n_ff_exp, NU = hp.n_expert_used;
    std::vector<int> pick = {0, cur_T_ / 2, cur_T_ - 1};
    pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
    auto rd = [&](cl_mem b, size_t bytes, void* p) { CL_CHECK(clEnqueueReadBuffer(cl_.queue, b, CL_TRUE, 0, bytes, p, 0, nullptr, nullptr)); };
    std::vector<float> x((size_t)T * E), mo(x.size()), wt((size_t)T * NU), eg(hp.n_expert);
    std::vector<int32_t> inv((size_t)T * NU), sexp((size_t)T * NU);
    rd(ink_xm_, x.size() * 4, x.data()), rd(ink_mo_, mo.size() * 4, mo.data()), rd(swt_, wt.size() * 4, wt.data());
    rd(minv_, inv.size() * 4, inv.data()), rd(nt_sexp_, sexp.size() * 4, sexp.data()), rd(ink_esc_gu(ip), eg.size() * 4, eg.data());
    const std::string p = "blk." + std::to_string(ip) + ".";
    const neutrino::Rotation ru = nt_->rotation(p + "ffn_gate_up_exps"), rn = nt_->rotation(p + "ffn_down_exps");
    for (int t : pick) {
      std::vector<double> ref(E, 0.0);
      for (int k = 0; k < NU; ++k) {
        const int s = inv[(size_t)t * NU + k], e = sexp[s];
        std::vector<float> g(2 * (size_t)F), h(F), o(E);
        auto mul = [&](const std::string& m, const neutrino::Rotation& r, int N, const float* in, float* out) {
#pragma omp parallel for schedule(static)
          for (int i = 0; i < N; ++i) {
            std::vector<float> w(r.n);
            nt_->expert_row(m, e, i, r, w.data());
            double d = 0;
            for (int j = 0; j < r.n; ++j) d += (double)w[j] * in[j];
            out[i] = (float)d;
          }
        };
        mul(p + "ffn_gate_up_exps", ru, 2 * F, &x[(size_t)t * E], g.data());
        const float b = ink_.situ_b, lb = ink_.situ_lb;
        for (int i = 0; i < F; ++i) {
          const float gi = g[i] * eg[e], u = g[F + i] * eg[e];
          h[i] = b * std::tanh(gi / b) / (1.0f + std::exp(-gi)) * (lb > 0 ? lb * std::tanh(u / lb) : u);
        }
        mul(p + "ffn_down_exps", rn, E, h.data(), o.data());
        for (int i = 0; i < E; ++i) ref[i] += (double)wt[s] * o[i];
      }
      double ee = 0, rr = 0;
      for (int i = 0; i < E; ++i) ee += std::pow(mo[(size_t)t * E + i] - ref[i], 2), rr += ref[i] * ref[i];
      LOG_INF("ARC_NT_CHECK: layer %d, token %d of %d at %d: experts %d %d %d ..., error %.3f %% of the output\n", ip, t, T, pos,
              sexp[inv[(size_t)t * NU]], sexp[inv[(size_t)t * NU + 1]], sexp[inv[(size_t)t * NU + 2]], 100 * std::sqrt(ee / rr));
    }
  }
