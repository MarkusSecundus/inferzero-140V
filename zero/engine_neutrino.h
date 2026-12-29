// A part of class Engine (zero/engine.h), included inside the class body after engine_inkling.h, not a header of its
// own: Neutrino-2, Fermion Research's compressed Inkling 2 Mini, from a GGUF of tools/convert_neutrino.cpp
// (docs/neutrino2.md). The network is Inkling 2's and runs through engine_inkling.h; what differs is how the weights
//  are stored:
//  - the experts: trellis codes of 1 to 2 bits a weight, a rate per expert, stored rotated. All of them stay on the GPU
//    as the file has them (4.1 GB): no expert file, no expert cache. nt_moe runs a layer's (zero/kernels/neutrino.cl);
//  - the attention and the output head: levels of 3 to 5 bits and trellis rows, stored rotated. For now decoded at load
//    to Q8_0, so Inkling's own kernels run them (nt_expand);
//  - the token embedding: a token's row decoded on the CPU when it is read (nt_embed).
// Hooks outside this file, each under nt_: load_hparams_inkling, load_weights_inkling, alloc_inkling, ink_reset,
// ink_layer
// (engine_inkling.h), load_weights (engine_load.h), embed (engine.h), kernel (engine_setup.h).

  struct NtMat {     // one side (gate / up, or down) of a layer's experts
    // (words; f16 a row; per expert first / rate; rotation)
    cl_mem data = nullptr, scale = nullptr, tab = nullptr, rot = nullptr;
    int tpr = 0;     // tiles of 576 weights a row
  };
  struct NtLayer { NtMat gu, dn; };
  std::unique_ptr<neutrino::Reader> nt_;  // (set: this file is Neutrino-2)
  std::vector<NtLayer> ntl_;
  struct NtFree { void operator()(uint8_t* p) const { free(p); } };
  std::unique_ptr<uint8_t, NtFree> nt_plain_;  // (the Q8_0 rows of nt_expand, until they are on the GPU)
  neutrino::Rotation nt_emb_rot_;
  cl_mem nt_book_ = nullptr;  // the experts' codebook
  // the decoder of neutrino_x.cl can run here, with a table made of the codebook (nt_x_book)
  bool nt_x_ = false;
  cl_mem nt_xbook_ = nullptr, nt_xvoc_ = nullptr;
  cl_mem nt_aq_ = nullptr, nt_asc_ = nullptr;  // the turned FFN input: int8 rows, a scale a row
  cl_mem nt_sexp_ = nullptr;  // slot -> expert
  cl_mem nt_span_ = nullptr;  // slot -> its tile's first slot and slots (nt_gathert)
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

    const int E = hp.n_embd, F = hp.n_ff_exp, NE = hp.n_expert, HD = hp.n_head * hp.head_dim, KG = hp.n_head_kv
        * hp.head_dim;
    nt_emb_rot_ = nt_->rotation("token_embd");
    for (int il = 0; il < hp.n_layer; ++il) {
      const std::string p = "blk." + std::to_string(il) + ".";
      for (int side = 0; side < 2; ++side) {
        const std::string s = p + (side ? "ffn_down_exps" : "ffn_gate_up_exps");
        const neutrino::Rotation r = nt_->rotation(s);
        const GgufTensor &sc = f_.get(s + ".tc_scale"), &ix = f_.get(s + ".tc_index"), &d = f_.get(s + ".tc_data");
        const int K = side ? F : E, N = side ? E : 2 * F;
        if (r.n != K || r.nq != 9 || r.nh != (side ? 128 : 256) || K % neutrino::kTile || N % neutrino::kLanes ||
            sc.type != GGML_F16 || sc.nelements() != (uint64_t)N * NE || ix.type != GGML_I32 ||
            ix.nelements() != (uint64_t)2 * NE || d.type != GGML_I16)
          throw std::runtime_error("Neutrino-2: unexpected shape of " + s);
        for (int e = 0; e < NE; ++e) {  // (the kernels trust these: each expert inside the tensor)
          int32_t v[2];
          memcpy(v, ix.data + (size_t)e * 8, 8);
          neutrino::check_rate(v[1]);
          if (v[0] < 0 || v[0] % neutrino::kLanes ||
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
      t.name = name, t.type = GGML_Q8_0, t.dims = {(uint64_t)K, (uint64_t)N}, t.nbytes = N * nt_q8_bytes(K), t.data =
          data;
      f_.tensor_index[name] = f_.tensors.size();
      f_.tensors.push_back(std::move(t));
    };
    for (const NtPlain& t : nt_plains_) list(t.name, t.N, t.K, nt_plain_.get() + t.off);
    list("token_embd.weight", hp.n_vocab, E, nullptr);  // (its shape only: nt_embed reads the rows)
  }

  // The attention's matrices and the head as Q8_0 rows, the rotation undone (load_weights; 0.6 % error a weight at
  // most)
  void nt_expand() {
    const auto t0 = std::chrono::steady_clock::now();
    std::string err;
    std::mutex mu;
    for (const NtPlain& t : nt_plains_) {
      const std::string base = t.name.substr(0, t.name.size() - 7);  // (without .weight)
      const bool head = base == "output", out = base.size() > 12 && base.compare(base.size() - 11, 11, "attn_output") ==
          0;
      if (!head && nt_xw_on()) continue;  // (loaded in the turned space: nt_load_turned)
      const neutrino::Rotation rot = nt_->rotation(head ? base : base.substr(0, base.find('.', 4) + 1) + (out
          ? "attn_out" : "attn_in"));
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
  // ---- A prompt chunk's attention products in the turned space, as one token's (nt_nf): the inputs turned once make
  // int8 with one scale a row enough, so a product is one integer sum over all of K (gemm_xw.cl, 32 tokens x 64 outputs
  // a thread; 47 % of the matrix units' peak where the per-32 scales of gemm.cl allowed 28 %). The matrices are kept in
  // this form alone, not as Q8_0 too. ARC_NT_XW=0 (at load): Q8_0 and the shared layer's products
  // A prompt chunk's states between the products as halves (neutrino.cl HST): the stream, its blocks, the messages,
  // what the products give; set at the start of each pass. ARC_NT_HST=0: floats
  bool nt_h_ = false;
  bool nt_half_on(int T) {
    return nt_ && nt_ctl_on(T) && nt_convn_on(hp.n_embd, T) && nt_sw("ARC_NT_MIXN", 1) && nt_front_ok_
        && nts_[0].router_t.tw && cl_.xmx && !cl_.sg8 && nt_sw("ARC_NT_MM", 1) && !getenv("ARC_INK_DUMP") &&
           (!dsp_ || ntd_) && nt_sw("ARC_NT_HST", 1);
  }
  bool nt_hq_ = false;  // (queries, gates and the attention's outputs too: nt_attnp)
  std::string nt_hs() const { return nt_h_ ? " -DHST" : ""; }
  void nt_norm(cl_mem x, cl_mem w, cl_mem out, int T) {
    cl_kernel k = kernel("nt", "-DNH=256" + nt_hs(), "nt_norm");
    float eps = hp.eps;
    set_args(k, 0, x, w, out, eps);
    size_t gws[2] = {(size_t)hp.n_embd / 16, (size_t)T}, lws[2] = {(size_t)hp.n_embd / 16, 1};
    run("ink_rmsnorm", k, 2, gws, lws);
  }
  // A chunk's FFN input, normed and turned (int8, a scale a row), and the router on the same rows
  void nt_ffn_in(int ip, cl_mem x, cl_mem w, int T) {
    cl_kernel k = kernel("nt", "-DNH=256 -DROWSX -DNORM" + nt_hs(), "nt_in");
    cl_mem no = ink_dummy_;
    float eps = hp.eps;
    int xo = 0;
    set_args(k, 0, x, no, no, w, no, no, eps, ntl_[ip].gu.rot, nt_aq_, nt_asc_, no, no, no, xo);
    size_t gws[2] = {(size_t)hp.n_embd / 16, (size_t)T}, lws[2] = {(size_t)hp.n_embd / 16, 1};
    run("nt_rot", k, 2, gws, lws);
    nt_gemm_run("nt_router", nts_[ip].router_t, nt_aq_, nt_asc_, ink_rl_, T, 0);
  }
  int nt_xw_ = -1;
  bool nt_xw_on() {
    if (nt_xw_ < 0) {
      uint32_t slm = 0, wg = 0;
      nt_probe(slm, wg);
      nt_xw_ = nt_x_on() && cl_.block2d && hp.n_embd == 2304 && hp.head_dim * hp.n_head == 3072 && nt_kv8_wanted()
          && nt_sw("ARC_NT_XW", 1);
    }
    return nt_xw_ > 0;
  }
  // a matrix's turned rows (row(i, out)), int8 with a scale each, 16 rows side by side in words of 4 values; pad: rows
  // of zeros
  template <class Row> InkMat nt_tmat(int N, int K, int pad, Row&& row) {
    InkMat m;
    m.N = N + pad, m.K = K;
    if (opt.dry) {
      buf((size_t)m.N * K + 4096), buf((size_t)m.N * 4);
      return m;
    }
    std::vector<int8_t> w((size_t)m.N * K, 0);
    std::vector<float> s(m.N, 0.0f);
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < N; ++i) {
      std::vector<float> r(K);
      row(i, r.data());
      float mx = 0.0f;
      for (float v : r) mx = std::max(mx, std::fabs(v));
      s[i] = mx / 127.0f;
      const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
      int8_t* d = w.data() + (size_t)(i / 16) * 16 * K + i % 16 * 4;
      for (int j = 0; j < K; ++j) d[(size_t)(j / 4) * 64 + j % 4] = (int8_t)std::lrint(r[j] * inv);
    }
    w.resize(w.size() + 4096);  // (nt_pgemm asks for a kilobyte past the last row)
    m.tw = buf(w.size(), w.data()), m.ts = buf(s.size() * 4, s.data());
    return m;
  }
  void nt_load_turned(int il, InkLayer& L) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const int E = hp.n_embd, HD = hp.head_dim * hp.n_head, KG = hp.head_dim * hp.n_head_kv, H = hp.n_head;
    const neutrino::Rotation ri = nt_->rotation(p + "attn_in"), ro = nt_->rotation(p + "attn_out");
    auto levels = [&](const char* n, int N, int K, const neutrino::Rotation& r) {
      return nt_tmat(N, K, 0, [&, n](int i, float* out) {
        std::vector<float> x(K);
        nt_->attn_row(p + n, i, r, x.data()), r.apply(x.data(), out);
      });
    };
    auto plain = [&](const char* n, int N, int pad) {  // (stored as they are)
      const std::vector<float> v = opt.dry ? std::vector<float>() : nt_turned(p + n, N, ri);
      return nt_tmat(N, E, pad, [&](int i, float* out) { memcpy(out, v.data() + (size_t)i * E, (size_t)E * 4); });
    };
    L.q = levels("attn_q", HD, E, ri), L.gate = levels("attn_gate", HD, E, ri), L.rel = levels("attn_rel", ink_.nrel
        * H, E, ri);
    L.k = levels("attn_k", KG, E, ri), L.v = levels("attn_v", KG, E, ri), L.o = levels("attn_output", E, HD, ro);
    L.sink = plain("attn_sink_proj.weight", H, 32 - H);  // (its outputs 32 apart: nt_sst_)
    if (L.glob) L.kcp = plain("attn_k_conv_proj.weight", ink_.nc * hp.n_head_kv, 0), L.vcp =
        plain("attn_v_conv_proj.weight", ink_.nc * hp.n_head_kv, 0);
  }
  // (the turned rows of an input, their scales; whose they are)
  cl_mem nt_ga_ = nullptr, nt_gs_ = nullptr, nt_gx_ = nullptr;
  int nt_sst_ = 24;                                            // (how far apart the rows of ink_s_ lie)
  // T rows of x (w: normed with these weights) turned and int8: the input `as` of the products after it
  void nt_gin(cl_mem x, cl_mem w, cl_mem as, int K, int T) {
    if (!nt_ga_) throw std::logic_error("Neutrino-2: no room for a chunk's turned rows");
    const std::string d = K == hp.n_embd ? "-DNH=256 -DROWSX" + nt_hs() : "-DNQ=3 -DNH=1024 -DROWSX" + (nt_hq_ ? nt_hs()
        : std::string());
    cl_kernel k = kernel("nt", d + (w ? " -DNORM" : "") + (nt_pg_on() ? " -DPIECES" : ""), "nt_in");
    cl_mem no = ink_dummy_;
    float eps = hp.eps;
    int xo = 0;
    set_args(k, 0, x, no, no, w ? w : no, no, no, eps, K == hp.n_embd ? ntv_[nt_gl_].in.rot : ntv_[nt_gl_].out.rot,
        nt_ga_, nt_gs_, no, no, no, xo);
    size_t gws[2] = {(size_t)K / 256 * 16, (size_t)T}, lws[2] = {(size_t)K / 256 * 16, 1};
    run("nt_gin", k, 2, gws, lws);
    nt_gx_ = as;
  }
  // a chunk's convolutions a column block down the rows (nt_convn; mode: there)
  bool nt_convn_on(int C, int T) const { return nt_ && nt_x_ && T > kNtFew && C % 64 == 0 && ink_.nc == 4
      && nt_sw("ARC_NT_CONVN", 1); }
  void nt_convn(cl_mem x, cl_mem w, cl_mem state, cl_mem out, int C, int T, float sc, int mode, cl_mem s0 = nullptr,
      cl_mem keep = nullptr, cl_mem chain = nullptr) {
    cl_kernel k = kernel("nt", "-DNH=256" + (C == hp.n_embd ? nt_hs() : std::string()), "nt_convn");
    cl_mem no = ink_dummy_;
    set_args(k, 0, x, w, state, out, C, T, sc, mode, s0 ? s0 : no, keep ? keep : no, chain ? chain : no);
    size_t gws[2] = {(size_t)C / 4, (size_t)(T + 15) / 16}, lws[2] = {16, 1};
    run("nt_conv", k, 2, gws, lws);
  }
  void nt_convs(cl_mem x, cl_mem state, int C, int T) {
    cl_kernel k = kernel("nt", "-DNH=256" + nt_hs(), "nt_convs");
    set_args(k, 0, x, state, C, T);
    size_t gws[1] = {(size_t)C}, lws[1] = {64};
    run("ink_conv_state", k, 1, gws, lws);
  }
  // a chunk's mix over depth (nt_mixn; false: ink_mix's launches)
  bool nt_mixn(cl_mem blocks, int nb, cl_mem cur, cl_mem q, int nq, cl_mem out, int T, int sep, cl_mem out1,
      cl_mem out2) {
    const int S = nb + 1;
    if (!nt_ || !nt_x_ || T <= kNtFew || hp.n_embd != 2304 || S * (1 + nq) > 32 || S > 8 || !nt_sw("ARC_NT_MIXN",
        1)) return false;
    cl_kernel k = kernel("nt", "-DNH=256 -DMS=" + std::to_string(S) + " -DMQ=" + std::to_string(nq) + nt_hs() + (nt_h_
        && out == x_ ? " -DOUTF" : ""), "nt_mixn");
    cl_mem no = ink_dummy_;
    int64_t bs = (int64_t)max_chunk * hp.n_embd * (nt_h_ ? 2 : 1);
    set_args(k, 0, blocks ? blocks : no, bs, cur, q, out, out1 ? out1 : no, out2 ? out2 : no, sep);
    size_t gws[2] = {18 * 16, (size_t)T}, lws[2] = {18 * 16, 1};
    run("nt_mix", k, 2, gws, lws);
    return true;
  }
  int nt_gl_ = 0;  // (the layer at work)
  void nt_gemm(const char* name, const InkMat& m, cl_mem x, cl_mem y, int T) {
    if (nt_gx_ != x) nt_gin(x, nullptr, x, m.K, T);
    nt_gemm_run(name, m, nt_ga_, nt_gs_, y, T, 0, nt_h_ && (y == ink_ao_ || (nt_hq_ && (y == ink_q_ || y == ink_g_))));
  }
  // y (acc 1: +)= the product of m with int8 rows aq and their scales (half: y as halves)
  // (rows in nt_ga_ lie in pieces of 32 bytes for neutrino_x.cl nt_pgemm, a fifth faster than gemm_xw.cl. ARC_NT_PG=0:
  //  as rows)
  bool nt_pg_on() const { return nt_x_on() && nt_sw("ARC_NT_PG", 1); }
  void nt_gemm_run(const char* name, const InkMat& m, cl_mem aq, cl_mem as, cl_mem y, int T, int acc, bool half =
      false) {
    if (aq == nt_ga_ && nt_pg_on()) {
      const int nc = m.N % 64 ? 2 : 4;
      if (acc || m.N % (16 * nc)
          || m.K % 64) throw std::logic_error("Neutrino-2: nt_pgemm: a product it does not make");
      cl_kernel k = kernel("ntx", "-cl-intel-256-GRF-per-thread -DPG -DNC=" + std::to_string(nc) + (half ? " -DHC"
          : ""), "nt_pgemm");
      int M = (T + 31) / 32 * 32, N = m.N, K = m.K, rg = 4;
      // (small ones: a core shares the rows too)
      size_t wgy = 1, wgx = N % (64 * nc) == 0 && (M <= 1024 || N <= 1024) ? 4 : 1;
      while (wgy < 8 && (M / 32) % (wgy * 2) == 0) wgy *= 2;
      set_args(k, 0, m.tw, m.ts, aq, as, y, M, N, K, N, rg);
      size_t gws[2] = {(size_t)16 * (N / (16 * nc)) * (M / 32 / wgy), wgy}, lws[2] = {16 * wgx, wgy};
      launch_bytes((uint64_t)N * K + (uint64_t)M * K + (uint64_t)M * N * (half ? 2 : 4), 2ull * M * N * K, true);
      run(name, k, 2, gws, lws);
      return;
    }
    const int nc = m.N % 64 ? 2 : 4;
    cl_kernel k = kernel("xw", "-cl-intel-256-GRF-per-thread -DXW_TM=32 -DX2D -DXW_NC=" + std::to_string(nc) + (half
        ? " -DXW_HC" : "") + " " + nt_opt(), "gemm_xw");
    int M = (T + 31) / 32 * 32, N = m.N, K = m.K, off = 0, rg = 4, s0 = 0, s1 = K / 256, g0 = 0, wgy = 1;
    while (wgy < 8 && (M / 32) % (wgy * 2) == 0) wgy *= 2;
    set_args(k, 0, m.tw, m.ts, aq, as, y, M, N, K, N, off, acc, rg, s0, s1, g0);
    size_t gws[2] = {(size_t)16 * (N / (16 * nc)) * (M / 32 / wgy), (size_t)wgy}, lws[2] = {16, (size_t)wgy};
    launch_bytes((uint64_t)N * K + (uint64_t)M * K + (uint64_t)M * N * 4, 2ull * M * N * K, true);
    run(name, k, 2, gws, lws);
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
  // The gate / up rows in another order: a block of 32 is 16 gate rows and then the 16 up rows of the same outputs, so
  // the products that belong together are made together (nt_mm computes the activation from them, nt_act reads them
  // side by side)
  void nt_pair_rows(const GgufTensor& d, const GgufTensor& sc, const GgufTensor& ix, int tpr, std::vector<uint8_t>& w,
      std::vector<uint8_t>& s2) {
    const int F = hp.n_ff_exp, NE = hp.n_expert, L = neutrino::kLanes, H = L / 2;
    w.resize(d.nbytes), s2.resize(sc.nbytes);
    const uint16_t *from = (const uint16_t*)d.data, *sf = (const uint16_t*)sc.data;
    uint16_t *to = (uint16_t*)w.data(), *st = (uint16_t*)s2.data();
    std::vector<std::thread> th;
    const int n = std::clamp((int)std::thread::hardware_concurrency(), 1, 8);
    for (int t = 0; t < n; ++t)
      th.emplace_back([=, &ix] {
        for (int e = t; e < NE; e += n) {
          int32_t v[2];  // (the expert's first word, a multiple of 32; its rate)
          memcpy(v, ix.data + (size_t)e * 8, 8);
          const size_t rows = (size_t)tpr * neutrino::tile_words(v[1]);  // (lines of 32 words a block)
          for (int q = 0; q < 2 * F / L; ++q)
            for (int up = 0; up < 2; ++up) {
              const int r = up * F + q * H;  // (the first of the 16 rows)
              const uint16_t* a = from + v[0] + (size_t)(r / L) * rows * L + r % L;
              uint16_t* b = to + v[0] + (size_t)q * rows * L + up * H;
              for (size_t i = 0; i < rows; ++i) memcpy(b + i * L, a + i * L, H * 2);
              memcpy(st + (size_t)e * 2 * F + q * L + up * H, sf + (size_t)e * 2 * F + r, H * 2);
            }
        }
      });
    for (auto& x : th) x.join();
  }
  void nt_load_layer(int il) {
    ntl_.resize(hp.n_layer);
    for (int side = 0; side < 2; ++side) {
      const std::string s = "blk." + std::to_string(il) + (side ? ".ffn_down_exps" : ".ffn_gate_up_exps");
      NtMat& m = side ? ntl_[il].dn : ntl_[il].gu;
      m.tpr = (side ? hp.n_ff_exp : hp.n_embd) / neutrino::kTile;
      const GgufTensor &d = f_.get(s + ".tc_data"), &sc = f_.get(s + ".tc_scale"), &ix = f_.get(s + ".tc_index");
      if (side || opt.dry) {
        m.data = buf(d.nbytes, d.data), m.scale = buf(sc.nbytes, sc.data);
      } else {
        std::vector<uint8_t> w, s2;
        nt_pair_rows(d, sc, ix, m.tpr, w, s2);
        m.data = buf(w.size(), w.data()), m.scale = buf(s2.size(), s2.data());
      }
      loadp::add((double)d.nbytes);
      std::vector<int32_t> tab(2 * (size_t)hp.n_expert);
      memcpy(tab.data(), ix.data, tab.size() * 4);
      for (int e = 0; e < hp.n_expert; ++e) tab[2 * e] /= neutrino::kLanes;
      m.tab = buf(tab.size() * 4, tab.data());
      m.rot = nt_rot_buf(nt_->rotation(s));
    }
  }
  // neutrino_x.cl's table of a codebook, 32,768 entries of four int8. The scrambled state is m = y ^ (y >> 9), and the
  // kernel's index (y rol 2) ^ (y >> 7) without its top bit (bit 13 of m: the fourth value's sign). So of an index's
  // bits 2-11 are the codebook's entry, 12-14 the signs of the first three values, 0-1 the turn, with bits 9-10 on top
  cl_mem nt_x_book(const GgufTensor& book) {
    const int8_t* e = (const int8_t*)book.data;
    std::vector<uint32_t> t(32768, 0);
    if (e)
      for (int x = 0; x < 32768; ++x)
        for (int i = 0; i < 4; ++i) {
          const int v = e[4 * (x >> 2 & 1023) + ((i + (x ^ x >> 9)) & 3)];
          t[x] |= (uint32_t)(uint8_t)(int8_t)(i < 3 && x >> (12 + i) & 1 ? -v : v) << (8 * i);
        }
    return buf(t.size() * 4, t.data());
  }
  static std::string nt_opt() {  // (more options for a kernel under test, + for a space)
    std::string s = getenv("ARC_NT_OPT") ? getenv("ARC_NT_OPT") : "";
    std::replace(s.begin(), s.end(), '+', ' ');
    return s;
  }
  bool nt_x_on() const { return nt_x_ && nt_sw("ARC_NT_X", 1); }
  // this GPU's limits: its Xe-cores, and whether it runs neutrino_x.cl (Xe2: 64-byte registers, 64 threads a core with
  // 128 registers, 128 KB of local memory)
  void nt_probe(uint32_t& slm, uint32_t& wg) {
    zrt::group_limits(zrt::D(), slm, wg);
    ze_device_properties_t dp{};
    dp.stype = ZE_STYPE_DEVICE_PROPERTIES;
    ZE_CHECK(zeDeviceGetProperties(zrt::D().dev, &dp));
    nt_groups_ = 2 * std::max(1, (int)(dp.numSlices * dp.numSubslicesPerSlice));
    nt_x_ = cl_.xmx && !cl_.sg8 && slm >= 131072 && dp.numEUsPerSubslice * dp.numThreadsPerEU >= 64;
  }
  void nt_alloc() {
    const size_t M = max_chunk, S = M * hp.n_expert_used;
    nt_book_ = buf(4096, f_.get("neutrino.expert_codebook").data);
    nt_aq_ = buf(M * hp.n_embd);
    nt_asc_ = buf(M * 4);
    if (nt_xw_on()) nt_ga_ = buf(M * (hp.head_dim * hp.n_head + 64) + 4096), nt_gs_ = buf(M * 4);
    nt_sexp_ = buf(S * 4), nt_span_ = buf(S * 8);
    nt_sum1_ = buf((size_t)kNtFew * hp.n_expert_used * nt_sum_words() * 4);
    uint32_t slm = 0, wg = 0;
    nt_probe(slm, wg);
    if (!opt.dry && (slm < 65536 || wg < 1024))
      throw std::runtime_error("Neutrino-2: this GPU gives a work-group " + std::to_string(slm / 1024)
          + " KiB of local memory and " +
                               std::to_string(wg) + " work-items (64 KiB and 1,024 needed)");
    if (nt_x_) nt_xbook_ = nt_x_book(f_.get("neutrino.expert_codebook")), nt_xvoc_ =
        nt_x_book(f_.get("neutrino.vocab_codebook"));
    nt_alloc_one();
    nt_front_ok_ = hp.n_embd == 2304 && hp.n_expert == 128 && hp.n_expert_used <= 16 && ink_.nc == 4 && (!ink_.loop
        || ink_.rank == 64) &&
                   ink_.block > 0 && nt_blocks() + 1 <= 5 && (ink_.end - ink_.start) / std::max(1, ink_.block) <= 3;
  }
  int nt_blocks() const {  // (the most blocks of the stream at a time: one from each ink_.block-th layer)
    int n = 0;
    for (int il = 0; il < hp.n_layer; ++il) n += il % std::max(1, ink_.block) == 0;
    return n;
  }
  void nt_reset() {
    fill(nt_sum1_, (size_t)kNtFew * hp.n_expert_used * nt_sum_words() * 4);
    // (a slot without a tile keeps an old expert's number: always a valid one)
    fill(nt_sexp_, (size_t)kNtFew * hp.n_expert_used * 4);
  }
  // One token and few rows: an expert with less than this share of its token's weights is left out (ARC_NT_DROP,
  // thousandths; 0: none). They are the least of 8: a share of 0.06 leaves out ~10 %, for a KL of +0.003
  static float nt_drop() { return std::clamp(nt_sw("ARC_NT_DROP", 0), 0, 200) / 1000.0f; }

  void nt_rot(cl_mem x, cl_mem rot, int nh, cl_mem aq, cl_mem asc, int T) {
    cl_kernel k = kernel("nt", "-DNH=" + std::to_string(nh), "nt_rot");
    set_args(k, 0, x, rot, aq, asc);
    size_t gws[2] = {9 * 16, (size_t)T}, lws[2] = {9 * 16, 1};
    run("nt_rot", k, 2, gws, lws);
  }
  // one side of the layer's experts over the token's (or the chunk's) tiles, into sum (zero before it)
  void nt_mv(const char* name, const NtMat& m, int N, int tm, cl_mem act, int by_slot, cl_mem sum) {
    const bool x = nt_x_on();
    cl_kernel k = x ? kernel("ntx", "-DTM=" + std::to_string(tm) + " " + nt_opt(), "nt_mv")
                    : kernel("nt", "-DNT_MV -DTM=" + std::to_string(tm), "nt_mv");
    int NN = N, tpr = m.tpr, bs = by_slot;
    set_args(k, 0, m.data, m.tab, x ? nt_xbook_ : nt_book_, mtiles_, stok_, act, bs, sum, nt_sexp_, NN, tpr);
    size_t gws[1] = {(size_t)(x ? nt_groups_ / 2 : nt_groups_) * 1024}, lws[1] = {1024};
    run(name, k, 1, gws, lws);
  }

  std::string nt_situ_defs() const { return " -DSITU_B=" + flt_def(ink_.situ_b) + " -DSITU_LB=" + flt_def(ink_.situ_lb);
      }
  // the same for a chunk's tiles of up to 8 ngr slots, act the slots' int8 rows in pieces of 32 bytes: every slot's
  // first piece, then the second ones. On Xe2 (neutrino_x.cl): tiles of 64, the tiles' blocks one after another
  // (nt_gathert), sum the products as halves (fa: the slots' activation scales, by slot), or, with ix, the gate / up
  //  side: the activation of each pair, [slot][N / 2] halves (fa by ix; es: the experts')
  void nt_mm(const char* name, const NtMat& m, int N, int ngr, cl_mem act, int slots, cl_mem sum, cl_mem fa = nullptr,
      cl_mem ix = nullptr, cl_mem es = nullptr) {
    const bool x = nt_x_on(), big = x || ngr > 8;
    const std::string o = std::string(big ? "-cl-intel-256-GRF-per-thread " : "") + "-DNG=" + std::to_string(ngr) + " "
        + nt_opt();
    cl_kernel k = x ? kernel("ntx", o + (ix ? " -DIX" + nt_situ_defs() : ""), "nt_mm") : kernel("nt", o
        + " -DNT_MV -DNT_MM", "nt_mm");
    int NN = N, tpr = m.tpr, S = slots;
    set_args(k, 0, m.data, m.tab, x ? nt_xbook_ : nt_book_, mtiles_, act, sum, nt_sexp_, NN, tpr);
    if (x) set_args(k, 9, m.scale, fa, ix ? ix : ink_dummy_, es ? es : ink_dummy_);
    else set_args(k, 9, S);
    const size_t l = big ? 512 : 1024;  // (a work-group's threads: a Xe-core has 64, half of them with 256 registers)
    size_t gws[1] = {(size_t)nt_groups_ / 2 * l}, lws[1] = {l};
    run(name, k, 1, gws, lws);
  }

  // A layer's experts on the FFN's normed input ink_xm_ and the router's logits ink_rl_. One token: the output's
  // convolution and the residual too, and true returned (ink_layer has nothing left to do); several: the output in
  // ink_mo_
  // (routed: nt_front has chosen the experts and turned their input)
  bool nt_moe(int ip, int T, bool routed = false) {
    const InkLayer& L = inkl_[ip];
    const NtLayer& X = ntl_[ip];
    const int E = hp.n_embd, F = hp.n_ff_exp, NU = hp.n_expert_used, NE = hp.n_expert, n = T * NU;
    // (a chunk: on the matrix units, up to 64 slots a decode of the weights, nt_mm; ARC_NT_MM=0: nt_mv, 8 a decode)
    static const bool xmx = cl_.xmx && !cl_.sg8;
    const int ngr = nt_x_on() ? 8 : std::clamp(nt_sw("ARC_NT_NG", 8), 1, 16);
    const bool mm = xmx && T > kNtFew && nt_sw("ARC_NT_MM", 1);
    const int tm = mm ? 8 * ngr : routed ? T : T == 1 ? 1 : T <= 4 ? 4 : 8;
    // the routing, moe.cl as every MoE model's (engine_moe.h layer_moe)
    const std::string rd = "-cl-intel-256-GRF-per-thread -DNE=" + std::to_string(NE) + " -DNU=" + std::to_string(NU)
        + " -DTM=" +
                           std::to_string(tm) + ink_route_defs();
    if (routed) {
      if (T > 1) {  // (every row's experts are chosen: their tiles)
        cl_kernel k = kernel("nt", "-DNH=256", "nt_group");
        int ns = n, nu = NU;
        set_args(k, 0, mids_, mwts_, ns, nu, mtiles_, stok_, swt_, minv_, tm);
        size_t g1 = 64, l1 = 64;
        run("nt_group", k, 1, &g1, &l1);
      }
    } else if (T == 1) {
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
    const bool few = T <= kNtFew, hout = mm && nt_x_on();
    cl_mem sum = few ? nt_sum1_ : my_;
    if (!few && !mm) zero_k(sum, (size_t)n * nt_sum_words() * 4, "Neutrino-2: the experts' sums");
    if (!routed && !nt_h_) nt_rot(ink_xm_, X.gu.rot, 256, nt_aq_, nt_asc_, T);
    // (Xe2: the slots' inputs a tile after the other, 8 % of a whole prompt's time: before, each of a tile's 72 pieces
    //  lay in a memory page of its own)
    if (hout) {
      cl_kernel k = kernel("nt", "-DNH=256 -DTG=" + std::to_string(tm / 8), "nt_gathert");
      set_args(k, 0, nt_aq_, stok_, mh_, mtiles_, nt_span_);
      size_t gws[2] = {16, (size_t)(NE + n / tm) * (tm / 8)}, lws[2] = {16, 1};
      run("nt_gather", k, 2, gws, lws);
      nt_mm("nt_gateup", X.gu, 2 * F, ngr, mh_, 0, sum, nt_asc_, stok_, ink_esc_gu(ip));
    } else if (mm) {  // (mh_, the engine's f32 expert activations, holds nothing here: the slots' int8 input)
      cl_kernel k = kernel("nt", "-DNH=256", "nt_gather");
      int ns = n;
      set_args(k, 0, nt_aq_, stok_, mh_, ns);
      size_t gws[2] = {16, (size_t)n}, lws[2] = {16, 1};
      run("nt_gather", k, 2, gws, lws);
      nt_mm("nt_gateup", X.gu, 2 * F, ngr, mh_, n, sum);
    } else {
      nt_mv("nt_gateup", X.gu, 2 * F, tm, nt_aq_, 0, sum);
    }
    const std::string nu = " -DNU=" + std::to_string(NU);
    {  // (the experts' activation)
      cl_kernel k = kernel("nt", std::string(mm ? "-DPIECES " : "") + (hout ? "-DHOUT -DSPAN " : "") + "-DNH=128"
          + nt_situ_defs(), "nt_act");
      int ns = n;
      set_args(k, 0, sum, nt_sexp_, stok_, X.gu.scale, nt_asc_, ink_esc_gu(ip), X.dn.rot, mhq_, mhsc_, ns);
      if (hout) set_args(k, 10, nt_span_);
      size_t gws[2] = {9 * 16, (size_t)n}, lws[2] = {9 * 16, 1};
      run("nt_act", k, 2, gws, lws);
    }
    if (hout) nt_mm("nt_down", X.dn, E, ngr, mhq_, 0, sum, mhsc_);
    else if (mm) nt_mm("nt_down", X.dn, E, ngr, mhq_, n, sum);
    else nt_mv("nt_down", X.dn, E, tm, mhq_, 1, sum);
    if (T == 1 || routed) {
      cl_kernel k = kernel("nt", "-DNH=256" + nu, "nt_outr");
      int C = E, NC = ink_.nc;
      float cs = 1.0f / std::sqrt((float)(NC + 1));
      set_args(k, 0, sum, nt_sexp_, swt_, mhsc_, X.dn.scale, minv_, T > 1 ? nt_csave_ : ink_mo_, L.ffn_conv, nt_conv_,
          ink_cur_, C, cs, T);
      size_t gws[2] = {(size_t)16 * T, (size_t)E / 64}, lws[2] = {(size_t)16 * T, 1};
      run("nt_out", k, 2, gws, lws);
      return true;
    }
    int C = E, clear = few;
    if (hout) {
      cl_kernel k = kernel("nt", "-DNH=256" + nu + nt_hs(), "nt_sumh");
      set_args(k, 0, sum, swt_, minv_, ink_mo_, C);
      size_t gws[2] = {(size_t)E / 8, (size_t)T}, lws[2] = {(size_t)E / 8, 1};
      run("nt_out", k, 2, gws, lws);
      return false;
    }
    cl_kernel k = kernel("nt", "-DNH=256" + nu, "nt_sum");
    set_args(k, 0, sum, nt_sexp_, swt_, mhsc_, X.dn.scale, minv_, ink_mo_, C, clear);
    size_t gws[2] = {((size_t)E + 255) / 256 * 256, (size_t)T}, lws[2] = {256, 1};
    run("nt_out", k, 2, gws, lws);
    return false;
  }
  cl_mem nt_conv_ = nullptr;   // (the visit's FFN convolution state: set by ink_layer before nt_moe)
  cl_mem nt_csave_ = nullptr;  // (several rows: where that convolution's inputs are kept)

  // ---- One token: the attention's matrices and the head in the file's own form (kernels nt_in, nf_mv, nt_tail)
  // The switches of this path, read at every pass (runz --batch's per-case variables), so an A/B runs in one process
  static int nt_sw(const char* name, int def) {
    const char* v = getenv(name);
    return v && *v ? atoi(v) : def;
  }
  struct NtNf {   // matrices of one input width, in one launch
    cl_mem data = nullptr, scale = nullptr, desc = nullptr, desc1 = nullptr;  // (desc1: every matrix on input 0)
    cl_mem rot = nullptr, bl = nullptr, bs = nullptr;  // (the input's rotation; the low-rank inner factor)
    int K = 0, nm = 0, blocks = 0;
    bool b5 = false, lr = false;
  };
  struct NtVisit { NtNf in, out; };  // (the attention input's matrices; the output projection)
  std::vector<NtVisit> ntv_;
  NtNf nt_head_;
  std::vector<int32_t> nt_head_desc_;
  cl_mem nt_nf_tab_ = nullptr, nt_voc_book_ = nullptr, nt_head_tok_ = nullptr;
  cl_mem nt_tail_ = nullptr, nt_tail_sc_ = nullptr, nt_tail_tok_ = nullptr;
  int nt_tail_rows_ = 0, nt_tail_rate_ = 0;
  float nt_lev_[3] = {0, 0, 0};  // (3, 4, 5 bits: a level's value a step of its int8)
  // (up to three turned int8 inputs, their scales, B x)
  cl_mem nt_naq_ = nullptr, nt_nasc_ = nullptr, nt_lc_ = nullptr;
  cl_mem nt_no_ = nullptr;   // (the input matrices' outputs, one after another: the views below)
  cl_mem nt_nv_[8] = {};     // q, gate, rel, sink, k, v, k conv, v conv
  static constexpr int kNtRank = 32;

  // The pieces of an NtNf while it is put together on the host
  struct NtNfHost {
    const Engine& e;
    int K;
    std::vector<uint16_t> data, scale;
    std::vector<int32_t> desc;
    const GgufFile* f;  // (the file its matrices are in)
    NtNfHost(const Engine& e_, int K_, const GgufFile* f_ = nullptr) : e(e_), K(K_), f(f_ ? f_ : &e_.f_) {}
    static void append(std::vector<uint16_t>& v, const GgufTensor& t) {
      const size_t n = v.size();
      v.resize(n + t.nbytes / 2);
      memcpy(v.data() + n, t.data, t.nbytes);
    }
    int blocks() const {
      int b = 0;
      for (size_t i = 6; i < desc.size(); i += 8) b += desc[i];
      return b;
    }
    // a matrix of levels p (.nf_data / .nf_scale), its rows' outputs from `out`, on input `in`
    void levels(const std::string& p, int in, int out, const char* dn = ".nf_data", const char* sn = ".nf_scale") {
      const GgufTensor &d = f->get(p + dn), &s = f->get(p + sn);
      const int words = (int)d.dims[1], bits = words * 16 / K, g = K / (int)s.dims[1];
      if (d.type != GGML_I16 || s.type != GGML_F16 || bits < 3 || bits > 5 || words * 16 != bits * K || (g != 64 && g !=
          128) || d.dims[2] != s.dims[2])
        throw std::runtime_error("Neutrino-2: unexpected shape of " + p + dn);
      const int32_t v[8] = {(int32_t)(data.size() / 32), (int32_t)(scale.size() / 32), bits, g, in, out,
          (int32_t)d.dims[2], -1};
      desc.insert(desc.end(), v, v + 8);
      append(data, d), append(scale, s);
    }
    // f32 rows (already turned) as int8 with a scale per 128 columns; rows filled up to 32
    void rows8(const std::vector<float>& x, int rows, int in, int out) {
      const int pr = neutrino::padded_rows(rows, 32);
      const size_t d0 = data.size(), s0 = scale.size();
      data.resize(d0 + (size_t)pr * K / 2, 0), scale.resize(s0 + (size_t)pr * (K / 128), 0);
      for (int r = 0; r < rows; ++r)
        for (int g = 0; g < K / 128; ++g) {
          const float* v = &x[(size_t)r * K + g * 128];
          float a = 0;
          for (int i = 0; i < 128; ++i) a = std::max(a, std::fabs(v[i]));
          const uint16_t h = f32_to_fp16(a / 127.0f);
          const float sc = fp16_to_f32(h), inv = sc > 0 ? 1.0f / sc : 0.0f;
          scale[s0 + ((size_t)(r / 32) * (K / 128) + g) * 32 + r % 32] = h;
          for (int i = 0; i < 128; i += 2) {
            const auto q = [&](int k) { return (uint8_t)(int8_t)std::clamp((int)std::lrintf(v[k] * inv), -127, 127); };
            data[d0 + ((size_t)(r / 32) * (K / 2) + (g * 128 + i) / 2) * 32 + r % 32] = (uint16_t)(q(i) | q(i + 1)
                << 8);
          }
        }
      // (the last: not a low-rank factor; below -1 the rows there really are, for the kernel's several-row form)
      const int32_t v[8] = {(int32_t)(d0 / 32), (int32_t)(s0 / 32), 8, 128, in, out, pr / 32, rows % 32 ? -rows : -1};
      desc.insert(desc.end(), v, v + 8);
    }
    // the outer factor A of the last matrix's low-rank correction (f16 [rank][rows]), 32 rows side by side
    void lr_a(const GgufTensor& a) {
      const int rows = (int)a.dims[1];
      if (a.type != GGML_F16 || (int)a.dims[0] != kNtRank
          || rows % 32) throw std::runtime_error("Neutrino-2: unexpected " + a.name);
      const size_t d0 = data.size();
      data.resize(d0 + (size_t)rows * kNtRank);
      const uint16_t* p = (const uint16_t*)a.data;
      for (int r = 0; r < rows; ++r)
        for (int k = 0; k < kNtRank; ++k) data[d0 + ((size_t)(r / 32) * kNtRank + k) * 32 + r % 32] = p[(size_t)r
            * kNtRank + k];
      desc[desc.size() - 1] = (int32_t)(d0 / 32);
    }
  };
  NtNf nt_nf_upload(const NtNfHost& h, const neutrino::Rotation& rot, const GgufTensor* lr_b) {
    NtNf m;
    m.K = h.K, m.nm = (int)h.desc.size() / 8, m.blocks = h.blocks();
    for (size_t i = 0; i < h.desc.size(); i += 8) m.b5 |= h.desc[i + 2] == 5, m.lr |= h.desc[i + 7] >= 0;
    m.data = buf(h.data.size() * 2, h.data.data()), m.scale = buf(h.scale.size() * 2, h.scale.data());
    m.desc = buf(h.desc.size() * 4, h.desc.data());
    std::vector<int32_t> d1 = h.desc;
    for (size_t i = 4; i < d1.size(); i += 8) d1[i] = 0;
    m.desc1 = buf(d1.size() * 4, d1.data());
    if (rot.n) m.rot = nt_rot_buf(rot);  // (none: the draft head's matrices are not turned)
    if (lr_b) {  // B's rows turned like the matrices (B x = (B R)(R^T x)), int8, 16 rows side by side
      if (lr_b->type != GGML_F16 || (int)lr_b->dims[0] != h.K || (int)lr_b->dims[1] !=
          kNtRank) throw std::runtime_error("Neutrino-2: unexpected " + lr_b->name);
      std::vector<uint32_t> bl((size_t)kNtRank * h.K / 4, 0);
      std::vector<float> bs(kNtRank), x(h.K), y(h.K);
      for (int k = 0; k < kNtRank; ++k) {
        for (int i = 0; i < h.K; ++i) x[i] = fp16_to_f32(((const uint16_t*)lr_b->data)[(size_t)k * h.K + i]);
        rot.apply(x.data(), y.data());
        float a = 0;
        for (float v : y) a = std::max(a, std::fabs(v));
        bs[k] = a / 127.0f;
        for (int i = 0; i < h.K; ++i) {
          const uint32_t q = (uint8_t)(int8_t)std::clamp((int)std::lrintf(a > 0 ? y[i] * 127.0f / a : 0.0f), -127, 127);
          bl[((size_t)(k / 16) * (h.K / 4) + i / 4) * 16 + k % 16] |= q << (8 * (i % 4));
        }
      }
      m.bl = buf(bl.size() * 4, bl.data()), m.bs = buf(bs.size() * 4, bs.data());
    }
    return m;
  }
  // f32 rows of a tensor of the file, each turned by rot
  std::vector<float> nt_turned(const std::string& name, int rows, const neutrino::Rotation& rot) const {
    const GgufTensor& t = f_.get(name);
    if ((int)t.dims[0] != rot.n || (int)t.dims[1] < rows) throw std::runtime_error("Neutrino-2: unexpected shape of "
        + name);
    std::vector<float> x(rot.n), y((size_t)rows * rot.n);
    const size_t rb = t.nbytes / t.dims[1];
    for (int r = 0; r < rows; ++r) {
      dequant_row(t.type, t.data + r * rb, rot.n, x.data());
      rot.apply(x.data(), &y[(size_t)r * rot.n]);
    }
    return y;
  }
  // The outputs' places in nt_no_: q, gate, rel, sink, k, v, k conv, v conv
  std::array<int, 9> nt_no_at() const {
    const int HD = hp.n_head * hp.head_dim, KG = hp.n_head_kv * hp.head_dim, R = ink_.nrel * hp.n_head;
    const int n[8] = {HD, HD, R, neutrino::padded_rows(hp.n_head, 32), KG, KG, ink_.nc * hp.n_head_kv, ink_.nc
        * hp.n_head_kv};
    std::array<int, 9> at{};
    for (int i = 0; i < 8; ++i) at[i + 1] = at[i] + neutrino::padded_rows(n[i], 32);
    return at;
  }
  void nt_load_attn(int il) {
    ntv_.resize(hp.n_layer);
    const std::string p = "blk." + std::to_string(il) + ".";
    const auto at = nt_no_at();
    const neutrino::Rotation ri = nt_->rotation(p + "attn_in"), ro = nt_->rotation(p + "attn_out");
    {
      NtNfHost h(*this, hp.n_embd);
      h.levels(p + "attn_q", 0, at[0]);
      const bool lr = f_.find(p + "attn_q.lr_a") != nullptr;
      if (lr) h.lr_a(f_.get(p + "attn_q.lr_a"));
      h.levels(p + "attn_gate", 0, at[1]), h.levels(p + "attn_rel", 0, at[2]);
      h.rows8(nt_turned(p + "attn_sink_proj.weight", hp.n_head, ri), hp.n_head, 0, at[3]);
      h.levels(p + "attn_k", 1, at[4]), h.levels(p + "attn_v", 2, at[5]);
      if (inkl_[il].glob) {
        const int n = ink_.nc * hp.n_head_kv;
        h.rows8(nt_turned(p + "attn_k_conv_proj.weight", n, ri), n, 1, at[6]);
        h.rows8(nt_turned(p + "attn_v_conv_proj.weight", n, ri), n, 2, at[7]);
      }
      ntv_[il].in = nt_nf_upload(h, ri, lr ? &f_.get(p + "attn_q.lr_b") : nullptr);
    }
    NtNfHost h(*this, hp.n_head * hp.head_dim);
    h.levels(p + "attn_output", 0, 0);
    const bool lr = f_.find(p + "attn_output.lr_a") != nullptr;
    if (lr) h.lr_a(f_.get(p + "attn_output.lr_a"));
    ntv_[il].out = nt_nf_upload(h, ro, lr ? &f_.get(p + "attn_output.lr_b") : nullptr);
  }
  // The levels of b-bit codes as an odd polynomial of `terms` coefficients (neutrino.cl NF_POLY): least squares over
  // the codes, each weighted by how often a normal distribution's values take it; z = code - (n - 1) / 2 in units of n
  static std::string nt_fit(const std::vector<float>& lv, int terms) {
    const int n = (int)lv.size();
    std::vector<double> A((size_t)terms * terms, 0.0), y(terms, 0.0);
    for (int i = 0; i < n; ++i) {
      const auto cdf = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
      const double lo = i ? cdf(0.5 * (lv[i - 1] + lv[i])) : 0.0, hi = i + 1 < n ? cdf(0.5 * (lv[i] + lv[i + 1])) : 1.0;
      const double z = (i - 0.5 * (n - 1)) / n;
      for (int r = 0; r < terms; ++r) {
        for (int c = 0; c < terms; ++c) A[(size_t)r * terms + c] += (hi - lo) * std::pow(z, 2 * r + 2 * c + 2);
        y[r] += (hi - lo) * std::pow(z, 2 * r + 1) * lv[i];
      }
    }
    for (int k = 0; k < terms; ++k)
      for (int r = k + 1; r < terms; ++r) {
        const double f = A[(size_t)r * terms + k] / A[(size_t)k * terms + k];
        for (int c = k; c < terms; ++c) A[(size_t)r * terms + c] -= f * A[(size_t)k * terms + c];
        y[r] -= f * y[k];
      }
    std::vector<double> x(4, 0.0);
    for (int k = terms - 1; k >= 0; --k) {
      double s = y[k];
      for (int c = k + 1; c < terms; ++c) s -= A[(size_t)k * terms + c] * x[c];
      x[k] = s / A[(size_t)k * terms + k];
    }
    return flt_def((float)x[0]) + "," + flt_def((float)x[1]) + "," + flt_def((float)x[2]) + "," + flt_def((float)x[3]);
  }
  std::vector<float> nt_levels_[3];  // (3, 4, 5 bits)
  std::string nt_poly_[2];           // (the build options with 3 and with 4 terms for the 4-bit codes)
  std::string nt_poly() const {      // (half arithmetic with 32 lanes: a register an instruction on Xe2)
    const int t = nt_x_ ? nt_sw("ARC_NT_POLY", 3) : 0;
    return t ? nt_poly_[t >= 4] : "";
  }
  // the levels' tables: pairs of 4-bit codes (256 words), of 5-bit ones (1,024), quadruples of 3-bit ones (4,096)
  void nt_load_tables() {
    std::vector<int8_t> q[3];
    for (int b = 3; b <= 5; ++b) {
      const GgufTensor& t = f_.get("neutrino.levels_" + std::to_string(b));
      std::vector<float> v(t.nelements());
      memcpy(v.data(), t.data, v.size() * 4);
      const float mx = std::fabs(v.back());
      nt_lev_[b - 3] = mx / 127.0f;
      for (float x : v) q[b - 3].push_back((int8_t)std::lrintf(x * 127.0f / mx));
      nt_levels_[b - 3] = v;
    }
    for (int t = 3; t <= 4; ++t)
      nt_poly_[t - 3] = " -DNF_POLY -DNF_TERMS=" + std::to_string(t) + " -DNF_P4=" + nt_fit(nt_levels_[1], t)
          + " -DNF_P5=" + nt_fit(nt_levels_[2], 4);
    auto u8 = [](int8_t x) { return (uint32_t)(uint8_t)x; };
    std::vector<uint32_t> tab;
    for (int i = 0; i < 256; ++i) tab.push_back(u8(q[1][i & 15]) | u8(q[1][i >> 4]) << 8);
    for (int i = 0; i < 1024; ++i) tab.push_back(u8(q[2][i & 31]) | u8(q[2][i >> 5]) << 8);
    for (int i = 0; i < 4096; ++i)
      tab.push_back(u8(q[0][i & 7]) | u8(q[0][i >> 3 & 7]) << 8 | u8(q[0][i >> 6 & 7]) << 16 | u8(q[0][i >> 9]) << 24);
    nt_nf_tab_ = buf(tab.size() * 4, tab.data());
  }
  void nt_load_head() {
    const int E = hp.n_embd;
    const neutrino::Rotation r = nt_->rotation("output");
    const GgufTensor& row = f_.get("output.row");
    std::vector<int32_t> tok(ink_.nv);  // row -> token
    for (int t = 0; t < ink_.nv; ++t) {
      int32_t v;
      memcpy(&v, row.data + (size_t)t * 4, 4);
      if (v < 0 || v >= ink_.nv) throw std::runtime_error("Neutrino-2: output.row out of range");
      tok[v] = t;
    }
    const int n4 = (int)f_.get("output.q4_data").dims[2] * 32, n3 = (int)f_.get("output.q3_data").dims[2] * 32;
    nt_tail_rows_ = (int)f_.get("output.tc_scale").nelements();
    nt_tail_rate_ = (int)f_.get_int("neutrino.output.tc_rate");
    neutrino::check_rate(nt_tail_rate_);
    const int nraw = ink_.nv - n4 - n3 - nt_tail_rows_;
    if (nraw < 0 || nt_tail_rows_ % 32) throw std::runtime_error("Neutrino-2: unexpected rows of the output head");
    NtNfHost h(*this, E);
    h.levels("output", 0, 0, ".q4_data", ".q4_scale"), h.levels("output", 0, n4, ".q3_data", ".q3_scale");
    if (nraw) h.rows8(nt_turned("output.raw", nraw, r), nraw, 0, n4 + n3);
    nt_head_ = nt_nf_upload(h, r, nullptr);
    nt_head_desc_ = h.desc;
    // (the plain rows after the 3-bit ones, filled up with
    std::vector<int32_t> tk(tok.begin(), tok.begin() + n4 + n3);
    //  the padding rows of the vocabulary, masked after)
    tk.insert(tk.end(), tok.begin() + n4 + n3 + nt_tail_rows_, tok.end());
    for (int i = ink_.nv; tk.size() % 32; ++i) tk.push_back(i);
    if (tk.back() >= hp.n_vocab) throw std::runtime_error("Neutrino-2: no room for the head's padding rows");
    nt_head_tok_ = buf(tk.size() * 4, tk.data());
    nt_tail_tok_ = buf((size_t)nt_tail_rows_ * 4, tok.data() + n4 + n3);
    const GgufTensor &d = f_.get("output.tc_data"), &s = f_.get("output.tc_scale");
    nt_tail_ = buf(d.nbytes, d.data), nt_tail_sc_ = buf(s.nbytes, s.data);
    nt_voc_book_ = buf(4096, f_.get("neutrino.vocab_codebook").data);
  }
  void nt_alloc_one() {
    const auto at = nt_no_at();
    const int K = std::max(hp.n_embd, hp.n_head * hp.head_dim);
    // (with a draft head: up to kNtFew rows of each, a matrix' rows of outputs side by side)
    const int R = opt.dspark.empty() ? 1 : kNtFew;
    nt_naq_ = buf(3 * (size_t)K * R), nt_nasc_ = buf(3 * R * 4 + 64), nt_lc_ = buf(3 * R * kNtRank * 4 + 1024);
    nt_no_ = buf((size_t)at[8] * 4 * R);
    for (int i = 0; i < 8; ++i) nt_nv_[i] = ink_sub(nt_no_, (size_t)at[i] * 4, (size_t)(at[i + 1] - at[i]) * 4);
    for (int i = 0; R > 1 && i < 8; ++i) nt_nvr_[i] = ink_sub(nt_no_, (size_t)at[i] * R * 4, (size_t)(at[i + 1] - at[i])
        * R * 4);
  }
  cl_mem nt_nvr_[8] = {};  // (the views of nt_nv_ for passes of several rows)
  // Passes of a verification (a token and its drafts) through the one-token kernels, all rows in each launch
  bool nt_few(int T) const {
    return spec_ && T > 1 && T <= kNtFew && nt_nvr_[0] && nt_x_on() && nt_front_on() && nt_sw("ARC_NT_SPEC", 1)
        && nt_sw("ARC_NT_POLY", 3) &&
           hp.head_dim == 128 && ink_.nrel == 16 && ink_.nc == 4 && hp.n_head == 24 && hp.n_embd == 2304;
  }
  static std::string nt_nr(int T) { return T > 1 ? " -DNR=" + std::to_string(T) : ""; }
  // n rows (n 1 or 3) normed with the weights w (null: as they are), turned, int8, and the low-rank inner products
  void nt_in(const char* name, const NtNf& m, const cl_mem (&x)[3], const cl_mem (&w)[3], int n, int xo = 0, bool rows =
      false) {
    std::string d = m.K == hp.n_embd ? "-DNH=256" : "-DNQ=3 -DNH=1024";
    if (rows) d += " -DROWSX";  // (n rows of x[0], from its value xo on)
    if (w[0]) d += " -DNORM";
    if (m.lr) d += " -DLR";
    cl_kernel k = kernel("nt", d, "nt_in");
    cl_mem no = ink_dummy_;
    float eps = hp.eps;
    set_args(k, 0, x[0], x[1] ? x[1] : no, x[2] ? x[2] : no, w[0] ? w[0] : no, w[1] ? w[1] : no, w[2] ? w[2] : no, eps,
        m.rot,
             nt_naq_, nt_nasc_, m.lr ? m.bl : no, m.lr ? m.bs : no, nt_lc_, xo);
    const size_t sg = m.K / 256;
    size_t gws[2] = {sg * 16, (size_t)n}, lws[2] = {sg * 16, 1};
    run(name, k, 2, gws, lws);
  }
  // (act: the vectors as halves, not turned, scale 1: the draft head's; else nt_naq_ and its scales)
  void nt_nf(const char* name, const NtNf& m, bool one_input, cl_mem out, int T = 1, cl_mem act = nullptr) {
    // (ks: threads a block of 32 rows, each its part of the columns; sgs: threads a work-group)
    const bool wide = m.K != hp.n_embd;
    const int ks = m.K > 4096 ? 8 : nt_sw(wide ? "ARC_NT_KSO" : "ARC_NT_KS", wide ? 6 : 9), sgs = nt_sw(wide
        ? "ARC_NT_SGO" : "ARC_NT_SGS", wide ? 12 : 9) / ks * ks + (m.K > 4096 ? 8 : 0);
    cl_kernel k = kernel("nt", (T > 5 ? "-cl-intel-256-GRF-per-thread " : "") + std::string("-DNF_MV -DNF_B4")
        + nt_nr(T) + (act ? " -DNF_AF" : "") + " -DKS=" + std::to_string(ks) + " -DNF_SG=" + std::to_string(sgs) + (m.b5
        ? " -DNF_B5" : "") + (m.lr ? " -DNF_LR" : "") + nt_poly(), "nf_mv");
    int K = m.K, nm = m.nm;
    std::array<float, 4> lev = {nt_lev_[0], nt_lev_[1], nt_lev_[2], 0};
    set_args(k, 0, m.data, m.scale, nt_nf_tab_, one_input ? m.desc1 : m.desc, act ? act : nt_naq_, act ? ink_ones_
        : nt_nasc_, nt_lc_, out, K, nm, lev);
    const int per = sgs / ks;  // (blocks a work-group)
    size_t gws[1] = {(size_t)(m.blocks + per - 1) / per * sgs * 32}, lws[1] = {(size_t)sgs * 32};
    launch_bytes(m.data->size + m.scale->size + (uint64_t)m.blocks * 32 * 4);
    run(name, k, 1, gws, lws);
  }
  // rows r0 .. r0 + n - 1 of x_ through the output norm and the head, into logits_ (head_rows)
  void nt_head_rows(int r0, int n) { nt_head_rows(r0, n, x_, out_norm_); }
  void nt_head_rows(int r0, int n, cl_mem x, cl_mem norm) {
    const std::string cap = flt_def(hp.softcap);
    float cp = hp.softcap;
    std::array<float, 4> lev = {nt_lev_[0], nt_lev_[1], nt_lev_[2], 0};
    // (a verification's rows together, up to kNtFew; else a row at a time)
    const bool all = n > 1 && n <= kNtFew && nt_nvr_[0] && nt_x_on() && nt_sw("ARC_NT_SPEC", 1);
    for (int r = 0; r < n; r += all ? n : 1) {
      const int R = all ? n : 1;
      nt_in("nt_head_in", nt_head_, {x, nullptr, nullptr}, {norm, nullptr, nullptr}, R, (r0 + r) * hp.n_embd, R > 1);
      int oo = r * n_logits(), nl = n_logits(), K = hp.n_embd, nm = nt_head_.nm, rows = nt_tail_rows_, tpr =
          K / neutrino::kTile;
      cl_kernel k = kernel("nt", (R > 5 ? "-cl-intel-256-GRF-per-thread " : "") + std::string("-DNF_MV -DNF_B4 -DNF_B3")
          + nt_nr(R) + " -DKS=1 -DHEAD=" + cap + nt_poly(), "nf_mv");
      set_args(k, 0, nt_head_.data, nt_head_.scale, nt_nf_tab_, nt_head_.desc1, nt_naq_, nt_nasc_, nt_lc_, logits_, K,
          nm, lev, nt_head_tok_, oo, nl);
      size_t gws[1] = {(size_t)(nt_head_.blocks + 15) / 16 * 512}, lws[1] = {512};
      launch_bytes(nt_head_.data->size + nt_head_.scale->size);
      run("nt_head", k, 1, gws, lws);
      const bool xt = nt_x_on();
      const std::string to = "-DNT_TAIL=" + std::to_string(nt_tail_rate_) + (R > 1 ? " -DTM=" + std::to_string(R) : "");
      cl_kernel k2 = xt ? kernel("ntx", to, "nt_tail") : kernel("nt", "-DNT_MV " + to, "nt_tail");
      set_args(k2, 0, nt_tail_, nt_tail_sc_, xt ? nt_xvoc_ : nt_voc_book_, nt_naq_, nt_nasc_, nt_tail_tok_, logits_,
          rows, tpr, cp, oo);
      if (xt) set_args(k2, 11, nl);
      size_t g2[1] = {(size_t)(xt ? nt_groups_ / 2 : nt_groups_) * 1024}, l2[1] = {1024};
      launch_bytes(nt_tail_->size + nt_tail_sc_->size);
      run("nt_head_tail", k2, 1, g2, l2);
    }
    ++logits_gen_;
    am_head_ = false;  // (no argmax in these kernels yet: head_argmax falls back to the row's own search)
  }

  // ---- The small products of nt_front: a layer's controllers as int8, its router as f16
  // (router_t: turned like the experts' input, a chunk's; cv: a controller of ctrl each; dx, dm: its down matrix's
  //  halves, nt_gemm's form)
  struct NtSmall { cl_mem ctrl = nullptr, router = nullptr, router8 = nullptr, cv[4] = {}; InkMat router_t, dx[4],
      dm[4]; };
  std::vector<NtSmall> nts_;
  cl_mem nt_bank_ = nullptr;  // (the previous pass's blocks for this visit's messages, and how many: ink_forward)
  int nt_nbank_ = 0;
  bool nt_front_on() const { return nt_ && nt_front_ok_ && nt_sw("ARC_NT_FRONT", 1); }
  bool nt_front_ok_ = false;
  void nt_load_small(int il) {
    nts_.resize(hp.n_layer);
    const std::string p = "blk." + std::to_string(il) + ".";
    const int E = hp.n_embd, G = E / 64;  // (36 groups of 64 columns)
    {
      const std::vector<float> w = [&] {
        const GgufTensor& t = f_.get(p + "ffn_gate_inp.weight");
        if ((int)t.dims[0] != E || (int)t.dims[1] !=
            hp.n_expert) throw std::runtime_error("Neutrino-2: unexpected router");
        std::vector<float> v((size_t)E * hp.n_expert);
        dequant_row(t.type, t.data, (int)v.size(), v.data());
        return v;
      }();
      std::vector<uint16_t> r(w.size());
      for (int e = 0; e < hp.n_expert; ++e)
        for (int c = 0; c < E; ++c) r[(size_t)c * hp.n_expert + e] = f32_to_fp16(w[(size_t)e * E + c]);
      nts_[il].router = buf(r.size() * 2, r.data());
      // (the same as int8: a sub-group's 64 columns [16 dwords][experts], then the experts' scales)
      const int NE = hp.n_expert, P = 17 * NE;
      std::vector<uint32_t> q((size_t)G * P);
      for (int g = 0; g < G; ++g)
        for (int e = 0; e < NE; ++e) {
          const float* v = &w[(size_t)e * E + g * 64];
          float a = 0;
          for (int i = 0; i < 64; ++i) a = std::max(a, std::fabs(v[i]));
          const float s = a / 127.0f;
          for (int i = 0; i < 64; ++i)
            q[(size_t)g * P + i / 4 * NE + e] |= (uint32_t)(uint8_t)(int8_t)std::lrintf(a > 0 ? v[i] / s : 0.0f) << (8
                * (i % 4));
          memcpy(&q[(size_t)g * P + 16 * NE + e], &s, 4);
        }
      nts_[il].router8 = buf(q.size() * 4, q.data());
      if (nt_xw_on()) {
        const neutrino::Rotation rot = nt_->rotation(p + "ffn_gate_up_exps");
        nts_[il].router_t = nt_tmat(NE, E, 0, [&](int i, float* out) { rot.apply(&w[(size_t)i * E], out); });
      }
    }
    if (il < ink_.start || il >= ink_.end) return;
    // (row r's 64 values from column c0 as int8 with one scale: Q8_0's own when its two blocks share theirs)
    auto piece = [&](const GgufTensor& t, int r, int c0, int8_t* q) {
      const size_t rb = t.nbytes / t.dims[1];
      if (t.type == GGML_Q8_0) {
        const uint8_t* b = t.data + r * rb + (size_t)c0 / 32 * 34;
        if (!memcmp(b, b + 34, 2)) {
          uint16_t h;
          memcpy(&h, b, 2), memcpy(q, b + 2, 32), memcpy(q + 32, b + 36, 32);
          return fp16_to_f32(h);
        }
      }
      std::vector<float> v(t.dims[0]);
      dequant_row(t.type, t.data + r * rb, (int)v.size(), v.data());
      float a = 0;
      for (int i = 0; i < 64; ++i) a = std::max(a, std::fabs(v[c0 + i]));
      for (int i = 0; i < 64; ++i) q[i] = (int8_t)std::lrintf(a > 0 ? v[c0 + i] * 127.0f / a : 0.0f);
      return a / 127.0f;
    };
    constexpr int P = 1024 + 64;  // (a piece: [16 dwords][64 rows], then the rows' scales)
    std::vector<uint32_t> m((size_t)4 * G * 4 * P);
    static const char* kc[4] = {"q", "k", "v", "ffn"};
    for (int c = 0; c < 4; ++c) {
      const std::string lp = p + "loop_" + kc[c] + "_ctrl_";
      const GgufTensor &dn = f_.get(lp + "down.weight"), &gn = f_.get(lp + "gain.weight"), &fg = f_.get(lp
          + "forget.weight");
      if ((int)dn.dims[0] != 2 * E || (int)dn.dims[1] != 64 || (int)gn.dims[0] != 64 || (int)gn.dims[1] != E
          || gn.dims != fg.dims)
        throw std::runtime_error("Neutrino-2: unexpected controller of layer " + std::to_string(il));
      if (nt_xw_on()) {
        const size_t rb = dn.nbytes / dn.dims[1];
        for (int h = 0; h < 2; ++h)
          (h ? nts_[il].dm : nts_[il].dx)[c] = nt_tmat(64, E, 0, [&](int i, float* out) {
            std::vector<float> v(dn.dims[0]);
            dequant_row(dn.type, dn.data + i * rb, (int)v.size(), v.data());
            memcpy(out, v.data() + h * E, (size_t)E * 4);
          });
      }
#pragma omp parallel for
      for (int g = 0; g < G; ++g)
        for (int s = 0; s < 4; ++s) {
          uint32_t* o = &m[((size_t)(c * G + g) * 4 + s) * P];
          for (int r = 0; r < 64; ++r) {
            int8_t q[64];
            const float f = s < 2 ? piece(dn, r, s * E + g * 64, q) : piece(s == 2 ? gn : fg, g * 64 + r, 0, q);
            for (int u = 0; u < 16; ++u) memcpy(&o[u * 64 + r], q + 4 * u, 4);
            memcpy(&o[1024 + r], &f, 4);
          }
        }
    }
    nts_[il].ctrl = buf(m.size() * 4, m.data());
  }
  // nt_front: a visit's attention inputs (ffn false), or its FFN input with the choice of experts
  void nt_front(const InkSlot& S, bool msgs, int nb, bool ffn, cl_mem cur_in, bool push, bool chain, int T = 1) {
    const int ip = S.ip;
    const InkLayer& L = inkl_[ip];
    // (NS states to mix, NB of the loop's messages; the kernel is built for up to 5 and 3, without or with messages)
    const int NS = ffn || L.res_q ? nb + 1 : 0, NB = msgs ? nt_nbank_ + 1 : 0;
    if (NS > 5 || NB > 3) throw std::logic_error("Neutrino-2: more states than nt_front takes");
    const bool one = !L.glob && !msgs, lr = !ffn && ntv_[ip].in.lr;
    std::string d = "-DNT_FRONT -DFEPS=" + flt_def(hp.eps) + " -DNS=5 -DNB=" + (NB ? "3" : "0") + (lr ? " -DLR" : "");
    if (ffn) d += " -DFFN -DNU=" + std::to_string(hp.n_expert_used) + " -DRSCALE=" + flt_def(ink_.wscale != 0.0f
        ? ink_.wscale : 1.0f);
    const int fr = nt_sw("ARC_NT_FR", 2);
    if (fr & 1) d += " -DFR_PF";
    if (fr & 2) d += " -DFR_R8";
    // (GPUs with prefetches in OpenCL C and the wide loads of inline vISA: what is needed later asked for at the start;
    //  and for one token ARC_NT_FRH (1) more work-groups on idle Xe-cores that bring the matrices into the big cache)
    if (nt_x_) d += " -DFR_EARLY";
    const int hel = nt_x_ && (NB || ffn) && T == 1 ? nt_sw("ARC_NT_FRH", 1) : 0;
    if (hel) d += " -DFR_HELP";
    d += " " + nt_opt();
    cl_kernel k = kernel("nt", d, "nt_front");
    cl_mem no = ink_dummy_;
    const int64_t bs = (int64_t)max_chunk * hp.n_embd;
    int nq = ffn ? 1 : L.nq;
    cl_mem w[3] = {L.fn, L.fn, L.fn};
    if (!ffn)
      for (int j = 0; j < 3; ++j) w[j] = L.glob ? L.inorm[j] : L.an;
    const NtNf& A = ntv_[ip].in;
    set_args(k, 0, ink_blocks_, bs, ffn ? ink_cur_ : cur_in, ffn ? L.ffn_res_q : L.res_q ? L.res_q : no, nq, NB > 1
        ? nt_bank_ : no,
             NB ? ink_bank_out_ : no, NB ? L.msg_q : no, NB ? nts_[ip].ctrl : no, w[0], w[1], w[2], ffn
                 ? ntl_[ip].gu.rot : A.rot,
             ffn ? nt_aq_ : nt_naq_, ffn ? nt_asc_ : nt_nasc_, lr ? A.bl : no, lr ? A.bs : no, nt_lc_,
                 std::array<int32_t, 4>{NS, NB, push, T | T << 8});
    if (ffn) {
      float cs = 1.0f / std::sqrt((float)(ink_.nc + 1));
      int mode = chain ? 2 : push ? 1 : 0;
      set_args(k, 19, T > 1 ? S.save[2] : ink_ao_, L.post_conv, S.conv[2], cs, push ? ink_blockv_[nb - 1] : no, chain
          ? ink_bank_ : no, mode, cur_in,
               fr & 2 ? nts_[ip].router8 : nts_[ip].router, ink_ebias(ip), ink_esc_dn(ip), mtiles_, T > 1 ? mids_
                   : stok_, T > 1 ? mwts_ : swt_, minv_, nt_drop());
    }
    size_t gws[2] = {(size_t)36 * 16 * (1 + hel), (size_t)(ffn || one ? 1 : 3) * T}, lws[2] = {36 * 16, 1};
    run(ffn ? "nt_front_ffn" : "nt_front_attn", k, 2, gws, lws);
    static const bool ts = getenv("ARC_NT_TS") != nullptr;  // (with ARC_NT_OPT=-DFR_TS=0: the steps' times, clocks)
    if (ts) {
      uint32_t v[11];
      CL_CHECK(clEnqueueReadBuffer(cl_.queue, nt_lc_, CL_TRUE, 512, sizeof v, v, 0, nullptr, nullptr));
      std::string s;
      for (int i = 1; i < 11; ++i) s += " " + std::to_string((int32_t)(v[i] - v[0]));
      zlog::eprintf("ts %s NS %d NB %d push %d:%s\n", ffn ? "ffn" : "attn", NS, NB, (int)push, s.c_str());
    }
  }

  // ---- The K / V cache as int8 (neutrino_a.cl), half of f16's memory, and the attention over it on the matrix units
  bool nt_kv8_ = false;  // (set at load, before the caches are made)
  std::vector<cl_mem> nt_relb_;  // (a layer's distance bias for them: [8 pairs of terms][ext + 96] halves, backwards)
  // bytes of a visit's K (or V) cache of `cap` positions: the values, then a scale a (head, position)
  size_t nt_kv_bytes(int cap, int bits = 8) const { return (size_t)cap * hp.n_head_kv * (hp.head_dim * bits / 8 + 4); }
  // The global layers' caches, the ones that grow with the context: ARC_NT_KV=64 keys in 6 bits, values in 4 (the
  // default from 64K tokens of context on: as good at recalling facts as f16, KL of ordinary text +0.001), 84 keys
  // int8, 4 both in 4 (KL +0.005: a key's error goes through the softmax), 8 both int8; 16 all f16 with Inkling's
  // kernels
  static int nt_kv_bits(int ctx) {
    const int v = nt_sw("ARC_NT_KV", 0);
    return v ? v : ctx >= 65536 ? 64 : 8;
  }

  // (of cache slot s, a visit of a layer, with a context of c)
  bool nt_glob(int s) const { return nt_kv8_ && inkl_[ink_layer_phys(s)].glob; }
  int nt_kb(int s, int c) const { const int b = nt_kv_bits(c); return !nt_glob(s) ? 8 : b == 4 ? 4 : b == 64 ? 6 : 8; }
  int nt_vb(int s, int c) const { const int b = nt_kv_bits(c); return nt_glob(s) && (b == 4 || b == 64 || b == 84) ? 4
      : 8; }
  bool nt_attnp_on(int s) const { const int b = nt_kb(s, ctx); return nt_x_on() && (b == 8 || b == 6)
      && nt_sw("ARC_NT_ATTNP", 1); }
  bool nt_kv4(int s, int c) const { return nt_kb(s, c) < 8 || nt_vb(s, c) < 8; }
  std::string nt_kv_defs(int s) const { return " -DKB=" + std::to_string(nt_kb(s, ctx)) + " -DVB="
      + std::to_string(nt_vb(s, ctx)); }
  bool nt_kv8_wanted() const {
    static const bool unfused = getenv("ARC_INK_FUSE") && atoi(getenv("ARC_INK_FUSE")) == 0;
    return nt_x_ && nt_kv_bits(ctx) != 16 && hp.head_dim == 128 && hp.n_head == 3 * hp.n_head_kv && ink_.nrel == 16
        && !unfused &&
              ink_attn_dec_env() != 0 && !ink_attn_pp();
  }
  void nt_kv_init() {
    uint32_t slm = 0, wg = 0;
    nt_probe(slm, wg);
    nt_kv8_ = nt_kv8_wanted();
    if (nt_kv8_)
      for (int il = 0; il < hp.n_layer; ++il) nt_load_relb(il);
  }
  void nt_load_relb(int il) {
    nt_relb_.resize(hp.n_layer);
    const int ext = inkl_[il].ext, N = ink_.nrel, W = ext + 96;
    const GgufTensor& t = f_.get("blk." + std::to_string(il) + ".attn_rel_bias.weight");
    std::vector<float> v(t.nelements());
    dequant_row(t.type, t.data, (int)v.size(), v.data());
    std::vector<uint16_t> h((size_t)N * W, 0);
    for (int d = 0; d < ext; ++d)
      for (int j = 0; j < N; ++j) h[((size_t)(j / 2) * W + 48 + ext - 1 - d) * 2 + j % 2] = f32_to_fp16(v[(size_t)d * N
          + j]);
    nt_relb_[il] = buf(h.size() * 2, h.data());
  }
  void nt_kv_store(const InkSlot& S, cl_mem k, cl_mem v, int T) {  // (rows after their convolutions: normed, int8)
    int HK = hp.n_head_kv, cap = S.cap, p0 = pos;
    float th = ink_.qk_clip, eps = hp.eps;
    if (nt_kv4(S.slot, ctx)) {  // (a sub-group a row of a head's K, then one for each head and eight positions of V)
      cl_kernel k4 = kernel("nta", nt_kv_defs(S.slot), "nt_kv4");
      set_args(k4, 0, k, v, S.kc, S.vc, HK, cap, p0, th, eps, T);
      size_t g = (size_t)16 * HK * (T + (p0 + T - 1) / 8 - p0 / 8 + 1), l = 16;
      run("nt_kv4", k4, 1, &g, &l);
      return;
    }
    cl_kernel kk = kernel("nta", "", "nt_kv8");
    set_args(kk, 0, k, v, S.kc, S.vc, HK, cap, p0, th, eps);
    size_t g[2] = {(size_t)128 * 2 * HK, (size_t)T}, l[2] = {128, 1};
    run("nt_kv8", kk, 2, g, l);
  }
  // a prompt chunk's attention, all rows' finished output in ink_att_; or (dec) up to 8 rows with the keys in chunks,
  // their parts in ink_apart_ (ink_attn_dec's), which nt_oin or ink_attn_merge puts together
  void nt_attn(const InkSlot& S, int T, int p0, int win, bool dec) {
    const int H = hp.n_head, HK = hp.n_head_kv, NT = 10, hi = p0 + T - 1, lo = win > 0 ? std::max(0, p0 - win + 1) : 0;
    // (the chunks lie at fixed positions, so a token's are the same alone and in a verification)
    int ck = win > 0 ? nt_sw("ARC_NT_CKW", 192) : 64;
    while (dec && (p0 + 8) / ck - lo / ck + 1 > 64) ck *= 2;
    // (a global visit's keys in ~53 pieces, which keeps the threads busiest at depth: 303 -> 270 us a launch at 90,000
    //  tokens against 45; their length grows every 2,048 tokens only, so nearly every pass over the same tokens cuts
    //  them alike)
    if (dec && win <= 0) ck = std::max(64, ((p0 + 8 + 2047) / 2048 * 2048 / 53 + 63) / 64 * 64);
    int c0 = dec ? lo / ck : 0, nch = dec ? hi / ck - c0 + 1 : 1, ext = inkl_[S.ip].ext, cap = S.cap, HH = H, TT = T,
        P0 = p0, W = win;
    // (dec: a form for 1, 2, 4 or 8 rows, a row's result the same in each; one row fits in 128 registers: twice the
    //  threads)
    const int nrw = !dec || !nt_sw("ARC_NT_NRW", 1) ? 8 : T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    // (a prompt chunk on Xe2: nt_attnp, for the caches it knows. ARC_NT_ATTNP=0: nt_attn's prompt form)
    const bool np = !dec && nt_attnp_on(S.slot);
    if (nt_hq_ && !np && !dec) throw std::logic_error("Neutrino-2: halves for an attention that reads floats");
    cl_kernel k = kernel("nta", std::string(nrw == 1 ? "" : "-cl-intel-256-GRF-per-thread ") + "-DSST="
        + std::to_string(nt_sst_) + " " + (dec ? "-DCHUNKED -DNRW=" + std::to_string(nrw) : "-DROWNORM -DNT="
        + std::to_string(NT)) + nt_kv_defs(S.slot) +
                                    (np ? std::string(win > 0 ? " -DATTNP" : " -DATTNP -DFAR") + (nt_hq_ ? " -DHQ" : "")
                                        : std::string()) + " " + nt_opt(), np ? "nt_attnp" : "nt_attn");
    set_args(k, 0, ink_q_, ink_r_, ink_s_, dec ? ink_dummy_ : ink_g_, S.kc, S.vc, nt_relb_[S.ip], ext, HH, HK, P0, W,
        cap, TT, ck, c0, nch,
             dec ? ink_apart_ : ink_att_);
    if (!dec) {
      const InkLayer& L = inkl_[S.ip];
      float qt = ink_.qk_clip, rt = ink_.rel_clip, al = ink_.log_alpha, lf = ink_.log_floor;
      set_args(k, 18, L.q_clip, L.rel_clip, qt, rt, al, lf);
    }
    size_t g[2] = {dec ? (size_t)48 * nch : (size_t)(T + 8 * NT - 1) / (8 * NT) * NT * 48, (size_t)HK}, l[2] =
        {(size_t)(dec ? 48 : NT * 48), 1};
    launch_bytes((uint64_t)(hi - lo + 1) * HK * 2 * (hp.head_dim + 4));
    run(dec ? "nt_attn_dec" : "nt_attn", k, 2, g, l);
    if (!dec) return;
    ink_nch_ = nch;
    if (ink_no_merge_) return;
    cl_kernel km = ink_k("ink_attn_merge");
    int n = T * H * hp.head_dim;
    set_args(km, 0, ink_apart_, ink_g_, ink_att_, nch, n);
    ink_run1("ink_attn_merge", km, (size_t)n);
  }

  // a prompt chunk's router and controllers on the matrix units (false: the shared kernels run them)
  bool nt_small_on(int T) const { return nt_kv8_ && T > 8 && !nts_.empty() && nt_sw("ARC_NT_SMALL", 1); }
  bool nt_router(int il, cl_mem x, cl_mem out, int T) {
    if (!nt_small_on(T) || !nts_[il].router || hp.n_expert != 128 || hp.n_embd % 128) return false;
    cl_kernel k = kernel("nta", "-cl-intel-256-GRF-per-thread", "nt_router");
    int E = hp.n_embd, TT = T;
    set_args(k, 0, x, nts_[il].router, out, E, TT);
    size_t g[1] = {(size_t)(T + 7) / 8 * 16}, l[1] = {16};
    run("nt_router", k, 1, g, l);
    return true;
  }
  // A chunk's controllers of a visit in the products' form (ink_control's steps): the inputs' and the messages' rows
  // int8 in one launch, x once where all controllers have the same, and no normed copies in f32. in -> out [c0 .. c0 +
  // n)
  bool nt_ctl_on(int T) { return nt_ && nt_xw_on() && nt_small_on(T) && nt_sw("ARC_NT_CTL", 1); }
  cl_mem nt_cq_[6] = {}, nt_cs_[6] = {}, nt_csb_ = nullptr;
  void nt_controls(const InkLayer& L, cl_mem const* in, cl_mem const* out, int c0, int n, int T) {
    const int il = (int)(&L - inkl_.data()), nx = n == 1 || (in[0] == in[1] && in[1] == in[2]) ? 1 : 3;
    const size_t rows = (size_t)max_chunk * hp.n_embd;
    if (!nt_csb_) {  // (ink_cg_, the normed copies' place, holds the int8 rows)
      nt_csb_ = buf((size_t)6 * max_chunk * 4);
      for (int i = 0; i < 6; ++i) nt_cq_[i] = ink_sub(ink_cg_, i * rows, rows), nt_cs_[i] = ink_sub(nt_csb_, (size_t)i
          * max_chunk * 4, (size_t)max_chunk * 4);
    }
    cl_kernel k = kernel("nt", "-DNH=256" + nt_hs(), "nt_q1");
    int S = max_chunk;
    set_args(k, 0, in[0], nx == 1 ? in[0] : in[1], nx == 1 ? in[0] : in[2], ink_msgs_, nx, c0, ink_cg_, nt_csb_, S);
    size_t gws[3] = {9 * 16, (size_t)T, (size_t)(nx + n)}, lws[3] = {9 * 16, 1, 1};
    run("nt_q1", k, 3, gws, lws);
    for (int i = n - 1; i >= 0; --i) {  // (out[0] may be the x of all)
      const int xi = nx == 1 ? 0 : i;
      nt_gemm_run("ink_ctrl_down", nts_[il].dx[c0 + i], nt_cq_[xi], nt_cs_[xi], ink_lo_, T, 0);
      nt_gemm_run("ink_ctrl_down", nts_[il].dm[c0 + i], nt_cq_[nx + i], nt_cs_[nx + i], ink_lo_, T, 1);
      nt_ctrl(L, in[i], c0 + i, T, out[i]);
    }
  }
  bool nt_ctrl(const InkLayer& L, cl_mem x, int c, int T, cl_mem y = nullptr) {
    const int il = (int)(&L - inkl_.data()), E = hp.n_embd;
    if (!nt_small_on(T) || !nts_[il].ctrl || E != 2304) return false;
    cl_kernel k = kernel("nta", "-cl-intel-256-GRF-per-thread" + nt_hs(), "nt_ctrl");
    if (nts_[il].cv[c] == nullptr) nts_[il].cv[c] = ink_sub(nts_[il].ctrl, (size_t)c * 36 * 4 * 1088 * 4, (size_t)36 * 4
        * 1088 * 4);
    int moff = c * E, mst = 4 * E, EE = E, TT = T;
    set_args(k, 0, x, y ? y : x, ink_msgs_, ink_lo_, nts_[il].cv[c], EE, moff, mst, TT);
    size_t g[2] = {36 * 16, (size_t)(T + 7) / 8}, l[2] = {16, 1};
    run("nt_ctrl", k, 2, g, l);
    return true;
  }

  // One token through one layer visit: ink_layer's steps, the attention's matrices from their stored codes
  // (T > 1, nt_few: a verification's rows. The convolutions' states stay; their inputs are kept in S.save)
  void nt_layer1(int slot, bool msgs, int& nb, int T = 1) {
    const InkSlot& S = inks_[slot];
    const int ip = S.ip, E = hp.n_embd, KG = hp.n_head_kv * hp.head_dim, Mp = 16;
    const InkLayer& L = inkl_[ip];
    const NtVisit& X = ntv_[ip];
    const InkHp& k = ink_;
    cl_mem const cur_in = ink_sin_ ? ink_sin_ : ink_cur_;
    cl_mem in[3] = {cur_in, cur_in, cur_in};
    const bool front = nt_front_on();
    if (front) {
      nt_front(S, msgs, nb, false, cur_in, false, false, T);
    } else if (L.res_q) {
      if (L.nq == 1 && !msgs) {
        ink_mix(ink_blocks_, nb, cur_in, L.res_q, 1, ink_in_[0], T);
        in[0] = in[1] = in[2] = ink_in_[0];
      } else {
        ink_mix(ink_blocks_, nb, cur_in, L.res_q, L.nq, ink_in_[0], T, L.nq == 1 ? 2 : 1, ink_in_[1], ink_in_[2]);
        for (int j = 0; j < 3; ++j) in[j] = ink_in_[j];
      }
    } else if (msgs) {
      throw std::logic_error("Neutrino-2: a loop layer without a depth query");
    }
    if (!front && msgs && !ink_control3(L, in, T, Mp))
      for (int j = 0; j < 3; ++j) ink_control(L, in[j], j, T, Mp);
    const bool one = !L.glob && !msgs;
    if (front) {
    } else if (one) nt_in("nt_in", X.in, {in[0], nullptr, nullptr}, {L.an, nullptr, nullptr}, 1);
    else if (L.glob) nt_in("nt_in", X.in, {in[0], in[1], in[2]}, {L.inorm[0], L.inorm[1], L.inorm[2]}, 3);
    else nt_in("nt_in", X.in, {in[0], in[1], in[2]}, {L.an, L.an, L.an}, 3);
    nt_nf("nt_qkv", X.in, one, nt_no_, T);
    const cl_mem* nv = T > 1 ? nt_nvr_ : nt_nv_;
    struct Back {  // (the shared kernels' buffers point at this token's rows, then back)
      cl_mem *a[5], v[5];
      ~Back() { for (int i = 0; i < 5; ++i) *a[i] = v[i]; }
    } back{{&ink_q_, &ink_g_, &ink_r_, &ink_s_, &ink_k0_}, {ink_q_, ink_g_, ink_r_, ink_s_, ink_k0_}};
    ink_q_ = nv[0], ink_g_ = nv[1], ink_r_ = nv[2], ink_s_ = nv[3];
    nt_sst_ = 24;
    const bool rows = nt_sw("ARC_NT_ROWS", 1) && hp.head_dim == 128 && k.nrel == 16 && k.nc == 4;
    if (rows) {
      const bool kv4 = nt_kv4(S.slot, ctx);  // (their store is a launch of its own)
      cl_kernel kr = kernel("nt", kv4 ? "-DNT_ROWS -DKVROWS" : nt_kv8_ ? "-DNT_ROWS -DKV8" : "-DNT_ROWS", "nt_rows");
      int has = L.glob ? 1 : 0, HH = hp.n_head, HK = hp.n_head_kv, NR = k.nrel, cap = S.cap, at = pos % S.cap;
      float sc = 1.0f / std::sqrt((float)((L.glob ? 2 : 1) * k.nc + 1)), qt = k.qk_clip, rt = k.rel_clip, eps = hp.eps;
      std::array<float, 8> tau{};
      for (int t = 0; t < 8; ++t) tau[t] = L.glob ? 1.0f + k.log_alpha * std::log(std::max(1.0f, (float)(pos + t
          + 1) / k.log_floor)) : 1.0f;
      cl_mem no = ink_dummy_;
      set_args(kr, 0, nv[4], L.k_conv, has ? nv[6] : no, S.conv[0], nv[5], L.v_conv, has ? nv[7] : no, S.conv[1],
               has, sc, ink_q_, ink_r_, L.q_clip, L.rel_clip, qt, rt, tau, HH, HK, NR, eps, kv4 ? ink_kc_ : S.kc, kv4
                   ? ink_vc_ : S.vc, cap, at);
      set_args(kr, 25, T > 1 ? S.save[0] : no, T > 1 ? S.save[1] : no, T);
      size_t gws[2] = {(size_t)128 * (HH + 2 * HK), (size_t)T}, lws[2] = {128, 1};
      run("nt_rows", kr, 2, gws, lws);
      if (kv4) nt_kv_store(S, ink_kc_, ink_vc_, T);
    } else {
      cl_kernel k2 = ink_k("ink_conv1x2");
      int has = L.glob ? 1 : 0, nh = hp.n_head_kv, NC = k.nc, C = KG;
      float sc = 1.0f / std::sqrt((float)((L.glob ? 2 : 1) * NC + 1));
      set_args(k2, 0, nt_nv_[4], L.k_conv, L.glob ? nt_nv_[6] : ink_dummy_, S.conv[0], ink_kc_, nt_nv_[5], L.v_conv,
               L.glob ? nt_nv_[7] : ink_dummy_, S.conv[1], ink_vc_, has, nh, C, NC, sc);
      ink_run1("ink_conv1", k2, (size_t)2 * C);
      cl_kernel kr = ink_k("ink_rows_kv");
      int HH = hp.n_head, HK = hp.n_head_kv, DD = hp.head_dim, NR = k.nrel, gt = L.glob ? 1 : 0, p0 = pos, cap = S.cap,
          TT = T;
      float qt = k.qk_clip, rt = k.rel_clip, al = k.log_alpha, lf = k.log_floor, eps = hp.eps;
      set_args(kr, 0, ink_q_, ink_r_, ink_kc_, ink_vc_, HH, HK, DD, NR, L.q_clip, L.rel_clip, qt, rt, gt, al, lf, p0,
          eps,
               S.kc, S.vc, cap, TT);
      ink_rung("ink_rows_kv", kr, (size_t)(2 * HH + 2 * HK), 256);
    }
    const bool oin = nt_sw("ARC_NT_OIN", 1) && X.out.K == 3072 && hp.n_head == 24 && !ink_attn_pp();
    ink_no_merge_ = oin;  // (nt_oin merges the keys' chunks itself)
    ink_attn_dec(L, S, T, pos, L.glob ? 0 : k.swa, S.cap);
    ink_no_merge_ = false;
    if (oin) {
      cl_kernel ko = kernel("nt", std::string("-DNT_OIN") + (X.out.lr ? " -DLR" : ""), "nt_oin");
      int nch = ink_nch_;
      cl_mem no = ink_dummy_;
      set_args(ko, 0, ink_apart_, ink_g_, nch, X.out.rot, nt_naq_, nt_nasc_, X.out.lr ? X.out.bl : no, X.out.lr
          ? X.out.bs : no, nt_lc_);
      size_t gws[2] = {48 * 16, (size_t)T}, lws[2] = {48 * 16, 1};
      run("nt_oin", ko, 2, gws, lws);
    } else {
      nt_in("nt_o_in", X.out, {ink_att_, nullptr, nullptr}, {nullptr, nullptr, nullptr}, 1);
    }
    nt_nf("nt_o", X.out, true, T > 1 ? S.save[2] : ink_ao_, T);
    if (front) {
      const bool push = ip % k.block == 0, chain = push && nb == ink_chain_nb_;
      if (push) ++nb;
      nt_front(S, msgs, nb, true, cur_in, push, chain, T);
      if (chain) ink_chain_nb_ = -2;
      if (push) ink_sin_ = nullptr;
      nt_conv_ = S.conv[3], nt_csave_ = T > 1 ? S.save[3] : nullptr;
      nt_moe(ip, T, true);
      return;
    }
    if (ip % k.block == 0) {  // (a block's first layer: ink_layer)
      const bool chain = nb == ink_chain_nb_;
      ink_conv_push(ink_ao_, L.post_conv, S.conv[2], ink_cur_, E, T, cur_in, ink_blockv_[nb], chain ? ink_bank_
          : nullptr, nullptr);
      if (chain) ink_chain_nb_ = -2;
      ink_sin_ = nullptr;
      ++nb;
    } else {
      ink_conv(ink_ao_, L.post_conv, nullptr, S.conv[2], ink_tmp_, E, T, ink_cur_, nullptr);
    }
    ink_mix(ink_blocks_, nb, ink_cur_, L.ffn_res_q, 1, ink_xm_, T);
    if (msgs) ink_control(L, ink_xm_, 3, T, Mp);
    ink_rmsnorm(ink_xm_, E, L.fn, ink_xm_, T);
    ink_mm("ink_router", L.router, ink_xm_, ink_rl_, T, Mp);
    nt_conv_ = S.conv[3];
    nt_moe(ip, T);
    nt_check(ip, T);
  }

  // ARC_NT_CHECK=N or N@P, a debug check: the experts' output of N layer visits (from the first pass that reaches
  // position P), a pass's first, middle and last row, against the CPU decoder in f32 (neutrino::Reader): each row's
  // relative error, a line a row. The int8 activations leave about 1 %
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
    auto rd = [&](cl_mem b, size_t bytes, void* p) { CL_CHECK(clEnqueueReadBuffer(cl_.queue, b, CL_TRUE, 0, bytes, p, 0,
        nullptr, nullptr)); };
    std::vector<float> x((size_t)T * E), mo(x.size()), wt((size_t)T * NU), eg(hp.n_expert);
    std::vector<int32_t> inv((size_t)T * NU), sexp((size_t)T * NU);
    rd(ink_xm_, x.size() * 4, x.data()), rd(ink_mo_, mo.size() * 4, mo.data()), rd(swt_, wt.size() * 4, wt.data());
    rd(minv_, inv.size() * 4, inv.data()), rd(nt_sexp_, sexp.size() * 4, sexp.data()), rd(ink_esc_gu(ip), eg.size() * 4,
        eg.data());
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
      LOG_INF("ARC_NT_CHECK: layer %d, token %d of %d at %d: experts %d %d %d ..., error %.3f %% of the output\n", ip,
          t, T, pos,
              sexp[inv[(size_t)t * NU]], sexp[inv[(size_t)t * NU + 1]], sexp[inv[(size_t)t * NU + 2]], 100
                  * std::sqrt(ee / rr));
    }
  }
