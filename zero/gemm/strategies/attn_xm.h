// A prompt chunk's attention on the matrix units, eight rows at a time over the tiles of keys they see
// (zero/kernels/attn_xm.cl; ARC_ATTN_XM): Qwen4 on Xe2-LPG in fast mode, instead of attn_fx (every key) and attn_q8
//  with masks (QSA's blocks). A part of class Engine
// (zero/engine.h), included inside the class body, not a header of its own.

  cl_mem qx_tl_ = nullptr, qx_cnt_ = nullptr;  // (the row groups' tiles, engine_alloc.h pack_views or here; how many)
  size_t qx_stride() const { return (size_t)ctx / 16 + 8; }
  // (xp_list: a row group's blocks, filled up to a multiple of 32)
  size_t xp_stride() const { return ((size_t)ctx / 4 + 63) / 32 * 32; }
  size_t qx_tl_bytes() const { return std::max(((size_t)max_chunk / 8 + 1) * qx_stride() * 8, ((size_t)max_chunk
      + 15) / 16 * xp_stride() * 4); }
  // 16 rows over the blocks of 4 keys they see, packed, a whole core a work-group (zero/kernels/attn_xp.cl;
  // ARC_ATTN_XP): Qwen4's 8 q heads a K / V head, cores of 64 threads
  bool xp_on() const {
    const char* e = getenv("ARC_ATTN_XP");  // (read at each layer: runz --batch-cases compares its settings)
    return (!e || !*e || atoi(e) != 0) && hp.n_head == 8 * hp.n_head_kv && zrt::hw_threads() % 64 == 0 && ctx <= 262144;
  }
  bool qx_wanted() const {
    static const char* e = getenv("ARC_ATTN_XM");
    return (e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG) && cl_.xmx && !cl_.sg8 && hp.hc_xm()
        && !fn_precise() && opt.attn_int8 && hp.head_dim == 256 &&
           (hp.n_head == 16 || hp.n_head == 24) && hp.n_head_kv == 2 && !kv_v4r() && !kv_v4w() && !tp_on()
               && opt.pp_size <= 1;
  }
  bool qx_on(const Layer& L, int T) const {
    const char* e = getenv("ARC_ATTN_XM");  // (read at each layer too: runz --batch-cases compares its settings)
    return T > 8 && qx_tl_ && qx_wanted() && !(e && *e && atoi(e) == 0) && (L.qr == 0 || L.qr == 4) && ctx % 16 == 0;
  }
  // rows 0 .. T - 1 at position p0 into o_; sparse: qsa_mask_'s blocks, else every key before a row
  void qx_run(Layer& L, int T, int p0, bool sparse) {
    int stride = sparse ? (int)qx_stride() : 0, cap = ctx, nh = hp.n_head;
    if (!qx_tl_
        || !qx_cnt_) throw
        std::runtime_error("the prompt attention's lists were not allocated (ARC_ATTN_XM set after the start?)");
    if (sparse && xp_on()) {  // (every key seen, up to 2,048 of them: the form below is a little faster)
      const int groups = (T + 15) / 16;
      stride = (int)xp_stride();
      {
        if ((size_t)groups * stride
            * 4 > qx_tl_->size) throw std::logic_error("the prompt attention's lists do not fit their buffer");
        cl_kernel k = kernel("qxp", "-DXP_LIST", "xp_list");
        int qmw = qsa_mask_words(ctx);
        set_args(k, 0, qsa_mask_, qmw, p0, T, qx_tl_, qx_cnt_, stride);
        size_t g1 = (size_t)groups * 16, l1 = 16;
        run("qsa_list", k, 1, &g1, &l1);
      }
      cl_kernel k = kernel("qxp", "-cl-intel-256-GRF-per-thread -DXP_ATTN", "xp_attn");
      set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, nh, p0, T, o_, qx_tl_, qx_cnt_, stride);
      size_t gws[2] = {(size_t)groups * 512, (size_t)hp.n_head_kv}, lws[2] = {512, 1};
      launch_bytes(attn_bytes(hp.n_head_kv, hp.head_dim, p0 + T, T, nh, 0), attn_ops(nh, hp.head_dim, p0, T,
          hp.qsa_topk), true);
      run("attention", k, 2, gws, lws);
      return;
    }
    if (sparse) {
      cl_kernel k = kernel("qxm", "-DQX_LIST", "qx_list");
      int qmw = qsa_mask_words(ctx);
      set_args(k, 0, qsa_mask_, qmw, p0, T, qx_tl_, qx_cnt_, stride);
      size_t g1 = (size_t)(T + 7) / 8 * 16, l1 = 16;
      run("qsa_list", k, 1, &g1, &l1);
    }
    const int hpg = hp.n_head / hp.n_head_kv;
    for (int h0 = 0; h0 < hpg; h0 += 8) {  // (8 of a K / V head's q heads a launch; Flash Next's 12: then the other 4)
      const int nhg = std::min(8, hpg - h0);
      cl_kernel k = kernel("qxm", std::string("-cl-intel-256-GRF-per-thread -DQX_ATTN") + (hpg == 8 ? std::string()
          : " -DHPG=" + std::to_string(hpg) + " -DNHG=" + std::to_string(nhg) + " -DH0=" + std::to_string(h0)),
          "qx_attn");
      // (a dense chunk reads no list: bench/buf_pack_check.ps1 would take it for a use)
      set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, nh, p0, T, o_, sparse ? qx_tl_ : qx_cnt_, qx_cnt_,
          stride);
      size_t l = (size_t)nhg * 32, gws[2] = {(size_t)(T + 7) / 8 * l, (size_t)hp.n_head_kv}, lws[2] = {l, 1};
      if (!h0) launch_bytes(attn_bytes(hp.n_head_kv, hp.head_dim, p0 + T, T, nh, 0), attn_ops(nh, hp.head_dim, p0, T,
          sparse ? hp.qsa_topk : 0), true);
      run("attention", k, 2, gws, lws);
    }
  }

  // ---- which blocks a prompt chunk's rows see (zero/kernels/qsa_xm.cl; ARC_QSA_XM), instead of qsa_score and
  // qsa_select: qsa_mask_ as they leave it
  bool qs_on(const Layer& L, int T) const {
    const char* e = getenv("ARC_QSA_XM");  // (read at each layer: runz --batch-cases compares its settings)
    return T > 8 && (e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG) && cl_.xmx && !cl_.sg8 && hp.hc_xm()
        && !fn_precise() && hp.qsa_heads == 4 && hp.qsa_dim == 128 &&
           L.qr == 4 && !L.ix_kp && !hp.qsa_own && qsa_qxp_ && !tp_on() && ctx / 4 <= 32 * 24 * 128;
  }
  // nb: blocks complete at the chunk's end. The keys (int8, a scale each) and the scores of 128 rows lie in qsa_sc_,
  // the queries in qsa_qxp_
  void qs_run(Layer& L, int T, int p0, int nb, int ntop) {
    const int RP = 128;
    int lds = (nb + 127) / 128 * 128, qmw = qsa_mask_words(ctx);
    cl_mem sc = qsa_sc_, k8 = from(qsa_sc_, (size_t)RP * lds * 2), ks = from(qsa_sc_, (size_t)RP * lds * 2 + (size_t)lds
        * 128), qs = from(qsa_qxp_, ((size_t)max_chunk + 32) * 4 * 128);
    {
      cl_kernel k = kernel("qsm", "-cl-intel-256-GRF-per-thread -DQS_KEYS", "qs_keys");
      set_args(k, 0, L.pk, k8, ks, nb);
      size_t g1 = (size_t)(nb + 15) / 16 * 16, l1 = 16;
      run("qsa", k, 1, &g1, &l1);
    }
    {
      cl_kernel k = kernel("qsm", "-DQS_QUERY", "qs_query");
      set_args(k, 0, qsa_qx_, qsa_qxp_, qs, T);
      size_t g1 = (size_t)(T + 1) / 2 * 16, l1 = 16;
      run("qsa", k, 1, &g1, &l1);
    }
    // (qs_select: groups of 128 blocks a thread holds, threads a row)
    const int vn = nb <= 32 * 6 * 128 ? 6 : 24, nt = (nb + vn * 128 - 1) / (vn * 128);
    for (int r0 = 0; r0 < T; r0 += RP) {
      int R = std::min(RP, T - r0);
      {
        cl_kernel k = kernel("qsm", "-cl-intel-256-GRF-per-thread -DQS_SCORE", "qs_score");
        set_args(k, 0, qsa_qxp_, qs, k8, ks, sc, r0, R, lds);
        size_t g1 = xm_groups() * 512, l1 = 512;
        run("qsa_score", k, 1, &g1, &l1);
      }
      cl_kernel k = kernel("qsm", "-cl-intel-256-GRF-per-thread -DQS_SELECT -DVN=" + std::to_string(vn), "qs_select");
      set_args(k, 0, sc, lds, r0, p0, ntop, qsa_mask_, qmw);
      size_t l1 = (size_t)nt * 32, g1 = R * l1;
      run("qsa_select", k, 1, &g1, &l1);
    }
  }
  // ---- one row's attention: its splits combined, the output gated and quantized in one launch (ops_attn.cl
  // attn_comb_gate), not two
  int comb_gate_M_ = 0;  // (layer_attn: the output product's rows where this pass may, -1 once done)
  bool comb_gate_on(int T) const {
    return T == 1 && batch_.empty() && hp.qwen4 && hp.hc_xm() && !fn_precise() && gemm_kind() == gemm::Kind::Xe2LPG
        && hp.head_dim == 256 && opt.attn_int8 && v4r_opt().empty() && h8f_defs_.empty() && !tp_on() &&
           !dbg_rows && step1(32);
  }
  bool comb_gate(int ns) {
    if (comb_gate_M_ <= 0) return false;
    int nn = hp.n_head, M = comb_gate_M_, a32 = act32_for(true);
    cl_kernel k = kernel("ops", "-DCOMB_GATE", "attn_comb_gate");
    set_args(k, 0, apart_, ns, nn, big_, M, aq_, asc_, absum_, a32);
    size_t g1 = (size_t)nn * 256, l1 = 256;
    launch_bytes(attn_comb_bytes(hp.head_dim, nn, ns));
    run("attn_combine", k, 1, &g1, &l1);
    comb_gate_M_ = -1;
    return true;
  }
  // ---- the same for a pass of 1 - 8 rows (generation, a check of drafts; ARC_QSA_XM1): qsa_tq leaves the queries as
  // int8, the pooled keys are kept as int8 beside the floats (pk8: qs_keys' layout, then a scale a block), a new block
  // added when one is complete; scores and choice as a chunk's, with the list of tiles attn_decode takes. Before: 10 MB
  // of float keys a layer at 80,000 tokens, and the choice by one work-group of 8 threads
  // (lds, a multiple of 128 blocks, may lie past the last)
  size_t qs1_ks_off() const { return ((size_t)qsa_blocks(ctx) + 143) / 16 * 16 * 128; }
  bool qs1_wanted(const Layer& L) const {
    const char* e = getenv("ARC_QSA_XM1");
    return (e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG) && cl_.xmx && !cl_.sg8 && hp.hc_xm()
        && !fn_precise() && hp.qsa_heads == 4 && hp.qsa_dim == 128 && L.qr == 4 && !L.ix_kp &&
           !hp.qsa_own && opt.slots <= 1 && !tp_on() && opt.pp_size <= 1 && ctx / 4 <= 32 * 24 * 128;
  }
  bool qs1_on(const Layer& L, int T) const {
    const char* e = getenv("ARC_QSA_XM1");  // (read at each layer: tests switch it)
    return T <= 8 && L.pk8 && qsa_qxp_ && qsa_tl_ && attn_plan().qsl && batch_.empty() && !(e && *e && atoi(e) == 0);
  }
  // ---- the attention of a check of 2 - 4 rows of drafts, a tile read once for all of them (zero/kernels/attn_rows.cl;
  // ARC_ATTN_JOIN=0: attn_decode row by row)
  cl_mem ar_ul_ = nullptr;  // (the rows' tiles as one list)
  bool ar_on(int T) const {
    const char* e = getenv("ARC_ATTN_JOIN");
    return T >= 2 && T <= 4 && !(e && *e && atoi(e) == 0) && qsa_listed_ && batch_.empty() && hp.qwen4 && hp.hc_xm()
        && !fn_precise() && gemm_kind() == gemm::Kind::Xe2LPG && cl_.xmx && !cl_.sg8 &&
           hp.head_dim == 256 && hp.n_head == 8 * hp.n_head_kv && hp.n_head_kv <= 4 && xm_groups() == 8
               && v4r_opt().empty() && ctx <= 262144 && ctx % 16 == 0 && !dbg_rows;
  }
  void ar_run(Layer& L, int T, int pos0) {
    if (!ar_ul_) ar_ul_ = buf(((size_t)ctx / 16 + 16) * 4);
    int nh = hp.n_head, nkv = hp.n_head_kv, cap = ctx, p0 = pos0;
    {
      cl_kernel k = kernel("arw", "-DAR_UNION -DTR=" + std::to_string(T), "ar_union");
      int qmw = qsa_mask_words(ctx);
      set_args(k, 0, qsa_mask_, qmw, p0, ar_ul_);
      const size_t l1 = std::min<size_t>(512, ((size_t)(pos0 + T) / 512 + 16) / 16 * 16), g1 = l1;
      run("qsa", k, 1, &g1, &l1);
    }
    // (256 threads with 256 registers each)
    const int tr = T > 2 ? 4 : 2, lsg = tr == 4 ? 4 : 2, ns = 256 / (nkv * lsg);
    cl_kernel k = kernel("arw", "-cl-intel-256-GRF-per-thread -DAR_ATTN -DTR=" + std::to_string(tr), "ar_attn");
    set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, nh, p0, T, apart_, ar_ul_);
    size_t gws[2] = {(size_t)ns * lsg * 16, (size_t)nkv}, lws[2] = {(size_t)lsg * 16, 1};
    launch_bytes(attn_bytes(nkv, hp.head_dim, std::min(pos0 + T, 2 * hp.qsa_topk), 1, nh, ns), attn_ops(nh, hp.head_dim,
        pos0, T, hp.qsa_topk));
    run("attention", k, 2, gws, lws);
    attn_combine_rows(ns, nh, hp.head_dim, 0, T);
  }
  cl_mem qs1_qs() { return from(qsa_qxp_, ((size_t)max_chunk + 32) * 4 * 128); }
  void qs1_run(Layer& L, int T, int p0, int nb, int ntop) {
    int lds = (nb + 127) / 128 * 128, qmw = qsa_mask_words(ctx), r0 = 0, tls = qsa_tls(ctx);
    cl_mem ks = from(L.pk8, qs1_ks_off());
    if (L.pk8_n < nb) {
      if (nb - L.pk8_n <= 8) {
        cl_kernel k = kernel("qsm", "-DQS_KEY1", "qs_key1");
        int b0 = L.pk8_n;
        set_args(k, 0, L.pk, L.pk8, ks, b0);
        size_t g1 = (size_t)(nb - b0) * 16, l1 = 16;
        run("qsa", k, 1, &g1, &l1);
      } else {
        cl_kernel k = kernel("qsm", "-cl-intel-256-GRF-per-thread -DQS_KEYS", "qs_keys");
        set_args(k, 0, L.pk, L.pk8, ks, nb);
        size_t g1 = (size_t)(nb + 15) / 16 * 16, l1 = 16;
        run("qsa", k, 1, &g1, &l1);
      }
      L.pk8_n = nb;
    }
    {
      cl_kernel k = kernel("qsm", "-cl-intel-256-GRF-per-thread -DQS_SCORE", "qs_score");
      set_args(k, 0, qsa_qxp_, qs1_qs(), L.pk8, ks, qsa_sc_, r0, T, lds);
      size_t g1 = xm_groups() * 512, l1 = 512;
      launch_bytes((uint64_t)lds * 132);
      run("qsa_score", k, 1, &g1, &l1);
    }
    // (block nb, the incomplete one, included)
    const int vn = nb < 32 * 6 * 128 ? 6 : nb < 32 * 10 * 128 ? 10 : 24, nt = nb / (vn * 128) + 1;
    cl_kernel k = kernel("qsm", "-cl-intel-256-GRF-per-thread -DQS_SELECT -DQS_LIST -DVN=" + std::to_string(vn),
        "qs_select");
    set_args(k, 0, qsa_sc_, lds, r0, p0, ntop, qsa_mask_, qmw, qsa_tl_, tls);
    size_t l1 = (size_t)std::min(nt, 32) * 32, g1 = T * l1;
    run("qsa_select", k, 1, &g1, &l1);
    qsa_listed_ = true;
  }
