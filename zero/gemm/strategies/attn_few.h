// The attention of a small pass, 1 - 16 rows, on the matrix units (zero/kernels/attn_few.cl; ARC_ATTN_FEW, default on):
// models of the attention plan's sized prep, Muse Glimmer, on Xe2-LPG. Instead of attn_split and attn_combine, which
// read the keys again for every four rows. Notes: docs/glimmer-prefill-log.md. A part of class Engine (zero/engine.h),
// included inside the class body, not a header of its own.

  bool few_on(int hd, int hpg) const {
    static const char* e = getenv("ARC_ATTN_FEW");
    if (e && *e && atoi(e) == 0) return false;
    return cl_.xmx && !cl_.sg8 && gemm_kind() == gemm::Kind::Xe2LPG && !attn_hpg_differs() && kv8_sb(hd) == 1 &&
           kv8_ring() == 0 && attn_plan().prep == gemm::AttnPrep::Sized && hd == 128 && hpg == 16;
  }
  void few_run(const char* name, Layer& L, int cap, int nkv, int hpg, int hd, int p0, int T, int win) {
    const int nhw = 4, nb = T > 8 ? 2 : 1, nst = T > 8 ? 4 : 8;
    cl_kernel k = kernel("afw", "-cl-intel-256-GRF-per-thread -DHD=" + std::to_string(hd) + " -DHPG=" +
                                    std::to_string(hpg) + " -DNHW=" + std::to_string(nhw) + " -DNB=" +
                                    std::to_string(nb) + " -DNST=" + std::to_string(nst) +
                                    (tree_pass_ ? " -DTREE" : ""), "attn_few");
    int nh = hp.n_head, t = T;
    set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, nh, p0, t, o_, win, apart_);
    if (tree_pass_) {
      cl_kernel kt = tree_kernel("attn_tail");
      set_args(kt, 0, L.kq, L.ksc, L.vq, L.vsc, cap, p0, tree_buf_, tree_tk_, tree_tks_, tree_tv_, tree_tvs_);
      size_t g3[3] = {32, (size_t)nkv, (size_t)T}, l3[3] = {16, 1, 1};
      run("attn_tail", kt, 3, g3, l3);
      set_args(k, 13, tree_buf_, tree_tk_, tree_tks_, tree_tv_, tree_tvs_);
    }
    size_t lws[2] = {(size_t)16 * nst * nhw * nb, 1}, gws[2] = {lws[0], (size_t)nkv * (hpg / nhw)};
    const int keys = win ? std::min(p0 + T, win + T - 1) : p0 + T;
    launch_bytes(attn_bytes(nkv, hd, keys, T, nh, 8), attn_ops(nh, hd, p0, T, win), true);
    run(name, k, 2, gws, lws);
  }

  // ---- a tree of drafts checked in one pass: row 0 the token, row j + 1 draft j, its parent's row draft_parent[j].
  // Every row sees the keys before the pass and its own branch, at the positions they would have alone (attn_few.cl
  // -DTREE): the bits of the same tokens decoded one by one. The accepted branch is then brought together in the caches
 public:
  std::vector<int> draft_parent;  // (of the last mtp_draft's drafts; empty: a path)
  bool tree_ok = false;           // (the caller walks a tree: tree_next, verify_tree_done)
  // the row that follows `row` with token t in the last checked drafts; -1: none
  int tree_next(int row, int t) const {
    if (draft_parent.empty()) return row < (int)last_drafts_.size() && last_drafts_[row] == t ? row + 1 : -1;
    for (int j = 0; j < (int)draft_parent.size(); ++j)
      if (draft_parent[j] == row && last_drafts_[j] == t) return j + 1;
    return -1;
  }
  // the accepted rows in order (without row 0) of the last verify()
  void verify_tree_done(const std::vector<int>& rows) {
    const int n = (int)rows.size(), p0 = pos - 1 - (int)last_drafts_.size();
    bool moved = false;
    for (int i = 0; i < n; ++i) moved = moved || rows[i] != i + 1;
    if (moved) {
      int path[17] = {0};
      for (int i = 0; i < n; ++i) path[i + 1] = rows[i];
      CL_CHECK(clEnqueueWriteBuffer(cl_.queue, tree_path_, CL_TRUE, 0, sizeof path, path, 0, nullptr, nullptr));
      cl_kernel k = tree_kernel("attn_move");
      for (auto& L : layers_) {
        const int cap = att_cap(L.att, ctx);
        set_args(k, 0, L.kq, L.ksc, L.vq, L.vsc, cap, p0, tree_path_, n);
        size_t g[2] = {(size_t)hp.head_dim / 4 + hp.head_dim + 1, (size_t)hp.n_head_kv};
        run("attn_move", k, 2, g, nullptr);
      }
      // (the rows DFlash2 and the head keep: a row moves up or stays, in order)
      const size_t E4 = (size_t)hp.n_embd * 4;
      for (int i = 1; i <= n; ++i)
        if (path[i] != i) {
          if (dfl_) CL_CHECK(clEnqueueCopyBuffer(cl_.queue, dfl_acc_[0], dfl_acc_[0], path[i] * E4, i * E4, E4, 0,
                                                 nullptr, nullptr));
          CL_CHECK(clEnqueueCopyBuffer(cl_.queue, hver_, hver_, path[i] * E4, i * E4, E4, 0, nullptr, nullptr));
        }
    }
    draft_parent.clear();
    verify_done(n);
  }

 private:
  bool tree_pass_ = false;  // (the pass at hand checks a tree)
  cl_mem tree_buf_ = nullptr, tree_rpos_ = nullptr, tree_path_ = nullptr;
  cl_mem tree_tk_ = nullptr, tree_tks_ = nullptr, tree_tv_ = nullptr, tree_tvs_ = nullptr;
  bool tree_can() const {
    return tree_ok && dfl_ && batch_.empty() && g4_few16() && !hp.hc && hp.n_head_kv > 0 &&
           few_on(hp.head_dim, hp.n_head / hp.n_head_kv) && opt.attn_int8;
  }
  cl_kernel tree_kernel(const char* name) {
    return kernel("afw", "-DHD=" + std::to_string(hp.head_dim) + " -DHPG=" + std::to_string(hp.n_head / hp.n_head_kv) +
                             " -DNHW=4 -DNB=1 -DNST=8 -DTREE", name);
  }
  // the rows' depths and branches for the kernels (verify)
  void tree_begin() {
    const int T = 1 + (int)draft_parent.size();
    if (!tree_buf_) {
      const size_t blocks = (size_t)16 * hp.n_head_kv * 2;
      tree_buf_ = buf(16 * 17 * 4), tree_rpos_ = buf(16 * 4), tree_path_ = buf(17 * 4);
      tree_tk_ = buf(blocks * hp.head_dim * 16), tree_tv_ = buf(blocks * hp.head_dim * 16);
      tree_tks_ = buf(blocks * 64), tree_tvs_ = buf(blocks * 64);
    }
    int t[16 * 17] = {0}, rp[16] = {0};
    rp[0] = pos;
    for (int m = 1; m < T; ++m) {
      const int p = draft_parent[m - 1], d = t[p] + 1;
      t[m] = d, rp[m] = pos + d;
      for (int i = 0; i < d; ++i) t[16 + 16 * m + i] = t[16 + 16 * p + i];
      t[16 + 16 * m + d] = m;
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, tree_buf_, CL_TRUE, 0, sizeof t, t, 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, tree_rpos_, CL_TRUE, 0, sizeof rp, rp, 0, nullptr, nullptr));
    tree_pass_ = true;
  }
