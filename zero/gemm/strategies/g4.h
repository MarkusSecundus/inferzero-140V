// The prompt products of 4-bit weights as they are (zero/kernels/gemm_g4.cl; ARC_GEMM_G4): Muse Glimmer 1.5's INT4 file
// on Xe2-LPG, instead of H8, which unpacks and rotates every matrix again for each chunk. A matrix takes it when it is
// Q4_K and every superblock has one scale and one minimum (g4_fits, looked at once when it is loaded), as files made
// from Meta's INT4 weights have them. The inputs are the engine's int8 rows with a scale for 256 columns; one scale a
// token was too coarse (KL 0.031 against 0.002). Notes: docs/glimmer-prefill-log.md. A part of class Engine
// (zero/engine.h), included inside the class body, not a header of its own.

  // (one buffer each, for the input of the product at hand: g4_mm's aq, ag, gs, asc)
  cl_mem g4_aq_ = nullptr, g4_ag_ = nullptr, g4_gs_ = nullptr, g4_asc_ = nullptr;
  size_t g4_cap_[2] = {0, 0};                    // (rows, columns they are made for)
  const GpuWeight* g4_owner_[kRoles] = {};       // (whose panels a role's staging buffer holds)

  // the matrices loaded now may take it
  bool g4_wanted() const {
    static const char* e = getenv("ARC_GEMM_G4");
    if (e && *e && atoi(e) == 0) return false;
    return cl_.xmx && !cl_.sg8 && gemm_kind() == gemm::Kind::Xe2LPG && !q2mm_ && !tp_on() && opt.pp_size <= 1 &&
           !opt.dry && !opt.no_weights && zrt::hw_threads() % 64 == 0;
  }
  // every Q4_K superblock (144 bytes: d, dmin, eight scales and eight minimums of 6 bits, the codes) with one scale and
  // one minimum
  static bool g4_fits(const uint8_t* p, size_t nbytes) {
    for (const uint8_t* e = p + nbytes; p + 144 <= e; p += 144) {
      const uint8_t *s = p + 4, *m = p + 8, *h = p + 12;
      const uint8_t s0 = s[0] & 63, m0 = m[0] & 63;
      // (the scales 0 - 3 and 4 - 7: 6 bits in s, 2 + 4 bits in s and h; quants.h)
      const uint8_t st = (uint8_t)(s0 | (s0 >> 4) << 6), mt = (uint8_t)(m0 | (m0 >> 4) << 6),
                    ht = (uint8_t)((s0 & 15) | (m0 & 15) << 4);
      for (int i = 0; i < 4; ++i)
        if (s[i] != st || m[i] != mt || h[i] != ht) return false;
    }
    return true;
  }
  // chunks of ARC_G4_MIN rows and more
  bool g4_takes(const GpuWeight& w, int Mp) const {
    if (w.g4r) return cur_T_ > 16;  // (nothing else reads its panels; up to 16 rows: g4_small)
    static const int min_rows = getenv("ARC_G4_MIN") ? std::max(9, atoi(getenv("ARC_G4_MIN"))) : 64;
    return w.g4 && cur_T_ >= min_rows && Mp % 32 == 0 && !spec_ && g4_switch();
  }
  // act32_for for the input of w's product: scales for 256 columns where it is this one
  int act32_g4(const GpuWeight& w, int Mp, bool sensitive) const {
    return g4_takes(w, Mp) ? 0 : act32_for(sensitive);
  }
  static bool g4_switch() {  // (read at each call: runz --batch-cases compares its settings)
    const char* e = getenv("ARC_GEMM_G4");
    return !e || !*e || atoi(e) != 0;
  }
  cl_kernel g4_kernel(const std::string& defs, const char* name) {
    const bool mm = !strcmp(name, "g4_mm"), mv = !strcmp(name, "g4_mv");
    const char* part = mm ? "-cl-intel-256-GRF-per-thread -DG4_MM" : mv ? "-DG4_MV" : "-DG4_AUX";
    cl_kernel k = kernel("g4", part + defs, name);
    // (the products' inline code changes registers in place: spilled, they would be wrong)
    if ((mm || mv) && !g4_seen_.count(k)) {
      ze_kernel_properties_t p{};
      p.stype = ZE_STYPE_KERNEL_PROPERTIES;
      if (zeKernelGetProperties(k->k, &p) != ZE_RESULT_SUCCESS || p.spillMemSize)
        throw std::runtime_error("gemm_g4.cl: this driver spills its registers (" + std::to_string(p.spillMemSize) +
                                 " bytes), the results would be wrong: ARC_GEMM_G4=0");
      g4_seen_.insert(k);
    }
    return k;
  }
  std::set<cl_kernel> g4_seen_;
  int g4_loaded_ = 0;  // (matrices that take it)

  // the input buffers for rows of up to K columns
  void g4_room(int Mp, int K) {
    if ((size_t)Mp <= g4_cap_[0] && (size_t)K <= g4_cap_[1]) return;
    const size_t M = std::max<size_t>(max_chunk, Mp), k = std::max<size_t>(std::max(hp.n_ff, hp.n_embd), K);
    const size_t g = k / 256;
    for (cl_mem* b : {&g4_aq_, &g4_ag_, &g4_gs_, &g4_asc_})
      if (*b) free_buf(*b), *b = nullptr;
    g4_aq_ = buf(M * k), g4_ag_ = buf(M * ((g + 15) / 16) * 32), g4_gs_ = buf(M * g * 4), g4_asc_ = buf(M * 4);
    g4_cap_[0] = M, g4_cap_[1] = k;
    g4_ready_ = 0;
  }
  // the engine's int8 rows (aq_, asc_) as the product takes them; once for the products that share them (H8Share)
  // (act32: the rows have scales for 32 values, a drafter's)
  void g4_act(int Mp, int K, bool act32) {
    if (g4_ready_ == K && !act32) return;  // (made by g4_pnq)
    g4_ready_ = 0;
    const int form = act32 ? 4 : 2;  // (not the rotated one, 0 and 1)
    if (h8_share_) {
      if (h8_last_K_ == K && h8_last_M_ == Mp && h8_last_a32_ == form && h8_last_aq_ == aq_) return;
      h8_last_K_ = K, h8_last_M_ = Mp, h8_last_a32_ = form, h8_last_aq_ = aq_;
    }
    g4_room(g4_rows(Mp), K);
    cl_kernel k = g4_kernel(act32 ? " -DA32" : "", "g4_act");
    int M = Mp, T = std::min(cur_T_, Mp);
    set_args(k, 0, aq_, asc_, g4_aq_, g4_ag_, g4_gs_, g4_asc_, M, K, T);
    size_t gws[2] = {256, (size_t)g4_rows(Mp)}, lws[2] = {256, 1};
    launch_bytes(2ull * Mp * K);
    run("g4_act", k, 2, gws, lws);
  }
  // the panels of w: in its role's staging buffer, made anew when another matrix (or form) was there
  struct G4Panels { cl_mem w, d, m; };
  G4Panels g4_panels(const GpuWeight& w) {
    if (w.g4r && w.g4_n) {  // (rows of joined matrices: whole panels, r0 a multiple of 128)
      const size_t kg = w.K / 256, codes = (size_t)w.g4_n * w.K / 2, ds = (size_t)w.g4_n * kg * 2, r0 = w.g4_r0;
      return {from(w.raw, r0 * w.K / 2), from(w.raw, codes + r0 * kg * 2),
              from(w.raw, codes + ds + r0 * ((kg + 15) / 16) * 32)};
    }
    const size_t codes = (size_t)w.N * w.K / 2, ds = (size_t)w.N * (w.K / 256) * 2;
    const cl_mem s = w.g4r ? w.raw : stage_q_[w.role];
    const G4Panels p{s, from(s, codes), from(s, codes + ds)};
    if (w.g4r || (g4_owner_[w.role] == &w && !stage_owner_[w.role])) return p;
    g4_turn(w.raw, p, w.N, w.K);
    g4_owner_[w.role] = &w, stage_owner_[w.role] = nullptr;
    return p;
  }
  void g4_turn(cl_mem raw, const G4Panels& p, int N, int K) {
    cl_kernel k = g4_kernel("", "g4_turn");
    set_args(k, 0, raw, p.w, p.d, p.m, N, K);
    size_t gws[2] = {(size_t)16 * (K / 256), (size_t)N / 16}, lws[2] = {16, 1};
    launch_bytes((uint64_t)N * (K / 256) * 272);
    run("g4_turn", k, 2, gws, lws);
  }
  // The panels as the only copy (ARC_G4_PANELS=0: the file's rows, turned for every chunk): w.raw, just uploaded, gives
  // way to them. Generation then reads them too (g4_small)
  static bool g4_keep() {
    static const char* e = getenv("ARC_G4_PANELS");
    return !e || !*e || atoi(e) != 0;
  }
  void g4_resident(GpuWeight& w) {
    const size_t codes = (size_t)w.N * w.K / 2, ds = (size_t)w.N * (w.K / 256) * 2;
    const cl_mem s = buf(g4_stage_bytes(w.N, w.K));
    g4_turn(w.raw, G4Panels{s, from(s, codes), from(s, codes + ds)}, w.N, w.K);
    CL_CHECK(clFinish(cl_.queue));
    free_buf(w.raw);
    w.raw = s, w.g4r = true;
  }
  // Matrices of one input joined: their panels one after another in one buffer, a launch for all of them in passes of
  // up to 16 rows. A launch loses 20 - 58 us (k and v of 1 MB ran at 33 GB/s, a gate of 70 MB at 97, the head of 709 MB
  // at 106). Each part stays usable alone, a view of its rows (g4_panels). Returns the whole; N 0 where they cannot be
  // joined (ARC_G4_JOIN=0: apart). The sums are split over the threads elsewhere, so the last bits differ from apart
  static bool g4_join_on() {
    static const bool on = !getenv("ARC_G4_JOIN") || atoi(getenv("ARC_G4_JOIN")) != 0;
    return on;
  }
  GpuWeight g4_join(std::initializer_list<GpuWeight*> parts) {
    GpuWeight all;
    int N = 0, K = 0;
    for (const GpuWeight* w : parts) {
      if (!g4_join_on() || !w->g4r || w->g4_n || !w->N || w->N % 128 || (K && w->K != K)) return all;
      K = w->K, N += w->N;
    }
    const size_t row[3] = {(size_t)K / 2, (size_t)(K / 256) * 2, (size_t)((K / 256 + 15) / 16) * 32};  // (codes, d, m)
    const cl_mem s = buf(g4_stage_bytes(N, K));
    int r0 = 0;
    for (GpuWeight* w : parts) {
      size_t from_at = 0, to_at = 0;
      for (const size_t b : row) {
        CL_CHECK(clEnqueueCopyBuffer(cl_.queue, w->raw, s, from_at, to_at + r0 * b, w->N * b, 0, nullptr, nullptr));
        from_at += w->N * b, to_at += N * b;
      }
      CL_CHECK(clFinish(cl_.queue));
      free_buf(w->raw);
      w->raw = s, w->g4_n = N, w->g4_r0 = r0, r0 += w->N;
    }
    all = **parts.begin();
    all.N = N, all.g4_n = all.g4_r0 = 0;
    return all;
  }
  // The output head and the drafts' head (rows that are no multiple of 128: passes of up to 16 rows only, g4_small)
  void g4_head(GpuWeight& w, uint32_t type, const uint8_t* data, size_t nbytes) {
    if (type != GGML_Q4_K || w.host || leave_out_ || w.N % 16 || w.K % 256 || !g4_wanted() || !g4_keep() ||
        !g4_fits(data, nbytes))
      return;
    g4_resident(w);
  }
  // a pass of up to 16 rows takes the time of one (all products by g4_small)
  bool g4_few16() const { return g4_loaded_ > 0 && g4_keep(); }
  // Every product of the layers from 4-bit panels: what the other prompt paths need is not made (ARC_G4_LEAN=0: as
  // before): H8's rows and their copy in floats, the residual rows of a prompt taken layer by layer (it saves decoding
  // the weights again for each chunk, and nothing is decoded here), half of big_ (a chunk's products are halves)
  bool g4_lean() const {
    static const bool on = !getenv("ARC_G4_LEAN") || atoi(getenv("ARC_G4_LEAN")) != 0;
    if (!on || !g4_few16() || hp.moe || hp.hc || layers_.empty() || !hp.post_norms || !hp.attn_gate_sep) return false;
    if (opt.tp_size > 1 || pp_lo() > 0 || pp_hi() < hp.n_layer) return false;  // (one GPU: dfl_hand_out's rows)
    for (const Layer& L : layers_)
      for (const GpuWeight* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.wg, &L.gate, &L.up, &L.down})
        if (!w->g4r) return false;
    return true;
  }
  static int g4_rows(int Mp) { return (Mp + 31) / 32 * 32; }  // (g4_mm's tiles)
  static size_t g4_stage_bytes(int N, int K) {
    return (size_t)N * K / 2 + (size_t)N * (K / 256) * 2 + (size_t)N * ((K / 256 + 15) / 16) * 32;
  }
  // C [Mp][ldc] from column c_off = the product of the input made last (g4_act, g4_swi); half: as halves
  void g4_mm(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, bool half) {
    const G4Panels p = g4_panels(w);
    // (a wide input in three pieces: its rows stay in the L2 cache. Even work over the cores only in full groups)
    const int cores = zrt::hw_threads() / 64;
    const bool parts = half && w.K > 8192 && w.K / 256 % 3 == 0 && w.N / 128 * 2 % cores == 0 && Mp % 512 == 0;
    cl_kernel k = g4_kernel(std::string(half ? " -DHALF" : "") + (parts ? " -DNP=3" : ""), "g4_mm");
    int M = Mp, N = w.N, K = w.K, rg = 2;
    const cl_mem out = c_off ? from(C, (size_t)c_off * (half ? 2 : 4)) : C;
    set_args(k, 0, p.w, p.d, p.m, g4_aq_, g4_ag_, g4_gs_, g4_asc_, out, M, N, K, ldc, rg);
    size_t gws = (size_t)cores * 512, lws = 512;
    launch_bytes((uint64_t)N * K / 2 + (uint64_t)M * K + (uint64_t)M * N * (half ? 2 : 4), 2ull * M * N * K, true);
    run(name, k, 1, &gws, &lws);
  }
  // a product with an epilogue (acc 1: added to C, 2: C = silu(C) * it): made beside, then put into C
  cl_mem g4_t_ = nullptr;
  size_t g4_t_bytes_ = 0;
  cl_mem g4_beside(int rows, int N) {
    const size_t end = ((size_t)rows * N * 4 + 4095) / 4096 * 4096;  // (at big_'s end: lean_views)
    if (lean_o_ && end <= lean_bytes_ - lean_o_ + ((size_t)16 << 20))
      return from(big_, lean_bytes_ / 4096 * 4096 - end);
    if ((size_t)rows * N * 4 > g4_t_bytes_) {
      free_buf(g4_t_);
      g4_t_ = buf(g4_t_bytes_ = (size_t)rows * N * 4);
    }
    return g4_t_;
  }
  void g4_into(cl_mem made, cl_mem C, int N, int ldc, int c_off, int acc, int rows) {  // (made: g4_beside's)
    if (!made) throw std::logic_error("g4_into: no product to read");  // (address 0 would reset the GPU)
    cl_kernel k = g4_kernel("", "g4_into");
    const cl_mem out = c_off ? from(C, (size_t)c_off * 4) : C;
    set_args(k, 0, made, out, N, ldc, acc);
    size_t gws[2] = {(size_t)N, (size_t)rows}, lws[2] = {16, 1};
    run("g4_into", k, 2, gws, lws);
  }
  // A pass of 1 - 16 rows from the panels (g4_mv): 1, 2, 4, 8 or 16 of them, the rest zeros, a scale for 32 columns.
  // The rows cost no time of their own: the memory is the limit
  static int g4_tr(int T) { return T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : T <= 8 ? 8 : 16; }  // (g4_mv's rows)
  void g4_small(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32) {
    if (g4_ready_ == w.K && !acc) return g4_mv(name, w, C, ldc, c_off);  // (made by g4_pnq, g4_swi, g4_gate)
    g4_ready_ = 0;
    if (acc) {
      const cl_mem made = g4_beside(16, w.N);
      g4_small(name, w, Mp, made, w.N, 0, 0, act32);
      return g4_into(made, C, w.N, ldc, c_off, acc, cur_T_);
    }
    int M = Mp, K = w.K, T = cur_T_;
    const int tr = g4_tr(T);
    const int form = act32 ? 5 : 3;
    if (!(h8_share_ && h8_last_K_ == K && h8_last_M_ == Mp && h8_last_a32_ == form && h8_last_aq_ == aq_)) {
      if (h8_share_) h8_last_K_ = K, h8_last_M_ = Mp, h8_last_a32_ = form, h8_last_aq_ = aq_;
      g4_room(32, K);
      cl_kernel k = g4_kernel(" -DFEW=" + std::to_string(tr) + (act32 ? " -DA32" : ""), "g4_act_few");
      set_args(k, 0, aq_, asc_, g4_aq_, g4_ag_, g4_gs_, g4_asc_, M, K, T);
      size_t gws[2] = {256, (size_t)tr}, lws[2] = {256, 1};
      run("g4_act", k, 2, gws, lws);
    }
    g4_mv(name, w, C, ldc, c_off);
  }
  void g4_mv(const char* name, const GpuWeight& w, cl_mem C, int ldc, int c_off) {
    int N = w.N, K = w.K;
    const int tr = g4_tr(cur_T_), cores = zrt::hw_threads() / 64;
    const G4Panels p = g4_panels(w);
    // (32 threads a core for every number of rows: the sums are split alike, so a row's result does not depend on how
    //  many rows its pass has)
    const std::string defs = " -DS32 -DPFD=0 -DTR=" + std::to_string(std::min(tr, 8)) + (tr == 16 ? " -DTWO" : "") +
                             " -DNTH=32 -cl-intel-256-GRF-per-thread" + head_defs(&w == &lm_head_);
    cl_kernel k = g4_kernel(defs, "g4_mv");
    int pw = std::max((N / 16 + 2 * cores - 1) / (2 * cores), std::min(N / 16, 2));
    const cl_mem out = c_off ? from(C, (size_t)c_off * 4) : C;
    set_args(k, 0, p.w, p.d, p.m, g4_aq_, g4_gs_, g4_ag_, g4_asc_, out, N, K, ldc, pw);
    size_t lws = 512, gws = lws * ((N / 16 + pw - 1) / pw);
    const uint64_t bytes = g4_stage_bytes(N, K);
    rd_bytes += bytes;
    launch_bytes(bytes + (uint64_t)tr * (K + N * 4), 2ull * tr * N * K, true);
    run(name, k, 1, &gws, &lws);
  }
  // matmul1's prompt path for such a matrix
  void g4_matmul(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32) {
    g4_act(Mp, w.K, act32);
    if (acc) {
      const cl_mem made = g4_beside(g4_rows(Mp), w.N);
      g4_mm(name, w, g4_rows(Mp), made, w.N, 0, false);
      return g4_into(made, C, w.N, ldc, c_off, acc, Mp);
    }
    g4_mm(name, w, g4_rows(Mp), C, ldc, c_off, false);
  }

  // ---- a prompt chunk's layer with every product here: one pass over the rows between two products (g4_pnq: the
  // product
  // through its output norm into x_, x_ through the next norm as the next product's tiles)
  bool g4_chunk(const Layer& L, int Mp) const {
    static const char* e = getenv("ARC_G4_FEW");  // (=0: up to 16 rows by the kernels every model has)
    if (cur_T_ <= 16 && ((e && *e && atoi(e) == 0) || !few_on(hp.head_dim, hp.n_head / std::max(1, hp.n_head_kv))))
      return false;
    return hp.post_norms && hp.attn_gate_sep && L.wk.N && L.up.N && (batch_.empty() || cur_T_ <= 16) &&
           hp.n_embd <= 8192 &&
           hp.n_embd % 256 == 0 && L.wq.g4r && L.wk.g4r && L.wv.g4r && L.wg.g4r && L.wo.g4r && L.gate.g4r && L.up.g4r &&
           L.down.g4r && L.down.K == hp.n_ff && L.gate.N == hp.n_ff && Mp % 16 == 0;
  }
  cl_mem g4_next_ = nullptr;  // (the input norm that follows on the same rows, run_layer; null: none)
  int g4_ready_ = 0;          // (columns of an input in the tiles already, from g4_pnq; 0: none)
  // (a pass of 1 - 16 rows: the same kernels on g4_mv's rows, the products between them floats: a KL as before)
  bool g4_is_few() const { return cur_T_ <= 16; }
  std::string g4_form() const { return g4_is_few() ? " -DTF -DFEW=" + std::to_string(g4_tr(cur_T_)) : ""; }
  int g4_height(int Mp) const { return g4_is_few() ? g4_tr(cur_T_) : g4_rows(Mp); }  // (the tiles' rows)
  void g4_prod(const char* name, const GpuWeight& w, int Mp, cl_mem C) {
    if (g4_is_few()) g4_mv(name, w, C, w.N, 0);
    else g4_mm(name, w, Mp, C, w.N, 0, true);
  }
  // t (halves [rows][E], null: no product) through norm w into x_, then x_ through w2 into the tiles
  void g4_pnq(cl_mem t, cl_mem w, cl_mem w2, int T, int Mp) {
    const int E = hp.n_embd;
    g4_room(g4_rows(Mp), E);
    cl_kernel k = g4_kernel(" -DPK=" + std::to_string(E) + (t ? "" : " -DNOADD") + g4_form(), "g4_pnq");
    float eps = hp.post_eps, eps2 = hp.eps;
    set_args(k, 0, x_, t ? t : big_, t ? w : w2, eps, w2, eps2, g4_aq_, g4_ag_, g4_gs_, g4_asc_, T);
    size_t gws[2] = {256, (size_t)g4_height(Mp)}, lws[2] = {256, 1};
    launch_bytes((uint64_t)T * E * (t ? 11 : 5));
    run(t ? "g4_pnq" : "g4_norm", k, 2, gws, lws);
    g4_ready_ = E;
  }
  // Between two layers, with the next one's input made (g4_ready_): another product's input (DFlash2's capture) goes to
  // big_ meanwhile, which holds nothing then. So a prompt runs the same launches with a drafter and without, and gives
  // the same bits
  struct G4Tiles {
    Engine& e;
    const int ready;
    const cl_mem aq, ag, gs, asc;
    G4Tiles(Engine& en, int Mp)
        : e(en), ready(en.g4_ready_), aq(en.g4_aq_), ag(en.g4_ag_), gs(en.g4_gs_), asc(en.g4_asc_) {
      if (!ready) return;
      const size_t M = g4_rows(Mp), E = e.hp.n_embd, g = E / 256, al = 4096;
      const size_t o1 = (M * E + al - 1) / al * al, o2 = (o1 + M * ((g + 15) / 16) * 32 + al - 1) / al * al;
      // (the scales of 1 - 16 rows, g4_act_few: 8 a group for each of 16 places. All of it: under half of the FFN's
      //  M * F * 4 bytes)
      const size_t o3 = (o2 + std::max(M * g * 4, g * 8 * 16 * 4) + al - 1) / al * al;
      e.g4_aq_ = e.big_, e.g4_ag_ = e.from(e.big_, o1), e.g4_gs_ = e.from(e.big_, o2), e.g4_asc_ = e.from(e.big_, o3);
      e.g4_ready_ = 0;
    }
    ~G4Tiles() {
      if (ready) e.g4_aq_ = aq, e.g4_ag_ = ag, e.g4_gs_ = gs, e.g4_asc_ = asc, e.g4_ready_ = ready;
    }
    G4Tiles(const G4Tiles&) = delete;
  };
  // a layer's product t is done: into x_, with the next norm where one follows
  void g4_out(cl_mem t, cl_mem w, int T, int Mp) {
    if (const cl_mem next = std::exchange(g4_next_, nullptr)) {
      g4_pnq(t, w, next, T, Mp);
      pna_done_ = next;
      return;
    }
    int E = hp.n_embd;
    cl_kernel k = g4_kernel(g4_is_few() ? " -DTF" : "", "g4_post");
    float eps = hp.post_eps;
    set_args(k, 0, x_, t, w, E, eps);
    size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
    launch_bytes(10ull * T * E);
    run("g4_post", k, 2, gws, lws);
  }
  // (a pass of up to 16 rows of a layer with q, k, v and the gate joined)
  bool g4_joined(const Layer& L) const { return g4_is_few() && L.qkvg.N > 0; }
  // the attention's gate rows (halves), behind the q | k | v rows in big_
  cl_mem g4_gate_rows(int Mp) {
    lean_m_ = g4_rows(Mp);
    const int ldq = hp.head_dim * 2 * (hp.n_head + hp.n_head_kv);
    return from(big_, (size_t)g4_rows(Mp) * ldq * 4);
  }
  // the attention's output o_ through its gate, the output product and the residual
  void g4_attn_out(Layer& L, int T, int Mp) {
    int M = g4_rows(Mp), K = L.wo.K;
    g4_room(M, K);
    g4_ready_ = 0;
    const bool joined = g4_joined(L);  // (the gate the last of the rows [q | k | v | gate])
    const cl_mem gt = joined ? from(big_, (size_t)(L.qkvg.N - K) * 4) : g4_gate_rows(Mp);
    const std::string ld = joined ? " -DGLD=" + std::to_string(L.qkvg.N) : "";
    const bool half = std::exchange(sw_half_, false);
    cl_kernel k = g4_kernel((half ? " -DOH" : "") + g4_form() + ld, "g4_gate");
    set_args(k, 0, o_, gt, g4_aq_, g4_ag_, g4_gs_, g4_asc_, M, K, T);
    size_t gws[2] = {256, (size_t)g4_height(Mp)}, lws[2] = {256, 1};
    launch_bytes((half ? 5ull : 7ull) * T * K);
    run("g4_gate", k, 2, gws, lws);
    g4_prod("gemm_o", L.wo, M, big_);
    g4_out(big_, L.attn_out_norm, T, Mp);
  }

  // A dense layer's FFN with output norms: gate and up as halves, the SwiGLU with the down product's input in one
  // launch, down as halves, its norm and the residual. big_ holds gate and up, then down
  bool g4_ffn_takes(const Layer& L, int Mp) const {
    if (g4_is_few()) return g4_chunk(L, Mp);
    return hp.post_norms && L.up.N && L.down.K == hp.n_ff && L.gate.N == hp.n_ff && g4_takes(L.gate, Mp) &&
           g4_takes(L.up, Mp) && g4_takes(L.down, Mp);
  }
  void g4_ffn(Layer& L, int T, int Mp) {
    int E = hp.n_embd, F = hp.n_ff, M = g4_rows(Mp);
    const bool done = std::exchange(pna_done_, nullptr) == L.post_norm && g4_ready_ == E;
    if (!done && g4_chunk(L, Mp)) g4_pnq(nullptr, nullptr, L.post_norm, T, Mp);
    else if (!done) rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, 0), g4_ready_ = 0, g4_act(Mp, E, false);
    Mp = M;
    const bool joined = g4_is_few() && L.gup.N;  // (the rows [gate | up])
    const cl_mem up = from(big_, joined ? (size_t)F * 4 : (size_t)Mp * F * (g4_is_few() ? 4 : 2));
    if (joined) g4_mv("gemm_gu", L.gup, big_, 2 * F, 0);
    else {
      g4_prod("gemm_gate", L.gate, Mp, big_);
      g4_prod("gemm_up", L.up, Mp, up);
    }
    g4_ready_ = 0;
    {
      g4_room(Mp, F);
      cl_kernel k = g4_kernel(g4_form() + (joined ? " -DSWLD=2" : ""), "g4_swi");
      set_args(k, 0, big_, up, g4_aq_, g4_ag_, g4_gs_, g4_asc_, M, F, T);
      size_t gws[2] = {256, (size_t)g4_height(Mp)}, lws[2] = {256, 1};
      launch_bytes(5ull * g4_height(Mp) * F);
      run("g4_swi", k, 2, gws, lws);
    }
    g4_prod("gemm_down", L.down, Mp, big_);
    g4_out(big_, L.ffn_out_norm, T, Mp);
  }
