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
    static const int min_rows = getenv("ARC_G4_MIN") ? std::max(9, atoi(getenv("ARC_G4_MIN"))) : 64;
    return w.g4 && cur_T_ >= min_rows && Mp % 32 == 0 && !spec_ && g4_switch();
  }
  // act32_for for the input of w's product: scales for 256 columns where it is this one
  int act32_g4(const GpuWeight& w, int Mp, bool sensitive) const { return g4_takes(w, Mp) ? 0 : act32_for(sensitive); }
  static bool g4_switch() {  // (read at each call: runz --batch-cases compares its settings)
    const char* e = getenv("ARC_GEMM_G4");
    return !e || !*e || atoi(e) != 0;
  }
  cl_kernel g4_kernel(const std::string& defs, const char* name) {
    const bool mm = !strcmp(name, "g4_mm");
    cl_kernel k = kernel("g4", (mm ? "-cl-intel-256-GRF-per-thread -DG4_MM" : "-DG4_AUX") + defs, name);
    if (mm && !g4_seen_.count(k)) {  // (its inline code changes registers in place: spilled, they would be wrong)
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
  }
  // the engine's int8 rows (aq_, asc_) as the product takes them; once for the products that share them (H8Share)
  void g4_act(int Mp, int K) {
    if (h8_share_) {
      if (h8_last_K_ == K && h8_last_M_ == Mp && h8_last_a32_ == 2 && h8_last_aq_ == aq_) return;
      h8_last_K_ = K, h8_last_M_ = Mp, h8_last_a32_ = 2, h8_last_aq_ = aq_;  // (2: this form, not the rotated one)
    }
    g4_room(Mp, K);
    cl_kernel k = g4_kernel("", "g4_act");
    int M = Mp;
    set_args(k, 0, aq_, asc_, g4_aq_, g4_ag_, g4_gs_, g4_asc_, M, K);
    size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
    launch_bytes(2ull * Mp * K);
    run("g4_act", k, 2, gws, lws);
  }
  // the panels of w: in its role's staging buffer, made anew when another matrix (or form) was there
  struct G4Panels { cl_mem w, d, m; };
  G4Panels g4_panels(const GpuWeight& w) {
    const size_t codes = (size_t)w.N * w.K / 2, ds = (size_t)w.N * (w.K / 256) * 2;
    const cl_mem s = stage_q_[w.role];
    const G4Panels p{s, from(s, codes), from(s, codes + ds)};
    if (g4_owner_[w.role] == &w && !stage_owner_[w.role]) return p;
    int N = w.N, K = w.K;
    cl_kernel k = g4_kernel("", "g4_turn");
    set_args(k, 0, w.raw, p.w, p.d, p.m, N, K);
    size_t gws[2] = {(size_t)16 * (K / 256), (size_t)N / 16}, lws[2] = {16, 1};
    launch_bytes(raw_bytes(w) + codes);
    run("g4_turn", k, 2, gws, lws);
    g4_owner_[w.role] = &w, stage_owner_[w.role] = nullptr;
    return p;
  }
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
  // matmul1's prompt path for such a matrix
  void g4_matmul(const char* name, const GpuWeight& w, int Mp, cl_mem C, int ldc, int c_off, int acc, bool act32) {
    if (acc || act32)  // (its callers make the input with scales for 256 columns: act32_g4)
      throw std::logic_error(std::string("gemm ") + name + (acc ? ": g4_mm does not add to its output"
                                                                : ": g4_mm with input scales for 32 values"));
    g4_act(Mp, w.K);
    g4_mm(name, w, Mp, C, ldc, c_off, false);
  }

  // A dense layer's FFN with output norms: gate and up as halves, the SwiGLU with the down product's input in one
  // launch, down as halves, its norm and the residual. big_ holds gate and up, then down
  bool g4_ffn_takes(const Layer& L, int Mp) const {
    return hp.post_norms && L.up.N && L.down.K == hp.n_ff && L.gate.N == hp.n_ff && g4_takes(L.gate, Mp) &&
           g4_takes(L.up, Mp) && g4_takes(L.down, Mp);
  }
  void g4_ffn(Layer& L, int T, int Mp) {
    int E = hp.n_embd, F = hp.n_ff, M = Mp;
    if (std::exchange(pna_done_, nullptr) != L.post_norm) rmsnorm_quant(x_, 0, L.post_norm, E, Mp, T, 0);
    g4_act(Mp, E);
    const cl_mem up = from(big_, (size_t)Mp * F * 2);
    g4_mm("gemm_gate", L.gate, Mp, big_, F, 0, true);
    g4_mm("gemm_up", L.up, Mp, up, F, 0, true);
    {
      g4_room(Mp, F);
      cl_kernel k = g4_kernel("", "g4_swi");
      set_args(k, 0, big_, up, g4_aq_, g4_ag_, g4_gs_, g4_asc_, M, F, T);
      size_t gws[2] = {256, (size_t)Mp}, lws[2] = {256, 1};
      launch_bytes(5ull * Mp * F);
      run("g4_swi", k, 2, gws, lws);
    }
    g4_mm("gemm_down", L.down, Mp, big_, E, 0, true);
    cl_kernel k = g4_kernel("", "g4_post");
    float eps = hp.post_eps;
    set_args(k, 0, x_, big_, L.ffn_out_norm, E, eps);
    size_t gws[2] = {256, (size_t)T}, lws[2] = {256, 1};
    launch_bytes(10ull * T * E);
    run("g4_post", k, 2, gws, lws);
  }
