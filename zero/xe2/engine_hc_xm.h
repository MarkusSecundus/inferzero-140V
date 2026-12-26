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
  cl_kernel hx_kernel(const char* name, const std::string& defs) { return kernel("hcx2", "-cl-intel-256-GRF-per-thread " + defs, name); }
  bool hx_on(int T) const {
    const char* e = getenv("ARC_HC_XM");  // (read at each layer; a chunk's first layer decides, hx_live_)
    const bool on = e && *e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG;
    return on && T > 8 && xmx_ && cl_.xmx && !cl_.sg8 && hp.qwen4 && !fn_precise() && !q2mm_ && hp.n_embd == 2048 && hp.hc_n == 4 && hp.hc_lr == 256 &&
           hc_lr_pad() == 256 && max_chunk % 64 == 0 && !dbg_rows && !dfl_ && !tp_on() && opt.pp_size <= 1 && layers_[0].hc_down[0].N == 272 &&
           layers_[0].hc_down[0].type == GGML_Q8_0 && layers_[0].hc_up[0].type == kHcQ8S;
  }
  // hc_gate_'s parts
  cl_mem hx_p() { return hc_gate_; }                                                                     // down's sums [T][4][272] halves
  cl_mem hx_a() { return from(hc_gate_, (size_t)max_chunk * 4 * 272 * 2); }                             // the up projection's input [T][256] halves
  cl_mem hx_g() { return from(hc_gate_, (size_t)max_chunk * (4 * 272 + 256) * 2); }                     // the streams' weights [T][4] floats
  cl_mem hx_m() { return from(hc_gate_, (size_t)max_chunk * ((4 * 272 + 256) * 2 + 16)); }              // the block's input [T][E] halves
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
    hx_add(T, false);
    hx_live_.insert(x_);
  }
  void hx_leave(int T) {
    if (!hx_live_.erase(x_)) return;
    const size_t tiles = ((size_t)T + 15) / 16;
    CL_CHECK(clEnqueueCopyBuffer(cl_.queue, x_, hc_gate_, 0, 0, tiles * 16 * hp.hce() * 2, 0, nullptr, nullptr));
    cl_kernel k = hx_kernel("hx_out", "-DHX_CONV");
    int r0 = 0;
    set_args(k, 0, x_, hc_gate_, r0, T);
    size_t gws[2] = {64, tiles}, lws[2] = {16, 1};
    run("hc_conv", k, 2, gws, lws);
  }
  // the streams += their weights times the block's output (hco_), and their 1 / rms
  void hx_add(int T, bool add = true) {
    cl_kernel k = hx_kernel("hx_add", std::string("-DHX_ADD") + (add ? "" : " -DHX_NOADD"));
    float eps = hp.eps;
    set_args(k, 0, x_, hco_, hx_g(), hx_rinv(), eps);
    size_t gws[2] = {64, ((size_t)T + 15) / 16}, lws[2] = {16, 1};
    launch_bytes((uint64_t)T * hp.hce() * (add ? 4 : 2) + (add ? (uint64_t)T * hp.n_embd * 4 : 0));
    run("hc_combine", k, 2, gws, lws);
  }
  // the mixer in front of block b (0 the attention's, 1 the FFN's): its input quantized into aq_ / asc_ (Mp rows)
  void hx_mix(Layer& L, int b, int T, int Mp) {
    const GpuWeight &down = L.hc_down[b], &up = L.hc_up[b];
    if (!hx_w_[b][0]) hx_w_[b][0] = buf((size_t)272 * hp.hce() * 2 + 4096), hx_w_[b][1] = buf((size_t)hp.hce() * 256 * 2 + 4096);
    if (hx_own_[b] != &L) {
      cl_kernel k = hx_kernel("hx_stage_down", "-DHX_STAGE");
      set_args(k, 0, down.raw, L.hc_norm[b], hx_w_[b][0]);
      size_t gws[2] = {16 * 17, (size_t)hp.hce() / 256}, lws[2] = {16, 1};
      run("hc_stage", k, 2, gws, lws);
      cl_kernel u = hx_kernel("hx_stage_up", "-DHX_STAGE");
      set_args(u, 0, up.raw, hx_w_[b][1]);
      size_t g1 = hp.hce(), l1 = 16;
      run("hc_stage", u, 1, &g1, &l1);
      hx_own_[b] = &L;
    }
    int tiles = (T + 63) / 64, MM = Mp;
    size_t g1 = xm_groups() * 512, l1 = 512;
    {
      cl_kernel k = hx_kernel("hx_down", "-DHX_DOWN");
      set_args(k, 0, x_, hx_w_[b][0], hx_p(), tiles);
      launch_bytes((uint64_t)T * hp.hce() * 2 + (uint64_t)272 * hp.hce() * 2, 2ull * T * 272 * hp.hce(), false);
      run("hc_down", k, 1, &g1, &l1);
    }
    {
      cl_kernel k = hx_kernel("hx_lo", "-DHX_LO");
      set_args(k, 0, hx_p(), hx_rinv(), hx_a(), hx_g(), T);
      size_t gws[2] = {16, (size_t)tiles * 4}, lws[2] = {16, 1};
      run("hc_lo", k, 2, gws, lws);
    }
    {
      cl_kernel k = hx_kernel("hx_up", "-DHX_UP");
      set_args(k, 0, x_, hx_w_[b][1], hx_a(), hx_rinv(), L.hc_norm[b], hx_m(), tiles);
      launch_bytes((uint64_t)T * (hp.hce() * 2 + hp.n_embd * 2) + (uint64_t)hp.hce() * 512, 2ull * T * 256 * hp.hce(), false);
      run("hc_up", k, 1, &g1, &l1);
    }
    {
      cl_kernel k = hx_kernel("hx_quant", "-DHX_QUANT");
      set_args(k, 0, hx_m(), aq_, asc_, MM, T);
      size_t gws[2] = {(size_t)16 * hp.n_embd / 128, ((size_t)Mp + 15) / 16}, lws[2] = {16, 1};
      run("hc_quant", k, 2, gws, lws);
    }
    h8_pre_live_ = false;
  }
