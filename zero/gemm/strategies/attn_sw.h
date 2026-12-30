// A prompt chunk's attention with P and V in halves on the matrix units (zero/kernels/attn_sw.cl; ARC_ATTN_SW, default
// on): models of the attention plan's sized prep, Muse Glimmer's sliding windows in rings and its full layers, on
// Xe2-LPG. Instead of attn_q8 on DP4a. Notes: docs/glimmer-prefill-log.md. A part of class Engine (zero/engine.h),
// included inside the class body, not a header of its own.

  cl_mem sw_vh_ = nullptr;  // (V's halves of the layer at hand)
  size_t sw_vh_bytes_ = 0;
  bool sw_on(int T) const {
    const char* e = getenv("ARC_ATTN_SW");  // (read at each layer: runz --batch-cases compares its settings)
    if (e && *e && atoi(e) == 0) return false;
    const int hd = hp.head_dim, hpg = hp.n_head / hp.n_head_kv;
    return T > 8 && cl_.xmx && !cl_.sg8 && gemm_kind() == gemm::Kind::Xe2LPG && !attn_hpg_differs() &&
           kv8_sb(hd) == 1 &&
           attn_plan().prep == gemm::AttnPrep::Sized && hd % 32 == 0 && hd <= 256 && hpg % 2 == 0 && batch_.empty();
  }
  bool sw_half_ = false;  // (o_ holds halves: read by g4_attn_out next)
  void sw_run(Layer& L, int T, int p0, int cap, int win, bool half) {
    const int hd = hp.head_dim, nkv = hp.n_head_kv, hpg = hp.n_head / nkv, nhw = std::min(16, hpg), nt = 32 / nhw;
    const std::string defs = " -DHD=" + std::to_string(hd) + " -DHPG=" + std::to_string(hpg) + " -DNT=" +
                             std::to_string(nt) + " -DNH=" + std::to_string(nhw) + " -DPFS=1";
    // (the blocks of 16 keys the rows see; a ring's lie at their slots, a full layer's from 0 on)
    int nbc = cap / 16, b0 = win > 0 ? std::max(0, p0 - win + 1) / 16 : 0, nb = (p0 + T - 1) / 16 - b0 + 1;
    nb = std::min(nb, nbc);
    int nv = win > 0 ? nbc : std::min(nbc, (b0 + nb + 255) / 256 * 256);
    const size_t bytes = (size_t)nkv * nv * hd * 32;
    cl_mem vh = sw_room(bytes, T);  // (engine_alloc.h lean_views)
    if (!vh && bytes > sw_vh_bytes_) {
      free_buf(sw_vh_);
      sw_vh_ = buf(sw_vh_bytes_ = bytes);
    }
    if (!vh) vh = sw_vh_;
    {
      cl_kernel k = kernel("asw", defs, "attn_vh");
      set_args(k, 0, L.vq, L.vsc, vh, nbc, nv, b0);
      size_t gws[3] = {(size_t)hd, (size_t)nb, (size_t)nkv}, lws[3] = {16, 1, 1};
      launch_bytes((uint64_t)nb * nkv * hd * 48);
      run("attn_vh", k, 3, gws, lws);
    }
    sw_half_ = half;
    cl_kernel k = kernel("asw", "-cl-intel-256-GRF-per-thread" + defs + (half ? " -DOHALF" : ""), "attn_sw");
    int nh = hp.n_head, lo = -1, hi = -1, t = T;
    set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, nh, p0, t, o_, win, lo, hi, vh, nv);
    size_t gws[2] = {(size_t)(T + 8 * nt - 1) / (8 * nt) * 512, (size_t)nkv * (hpg / nhw)}, lws[2] = {512, 1};
    const int keys = win ? std::min(p0 + T, win + T - 1) : p0 + T;
    launch_bytes(attn_bytes(nkv, hd, keys, T, nh, 0), attn_ops(nh, hd, p0, T, win), true);
    run("attention", k, 2, gws, lws);
  }
