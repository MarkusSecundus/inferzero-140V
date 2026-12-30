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
                                    std::to_string(nb) + " -DNST=" + std::to_string(nst), "attn_few");
    int nh = hp.n_head, t = T;
    set_args(k, 0, qi_, qsc_, L.kq, L.ksc, L.vq, L.vsc, cap, nh, p0, t, o_, win, apart_);
    size_t lws[2] = {(size_t)16 * nst * nhw * nb, 1}, gws[2] = {lws[0], (size_t)nkv * (hpg / nhw)};
    const int keys = win ? std::min(p0 + T, win + T - 1) : p0 + T;
    launch_bytes(attn_bytes(nkv, hd, keys, T, nh, 8), attn_ops(nh, hd, p0, T, win), true);
    run(name, k, 2, gws, lws);
  }
