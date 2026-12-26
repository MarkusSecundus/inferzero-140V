// The output head in two steps (zero/kernels/head_q.cl; ARC_HEAD2): Qwen4 in fast mode on Xe2-LPG, one token and passes of up to 8 rows,
// the drafts' reduced head too. A part of class Engine (zero/engine.h), included inside the class body, not a header of its own.
//
// Every token is scored by a copy of the head with 2 bits a weight (rotated in blocks of 1,024 or 512, a scale a row: a quarter of the file's
// Q6_K bytes), then the ARC_HEAD2_TOP best (512; 128 of the drafts' head) again exactly from the file's rows with the float input. logits_
// holds what the full head gives for those, coarse scores for the others: the sampler's candidates lie within a few units of the
// maximum, among the exact ones (docs/before-after.md 2026-12-26: how often not, and the KL).

  struct HeadQ {
    cl_mem w = nullptr, rs = nullptr;  // (codes [16 rows][K / 16 words][16], the rows' scales)
    int N = 0, K = 0;
  } hq_main_, hq_draft_;
  std::string headq_src_;
  cl_mem hq_qa_ = nullptr, hq_as_ = nullptr, hq_n_ = nullptr, hq_hist_ = nullptr, hq_id_ = nullptr;
  bool hq_wanted() const {
    static const char* e = getenv("ARC_HEAD2");
    return (e ? atoi(e) != 0 : gemm_kind() == gemm::Kind::Xe2LPG) && hp.hc_xm() && !fn_precise() && cl_.xmx && !cl_.sg8 && !tp_on() && opt.pp_size <= 1;
  }
  static int hq_top(bool draft) {
    static const int m = getenv("ARC_HEAD2_TOP") ? std::clamp(atoi(getenv("ARC_HEAD2_TOP")), 16, 4096) : 512;
    return draft ? std::min(m, 128) : m;
  }
  static int hq_hb(int K) { return K % 1024 == 0 ? 1024 : 512; }  // (the rotation's blocks; Flash Next's rows have 2,560 values)
  // the coarse copy of N rows of K values at `data`
  void hq_build(HeadQ& h, uint32_t type, const uint8_t* data, size_t nbytes, int N, int K) {
    if (!hq_wanted() || type != GGML_Q6_K || K % 512 || K > 4096 || N % 128 || !data) return;
    const size_t rb = nbytes / (size_t)N, words = (size_t)K / 16;
    h.w = buf((size_t)N * words * 4);
    h.rs = buf((size_t)N * 4);
    h.N = N, h.K = K;
    if (opt.dry) return;
    const int HB = hq_hb(K);
    const float un = 1.0f / std::sqrt((float)HB);
    std::vector<uint32_t> w((size_t)N * words);
    std::vector<float> rs((size_t)N);
#pragma omp parallel for schedule(dynamic, 16)
    for (int g = 0; g < N / 16; ++g) {
      alignas(32) float v[4096];
      for (int r = 0; r < 16; ++r) {
        const int n = g * 16 + r;
        dequant_row(type, data + (size_t)n * rb, K, v);
        double ss = 0;
        for (int b = 0; b < K; b += HB) {  // (the transform, normalized)
          float* x = v + b;
          for (int len = 1; len < 8; len <<= 1)
            for (int i = 0; i < HB; i += 2 * len)
              for (int j = i; j < i + len; ++j) { const float p = x[j], q = x[j + len]; x[j] = p + q, x[j + len] = p - q; }
          for (int len = 8; len < HB; len <<= 1)
            for (int i = 0; i < HB; i += 2 * len)
              for (int j = i; j < i + len; j += 8) {
                const __m256 p = _mm256_load_ps(x + j), q = _mm256_load_ps(x + j + len);
                _mm256_store_ps(x + j, _mm256_add_ps(p, q)), _mm256_store_ps(x + j + len, _mm256_sub_ps(p, q));
              }
          for (int i = 0; i < HB; ++i) x[i] *= un, ss += (double)x[i] * x[i];
        }
        // (four levels of a normal distribution: +-0.5 and +-1.5 steps of 0.9957 of its deviation; the scale that leaves the row's
        //  own direction unchanged, |v|^2 / <v, code>, so no token's score is shrunk)
        const float sd = (float)std::sqrt(ss / K), step = 0.9957f * sd, inv = step > 0 ? 1.0f / step : 0.0f;
        double vq = 0;
        uint32_t* o = &w[((size_t)g * words) * 16 + r];
        for (size_t i = 0; i < words; ++i) {
          uint32_t u = 0;
          for (int j = 0; j < 16; ++j) {
            const float x = v[i * 16 + j];
            const int c = std::clamp((int)std::floor(x * inv) + 2, 0, 3);
            u |= (uint32_t)c << (2 * j), vq += (double)x * (2 * c - 3);
          }
          o[i * 16] = u;
        }
        rs[n] = vq > 0 ? (float)(ss / vq) : 0.0f;
      }
    }
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, h.w, CL_TRUE, 0, w.size() * 4, w.data(), 0, nullptr, nullptr));
    CL_CHECK(clEnqueueWriteBuffer(cl_.queue, h.rs, CL_TRUE, 0, rs.size() * 4, rs.data(), 0, nullptr, nullptr));
  }
  // logits_ [n][h.N] for the n float rows in hco_; H: the file's rows. False: not here, the full head
  bool hq_head(const char* name, const HeadQ& h, const GpuWeight& H, int n, int nl) {
    if (!h.w || n < 1 || n > 8 || nl != h.N || H.N != h.N || H.K != h.K || !H.raw || H.host || H.type != GGML_Q6_K) return false;
    const int top = hq_top(&h == &hq_draft_), V = h.N;
    if (!hq_qa_) {
      hq_qa_ = buf(8 * (size_t)h.K), hq_as_ = buf(8 * 8), hq_n_ = buf(8 * 4), hq_hist_ = buf(8 * 1024 * 4);
      hq_id_ = buf(8 * 4096 * 4);
    }
    const std::string d = "-DHB=" + std::to_string(hq_hb(h.K)) + (h.K == 2048 ? std::string() : " -DK=" + std::to_string(h.K)) + " -DNT=" + std::to_string(n) + " -DMX=" + std::to_string(top);
    {
      cl_kernel k = kernel("headq", d, "hq_in");
      set_args(k, 0, hco_, hq_qa_, hq_as_, from(hq_as_, 32), hq_n_, hq_hist_);
      const size_t l = 16 * (size_t)(h.K / hq_hb(h.K));
      size_t gws[2] = {l, (size_t)n}, lws[2] = {l, 1};
      run(name, k, 2, gws, lws);
    }
    {
      cl_kernel k = kernel("headq", d, "hq_score");
      set_args(k, 0, h.w, h.rs, hq_qa_, hq_as_, from(hq_as_, 32), logits_, hq_hist_, V);
      size_t g1 = xm_groups() * 1024, l1 = 1024;
      launch_bytes((uint64_t)V * (h.K / 4 + 4) + (uint64_t)n * V * 4);
      rd_bytes += (uint64_t)V * (h.K / 4);
      run(name, k, 1, &g1, &l1);
    }
    {
      cl_kernel k = kernel("headq", d, "hq_pick");
      set_args(k, 0, logits_, hq_hist_, hq_id_, hq_n_, V);
      size_t gws[2] = {xm_groups() * 512, (size_t)n}, lws[2] = {512, 1};
      launch_bytes((uint64_t)n * V * 4);
      run(name, k, 2, gws, lws);
    }
    {
      cl_kernel k = kernel("headq", d, "hq_exact");
      set_args(k, 0, H.raw, hco_, hq_id_, hq_n_, logits_, V);
      size_t gws[2] = {(size_t)16 * top, (size_t)n}, lws[2] = {16, 1};
      launch_bytes((uint64_t)n * top * (h.K / 256) * 216);
      run(name, k, 2, gws, lws);
    }
    am_head_ = false;  // (no argmax in these kernels: head_argmax falls back to the row's own search)
    ++logits_gen_;
    return true;
  }
