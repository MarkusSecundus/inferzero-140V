// A part of class Engine (zero/engine.h), included inside the class body at the place it was cut from (the
// class is the same text), not a header of its own: the activation buffers and the memory plan (alloc_buffers).

  void alloc_buffers() {
    // (the CPU asleep during long waits, zero/clrt.h WaitNap: measured with Muse Glimmer on 4-bit panels and with
    //  Qwen4, both on an Arc 140V)
    if (!opt.dry) zrt::nap_model = g4_few16() || (hp.qwen4 && gemm_kind() == gemm::Kind::Xe2LPG);
    if (drafts_auto_ && draft_cap() > kMaxDrafts) opt.mtp_drafts = draft_cap();  // (known once the weights are loaded)
    // (ARC_REDZONE=KB:KB2)
    struct RzWork { RzWork() { zrt::rz_work = true; } ~RzWork() { zrt::rz_work = false; } } rz_work_;
    const size_t M = max_chunk;
    lean_ = g4_lean();
    // (GPU 0 of a split with --mtp: the MTP layer runs on the model's whole head / FFN counts, so its scratch is that large)
    const int nh_a = std::max(hp.n_head, mtp_g_nh_), nkv_a = std::max(hp.n_head_kv, mtp_g_nkv_), ff_a = std::max(hp.n_ff, mtp_g_ff_);
    const int maxK = aq_max_k();
    const int ldq = hp.ds41 ? 2 * hp.n_ff_shexp : nh_a * hp.head_dim * 2 + 2 * nkv_a * hp.head_dim;
    const int big_w = std::max({hp.conv_dim(), 2 * ff_a, ldq,
                                hp.mamba2 ? mamba_p() : 0, hp.one_mixer ? hp.n_ff_shexp : 0});
    x_ = buf(x_bytes());  // (floats, or a chunk's rows as halves: hx_rows_, zero/gemm/strategies/mixer_xm.h)
    // (gyro-s5, ARC_BUF_PACK: buffers of a chunk never live at the same time placed in one allocation, buf_pack_on;
    //  their sizes kept here and the views made at the end, pack_views)
    const bool pack = buf_pack_on();
    PackSizes pk;
    // (values a pass quantizes at once)
    const size_t aqn = hx_rows_ && !q2mm_ && !h8f_off_ ? std::max(M * aq_row_k(), (size_t)hc_cap() * maxK) : M * maxK;
    if (!lean_)  // (else lean_views)
      aq_ = buf(aqn * (q2mm_ ? 2 : 1) + h8f_off_ * 4);  // (h8f_off_: H8R's float copy, zero/engine_h8.h)
    x16_reserve(M, maxK);  // (the f16 XMX GEMM's activations, when it is on: zero/gemm/switches.h)
    // (the H8 GEMM's rotated activations and staged scales, ARC_H8=1: zero/engine_h8.h)
    h8_reserve(M, hx_rows_ ? aq_row_k() : maxK);
    if (hp.hc_lin) hco_ = buf(M * hp.n_embd * 4);
    if ((hp.hc_lin || hp.one_mixer) && hp.moe) {
      hcm_ = buf(M * hp.n_embd * 4);
    }
    if (hp.hc) {
      if (pack) pk.hx = (size_t)hc_cap() * hp.hce() * 4;
      else hc_xn_ = buf((size_t)hc_cap() * hp.hce() * 4);
      hc_gate_ = buf(hc_gate_bytes());
      hc_lo_ = buf(M * (size_t)std::max(layers_[0].hc_down[0].N, out_hc_down_.N) * 4);
      hco_ = buf(M * hp.n_embd * 4);
      if (has_ple()) {
        ple_emb_ = buf((hx_rows_ ? (size_t)std::max(16, hx_piece()) : M) * hp.n_embd * 4);
        hc_bak_ = buf(conv_bytes() - ple_hist_off());
        ple_sv_ = buf((size_t)(1 + kMaxDrafts) * hp.hce() * 4);
        ple_host_.resize((hx_rows_ ? 16 : M) * hp.n_embd);
        if (!opt.dry) {  // the PLE conv history inside the PLE layer's recurrent state (see conv_bytes)
          cl_buffer_region r{ple_hist_off(), (size_t)ple_hist() * hp.hce() * 4};
          cl_int err;
          ple_hist_ = clCreateSubBuffer(layers_[ple_local()].conv_state, CL_MEM_READ_WRITE,
                                        CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
          CL_CHECK(err);
          mems_.push_back(ple_hist_);
        }
      }
    }
    // (QSA: Flash Next's and the QSA 27B's indexer buffers. Inside the Flash Next block before 2026-11-21, so a dense
    //  model's indexer GEMM wrote through a buffer never made: the QSA 27B's KL 3.26 with every block selected)
    if (stage_qsa_count() > 0) {
      qsa_ixo_ = buf(M * (size_t)(1 + hp.qsa_heads) * hp.qsa_dim * 4);
      pk.qx = M * (size_t)hp.qsa_heads * hp.qsa_dim * 4;
      if (!pack) qsa_qx_ = buf(pk.qx);
      if (hp.qsa_ln) qsa_hw_ = buf(M * (size_t)hp.qsa_heads * 4);
      // (the queries of qsa_xm.cl in int8 and their scales, 32 rows of room past M: 16-lane XMX GPUs only)
      if (cl_.xmx && !cl_.sg8) {
        qsa_qxp_lo_ = (int)((M + 32) * (size_t)hp.qsa_heads * hp.qsa_dim);
        pk.qxp = (size_t)qsa_qxp_lo_ * 2 * 2;
        if (!pack) qsa_qxp_ = buf(pk.qxp);
      }
      pk.sc = (size_t)256 * qsa_blocks(ctx) * 4 + 64;
      if (!pack) qsa_sc_ = buf(pk.sc);
      // (the float attention, for measuring, reads the mask beside qrope_, which lies where it would: apart then)
      const size_t mkb = M * (size_t)qsa_mask_words(ctx) * 4 + 64;
      if (pack && opt.attn_int8 && !fn_part("ARC_FN_KV16")) pk.mk = mkb;
      else qsa_mask_ = buf(mkb);
      if (qsa_par_from() > 0) qsa_ph_ = buf((size_t)8 * 5 * 256 * 4);
      if (attn_plan().qsl) qsa_tl_ = buf((size_t)8 * qsa_tls(ctx) * 4);
      // (verification tails backup, see qsa_spec_save: QSA 27B, and a Flash Next / Qwen4 stage without its PLE
      //  layer when drafting, whose tails hc_bak_ does not hold because the PLE layer sits on another stage)
      if (hp.qsa_own || (hp.hc && !has_ple() && (opt.mtp || copy_on()))) {
        const size_t g0 = gpu_bytes;
        qsa_bak_ = buf(qsa_bak_bytes());
        if (!hp.qsa_own) {
          const size_t rb = gpu_bytes - g0;
          mem_mtp_ += rb;
          mem_mtp_rb_ += rb;
        }
      }
    }
    if (!lean_) asc_ = buf(aqn / 32 * 4 * (q2mm_ ? 2 : 1));
    if (hp.moe) asct_ = buf(M * (hp.n_embd / 32) * 4);
    if (hp.moe && tq_model()) {  // (Gyro's trellis experts: their rotated FFN input, engine_moe.h)
      aqr_ = buf(M * hp.n_embd);
      ascr_ = buf(M * (hp.n_embd / 32) * 4);
    }
    if (!lean_) absum_ = buf(aqn / 16 * 2 * (q2mm_ ? 2 : 1));
    // (a chunk's rows on the 4-bit panels: q | k | v in floats and the gate in halves behind them, or gate and up in
    //  halves; up to 16 rows are floats, a tenth of this)
    const size_t lean_row = (size_t)(2 * nh_a + 2 * nkv_a) * hp.head_dim * 4 + (size_t)nh_a * hp.head_dim * 2;
    big_ = buf(lean_ ? M * std::max(lean_row, (size_t)ff_a * 4) : M * big_w * 4);
    // MoE: the expert activations / outputs (mh_ [slots][F], my_ [slots][E] f32) share memory with buffers that are
    // only used inside the attention / DeltaNet part of a layer (z_; conv_out_, o_, qrope_): never live at the same time
    // (Qwen3.6 35B, 2048-token chunks: 167 MB, ~18K tokens of context)
    const size_t z_bytes = std::max<size_t>(M * hp.ssm_d_inner * 4, 64);
    const int nhd = hp.ds41 ? 16 : nh_a * hp.head_dim;  // (DeepSeek-V4.1: no Qwen attention buffers)
    const size_t cv_bytes = (std::max<size_t>(M * hp.conv_dim() * 4, 64) + 4095) / 4096 * 4096,
                 o_bytes = (M * std::max(hp.ssm_d_inner, nhd) * 4 + 4095) / 4096 * 4096,
                 qr_bytes = M * nhd * 4;
    const bool share = hp.moe;
    auto sub = [&](cl_mem parent, size_t off, size_t bytes,
                   const std::source_location at = std::source_location::current()) -> cl_mem {
      if (opt.dry) return nullptr;
      cl_int err;
      cl_buffer_region r{off, bytes};
      cl_mem m = clCreateSubBuffer(parent, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
      CL_CHECK(err);
      m->site_file = at.file_name(), m->site_line = (unsigned)at.line();  // (its own site: ARC_BUF_TRACE, ARC_XPLACE)
      mems_.push_back(m);
      return m;
    };
    if (pack) {  // (made at the end, pack_views)
      const size_t S = M * hp.n_expert_used;
      pk.z = z_bytes, pk.h = S * hp.n_ff_exp_pad * 4, pk.y = S * hp.exp_embd() * 4;
      pk.cv = cv_bytes, pk.o = o_bytes, pk.qr = qr_bytes;
    } else if (share) {
      const size_t S = M * hp.n_expert_used, hb = S * hp.n_ff_exp_pad * 4, yb = S * hp.exp_embd() * 4;
      cl_mem a = buf(std::max(z_bytes, hb));
      z_ = sub(a, 0, z_bytes);
      mh_ = sub(a, 0, hb);
      cl_mem b = buf(std::max(cv_bytes + o_bytes + qr_bytes, yb));
      moe_yb_ = b, moe_yb_bytes_ = std::max(cv_bytes + o_bytes + qr_bytes, yb);  // (Inkling's attention rows share it)
      conv_out_ = sub(b, 0, cv_bytes);
      o_ = sub(b, cv_bytes, o_bytes);
      qrope_ = sub(b, cv_bytes + o_bytes, qr_bytes);
      my_ = sub(b, 0, yb);
    } else {
      z_ = buf(z_bytes);
    }
    if (has_qz_) {
      const size_t C = hp.conv_dim(), Di = hp.ssm_d_inner, nab = hp.gdn_nab();
      qz_out_ = buf((C + Di + nab + 64) * 4);
      if (!opt.dry) {
        cl_int err;
        cl_buffer_region rz{C * 4, Di * 4}, ra{(C + Di) * 4, (nab + 64) * 4};
        qz_z_ = clCreateSubBuffer(qz_out_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rz, &err);
        CL_CHECK(err);
        mems_.push_back(qz_z_);
        qz_ab_ = clCreateSubBuffer(qz_out_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &ra, &err);
        CL_CHECK(err);
        mems_.push_back(qz_ab_);
      }
    }
    if (!share) {
      conv_out_ = buf(std::max<size_t>(M * hp.conv_dim() * 4, 64));
      if (!lean_) o_ = buf(M * std::max(hp.ssm_d_inner, nhd) * 4);
      // (the queries in floats: every row's for the f32 attention alone, else up to 16 rows', attn_prep)
      qrope_ = buf((lean_ && opt.attn_int8 ? 16 : M) * nhd * 4);
    }
    gb_ = buf(std::max<size_t>(M * hp.gdn_nab() * 4, 64));
    pk.qi = M * (size_t)nhd;
    if (!pack && !lean_) qi_ = buf(pk.qi);
    if (frows_) qf_ = buf(M * nh_a * hp.head_dim * 4);  // (the f32 queries of attn_fa_g)
    qsc_ = buf(M * nh_a * (hp.head_dim / 64) * 4);  // q scales per 64-dim block
    if (hp.streams() && !opt.attn_int8) fa_part_ = buf((size_t)8 * nh_a * 64 * (hp.head_dim + 2) * 4);
    if (hp.qwen3) rope_tab_ = buf(M * (hp.head_dim / 2) * 8);  // (Qwen3 dense: attn_prep_g with the table)
    // decode key-split partials: up to 4 rows x splits (small splits only while splits * sub-groups < 512)
    pk.ap = hp.ds41 ? 64 : (size_t)4 * std::max(ctx / 256 + 1, 512) * nh_a * (hp.head_dim + 2) * 4;
    if (lean_) lean_views(M, lean_row, nhd, aqn, pk.ap, sub);
    else if (!pack) apart_ = buf(pk.ap);
    // rows of a speculative verification pass or a batched pass over the slots
    // (DFlash2's head writes block - 1 draft rows whatever the drafts kept)
    batch_rows_ = std::min(16, std::max({1 + max_drafts(), opt.slots, 1, dfl_ ? dfl_B_ : 1}));
    logits_ = buf(std::max<size_t>(64, (size_t)n_logits() * 4 * batch_rows_));  // (a layer split's earlier stage: no head)
    if (logits_) logits_->dry_read_ok = true;  // (runz --spill-dry reads them, not looking: no line, zero/clrt.h)
    if (hp.moe) {
      const size_t S = M * hp.n_expert_used, F = hp.n_ff_exp_pad, NE = hp.n_expert;
      slots_ = (int)S;
      rl_ = buf(M * hp.router_rows() * 4);
      if (has_rgu_) {  // stacked router + shared gate / up output; the gate / up part as its own (aligned) buffer
        rgu_out_ = buf((size_t)(rgu_rows() + 2 * hp.n_ff_shexp) * 4);
        if (!opt.dry) {
          cl_buffer_region reg{(size_t)rgu_rows() * 4, (size_t)2 * hp.n_ff_shexp * 4};
          cl_int err;
          rgu_gu_ = clCreateSubBuffer(rgu_out_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
          CL_CHECK(err);
          mems_.push_back(rgu_gu_);
        }
      }
      mids_ = buf(S * 4);
      mwts_ = buf(S * 4);
      sgate_ = buf(M * 4);
      mcount_ = buf(NE * 4);
      moffs_ = buf((NE + 1) * 4);
      mcursor_ = buf(NE * 4);
      mtiles_ = buf((1 + 3 * (S / 16 + NE + S)) * 4);  // enough for 1-slot tiles too
      stok_ = buf(S * 4);
      swt_ = buf(S * 4);
      minv_ = buf(S * 4);
      if (!share) {
        mh_ = buf(S * F * 4);
        my_ = buf(S * hp.exp_embd() * 4);
      }
      // (Qwen4 on Xe2-LPG with every layer's records turned: a chunk's experts and shared expert run in one launch
      //  each, moe_xe and moe_xs, whose products stay in local memory: the int8 rows between them only for small passes
      //  and the draft block's, the shared output as halves, no room for decoded experts)
      const bool xe = hx_rows_ && !q2_ && xe_every();
      const size_t few = xe ? std::min(S, (size_t)hc_cap() * hp.n_expert_used) : S;
      mhq_ = buf(few * F * (q2_ ? 2 : 1) + 4096);  // (nt_mm asks for its inputs ahead, up to 2 KB past the last tile)
      mhsc_ = buf(S * (F / 32) * 4 * (q2_ ? 2 : 1));
      if (q2_) {  // (two-pass mode: the down input's residual at these offsets; the up projection apart from the gate)
        q2m_hq_ = S * F;
        q2m_sc_ = S * (F / 32) * 4;
        mh2_ = buf(hp.expert_gate() ? S * F * 4 : 64);
        // (the per-16 sums of ARC_MOE_Q2_DOWN, S x F / 8 bytes: 4 MiB at 4,096-token chunks of 8 experts and F 512;
        //  only where that path can run, the switch or the kind's default on: no VRAM for it otherwise)
        const char* q2dn_e = getenv("ARC_MOE_Q2_DOWN");
        // (the mins' form only: ARC_MOE_Q2_DOWN's bit 1, =1 or =3; a value out of 1-3 as =1, as expert.h reads it)
        const int q2dn_m = q2dn_e ? (atoi(q2dn_e) >= 1 && atoi(q2dn_e) <= 3 ? atoi(q2dn_e) : atoi(q2dn_e) != 0)
                                  : gemm_defaults().moe_q2_down;
        if (q2dn_m & 1) msum_ = buf(S * (F / 16) * 2 * 2);
      }
      // (the shared expert's output; Inkling 2 has none and sums its experts into ink_mo_ (engine_moe.h): 64 bytes,
      //  not ~9 KB a chunk token, 2026-12-02)
      // (and latent experts': into lat_)
      const size_t msh_f = xe && moe_xs_on(layers_[0], max_chunk) ? 2 : 4;  // (halves or floats)
      msh_ = buf(hp.inkling || hp.n_embd_exp > 0 ? 64 : M * hp.n_embd * msh_f);
      // (whole rows of n_embd: a tensor split sums it as such, tp_moe_combine_latent)
      if (hp.n_embd_exp > 0) lat_ = buf((M * hp.n_embd_exp + hp.n_embd - 1) / hp.n_embd * hp.n_embd * 4);
      mtstart_ = buf((NE + 1) * 4);
      // (moe_rg's XMX form in tiles of 32 / 64 slots, ARC_MOE_RG_TM: their own tile list from moe_scan -DTM2; only then,
      //  (1 + 3 x (S / 32 + NE)) x 4 bytes: ~6 KiB at 16K slots)
      if (hp.moe_std && moe_rg_tm_want() != 16) {
        mtiles2_ = buf((1 + 3 * (S / moe_rg_tm_want() + NE)) * 4);
        mtstart2_ = buf((NE + 1) * 4);
      }
      fill(mcount_, NE * 4);
      if (moe_gemm_ok() && !xe) {
        static const int g_env = getenv("ARC_MOE_G") ? atoi(getenv("ARC_MOE_G")) : 64;
        moe_group_ = std::clamp(g_env, 1, (int)NE);
        while (NE % moe_group_) --moe_group_;
        const size_t G = moe_group_, E_exp = hp.exp_embd(), rows = std::max(F, E_exp);
        moe_wq_ = buf(G * F * E_exp);
        // (ARC_INK_MOE_GEMM's NVFP4 in the Q8_16 form: 16 header words a row and superblock, not 10)
        const size_t hw = ink_moe_gemm_on() && hp.inkling ? 16 : 10;
        moe_wh_ = buf(w8_bytes_h((int)(G * rows), (int)(F * E_exp / rows)) / 10 * hw);
        if (moe_one_asked()) {  // (ARC_MOE_ONE's activation rows: a chunk's inputs or its slots', two passes' both)
          const size_t rows1 = std::max((size_t)M, (size_t)S), bytes1 = std::max((size_t)M * E_exp, (size_t)S * F);
          moe1_r2_ = bytes1;
          moe1_aq_ = buf(bytes1 * (q2_ ? 2 : 1));
          moe1_sc_ = buf(rows1 * 4);
          if (moe_one_res()) moe1_wr_ = buf(G * F * E_exp / 2);  // (4 bits a value)
        }
        if (moe_gemm_pad_on() && !opt.dry) {
          static std::once_flag said;
          std::call_once(said, [] {
            zlog::eprintf("inferzero: padded experts' gate / up through decode + GEMM for prompt chunks (ARC_MOE_GEMM_PAD=0: per tile)\n");
          });
        }
      } else if (moe_gemm_pad_on() && getenv("ARC_MOE_GEMM_PAD") && !opt.dry) {  // (asked for by name: say why not)
        zlog::eprintf("inferzero: ARC_MOE_GEMM_PAD=1: this model's expert types do not take decode + GEMM; per tile as before\n");
      } else if (!opt.dry) {
        const std::string line = moe_per_tile_line();
        if (!line.empty() && first_for_device(("moe_per_tile " + line).c_str())) zlog::eprintf("%s", line.c_str());
      }
    }
    if (dfl_) dfl_buffers();
    if (has_mtp) {
      const size_t mb = mtp_block_ ? M : 1;  // (DFlash alone: no MTP block rows)
      const size_t hw = mtp_hw();  // (Flash Next: hc streams a row)
      // (gyro-s5: an hc model's MTP block takes a chunk in pieces of M / hc_n rows (mtp_rows_hc), and mtp_prefill
      //  feeds it piece by piece: its residual rows (mtp_x_: a piece of hc streams, or its eh_proj's M rows of
      //  n_embd), token rows and the hidden rows it reads (hfin_) need one piece, not a chunk. Qwen4 at 4K chunks:
      //  288 -> 72 MB. One GPU; the MTP block on it)
      mtp_piece_ = mtp_piece_want();
      const size_t pr = mtp_piece_ ? std::min<size_t>(M, ((size_t)mtp_piece_rows() + 127) / 128 * 128) : mb;
      mtp_x_ = buf((mtp_piece_ ? std::max(pr * hw, M * (size_t)hp.n_embd) : mb * hw) * 4);
      pk.e = pr * hp.n_embd * 4, pk.hf = (pr + 1) * hw * 4, pk.hw = hw;
      if (!pack) {
        mtp_e_ = buf(pk.e);
        hfin_ = buf(pk.hf);
      }
      cl_buffer_region reg{hw * 4, pr * hw * 4};
      if (!opt.dry && !pack) {  // (packed: pack_views)
        cl_int err;
        hfin1_ = clCreateSubBuffer(hfin_, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
        CL_CHECK(err);
        mems_.push_back(hfin1_);
      }
      hlast_ = buf(hw * 4);
      hpend_ = buf((size_t)max_drafts() * hw * 4);  // (hidden states of the accepted drafts)
      hver_ = buf((size_t)(1 + max_drafts()) * hw * 4);
      mtp_h_ = buf(hw * 4);
      fill(hlast_, hw * 4);
      mtp_logits_host_.resize(hp.n_vocab);
    }
    // (the prompt attention's lists of tiles, zero/gemm/strategies/attn_xm.h: their full size here, whichever kind of
    //  chunk comes first. Made at the first attention before, with 64 bytes when that was a dense one: chunks of 128
    //  rows without an MTP block then wrote past them, a GPU reset, 2026-12-26)
    if (qx_wanted()) {
      qx_cnt_ = buf(((size_t)max_chunk / 8 + 1) * 4);
      if (pack) pk.tl = qx_tl_bytes();
      else qx_tl_ = buf(qx_tl_bytes());
    }
    if (pack) pack_views(pk, sub);
    for (int r = 0; r < kRoles; ++r)
      if (stage_need_q_[r]) {
        stage_q_[r] = buf(stage_have_q_[r] = stage_need_q_[r]);
        stage_h_[r] = buf(stage_have_h_[r] = stage_need_h_[r]);
      }
    h8_w2_reserve();  // (ARC_H8_W2's residual planes: zero/engine_h8.h)
    if (hp.ds41) alloc_ds41();
    if (hp.inkling) alloc_inkling();
    // (DeepSeek-V4.1: with ARC_DS_LM only, zero/engine_ds41.h; not Inkling; lm_late: once the cache's size is known)
    if (lm_stream_alloc() && !lm_late()) alloc_lm_stream();
    fill(x_, x_bytes());
    logits_host_.resize(n_logits());
    if (has_mtp || copy_on() || opt.mtp) spec_logits_host_.resize((size_t)n_logits() * (1 + max_drafts()));
    x_host_.resize(hx_rows_ ? std::max((size_t)16 * hp.hce(), (size_t)std::max(64, mtp_piece_rows()) * hp.n_embd) : M
        * hp.hce());
  }
  // (an hc model's MTP block takes a chunk in pieces, alloc_buffers; ARC_MTP_PIECE=0: a chunk, as before)
  bool mtp_piece_want() const {
    static const bool piece_env = !getenv("ARC_MTP_PIECE") || atoi(getenv("ARC_MTP_PIECE")) != 0;
    return piece_env && has_mtp && hp.hc && mtp_block_ && !tp_on() && mtp_hw() == (size_t)hp.hce() && hp.hc_n > 1;
  }
  // Muse Glimmer on 4-bit panels (g4_lean): the other working buffers inside big_, used so (M rows a chunk):
  //  a chunk's attention: [q | k | v] floats and the gate's halves (M x lean_row), behind them its output o_ and the
  //    int8 queries qi_ (to 260 of 327 MB at M 4,096); V's halves (sw_vh_) where the rows were, once attn_prep has read
  //    them (sw_room). Then the output product, from big_'s start, when o_ is read
  //  a chunk's feed-forward: gate and up over all of it; nothing of the attention is read any more
  //  between two layers with a drafter: the tiles made ahead at the start (G4Tiles), the int8 rows (aq_, asc_, absum_)
  //    behind them, the feature product at the end (g4_beside)
  //  up to 16 rows, a check or the drafter: their products in the first 3 MB; the int8 rows, the attention's scratch
  //    (apart_), o_ and qi_ at their places, none over another
  static constexpr size_t kLeanTiles = (size_t)32 << 20;  // (G4Tiles' part: 27.7 MB at 4,096 rows)
  size_t lean_o_ = 0, lean_bytes_ = 0;                    // (where o_ begins; big_'s bytes)
  template <class Sub>
  void lean_views(size_t M, size_t lean_row, int nhd, size_t aqn, size_t ap, Sub& sub) {
    auto al = [](size_t n) { return (n + 4095) / 4096 * 4096; };
    lean_bytes_ = big_ ? big_->size : 0;
    lean_o_ = al(M * lean_row);
    const size_t o = M * nhd * 4, qi = M * (size_t)nhd, sc = aqn / 32 * 4, sum = aqn / 16 * 2;
    size_t at = std::max(kLeanTiles, al(M * (size_t)hp.n_embd + M * (size_t)hp.n_embd / 16));
    const auto part = [&](size_t bytes) { const size_t a = at; at = al(at + bytes); return a; };
    const size_t aq = part(aqn), as = part(sc), ab = part(sum);
    const bool ap_in = al(at + ap) <= lean_o_;  // (it grows with the context: apart above 131,072 tokens or so)
    const size_t pa = ap_in ? part(ap) : 0;
    if (!ap_in) apart_ = buf(ap);
    const bool fits = opt.dry || (lean_o_ + al(o) + qi <= lean_bytes_ && at <= lean_o_);
    if (!fits) {  // (another shape or a small chunk: apart)
      o_ = buf(o), qi_ = buf(qi), aq_ = buf(aqn), asc_ = buf(sc), absum_ = buf(sum);
      if (ap_in) apart_ = buf(ap);
      lean_o_ = 0;
      return;
    }
    if (opt.dry) return;
    o_ = sub(big_, lean_o_, o), qi_ = sub(big_, lean_o_ + al(o), qi);
    aq_ = sub(big_, aq, aqn), asc_ = sub(big_, as, sc), absum_ = sub(big_, ab, sum);
    if (ap_in) apart_ = sub(big_, pa, ap);
  }
  // V's halves of a layer for a chunk of T rows whose products left M rows in big_: null where they do not fit
  cl_mem sw_room(size_t bytes, int T) {
    if (!lean_o_ || T <= 16) return nullptr;
    const size_t rows = (size_t)lean_m_ * (2 * hp.n_head + 2 * hp.n_head_kv) * hp.head_dim * 4;
    if (bytes <= rows) return from(big_, 0);
    const size_t at = (rows + (size_t)lean_m_ * hp.n_head * hp.head_dim * 2 + 4095) / 4096 * 4096;  // (behind the gate)
    return at + bytes <= lean_o_ ? from(big_, at) : nullptr;
  }
  int lean_m_ = 0;  // (the rows of the attention's products at hand: the gate lies behind them)
  // gyro-s5, ARC_BUF_PACK (default 1, =0: apart as before): per-chunk buffers that are never live at the same time
  // placed in one allocation, from their traced live intervals (ARC_BUF_TRACE + bench\buf_liveness.ps1 -T 0 -Pairs:
  // every chunk, decode, draft and verification pass of runz at 4,096- and 8,192-token chunks and of the server at 140K
  // of context). Only the configuration traced: Qwen4's form (MoE, hc streams, PLE, QSA, an MTP block taking chunks in
  // pieces) in fast mode on an Xe2-LPG GPU, one GPU, one slot, no DFlash / DSpark: other kinds, modes and models run
  // other kernels on these buffers. Qwen4 35B at 4,096-token chunks: 268 MB less (+ the QSA scores' ~30 MB at 140K)
  struct PackSizes {
    size_t ap = 0, mk = 0, hx = 0, qx = 0, qxp = 0, sc = 0, tl = 0, z = 0, h = 0, y = 0, cv = 0, o = 0, qr = 0, qi = 0;
    size_t e = 0, hf = 0, hw = 0;
  };
  bool buf_pack_on() const {
    static const bool env = !getenv("ARC_BUF_PACK") || atoi(getenv("ARC_BUF_PACK")) != 0;
    return env && hp.moe && hp.hc && has_ple() && !hp.inkling && !hp.ds41 && stage_qsa_count() > 0 &&
           cl_.xmx && !cl_.sg8 && gemm_kind() == gemm::Kind::Xe2LPG && !fn_precise() && mtp_piece_want() && !dfl_ &&
           !dsp_ && opt.slots <= 1 && opt.pp_size <= 1 && opt.tp_size <= 1;
  }
  // The allocation b: my_ (the experts' outputs) over all of it; conv_out_ and hc_xn_ at 0, o_ after conv_out_, qrope_
  // / z_ / mh_ after o_ (z_ and o_, conv_out_ and z_ are live at once); from 0 up: qi_ (live with o_ and qrope_: below
  // conv_out_'s end), hfin_, mtp_e_, qsa_qx_, qsa_qxp_, qsa_sc_ (each live with some of the others: one after another).
  // apart_ (live with qi_ and o_ alone) and qsa_mask_ behind it (with qi_, the queries, scores and lists; where the
  // chunk kernels of attn_xm.h are off with o_ and apart_ too): where qrope_, z_ and mh_ lie.
  // Every pair overlapping here was checked never live at once in the traces (pairs live at once: apart).
  template <class Sub> void pack_views(const PackSizes& p, Sub& sub) {
    auto al = [](size_t n) { return (n + 65535) / 65536 * 65536; };
    const size_t hi = p.cv + p.o;  // (qrope_, z_, mh_)
    const size_t mk_at = hi + al(p.ap), top = std::max(hi + std::max({p.qr, p.z, p.h, p.ap}), p.mk ? mk_at + p.mk : 0);
    size_t at = 0, qi_at = 0, hf_at, e_at, qx_at, qxp_at, sc_at;
    const bool qi_in = p.qi <= p.cv;  // (else apart: it is live with o_)
    if (qi_in) at = al(p.qi);
    hf_at = at, at = al(at + p.hf);
    e_at = at, at = al(at + p.e);
    qx_at = at, at = al(at + p.qx);
    qxp_at = at, at = al(at + p.qxp);
    sc_at = at, at = al(at + p.sc);
    // (the attention's lists of tiles are read while o_ is written and qi_ read; made when the queries and scores are
    //  done with: over those, below o_, or behind everything where they do not fit there)
    const size_t tl_at = qx_at + p.tl <= p.cv ? qx_at : al(std::max(at, top));
    if (p.tl) at = std::max(at, tl_at + p.tl);
    const size_t bytes = std::max({p.y, p.hx, top, at});
    const size_t apart_bytes = std::max(p.z, p.h) + std::max(p.cv + p.o + p.qr, p.y) + p.hx + p.qi + p.hf + p.e + p.qx
        + p.qxp + p.sc + p.tl + p.ap + p.mk;
    cl_mem b = buf(bytes);
    moe_yb_ = b, moe_yb_bytes_ = bytes;
    if (!qi_in) qi_ = buf(p.qi);
    if (!opt.dry) {
      my_ = sub(b, 0, p.y);
      if (hp.moe && p.y / 4
          + 65536 > hi) throw
          std::logic_error("pack_views: the experts' tiled inputs reach into mh_ (ARC_BUF_PACK=0: apart)");
      // (the experts' tiled inputs, zero/gemm/strategies/expert_xm.h, expert_xg.h: before my_ is written, beside mh_)
      xm_act_ = sub(b, 0, std::min(p.y, p.y / 4 + 65536));
      // (a small pass's outputs, below mh_, their input there)
      if (const size_t y8 = (size_t)8 * hp.n_expert_used * hp.n_embd * 4; hp.moe && y8 <= std::min(p.y, hi)) xm_my8_ =
          sub(b, 0, y8);
      conv_out_ = sub(b, 0, p.cv);
      hc_xn_ = sub(b, 0, p.hx);
      o_ = sub(b, p.cv, p.o);
      qrope_ = sub(b, hi, p.qr);
      z_ = sub(b, hi, p.z);
      mh_ = sub(b, hi, p.h);
      apart_ = sub(b, hi, p.ap);
      if (p.mk) qsa_mask_ = sub(b, mk_at, p.mk);
      if (qi_in) qi_ = sub(b, qi_at, p.qi);
      if (p.hf) {
        hfin_ = sub(b, hf_at, p.hf);
        hfin1_ = sub(b, hf_at + p.hw * 4, p.hf - p.hw * 4);
        mtp_e_ = sub(b, e_at, p.e);
      }
      qsa_qx_ = sub(b, qx_at, p.qx);
      if (p.qxp) qsa_qxp_ = sub(b, qxp_at, p.qxp);
      qsa_sc_ = sub(b, sc_at, p.sc);
      if (p.tl) qx_tl_ = sub(b, tl_at, p.tl);
      static std::once_flag said;
      std::call_once(said, [&] {
        zlog::eprintf("inferzero: per-chunk buffers never live at once share one allocation: %.0f MB less "
                      "(ARC_BUF_PACK=0: apart)\n",
                      (double)(apart_bytes - bytes - (qi_in ? 0 : p.qi)) / 1048576.0);
      });
    }
  }
  // the layer-major residual stream (x_all_) is made: a model whose prompts can go layer by layer (engine.h forward).
  // Not Inkling 2, which never takes that path: 2026-12-02, its x_all_ was ~9 KB a chunk token plus a segment of up
  // to 16,384 rows (~150 MB at a server's context) never used (ARC_DUMP_BUFS)
  // (nor in the server where prompts go chunk by chunk, zero/engine_prompt.h: 0.14-0.59 GiB it held and never used)
  bool lm_stream_alloc() const {
    if (lm_off_) return false;
    if (opt.prompt_layers >= 0 && stream_ && w8_resident && (opt.prompt_layers == 0 || !prompt_order_choice()))
      return false;
    return lm_prompts() && !hp.inkling && (!hp.ds41 || ds_lm_on());
  }
  // tokens per layer-major prompt segment (Flash Next: 8192, its residual rows are 4 streams wide)
  int lm_seg_for(int c) const {  // (small_plan_: plan_tight)
    const int top = hp.ds41 ? ds_lm_seg() : hp.streams() ? 8192 : small_plan_ ? small_seg_ : 16384;
    return std::max(max_chunk, std::min(c, top) / max_chunk * max_chunk);
  }
  // Prompts longer than a chunk go layer by layer (forward_layer_major) with just-in-time or streamed weights, and,
  // since 2026-11-14, on a dense split model with resident weights when ARC_TP_OVERLAP=1 (or ARC_TP_LM=1, layer by
  // layer without the overlap, to measure the two apart): the overlap hides the sums behind the next chunk only in
  // layer-major passes, so with resident weights (chunk by chunk) it never switched on (manoreken2's 4 B60s, the 27B
  // at 64K: 1,169 tok/s without it, 1,172 with it, issue #4). The same kernels on the same chunks in the same order
  // per layer (a chunk's attention and DeltaNet read the earlier chunks' KV and state of that layer, written before
  // it either way): the logits stay the same bit for bit. MoE splits (their combine sums) and Flash Next's PLE stay
  // as they were.
  bool lm_resident_tp() const {
    if (opt.tp_size <= 1 || !w8_resident || stream_ || hp.moe || hp.ds41) return false;
    static const bool on = (getenv("ARC_TP_OVERLAP") && atoi(getenv("ARC_TP_OVERLAP")) != 0) ||
                           (getenv("ARC_TP_LM") && atoi(getenv("ARC_TP_LM")) != 0);
    return on;
  }
  bool lean_ = false;  // (g4_lean, once the weights are loaded: strategies/g4.h)
  bool lm_prompts() const { return !lean_ && (!w8_resident || stream_ || lm_resident_tp()); }

