// Gyro's trellis-coded experts (TQK6 / TQK7 ...; docs/gyro-plan.md) on the shared per-tile kernels and moe_rg: what
// zero/gemm/strategies/expert.h asks for them. The fast forms for Xe2-LPG are expert_xg.h's; these run on every other
// GPU, and there with ARC_MOE_XG=0. A part of class Engine (zero/engine.h), included inside the class body, not a
// header of its own.
//
// Gate / up read the FFN input rotated per 128 values (aqr_ / ascr_, engine_moe.h tq_rot_quant), the down rows theirs
// from moe_quant -DTQ_ROT.
bool tq_gu_rot(const Layer& L) const { return ggml_is_tq(L.ex_type[0]) && tq_rot_gu_; }
// The state-table kernels (-DTQ_ST): a 128 KiB table in local memory and persistent work-groups of `wg` work-items,
// eight of them, one a Xe-core of the Arc 140V. A GPU without that much local memory (Meteor Lake's Xe-LPG: 64 KiB)
// keeps the grid forms, said once. Not the pair types TQP. ARC_TQ_ST=0: the grid forms
bool tq_st_fits(uint32_t wg) {
  static uint32_t slm = 0, maxwg = 0;
  static const bool got = (zrt::group_limits(zrt::D(), slm, maxwg), true);
  (void)got;
  const bool ok = slm >= 131072 && maxwg >= wg;
  static bool said = false;
  if (!ok && !said) {
    said = true;
    zlog::eprintf("inferzero: Gyro's state-table expert kernels off: this GPU gives a work-group %u KiB of local "
                  "memory "
                  "and %u work-items (128 KiB and %u needed)\n", slm / 1024, maxwg, wg);
  }
  return ok;
}
bool tq_st(uint32_t t, uint32_t wg) {
  static const bool env = !getenv("ARC_TQ_ST") || atoi(getenv("ARC_TQ_ST")) != 0;
  return env && ggml_is_tq(t) && t != GGML_TQP5 && t != GGML_TQP6 && t != GGML_TQP7 && tq_st_fits(wg);
}
static void tq_st_grid(size_t* gws, size_t* lws, size_t wg) { gws[0] = 8 * wg, gws[1] = 1, lws[0] = wg; }
// moe_rg's options for matrix i of a layer with trellis experts (decode_moe.cl IS_TQ, DP4a: the trellis decoding, not
// the multiply-adds, limits these kernels, so the XMX form gained nothing). gyro-s3, 2026-11-25, a 4,096-token prompt:
// - -DTQ_ST: 8 persistent work-groups of 512, +34 %;
// - -DRG_2D: the gate / up rows' superblocks through transposed 2D block loads, a sub-group on the even or odd rows of
//   32; TQK rows of whole superblocks, a 2-row pitch a multiple of 16 bytes, a GPU with those loads: moe_gateup 1,490 /
//   1,859 -> 1,134 / 1,265 ms, bit for bit. By default on 16-lane iGPUs, where it was checked; ARC_RG_2D=1 / 0 forces
//   it
std::string tq_rg_defs(const Layer& L, int i) {
  const uint32_t t = L.ex_type[i];
  if (!ggml_is_tq(t)) return {};
  const int E = hp.n_embd, F = hp.n_ff_exp;
  std::string d = i == 2 && hp.n_ff_exp_pad != F ? " -DFV=" + std::to_string(F) : std::string();
  if (!tq_st(t, 512)) return d;
  d += " -DTQ_ST";
  static const int env = getenv("ARC_RG_2D") ? atoi(getenv("ARC_RG_2D")) : -1;
  const int bb = t == GGML_TQK6 ? 52 : t == GGML_TQK7 ? 60 : 0;  // (decode.cl BB: 4 + 2 x 32 K / 8)
  const bool on = env > 0 || (env < 0 && zrt::integrated() && !cl_.sg8);
  if (on && cl_.block2d && i < 2 && bb > 0 && F % 32 == 0 && E % 256 == 0 && (2 * (E / 256) * bb) % 16 == 0) d +=
      " -DRG_2D";
  return d;
}
