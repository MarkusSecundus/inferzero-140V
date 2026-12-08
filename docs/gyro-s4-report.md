# gyro-s4: the rebase on upstream, upstream's way against ours, and the mixer rows (2026-12-08)

The Arc 140V (Lunar Lake), driver 32.0.101.9175, Balanced power mode, Gyro-S v3 (Qwen3.8 Flash Next, trellis
experts; the GGUF's SHA-256 starts 68e4837d) with its MTP drafter (unchanged since 2026-10-05). Logs and scripts of
the runs were kept outside the repository.

## 1. What was done

- **The rebase.** gyro-s4 is gyro-s3's 58 commits rebased on origin/main 5924186f. Where upstream and gyro-s3 had two
  ways of doing the same thing, both were kept, and ours became a switch, `ARC_OURS_*`. gyro-s3 is unchanged.
- **Fixed after the rebase:**
  - two build errors;
  - a crash on prompts of 64 rows or fewer: the trellis expert kernels were built with 256 registers by upstream's
    rule and then launched with 1,024 work-items;
  - `ARC_OURS_HC_PACK` giving wrong prompt logits (described in 3);
  - a routing mistake of the merge that would have sent Qwen4's exact mixer rows to the int8 prompt kernels.
- **Measured:** upstream's way against each of our switches (section 2).
- **Defaults chosen:** our switches that were faster are on by default for models with trellis experts and off for
  every other model, which keeps upstream's tuning (section 4).
- **The mixer rows made exact and fast** (section 5).

## 2. Upstream's way against ours

What each switch does:

| Switch | What it does |
|---|---|
| `HC_REQ8` | the mixers' quantized rows requantized to Q8_0 at load |
| `HC_PACK` | hc_up's rows stored without their zero padding |
| `HC_UPR` | hc_up1 computes two outputs a sub-group |
| `HC_KPW` | hc_down1 takes two K slices a work-group |
| `HC_EPI` | the combine after attention done in the output GEMV's epilogue |
| `GV2` | 2 rows a sub-group for every GEMV on 16-lane XMX iGPUs |
| `HC_UP_UNROLL` | hc_up1's superblock loop unrolled |
| `MTP_VOCAB` | the MTP drafter drafts from 49,152 tokens, with a fallback to all |
| `MOE_HC` | the MoE output and its combine into the streams in one kernel |
| `XSPLIT_EARLY` | a split token's missing experts get their cache slots before the hits' kernels |

How they measured:

| Switch | Logits against upstream | Generation | Kept on for Gyro |
|---|---|---|---|
| `HC_REQ8` | differ (rows requantized) | 12.9 -> 14.75 tok/s; prompts +40-70 % | yes |
| `HC_PACK` | bit for bit (after the fix) | hc_up1 -19 % | yes |
| `HC_UPR` | bit for bit | hc_up1 -10 % | yes |
| `HC_KPW` | bit for bit | hc_down1 -7 % | yes |
| `HC_EPI` | bit for bit | +0-4 % (within noise) | yes |
| `GV2` | bit for bit | GEMVs -5-9 % | yes |
| `HC_UP_UNROLL` | bit for bit | hc_up1 -2 % (within noise) | yes |
| `MTP_VOCAB` | not applicable | MTP 25.7 / 26.1 -> 31.6 / 29.2 tok/s | yes |
| `MOE_HC` | differ slightly (see 6) | -3 % | no |
| `XSPLIT_EARLY` | not applicable | none | no |

- The split race of F30 (11-20) is gone. Five runs from a cold expert cache gave the same KL to the last digit, with
  and without the split.
- Noise: two runs of the same computation differed by up to 9 % in generation speed, and the same prompt by up to
  ±25 % (expert reads from the SSD, heat). So the comparisons used interleaved rounds and GPU-time profiles
  (`--prof`, `--prof-gen`), whose per-kernel times are steadier.

## 3. A bug: packed hc_up rows in prompts

Upstream keeps the mixers' rows exact. Gyro-S's hc_down rows are Q6_K, which upstream stored as f32, and f32 rows send
a prompt chunk's mixers to `hc_gemm_f32`. That kernel read padded rows only. So with `ARC_OURS_HC_PACK` alone:
- the prompt logits were wrong (the top token differed from the first row on);
- a 2,513-token prompt lost the GPU in `moe_scatter` (the wrong values probably made bad expert ids). It needed a
  restart.

In gyro-s3 both mixers were requantized to Q8_0, so packing never met that kernel. Now `hc_gemm_f32` reads packed rows
too (`-DHC_RS`).

## 4. The defaults for Gyro

On: `HC_REQ8`, `HC_PACK`, `HC_UPR`, `HC_KPW`, `HC_EPI`, `GV2`, `HC_UP_UNROLL`, `MTP_VOCAB`. Each switch still takes
`=0` / `=1` for any model.

| | Upstream's way | gyro-s4's default |
|---|---|---|
| Generation, 128 tokens | 13.03 / 12.80 tok/s | 16.90 / 16.89 |
| 2,513-token prompt | 244 / 242 tok/s | 342-412 |
| MTP, C++ prompt | 24.6 / 21.1 tok/s | 31.6 / 29.2 |
| KL decode / prompt (363 tokens) | 0.0076 / 0.0081 | 0.0083 / 0.0091 |

- With every switch at 0 the logits are upstream's bit for bit.
- Unset, they are the eight switches' bit for bit.

## 5. The mixer rows: exact and fast

`HC_REQ8` is fast because Q8_0 rows are small (272 bytes per 256 values, so a generated token reads few bytes) and
because prompts then run the mixers on the engine's int8 XMX GEMMs. Its cost is accuracy: Q6_K values can't be held
exactly in Q8_0, which raises the KL by about 10 % (above). Upstream's exact rows were slow: hc_down's f32 rows were
21 % of generation's GPU time (13.9 MB a call), and prompts ran the mixers with f32 multiply-adds.

Done:
- **hc_down's Q6_K rows as Q8S** (`-DHC_Q8S`, upstream's form for Qwen4's Q6_K hc_up rows): each 16 values' f32
  scale, then the int8 values, 320 bytes per 256 values. Bit for bit the f32 rows' results. `ARC_HC_DOWN_Q8S=0`: f32.
- **hc_up's exact rows packed** too, now that `hc_gemm_f32` reads packed rows.
- **The prompt mixers as two-pass int8 GEMMs on the exact rows**, upstream's `ARC_HC_W8`:
  - Q8S down rows go through `hc_gemm_q8s`, with 32 rows a work-group;
  - the up projection's two passes run in one launch (`hc_up_one`), bit for bit;
  - on by default for Gyro when its rows are exact.

Where it stands, with the rows exact (`ARC_OURS_HC_REQ8=0`) against the default:

| | f32 rows (upstream) | Exact rows now | `HC_REQ8` |
|---|---|---|---|
| hc_down1, 128 tokens | 1,969 ms | 730 ms | 661 ms |
| hc_up1, 128 tokens | 1,021 ms | ~870 ms | ~870 ms |
| Generation | 13.6 / 13.2 tok/s | within 1-3 % of `HC_REQ8` | 15.6-17.0 |
| A 2,513-token prompt's mixers (GPU time) | 3.7 s | 2.4 s | 1.2 s |
| KL decode / prompt | 0.0076 / 0.0081 | 0.0076 / 0.0081 | 0.0083 / 0.0091 |

What is left is the prompt's hc_down: 0.85 s on `hc_gemm_q8s`, which uses DP4a rather than XMX, plus 0.5 s for
quantizing its input twice. The next step would be an XMX hc_down for prompts: f16 inputs (exact for the int8 weight
values; 11 bits for the inputs against int8's 7-8), f32 sums, each 16 values' scale applied after its DPAS step. It
would also remove the input's two int8 passes. Until the exact rows' prompts are as fast, `HC_REQ8` stays Gyro's
default.

The value of finishing it: about 10 % less divergence from the f32 reference at the same speed; fewer of our own
switches to carry through rebases (`HC_REQ8`); and possibly Qwen4, whose opt-in `ARC_HC_W8` runs its Q8S hc_up rows
on the same DP4a kernel. Parked as low priority on 2026-12-08: the KL gain is small for this use.

## 6. Notes for later

- **Upstream's `ARC_HC_RINV`** (`hc_combine_rms`, the next mixer's 1 / rms computed while combining) is not bit for
  bit on this GPU, though its comment says it is. Its logits differ from `ARC_HC_RINV=0` from the first generated
  token on (max |d| 0.44), at the same KL. `MOE_HC` matches upstream with `ARC_HC_RINV=0` bit for bit.
- **Old expert files.** The expert files of Gyro-S v1 and v2 are still on the disk.
- **v1 references.** `tests/data`'s Gyro reference and `docs/gyro-plan.md` still name v1. A v3 reference was made
  for these runs; it was not committed (recordings stay out of the repository).
- **Qwen4-35B-A3B:** waits for the choice of a quant. Our switches stay off for it, so it runs upstream's tuning.
