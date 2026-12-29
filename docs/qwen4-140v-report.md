# Qwen4-35B-A3B on the Arc 140V: the overnight run (2026-12-09)

The user's laptop: Arc 140V (Lunar Lake, Xe2-LPG), 32 GB LPDDR5X, Windows 11, driver 32.0.101.9175. Power mode: the
laptop was in a performance mode through the night (the user switched it to Balanced in the morning); section 3b's
profile is in Balanced. The model: unsloth UD-IQ4_XS (two parts, both SHA-256 checked), fast mode (`--fast`), the user's
everyday mode. Branch gyro-s4 (upstream's Qwen4 support plus our 140V work). Nothing here is committed: the changes
are in gyro-s4's working tree, listed in section 9.

Plan: measure first (task 0 of `docs/b-line-comparison.md`, in the main checkout), then optimize, biggest time first.

## 1. Status

Against the start of the night (gyro-s4 at 93ba7c36), the same laptop, interleaved rounds: three at 04:00-04:20
(before items 15-16 of section 4), two more with the final build at 05:05-05:25 (the laptop hot after hours of load):

| | Start | Final | Change |
|---|---|---|---|
| Prompt, 4,096 tokens | 486-491; 480 / 506 tok/s | 674-695 (before 15-16); 618-686 | **+31-40 %** |
| Prompt, 16,384 tokens | 465 tok/s | 635-643 tok/s | **+38 %** |
| `--mtp`, C++ prompt, 256 tokens | 34.0-35.8; 35.2 tok/s | 41.1-42.4 (before 15-16); 42.1 / 44.1; **42.9-47.0** (with 18-20, 05:40) | **+19-30 %** |
| Plain generation, 256 tokens | 25.3-25.7; 24.4 / 24.9 tok/s | 25.9-26.2; 25.9 / 25.9 | **+2-5 %** |
| KL against f32, 400 tokens | decode 0.0254; prompt 0.0300 code, 0.0263 prose | 0.0254; 0.0298, 0.0257 | the same |
| serverz, `--fast --mtp`, a chat request | - | 200 tokens at 43.9 / 44.3 tok/s (the final build) | - |

- Plain generation's logits are bit for bit the start's with `ARC_HC_W8=0` (only the prompt's mixers changed their
  numbers, inside the KL above); the MTP text is the same 256 tokens as the start's.
- No GPU hang, no crash. The CHANGELOG entry (2026-12-09) and six `docs/before-after.md` rows are written.
- After an update, the first request compiles the changed kernels once (serverz: 11.7 tok/s on that first request,
  44 tok/s from the second); they are cached for later runs.
- **Nothing is committed** (git is the user's): the diff is in gyro-s4's working tree (section 9).
- The Discord webhook in `%USERPROFILE%\.claude\discord-webhook.url` was dead since 2026-12-08 00:10 (401); the user
  gave a new one at 01:20, which works.

## 2. Baseline (gyro-s4 as committed, 93ba7c36)

Fast mode, runz, a C++ text (400 tokens of `zero/xcache.h`) as the prompt unless said:

| | Result |
|---|---|
| Load | 18 GB expert file written once in 48 s; all 10,496 experts fit the GPU cache (16.8 GiB, 100 % hits, `W8 resident`); 21.1 GiB of GPU buffers, **RAM free 0.03 GiB while it runs** |
| Generation, 256 tokens | 27.2 / 24.2 tok/s (two runs; the spread is heat) |
| `--mtp` (3 drafts), C++ prompt, 256 tokens | **42.3 / 37.4 tok/s**, 84 % of drafts accepted, 3.46 tokens a main-model pass |
| Prompt, `--bench-pp` | 2,048: ~500 tok/s; 4,096: ~485; 16,384: ~460 |
| KL against f32 (400 tokens) | code: decode 0.025, prompt 0.030; prose: prompt 0.026 |
| Bytes a token | 2,650 MB: at the 103 GB/s measured, a limit of ~39 tok/s plain |

Upstream's own numbers for comparison: the 125H (no XMX) 15.7-16.9 tok/s precise, pp4096 410-463 fast; the
comparison's estimate for the 140V was ~400-650 tok/s prompts in fast mode.

## 3. Where the time goes

Generation, `--prof-gen`, 128 tokens: 39.9 ms of GPU time a token (profiling adds a little), 60 GB/s on average.

| Part | ms a token | MB a token | GB/s | At 103 GB/s | Lost |
|---|---|---|---|---|---|
| `gemm_qkvz` (DeltaNet in-projections) | 5.66 | 521 | 92 | 5.1 | 0.6 |
| Experts `moe_gateup` + `moe_down` | 7.99 | 549 | 71 / 65 | 5.3 | 2.7 |
| `lm_head` | 4.61 | 418 | 91 | 4.1 | 0.5 |
| Mixers `hc_up1` + `hc_down1` | 7.81 | 421 | 50 / 60 | 4.1 | 3.7 |
| `gemm_ssm_out`, `gemm_q`, `gemm_o`, `ple_key` | 5.68 | ~640 | 93-97 | 6.2* | ~0 |
| Shared expert + router (`gemm_router_sh`, `gemm_down_sh`) | 2.44 | 168 | 78 / 53 | 1.6 | 0.8 |
| `gdn_recur` | 1.60 | 170 | 80 | 1.6 | ~0 |
| ~20 small kernels (routing, quantizing, norms, combines, attention) | ~4.9 | small | - | ~0.5 | ~4 |

(*: the profile's GB/s, not 103, is what these reach; the column is bytes / 103 GB/s.) The host also waits on the GPU
about 4.7 times a token, 0.41 ms each (`ARC_LAUNCH_STATS=1`): ~2 ms of idle GPU a token.

## 3b. Generation after the night (committed build bd8feb5c, Balanced mode)

Plain generation 28.1 / 27.4 tok/s (256 tokens: 35.6-36.5 ms a token). `--prof-gen`, two runs of 256 tokens: 37.65 ms
of GPU time a token (profiling adds ~5 µs a kernel, ~812 kernels a token: the small kernels' times are upper bounds).

| Part | Kernels | ms a token | MB a token | At 103 GB/s | Lost |
|---|---|---|---|---|---|
| DeltaNet layers (30) | `gemm_qkvz` 92.7 GB/s, `gemm_ssm_out` 93.7, `gdn_recur` 79.0, `gemm_ab`, `gdn_conv`, `gated_norm_quant` | 10.82 | 920 | 8.93 | 1.89 |
| MoE (40 layers) | `moe_gateup` 86.3 GB/s, `moe_down` 81.1, `gemm_router_sh` 78.3, `gemm_down_sh` 53.8, `swiglu_quant`, `moe_route`, `moe_combine`, `moe_quant` | 10.03 | 717 | 6.96 | 3.07 |
| Mixers (81 + 81 calls) | `hc_up1` 53.3 GB/s, `hc_down1` 61.0, `hc_combine_rms` | 7.73 | 424 | 4.11 | 3.61 |
| Output head | `lm_head` 92.3 GB/s | 4.53 | 418 | 4.06 | 0.47 |
| Attention layers (10) | `gemm_q` 97.4 GB/s, `gemm_o` 93.6, `gemm_k` / `gemm_v` 64-67, `attention`, `attn_prep`, `qsa_ix`, `qsa`, ... | 4.24 | 311 | 3.02 | 1.22 |
| PLE | `ple_key` 97.0 GB/s, `ple_value`, `ple` | 0.30 | 22 | 0.22 | 0.08 |
| **Total** | | **37.65** | **2,811** | **27.29** | **10.36** |

The large GEMVs run at 92-97 GB/s (90-95 % of the 103 measured, itself ~75 % of LPDDR5X-8533's 136.5 theoretical). The
losses are in the mixers (latency-bound, section 6), the MoE's smaller kernels (the shared expert's down GEMV at 54
GB/s, the routing and quantizing kernels), and ~20 small kernels with few bytes. At 103 GB/s for every byte the limit
is ~36.6 tok/s.

## 3c. Fusing the small kernels and the mixers (2026-12-09, Balanced mode)

Two rounds: 70c6c5dd, then the working tree after it. Plain generation 27.8 / 26.3 -> 28.7 / 28.6 tok/s against
5e8433df; `--mtp` 49.3 / 49.1 -> 50.0 / 49.7 tok/s against 70c6c5dd. Logits bit for bit except the shared expert's
down projection (f32 input now, decode KL within its noise); the same MTP text throughout.

| Change | Measured (per 256 tokens, profiled) | Kept |
|---|---|---|
| FFN combine deferred into the next attention mixer (`ARC_HC_CFUSE2`) | `hc_combine_rms` 79 -> 4 ms, bit for bit | yes |
| Attention q / k / v in one GEMV (hc models, one GPU) | small, bit for bit | yes |
| `hc_down1` 4 rows a sub-group, loads first (`-DHC_DR`) | 880 / 934 -> 750 / 738 ms | yes |
| `hc_up1` 4 outputs a sub-group at one token (`ARC_HC_UPRN`), 2 at 2-4 rows | 1,052 / 1,055 -> 1,032 / 1,041; MTP 574 -> 545-554 | yes |
| `hc_up1` on the file's Q6_K rows (216 bytes a superblock, not 320; `ARC_HC_Q6R`) | 1,029-1,060 -> 991-1,017 (one token); at 4 rows 545 -> 709, or level decoded once | one token only |
| Shared expert down + SwiGLU in one launch (`shdown_swiglu`) | 321 / 297 -> 248 / 232 ms | yes |
| MTP verification: router + shared gate / up as one GEMV (`ARC_RGU_RT`) | 200 / 205 -> 121 / 123 ms | yes |
| Mixer rows loaded into registers before the prologue | `hc_up1` 1,027 -> 1,180; `hc_down1` 750 -> 775-929 | no |
| The next block's weights prefetched into the GPU cache during `hc_up1` | `hc_up1` +11 us a call per MiB, the next GEMV no faster | no |
| Shared expert inside `moe_down_q`'s launch (a grid row of its own) | 612 + 230 -> 845-873 ms | no |
| DeltaNet q / k / v + z + a / b as one GEMV at 4 rows | 517 -> 513-519 ms | no |

What these say about the 140V:
- The mixers are latency-bound, not byte-bound: `hc_up1` read a third fewer bytes and got 4 % faster. Its time is the
  chain of the kernel's phases (the partial sums, a barrier, the rows' loads, the reductions, the last work-group's
  quantization), each a memory latency for a single wave of work-groups.
- Loading the rows earlier did not overlap that chain; it made it longer (more loads in flight before the first
  phase, the thread's scoreboard tokens taken).
- The GPU's cache does not carry prefetched lines from one kernel to the next well enough to pay for them.
- Merging launches pays for small GEMVs (the router, 0.6 MB, at 30 GB/s alone) and not for ones near the bus's rate.
  It does not pay either for work added to a kernel that already keeps every thread busy (`moe_down`).

Plain generation's GPU time now (`--prof-gen`, 256 tokens): ~37.3 ms a token profiled; the losses against 103 GB/s
are the mixers (~2.6 ms a token), the MoE's smaller kernels and its expert GEMVs at 80-85 GB/s (~2.9 ms), and the
attention / DeltaNet layers' small kernels (~1.5 ms).

## 4. Changes tried

| # | Change | Result | Kept |
|---|---|---|---|
| 1 | gyro-s3's mixer / GEMV forms on Qwen4 (`ARC_OURS_HC_UPR`, `HC_KPW`, `HC_EPI`, `GV2`, `HC_UP_UNROLL`, `MOE_HC`) | each bit for bit the default's logits; no faster (two rounds of `--prof-gen` within noise): upstream's own mixer forms (`HC_UPN`, `CFUSE`, `RINV`) already cover them for Qwen4 | no (stay Gyro-only) |
| 2 | `ARC_OURS_MTP_VOCAB` for Qwen4 (drafts from a 49,152-token head, with the fallback) | `--mtp`, C++ prompt, 256 tokens, interleaved: 35.0 / 35.4 -> **42.8 / 41.3 tok/s** (+19 %), acceptance 84.3 -> 83.4 % | **yes, Qwen4 default** |
| 3 | Prompt mixers: upstream's `ARC_HC_W8` (int8 two-pass on the exact rows) | pp4096 508 / 484 -> 597 / 569 tok/s; KL prompt 0.030 -> 0.029 (code), 0.026 -> 0.027 (prose); hc_up on `hc_gemm_q8s` (DP4a) 889 ms | superseded by 4 |
| 3b | `ARC_OURS_HC_REQ8` (requantized mixer rows, int8 modes) for comparison | pp4096 743 / 693 tok/s, but KL decode 0.025 -> 0.035 (top-1 375 -> 362 / 400): generation's hc_up rows lose their exactness | no |
| 4 | W8 with the file's Q6_K hc_up rows kept for prompts (`GpuWeight::p8`): their W8 form is exact, so hc_up runs on the int8 XMX GEMMs, both passes in one launch (`hc_up_one`); W8 on by default for Qwen4 in fast mode | pp4096 500 / 488 -> **656 / 612 tok/s**; hc_up 889 -> 366 ms; KL prompt 0.030 (code), 0.023 (prose); generation's logits bit for bit with `ARC_HC_W8=0`; expert cache still 100 % (+0.36 GiB of buffers) | **yes** |
| 6 | W8's down projection in one int8 pass (`ARC_W8_DOWN1`; default in fast mode) | pp4096 624-632 -> 646-658 tok/s; KL prompt code 0.0298, prose 0.0257 (the f32 mixers' 0.030 / 0.026) | **yes** (fast mode) |
| 7 | MTP drafts a step, 3 / 4 / 5 (`--mtp-drafts`) | 47.9 / 44.5 / 42.4 tok/s, then 40.5 / 38.5 / 36.0: more drafts, lower acceptance (83 / 74 / 68 %) | keep 3 |
| 8 | The 140V's standard experts, one token: gate / up 2 rows x 4 row groups a sub-group, down 8 x 4 (`zero/gemm/strategies/expert.h`, was 1 x 1 and 4 x 1; sweeps of `ARC_MOE_GR_GU / RL_GU / GR_DN / RL_DN`) | bit for bit; `moe_gateup` 612-642 -> 532 ms, `moe_down` 356-378 -> 306 ms (128 tokens); generation, three interleaved rounds of 256 tokens: 25.5 / 25.8 / 25.9 -> **26.7 / 26.8 / 26.6 tok/s (+3.4 %)** | **yes** |
| 9 | `ARC_MOE_RG_KQ` (Q4_K experts on the per-tile prompt kernel) | no change at 4K: chunks from 1,152 tokens take decode + XMX GEMM, not that kernel; forcing the per-tile kernel for 4K chunks: `moe_gateup` 0.93 -> 2.18 s, slower | no |
| 10 | W8's one-pass down with per-32 activation scales (`ARC_W8_A32`, test) | no faster (`hc_norm` 395 -> 410 ms), KL prompt 0.0298 -> 0.0327 | no |
| 11 | **Bug fix:** with W8 the f32 mode's `f32_down` (true for exact rows) kept the normed f32 rows written although nothing read them (134 MB a call at 4K) | bit for bit; `hc_norm` 395 -> 139 ms; pp4096, two interleaved rounds: 650-659 -> **680-687 tok/s** | **yes** |
| 12 | MTP verify passes (4 rows): one slot a tile (`ARC_MOE_TM_SMALL=1`) instead of 4 | `moe_gateup` 984-1,008 -> 951-953 ms, `moe_down` 595-602 -> 547 ms per 256 tokens (two profiled rounds); wall time within noise | yes (140V, standard experts) |
| 13 | `hc_up1`'s shape build (`-DHC_SHAPE`) at 2-4 rows on Xe2-LPG (verification passes; was one row only, for the 32-byte-register kinds' spill) | MTP, two profiled rounds: `hc_up1` 681-683 -> 600-601 ms per 256 tokens, the same text; 7 rows spilled 384 bytes, so 2-4 only | **yes** (140V) |
| 14 | Settings sweep (`scratchpad\q4sw.ps1`): 12 generation GEMV settings, 16 prompt GEMM / MoE / DeltaNet settings, one value each with the defaults every 6 runs | the laptop drifted 5-9 % under the sustained load (the defaults: 4,815 / 5,228 / 4,897 ms of GPU time, pp4096 627 / 689 / 655 tok/s); nothing beat that; `ARC_MOE_TM=32` halved the prompt speed | no |
| 15 | `hc_up1` with two outputs a sub-group and all 8 rows' loads issued before the first reduction (`-DHC_UPRI`; VTune: SBID-bound) | bit for bit; four A B pairs, 128 tokens: `hc_up1` 556-561 -> 529-534 ms (-5 %) | **yes** (140V) |
| 16 | The 2-8-row GEMVs' rows by the GPU's thread count (`ARC_GEMV_WAVE`'s rule, discrete cards only before) | MTP, two A B B A rounds: 41.7 / 42.3 / 41.7 / 42.3 -> **42.8 / 44.2 / 44.0 / 44.2 tok/s (+4 %)**; the verification GEMVs `gemm_z` 270 -> 180 ms, `gemm_ssm_out` 278 -> 221, `gemm_qkv` 374 -> 333; the same 256 tokens | **yes** (140V, 2-8 rows) |
| 17 | serverz smoke test (`--fast --mtp`, one chat request twice) | healthy; the second request 200 tokens at 43.9 tok/s, 126 / 196 drafts accepted; the first 11.6 (kernels compiled after the rebuild); stopped cleanly | - |
| 18 | Prompt chunks' combines with 4 values a work-item (`hc_combine4`, `moe_combine4`; vector loads, the stream weight once) | bit for bit; two A B pairs: `hc_combine` 375-380 -> 223-225 ms, `moe_combine` 201-209 -> 125-126 ms (about -4 % of a 4K prompt's GPU time) | **yes** (all models' prompts) |
| 19 | The chunked DeltaNet on XMX for prompts (`ARC_GDN_CHUNK=3`, opt-in upstream) | `gdn_chunk_x` 845 ms against `gdn_recur`'s 376 (4K prompt): it spills 6.3-6.5 KB a thread on Lunar Lake (the driver's message) | no (next steps) |
| 20 | Q6_K matrices at 2-8 rows: 4 rows a sub-group (was 1; Qwen4's output head in MTP verification) | the head 439 / 453 -> 329 / 330 ms per 256 tokens (2 rows: 359 / 366; 8 no better); `--mtp` A B B A twice: 43.0-44.2 -> 42.9-47.0 tok/s (about +4 %); the same text | **yes** (140V) |
| 5 | W8's down projection: values and residual quantized by one kernel (`hc_norm_quant -DHC_NRES`, no f32 rows written) and both passes in one launch (`gemm_krep`, gemm.cl `-DKREP`) | bit for bit with 4; hc_norm 558 -> 442 ms, a 4K prompt's GPU time -4 % (6.67 -> 6.41 s); hc_down stays ~300 ms (two passes over 272 outputs are compute-bound) | **yes** |

## 5. Other engines looked at

The list of repositories: `docs/qwen4-other-engines.md`. What they gave:

- **b-line** (Qwen4 on a B70; `docs/b-line-comparison.md`): its ideas checked here:
  - XMX for the prompt's mixers: done (section 4, rows 3-6, 11), with GGUF's exact rows instead of b-line's int8 trunk.
  - DeltaNet rollback without snapshots: our MTP profile's rollback-related kernels are small
    (`conv_state_update` 22 ms a 256-token run): not worth it here.
  - Its single-token MoE kernel (K split over 8 work-items a 16-column tile, cache-bypassing loads, XMX at repeat 1):
    not tried; our expert kernels now run at ~70-80 GB/s after the row-group sweep (row 8).
- **ArcAngel, Lunar Lake branch** (Inkling 2 Mini on the same iGPU, Linux): dense Q8_0 kernels at 100-106 GB/s there
  as here; its expert kernels were instruction-bound on Xe2 (unitrace: DP4a ~3 % of the instructions; moves, 64-bit
  address arithmetic and index building the rest), helped by 4 rows a sub-group with gate / up on half the lanes each
  and by lossless "planar" repacking of K-quants. Our row-group sweep found the same direction (2 x 4 rows for gate /
  up). Planar repacking of IQ4_XS / Q4_K: not tried (next steps).
- **Basalt** (Flash Next on Blackwell, CUDA) and **Strata** (Flash Next on ROCm with experts off the GPU, DFlash 2):
  cloned for the architecture's kernels; not read in depth tonight.
- **Arcaine** (SYCL + oneDNN): early; nothing to take yet.

## 6. Hardware counters and disassembly

- **VTune without admin rights works** (`gpu-hotspots`, the user's account, 2026.6): per-kernel counters and stall
  sampling. Script: `scratchpad\q4vt.ps1` (wraps runz in gpu_guard).
- **Its characterization mode smears short kernels:** every ~50 µs generation kernel showed the same 21 % active /
  52 % stalled; only the long prompt kernels were distinct. Use stall sampling (`gpu-profiling-mode=source-analysis
  source-analysis=stall-sampling computing-tasks-of-interest=NAME`) or micro-benchmarks for them.
- **`hc_up1` (one token, 1,960 calls):** SBID 41.5 % of the stall samples (waiting for loads), active 32.7 %,
  synchronization 8.4 % (its two barriers), send 6.7 %, instruction fetch 3.5 %: latency-bound. More loads in flight
  per thread would help; two outputs a sub-group (`ARC_OURS_HC_UPR`) did not on Qwen4. `-g` (`ARC_CL_EXTRA`) did not
  give VTune source lines.
- **The load's 11,300 copies** (19.9 GB host to device) seen by VTune are the expert cache filling, not per-token work.
- **Spills (the driver's own messages):** `hc_up1` at 7 rows spills 384 bytes a thread (so its shape build is kept to
  2-4 rows); the prompt GEMM's `-DKREP=1` form at QTYPE 100 spills 1,280; the older gemm forms' spills (576-4,224
  bytes) are unchanged from before tonight.
- ocloc (the offline compiler, `C:\Program Files (x86)\Intel\oneAPI\2026.2\bin\ocloc.exe`) was not needed tonight:
  the driver's spill messages covered the forms built.

## 7. Not worth doing (measured)

- gyro-s3's mixer / GEMV forms on Qwen4 (row 1); `ARC_MOE_RG_KQ` and the per-tile prompt expert kernel at 4K (row 9);
  per-32 activation scales for W8's down (row 10); 4 or 5 MTP drafts (row 7).
- `ARC_OURS_HC_REQ8` for Qwen4: the fastest prompts (pp4096 ~690-740) but decode KL 0.025 -> 0.035; the exact-row path
  now reaches ~680-695 with decode unchanged.
- Host-side work: 812 launches and 1.6 host waits a token, ~4 ms of host time that overlaps the GPU
  (`ARC_LAUNCH_STATS=1`); the GPU idles ~0.5 ms a token after waits. Not the limit.

## 8. Open questions and next steps

- **Generation's mixers** (`hc_up1` + `hc_down1`, ~7.8 ms a token, 50-60 GB/s): latency-bound (section 6). Ideas: more
  outputs a sub-group with every load issued before the reductions; fusing `hc_down1` and `hc_up1` needs a grid-wide
  barrier (a GPU-hang risk on a deadlock).
- **The ~20 small kernels** (~4-5 ms a token): fusions, e.g. the routing kernels, the DeltaNet conv / norm epilogues.
- **Prompt's `decode_w8`** (0.73 s a 4K chunk: every expert decoded to W8 for the XMX GEMM): an XMX expert GEMM reading
  IQ4_XS / Q4_K directly; the per-tile DP4a kernel was slower (row 9).
- **Prompt's `hc_up` GEMM** (~350 ms a 4K prompt, ~4.4 ms a call for 34 GMAC): it writes `hc_gate_` (134 MB a call),
  which `hc_gate_mean_quant` reads back; the gate-and-mean in the GEMM's epilogue would save both. (`hc_combine` and
  `moe_combine` were vectorized, item 18; `hc_gate_mean_quant` already runs at ~92 GB/s.)
- **The chunked DeltaNet on XMX** (`gdn_chunk_x`): its 6.3 KB a thread of spills on Lunar Lake make it 2.2x slower than
  `gdn_recur` (376 ms a 4K prompt); without them it could take most of that.
- **DFlash2** (RadixArk's Qwen4 drafter): for chat-like text, where MTP accepts less; needs the causal block mask and
  the feature tap (`docs/b-line-comparison.md` task 1). Not started: MTP already accepts 83 % on code.
- **Memory:** the run shows "RAM free 0.03-2 GiB" while loaded (21.5 GiB of GPU buffers): fine overnight, tight with
  Visual Studio open; `ARC_XCACHE_GB` caps the expert cache.

## 9. The working tree's changes

Uncommitted after 70c6c5dd, in gyro-s4's worktree (`.claude/worktrees/youthful-ritchie-281e9c`), built into
`bin\runz.exe` and `bin\serverz.exe`. Each has an `ARC_*` switch to turn it off:

| File | Change | Switch |
|---|---|---|
| `zero/engine_flashnext.h` | `hc_up1`: 2 outputs a sub-group at 2-4 rows on Xe2-LPG (`upr_rt`); the file's Q6_K rows at one token (`-DHC_Q6R`) | `ARC_OURS_HC_UPR`, `ARC_HC_Q6R=0` |
| `zero/kernels/ops_flashnext.cl` | `q6ksb_dot_v`, `hc_up1 -DHC_Q6R` | - |
| `zero/engine_moe.h`, `zero/engine_alloc.h`, `zero/engine_sessions.h` | 2-8 rows on the stacked router + shared gate / up rows (`rgu_out_` holds 16 rows); `moe_route` reads the logits the block chose | `ARC_RGU_RT=0` |
| `zero/kernels/ops.cl` | `swiglu_quant`: `fused` > 1 is the gate / up rows' stride | - |
| `CHANGELOG.md`, `docs/before-after.md`, this report | the 2026-12-09 entries, section 3c | - |

Scratch (not in the repository): the run scripts (`q4run.ps1`, `prof.ps1`, `mtph.ps1`), the logs (`q4\runs`), the f32
references (`q4\ref_code400.bin`, `q4\ref_prose400.bin`), the saved binaries of each step (`q4\bin_*`), all under
`%TEMP%\claude\f248096db5b6a05d\40613b44-7082-4e0a-b10e-48671f00dd63\scratchpad`.
