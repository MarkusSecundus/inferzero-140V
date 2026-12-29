# Gyro-S as fast as possible on the Arc 140V: analysis and plan (2026-11-20)

## Status 2026-11-25 (morning)

Code prompt + 128 tokens, plugged in, driver 9175, interleaved with every switch of the night off (the laptop slows
10-15 % under sustained load, and each round's first run is the fastest): plain **15.1-15.2 tok/s**, MTP **24.8-25.3
tok/s** (both level with the evening), a 2048-token prompt **~330 tok/s** (~287 with the night's switches off), a
4096-token prompt **~333 tok/s** (~299). All bit-identical (logits `19FA13FC...`). The night's prompt work, all in the
kernels around the experts and the mixers (CHANGELOG): `hc_up`'s two int8 passes in one GEMM launch (-38 %);
`hc_norm_quant` with vector loads (-31 %) and then without writing the normed streams (-63 % more); `decode_w8`'s Q5_K
requantization with 256 registers (-40 %); `moe_rg`'s activation rows by a per-tile offset instead of an emulated
64-bit multiply per token and chunk (`moe_gateup` -5 to -17 %, `moe_down` -9 to -22 %); `tq_rot_quant` / `moe_quant`
with vector loads. The XMX speed check's occasional DP4a verdict (which made a run's prompt ~15 % slower and its text
different: the "two MTP texts") is fixed by timing again and keeping an XMX win per GPU and driver.

**The "GPU lost" with `ARC_MOE_RG_XMX=1` + the persistent state-table launch, retried with the user watching:** the
XMX first-use check copied and read back the whole output buffer (419 MB of down rows, sized for 4,096-token chunks)
on an iGPU with ~0.1 GiB of RAM free; the grid form too ended "out of memory" at the TQK7 check. With the check at the
pass's rows and compared in 16 MB pieces, both XMX forms ran clean and bit-identical (`ARC_TQ_ST_XMX=1` allows the
pair). But XMX does not pay here: at 2048 tokens gate / up are level with DP4a and the down rows 37 % slower. The
trellis decoding (state extraction and table lookups), not the multiply-adds, limits `moe_rg`; decoding fewer times
per weight is what would help, and the earlier tries at that (shared decoded chunks, local-memory slabs) lost.

**What limits `moe_rg` now (probes, `ARC_RG_PROBE`, 2026-11-25 morning; 2048-token prompt):** with the decoding
almost free (a row's first superblock decoded once and reused, every superblock still loaded) `moe_gateup` is only
4-6 % faster; without those loads as well, 35 % faster (2,040 / 1,976 -> 1,276 / 1,282 ms), and the XMX form then
another 6-12 % (1,205 / 1,123). `moe_down` changes little either way. So the gate / up rows' loads are the limit: a
lane reads its own row's trellis stream words, rows ~2 KB apart, 16 cache lines a load instruction. Decoding each
weight fewer times (the earlier tries) cannot pay much, nor can XMX alone. **Done the same morning:** the gate / up
rows through transposed 2D block loads (`-DRG_2D`, on by default here), the surface's rows pairs of expert rows (a
520-byte row is no multiple of 16 bytes) and a sub-group on the even or odd rows of 32: `moe_gateup` -24 to -32 %,
bit-identical; 2048 / 4096-token prompts ~+5-15 % by the thermal state. XMX on top of it: bit-identical, 3 % slower.
What is left in `moe_rg`: the down rows (their pair layout, 3 superblocks a row: not load-bound, limit unknown) and
the gate / up loop's ~1,900 instructions a superblock step, of them 1,024 DP4a.

**Generation's expert kernels (probes, the same morning, 128 tokens `--prof-gen`):** `moe_gateup_q` is 46 % faster when
its loads hit L1, 35 % without table lookups, 38 % without decoding; `moe_down_q` 6 % / 21 % / 27 %. Gate / up streams
its weights at ~44 GB/s: it waits on loads, with too few in flight (smaller work-groups are slower) and L1 squeezed to
~64 KiB by the 128 KiB state table (prefetching into L1 gained nothing). The old 4 KiB codebook for gate / up only
(`ARC_TQ_ST_GU=0`): 30 % slower, so the table stays. Left, not measured: one wide load a row step shared by shuffles
(tried before in another form: 1.5-8 % slower).

**Generation, small pieces (the same morning, all bit-identical):** single-token GEMVs at 2 rows a sub-group, the
experts' input rotation and the routing in one launch, the mixer block's `hc_combine` in its output GEMV. Together,
interleaved against all three off: plain 15.18 / 15.45 -> 15.41 / 15.62 tok/s (+1-1.5 %); MTP level (its verification
passes take other kernels). Measured and not worth it: `ple_key` (a 21.5 MB Q6_K GEMV already at ~89 GB/s), `qsa_ix`
(at bandwidth), `attn_prep` (a short dependent chain a head; a RoPE table would trim little).

**Future work (the user, 2026-11-25): GPU clock and energy.** The user runs the laptop in the Balanced power mode and
wants it power-efficient, so measure in Balanced (not Best performance) and prefer changes that do less work. Idea to
try later: generation is mostly memory-bound, so a lower GPU clock during it might cost no speed and save energy.
There is no per-kernel hint (the firmware sets the clocks over milliseconds; kernels last 10-100 us), only phase-level
levers in Level Zero Sysman: the performance factor (`zesPerformanceFactorSetConfig`, 0 = memory-bound) and the
frequency range (`zesFrequencySetRange`); both device-wide (other programs too), support on the 140V's Windows driver
unknown, possibly admin-only, so only with the user's OK and restored afterwards. Bandwidth itself cannot rise (LPDDR5X
at a fixed speed; too low a clock slows the GPU's L3 / fabric). First step, read-only: an option in runz logging the
GPU's actual clock, throttle reasons and energy counter (`zesFrequencyGetState`, as `bench\gpu_bench.cpp` does;
`zesPowerGetEnergyCounter`) for joules per token, generation against prompts.

**Tried and dropped tonight:** the shared expert behind the routing read (an event-based read so the GPU works while
the host takes in the routes: no gain inside the noise), coalesced local-memory staging for `decode_w8_sb` (slower),
`gdn_recur`'s opt-in forms (L1 prefetch level, the fused sweep and operand prefetch 40 % slower).

### Status 2026-11-25 (evening, kept for the history)

Code prompt + 128 tokens: plain ~14.0-14.6 tok/s (12.3-12.7 on 2026-11-24), MTP ~22-24 tok/s (18-19), a 2048-token
prompt ~290-300 tok/s (~250), a 4096-token prompt ~285 tok/s (~210) after `moe_rg`'s persistent state-table form. All of
it bit-identical (logits `19FA13FC...`). What did it, in CHANGELOG order: the
trellis state table; the shared expert's gate / up in one launch; the down rows' one-load decode; verification passes
split into cached / missed experts; W8 copies just in time when the experts cannot all be cached (cache 15.98 -> 18.96
GiB); the n-gram rows prefetched; one-slot verification tiles; `hc_down1` / `hc_up1` / `hc_norm_quant` with fewer,
fuller work-groups.

Where a token's time goes now (plain, ~68 ms): GPU kernels ~60 ms (DeltaNet projections 11, experts 12, mixers 12,
head 5.6, other dense 9, small kernels ~6), the host's expert reads ~8 ms (96.7 % hits). MTP (~45 ms a token):
verification ~135 ms a pass of 4 rows, drafting ~8 ms a draft (6 of them the 248K-row head), the host's expert reads
~20 % of the wall time (cache 16.97 GiB: the MTP head takes 1.4 GiB of it).

**GPU lost once (2026-11-25 01:00):** `ARC_MOE_RG_XMX=1` with `moe_rg`'s new persistent launch: device lost in `moe_rg`
right after its TQK6 first-use check passed. The failsafe stopped all GPU work (marker); the XMX form now keeps the grid
launch. Not investigated (needs a restart first). Next steps after a restart: why XMX + the persistent form faulted
(the TQK7 down rows' pairs?), then XMX for `moe_rg` again, which may pay now that its decoding is cheaper.

**Found 2026-11-25:** the "MTP gives one of two texts" puzzle (99 or 98 drafts) was the start-time XMX speed check:
7 of ~600 runs found both kernels slow for the whole check and chose DP4a, whose prompt GEMMs give other logits
(`48ED5CC8...`; the code prompt's text departs at token 86, plain and MTP alike) and a ~15 % slower 2048 prompt
(248-269 against 305-308 tok/s). The check now times a DP4a verdict again up to 3 times, and an XMX win is stored
per GPU and driver, so later starts do not time it (one run lost the check even after 4 timings: the slow state
lasts seconds, likely the previous run's exit). Also 2026-11-25: `hc_up`'s two int8 passes in one GEMM launch, the
prompt's `hc_up` -38 %, GPU total -4 %, bit-identical. `--chunk 2048` gives the cache 0.9-1.1 GiB more and
generation +1-2 %, prompts the same (the 4096 default is a recorded choice). Not worth doing (measured): predicting the
next layer's experts, a Q4_0 copy of the head for drafts, `ARC_BATCH`, splitting lone expert reads.

The goal: the fastest generation and prompts for Qwen3.8 Flash Next Gyro-S on one GPU, the Arc 140V (Lunar Lake),
32 GB RAM, Windows. No other GPU matters for this plan. Everything here was measured on that laptop with gyro-s2
(main 68e36ae + Gyro + the `ARC_XSPLIT` fix) unless it says "estimate" or names another source.

## 1. Where it stands

| | Measured |
|---|---|
| Generation, plain, a code prompt + 128 tokens, the automatic expert cache (16.7 GiB, 98 % hits) | 13.5 tok/s (74 ms a token) |
| Generation with MTP (the repository's draft head), 64 tokens | 21-24 tok/s (97.9 % of drafts accepted) |
| Prompt, 2048 tokens (`--bench-pp 2048`) | 200-245 tok/s (run to run) |
| Prompt, 4096 tokens | 186-195 tok/s |
| KL against f32 (prompt / generation) | 0.0121 / 0.0112 (363 tokens), 0.0072 / 0.0076 (3,584 tokens) |

**The expert cache's size** (code prompt + 128 tokens, each run from the same cache order, 2 rounds):

| Cache | Hits | Generation | Prompt 2048 | RAM left to Windows |
|---|---|---|---|---|
| 10 GiB | 85.4 % | 10.7-10.8 tok/s | 198-242 | 4.5-5.9 GiB |
| 12 GiB | 89.3 % | 11.5-11.8 | 214-237 | 2.4-3.1 GiB |
| 14 GiB | 92.1 % | 12.3-12.6 | 206-231 | 0.2-1.4 GiB |
| automatic, 16.7 GiB | 98.0 % | 13.5-13.7 | 192-236 | 0.5 GiB |

The engine's automatic size is the right one: every point of hit rate is worth about 0.2 tok/s, and the low free RAM
did not slow anything measurably. Prompts do not depend on the cache size within the noise.

## 2. The 140V's limits

Sources: Intel's oneAPI GPU Optimization Guide 2025.2, Intel's OpenCL extension specifications, Chips and Cheese,
and an Intel Labs paper measured on this GPU (Georganas et al., arXiv 2508.06753).

| | |
|---|---|
| Compute units | 8 Xe2-cores x 8 vector engines (XVE), SIMD16 native; sub-groups of 16 or 32 only; 512 hardware threads |
| Registers | 128 x 64 B a thread; 256 in large-GRF mode at half the threads (`-cl-intel-256-GRF-per-thread`, or per kernel `-cl-intel-large-grf-kernel <name>`) |
| SLM / L1 | 192 KB a Xe-core, of which up to 128 KB SLM (also the per-work-group maximum); SLM has 16 banks of 4 bytes |
| Caches | L2 8 MB, plus an 8 MB memory-side cache; DRAM latency over 400 ns (Chips and Cheese) |
| XMX (DPAS) | 4,096 int8 operations a clock a Xe-core: ~64 TOPS int8, ~32 TFLOPS fp16 at 1.95 GHz. Intel measured 53 TOPS int8 GEMM on the 140V. In OpenCL: `intel_sub_group_i8_i8_matrix_mad_k32`, `_k64` for int4 |
| DP4a / fp32 | ~16 TOPS / ~4 TFLOPS |
| Memory | LPDDR5X-8533, 128 bits: 136.5 GB/s theoretical; 93-103 GB/s measured by runz, 97 GB/s by Intel's paper |
| Launches | about 2 µs each (Intel's paper); a small GEMV is capped near 53 GB/s by it |
| Power | laptops drop from ~37 W to ~28 W after ~20 s (Notebookcheck): the run-to-run spread of the prompt numbers above |

**Bandwidth sets generation's floor:** 4,078 MB are read per token (3.56 GB dense, 0.5 GB of experts), so at
~95 GB/s a token cannot take less than ~43 ms (23 tok/s) without reading fewer bytes.

**XMX sets the prompt's ceiling far away:** a 4K prompt's experts are ~9.7 T multiply-adds a chunk; at ~25 T a
second (the measured 53 TOPS) that is under half a second. Today they take 12.7 s, so the prompt runs at about 2-3 %
of the XMX units' measured peak.

## 3. Where the time goes

### Generation (64 tokens after a code prompt, 91.5 % hits, `--prof-gen`; per token)

| Kernels | GPU ms | Bytes a token | GB/s | At ~95 GB/s |
|---|---:|---:|---:|---:|
| DeltaNet projections `gemm_qkvz` (Q5_K) | 11.7 | 1,038 MB | 89 | 10.9 |
| **Routed experts** `moe_gateup` + `moe_down` (trellis) | **18.4** | 504 MB | **27** | 5.3 |
| **Hyper-connection mixers** `hc_up1` + `hc_down1` (Q8_0) | **15.4** | 886 MB (200 of them zero padding) | **53-61** | 7.2 without the padding |
| Output head `lm_head` (Q6_K, 248K x 2560) | 6.0 | 522 MB | 88 | 5.5 |
| `gemm_ssm_out`, `gemm_q`, `gemm_o`, `gemm_k` / `_v` | 9.9 | 800 MB | 80-87 | 8.4 |
| Shared expert (3 small matrices a layer) | 4.4 | 192 MB | **44** | 2.0 |
| Router (BF16) | 1.2 | 126 MB | 103 | 1.3 |
| DeltaNet recurrence `gdn_recur` | 3.0 | ~226 MB of state | ~75 | 2.4 |
| 22 small kernels (quantize, route, combine, norms, attention, PLE) | 6.2 | small | - | - |
| **Total** | **75.7** | 4,078 MB | 54 | ~43 + small kernels |

- **1,235 kernel launches a token.** At ~2 µs each that is ~2.5 ms of launch cost alone, plus idle gaps between
  dependent kernels; the step's wall time (71-80 ms median without profiling) is close to the GPU time, so the host
  is not the main limit today, but it will be once the kernels get faster.
- **The dense matrices are fine** (80-89 GB/s). The losses are concentrated in four places: the experts (13 ms over
  their byte cost), the mixers (8 ms), the small kernels and launches (~6 ms), the shared expert (2 ms).
- **The experts are limited by their decoding, not bytes.** A token decodes 2.36 G trellis weights: one 15-bit
  state per 4 weights, a 32-bit multiply (emulated on this GPU) to hash it, two lookups in the 2,048-point codebook
  staged in SLM, then DP4a. Measured (step 0 below): the lookups are about a third of the kernels' time; with no
  lookups at all they would still take 10.9 ms a token (46 GB/s), so the decode arithmetic and the access pattern are
  the larger part.

### Prompt (4,096 tokens, `--prof`, 21.0 s of GPU time, wall time the same)

| Kernels | GPU s | Share |
|---|---:|---:|
| **Routed experts** `moe_gateup` + `moe_down` | **12.7** | 60 % |
| **Hyper-connection** `hc_up`, `hc_norm`, `hc_combine`, `hc_mix`, `hc_down` | **3.5** | 17 % |
| DeltaNet `gdn_recur` + `gdn_conv`, attention | 1.5 | 7 % |
| Dense GEMMs (qkv, z, ssm_out, q, o, shared expert) | 1.9 | 9 % |
| Everything else (combine, quantize, decode_w8, norms) | 1.4 | 7 % |

- **The experts re-decode every weight once per 16-token tile.** An expert gets ~40 tokens of a 2048 chunk
  (2048 x 10 / 512), ~80 of a 4K one, so each weight is decoded 3-5 times, each time through the same SLM lookups.
- **The hyper-connection kernels are memory-bound elementwise passes** over a 4 x 2,560-float residual a token
  (40 KB a token, 168 MB a 4K chunk), read and written several times a layer.

## 4. What others do (the research, short)

- **XeStrata** (a SYCL port of Strata, measured on an Arc Pro B70; no 140V or Gyro-S numbers; needs every expert in
  RAM, so it would not run Gyro-S on this laptop):
  - **The trellis codebook in global (constant) memory, not SLM.** Its SLM version was no faster on the B70 and
    17-19 % slower on an RX 9060 XT. On the 140V it is the other way round: SLM 2x faster (step 0). It also uses the int8 codebook (one gather gives 4 int8 weights, then DP4a), as
    inferzero does.
  - **Decode GEMV:** sub-group 32, 16 lanes a row for gate / up, 4 lanes a row for the trellis down rows; a decoded
    block serves up to 4 tokens (MTP verification).
  - **Prompt:** one fused kernel decodes an expert's trellis weights once (to fp16 in SLM) and runs joint-matrix
    fp16 8x16x16 over up to 256 tokens. A fixed 256-row tile wastes XMX work on small experts; Strata's ESIMD expert
    kernel (`engine/sycl/src/prefill/esimd_moe.dp.cpp`) instead decodes the weights in registers only and picks its
    token tile (16-64 rows) from the group's mean row count.
  - **Router lookahead** (a CPU thread runs the next layer's router early and reads its missing experts): +19 %
    generation on an RX 9060 XT reading experts from disk. inferzero's try on the 125H gained nothing there.
  - 48 command graphs (one a layer) for decode.
- **Intel:** int8 GEMM at 53 TOPS on the 140V with weights pre-packed in VNNI layout, 2D block loads and
  `read_transform` (the paper above); OpenVINO's int4 GEMV (sub-group 16, 16-byte block reads, K split over 16
  threads), dynamic int8 activations by default on Lunar Lake; vLLM's B60 MoE kernel: one persistent launch with
  work claimed from an atomic counter (fixed striding lost up to 15 %), pre-packed 4-bit weights (+30 % loads).
- **Other engines on the 140V** (llama.cpp SYCL / Vulkan, OpenVINO GenAI, Ollama): the best MoE number found is
  OpenVINO with Qwen3-30B-A3B INT4 at 25.3 tok/s (overflow in host RAM). Users report MoE models at ~50-60 % of
  bandwidth there, as here. No other engine streams experts from an SSD on an Intel GPU.
- **SSD streaming elsewhere** (Macs, NVIDIA): cross-layer expert prediction and prefetch (Fate, ProMoE: 1.3x-4x over
  on-demand loading where loads are serialized); learned cache policies +7 % tok/s. Cutting top-k or retrained
  routing change the model: not for inferzero (the KL rule).

## 5. The plan, in order

Each step keeps the KL rule (0.015) and gets a `docs/before-after.md` row. The gains are estimates from section 3
unless marked measured.

### Step 0 results (2026-11-20)

- **The codebook's place** (a temporary `ARC_TQ_LUT` build switch in `moe_gateup_q` / `moe_down_q`; logits bit for
  bit the same, `705595...`, in all three; expert kernels' GPU time for 64 generated tokens, 100 % hits):

  | Codebook in | Expert kernels | Generation | Prompt 2048 |
  |---|---|---|---|
  | SLM (today) | 1,013 ms | 14.0 tok/s | 218-255 |
  | a program-scope `__global` table (L1) | 2,009 ms | 11.6-11.8 | 209-222 |
  | a program-scope `__constant` table | 1,988 ms | 7.8-9.7 | 199-235 |

  SLM is the fastest on the 140V, unlike XeStrata's finding on a B70: the codebook stays in SLM.
- **What the lookups cost** (speed-only variants with wrong weights, 2 rounds, the same to within 1 %): today's two
  lookups a step 1,006-1,012 ms; one lookup a step 856-864 ms (-15 %); no lookups 698-702 ms (-31 %). So a state
  table (one lookup a step, which also removes the hash's multiply) gains at least 15 % of the expert kernels and at
  most ~31 % plus the multiply, before its 128 KiB of SLM costs occupancy. The other two thirds are the decode
  arithmetic and the loads: step 1 needs the kernels' instructions counted (ocloc) and the lane mapping changed, not
  only fewer lookups.
- **Switches: none helps; the 140V's defaults stay.**
  - Generation, by GPU time (64 tokens, 2 rounds): the default 4,408 / 4,429 ms; `ARC_MOE_GR_GU=2` 4,431 / 4,435;
    `ARC_GEMV_PF=1` 4,452 / 4,429; `ARC_GEMV_DB=1` 4,483 / 4,417; `ARC_GEMV_WAVE=1` 4,434 / 4,604. By tok/s,
    `ARC_MOE_GRF=128` and `ARC_MOE_GR_DN=2` / `8` were within the noise or slower.
  - `ARC_GDN_L1PF=2`: logits bit for bit the same; prompts +8 % in one sweep, -2 to -6 % in the next (best of 3:
    231.5 / 241.1 -> 254.8 / 252.8, then 231.8 / 220.0 -> 226.9 / 213.2). Noise: `gdn_recur` is ~4 % of a prompt.
  - `ARC_GEMV_MT_GRF=256`: MTP 21.8-22.0 -> 21.0-21.5 tok/s, so 128 stays.
  - Prompt speed varies ±10 % from run to run on this laptop (power limits), so prompt changes need GPU times or
    several rounds.
- **The experiment code is removed;** the committed build's logits are `705595...` again.

### Step 0: cheap measurements (hours)

1. ✅ **The codebook from global / constant memory instead of SLM** in the generation expert kernels: a program-scope
   `__constant` table of the 2,048 int8 points (4 KB), or the `tabs` buffer read through L1. Bit for bit the same
   arithmetic. It answers whether SLM gathers are the limit (section 3); XeStrata found SLM no faster or slower.
2. ✅ **The Lunar Lake switches nobody measured on a 140V** (the defaults came from users' B390 numbers):
   `ARC_GEMV_PF`, `ARC_GEMV_DB`, `ARC_GDN_L1PF`, `ARC_MOE_GRF`, `ARC_GEMM_XW_2D`, sub-group 32 for the expert decode.
   `bench/decode_try.ps1` style, 2 rounds alternating.
3. **Rebase onto main** for its Flash Next prompt chunk of 4,096 on 15 GiB+ (+9 % on a B70) and the expert-cache
   fill fixes (5c282e3), before the kernel work below changes the same files.

### Step 1: the generation expert kernels (est. 18 ms -> 7-9 ms a token: 13.5 -> ~16 tok/s)

**Done 2026-11-24: the state table** (`-DTQ_ST`, CHANGELOG): one 128 KiB lookup a step, persistent work-groups of
1,024 (one per Xe-core). Plain generation `moe_gateup` -23 %, `moe_down` -19 %; verification tiles -32 % / -15 %;
bit-identical. The expert kernels now take ~12.7 ms a token (`--prof-gen`) for ~500 MB: ~40 GB/s.
VTune then (2026-11-24): active 44 %, stalled 45 % (send queue 34 %, SBID 37 %, dependencies 31 %), occupancy 89 %.
Speed-only probes: no table lookups -26 %, one stream load instead of three -10 %. **Done:** the down rows with one
load a lane (`vblock_sg`, -6 %); the same for gate / up was slower (CHANGELOG). The per-launch table staging (1 MB from
L3 for 8 work-groups) costs more when a layer's experts split into cached and missed launches.

**Found 2026-11-24: the host's expert loads are now ~15 % of generation.** runz's `host, one-token steps: ... ensure
1441 ms (0.233 ms a wait)` over a 9.8 s run of 128 tokens at 94.8 % hits: ~25 misses a token, each ~1 MB read alone
(a layer has ~0.5 misses, so the 16-deep reads run one at a time), ~0.45 ms each, while the cached experts' kernels
give the GPU only ~0.25 ms to overlap. Generation has no prefetch (only prompt chunks of 128+ tokens do).
**Tried:** step 5's cross-layer prediction for single tokens (the next layer's router on this layer's input, top 10 /
16, the predicted misses read on the cache's thread): 10-15 % precision, slower (CHANGELOG). A lone record read in 4
pieces: no gain in generation. **Done:** MTP verification passes split into cached / missed experts as single tokens
were: MTP +10 %. What is left: the hit rate itself (each point ~2 ms a token), and plain runs keep the prompt weights'
W8 copies resident (1 GiB, the cache 15.98 instead of 16.97 GiB) where MTP runs do not.

- **Cheaper decoding a weight.** The lookups are a third of the time (step 0), the rest is arithmetic and loads:
  - **count the instructions** of `moe_gateup_q` / `moe_down_q -DQT=145/146 -DTM=1` with ocloc: the state
    extraction, the emulated 32-bit multiply (the state has 15 bits, so two 16-bit multiplies suffice), the DP4a
    and the stream / scale loads per 4 weights;
  - **a state table:** entry s = the 4 int8 weights of state s: one lookup a step and no multiply. 32,768 entries of
    4 bytes = 128 KiB, exactly the SLM maximum a work-group, so one work-group a Xe-core: it pays only if the
    lookups and the multiply, not occupancy, are the limit (gyro-plan P3). Step 0 bounds its gain at 15-31 %+;
  - **lanes a row:** XeStrata's 4 lanes a row for the down rows (K = 640) and 16 for gate / up, against inferzero's
    32-value part per lane, which makes 4 lanes read the same block's scale and overlapping stream words;
  - the codebook stays in SLM (step 0: global / constant memory 2x slower).
- **Gate + up + down and the shared expert in one persistent launch** (Intel's vLLM pattern), which also removes the
  shared expert's 44 GB/s launches (2 ms).
- The plan's P3 (`moe_gateup_tq1` / `moe_down_tq1`) is this step.

### Step 2: the prompt expert kernel (est. 12.7 s -> 2.5-3.5 s a 4K prompt: ~190 -> ~350-400 tok/s)

**Done so far (2026-11-21):** gate / up go through `moe_rg` (its DP4a form; the XMX one is opt-in) as the down projection did (2048 prompt
246-261 -> 289-290 tok/s, gate / up 3.76 -> 2.31 s; KL 0.0132 / 0.0078, CHANGELOG). Bigger per-tile token tiles
(`ARC_MOE_TM` 32 / 64) lost: the per-tile gate / up is bound by its DP4a, not its decoding (halving the decodes gained
5-17 %), and other tiles than 16 take the down projection off `moe_rg`. What is left is `moe_rg`'s own decoding per
16-token tile (now ~3.5 s of a 2048 prompt for all three projections). **Tried 2026-11-23:** runs of 2 / 4 tiles of
one expert sharing each decoded chunk in `moe_rg` were bit-identical but 15-40 % slower (2048: 3.2-3.4 -> 3.8-4.0 s,
4096: 6.8-7.1 -> 8.9-9.8 s). **Why (ocloc, 2026-11-23):** removing the decoding entirely makes `moe_rg` ~55 %
faster, so decoding does matter; but the shared form's tile loop (4 x 1,024 DP4a a superblock step) was too large
for the compiler to unroll, so the per-tile sums were picked with select chains (458 `sel`, 411 `cmp`, 363 jumps
against 23) and first even placed in private memory (1,024 bytes a work-item, fixed with a constant trip count: then
level with today's kernel, not faster). Decoding once per expert needs another shape: the expert's decoded 16-row slab
in SLM (16 x 2,560 int8 = 40 KB), read by every tile, as XeStrata does. Also found: today's `moe_rg` computes every
activation row's address with an emulated 32 x 32-bit multiply (token x K) in the inner loop; one offset a tile would
remove ~130 instructions a superblock step. A 4K prompt now runs at ~300 tok/s.
MTP: 3 drafts a step stay best (5 / 7 lost on code and prose); chunks of 4,096 were no faster than 2,048.
**Tried 2026-11-24: decoding once per pass into SLM** (`moe_rg_sl`: a work-group of 2 / 4 / 8 sub-groups an
expert's 16-row slab, K in chunks of as many superblocks, each sub-group decoding one into local memory, then each
running a tile over the chunk): bit-identical, no spill, but slower in every form. The expert kernels' best of 3
rounds: 2048 prompt `moe_rg` 3,524 ms, 2 / 4 / 8 sub-groups 4,995 / 3,982 / 6,076; 4096 prompt 6,324 against
8,281 / 7,689 / 9,260. The local-memory round trip and the two barriers a chunk cost more than decoding 3-5 times;
the "55 % without decoding" variant also skipped the weights' reads, so it overstated what the decoding alone costs.
Removed. Prompts stay on `moe_rg` (DP4a).
`moe_rg`'s XMX form for the trellis types (`ARC_MOE_RG_XMX=1`, now allowed for them): bit-identical, no faster on
the 140V (CHANGELOG 2026-11-21). **Driver 32.0.101.9175** (2026-11-23): before the rebase onto main of 2026-11-24 the
automatic expert cache overflowed the GPU share by ~30 MB (1 GiB allocated after the sizing); after it, 256 MiB come
after the sizing and the automatic size works again (runz plain / MTP, serverz). All measurements before
2026-11-23 21:20 ran on driver 9033.

- **Decode each weight once per expert, into the DPAS operand, and run int8 DPAS over all its tokens** (gyro-plan
  P2, `moe_rg_tq`). From the research:
  - decode in registers, not SLM (Strata's ESIMD kernel), reused over the token tiles held in registers;
  - the token tile sized to the expert's rows (16 / 32 / 64), not a fixed 256 (XeStrata's waste on small experts);
  - int8 DPAS with the int8 codebook: twice the fp16 rate, and the same integer sums as today's DP4a path, so the
    first-use DPAS-vs-DP4a check still applies and the result can be bit for bit;
  - large GRF for this kernel only (`-cl-intel-large-grf-kernel`);
  - tokens gathered by expert (already), a persistent launch claiming expert groups from an atomic counter.
- **Bigger chunks** (step 0.3) then lower the decode cost a token further, as every expert sees more tokens.

### Step 3: the hyper-connection mixers (est. generation -7 ms, prompt -1.5 to -2 s)

- **Generation:** correction: `hc_up1`'s zero padding (K 320 -> 512) is not read (its loads past K are predicated
  off), so it moves ~346 MB a token at ~40 GB/s and `hc_down1` ~351 MB at ~53 GB/s: both latency-bound (a row per
  sub-group, its reduction and scalar loads one after another). **Done (2026-11-21):** `hc_up1` with every stream's
  rows read before the first reduction, 6-8 % faster, bit-identical; the same for `hc_down1` was 3 % slower.
  **Tried 2026-11-24:** `hc_up1`'s input computed once by a kernel of its own instead of in each work-group's
  prologue: bit-identical, 2-3 % slower (the prologue's L2 reads overlapped the weight reads; one launch more).
  **Done 2026-11-24:** `hc_up1`'s rows packed (CHANGELOG): -16 %, bit-identical. **Tried:** `hc_down1` with 20 / 40 K
  slices instead of 8 (more work-groups for its last wave, VTune 26 % idle): 403-406 -> 481-486 / 617-619 ms, slower:
  each work-group's prologue recomputes its stream's norm, so more work-groups cost more than the fuller last wave.
  **Tried 2026-11-24:** both kernels loading their weight rows into registers before the prologue: bit-identical,
  `hc_down1` 5 % slower, `hc_up1` the same, plain generation slower. So the prologue's latency is not what limits them.
- **Prompt:** `hc_norm`, `hc_mix`, `hc_combine` pass over the 4-stream residual separately; fused (one read, one write
  a layer) they would take a fraction of their 2.1 s. `hc_up`'s 1.2 s on the f32 / int8 GEMMs is a candidate for DPAS.
- **To check (the user, 2026-12-08, gyro-s4):** `hc_down`'s rows on their Q6_K values as the file has them, instead
  of requantized. Gyro-S's `hc_down` / `hc_inject` rows are Q6_K. gyro-s3 requantized them to Q8_0
  (`ARC_OURS_HC_REQ8=1` since the rebase: 272 bytes a 256 values, not exact, KL decode 0.00755 -> 0.00832 on v3).
  Upstream keeps them exact, but as F32 (1,024 bytes, `load_hc_down` passes no source tensor, so
  `hc_mixer_weight` can't take its `-DHC_Q8S` form). That also sends prompt chunks' mixers to `hc_gemm_f32`
  (`f32_mode` 1), and so keeps `ARC_OURS_HC_PACK` off. Options:
  - Upstream's `-DHC_Q8S` (exact; 320 bytes; its kernels already exist for Qwen4's Q6_K `hc_up`) extended to
    `hc_down`. It needs the source tensor passed and the inject rows handled: they are appended after hc_lr's rows and
    padded to 16.
  - The Q6_K superblocks themselves (210 bytes, the fewest), decoded in `hc_down1` / the prompt GEMM.

  Measure: `hc_down1`'s time per token (`--prof-gen`), prompt speed, and KL against the f32 reference. Also whether
  the prompt path can then stay on the int8 GEMMs (and `hc_up`'s packed rows with it).

  What is at stake (v3, `--prof-gen`, 128 tokens):

  | `hc_down`'s rows | `hc_down1` | Share of GPU time | Total |
  |---|---|---|---|
  | F32 (upstream) | 2,146 ms (13.9 MB a call) | 21 % | 10,291 ms |
  | Q8_0 (`ARC_OURS_HC_REQ8`) | 659 ms | | 8,533 ms |

  Generation went from 12.9 to 14.75 tok/s and prompts from ~210 to ~285 tok/s. An exact Q8S or Q6_K form should get
  most of that back without REQ8's KL cost.

  **Done 2026-12-08 (gyro-s4), the Q8S form:** exact, bit for bit with the f32 rows. hc_down1 1,969 -> 730 ms per 128
  tokens (REQ8's Q8_0: 661), generation 13.6 / 13.2 -> 16.5 / 14.9 tok/s (REQ8: 16.8 / 15.3). Prompts stay on the
  f32 GEMMs (225-242 tok/s on 2,513 tokens; REQ8's int8 GEMMs 285-304), and hc_up's rows stay padded there (packed,
  REQ8 has hc_up1 1,021 -> 871 ms). To close both gaps: hc_gemm_f32 reading packed rows, and upstream's ARC_HC_W8 (int8
  prompt mixers on exact rows, two passes) taking Q8S down rows. REQ8 stays Gyro's default until then.

### Step 4: launches and the host (est. generation -3 to -5 ms)

- **Fuse the 22 small kernels** where they sit next to each other: the routing, quantizing and rotating kernels
  before the experts (`moe_route`, `moe_quant`, `tq_rot_quant`), `swiglu_quant` into the gate / up kernel,
  `hc_combine` / `moe_combine` into their neighbours. 1,235 launches a token -> a few hundred.
- **Done 2026-11-24:** the shared expert's gate and up in one launch (`gemv_gu`): -21 % for those kernels, +1-4 %
  plain generation. **Tried:** `ARC_BATCH=64` (kernels sent in recorded lists): plain generation 4-8 % slower.
- **Record each layer's command list once and execute it again** (Level Zero regular command lists, or the mutable
  command list extension for the changing arguments), as XeStrata's 48 graphs do. Measure the gain first: today the
  wall time is close to the GPU time.

### Step 5: experts missing from the cache (generation at lower hit rates)

- At 98 % hits (this test) misses cost little; at 85 % they cost 20 % (table in section 1). Long conversations on new
  topics sit in between.
- **Cross-layer prefetch:** run layer l+1's router on layer l's input and read its high-confidence missing experts
  early; the real routing stays exact, so the KL rule is untouched (XeStrata +19 %, Fate / ProMoE more where loads
  were serialized; the 125H gained nothing because its SSD was saturated). Cap the bytes a layer.
- A smaller MTP head (1.63 GiB on the GPU today) would give the expert cache ~6 % more room (~+1 point of hits).

### Step 6: MTP

- With the steps above the draft and verification passes get faster too. Then tune the drafts a step for Flash Next
  (the draft's 248K-vocabulary output head is 14 % of an MTP pass: a draft head over a vocabulary prefix was tried for
  the 27B and lost on Indonesian text, so only if measured on the user's languages).
- **Done 2026-11-25:** the drafts read 49,152 rows by default, the full head while over 8 % of the answer is outside
  them (CHANGELOG; C++ +7-12 %, C# +10 %).
- **Copy drafting (`--copy-draft`) measured 2026-11-25, not worth it here:** 384 tokens, 2 rounds, the same text
  both ways. Two C++ edits that print the whole file back: the MTP block alone already takes 98.3 % / 93.4 % of its
  drafts (97 / 103 passes); with copy drafting 101 / 110 passes, 30.30 / 28.24 -> 29.61 / 28.41 and 27.53 / 25.05 ->
  26.40 / 24.58 tok/s (its copied drafts, 91.8 % / 86.4 % right, replace better ones). A new C++ class: 121 -> 128
  passes, 25.20 / 24.34 -> 21.93 / 22.58 tok/s; C#: 119 -> 121, level.
- **Done 2026-11-25:** 4 drafts a step, a further one at 70 % confidence, the default for Gyro on an iGPU (CHANGELOG):
  C++ edits +1-7 %, a new C++ class +3 %, English +1 %, README and C# level; 5 drafts slower.

## 6. Expected end points (estimates)

| | Today | After steps 1-4 |
|---|---|---|
| GPU time a generated token (98 % hits) | ~74 ms | ~50-55 ms |
| Generation, plain | 13.5 tok/s | ~18-20 tok/s (the bandwidth floor: ~23-25) |
| Generation, MTP | 21-24 tok/s | ~30 tok/s |
| Prompt, 4K | ~190 tok/s | ~400-450 tok/s |

## 7. Not worth doing here

- Cutting the experts a token (top-k 10 -> 4) or retrained routing: they change the model (the KL rule).
- The codebook in global or constant memory: measured 2x slower than SLM on the 140V (step 0).
- Reading experts through mmap (5x slower in flash-moe) or LZ4-compressed experts (-13 %): the unbuffered reads stay.
- A smaller expert cache to leave Windows more RAM: measured slower (section 1).
- **Removing the dense XMX prompt GEMM's register spills** (2026-11-26; `gemm.cl -DXMX`, which the driver reports as
  "spills 576-4,224 bytes per thread"). The spills are cheaper than any fix:
  - 256 registers (`ARC_GEMM_GRF=256`) removes them, but the dense GEMMs got 30-50 % slower: half the threads.
  - The worst form (W8 with mins and per-32 activation scales, Gyro-S's Q5_K matrices) holds `res` / `tq` / `tmn`
    (48 registers) plus four DPAS results. Folding each half's two DPAS into an integer sum before the next two ran cut
    its spills from 131 to 71 per loop iteration in ocloc, the same results bit for bit, but no faster. Dense GEMM time,
    2,048-token prompt: Gyro-S 1,304 / 1,484 ms before against 1,364 / 1,703 after, Gemma 4 26B 1,048 / 990 against
    1,425 / 1,021. The driver's own compiler spilled more for the Q4_0 form with it.
  - What limits these kernels is moving activations and weights, not registers.
- Anything for other GPUs (the 125H, B-series, multi-GPU): out of scope for this plan.
