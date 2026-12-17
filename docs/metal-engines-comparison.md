# Metal engines for the Apple M5 against inferzero, for Qwen4-35B-A3B on the Arc 140V (2026-12-17)

The earlier comparisons (`docs/qwen4-other-engines.md`, `docs/b-line-comparison.md`) looked at Intel engines, mostly
tuned for discrete cards. This one looks at engines hand-tuned for Apple's M5: an integrated GPU on unified memory
with matrix units in every GPU core, the closest other platform to the Arc 140V. The question: what do they do
differently in the whole pipeline of Qwen4-35B-A3B, and what could we copy.

**Read first:**
- Nothing here was built or run. The repositories were read on GitHub, read only, at the commits below.
- **[code]** marks a claim read in the code at that commit (the key ones checked a second time by hand: splash's
  chained expert kernel, its phase arena, its spin kernel and its Qwen4 int8 setting). **[doc]** marks a number or
  claim from a README or doc, not reproduced. **[estimate]** marks arithmetic of ours from shapes and our own profiles:
  measure before acting on one.
- Our side: the Arc 140V (Lunar Lake, Xe2-LPG), fast mode, `gyro-s5` at `564ce85c`; our numbers are from
  `docs/qwen4-140v-report.md`, `docs/before-after.md` and this week's runs.
- The engines' own reading notes (longer, with every file:line) are kept outside the repository in
  `%USERPROFILE%\.inferzero\bench-states\metal-engines\` (`ds4.md`, `splash.md`, `basert.md`, `pmetal.md`, `roton.md`,
  `others.md`).

## 1. The engines

| Engine | Repository and commit | What it is | Qwen4-35B-A3B |
|---|---|---|---|
| **ds4** (DwarfStar) | [antirez/ds4](https://github.com/antirez/ds4) `f9d70f7b` | C + Objective-C + Metal (also CUDA, ROCm); a few model families, each with its own kernels | **yes**: `metal/qwen4.metal` (5,861 lines), the graph in `ds4.c` from ~60,680 |
| **splash** | [incoai/splash](https://github.com/incoai/splash) `dc47951c` (1.8.2) | C++20 / Objective-C++ + Metal, Apache-2.0; built around a few Qwen-family models, a speculative-decoding server | **yes**: `runtime/model/Qwen4Exp.hpp`, `Qwen4ExpTarget.cpp` |
| baseRT | [basecompute/baseRT](https://github.com/basecompute/baseRT) `33e73e05` | Rust converter, format spec, C headers, docs; **the engine itself is a prebuilt closed binary** (`libbaseRT.dylib`, two metallibs) | converted (hc, PLE, QSA, MTP in the format); no kernels to read |
| pmetal | [Epistates/pmetal](https://github.com/Epistates/pmetal) `12095a7e` | a Rust framework over MLX; its own Metal is small (DeltaNet step, QSA, KV) | through a generic lazy graph; no MTP, no M5 numbers |
| roton | [chainhelen/roton](https://github.com/chainhelen/roton) `1fbea6b1` | an early dense-only Rust + Metal engine | no (rejects MoE) |
| others (survey) | MLX / mlx-lm (NAX), llama.cpp Metal (tensor API), Anemll/flash-moe, trymirai/uzu | see section 7 | uzu lists it; not read |

Only **ds4** and **splash** run our model with kernels of their own: they carry this report. baseRT shows only its
format and API; pmetal's numbers come from MLX; roton is useful only as the shape of an MPP call and as a
counter-example (it dequantizes every weight matrix to f16 again each prompt chunk, so its prefill gains 1.2-1.5x
from the matrix units instead of 2-4x).

## 2. The hardware next to ours

| | Arc 140V (ours) | M5 | M5 Pro | M5 Max |
|---|---|---|---|---|
| GPU | 8 Xe2 cores, 16-lane sub-groups | 10 cores | 16-20 cores | 32-40 cores |
| Memory bandwidth | 136.5 GB/s on paper, **103 measured** | 153 GB/s | 307 GB/s | 460 / 614 GB/s (ds4 measured 556 reads) |
| Matrix units | XMX: int8 / f16 / bf16 DPAS, 8x16x32 int8 a sub-group | a "neural accelerator" in each GPU core: f16 / bf16 / f32, int8 / int4 (macOS 26), fp8 / fp4 / MX block scales (macOS 27) [doc, Apple WWDC26 session 330] | same | same |
| How kernels reach them | OpenCL C, `intel_sub_group_*` DPAS builtins, 2D block loads | Metal 4 tensor ops: `mpp::tensor_ops::matmul2d` on cooperative tensors, per sub-group or several | | |

- Every Metal engine and the survey agree: the M5's matrix units help **prefill** (2-4x against the M4) and do nothing
  for **decode**, which is bandwidth (+19-27 % against the M4, its bandwidth ratio) [doc: Apple's MLX post, llama.cpp
  users, flash-moe's micro-benchmark]. The same as XMX on the 140V.
- Nobody publishes the M5's matrix-unit throughput. ds4 measured 13 TFLOP/s sustained bf16 on a 2048 x 8192 x 2048
  product on the M5 Max [doc]. splash's docs say int8 `matmul2d` runs at twice the bf16 rate on Apple10 [doc].
- The base M5 is our bandwidth class (153 against 136.5 on paper). The published Qwen numbers are from the Pro and
  the Max, with 2-6x our bandwidth and 2.5-5x our core count.

## 3. Their numbers against ours

| | Ours (140V, fast mode, IQ4_XS) | ds4 (M5 Max 40-core, experts Q4_K, the rest BF16) | splash (M5 Pro 20-core) |
|---|---|---|---|
| Prefill, 4K-8K prompt | ~830 tok/s (a 4K chunk) | **1,832** tok/s at 8K, 8K chunks [doc] | 3,662 tok/s for a 2K chunk, **Qwen3.6**-35B-A3B [doc] (no hc mixers, PLE or QSA) |
| Decode, one token | ~28 tok/s | **69.2** tok/s after an 8K prompt [doc] | not published for one token |
| With drafts | 43-50 tok/s (MTP, 3 drafts) | 79.3 tok/s (MTP, 1-2 drafts) [doc] | 175 tok/s with DFlash2 tree verify, Qwen3.6 [doc] |
| Bytes read a token | ~2.8 GB (measured profile) | ~5.5 GB (their analysis: BF16 trunk 5.25 GB incl. a 1 GB head) [doc] | - |

**[estimate]** Per byte, our decode is not behind:
- **Ours:** 28 tok/s x 2.8 GB = ~78 GB/s, 76 % of the 103 measured.
- **ds4:** 69 x 5.5 GB = ~380 GB/s, ~69 % of its measured 556.

Per unit of bandwidth or of core count, our prefill is in the same range as ds4's. ds4 gets 2.2x our prompt speed
with 4.5-5.4x the bandwidth and 5x the cores. The gaps that matter are not raw kernel speed but the specific
techniques below.

ds4's file keeps every non-expert tensor in BF16, which doubles its decode bytes. Our GGUF quants are the better
choice for a 103 GB/s machine; nothing to copy there.

## 4. The pipeline, stage by stage

| Stage | inferzero (140V) | ds4 | splash |
|---|---|---|---|
| **Weights at load** | GGUF; dense matrices also decoded once into W8 (int8 rows) for prompts; experts into our own expert file on the SSD (18 GB, written once) and a 16.8 GiB GPU cache (100 % of experts) | GGUF mmapped, no repack; kernels read the blocks as stored [code] | everything repacked at load into an in-memory image: per 64-column tile, planes of low bits / high bits / scales, elements pre-permuted into the order the matrix unit wants [code: `QuantFormat.h`]; GGUF bits kept exactly |
| **Decode submission** | one in-order immediate list, kernels recorded into batches appended when full; ~800 launches a token; ~1.6 host waits a token | one command buffer a token, serial encoder; the first part committed after layer 2 [code]; one wait and a 1 MB logits read a token | one command buffer a cycle; the dispatch list rebuilt on the CPU each cycle; **no host sync inside a cycle**, a shared-event round trip measured 106-170 µs and avoided [code / doc] |
| **Decode GEMV** | DP4a on int8 activations against the file's blocks; 92-97 GB/s on the big ones | f32 FMAs on dequantized values, 2 rows a simdgroup; "no int8 or half math" [code] | not a GEMV: the same matrix-unit tile as prefill, padded to 8 rows; a register "column tile" for 1-2 rows (18 µs against 28 on a 2048 x 6144 matrix) [code / doc] |
| **hc mixers (decode)** | `hc_down1` (rank 256 down + norm), `hc_up1` (up + gate + mean); ~7.7 ms a token, latency-bound at 50-60 GB/s | `hc_norm`, down GEMV, `hc_gate_mix` (the up projection fused into the mix: the T x 8192 rows never exist); `hc_combine_norm` = the combine fused into the next norm [code] | `addNorm` fused with the previous layer's combine; the down projection with a `HyperLow` epilogue; the up with a `HyperMix` epilogue writing the mixer's input directly [code] |
| **MoE routing** | router + shared gate / up as one stacked GEMV (`rgu`), routing on the GPU | router GEMV, then `router_topk` on the GPU (softmax, top-8, the shared gate's dot in the same kernel); indices never read by the CPU [code] | float router, `moe_route_select_f32`, `moe_group_routes` on the GPU; the grouping kernel writes **indirect dispatch arguments** so only live expert tiles launch [code] |
| **Experts (decode)** | `moe_gateup` (2 rows x 4 row groups a sub-group), `swiglu_quant`, `moe_down` (8 x 4); 80-86 GB/s | `moe_mid` = gate + up + SwiGLU in one, the shared expert as slot 8 of the same dispatch; `moe_reduce` = weights + shared + the hc update in one [code] | gate / up + SwiGLU in one; **gate / up and down chained in one dispatch** (below); the shared expert as extra expert slices of the same grouped passes [code] |
| **DeltaNet (both)** | `gdn_recur`: one work-item per state row (128 floats in registers), 32 x 128 = 4,096 work-items; token after token | `gdn_scan_r4`: 4 rows a simdgroup, a 4 x 4 tile a lane, 8 `simd_sum` a token, 1,024 simdgroups; state in registers for the whole chunk; the same kernel for decode [code] | 16 rows a 128-thread threadgroup, 8 lanes a row (16 columns a lane), 16-token blocks of q / k / v staged in local memory, the next block prefetched [code] |
| **Attention** | QSA indexer on XMX; prompt attention as flash attention on XMX (`attn_fx`); int8 KV | dense up to 2,048 tokens, then top-2,048 by exact radix select; prefill attention a simdgroup-matrix kernel, one threadgroup a (KV head, token), f16 KV [code] | paged; QK and PV on the matrix unit over 64 fused rows (8 q heads x 8 tokens); split over history with a fixed-order reduce; int8 KV with int8 queries [code] |
| **Prefill chunk** | 4,096 (8,192 by `--chunk`) | 8,192 [code] | 2,048 [code] |
| **Dense prefill GEMM** | int8 XMX on W8 rows with int8 activations, 2D block loads | BF16 weights straight into one `matmul2d` call, activations f32 [code] | 4-bit / 5-bit codes dequantized to half in local memory, double-buffered, the next step's raw codes loaded into registers during the product; `matmul2d` with bf16 activations [code] |
| **MoE prefill** | `moe_xs`: one work-group an expert, IQ4_XS / Q4_K decoded into local memory once, every tile of the expert on int8 DPAS; the down on raw 4-bit values (fast mode) | per-expert (token, slot) lists built on the GPU with atomics, no sort; 64 rows x 32 / 64 tokens tiles; remainders in smaller tiles, not padded; expert-major order; Q4_K to half in local memory, next step's words prefetched, gate and up into two accumulators with SwiGLU on the accumulator registers [code]; +48-51 % over their simdgroup tiles [doc] | routes grouped per expert into 8 / 32 / 64-row tiles packed back to back; int8 expert passes opt-in |
| **Activation precision (prefill)** | int8 (fast mode) | half by default; f32 or "compensated" hi + lo halves as a dial [code] | bf16; int8 opt-in and **off for Qwen4**: "moves its logits most of any precision option" [code: `Qwen4Exp.hpp:216-218`] |
| **Scratch memory** | trace-checked pack (`ARC_BUF_PACK`, 268-532 MB less) | a buffer per intermediate, each sized for the chunk; no aliasing [code] | one arena; each tensor declares its layer phase (Carried, Gdn, Attention, DenseFfn, MoeFfn), every phase overlays the same region; a tensor without a phase does not compile; 214.6 MiB less on Qwen3.6-35B [code] |
| **Speculation** | MTP, 3 drafts fixed, a 49K-token draft head; DeltaNet rollback small | MTP with 1 draft, 2 when the last 8 were all accepted; a 98K-token draft head; rollback by snapshots the scan kernel writes while scanning [code] | DFlash2 tree verify up to 16 rows; step width chosen each cycle from measured costs and an online acceptance model; acceptance and sampling on the GPU [code / doc] |
| **Kernel choice** | per-GPU-kind defaults (`kind_defaults.h`), sweeps by hand | function constants by type, width and rows | measured calibration tables per device class and core count, pinned by a golden test over 15 device classes [code] |

## 5. What to copy, in order of expected value for the 140V

### 5.1 Chaining dependent passes inside one dispatch, without a hang risk (splash): tried, slower here

**Measured 2026-12-17, not kept** (`docs/before-after.md`; the patch in
`%USERPROFILE%\.inferzero\bench-states\metal-engines\hc_chain_prototype.patch`):
- `hc_down1` and `hc_up1` were chained in one launch with this handoff. The logits were bit for bit, and it never hung.
- But decode went 29.39 -> 28.31 tok/s (-3.7 %).
- The same launch with no wait at all (wrong values, the ceiling) was 29.19 (-0.7 %).
- A launch boundary on the 140V costs ~1 µs: 324 extra empty launches a token cost 0.9 %.

This rules out only the direct form: the two kernels unchanged in one launch, the up groups idle until the downs are
done. [estimate] Why it could not win:
- `hc_down1` is 40 work-groups and `hc_up1` 32. If the 140V holds ~32 at once, both orders take three rounds, the
  merged one with its partial round at the end.
- The merged kernel takes the larger register footprint and twice the code.
- The waiting form's up groups spin on an atomic, then start their whole load chain.

Not tried:
1. The up groups issuing their weight and stream loads, which do not depend on `hc_down1`, before they wait.
2. Grids shaped so the merged launch takes fewer rounds, or persistent groups doing down tiles then an up tile.
3. The last down group summing the 8 partial sums once for every up group.
4. The expert gate / up -> down chain, where each down tile waits only for its own expert's gate / up tiles, as in
   splash.

The prize is real but bounded. The pair takes ~86 µs a call against ~44 µs at the bus's rate: at most ~3.4 ms of a
~35 ms token. What follows is the idea as first written.

**What they do [code, `runtime/metal/kernels/shared/moe_gguf.metal:345-416`]:** `moe_expert_gguf_chained` runs a
decode step's expert gate / up and down passes as one dispatch.
- The grid holds the gate / up work-groups first and the down work-groups after them.
- Each gate / up work-group arrives at its tile's atomic counter, and the last one marks every down column tile ready.
- A down work-group polls its mark **a bounded number of times**. If the mark never comes, it marks the tile "given
  up" and returns, and the last gate / up arrival, which sees that mark, runs the down tile itself.
- No work-group ever waits without bound, so there is no deadlock even if the GPU does not schedule the producers
  first.
- The intermediate is written through device-coherent pointers, with device-scope fences around the handoff.

They measured 0.54 / 0.87 / 1.48 ms less a 40-layer cycle at 8 / 12 / 16 rows on an M5 Pro, and 2.9-3.1 % less
decode wall time on an M5 Max [code comments, `ops/KernelSelection.cpp:588-620`].

**Why it matters here:** our 12-09 report named exactly this as the blocker for fusing the decode mixers. `hc_down1`
and `hc_up1` take ~7.7 ms a token, latency-bound, and fusing them "needs a grid-wide barrier (a GPU-hang risk on a
deadlock)". The bounded poll with a last-arriver fallback removes that risk.

**Candidates, decode:**
1. `hc_down1` -> `hc_up1`: the biggest latency-bound pair.
2. `moe_gateup` -> `swiglu_quant` -> `moe_down`.
3. `gemm_ssm_out` -> the next mixer.

**[estimate]** Each chained pair saves the producer's tail (cores idle while the last work-groups finish) plus one
dependent launch gap, a few to ~20 µs. 2-3 chains a layer x 40 layers is ~1-3 ms a token of the ~36: **+3-8 %
decode**, the most of anything here. That is if the 140V's gaps are like the M5's. Measure one chain first.

**Intel specifics:**
- OpenCL C 2.0 atomics with `memory_scope_device` and `atomic_work_item_fence` provide the counter and the fences.
- Xe2 gives no forward-progress guarantee between work-groups, which is exactly why the bounded poll matters.
- Run every prototype through `gpu_guard`, check its disassembly for scratch, and keep a switch to turn it off.

### 5.2 The DeltaNet scan with each state row over several lanes (ds4, splash)

**Where we stand:** `gdn_recur` gives each work-item one whole state row (128 floats in registers). That is 4,096
work-items, 256 sub-groups, for the 140V's 512 hardware threads: half the machine, each thread with a long serial
FMA chain per token.
- ds4 splits 4 rows over a 32-lane simdgroup (a 4 x 4 tile a lane, 8 cross-lane sums a token, interleaved to hide
  their latency) [code, `qwen4.metal:975-1024`].
- splash puts 8 lanes on a row [code, `kernels/prefill/gdn.metal`].
- Both keep the state in registers for the whole chunk, as we do.

**[estimate]**
- `gdn_recur` is ~376 ms of a 4K prompt (30 layers), ~7-8 % of a 4K chunk. That is ~0.39 TFLOP in ~1 TFLOP/s,
  about a quarter of the 140V's f32 rate at half occupancy.
- 2-4 lanes a row (sub-group shuffles for the two dots) fill the machine: up to ~2x on this kernel, **~3-4 % of
  prefill**.
- Decode's `gdn_recur` (~1.6 ms a token) may gain too.
- Low risk: one kernel, bit-exactness is not required in fast mode (the dots' order changes), KL-checked.

**Confirmed not worth it:** the chunked / WY DeltaNet. pmetal wrote one (chunk 32) and measured it 5-7x slower than
token-serial, and dropped it [code, `nn/gated_delta.rs:925-934`]. ds4 and splash never use it. Our own `gdn_chunk_x`
was 2.2x slower with its spills. Keep the token-serial scan.

### 5.3 Planar expert weights in our expert file (splash, baseRT; ArcAngel before): measured, mostly the wrong lever

**Measured 2026-12-17:** VTune's stall sampling found different limits for the two one-token expert kernels (192
tokens):
- `moe_gateup_q` (IQ4_XS, ~2/3 of expert time): 50 % of its stall samples are "Send", only 5 % SBID. It is bound by
  issuing its local-memory codebook reads: 128 of the 138 memory messages a loop step, one per 4-bit code.
- `moe_down_q` (Q4_K): 47 % SBID, waiting on loads. Only this kernel's time is a layout question.

A layout does not change gate / up's lookups. Fewer lookups were tried: byte-pair tables, 64 reads a step instead
of 128. They made it 12 % slower: the 16-entry tables are bank-conflict-free and the 256-entry ones are not
(`docs/before-after.md`).

So a planar expert file could help the down projection only. [estimate] 81 -> ~92 GB/s on ~2.4 ms a token is
~0.3 ms, about 1 % of decode, for an expert file format change: not worth it alone.

Gate / up's codebook is the real limit, and register-resident lookups (sub-group shuffles) are the one idea left.
The older note in `decode.cl` found them slower on the staged path. What follows is the idea as first written.

**What they do:**
- splash repacks every quantized matrix at load into planes: per 64-column tile and 32-input group, the 64 columns'
  low bits together, then the high bits, then the scales. One lane reads one column's group, and neighbouring lanes
  read neighbouring addresses. The elements are pre-permuted into the matrix unit's order [code,
  `runtime/metal/abi/QuantFormat.h:1-36`].
- baseRT does the same at convert time, with a layout tag per tensor (`metal_lane_strided_q4`) and the expert stacks
  stored as all codes, then all scales [doc, its `FORMAT.md`].

**Where we stand:**
- Our expert GEMVs read the GGUF superblocks as stored and run at 80-86 GB/s, against 92-97 for the dense ones.
- `moe_xs` decodes the same superblocks in prefill.
- Our expert file is already ours (written once at load, ~48 s), so a planar layout costs nothing at run time.

**[estimate]**
- Experts are ~717 MB a token. At 92 GB/s instead of ~83 that is ~0.8 ms a token: **+2 % decode**.
- `moe_xs`'s loads may also become 2D-block friendly; the 2D form gave +3 % before, but needed an extra buffer and
  hit the compiler bug.
- Cost: an expert file format version (rewritten once), both kernels' loaders, and the CPU expert path
  (`zero/cpu/cpu_experts.h`) reading the same file.

### 5.4 Speculation depth chosen as it goes (ds4, splash)

**What they do:**
- ds4 drafts 1 token, and chains a second only while the last 8 first drafts were all accepted [code,
  `ds4.c:78499-78519`].
- splash picks each cycle's verify width from step costs it measured at start and an acceptance model it refits every
  64 cycles [doc, `docs/models.md:1011-1150`].

**Where we stand:** we always draft 3. That was best on code (3 / 4 / 5 drafts: 47.9 / 44.5 / 42.4 tok/s at 83 / 74 /
68 % acceptance), but the tool-turn text accepts 77 % and prose less.

**[estimate]** A cheap rule (drafts = 1-3 by a rolling acceptance window) keeps code's speed and gains on prose and
chat, perhaps +5-10 % where acceptance is low. A small change in the MTP loop; the text stays the same at temperature
0.

### 5.5 The NPU on the 140V for Qwen4's dense parts (baseRT, splash)

**What they do:**
- baseRT runs an int8 split of the FFN and projections on Apple's Neural Engine next to the GPU in prefill [doc]. It
  reports +32 % on a dense 27B on the M5 Pro (531 -> ~700 tok/s).
- splash does the same for dense models only, and keeps MoE and the mixers on the GPU [doc].

**Where we stand:** we have this already (`--npu`, `zero/engine_h8.h` and others) for the dense 27B (+15 %) and Gemma
4 12B (+10 %). On the 35B MoE it lost 3-8 %, but that was measured on 2026-10-27 on the **125H's Meteor Lake NPU**
(~11 TOPS), where the GPU waited 2.8 s of 5.5 for it. Lunar Lake's NPU is several times faster (~48 TOPS).

**To do:** measure `--npu force` on the 140V with Qwen4 (no code change), then decide.

### 5.6 Declared phases for the scratch pack (splash)

**What they do [code, `runtime/model/RuntimeArenas.hpp:328-428`]:**
- Every scratch tensor names its layer phase: Carried, Gdn, Attention, DenseFfn or MoeFfn.
- Every transient phase starts at the same offset after the carried tensors.
- A tensor without a phase does not compile.

**Compared with ours:**
- Theirs is coarser than our trace-placed pack: 215 MiB on Qwen3.6-35B, where our pack saves 268-532 MB on Qwen4.
- But it holds for every model and mode by construction, and new code must declare a phase.

**Worth doing when** the pack should cover precise mode, other models or other GPU kinds. It would turn
`bench\buf_pack_check.ps1` from a guard into a test of the declarations.

### 5.7 Smaller items

- **Shared expert as an expert slot** (both): in decode ds4 runs it as slot 8 of the expert dispatch, splash as extra
  slices of the grouped passes. Ours is the stacked `rgu` GEMV plus `shdown_swiglu`, already measured. In prefill it
  could ride `moe_xs` as one more expert, saving its separate GEMMs [estimate: ~1 %].
- **Indirect dispatch of live expert tiles** (splash): only tiles with routes launch. Check how `moe_xs`'s grid is
  sized for prefill and verify passes. If it launches empty work-groups that exit, the gain is small.
- **Spreading the starting K step** (splash): on M5s with 16+ cores each column tile starts its K walk at a
  golden-ratio fraction of K, so tiles do not all wait on the same freshly written slice of the input [code,
  `gguf_staged_tile.h:68-77`]. A cheap experiment for `moe_xs` and the prompt GEMMs; probably small on 8 cores.
- **Gate and up into two accumulators with SwiGLU on the accumulator registers** (ds4's `mm_mid_nax_t`): one work-group
  doing both projections for the same rows. This is the "gate and up in one kernel" lever already in QUEUE.md (lever
  1).
- **A golden test of kernel choices** (splash: FNV hashes of every plan across 15 device classes): a cheap guard for
  `kind_defaults.h`, so a change for one GPU kind cannot silently move another's choices.
- **Next step's raw words loaded into registers during the product** (ds4 +2.3 %, splash): `moe_xs` already overlaps
  decode and products through its two local buffers. Check that the next superblock's loads are issued before the
  current DPAS chain, not after.

## 6. What they do that we already do

These confirm our direction:
- gate / up + SwiGLU in one decode kernel;
- routing kept on the GPU;
- expert-major prefill tiles from lists built on the GPU (ds4: atomics, no sort, no padding; ours: `moe_scan` tiles);
- weights decoded into local memory once and multiplied on the matrix units, with the next step prefetched (ds4
  measured +48-51 % for its version, as `moe_xs` gave us);
- the residual combine deferred into the next norm;
- the token-serial DeltaNet;
- a draft head on a vocabulary subset (ds4 98K, splash 148K, ours 49K);
- the PLE n-gram rows read by the CPU, with a prefetch (ds4).

## 7. What we do that they do not

- **int8 activations on the matrix units in prefill.** Neither engine uses them for Qwen4:
  - ds4 uses half, with an f32 and a hi + lo "compensated" dial;
  - splash has int8 activations but turns them off for Qwen4 for accuracy.

  Fine for fast mode (the user's choice). For precise mode, ds4's hi + lo halves (two f16 products for ~f32 activation
  accuracy) is an idea if XMX f16 ever beats our precise path.
- **Scratch memory:** ds4 sizes a buffer per intermediate for the whole chunk; splash has coarse phases. Our trace-placed
  pack is the tightest of the three.
- **2D block loads**, and an expert file with a GPU cache tier (ds4 and pmetal stream from the SSD only when short of
  memory; splash in chunks).
- **Decode bytes:** our quantized trunk reads half of ds4's bytes a token.

## 8. Not worth copying here

- **BF16 for the non-expert tensors** (ds4): doubles decode bytes on a bandwidth-bound machine.
- **Committing the first command buffer early** (ds4): our runtime already appends kernels to the GPU in batches as
  they are recorded (`zero/clrt.h:431-437`).
- **The "awake spin" kernel** (splash: one thread spinning on a CPU-written counter through a private system-scope
  fence, to keep the GPU clock up across a short host step): it depends on Apple's clocking and a private Metal scope.
  Our host waits are ~1.6 a token and short.
- **Tensor-op attention:** ds4's Qwen attention is an older simdgroup kernel; our `attn_fx` is already flash attention
  on XMX.
- **SSD expert streaming details, multi-Mac clustering, Apple Neural Engine private APIs.**

## 9. Suggested order

1. Chained dispatch (5.1): the direct form was slower on the 140V (-3.7 %; without waits -0.7 %) and not kept. The
   restructured forms listed there and the expert chain are untried.
2. **DeltaNet scan with 2-4 lanes a row** (5.2): one kernel, KL check, prefill and decode.
3. **Re-measure the NPU on the 140V** with Qwen4 (5.5): no code, one run each way.
4. **Adaptive MTP depth** (5.4): small loop change, measure on code, the tool turn and prose.
5. Planar expert file (5.3): measured not to be the lever. Gate / up is bound by its codebook lookups (byte-pair
   tables -12 %); the down alone would gain ~1 %.
6. The smaller items (5.7) as they fit; declared phases (5.6) when the pack must cover more configurations.
