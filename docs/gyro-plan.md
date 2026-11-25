# Gyro-S (trellis-coded experts) in inferzero: analysis and plan

Status 2026-11-20: **P0 and P1 done; Gyro-S runs on the Arc 140V by default** (section 8):
- the expert records, the GPU decoder in the shared expert kernels and the rotation kernels;
- the end-to-end run on the real file: KL against the f32 reference on 363 and 3,584 tokens (section 7), MTP, the
  server;
- `ARC_GYRO=0` refuses a Gyro model (on by default since 2026-11-20; before, `ARC_GYRO=1` was needed).

Not done: precise mode (refused with a Gyro model) and the faster prompt kernels (P2), the 125H (dropped: the 140V is
the target), several GPUs. The plan was written before any code, so the implementation can be checked against it (as
[flash-next-spec.md](flash-next-spec.md) was); where the code went another way, the section says so. Target model:
`agentionai/Qwen3.8-Flash-Next-Gyro-GGUF`, file `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` (58,487,015,808 bytes,
SHA-256 `c6ea1b08…26aa01d9c87`, the same file Strata pins). Target GPUs, in order: the Arc 140V (Lunar Lake, Xe2,
16-lane XMX) and the Core Ultra 5 125H (Meteor Lake, Xe-LPG, no XMX), then Battlemage and Alchemist cards.

The user's constraints: fit inferzero's current architecture; no memory waste (the experts stay in their 1.6-1.9 bit
form in the expert file, the RAM tier and the GPU cache, and are decoded inside the kernels); the kernels as fast as
these GPUs allow.

## 1. Summary

- **Only the 144 routed-expert tensors are new.** Every other tensor of the file has a type inferzero runs today
  (Q5_K, Q6_K, Q8_0, BF16, F32, F16, IQ4_NL; section 3), including the 26.8 GiB PLE n-gram table, which inferzero
  already reads row by row from the GGUF.
- **The new parts:**
  - two GGUF types, TQK6 (gate / up) and TQK7 (down);
  - a block-Hadamard rotation of the experts' inputs;
  - a record layout for the expert file;
  - a trellis decoder for the MoE kernels.
- **The decoder fits the interface inferzero's expert kernels already share.** A trellis step yields 4 consecutive
  weights, exactly one packed int8x4 word, so a 32-weight sub-block (8 steps) gives the 8 words plus one scale that
  `vblock` / `decode32` return for every other per-32 type. Through that, the existing kernels get Gyro:
  - one token (`moe_gateup_q` / `moe_down_q` with `MOE_T1`);
  - 2-8 tokens (MTP, DFlash);
  - prompt chunks (`moe_rg`), with DP4a or with XMX (`-DRG_XMX`);
  - precise mode (`Q2F`).
- **No padding at all.** The record stores each expert matrix as two planes, the fp16 scales and the trellis streams,
  so neither the 640 -> 768 row padding of the IQ4_NL down rows nor the 8-byte superblock rounding applies:
  - 1,049,600 bytes per expert, exactly the GGUF's bytes, plus 0.29 % to round each record to 4 KiB;
  - the current conventions would have made it 1,208,320 bytes (+15 %, +3.9 GB over the model).
- **Expected effect.** This comes from a byte model (section 4), not from a measurement. Gyro-S's experts take 24.1
  GiB against 46.8 GiB for the ISTA IQ3_S file:
  - **140V:** about 86 % of the experts fit in its 25.3 GiB GPU share.
  - **125H:** about 66 % fit in its 20.4 GiB share.
  - **Generation**, bound today by the experts read from the SSD (6-7 tok/s on the 125H), should roughly double on
    the 125H and land around 20 tok/s on the 140V.
  - **Prompt speed** gains less, since the dense weights and attention bound it as well.
- **Phases:**
  - P1 correctness through the shared kernels;
  - P2 a prompt kernel that decodes each weight once per expert;
  - P3 tuned kernels for decoding one token, including a 128 KiB state table on Xe2.

  Every phase ends with the KL check and, for every other model, a bit-for-bit check.

## 2. The format (Gyro specification 1.1)

Source: [agentionai-group/agention-gyro](https://gitlab.com/agentionai-group/agention-gyro) `SPEC.md` (normative),
`src/tq_ref.c` (the executable form), Apache 2.0. Read 2026-11-18 at commit 587a526.

**Blocks.** A block is 128 consecutive weights of a row, laid out as an fp16 scale `d` followed by the stream `qs`.
- TQK6: 2 + 24 = 26 bytes, 1.625 bits per weight.
- TQK7: 2 + 28 = 30 bytes, 1.875 bits per weight.
- No padding inside or between blocks; rows must be multiples of 128.
- Type ids: TQ2_T 144, TQK6 145, TQK7 146, TQP5-7 147-149, TQK5 150, TQK4 151.

**States.** The 128 weights are 32 steps of 4.
- `qs` is a circular stream of N = 32K bits, LSB first (K = 6 or 7).
- Step t's state is the 16 stream bits from bit `(31 - t) * K`, wrapping modulo N.
- Only the low 15 bits count. Because N is a whole number of 32-bit words (K words), the wrap is a word wrap.

**Codebook index.**
- `x = (s & 0x7FFF) * 0x9E3779B1` (32-bit wrapping);
- point a = `x >> 21`, point b = `(x >> 10) & 2047`;
- one multiply serves both points.

**Values.** Weights 4t .. 4t+3 are `d * CB[2a], d * CB[2a+1], d * CB[2b], d * CB[2b+1]`.
- CB is a fixed table of 2048 two-dimensional fp16 points (8 KiB, SHA-256 `ee481f15…48e0e588`, normative).
- The product is one f32 multiply of the two exactly converted fp16 values.

**Rotation (`prism.hadamard.*`).** The listed tensors store `w' = H_128 (s ⊙ w)` per row, block by block along the
input dimension.
- H_128 is the normalized Sylvester-Walsh-Hadamard matrix; `s` is a ±1 vector per input width.
- A runtime either rotates the input, `x' = H_128 (s ⊙ x)`, so that `w' · x' = w · x`, or unrotates the weights at
  load.
- In Gyro-S all 144 expert tensors are listed: gate and up use the 2560-wide sign vector, down the 640-wide one.
- The other keys of section 8.4 (`inverse_weight_names`, `tied_output`, `gdn_v_grouped`) are absent from Gyro-S and
  are refused with a message.

**`agention.trellis.state_bits` = 15** must be present.

**Per expert in Gyro-S:**

| | gate | up | down |
|---|---|---|---|
| shape (K x N) | 2560 x 640 | 2560 x 640 | 640 x 2560 |
| blocks per row | 20 | 20 | 5 |
| bytes per row | 520 | 520 | 150 |
| bytes per matrix | 332,800 | 332,800 | 384,000 |

That is 1,049,600 bytes per expert. Over 512 experts x 48 layers it comes to 25.795 GB = 24.02 GiB:
- TQK6: 15.234 GiB;
- TQK7: 8.789 GiB.

**Decoding cost.** Per step (4 weights):
- the state, from shifts of words already in registers;
- one 32-bit multiply;
- two index extractions;
- two table lookups.

That is roughly 10 ALU operations and 2 lookups per 4 weights, about ten times an IQ4_NL decode. On these GPUs the
lookups (random addresses in a 4-8 KiB table) are the cost to design around (section 6).

## 3. What inferzero runs already (checked)

Header of the downloaded file (`gguf_head.py` on the partial download, 2026-11-18), 1,224 tensors, `qwen4exp`:

| Type | Tensors | GiB | What |
|---|---:|---:|---|
| IQ4_NL | 3 | 26.83 | `per_layer_token_embd` (the PLE n-gram table, read per token from the GGUF), `output_hc_down` / `_up` |
| TQK6 | 96 | 15.23 | `ffn_gate_exps`, `ffn_up_exps` (new) |
| TQK7 | 48 | 8.79 | `ffn_down_exps` (new) |
| Q5_K | 324 | 1.82 | attention, DeltaNet, shared gate / up |
| Q6_K | 196 | 1.24 | `hc_*_down` / `_inject`, `ple_key` / `_value`, `token_embd`, `output` |
| Q8_0 | 144 | 0.39 | `hc_*_up`, `ffn_down_shexp` |
| BF16 | 72 | 0.15 | router `ffn_gate_inp`, indexer |
| F32 / F16 | 341 | 0.01 | norms, `ple_conv1d` |

- **Hyper-connection mixers.** inferzero dequantizes them from any type and requantizes them to Q8_0 (or keeps them
  exact in precise mode): `load_hc_down` / `load_hc_up`, `zero/engine_load.h:493-584`. Q6_K / Q8_0 / IQ4_NL sources
  work.
- **Metadata.** The PLE, QSA and hyper-connection metadata match what `engine_setup.h` reads (the same values as the
  ISTA and Unsloth files).
- **MTP draft.** The repository's `mtp-Qwen3.8-Flash-Next-draft.gguf` (2.51 GiB) is llama.cpp's form: `qwen4exp`,
  `block_count` 49, `nextn_predict_layers` 1, `blk.48.*`, standard types (Q4_K, Q8_0, Q6_K, IQ4_NL, F32 router), no
  rotation keys. That is the form `adopt_mtp_file` takes (`--mtp-model`). To be tried in P1; it is not part of
  Gyro-S's file.

## 4. Memory and I/O budget (byte model; the speeds are estimates until measured)

**GPU memory.** The dense weights in GPU memory are about 3.1 GiB (`token_embd` stays on the host).

| | Arc 140V | Core Ultra 5 125H |
|---|---|---|
| GPU share (clinfo `global mem`) | 25.3 GiB | 20.4 GiB (test laptop) |
| Dense weights + context (32K) + scratch + driver reserve | ~4.6 GiB | ~4.6 GiB |
| Expert cache | ~20.7 GiB | ~15.8 GiB |
| Share of the 24.09 GiB of expert records resident | ~86 % | ~66 % |

**Generation, per token:**
- 10 experts x 48 layers = 480 records of 1.05 MB = 504 MB that the expert kernels read.
- **Reads from the SSD.** With routing spread evenly, about 70 MB a token on the 140V and 171 MB on the 125H. Real
  routing is skewed and the cache keeps the hot experts, so these are upper bounds.
- **Cross-check of the model.** The same model applied to today's ISTA IQ3_S file gives the measured result:
  - ~2 MiB per expert, a 12 GiB cache (25 %), ~720 MiB from the SSD a token;
  - that is about 140 ms a token, so 6-7 tok/s, which is what the 125H measures.
- **Dense weights:** 3.1 GiB a token, ~41 ms at the 125H's ~75 GB/s and ~31 ms at ~100 GB/s on the 140V. The 140V's
  ~100 GB/s is an assumption: 136.5 GB/s peak, and no reliable measurement of its GPU bandwidth was found (section 6).
  Measure it with `bench/bw_bench` before trusting the 140V estimates.
- **Estimate:**
  - 125H: ~34 ms SSD + ~41 ms dense + expert kernels, so about **10-13 tok/s** (from 6-7);
  - 140V: ~14 + ~31 ms + kernels, so about **18-22 tok/s**.

  More where the SSD reads overlap the compute (prefetch), less if the expert kernels are slow. This is why P3
  matters on the 140V.

**Prompt (4K chunk).** Nearly every expert is used.
- **SSD reads:** ~8.2 GiB a chunk on the 125H, ~3.4 GiB on the 140V (against ~35 GiB with IQ3_S today).
- **Expert work:** ~9.7 T multiply-adds a chunk, plus decoding 121 G weights once per expert (P2).
- **Gain:** today's 164 tok/s (125H, 4K) includes the dense GEMMs and attention, which do not change, so the gain is
  smaller than for generation. No number until measured.

**Disk.** The expert file adds 25.87 GB next to the 58.5 GB GGUF. It is written once (a few minutes) and can be
deleted at any time (section 5.3).

## 5. Design

### 5.1 Types and metadata (host)

- **`src/gguf.h`:**
  - names and `ggml_block_info` for 144-151 (block 128; bytes 34 / 26 / 30 / 42 / 50 / 58 / 22 / 18);
  - `tensor_bytes` already checks `dims[0] % 128`.
  - The ids collide with nothing inferzero uses (AR4_128 has a private id).
- **`src/quants.h`:**
  - `dequant_row` for TQ, exactly as section 6 of the spec: the fp16 table, `d` in f32, one multiply.
  - `is_per32_type` true for TQ, so the K = 640 check of `engine_stream.h:336` lets the down rows through, but
    `padded_k` / `pad_small_block_rows` leave TQ rows unpadded.
  - TQ exempt from `raw_padded_sb_bytes`' rounding to 8 bytes (TQ kernels read 32-bit words only).
- **The codebook.**
  - The fp16 table from `src/tq_codebook.c` into a new `src/tq_codebook.h`, with its SHA-256 checked by a test.
  - An int8 copy made from it: one global scale `3.984375 / 127`, as Strata's `tq_lut_i8.cuh`. Strata measures
    0.85 % RMS of the codebook's spread, far below the trellis error.
  - Precise mode adds a second int8 table holding the remainder (section 5.6).
  - NOTICE gets the Apache-2.0 attribution.
- **Rotation metadata** (`engine_setup.h`, next to the PLE keys):
  - read and validate `prism.hadamard.*`: version 1, block size 128, the transform and axis strings, sign mode
    `explicit`, distinct widths, values ±1;
  - every listed tensor's width must have a vector;
  - mark per layer which expert matrices are rotated (all three in Gyro-S);
  - refuse the 8.4 keys and a missing or wrong `agention.trellis.state_bits`, with a message naming the key.
- **The sign vectors (3,200 values)** go to the GPU as a bit mask: 400 bytes in the per-type tables buffer (`tabs`)
  beside the int8 codebook (4 KiB).

### 5.2 The record: no padding

**As built (P1, 2026-11-18): superblocks with the scales first, the down rows in pairs.** Not the two planes below.

- **Superblocks.** Every pair of blocks (256 values) becomes `[d0 d1][qs0][qs1]`: 52 bytes (TQK6), 60 (TQK7). This
  is the "scales first" regrouping IQ4_NL's superblocks already have, but never rounded up to 8 bytes (`BBP = BB` for
  the trellis types). Every stream starts on a 4-byte boundary.
- **Down rows.** K = 640 is two superblocks and one block. Rows go in pairs, and each pair's two last blocks make one
  more superblock after both rows' whole ones.
- **Size.** Exactly the GGUF's bytes, as two planes would have been (`src/quants.h tq_raw_matrix`, `tq_raw_bytes`):
  1,049,600 bytes an expert, plus 0.29 % to round each record to 4 KiB.
- **Why this instead of two planes.** The kernels keep calling `vblock` on a superblock's address as they do for
  every other type.
  - Gate / up need no kernel change at all.
  - For the down rows, `decode.cl`'s `XR` / `XBASE` know the pairs (under `-DFV`), and the four call sites that reach
    a pair's last superblock take the row's own block through `TQ_IB` (`ib ^ 4` for an odd row). That macro is the
    plain index for every other type.

  The two planes would have needed new row addresses at every call site.

The design as planned, kept for the record:

The expert file (`zero/expert_store.h`) keeps gate | up | down in one record per (layer, expert), rounded to 4 KiB,
and `XCache` only sees record bytes, so the cache, the RAM tier and the prefetch need no change. Per TQ matrix of
`rows` x `nb` blocks the record holds:

```
d plane:  rows * nb * 2 bytes      fp16 scales, row-major (row r's nb scales together)
qs plane: rows * nb * 4K bytes     streams, row-major; K words per block, 32-bit aligned
```

- The bytes are the GGUF's, regrouped (the d of each block moved out), so it is lossless and costs nothing.
- Every stream starts on a 32-bit boundary for any `nb`, including the down rows' odd 5 blocks. The row stride is 140
  bytes for TQK7 down and 480 for TQK6 gate / up.
- The alternatives were weighed and dropped:
  - The GGUF's own block order: the streams sit at odd 2-byte offsets, so every word read straddles.
  - The current superblock regrouping: 52 -> 56 and 60 -> 64 bytes, plus the down rows padded to 768: +15 %.
  - A transposed tile layout for block reads: no existing kernel addresses it.
- In the kernels, a TQ build gets its own row addresses (`TQ_D(e, row, blk)`, `TQ_QS(e, row, blk)`) where `XR` /
  `XROW` / `wrow` compute them today:
  - `decode_moe.cl` `moe_gateup_q`, `moe_down_q`, `moe_rg`;
  - `decode.cl` `XR`.

  These are `#if IS_TQ` branches at a handful of call sites. Kernels of other types compile as before.
- **Builder** (`ExpertStore::build`): a TQ branch writes the two planes and records the type, K and plane offsets in
  `LayerInfo`. The file format version goes up, so an old file is rebuilt.
- **`tools/ref_forward.cpp` `pack_matrix`:** the inverse of the planes, for reading a record back (the reference
  reads Gyro's GGUF directly anyway).

**Considered, not chosen: streaming the records straight from the GGUF** (no 25.9 GB expert file).
- An expert's gate, up and down are three ranges at 32-byte alignment. Unbuffered reads need 4 KiB, so the reads
  would be buffered (double caching in RAM) or over-read and offset.
- The GPU would then have to decode the GGUF's 2-byte-aligned streams.
- Possible later as a disk-saving option; not worth its cost now.

### 5.3 Rotating the inputs

**Why the input and not the weights.** Unrotating the weights at load would need a decode, an unrotate and a
requantize, which is lossy and costs memory. Rotating the input costs one small transform per activation row, shared
by all experts that read it.

**The MoE input (2560 values per token).**
- The router (default mode: Q8_0 on `aq_`) and the shared expert read the **unrotated** int8 copy, as now. The
  routed gate and up read a **rotated** copy.
- The rotation goes into the two kernels that already quantize the FFN input:
  - `hc_up1 -DHC_UPQ` for T <= 8;
  - `hc_gate_mean_quant` for prompts.

  Both hold 256 values per sub-group, 16 per lane, in `quant_store16` (`ops.cl:38`). Under `-DTQ_ROT` each runs:
  1. Flip the signs from the bit mask.
  2. Transform: 4 register stages (`rot_regs` over 16 values) and 3 lane stages (`rot_lanes` limited to lanes
     `l ^ 1, 2, 4`). Each half sub-group holds one 128-block, so the 7 stages make H_128, unnormalized as in `rot.cl`.
  3. Quantize per 32 into `aqr_` / `ascr_`, with `1/sqrt(128)` folded into the scale.
- Cost: about 7 adds and 3 shuffles per value, and one extra int8 store.
- Precise mode's second pass (`Q2_AQ`) computes the remainder after the rotation, so it follows on its own.
- Memory: `aqr_` is M x 2560 bytes plus scales (10 MB for a 4K chunk), transient.

**The down input (640 values per token and expert).**
- `moe_quant` (`moe.cl:259`) quantizes `h` per 256-block with 16 values per lane, the same layout (lane l holds
  values 16l .. 16l + 15, so lanes 0-7 and 8-15 each hold one 128-block). The same `-DTQ_ROT` path uses the 640-wide
  signs.
- At `SG` 8 one 128-block fills the sub-group, and the 3 lane stages span all of it.
- Columns 640..767 of the `h` stride are zero and stay zero, since a zero 128-block rotates to zero.

`rot.cl` is reused, with an explicit sign vector instead of `H8_D`'s hash (`-DTQ_SIGNS`). Today it serves only the
dense H8 GEMMs, which exclude Flash Next (`engine_h8.h:21-23`), so this is new use, not a change.

### 5.4 The decoder: `tq_decode32` (decode.cl, shared by every MoE kernel)

Input:
- the row's d plane and qs plane;
- block `b`;
- sub-block `j` (0..3, weights 32j .. 32j+31 = steps 8j .. 8j+7);
- the int8 codebook in local memory (`kt` / `lgrid`, 1,024 words).

Output: `uint w[8]` (packed int8x4: weights 4t .. 4t+3 = bytes of `CB8[a] | CB8[b] << 16`) and the scale
`d * 3.984375/127` (one per 32, the `PER32` form).

```
base = (24 - 8j) * K                    // bit where step 8j+7's window starts
q0..q2 = qs[(base>>5) + 0..2 mod K]     // three words cover 7K + 16 <= 65 bits at any offset
w0, w1 = the 64 bits from bit (base & 31) of q0:q1:q2   // one funnel shift pair, once per sub-block
for k = 0..7 (step 8j + k; unrolled, bit positions are constants):
    s  = 15 bits of w0:w1 at (7 - k) * K   // 1-3 ops; the 15-bit extract replaces the mask
    x  = s * 0x9E3779B1u                   // s fits 16 bits: check that IGC emits one 32x16 mul
    w[k] = CB8[x >> 21] | (CB8[(x >> 10) & 2047] << 16)
```

- About 6 operations once per sub-block plus about 9 per step, and 16 local-memory reads per 32 weights.
- The wrap at step 0 is covered: the three words are read modulo K.
- The same function serves every TQ rate. K is a compile-time constant from `-DQT`; TQ2_T (K = 8) gets a cheaper
  byte-aligned state; TQP (V = 2) uses only point a.

Where it plugs in:
- `vblock` (the `MOE_T1` / T 2..8 kernels): the 8 lanes of a superblock map to `ib = 4 * (block & 1) + j`, one
  sub-block each. That is the mapping `moe_gateup_q` uses today.
- `decode32` (`moe_rg`).
- The scales come back as `sc0 = sc1 = 1`, `dmin = 0`, so `moe_term` and the `PER32` epilogues stay as they are.

### 5.5 The kernels per path

| Path | P1 (correct, shared kernels) | Later |
|---|---|---|
| Decoding, 1 token: gate + up | `moe_gateup_q -DMOE_T1 -DQT=145`, rotated `aqr_` | P3: `moe_gateup_tq1`, below |
| Decoding, 1 token: down | `moe_down_q -DMOE_T1 -DQT=146 -DFV=640` (DN_PACK: 2 superblocks + the 5th block's 4 sub-blocks spread over lanes, as for IQ4_NL) | P3 |
| 2-8 tokens (MTP, DFlash, batches) | the same kernels at TM 2 / 4 / 8 | P3: the whole-block kernel with up to 8 token rows |
| Prompt, gate/up and down | `moe_rg` (`RG_SC32`, `PER32`), DP4a on the 125H, `-DRG_XMX` on the 140V | P2: `moe_rg_tq`, below |
| Precise mode | the `Q2F` variants, unchanged; weights through the remainder table (5.6) | |
| Left out | `ARC_MOE_GEMM_PAD` (decodes gate/up into W8 scratch: an expansion): TQ is not added to `moe_gemm_part_ok` | |

**P2, `moe_rg_tq`: decode each weight once per expert, not once per 16-token tile.**
- **Today.** `moe_rg` (one lane per weight row, 16 rows per sub-group) re-decodes a row's superblocks for every tile
  of `RG_TM` = 16 tokens. An expert of a 4K chunk has ~80 tokens on average and some have hundreds, so each weight is
  decoded about 5 times.
- **Cost with DP4a.** That is acceptable for IQ types (a few operations a weight). For TQ, the ~2.5 operations a
  weight of decoding against 16 tokens x 1/4 DP4a = 4 a weight makes the decode ~40 % of the kernel.
- **Cost with XMX.** The DPAS does the multiply-adds of 8 tokens in one instruction, so the decode is nearly
  everything.
- **The swap.**
  1. For each 64-value chunk: decode once into `lo[8]` / `hi[8]` (the DPAS B operand as it is: lane = column = weight
     row, one step = one VNNI word).
  2. Loop over the expert's tokens in groups of 8 (DPAS row groups) or 4 (DP4a), up to `RG_TMX` = 64 tokens kept as
     float sums in registers (64 per lane with 256 GRF).
  3. The rest of the tokens in a second pass.
- **Result:** decoding falls below 10 % of the work, with the same arithmetic per token as now. The DPAS vs DP4a
  check at first use (`engine_moe_xw.h`) applies unchanged, since the integer sums are exact either way.
- **Activation scales stay per 32**, the existing PER32 epilogue: one int-to-float and two fma per 32 values per
  token, as in `moe_rg`'s `PER32` branch today. One scale per 128 (the Hadamard block) would save 3 of 4
  conversions; it is an option to measure in P2.

**P3, `moe_gateup_tq1` / `moe_down_tq1`: one token, a whole block per lane.**
- **Mapping.** Lane = output row, 16 rows per sub-group. Each lane decodes its row's blocks one after another, all 32
  steps:
  - the K words of a block are read once (6-7 32-bit loads per 128 weights);
  - every state is a constant-position bit extract;
  - the activations (int8, shared by all lanes) are read with block reads and broadcast with constant lane indices.
- **Gate + up fused per lane:** the lane computes both rows' sums and writes `silu(g) * u` directly, as
  `moe_gateup_q`'s epilogue does today.
- **Down:** 5 blocks per lane, no tail case.
- **Xe2 only (140V, B-series), a 128 KiB state table** in local memory (Xe2 has 128 KiB per work-group: clinfo on the
  140V):
  - entry s = the 4 int8 weights of state s;
  - one lookup per step instead of two, and no multiply or index arithmetic: ~5 operations per 4 weights instead
    of ~10.
- **Its cost:** one work-group of 1,024 lanes per Xe-core (persistent, looping over the layer's (expert, row-tile)
  items) and 128 KiB filled per Xe-core per launch from L3 (1 MiB per launch on the 140V, ~2-5 µs, 96 launches a
  token).
- **Whether it pays** depends on the local-memory gather rate (section 6) and is decided by the micro-benchmark first.

### 5.6 Precision

- **Exact reference.** `tools/ref_forward.cpp` dequantizes TQ exactly as the spec does (the fp16 codebook, f32
  multiply) and unrotates each listed row in f32 (`w = s ⊙ H w'`), so `expert_mv` is unchanged. The KL against it
  measures everything the engine does differently:
  - the int8 codebook;
  - int8 activations;
  - the transform's rounding.
- **Default mode:**
  - weights: the int8 codebook (0.85 % RMS);
  - activations: one int8 pass, after the rotation (the rotation makes them more Gaussian, which suits per-32 int8).
- **Precise mode (`--precise`, `Q2F`):**
  - activations: the existing two passes;
  - weights: a second int8 table holding `round((CB - CB8 * c) / c2)`, giving ~15-bit codebook values (two DP4a per
    word, a 4 KiB table more). Within ±6e-5 of the fp16 points, closer than fp16's own spacing above |0.12|.
- **Targets** (AGENTS.md; the newer ones in [arc-plan-2026-11-17.md](arc-plan-2026-11-17.md)): KL <= 0.015 in precise
  mode, default mode up to ~0.02 (target 0.01), same top token >= 98 %.
- **The file's own quality** is a separate matter: its KL against the BF16 model is 0.40 on the model card. inferzero's
  KL rule compares the engine with the same file's exact decode, not with the original model.

### 5.7 Choices per GPU

(See section 6 for the hardware figures these rest on.)

| | 140V (Xe2-LPG) | 125H (Xe-LPG) | B-series (Xe2-HPG) | Alchemist (Xe-HPG) |
|---|---|---|---|---|
| Sub-group | 16 (Xe2 has no 8-lane sub-groups) | 16, as the MoE kernels today | 16 | 16 (8 for its XMX tiles, as `p140_`) |
| Codebook | int8 in local memory (4 KiB); P3 candidates: 128 KiB state table, or the table replicated per bank (64 / 128 KiB) | int8 in local memory (4 KiB); P3 candidate: 8 copies (64 KiB, the whole work-group limit) | as the 140V | int8 in local memory |
| State multiply | native 32 x 32 | the 32 x 16 form or two 16 x 16 products (32 x 32 is emulated) | native | as the 125H |
| Prompt products | DPAS int8 (`RG_XMX` / `moe_rg_tq`), B = decoded words | DP4a | DPAS | DPAS, 8-lane |
| Registers | 256 GRF for `moe_rg_tq` | 256 GRF where it spills less (measure) | 256 | 256 |

The P1 kernels compile as today for every GPU kind. The XMX variants and the state table are switched per GPU kind in
`zero/xe2/engine_xe2.h`, with their switches documented in [xe2-tuning.md](xe2-tuning.md).

## 6. Intel GPU figures behind the kernel choices

Intel has published no Programmer's Reference Manual for Xe2 (an Intel forum thread of 2025-08 says so). The figures
below come from:
- Intel's oneAPI GPU Optimization Guide and the Khronos extension specifications;
- the Intel Graphics Compiler's source (IGC);
- third-party measurements, marked (M).

No primary per-instruction throughput tables exist for integer multiply, shifts or bitfield extract. Those are left
to the micro-benchmark of P3.

| | Arc 140V (Xe2-LPG) | 125H (Xe-LPG) | B580 (Xe2-HPG) | Alchemist (Xe-HPG) |
|---|---|---|---|---|
| Xe-cores x vector engines, threads | 8 x 8, 8 each (512) [1] | 7 x 16, 8 each [1][14] | 20 x 8 [1] | 16 per Xe-core [3] |
| Register | 64 B, 128 or 256 per thread [1] | 32 B, 128 or 256 [1] | 64 B [1] | 32 B [3] |
| Sub-groups | 16, 32 (no 8) [1][4] | 8, 16, 32 [1] | 16, 32 | 8, 16, 32 |
| Dwords per lane at sub-group 16 | 128 (256 with large GRF) | 64 (128) | 128 | 64 |
| Local memory per work-group | **128 KiB** (Xe-core: L1 192 KB, SLM 128 KB) [1] | **64 KiB** (Xe-core 128 KB, ~96 usable (M) [16]) | 128 KiB [1] | up to 128 KB of 192 KB L1 [3] |
| Local memory bandwidth | ~as Meteor Lake (M) [17] | ~128 B/clk per Xe-core (M) [16] | | < 256 B/clk L1 (M) [18] |
| 32 x 32 integer multiply | native [4] | **emulated** (`noNativeDwordMulSupport`: MTL, DG2, ARL) [4] | native | emulated |
| 64-bit integers | partly native [4] | **none, emulated** [4] | partly | none |
| DP4a | yes | yes [4] | yes | yes |
| XMX / DPAS | 16-lane, depth 8, int8 K = 32 [6][7]; 4096 int8 ops/clk per Xe-core, 64 TOPS [15] | **no** (IGC excludes Meteor Lake) [4] | 16-lane | **8-lane**, N = 8 [6][7] |
| 2D block reads | yes [8] | no | yes | no |
| Memory peak / measured | 136.5 GB/s (LPDDR5X-8533); GPU bandwidth unconfirmed [15][27] | 119.5 GB/s (LPDDR5X-7467); a 155H reached 78 % of peak (M) [19]; ~75 GB/s on the test laptop (QUEUE.md) | 456 GB/s | 560 GB/s (A770) |
| Integer multiply-add vs FP32 FMA | ~1/3 (256V: 1,281 GIOPS vs 3,954 GFLOPS (M)) [20] | ~1/3.5 (155H: 1.31 TIOPS vs 4.56 TFLOPS; int24 no faster (M)) [19] | | |

What follows for the decoder:

- **Local memory has 16 banks of 4 bytes.** "64 consecutive bytes are stored in 16 consecutive banks"; different
  addresses in one bank are served one after another [10].
  - The int8 codebook is 2 bytes a point, so 2 points per bank word. Sixteen lanes reading random points put ~3 on
    the busiest bank: a gather costs ~3 cycles, not 1.
  - Two gathers per 4 weights make this the decoder's main cost on every target.
  - **Ways out**, which the P3 micro-benchmark measures:
    1. Replicate the table per bank (point e of lane l at word `e * 16 + l`): no conflicts, but 16 x 2,048 x 4 B =
       128 KiB, only on Xe2. Eight copies (lanes l and l + 8 share a bank, at most 2-way) take 64 KiB: Xe2, or the
       125H's whole work-group limit.
    2. The full state table, 32,768 x 4 int8 = 128 KiB (Xe2 only): one gather per step instead of two, with
       conflicts, and no multiply or index arithmetic.
    3. Plain 4 KiB table: works everywhere, the P1 choice.
- **The multiply.** `s * 0x9E3779B1` is one native instruction on Xe2. On the 125H and Alchemist a 32 x 32 multiply
  is emulated (mul + mach). The state fits 15 bits, so two forms avoid the emulation:
  - the 32 x 16 form, with the state typed `ushort`. The compiler is assumed to emit one instruction for it; check
    with `ocloc -device mtl` that it does.
  - two 16 x 16 products: `s * 0x79B1 + ((s * 0x9E37) << 16)`, exact since the products stay below 2^31.

  Never 64-bit shifts or windows (Strata's SYCL decoder uses a 64-bit window; that is emulated on the 125H). The
  decoder's 96-bit window is three 32-bit words with funnel shifts.
- **ALU budget, decoding one token.**
  - **125H:** ~2.0 T integer operations/s against ~80 GB/s at ~1.7 bits per weight leaves ~5-6 operations per
    weight before the ALUs bound it. The decoder's ~2.5 a weight fits.
  - **140V:** ~136 GB/s leaves ~4 a weight. The integer rate is unconfirmed, so the state table's ~1.3 a weight is
    worth its complexity there.
- **Registers.**
  - At sub-group 16 a lane has 128 dwords on Xe2 but only 64 on the 125H. `moe_rg_tq`'s 64 float sums per lane need
    large GRF on the 125H (128 dwords, half the threads); on Xe2 they fit the default.
  - Dynamically indexed private arrays spill [13]. Every per-step index in the decoder must be a compile-time
    constant after unrolling; this is why the bit positions are constants per step.
- **Layout.** Separate scales from the streams, with 32-bit aligned contiguous loads:
  - llama.cpp's SYCL "reorder" layout does this and measured +21-87 % token generation on Meteor Lake, Arrow Lake H
    and the A770 [21];
  - this is section 5.2's two planes.
- **XMX.**
  - 16-lane int8 DPAS on the 140V and Battlemage: the decoded words are its B operand as they are.
  - 8-lane on Alchemist and the 140T: half a 16-row tile per DPAS, as inferzero's `p140_` kernels do.
  - None on the 125H, so DP4a; packed fp16 is half DP4a's rate and gains nothing for int8 data.

Sources: [1] oneAPI GPU Optimization Guide, Xe architecture
https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html ·
[3] Xe-HPG introduction https://www.intel.com/content/www/us/en/developer/articles/technical/introduction-to-the-xe-hpg-architecture.html ·
[4] IGC Platform.hpp https://github.com/intel/intel-graphics-compiler/blob/master/IGC/Compiler/CISACodeGen/Platform.hpp ·
[6] IGC vISA DPAS https://github.com/intel/intel-graphics-compiler/blob/master/documentation/visa/instructions/DPAS.md ·
[7] https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html ·
[8] https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_2d_block_io.html ·
[10] guide, Shared Local Memory https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/shared-local-memory.html ·
[13] guide, register spills https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-0/registerization-and-avoiding-register-spills.html ·
[14] ark 125H https://www.intel.com/content/www/us/en/products/sku/236848/intel-core-ultra-5-processor-125h-18m-cache-up-to-4-50-ghz/specifications.html ·
[15] ark 258V https://www.intel.com/content/www/us/en/products/sku/240957/intel-core-ultra-7-processor-258v-12m-cache-up-to-4-80-ghz/specifications.html ·
[16] Chips and Cheese, Meteor Lake iGPU https://chipsandcheese.com/2024/04/08/intels-ambitious-meteor-lake-igpu/ ·
[17] Chips and Cheese, Lunar Lake iGPU https://chipsandcheese.com/p/lunar-lakes-igpu-debut-of-intels ·
[18] Chips and Cheese, Battlemage https://chipsandcheese.com/p/intels-battlemage-architecture ·
[19] OpenBenchmarking, 155H https://openbenchmarking.org/result/2409286-NE-METEORLAK49 ·
[20] OpenBenchmarking, 256V https://openbenchmarking.org/result/2411256-NE-GPUCOMPUT81 ·
[21] llama.cpp SYCL backend https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md ·
[27] Tom's Hardware, Lunar Lake GPU https://tomshardware.com/pc-components/gpus/we-benchmarked-intels-lunar-lake-gpu-with-core-ultra-9-drivers-still-holding-back-arc-graphics-140v-performance

## 7. Tests

1. **CPU decode, bit for bit, against the spec** (`tests/test_tq.cpp`, P0):
   - the worked examples of `SPEC.md` section 10 (TQK4, TQ2_T, TQP5);
   - the bit-level definition of the states and the trellis relation between steps (sections 3.2-3.4);
   - 4,096 random blocks of every type against `agention-gyro`'s `tq_dequantize_row`. Fingerprints (FNV-1a of the
     output bits) were made once by a driver built against its sources, so no third-party code is in the repository.
     The same is done for its rotation.
   - the codebook's SHA-256 and the int8 copy's error;
   - the rotation keys, each case of section 8.3 refused or read, on small GGUF files written to %TEMP%.
2. **GPU decode against CPU:** `tq_decode32` and the whole-block decoder on random blocks give the CPU's int8-codebook
   words bit for bit, for every TQ type and sub-block, including the wrap at step 0.
3. **Rotation:** the GPU transform against a dense H_128 on random rows; `w' · x' = w · x`.
4. **Bit for bit where meant to be:**
   - DPAS against DP4a per type (the existing first-use check);
   - `moe_rg_tq` against `moe_rg` on TQ (same integer sums, same fma order);
   - every other model's logits unchanged (`runz --dump-logits` before and after on Qwen3.5 4B and on Flash Next
     IQ3_S): the TQ code is behind `-DQT` branches and new switches.
5. **KL:** `runz --kl-ref` against `ref_forward`, default and precise, on the 363-token README text and a 3.5K prompt
   (as in [flash-next-spec.md](flash-next-spec.md)), on the 140V and the 125H.
6. **Speed:** the rows of `docs/before-after.md` (generation with and without MTP, 4K prompt; per-kernel `ARC_PROF`
   times), measured the same way before and after each phase.
7. **Saved references (2026-11-20, the 140V; `tests/data`, the `.bin` files git-ignored, the ids file small enough
   to commit)**. They let a later build (after a rebase, say) be checked without the f32 reference's 12 minutes.

   | File | What it is |
   |---|---|
   | `ref_gyro_s_363_ids.txt` | 363 token ids: the first 1,500 bytes of README.md, tokenized |
   | `ref_gyro_s_363_all.bin` | `tools/ref_forward`'s f32 log-probs at every position (`REF_ALL=1`), 360 MB |
   | `gyro_s_363_logits_n32.bin` | the GPU's logits, the prompt's last position + 32 greedy steps (`runz --dump-logits`), SHA-256 `705595642FC89A050560A7B01053004F3B8D117F1C6BD0F7835434E0C8E73956` |
   | `gyro_s_363_logits_n32_hcf32.bin` | the same with main's mixer rows of 2026-11-19 (F32 for this file, below), SHA-256 `319E2C95FC63A925F1979E0B48142393D5C9542B63EF71ADD15587578245F84D`; history only, no switch gives these rows now |
   | `ref_gyro_s_prose3584_from3328.bin` | `tools/ref_forward`'s f32 log-probs on `bench/prompts/qwen-prose-3584.ids.txt`, positions 3,328-3,583 only (`REF_ALL=1 REF_ALL_FROM=3328`), 254 MB; 5 hours on the 140V's CPU |
   | `bench/prompts/refs/gyro-s-prose3584.izkl` | its compact form (1 MB, committed: the top 512 log-probs a position; KL ~2.5 % low) |
   | `ref_gyro_s_cpp561_ids.txt` | 561 token ids of C++ (2026-11-25): 1,500 bytes of `zero/engine_drafters.h` from `copy_lookup` on, tokenized |
   | `ref_gyro_s_cpp561_all.bin` | `tools/ref_forward`'s f32 log-probs at every position of it (`REF_ALL=1`), 557 MB; 25 minutes on the 140V's CPU |

   **The mixer rows.** Main's commit 142d1fb (2026-11-19) keeps Flash Next's mixer rows as the file has them
   (`ARC_FN_HCBF16`, on by default), in F32 where they are not exact in BF16. Gyro-S stores them in Q6_K / Q8_0, so
   they became F32: 4-5x the file's bytes. Since 2026-11-20 a file whose mixer rows are quantized gets them as Q8_0
   again, as before 142d1fb (`engine_load.h` `hc_exact_rows`; precise mode still keeps them exact). The default
   therefore gives `gyro_s_363_logits_n32.bin` again. The file's own rows on the GPU were tried too: they matched the
   F32 rows bit for bit but kept their slow prompts (docs/before-after.md, 11-20).

   **KL (needs the model, about 45 s each):** run

   ```
   runz <Gyro-S.gguf> --tokens-file tests\data\ref_gyro_s_363_ids.txt --n 4 --kl-ref tests\data\ref_gyro_s_363_all.bin [--kl-decode]
   ```

   - **Expected:** prompt 0.01323 (top token 346 / 363; 0.01211 / 348 with `ARC_FN_RG_GU=0`, the per-tile gate / up
     before 2026-11-21); generation (`--kl-decode`) 0.01123 (346 / 363), with the mixer's fused quantization on or off.
   - **For comparison, the F32 rows:** prompt 0.01257 (344 / 363); generation 0.01048 (349 / 363); one run before
     the `ARC_XSPLIT` fix (below) gave 0.01263.

   **KL on the long prompt (about a minute each):** set `ARC_KL_FROM=3328` (`ARC_KL_FLIPS=1` lists the
   positions where the top token differs), then run

   ```
   runz <Gyro-S.gguf> --tokens-file bench\prompts\qwen-prose-3584.ids.txt --n 4 --kl-ref tests\data\ref_gyro_s_prose3584_from3328.bin [--kl-decode]
   ```

   - **Expected:** prompt 0.00782 (top token 243 / 256, max 0.112; with `ARC_FN_RG_GU=0` 0.00717); generation 0.00763
     (243 / 256, max 0.263). With the compact reference (`bench\prompts\refs\gyro-s-prose3584.izkl`): prompt 0.00765
     (0.00699 with `ARC_FN_RG_GU=0`).
   - **For comparison, exact rows** (a temporary build, 2026-11-20): 0.00633 (246 / 256) / 0.00681 (245 / 256). The
     IQ3_S file: 0.0105 with Q8_0 rows, 0.0091 with its exact BF16 rows.
   - **2026-11-25:** prompt 0.00681 (247 / 256): lower than the 0.00782 above, from a change since 11-21 not yet
     traced; the 363-token text still gives 0.01323.

   **KL on C++ (about a minute):** run

   ```
   runz <Gyro-S.gguf> --tokens-file tests\data\ref_gyro_s_cpp561_ids.txt --n 4 --kl-ref tests\data\ref_gyro_s_cpp561_all.bin
   ```

   - **Expected (2026-11-25):** prompt 0.01744 (top token 532 / 561, max 0.360); with `ARC_RG_S128=1` 0.01841 (531 / 561).
     Above the general 0.015, within the ~0.05 that fast mode may reach on code.

   **Bit for bit** (the expert cache's size does not matter, nor, since the fix below, `ARC_XSPLIT`): run

   ```
   runz <Gyro-S.gguf> --tokens-file tests\data\ref_gyro_s_363_ids.txt --n 32 --dump-logits <file>
   ```

   The file's SHA-256 must equal `19FA13FC9F9EC12057320FBA6F22B17C343C745F14BC64B3B1345C8A41A8D5EE` (since
   2026-11-21: the prompt's gate / up through `moe_rg`), or with `ARC_FN_RG_GU=0` `gyro_s_363_logits_n32.bin`'s,
   wherever nothing was meant to change Gyro's arithmetic. After the rebase onto main (2026-11-20) it matched: the expert file rebuilt through main's batched
   reads was byte for byte the old one, and the Q8_0-row logits were the saved ones.

   **Run-to-run differences, both fixed.** Flash Next's single-token steps did not repeat run to run in two places,
   neither in Gyro's code:
   - **The mixer's fused quantization** (`hc_up1 -DHC_UPQ`, 2026-11-18). Its last-arriving work-group read the
     others' values after work-group-scope fences only. Fixed with device-scope fences by b01e354 of main: with the
     Q8_0 rows, three runs with it on matched each other and `ARC_HC_UPQ=0` bit for bit (2026-11-20). With F32 or
     BF16 rows it is not used.
   - **`ARC_XSPLIT`** (cached experts' kernels first, the streamed ones after; QUEUE F30). The missed experts' new
     addresses were written into the layer's expert table while the cached experts' kernels, which had just read
     that row, were running, and the GPU could keep the row's old copy for the missed experts' kernels: an expert's
     old address, a slot holding another expert by then. Fixed 2026-11-20 (`XCache::ensure_slots`, CHANGELOG): the
     row is final before the first kernel reads it, and the split gives `ARC_XSPLIT=0`'s logits byte for byte.
   - **Testing the split needs misses.** The expert file's `.lru` restores the cache order, so after one run with a
     large cache the next ones have almost no misses and never split. Use a small cache (`ARC_XCACHE_GB=4`), or copy
     a saved `.lru` back before each run.

## 8. Order of work

| Phase | Work | Done when |
|---|---|---|
| P0 ✅ 2026-11-18 | `gguf.h` types 144-151 (`ggml_is_tq`, `ggml_tq_bits`, `ggml_tq_steps`); `src/tq_codebook.h` (generated, SHA-256 checked); `quants.h` `tq_state`, `tq_point`, `tq_dequant_row` (in `dequant_row`), `tq_codebook_i8` (RMS error 0.85 %); `src/tq_rotation.h` (`TqRotation::read`, `tq_check_file`, `tq_rotate` / `tq_unrotate`); `gguf_dump` prints the rotation; the engine and the model list refuse TQ experts with a message (`engine_stream.h`, `server_catalog.h`); tests 1 | `test_tq` passes; other models' logits unchanged |
| P1a 🔨 | `ref_forward`: TQ decode (P0) and the rotated experts' input rotated once per call (`expert_mv`, `ROT`); `tq_check_file` | built; not yet run on the model |
| P1b ✅ | expert file: `expert_part_bytes` / `tq_raw_matrix` in `ExpertStore` (layout and build); `XCache` unchanged; format version unchanged (other models' expert files stay valid) | `test_tq_gpu`: `tq_unraw_matrix` gives the GGUF's bytes back |
| P1c ✅ | `moe.cl` `tq_rot_quant` (`-DTQ_RQ`: from `hco_` into `aqr_` / `ascr_`, a kernel of its own instead of changes to the mixer kernels) and `moe_quant -DTQ_ROT`; the sign bits uploaded by `tq_setup` | `test_tq_gpu`: every int8 value the CPU's; scales within an ulp (OpenCL's division) |
| P1d ✅ | `decode.cl` `tq_words` in `vblock` / `decode32` (codebook at `TAB_TQ` 8488 in `tabs`), `XR` / `XBASE` / `TQ_IB` for the down rows' pairs; `moe_rg` with `RG_VB`; engine: `tq_setup` (Flash Next, one GPU, default mode, the rotation keys), `ARC_GYRO=1`, `engine_moe.h` (rotation, `aqr_`, `-DTQ_ROT`, `-DFV` for `moe_rg`) | `test_tq_gpu`: every type decoded bit for bit; `moe_gateup_q` / `moe_down_q` (one token, tiles) and `moe_rg` within 1 % of the tolerance against double; other models' kernels the same binaries (118 programs) and Gemma 4 12B's logits unchanged |
| P1e ✅ 2026-11-20 | with the file: `test_tq` on it, the expert file (25.9 GB), the first generation (`ARC_GYRO=1`), `ref_forward` and `runz --kl-ref` (363-token text, 3.5K prompt) on the 140V (and the 125H), Gyro's MTP draft; then `ARC_GYRO` off by default | **2026-11-20, 140V:** the file's SHA-256 as published; `test_tq` reads it; correct text; KL 0.0121 prompt / 0.0112 decode (363 tokens; decode 0.0158 with Flash Next's racy `HC_UPQ` on, section 7); 2048-token prompt 223-236 tok/s, generation median 12.3 tok/s (8 GiB cache); MTP with the repository's draft head: the same tokens as plain decoding, 83-91 % accepted, +18 % (code) / +28 % (a repetitive text) at a 5 GiB cache. After a restart (the shared-memory override applied): caches of 14 and 16.7 GiB run. The 3.5K prompt (3,584 tokens of prose, the last 256 positions): KL 0.0072 prompt / 0.0076 generation, section 7. The server: `--ctx auto --mtp` 131,072 tokens, chat, streaming, tool calls and prefix reuse (CHANGELOG). The 125H dropped (the 140V is the target). `ARC_GYRO` on by default since 2026-11-20 |
| P2 | `moe_rg_tq` (DP4a and DPAS), the 125H and 140V prompt paths; precise mode's remainder table | prompt speed measured; bit for bit against `moe_rg` |
| P3 | micro-benchmark (bench/): local-memory vs constant table, gather rate, state table on Xe2; then `moe_*_tq1` and the state table where they win | generation measured against P1 |
| P4 | docs (models.md, xe2-tuning.md), CHANGELOG, before-after rows, the catalog entry (`scripts/model-catalog.ps1`, its SHA-256) | |

Cheap extras once P1 works:
- Gyro-M (TQ2_T: the same code with K = 8, the easiest states);
- Gyro-L / the pair trellis (TQP, one point per step);
- `-noPLE` files with a separate table (`--ple FILE`, as llama.cpp's fork and Strata's `--ple-gguf`).

## 9. Risks and open questions

- **The local-memory gather rate may bound decoding one token.** Two lookups per 4 weights at random addresses into
  16 banks (~3 cycles a gather).
  - **Estimate:** ~10 lanes served per cycle per Xe-core gives ~8 ms of expert decode per token on either laptop,
    beside ~45 ms (140V) to ~85 ms (125H) of everything else. Visible, not dominant.
  - **Xe2:** the state table or a per-bank copy halves that.
  - **125H:** the 8-copy table at the 64 KiB limit, if occupancy allows; otherwise overlap the lookups with the
    stream loads.
  - P3 measures before choosing.
- **Int8 codebook accuracy in default mode:** expected small, to be measured. Strata gives the int8 codebook's error
  as 0.85 % RMS of the codebook's spread, and its int8 expert path for the IQ types measured a mean KL of 2e-4 against
  its FP16 path. Strata published no KL for its trellis path. Fallback: the remainder table in default mode too.
- **The two-plane layout touches the address computation** of three kernels (moe_gateup_q, moe_down_q, moe_rg). They
  are `#if IS_TQ` branches; other types must stay bit-identical (test 4).
- **The 128 KiB local-memory kernel** must be checked under Level Zero on the 140V (the device reports 128 KiB per
  work-group). A persistent 1,024-lane work-group per Xe-core also changes how the MoE launches are split.
- **Disk:** 25.9 GB for the expert file. Section 5.2 explains why not to stream from the GGUF now.
- **License:** the codebook and the reference decoder are Apache 2.0 (agention-gyro): a NOTICE entry, as for ggml's
  tables. The released files are under the Qwen Community License 1.0 (the model, not inferzero's code).

## 10. Sources

- Gyro specification 1.1, reference decoder and tests: https://gitlab.com/agentionai-group/agention-gyro (commit
  587a526, 2026-10-24).
- The model card and files: https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF (revision 8efdc41,
  2026-11-18).
- Strata (MIT; the pinned file, its SYCL trellis dot `sycl/src/kernels/cuda/iq_kernels.dp.cpp:840-916`, the int8
  codebook `src/kernels/cuda/tq_lut_i8.cuh`, measurements on an A750 in `docs/INTEL.md`):
  https://github.com/Niko1221/Strata (commit c775728, 2026-11-16).
- QTIP: Tseng et al., "QTIP: Quantization with Trellises and Incoherence Processing", 2024.
- inferzero's own code as cited (paths and lines at commit d65ceb5).
