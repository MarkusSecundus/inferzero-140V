# Neutrino-2 on an RX 580 8 GB with Vulkan: a handout for the implementer

You are to write a Vulkan compute engine that runs **Neutrino-2** (Fermion Research's compressed Inkling 2 Mini) on an
**AMD RX 580 8 GB**, alone on that card (the display is on another GPU). This repository, inferzero, already runs the
model on Intel Arc GPUs through Level Zero. It is your reference for the formats, the network and the checks. Its GPU
kernels are not portable: they use Intel's sub-group block reads, inline vISA and matrix units, none of which this card
has.

Written 2026-12-25. Every number says where it comes from:

- **[measured]**: on the Arc 140V laptop, or on the CPU, in this repository's runs;
- **[computed]**: from the model file's shapes and sizes;
- **[source]**: read in a driver's source or a published measurement, named there;
- **[expected]**: an estimate or general knowledge of the hardware. **Nobody has run anything of this on an RX 580.**
  Check these first, and trust your measurement over this page.

## 1. The goal

| | RX 580, after tuning [expected] | Arc 140V now [measured] |
|---|---|---|
| Generation, short context | 28 - 45 tok/s | 44 - 46 |
| Generation with the draft head, C++ code | 40 - 60 | 78 - 83 |
| Prompt | 150 - 300 | ~955 (it has matrix units) |
| Largest context | 131,072 tokens (the trained length) | the same |

A first correct version at 10 - 20 tok/s is a good milestone. **Order of priority: correct, then the context fits, then
generation speed, then the draft head, then prompt speed.** An engine that is fast and slightly wrong costs more time
than any other mistake here.

## 2. What you should have received

Ask for whatever is missing. The model files and the golden data are not in the repository.

| | |
|---|---|
| this repository | the reference. [neutrino2.md](neutrino2.md) is the page to read first, [neutrino2-log.md](neutrino2-log.md) says what was tried and why |
| `Neutrino-2.gguf` | 4.80 GB, layout 3, made by `tools/convert_neutrino.cpp` |
| `Neutrino-2-draft.gguf` | 0.14 GB, the draft head |
| `golden/` | reference data from the f32 CPU implementation, section 11 (~590 MB; the 12-token set, 51 MB, is enough to start) |

**Read in this order:**

| File | For |
|---|---|
| [neutrino2.md](neutrino2.md), "The codes" and "The GGUF" | the weight formats and every tensor |
| `src/neutrino.h` | the CPU decoder, 300 lines: every format as code. Your kernels must agree with it |
| `tools/ref_inkling2.h` | the whole network in f32, 500 lines, without any optimization. **The authority on the graph** |
| `zero/engine_ntdraft.h` | the draft head: `ntd_draft` and `ntd_commit` are the plain form, the `_fast` ones the tuned |
| `zero/kernels/neutrino_a.cl` | the K / V cache formats and the attention |
| `zero/engine_neutrino.h`, `zero/kernels/neutrino.cl` | how the steps are fused and in what order they run. Read for ideas |
| `src/tokenizer.h`, `src/chat_inkling.h` | tokenizer and chat format (section 10 has a correction to the second) |
| `src/gguf.h` | a GGUF reader you may reuse |

Another implementation exists: [danslo/neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan) (MIT), patches for
llama.cpp with Vulkan shaders, tuned on a Radeon 8060S. It is worth reading, and for a first number worth trying: its
expert operation is offered to the GPU only when `integer_dot_product` is set, which llama.cpp does not set on this
card. The shaders use `dotPacked4x8EXT`, which the Linux driver supports by emulation (section 3), so taking that
condition out should give a slow but working start [expected].

## 3. The card

| Property | Value | |
|---|---|---|
| Compute units | 36, each 4 SIMDs of 16 lanes; a sub-group is always 64 lanes | [source] Mesa: min = max = 64 on this generation |
| Arithmetic | 2,304 lanes x 1.34 GHz = 3.09 T simple operations/s | [computed] |
| Memory | 256 GB/s peak; ~150 GB/s reached by llama.cpp | [computed] from 39.3 tok/s with a 3.8 GB model, [its speed thread](https://github.com/ggml-org/llama.cpp/discussions/10879) |
| Local memory | 64 KB a compute unit, 32 banks of 4 bytes | [source] `maxComputeSharedMemorySize` 65536 |
| Caches | L1 16 KB a compute unit, L2 2 MB | [expected] |
| Video memory | heaps of 7.75 GiB + 256 MiB; plan for 7.3 GiB in all | [source] an RX 580 `vulkaninfo` with the AMDVLK driver |
| int8 dot product | **not accelerated**; with Mesa the extension exists and is emulated | [source] Mesa `ac_gpu_info.c` |
| 16-bit floats in shaders | **no** (`shaderFloat16` false) in Mesa and in that AMDVLK dump | [source] |
| 16-bit integers in shaders | Mesa: yes. **AMDVLK: `shaderInt16` false** | [source] |
| 8- and 16-bit storage buffers | yes in both | [source] |
| Matrix units, cooperative matrix | none | |
| Largest allocation | 2 GiB with AMDVLK, 4 GiB with Mesa: one buffer for all experts (4.1 GB) does not work everywhere | [source] |

The values of AMD's Windows driver were not found. Print `vulkaninfo` on the target first and correct this table.

**So write the shaders with 32-bit integers and floats only.** Halves and bytes are storage formats: `unpackHalf2x16`,
`unpackUnorm4x8` and shifts.

**What this generation is good and bad at** [expected; general knowledge of GCN 3 / 4, check each in the disassembly]:

- Full speed: 24-bit integer multiply and multiply-add, f32 multiply-add, shifts, bit-field extract, a funnel shift of
  two words, **an unsigned byte of a word to a float in one instruction** (`v_cvt_f32_ubyte0..3`).
- Slow (about a quarter of the speed): a full 32-bit integer multiply, and **`fma()`**. Write `a * b + c` and let the
  compiler join it. Write 16-bit products so that the compiler can see that both factors are below 2^24
  (`(x & 0xFFFFu) * 0x88B5u`).
- A value that is the same for all 64 lanes lives in a scalar register and costs nothing to use as one operand of a
  vector instruction, one such operand an instruction. This decides the design below: **make lanes rows, so that a
  column's activation is uniform.**
- 8- and 16-bit buffer loads fetch one element an instruction. Load whole `uint` / `uvec4` and take them apart.
- A shader compiled for few vector registers has more waves in flight to hide memory latency: up to 10 a SIMD at 24
  registers, 4 at 64, 2 at 128.
- Bounds checks (`robustBufferAccess`) cost instructions: leave them off in release builds, on while debugging.

Look at the machine code of every hot shader, not only at its time. With Mesa: `RADV_DEBUG=shaders,shaderstats`, or
`VK_KHR_pipeline_executable_properties` from the program. On Windows: AMD's Radeon GPU Analyzer. Counting the
instructions of an inner loop found more on the Arc than any amount of reasoning.

## 4. The model

A mixture-of-experts transformer of 24 layers, of which 6 - 17 run three times: **48 layer visits a token.**

| | |
|---|---|
| embedding E, experts' inner size F | 2304, 1152 |
| attention | 24 query heads, 8 key / value heads, 128 values a head, no RoPE |
| experts | 128 a layer, 8 used by each token |
| vocabulary | 200,058 tokens (the file says 201,024 with padding: ignore the rest) |
| windows | layers 5, 11, 17, 23 see everything ("global"), the others 1,024 tokens |
| context | 131,072 trained |

**Visits:** layers 0 - 5, then three passes over 6 - 17, then 18 - 23. Weights are shared between the passes; **each
visit has its own K / V cache and its own convolution states.** Global visits: 1 + 3 + 3 + 1 = 8. The other 40 need a
ring of 1,024 tokens plus a prompt chunk.

`tools/ref_inkling2.h` is exact. In words:

```
x = RMS(embedding[token]) * token_embd_norm                      RMS(v) = v / sqrt(mean(v^2) + 1e-6)
blocks = []                                                      earlier streams, for the "attention over depth"
mix(q) = sum_s softmax_s(RMS(state_s) . q / sqrt(E)) RMS(state_s)    over the states: blocks, then the current stream

one visit of layer L (msgs only in passes 2 and 3):
  in_q, in_k, in_v = x                       layer 0
                   = mix(attn_res_query)     one for all three in a window layer, three queries in a global layer
  if msgs: in_j = in_j - tanh(forget_j) in_j + tanh(gain_j) msg_j      j = q, k, v
           lo = down_j [RMS(in_j); RMS(msg_j)]  (64 values);  gain_j, forget_j = two matrices times lo
  in_j = RMS(in_j) * norm                    attn_norm; a global layer: attn_{q,k,v}_inp_norm
  q, gate, rel, sink = matrices times in_q;  k0 = attn_k in_k;  v0 = attn_v in_v
  k = conv(k0), v = conv(v0)                 causal, 4 taps a channel; in a global layer 4 more for each of the 8 heads, shared
                                             by its 128 channels: attn_{k,v}_conv_proj times in_k / in_v, [8 heads][4 lags]
  q = clip(q * q_clip, 22.6274) * tau;  r = clip(rel * rel_clip, 8) * tau      clip: scaled down to at most that L2 norm
  k = clip(k, 22.6274);  v = RMS(v)          every norm and clip here is over one head's values: 128 of q, k, v, 16 of r
  tau = 1 + 0.1 ln(max(1, (pos + 1) / 8192)) in a global layer, else 1
  score(u) = q . k_u / sqrt(128) + r . rel_bias[pos - u] - sink     rel_bias: 1,024 distances x 16; beyond them 0
  a = sum_u p_u v_u,  p = softmax over the scores and one extra score 0 without a value
  a = a * sigmoid(gate);  o = conv(attn_output a)
  if L % 6 == 0: blocks.push(x); x = o   else x = x + o              a block's first layer starts a new stream
  y = mix(ffn_res_query)                 over the blocks (with the new one) and x
  if msgs: y = control(y, msg_ffn);  y = RMS(y) * ffn_norm
  p = sigmoid(ffn_gate_inp y);  the 8 experts with the largest p + exp_probs_b;  w_e = 8 p_e / sum of the 8 p
  m = sum_e w_e down_e ( 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25) ),   [g; u] = gate_up_e y
  x = x + conv(m)

passes 2 and 3 of the loop: x and blocks go back to what they were before layer 6; before that
  bank = the last pass's block pushed at layer 12, and its final x
  msg_{q,k,v,ffn} = mix over the bank with the layer's four loop_msg_query
end:  x = RMS(mix(output_res_query)) * output_norm;  logits = 30 tanh(output x / 30)

conv(x)_t = (x_t + sum_{i=0..3} w_i x_{t-3+i} [+ sum_{l=0..3} dyn_l x_{t-l}]) / sqrt(5)     [with the computed taps: / sqrt(9)]
layers 6 - 17: attn_q and attn_output are W + A B, a stored matrix and a low-rank correction (lr_a, lr_b, rank 32)
```

**Easy to get wrong:**

- The depth mix norms every state without a weight; the query's product is over sqrt(2304).
- The layer that starts a block (0, 6, 12, 18) has no residual connection around its attention.
- The convolutions' states hold their **inputs** of the last three tokens, zero before position 0: k0, v0, the product
  `attn_output a`, and m.
- The two sets of taps run in opposite directions: `w_0` belongs to the oldest of the four tokens, `dyn_0` to the
  current one.
- The extra score 0 is part of every attention softmax, also when all scores are very negative. The mixes over depth and
  over the messages have none.
- Selecting experts uses `p + bias`, weighting them uses `p` alone.
- `attn_gate` and `attn_rel` take the query's input; `attn_k_conv_proj` the key's, `attn_v_conv_proj` the value's.

## 5. The weights

The formats are in [neutrino2.md](neutrino2.md); here is what they mean for this engine.

| Part | On disk | Read for a token | Weights used for a token | Form |
|---|---|---|---|---|
| experts | 4,120 MB | 535 MB | 3,058 M | trellis, 4 - 8 bits for 4 weights |
| attention matrices | 348 MB | 713 MB (loop layers three times) | 1,288 M | 4-bit codes, k and v of layers 6 - 17: 5-bit |
| head | 158 MB | 158 MB | 461 M | 32,768 rows 4-bit, 65,536 3-bit, 101,696 trellis at rate 8, 58 plain |
| controllers, router, small ones | 52 MB | ~100 MB | ~75 M | Q8_0, F32 |
| embedding | 126 MB | - | - | **decode a token's row on the CPU**, `Reader::vocab_row` |

All [computed]. So a token reads ~1.5 GB: at 150 GB/s that is 10 ms, at 200 GB/s 7.5 ms. The memory is not what limits
this card's experts, but it is what limits its attention matrices.

**The large matrices are stored rotated, the small ones and the 58 plain rows of the head and the embedding
(`output.raw`, `token_embd.raw`: the special tokens, the end of an answer among them) are not.** Never undo the rotation
on the weights: turn the input instead, once for all matrices that read it (`Rotation::apply`: signs, a Hadamard
transform in blocks, then a 9 x 9 or 3 x 3 matrix across the blocks). The plain F32 matrices on the same input
(`attn_sink_proj`, `attn_*_conv_proj`), the head's plain rows (`output.raw`) and the factor B of the low-rank
corrections (`lr_b`, layers 6 - 17) can be turned once at load, by the same `apply` on their rows, so that they take the
turned input too. (With `output.raw` left as it is and a turned input, the model never ends an answer.) The outputs are
not rotated. Three inputs of a global or later-pass visit differ, so each is turned; a window visit in the first pass
has one.

**Re-pack at load for 64 lanes.** The file interleaves 32 rows of 16-bit words. For this card:

- 64 rows side by side, 32-bit words, word `w` of row `r` at `(r / 64 * words + w) * 64 + r % 64`: a sub-group's load is
  then 256 consecutive bytes, and each lane has its row's word.
- **Joining two 16-bit words differs between the two formats.** Trellis: the first word is the high half
  (`w[2i] << 16 | w[2i + 1]`), since the stream starts at the top bit. Level codes: the first word is the low half
  (`code_at` in `src/neutrino.h`). The file's bytes read as `uint` are right for the levels and wrong for the trellis.
- An expert tile is 9 x rate 16-bit words, not a whole number of 32-bit ones at an odd rate. Repeat its last 16 bits in
  front of it there (+1 to 2 % for rates 5 and 7). Its first steps need the bits before the tile's start, which are its
  last ones: the stream is a circle.
- Put each layer's experts into buffers of their own (~113 MB for gate / up, ~57 MB for down): the 2 GiB limit is then
  no issue.

## 6. The kernels

What a token's ~24 ms could look like [expected]:

| Step | Limited by | ms |
|---|---|---|
| experts, gate / up and down | arithmetic: 764 M steps x ~26 instructions = 6.4 ms at 100 % of the card | 9 - 14 |
| attention matrices, head | memory: 0.87 GB | 4.5 - 6 |
| everything in between | launches, barriers, latency | 4 - 7 |
| attention over K / V | short contexts: small. 80,000 tokens deep: 1.02 GB more to read | 1; +5 to 7 |

### 6.1 Experts, one token

**Write and time this one first, alone, before any engine around it.** It decides what the card can do.
`bench/neutrino_bench.cpp` is such a program for the Arc: real weights, random inputs, random experts, every result
compared with `src/neutrino.h`.

A lane is a row, a step decodes 4 weights of it, and the 4 activations are uniform. This step was checked on the CPU
against `src/neutrino.h` on 1,032 rows of the real file, all five rates, equal up to f32 rounding [measured]
(`golden/expert_step_check.cpp`; put it into `tools/` to build it):

```glsl
// table: 16,384 words = 64 KB, all of a compute unit's local memory, so one work-group a unit (up to 1,024 lanes = 16 sub-groups).
// index = (m << 2 | bits 14-15 of m) & 0x3FFF, that is: the entry (10 bits), its first two signs, its turn (2 bits).
// value = the four weights after the turn and the first two signs, each + 128 as an unsigned byte
uint m = funnel(prev_word, word, 32 * (k + 1) - end);     // the 16 bits that end with this step's; what is above them is cut off below
m ^= bitfieldExtract(m, 8, 8);   m = (m & 0xFFFFu) * 0x88B5u;
m ^= bitfieldExtract(m, 7, 9);   m = (m & 0xFFFFu) * 0xDB2Du;
m ^= bitfieldExtract(m, 9, 7);
uint e = table[((m << 2) | bitfieldExtract(m, 14, 2)) & 0x3FFFu];
sum += float(e & 255u) * a0 + float((e >> 8) & 255u) * a1;                           // minus 128 (a0 + a1), the same for all rows
sum += (float((e >> 16) & 255u) - 128.0) * ((m & 0x1000u) != 0u ? -a2 : a2);
sum += (float(e >> 24)           - 128.0) * ((m & 0x2000u) != 0u ? -a3 : a3);
```

`k = (end - 1) / 32` and `end = lead + (step + 1) * rate`, both constants of the unrolled loop: build one shader for
each rate (a specialization constant) and sort a token's experts by rate, or branch on it once a tile. The result times
`tc_scale[row] / 36`.

- **Use f32 activations.** The Arc rounds them to int8, because it has an int8 dot product; that alone costs ~1 % error
  an expert output. This card has no use for int8 there: the byte-to-float conversion is one instruction, and the
  activations sit in scalar registers.
- **Alternatives to measure:** a table of 4,096 words (the turn only, all four signs applied after it; 16 KB, which
  leaves room for several work-groups a unit and for partial sums in local memory: with the 64 KB table those must go
  through global memory); reading a word ahead, so that lookups do not wait for memory.
- The activations are 2,304 (gate / up) or 1,152 (down) floats an expert: read them as uniform buffer data so that they
  arrive in scalar registers. A work-group takes some tiles of an expert; the partial sums of its rows are added
  afterwards.
- **Divide the work evenly.** Rates differ (4 to 8 bits), so experts take different times. On the Arc handing out items
  through an atomic counter was slower than a fixed division [measured]; here it is open.

### 6.2 Experts, several tokens at once

For checking drafts (2 - 7 tokens) and for prompts. **Neighbouring tokens share experts:** on C++ code 2 tokens use 13.0
different experts a visit, 4 use 20.2, 8 use 30.5 [measured on 200 generated tokens of Inkling 2 Mini Q4_0, the
uncompressed model]. Group the (token, expert) pairs by expert and decode each expert once: a step costs ~19
instructions of decoding and 4 for each further token.

For a prompt chunk of 512 tokens an expert has 32 tokens on average. Decode once for up to 16 or 32 of them. More tokens
a decode need more registers for sums and more scalar registers for activations (~100 there are); find the best number
by measuring.

### 6.3 The attention's matrices and the head

4-bit codes stand for the 16 best levels of a normal distribution, times an f16 scale for each 64 or 128 columns
(`neutrino.levels_4`). A matrix is bound by memory if the decoding is cheap enough: 1.75 G weights in 5 ms leave ~9
instructions a weight. Two ways:

- **A table of code pairs** in local memory: 256 entries, two levels as unsigned bytes with an offset, or as two halves.
  One lookup and two byte-to-float conversions for two weights. This card has far more lookups a second than the Arc,
  where the table was the limit.
- **Computed levels:** a level is an odd function of the code's distance z from the middle: z (c0 + c1 z² + c2 z⁴)
  fits the 4-bit levels to 0.6 %, a fourth term to 0.12 %; KL is the same with three. The 5-bit codes use four terms,
  the head's 3-bit ones a table. `nt_fit` in `zero/engine_neutrino.h` fits the coefficients, there for z = (code - 7.5)
  / 16.

q, k, v, gate and rel of a visit in one launch (one turned input, or three in global and loop layers), the output matrix
in another. The head's rows are out of token order: `output.row` maps a token to its row (4-bit rows, then 3-bit,
trellis, plain). **Its 101,696 trellis rows use another codebook,** `neutrino.vocab_codebook`, so a lookup table of
their own; else they are decoded as the experts are, at rate 8. Compute the arg-max or the top candidates on the GPU:
reading 200,058 floats back for every token costs more than it looks.

### 6.4 Everything in between

On the Arc this was ~1,300 launches a token at first and as slow as the experts [measured]. Fusing helped more than any
clever kernel: ~20 small steps between two big products became one launch. The natural cuts for one token:

1. **front, attention:** depth mix, controllers, norm, rotation, leaving the turned input(s);
2. the q / k / v / gate / rel product;
3. **rows:** convolutions of k and v, norms and clips, cache write;
4. attention over the cache; 5. **merge:** gate, rotation of the 3,072 values;
6. the output product;
7. **front, FFN:** its convolution, residual, depth mix, controller, norm, router, top 8, rotation;
8. gate / up; 9. activation and rotation of 8 x 1,152 values; 10. down; 11. weighted sum, convolution, residual.

A fused step that runs in a single work-group is limited by one compute unit's share of the memory (1 / 36 here): the
router (295 K weights) and the controllers (590 K each) want several units. The best form for this card is open.

### 6.5 Attention over K and V

Scores and sums for 24 query heads over 8 key heads. Lanes as keys (64 keys a sub-group), a query's 128 values uniform:
a stored byte becomes a float in one instruction and is used by the 3 query heads that share it, and by all rows of a
chunk.

- Cut the keys of one row into pieces of a fixed size at **fixed positions**, each piece with its own running maximum
  and sum, merged at the end. Then a token's result does not depend on how many rows were computed with it (section 9
  needs that).
- Subtract the largest score before the exponential; when a new largest one comes, scale down what is already summed.
- The distance bias only concerns the last 1,024 keys.
- **Lay out K and V as you will read them, and count the loop's instructions.** On the Arc these two together, with the
  arithmetic around the products cut to less than half, gave +40 % on prompts 76,000 tokens deep with K and V in 4
  bits, +6 % with int8, where reading the cache was the limit [measured].

## 7. The K / V cache

| Global visits' cache | Bytes a token (8 visits, K and V) | KL of ordinary text against f16, 81,841 tokens deep | Facts recalled from there |
|---|---|---|---|
| f16 | 32,768 | - | 90 of 92 |
| int8, a scale for each head and position | 16,896 | 0.0037 | 89 of 92 |
| **K int8, V 4-bit** | **12,800** | **0.0049** | **89 of 92** |
| both 4-bit | 8,704 | 0.0154 (against int8) | 91 of 92 |

[measured on the Arc] No form forgets facts; ordinary text suffers when the **keys** are in 4 bits, since their errors
go through an exponential. So: int8 first (simple), V in 4 bits second, and never spend effort on 4-bit keys before
that.

The 4-bit form of V, per head and position: flip signs with a fixed pattern, a normalized 128-point Hadamard transform,
then 16 even levels `(n - 7.5) * 0.3352 * rms`. The attention sums the coded values and turns the finished sum back once
(the transform is its own inverse, then the signs). V is already RMS-normed, so its scale is the same for every
position. `kv4_put` and the end of `nt_attn` in `zero/kernels/neutrino_a.cl`.

**Memory [computed], prompt chunks of 512 tokens:**

| | GiB |
|---|---|
| weights without the embedding | 4.36 |
| draft head and its cache | 0.17 |
| the 40 window visits' int8 caches (1,536 positions each) | 0.12 |
| buffers | ~0.35 (keep them there) |
| global visits, 131,072 tokens: int8 / V 4-bit | 2.06 / 1.56 |
| **in all** | **7.1 / 6.6** |

At 7.3 GiB usable both fit, int8 barely. **Two things would break this:** a second, decoded copy of the matrices
(inferzero keeps one of 1.3 GiB, do not copy that) and prompt chunks of 4,096 tokens (+1.75 GiB of buffers and larger
rings there). Allocate everything at the start and say clearly when it does not fit. On Windows going over the budget
does not fail: it moves memory to the PC's RAM and becomes very slow, so query `VK_EXT_memory_budget`.

## 8. Vulkan

- **Record a token's command buffer once** and submit it again for each token; what changes (position, ring offsets,
  number of rows) goes into a small buffer that the shaders read, not into push constants. Launch counts are large, and
  recording them each time is wasted CPU time.
- Use the compute-only queue family.
- One memory barrier between dependent steps, none between independent ones (the matrices of one input, the two sides of
  a mix). Barriers are what makes many launches expensive.
- **Keep each submission well under a second.** Windows resets the GPU when one takes ~2 s, Linux after ~10 s
  [expected]. Split prompt chunks by layers when they get deep. It happens faster than one thinks: on the Arc a
  4,096-token chunk at 12,000 tokens of depth took over 15 s with a slow attention kernel, and the test's own time limit
  ended it.
- Read back only the sampled token or its candidates, through a host-visible, cached buffer.
- `requiredSubgroupSize` 64 and `computeFullSubgroups`; the size is fixed on this card, but the code will be run
  elsewhere.
- Timestamps at every step from the first day (a switch, off by default). A profile table by kernel is the tool you will
  use most.
- Save the pipeline cache to disk. Compile variants with specialization constants, but few: on the Arc ~100 variants
  meant a minute at the first start.

## 9. The draft head

It guesses up to 6 tokens, the model checks them in one pass. On the Arc: C++ code 44 -> 80 tok/s, JSON 90, prose
50 - 55 [measured]. Here a check is dearer, since the experts are the larger part: expect 1.3 to 1.6 times.

Three ordinary transformer layers (`x += o(attention(RMS(x) * attn_norm))`, `x += down(silu(gate) * up)` of
`RMS(x) * ffn_norm`), 4-bit matrices **not rotated**, FFN of 9,216, 24 / 8 heads, q and k RMS-normed with weights and
then RoPE (base 10^6, value i of a head paired with i + 64), scores over sqrt(128), no bias, no sink.

- **Its context:** for every token the model has processed, four states: the stream after visits 17, 29 and 41 (counted
  from 0: the ends of the loop's passes) and the final `RMS(...) * output_norm`. Each is RMS-normed, mixed as a plain
  sum with weights for each channel, no softmax (`ctx_mix` [layer 0 - 2, then the first state][state][2,304]), normed
  again (`ctx_norm`), and through `attn_k_ctx` (then `attn_k_ctx_norm` and RoPE at the token's position) and
  `attn_v_ctx` (as it is) into that layer's cache. Windows: 1,024, 8,192, 1,024 positions.
- **A step:** the first one takes the **newest token, sampled but not yet run through the model,** at position `pos` =
  the number of tokens processed; step s takes the guess before it, at `pos + s`. Input =
  `RMS(embedding) * token_embd_norm + step_bias + state`. The state is first the fourth mix, of the last processed token
  (norm `state_norm`), in later steps `RMS(x) * rec_norm` of the previous step's stream x after the third layer, before
  `output_norm`. Its own K and V go into the cache at its position, to be replaced by the model's when the token is
  accepted. The next token: its `output_norm`, then the **model's** head. Searching only the 4- and 3-bit rows (98,304
  common tokens) and the 58 special ones costs little acceptance. (The file's `conf_*` tensors, a confidence head, are
  not used here: their inputs are not documented.)
- **Stop** when the product of the guesses' probabilities falls under ~0.4; tune it.
- **Checking** n guesses is a pass over n + 1 tokens. The convolution states must then move on by the accepted tokens
  only: keep the pass's inputs and update the states afterwards. Rejected K / V entries are simply overwritten, so rings
  need a few spare positions.
- **Sampled answers draft too:** sample each position from the model's own distribution as usual, and go on as long as
  the sample is the guess. The distribution does not change.

**Drafted text must be the plain text, token for token,** at temperature 0. This only holds if a row's result does not
depend on the rows computed beside it, down to rounding: the same sums in the same order. Make one shader source with
the number of rows as a constant, and compare logits of 1, 2, 4 and 8 rows bit for bit. On the Arc it broke twice: a
function of its own for one row, and a sum in another order for 2 and 4 rows. The text may stay the same for 75 tokens
and more before it parts, so compare the logits, not the text.

## 10. Tokenizer, chat, sampling

- `tokenizer.ggml.pre` is `inkling2`: GPT-4o's split, byte-level BPE; a word that is a token as a whole is that token
  before any merge. No BOS. `src/tokenizer.h`, tests in `tests/test_inkling_chat.cpp`.
- End of an answer: token 200006.
- **Take the chat format from the GGUF's `tokenizer.chat_template`** (also `golden/chat_template.jinja`).
  `src/chat_inkling.h` is Inkling 2's and differs from it in four places: the effort levels (medium 0.45, high 0.8,
  xhigh and max 0.95; default 0.45), an identity, "You are Neutrino-2, an AI assistant by Fermion Research.": a system
  message of its own before the effort message when there is no system message, else put in front of the first one's
  text when that does not contain "neutrino", a `developer` role, and `<|message_model|><|content_text|>` at the end of
  the prompt when thinking is off. The parser for the model's output in that file is right for both, but with thinking
  off put that same `<|message_model|><|content_text|>` in front of the output before parsing.
- At temperature 0 the model can fall into loops (it repeated `#include` lines some 2,800 tokens into a text). The f32
  reference picks the same tokens: it is the model, not a bug.

## 11. Checking that it is right

`golden/` was made with `tools/ref_forward.cpp` in f32 on the unpacked weights (rounded to 8 bits, 0.6 % error a
weight), so do not expect equality to the last digit, even from a perfect engine.

| File | |
|---|---|
| `tokens12.ids`, `stages/<stage>_<layer>_<run>.bin` | 12 tokens; f32, rows of a token one after another. run 0 - 2: the loop's passes |
| `logprobs12.bin` | log-probabilities, 12 x 200,058 f32 |
| `text248.ids`, `text248.logprobs.bin` | 248 tokens of English and C++, all positions |
| `long3120.ids`, `long3120.logprobs_tail.bin` | 3,120 tokens, positions 2,700 - 3,119 |
| `prompt_*.txt` / `.ids`, `greedy_{code,prose}.ids` | prompts and 200 greedy tokens of the Arc engine (separated by spaces). Feed the `.ids` as they are: they were not made with the chat template. A near-tie may part them; look at the probabilities there |
| `expert_step_check.cpp`, `chat_template.jinja` | sections 6.1 and 10 |

Stages, in order: `q` [24][128] and `r` [24][16] after clip and tau, `kc` [8][128] after convolution and clip, `vc`
[8][128] after convolution and RMS norm, `att` [24][128] gated, `ao` after its convolution, `xm` the FFN's normed input,
`rl` the router's 128 logits before the sigmoid, `mo` the experts' sum before its convolution, `out` the stream after
the visit; `fin_99_0` the last mix before `output_norm`.

**Compare stage by stage from visit 0 on,** relative L2 distance; the first stage that jumps has the bug. A wrong
rotation, order or sign gives a cosine near 0, rounding a distance around 1 %. The best single test of the decoders is a
row against `Reader::expert_row`, `attn_row`, `vocab_row`.

**The final measure is the mean KL** of your next-token distribution against the reference,
`sum p_ref (log p_ref - log p)`:

| | 248 tokens | positions 2,700 - 3,119 |
|---|---|---|
| the Arc engine, int8 cache | 0.0016 - 0.0019 | 0.0053 - 0.0071 |
| the same with an f16 cache | 0.0011 - 0.0016 | 0.0040 |
| accept | < 0.005 | < 0.015 |

Feed the 248 tokens once as a prompt and once token by token: the two paths are different code. For long contexts
[neutrino2-log.md](neutrino2-log.md), "How recall is tested", describes a test with facts strewn through 82,000 tokens.

## 12. Order of work

| | Step | Done when |
|---|---|---|
| 1 | `vulkaninfo` on the target; table of section 3 corrected | |
| 2 | expert decoder alone, one token, all rates | equal to `src/neutrino.h`; ms for 48 x 8 experts known. **Report this number before going on** |
| 3 | the graph with simple shaders, f32 everywhere, no fusion, f16 or int8 cache | all 480 stages near the golden ones; KL as in section 11 |
| 4 | sampling, tokenizer, chat | the prompts give sensible answers; greedy tokens compared |
| 5 | profile; the level-code matrices; fused steps; recorded command buffers | generation at its goal, KL unchanged |
| 6 | prompt chunks: experts grouped, attention for many rows | the prompt path's KL as in section 11 |
| 7 | int8 cache with 4-bit V, 131,072 tokens | fits; KL and recall as in section 7 |
| 8 | several rows with bit-equal results, then the draft head | drafted text = plain text; tok/s with and without |
| 9 | a server with a prefix cache | a second turn does not read the conversation again |

Keep the simple shaders of step 3 behind a switch. They are the reference for everything after.

For the prefix cache: a conversation can only be continued where the convolution states are known, so save them (3.8 MB
for the 48 visits) at the ends of prompts and turns, together with the window visits' rings.

## 13. Measuring

- Alternate the forms (A B B A), several rounds, medians. A card that gets warm makes the second of two runs look worse.
- One thing at a time on the machine.
- Time the whole token, not only kernels: a profile with timestamps changes what runs side by side.
- Before explaining a slow kernel, get evidence: its instructions, registers and waves, the bytes it reads a second
  against the ~150 - 200 GB/s the card can do. Measure that limit with a small shader of your own first. **Several
  confident guesses about the Arc's bottlenecks were wrong, and counters settled them in minutes.**
- Write down what did not work too, with its number.

## 14. What did not help on the Arc

Not proof for this card, but know it before spending a day:

- Fetching the next kernel's weights ahead: no gain in three forms.
- The texture unit as a second source of table lookups: exact, no gain, arithmetic was the next limit.
- Leaving out the values of keys with small weights: the attention deep in a context is spread wide, nothing to skip.
- Taking a fixed mean out of keys and values before rounding: it holds only 16 - 22 % of their power.
- Decoding the experts once and keeping them: 12 GB in 4 bits, and slower to read than to decode.

## 15. Licences

- This repository: Apache 2.0 (`LICENSE`, `NOTICE`). danslo/neutrino2-vulkan: MIT, Copyright (c) 2026 Daniel Oliveira.
  Name both where you use them.
- The weights, converted files included: [Fermion Community License
  1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md). Whoever passes a converted file on must
  include it, say that it was changed, and show "Powered by Neutrino, Fermion Research".

## 16. Open questions, and what is not certain

- Everything marked [expected], above all the ~26 instructions a step and how close the card comes to its peak on them.
- Whether Windows or Linux is the target. Linux with Mesa is the better place to develop: known limits, the shaders'
  machine code at hand.
- AMD's Windows driver on this card: 16-bit support, largest allocation, usable memory.
- `build.sh` builds `ref_forward` and `gguf_dump` on Linux. `tools/convert_neutrino.cpp` and `tests/test_neutrino.cpp`
  have no entry there and were only built on Windows.
- The server's use of Neutrino-2's own chat template is missing in this repository too (section 10).
