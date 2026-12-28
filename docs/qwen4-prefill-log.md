# Qwen4 35B-A3B prompts on the Arc 140V: work log from 2026-12-28

What was tried, what it gave, why. Laptop: Arc 140V (Xe2-LPG, 8 Xe cores), Balanced mode, plugged in; the file UD-IQ4_XS;
fast mode; a chunk is 4,096 tokens unless said. The work before it: `qwen4-xe2lpg-log.md`; one token at a time: `qwen4-decode-log.md`.
The goal (the user): drop the second, decoded copy of the dense matrices, then as close to the limit as possible for long
prompts; short ones only have to stay under about 0.5 s.

## The limits (computed)

| | ms a chunk | tok/s |
|---|---|---|
| The products at the matrix units' peak (2.81 G multiply-adds a token, 31.8 T a second) | 360 | 11,300 |
| Every launch of today at the larger of its two limits, bytes or products | 810 | 5,000 |
| Today (2026-12-28, start) | 1,620 - 1,690 | 2,420 - 2,530 |

The experts' weights alone: a chunk of 4,096 tokens uses nearly all 256 experts of a layer, 436 MB a layer, 17.4 GB in all:
172 ms at 101 GB/s, whatever the kernels do.

## How to measure here

- **Heat.** Four processes in a row without a pause: the same program 1,718, then 2,284 ms. With 45 s of rest before each process
  and A B B A order two processes of one program still differ by up to 90 ms. A difference under ~3 % needs more rounds, or the
  kernel's own time.
- `--prof` times of single kernels move by 10 % and more between runs; once a whole group (shared expert, router, n-gram keys)
  took twice its time and was back to normal in the next run. One profile proves nothing.

## The decoded copy is gone (`ARC_DENSE_JIT`, on by default)

**What it was.** The only dense matrices of this file that are not Q8_0 are the DeltaNet's stacked q / k / v / z (Q5_K, 12,288 x 2,048,
30 layers). Prompts kept them a second time as rotated int8, 0.72 GiB. (Q8_0 matrices were always decoded a chunk at a time.)

**What the old switch did (`ARC_W8_RESIDENT=0`), and why it was slow and wrote other text:**

- It turned off the turned rows of generation (`ARC_DENSE_TURN` needed the copy, since only then nobody else read the raw rows): 27.4 -> 25.0 tok/s
  in one run each.
- It went through int8 twice: `decode_w8` writes a copy, `h8r_weights` reads it, rotates it, writes it again: 18 + 29 ms.
- Chunks under 256 rows took another product (not rotated), so other rounding: read in the code, the likely reason for the other text,
  not traced.
- In all 1,630 -> 1,850 - 1,950 ms in the first runs. Part of that was not explained and did not come back in later runs (see "How to measure here").

**What it does now.** `h8r_decode -DH8X -DTURNED` (`decode.cl`) reads generation's turned rows and writes the rotated int8 rows in one
pass, a layer at a time into 25 MB of staging. It takes the exact Q5_K values and rounds once; the copy was rounded twice.

| | With the copy | Without |
|---|---|---|
| GPU buffers, context 32,768, chunk 4,096 | 21.81 GiB | **21.02** |
| GPU buffers, context 8,192, chunk 2,048 | 21.07 GiB | **20.28** |
| 4,096 tokens, old and new in turns with 45 s of rest, three processes each | 1,674 ms (1,674 / 1,760 / 1,593) | **1,630 ms** (1,650 / 1,630 / 1,529) |
| The same with the rotating kernels still at 256 registers, two processes each | 1,688 ms | 1,722 ms |
| 64 / 300 / 1,024 tokens, one process each | 150 / 251 / 474 ms | 184 / 287 / 508 ms (at 256 registers) |
| KL against precise mode, code, last 4,096 of 8,192 tokens | 0.0076 (max 1.35) | **0.0065** (max 1.16) |
| The same, English documentation / a C++ source | 0.0180 / 0.0162 | 0.0185 / 0.0167 |

So it costs nothing: the 128 registers below give more than the decoding takes. The two small rises of the KL (+2 - 3 %) are far below what changes of
the last bits alone do to it (+-20 %, `qwen4-decode-log.md`); not traced further.

Generation: the same text, the same turned rows. With `ARC_DENSE_JIT=0` the logits are the old build's bit for bit.

**The kernel itself.** 34.5 ms a chunk at first, 37 % of the bus; 13 ms would be the bus's own time. Counters: 43 % active, 48 %
stalled, both ALU pipes at 21 - 26 %, 89 % occupancy; stall samples 36 - 40 % on the scoreboard (waiting for loads). So more threads
to wait with: 128 registers instead of 256, **34.5 -> 24.6 ms**, and `h8r_act` 26.9 -> 22.7, the same bits, no spill. Default on
Lunar Lake now (`h8_grf`). The Q8_0 form of the same kernel did not gain (28.2 -> 28.7), not explained.

| Tried | Result | How sure |
|---|---|---|
| 1, 2 or 4 rotation blocks a work-group (`ARC_H8X_R`) | 25.7 / 27.0 / 24.6 ms: noise | with K = 2,048 there are only two blocks, so little can change; closed |
| Not tried: the next block's loads before the present one is decoded; the 16 rows' words as sub-group block loads without local memory; the decode beside a layer's products on a second queue | up to ~12 ms, and as much again for the Q8_0 form | open |

## Faster, but takes memory

For later, if at all, each behind a switch that is off by default (the user, 2026-12-28): memory for other programs comes first.

| Idea | Expected gain | Memory | State |
|---|---|---|---|
| Chunks of 8,192 tokens | the experts' weights and the decoding of the dense ones shared by twice the tokens: computed, up to ~100 ms for each 4,096 tokens | ~0.9 GiB more (estimated: the chunk's buffers double) | not tried |

## What limits a kernel here: instructions a thread (measured, `lat3.cpp`)

| | One thread an engine | Two | Three | Four (256 registers) | Eight (128 registers) |
|---|---|---|---|---|---|
| Clocks an instruction and thread, eight independent chains of half-precision multiply-adds | 4.1 | 4.2 | 4.4 | 5.4 | 8.4 |
| The engine's instructions a clock | 0.24 | 0.48 | 0.68 | 0.74 | 0.95 |

- **A thread issues one instruction in ~4.1 clocks at best, whatever it depends on.** Additions, word operations and byte moves are the same. A result can be used after ~10.4 clocks: four
  chains side by side hide that whole, more bring nothing. So with 256 registers (four threads) all pipes of an engine together get less than one instruction a clock,
  and a kernel's time is the instructions its threads need, unless the matrix unit or the memory needs longer.
- A product (`dpas` 8 x 8) takes 16 clocks and is issued without waiting; long runs of them, which the compiler ties together as `{Atomic}`, do not keep other threads from the other pipes (84 - 97 % of the matrix unit's peak beside 128 multiply-adds a step).
- **The load unit is not a limit**: 256 bytes a clock and core from local memory, 212 from the first-level cache, one message in two clocks, so only messages of 512 bytes get there. With data that near, 64 rows by 32 outputs run at 100 % of the matrix unit (`lsc.cpp`).
- `fence_sw` in inline vISA makes no code and keeps the compiler from moving instructions across it. A fence alone between two products does not untie them, other instructions between them do.

## A tile of experts in one launch (`moe_xe.cl`, `ARC_MOE_XE`)

**The idea.** Gathering the inputs, gate / up, quantizing and down were four launches with their results in memory: 435 MB a layer beside the weights' 436 MB. Now a work-group is a
whole core and takes a tile (an expert, up to 64 tokens' slots) from the tokens' rows to its outputs through local memory.

**What it gave: at first nothing** (427 ms against 414 for the four). So the experts did not wait for memory. The kernel's own clock said where the time goes, and runs that leave something out
(wrong results, right times) what it is spent on; millions of clocks a core for a chunk:

| | Gate / up products | Down products |
|---|---|---|
| As it was | 360 | 208 |
| Every tile with one expert's weights, near in the cache | 272 | 199 |
| Without decoding | 203 | 103 |
| Neither | 148 | 99 |

Decoding the 4-bit weights took a third of the kernel. A round of a full tile has 512 clocks of products and had 618 (gate / up) and 571 (down) other instructions; with fewer slots the products shrink, the decoding does not.

| Step | Kernel, million clocks | |
|---|---|---|
| First form | ~840 | 427 ms |
| The decoding's four chains side by side | ~800 | same bits; -6 % |
| The slots' scales asked for at the tile's start | ~795 | same bits; before, two reads that depend on each other, eight times in a row; no spills any more |
| A block's scales in fewer instructions (gate / up 34 -> ~12, down ~50 -> ~15 for 512 weights) | 743 | the last bit of a scale differs |

**The shared expert the same way** (`xs_mm`, `ARC_MOE_XS`): its Q8_0 rows get one scale each once a chunk, in the staging buffers of their roles, then 64 tokens a core. Router apart, its three products, the activation and their decoding
took 83 ms a chunk, now 42; its output is halves, which makes the sum of the experts 7 ms cheaper. No decoding in its loop: 0.1 other instructions a clock of products.

**Accuracy**, KL against precise mode, last 4,096 of 8,192 tokens, before -> after: code 0.0065 -> 0.0081, English 0.0185 -> 0.0178, C++ 0.0167 -> 0.0157. The rise on code is chance, shown position by position in one process: without each
version's ten largest tokens the mean falls with every step, 0.00635 -> 0.00625 (shared expert) -> 0.00609 (scales); three tokens (7975, 5520, 5521) flip to and fro between the versions.

### Tried and dropped

| Idea | How tested | Why it lost, and is that known | Not tried | Sure it is a dead end? |
|---|---|---|---|---|
| One weight block decoded between the products of the other, order held by `fence_sw` (`moe_xe.roll.cl`) | same bits; gate / up 389 against 357, with near weights 331 against 271 | known: a product then waits for the dozen instructions before it, ~4 clocks each, and the matrix unit runs dry | - | yes, while a thread issues this slowly |
| Eight chains side by side | offline: 118 spills for the gate / up; down alone possible | known since: four chains hide the latency already | - | yes |
| The next tile's inputs, the weights 2 or 4 steps ahead, the down rows into the L2 cache | 720 without any, 730 and 782 with | the waits only move; a message costs the thread its ~4 clocks too | the first-level cache | fairly |
| Tiles of 128 slots: two threads share each decoded block through a ring of three windows in local memory, the inputs come window by window (`moe_xe.ring6.cl`, `xet.cpp`) | same bits for 5 - 256 slots an expert; the kernel 409 ms against 382, alone 3.57 against 3.1 - 3.3 for 128 slots | known: with 128 slots an expert its weights and outputs alone take 2.45 ms of the bus, so half the decoding saves little, and a window is asked for only one step ahead (~2,000 clocks), too short for the way to the memory; asking 8 windows ahead into the L2 cache made it 4.4: the messages queue up in the core. Spills had cost it 1 ms more: the compiler puts by a value just asked for, and must wait for it | two windows ahead in registers (15 free ones needed) | fairly: at best ~10 % of the kernel |
| Byte moves (2.35 clocks of the pipe) replaced by word multiply-adds | not built | known: for a thread both are one instruction | - | yes at 256 registers |

A mistake worth knowing: a test program's inline code wrote eight registers of a variable that has four (`ushort8` at 16 lanes), one of them the loop's counter: an endless loop, the GPU hung (2026-12-28, 04:13). Test loops now end by the clock as well, and the compiled loop is read before the first run.

## Three kernels at 128 registers (`ARC_G128`)

By the table above a kernel that counts much and loads little gains from eight threads an engine. Of nine kernels that do not spill at 128 registers three gained: the DeltaNet's norm and rotation (`gx_nrot`) 56 -> 46 ms, the mixers' quantizing (`hx_quant`) 30 -> 25,
the inputs' rotation (`xt_rot`) 26 -> 25. The same bits. No change (they wait for memory): `xm_combine`, `hx_lo`, `hx_stage_*`, `xs_stage`, `xm_scale`, `moe_route`, `moe_scatter`; left at 256.

## The rotated products through local memory (`gemm_xl.cl`, `ARC_GEMM_XL`)

q / k / v, z and the output products, 267 ms a chunk in the first profile at ~60 % of the matrix unit, with nothing to decode in the loop. With inputs and weights always near (a test with wrong results) the chunk lost ~10 %, mostly by the inputs: each
thread fetched its 32 tokens' inputs again for every block of 64 outputs, 1 GB a launch from the L2 cache. Now a core works on 256 tokens by 256 outputs and brings each window of columns into local memory once.

| | |
|---|---|
| Two windows of 128 columns, a barrier a step | the same bits, no faster: of 505 million clocks 320 are products; barriers 39, storing and asking 35, outputs 38, starting 20 |
| **Four windows of 64 in a ring, split barriers with a step of slack, the next tile's first windows asked for ahead** | the same bits; the four products 235 -> **203 ms** in one round of profiles (71 -> 78 % of the peak for q / k / v) |

Open: the outputs' phase, in which a core's matrix unit rests (two work-groups a core would overlap it, with half the windows each).

## A chunk's streams as halves from end to end, fed while the GPU works (`ARC_HX_ROWS`)

**What was found.** Between the kernels' sum (1,306 ms) and the clock on the wall (1,420) lay ~50 ms in which the GPU had nothing to do: the CPU made four copies of each
embedding (128 MB of floats, twice), then looked up the n-gram rows, and only then queued the first launch. For the first prompt of a process, with its pages still to be
read, 245 ms. Then the streams, halves inside the layers, went to floats and back at the start, around the n-gram block (layer 1) and at the end: 33 ms.

**Now.** One embedding row a token goes to the GPU, which makes the four streams (`hx_in1`); the n-gram rows are looked up while layer 0 runs; the next chunk's rows are made
while the GPU is busy with this one (`hx_ahead`; each stage is filled again when an event says that its copy has run). The n-gram block works on the tiles (`hx_ple_gate`,
`hx_ple_conv`): of its normed gated values only two numbers a token and stream are kept, 0.5 GB of traffic instead of 1.9. After the last layer the streams stay as they are;
the output head and the draft block get the rows they ask for (`hx_rows_out`).

| | before | now |
|---|---|---|
| 4,096 tokens, cooled, A B B A (two pairs, 07:00 and 07:45) | 1,348 / 1,420 ms | **1,283 / 1,332 ms** (3,193 / 3,076 tok/s) |
| the first prompt of a process | 1,680 ms | 1,472 ms |
| 16,384 tokens, chunk by chunk as the server | 6,985 ms | 6,745 ms |
| 64 / 300 tokens | 193 / 283 ms | 187 / 278 ms |
| GPU buffers, 32,768 tokens of context, as the server, without a draft block | 20.55 GiB | **20.09 GiB** |
| the same with drafting, all of the night's steps together (`ARC_DENSE_JIT` too; the draft block's decode buffers freed since) | 21.45 GiB | **20.30 GiB** |
| host memory for a chunk's rows (computed) | 288 MB | 70 MB |

**Memory.** With no float row of a whole chunk left, the streams' buffer is half as large, the mixers' scratch a fifth, the int8 inputs a quarter; the room for decoded experts
and the shared expert's float output are not made where every layer's experts run in `moe_xe`. A switch that would need one of them again stops with a message
(`hx_fits`), `ARC_HX_ROWS=0` at the start makes the old sizes. Checked with guard zones (`ARC_REDZONE=64:4096`, new: the second number, in KB, is the zone behind the working buffers)
at chunks of 1,024 and 4,096 and prompts of 60 - 3,987 tokens: nothing written past an end; the logits with the small buffers are the same bits as with the large ones.
Not checked: `ARC_BUF_PACK=0` with zones (below).

**Is it right?** Both forms of the n-gram block on the same input: 99.96 % of the streams' values are the same bits, the others differ in the last one; the history by 1e-7. Yet one row's
logits moved by 0.8 (their spread: 2.1), and KL on code went from 0.0081 to 0.0086, on English from 0.0178 to 0.0189, on C++ from 0.0157 to 0.0151. So the null experiment: the last bit
of one value in 2,500 flipped at random at that place, five seeds. KL then lies anywhere in **0.0073 - 0.0086 on code and 0.0174 - 0.0193 on English**. That is the noise of these numbers:
two versions closer than that cannot be told apart by KL, and a change that should alter only rounding is to be proven on the block's own output.

**The routing's read (`ARC_XALL_CHUNK`).** With every expert cached a chunk's layers no longer read back which experts their tokens chose. No gain by itself (1,348 against 1,348 ms), but the
CPU is free after 10 ms a chunk instead of following the GPU layer by layer.

**The GPU was lost once in these tests** (06:37, kind `lost`): `ARC_REDZONE=64:32768 ARC_BUF_PACK=0`, 0.8 GiB of RAM free, in layer 37 of a pass whose layers 0 - 36 had run clean on the same kernels. Most
likely the memory (a run with 0.4 GiB free before it had passed, so not certain). After it zones of 4 MB at most, and no test with less than ~2.8 GiB free.

## The attention of a deep chunk (`attn_xp.cl`, `ARC_ATTN_XP`)

**What was found.** Beyond 2,048 keys a row sees 512 blocks of 4 keys (QSA). A first chunk's attention took 68 ms, a chunk's at 12,000 tokens and more ~300 on a real text (~430 on `--bench-pp`'s).
The counters of `attn_xm.cl` at 16,384 tokens: matrix units active 33 % of the time, memory 3.5 GB/s. Eight rows went together through whole tiles of 16 keys: at 33,000 tokens 520 - 760 tiles, half of
whose keys none of the eight rows sees, and each product came with ~26 other instructions.

**Now** 16 rows share a list of the blocks that any of them sees, packed (1,500 - 2,100 blocks at 33,000 tokens), the rows are the lanes of the scores (no reductions within a register), and a work-group is a
whole core. Only for chunks with a selection; up to 2,048 keys, all seen, the old form is 0.1 - 0.2 ms a layer faster and stays.

| one layer, 4,096 rows, selections of a real text (`qxt.cpp`) | `attn_xm.cl` | `attn_xp.cl` | off the exact softmax (CPU), both |
|---|---|---|---|
| the first chunk | 6.5 ms | 6.2 ms | 0.32 % |
| at 4,096 | 15.6 | 12.3 | 0.24 / 0.25 % |
| at 12,288 | 24.7 | 17.8 | 0.22 % |
| at 32,768 | 26.8 | **19.8** | 0.21 / 0.22 % |

In the model, a text of 38,125 tokens (nc's sources): the attention's kernels 2,779 -> 2,124 ms (`--prof`, one run each, a version 1.6 % slower than the final one); the time to the first token
without the profile, seven runs in turns with 25 s of rest: 14,943 / 14,970 / 15,114 -> 14,245 / 14,270 / 14,355 / 14,685, **15,009 -> 14,389 ms** (2,540 -> 2,650 tok/s; an eighth run, the very first, old form, 17,536 ms, is left out: files
not yet in memory, or a commit made meanwhile). KL code 0.0076, English 0.0193, C++ 0.0159 against 0.0086, 0.0189, 0.0151 before.

**Why the KL moved** (measured after the merge; "inside the noise" was first written here for C++ without its noise having been measured). Both kernels on the model's own q, K and V, 100 chunks of layers of the 38K text, 24 rows and every head each,
against an exact softmax: the old one 0.35 % off, the new one 0.36 %, the worst row of a layer 1.2 % for both; they differ from each other by 0.16 %. With five seeds of last-bit noise KL on code is 0.0076 for either (0.0069 - 0.0086 old, 0.0070 - 0.0080 new), on English
0.0187 old and 0.0186 new (five and four seeds). So the rounding of the two differs, not their accuracy. C++ with seeds: not measured for the old kernel (the GPU was lost, below); the new one's three seeds are 0.0159, 0.0168, 0.0164.

**The estimate was wrong.** ~125 ms a chunk was computed, 228 came out. Where the time goes, by leaving kinds of memory access out (wrong results, for timing):

| of 20.1 ms | |
|---|---|
| without V's loads | 16.2 |
| without the keys' loads from the cache | 16.7 |
| without the scores' loads from local memory | 19.4 |
| without the weights' loads | 19.5 |
| without any of the four | **14.7** |

So three quarters are instructions and what they wait for each other.

| Tried on the way | |
|---|---|
| The outputs rescaled only when a row's largest score has grown by 2^60; bounds in four loads; four sums side by side; the keys two groups ahead | together 21.2 -> 20.1 ms: exposed latency, the first explanation (28 % of the stall samples waited for loads), was a small part |
| V as the products' weights (a load touches 4 cache lines instead of 8), two product chains interleaved | 20.1 -> 19.8 ms |
| V asked for before the step's barrier | wrong results: inline code that writes a register given as an input makes the compiler share it with another variable. 60 spills as well; not repaired |
| One fixed scale for the weights' bytes, so that the sums stay integers | not built: a rounding error of up to ~5 % of the output where one key dominates (computed) |

Not tried: the softmax in 16-bit floats, 32 values an instruction (~220 of the scores' ~950 instructions a step, but the outputs' threads, ~1,000, would then be the limit; ~512 of those turn integers into floats and add them).
Confidence that little is left in this form: fairly high.

**A deep chunk's other extra time**: a 16-second prompt also heats the chip: products that do not depend on the depth take ~15 % longer than in a single chunk. The selection itself is 53 ms a chunk at depth (`qsa_score` 25, `qsa_select` 24, `qsa_list` 3) against 21.

## Dense weights decoded in 16-bit floats (`rot_dec.cl`, `ARC_ROT_DEC`)

Each chunk decodes the dense matrices anew (`ARC_DENSE_JIT`). A kernel of its own for Q8_0 and Q5_K rows: 16 rows by 256 columns a thread, 32 values an instruction, ~3,000 instructions for 4,096 weights.

- The two decoding steps 54.3 -> 31.4 ms a chunk (`--prof`), in a hotter pair 65.8 -> 31.6. A 4,096-token prompt on a rested chip 1,305 -> 1,273 ms (one pair of processes, two runs each).
- All 1.2 billion bytes within 1 of the old decoder's, ~2.3 % of them differ by 1. KL over four runs of last-bit noise and three texts 0.01414 -> 0.01425: noise.
- On the way: Q5_K's codes must be centred before the rotation (their offset's rounding added up, and 127 wrapped to -128); a word turned into a half costs four moves, putting its bits into the mantissa one.
- Left: ~8 ms to the bus's limit. Local memory lets only 4 work-groups run on a core; ~270 needless register moves.

## The DeltaNet's convolution inside its recurrence (`gx_fuse`, `ARC_GDN_XF`)

The convolution wrote its rows to memory and the recurrence read them back: 128 of the 304 MB a layer. Now one kernel does both: a work-group is a key head's 16 threads, a block of 16 tokens is convolved a step ahead and stays in local memory. The factors that bring
queries and keys to unit length are multiplied into the block's small system, so nothing waits for a sum over a whole row.

| Form | Instructions a block | Off the two old kernels (3,987 real tokens) | Convolution + recurrence, ms a chunk |
|---|---|---|---|
| the two kernels before | | | 99.7 / 106.5 hot, 89.2 cooler |
| 1: floats | ~1,840, 33 spills | 0.08 - 0.12 % | 89.5 hot |
| **3: the convolution in halves, two tokens an instruction (in the program)** | ~1,500, 17 spills | 0.10 % | **48.0 cool, 60.5 - 69.4 hot** |
| 5: all that is listed below | **~780**, 2 spills | 0.14 - 0.20 % | 58.4 cooler, 65.6 / 71.0 hot: **no faster than 3** |

KL of form 3 against the two kernels, three seeds and three texts: 0.01446 -> 0.01422, noise.
`bench\buf_pack_check.ps1`: PASS.

**Both changes together, on a hot chip**, the switches off and on in turns in one process: 4,096 tokens 2,508 -> 2,590 tok/s (+3.3 %, medians of 12 rounds), the text of 38,125 tokens 2,224 -> 2,305 (+3.7 %, two rounds). The decoder alone showed on a rested chip, hardly on a hot one (38K text, two
runs each: 15,268 -> 15,249 ms).

**Form 5** (`~/.inferzero/bench-states/qwen4/prefill/gx/v5.cl`; made by `ed4.pl` and `mk5.pl` from `gdn_xm.v3.cl`) halves the instructions and gains nothing. It is right (first run, real data), its KL was not measured. What is in it:

- The block's 16 x 16 system was ~650 of the ~1,500 instructions. Without the state's decay inside it (the state kept undecayed, its scale beside it, put right when it passes 2^-6) it needs no exponentials: with raw keys y, G = y y', H = y q', w = beta nk^2 and
  c = the decay up to a token: `d_s = beta nk v_s / c_s - w_s (P_s + sum_{r<s} d_r G_rs)`, `S += d y'`, `o_t = c_t nq_t (U_t + sum_{s<=t} d_s H_st)`. A block that forgets more than 2^-6 by itself takes the old way.
- Its inverse by blocks of 8: 56 small multiply-adds and two matrix products instead of 120; no masks. `log2()` was ~96 instructions of software; `lane > j ? a : 0` became jumps.
- The convolution all in inline code, 240 -> ~95 instructions a slice.
- Rules found: float instructions on halves want their inputs and output at the same place in a register, else each costs a copy; strided halves only in moves of words; a move of 32 words takes two pairs of rows apart (rows of v then lie as 0 2 1 3); what is needed late
  (the keys for the update, 64 registers) is loaded late: spills 56 -> 2.

**What limits it now is NOT known.** Form 5 shows that it is not the number of instructions (stall samples of form 1 had said so: threads 60 % active). The 84 matrix products a block come to ~21 ms at full clock if they never wait, half of what is measured. Not looked at: the
stall samples and the matrix unit's busy time of forms 3 and 5.

What can still be done, in this order:

1. VTune on form 5 (`vtfuse.sh`): do the products wait for each other? P, U, G and H are four chains of 8 dependent products a thread; splitting each into two sums would show it.
2. G and H are the same for all 16 threads of a group: 32 of the 84 products a block (computed: -38 % of the matrix unit's time). Each thread could compute two and leave them in local memory a step ahead.
3. Then the gated norm behind it (38 ms a chunk, rotation over 8 heads), still through memory.

## What can still be done for prompts (2026-12-28, stopped here on purpose)

A chunk of 4,096 tokens takes ~1,580 ms on a hot chip, ~1,250 on a rested one. By size of what may be in it (ms of a deep chunk, from the profiles of this day):

| Part | ms | Idea | State |
|---|---|---|---|
| attention over packed blocks | ~228 | the softmax in 16-bit floats and fewer conversions in the output threads, both together (one alone moves the limit to the other) | not started; "The attention of a deep chunk" |
| the experts' sum (`moe_combine`) | 68 | at the memory bus's limit: only fewer bytes would help | - |
| routing and staging | ~55 | several small launches in one | not looked at |
| choice of key blocks | 53 | ~600 small launches a chunk: `qsa_score` 25, `qsa_select` 24, `qsa_list` 3 | not looked at |
| DeltaNet: convolution + recurrence | 48 - 69 | see the section above: first find out what limits it | a form with half the instructions exists and is no faster |
| attention: preparing and gate / quantizing | 41 | in halves; would also free ~72 MB (`big_`) | not started |
| gated norm behind the DeltaNet | 38 | into the recurrence, or in halves | not started |
| decoding the dense weights | ~31 | ~8 ms to the bus's limit | done but for that |

All of it together may be worth 5 - 8 % (estimated). Things that cost memory: "Faster, but takes memory".

## Where the KL comes from (measured 2026-12-28; nothing changed by it)

Fast mode against precise mode, last 4,096 of 8,192 tokens of three texts. "Exact" forms are slow or need memory: they were run to find the source.

| | code | English | C++ | mean |
|---|---|---|---|---|
| **the floor**: precise mode against itself with last-bit noise (one value in 2,500 of the n-gram block's streams) | 0.0020 | 0.0053 | 0.0033 | **0.0035** |
| **fast mode**, three seeds | 0.0076 | 0.0187 | 0.0164 | **0.0143** |
| experts with their stored weights and a scale every 32 inputs (`ARC_MOE_TURN=0 ARC_MOE_XM=0`) | 0.0066 | 0.0169 | 0.0143 | 0.0126 |
| the same with one scale a token for the inputs | 0.0074 | 0.0172 | 0.0156 | 0.0134 |
| attention in floats (`ARC_FN_KV16=1`) | 0.0072 | 0.0190 | 0.0154 | 0.0139 |
| mixers in two-pass int8 instead of 16-bit floats | 0.0086 | 0.0185 | 0.0164 | 0.0145 |
| dense products in one pass, old buffers (the next row's own baseline) | 0.0070 | 0.0185 | 0.0162 | 0.0139 |
| dense products in two passes (`ARC_H8_Q2=1`; ~15 % slower, estimated) | 0.0066 | 0.0170 | 0.0154 | 0.0130 |

Rows without "three seeds" are single runs: a difference of the mean under ~0.0005 says nothing. No single part carries it: the experts ~12 %, half by the inputs' scale, half by the weights'; the dense products ~6 %; the rest is not found.

Tried, for no loss of speed, and dropped:

| | result | why | sure? |
|---|---|---|---|
| The experts' decoder with a fourth-degree curve for IQ4_XS's 16 values (today's cubic is up to 0.75 of 127 off and 0.16 too small on average, the new one 0.5 and 0.01) | the arithmetic checked in 16-bit floats on the CPU; KL 0.0143 -> 0.0146, three seeds, all three texts a little worse | known: only a row's largest blocks feel the curve; in the others the rounding to int8 outweighs it | yes |
| The block's input rounded to int8 once, not twice | 0.0143 -> 0.0144, one seed | the second rounding is small against the one scale a token | fairly |
| The experts chosen from the 16-bit input: with the router's int8 rows (0.63 -> 0.50 % off the exact scores), then with 16-bit rows | 0.17 % off, other experts than the exact choice 0.83 -> **0.24 %** of the time; KL 0.0142 -> 0.0141 over three seeds; 42 MB more, 15.7 -> ~19 ms a chunk | assumed: another expert is taken at a near tie, where both weigh about the same. A slow version with f32 rows had shown -2.9 %, which did not repeat | that KL does not follow the choice: yes |

Not tried: balancing groups of 32 input channels against the experts' weights at load (at best the inputs' half, 0.0008); the dense products' error with better scales.

**The GPU was lost at 09:00** in one of these runs (kind `lost`, 110 s in, last kernel queued `hq_exact`, 3.7 GiB of RAM free). Very probably the fault found later that day: `docs/gpu-failsafe.md`, section 8.

## Smaller chunks (`--chunk 2048`, measured, not the default)

Three processes each, in turns with the above: 1,689 ms for 4,096 tokens against 1,630 (+2, +5 and +10 % in the three rounds), and **0.63 GiB less** at 32,768
tokens of context (21.02 -> 20.39 GiB). Expected was +13 - 15 %, from reading the experts' weights twice as often: so their products do not wait for the bus as much as for
the work a tile brings with it (a layer's tiles are nearly as many at half the tokens).
