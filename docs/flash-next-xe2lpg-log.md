# Flash Next Gyro-S on the Arc 140V: work log from 2026-12-26

`Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` (experts in 1.6 and 1.9 bits, trellis coded) on Xe2-LPG with its MTP drafter. The kernels of the night before for Qwen4 35B-A3B
(`docs/qwen4-xe2lpg-log.md`) at this model's sizes, and a new one for its experts. It has no precise mode, so accuracy is measured against its own paths of before.

## Where it stands

Measured on 2026-12-26 on one laptop in use, single runs unless said; the last comparison of both builds in turns (A B B A, with pauses) is still to be made.

| | Before | Now |
|---|---|---|
| One chunk of 4,096 tokens (`--bench-pp 4096`) | 371 tok/s | ~960 |
| A real prompt of 3,987 tokens, `ARC_MTP_KV` alone off / on | 828 | 887 |
| Generation with drafts (one code request, A B B A for the last step) | 23.1 tok/s | 31.2 |
| Generation without | 15.1 - 15.8 | 14.6 - 15.8 (the experts read from the SSD vary more than the kernels gain) |

## Two shared buffers in use at once (2026-12-26, repaired the same day)

`bench/buf_pack_check.ps1` did not pass on this model: `my_` and `mh_`, two views of one allocation (`engine_alloc.h` `pack_views`), were live at the same time in prompt chunks. `engine_moe_xg.h` handed the
experts' tiled inputs over in `my_` itself, which reaches over `mh_`, while gate and up were writing `mh_`.

- **No result was wrong** (measured): the inputs fill the first quarter of `my_`, up to 100 MB in chunks of 4,096 tokens and 200 MB in chunks of 8,192; `mh_` begins at 256 and 512 MB. The logits were the
  same bit for bit with the sharing off and on.
- **Now** they go through `xm_act_`, a view of that quarter only, as Qwen4's do, and `pack_views` refuses a layout in which it would reach `mh_`. The logits are the same as before.
- **The checker had two gaps, found on the way.** `ARC_BUF_TRACE` knew buffers by their object's address, so one made where a freed one had lain was never named: in two of Qwen4's three traces `mh_`, `o_` or
  others were missing, and the check passed without them. And views of a part of a buffer (`Engine::from`: half of `conv_out_`, three parts of `qsa_sc_` and more) had no name and were left out. Buffers have
  numbers of their own now, a part carries its buffer's name and has live intervals of its own, and the check fails when one of the pack's main buffers is not in a trace. Both models pass it.

## What a prompt's time was, and is

One chunk of 4,096 tokens (`--bench-pp 4096 --prof`), milliseconds on the GPU:

| Part | Before | Now | What changed |
|---|---|---|---|
| Experts (gate and up, down) | 3,654 | 1,182 | `moe_xg.cl`, below |
| Dense products (q, k, v, z, outputs) | 3,167 | 575 | rotated int8 with one scale a row and token, a tile's inputs side by side (`gemm_xt.cl`) |
| Mixers | 1,883 | 490 | 16-bit floats from the first layer to the last (`hc_xm.cl`) |
| DeltaNet | 951 | 255 | blocks of 16 tokens (`gdn_xm.cl`) |
| Attention | 523 | 182 | eight rows over the tiles they see (`attn_xm.cl`), 12 query heads a key head as a launch of 8 and one of 4 |
| The MTP block's experts, attention output and second mixer | ~450 | 0 | nobody read them (`ARC_MTP_KV`), below |

## The parts

### The experts of a prompt chunk (`moe_xg.cl` `xg_mm`, `ARC_MOE_XG`)

Every 128 weights share one scale and a stream of 6 or 7 bits a step; 15 bits of it, a step's state, pick four weights from a table. The old kernel decoded a row's weights again for
every 8 tokens. Now 16 rows by 128 values are decoded once, 32 lookups of 16 lanes, straight into the order the matrix units want, and multiplied with up to 96 tokens. The sums run in
int8 over the 128 values and are then added up as floats times the block's scale, so the weights are exactly the file's. The inputs have one scale a token (before: one every 32 values).

The kernel alone, gate and up + down of a layer: 17.9 + 9.4 ms at first, then
- inputs asked for two pieces ahead, the next block's lookups as soon as the old weights are done with: 14.6 + 8.1;
- all threads of a core on one tile at a time, each fetching a share of the inputs two blocks ahead for all of them: 11.1 + 7.5. The table takes 128 KB of a core's 192, so what is left as
  cache is far less than a tile's inputs (245 KB). Waiting for each other before every block cost more than it gained (14.5 + 8.3); only at the start of a pass is right.

### The experts of 1 - 8 rows (`xg_gu1`, `xg_dn1`, `ARC_MOE_XG1`) and turned records (`ARC_MOE_TURN`)

The same decoding for a token or a check of drafts. On the file's records it won nothing for one row: 16 rows lie 520 bytes apart, a load touches 16 cache lines, and the load unit is the one
that serves the lookups. With 16 rows side by side in memory (turned after each read, the file on the SSD stays as it is) gate and up go from 7.9 to 5.7 ms a token, the down from 4.8 to
3.5; a drafted pass 27.7 -> 20.3 ms. The rotation of the input is made with the mixer's last step, no launch of its own.

### The mixers of 1 - 8 rows, the output head in two steps (`ARC_HC_TURN`, `ARC_HEAD2`)

As for Qwen4, at this model's sizes: mixers 21 -> 10.6 ms a drafted pass, the head 5.7 -> 1.6 ms a token.

### What the drafter computed for nothing (`ARC_MTP_KV`)

For a prompt's tokens the MTP block ran whole: attention, second mixer, experts. It has one layer, and all that is read later are its caches. The same drafts, the same text, and Qwen4 35B-A3B
gains too: a prompt of 3,987 tokens 1,836 -> 2,119 tok/s.

## Accuracy

KL of the prompt path against the paths of before, last 4,096 of 8,192 tokens, and perplexity:

| | C++ source | English documentation |
|---|---|---|
| Old paths with chunks of 2,048 instead of 4,096 | 0.0063 | - |
| Rotated products and DeltaNet | 0.0113, 3.231 (3.232 before) | 0.0107, 6.119 (6.096) |
| and the experts, the mixers | 0.0114, 3.227 | - |
| and the attention, with its fault (below) | 0.0256, 3.246 | 0.0113, 6.097 |
| all of it, the fault repaired | **0.0112**, 3.218 (the old attention there: 0.0126, 3.221; chunks of 128 tokens: 0.0080) | **0.0105**, 6.138 |

(The last line with `ARC_HEAD2=0`: the head in two steps leaves tokens outside the best 512 with coarse scores, which perplexity counts and the texts do not see.)

The attention's step on C++, 0.0114 -> 0.0256, was a fault: rows of NaN, from position 5,632 on, in Qwen4 too (`docs/qwen4-xe2lpg-log.md`, "The NaN rows of the new prompt attention"). Before that was found
three splits of the heads, weights in 7 bits and exact sums on a first chunk's inputs had shown nothing, and the rise was put down to the text.

With drafts the text is not always the plain one on this model, even with `ARC_SHD=0`: different from character 626 of an answer on, in the build before this work from character 280 on. Passes of one row and of
several round differently here (KL between them 0.0044 before this work).

The recorded chat used for Qwen4 (`nc80k.txt`) is no yardstick here: every build and path gives a perplexity of 9 to 45 on it, because the model expects the turns to end.

## Tried and dropped

| Idea | How tested | Why it lost, and is that known | Not tried | Sure it is a dead end? |
|---|---|---|---|---|
| Expert tiles of 64 slots instead of 96 | kernel alone: 15.8 against 14.6 - 17.1 ms (the laptop warmed up) | level: fewer inputs in the cache, more tiles to decode for | 128 slots (registers for 112 at most) | fairly |
| Expert tiles sorted by size | kernel alone: 2 % | known: only the rounds that two tiles share wait for the larger | sorting on the GPU costs a launch | for 2 % yes |
| Fetching a pass's first weights during the one before | kernel alone: no change | assumed: the waits are spread over many small ones | - | fairly |
| Small passes on the file's records | in the engine: one row 7.9 + 4.7 ms against the old kernels' 6.8 + 4.7 | known by counting: ~50 of 165 us a launch in 2D loads of 16 lines | - | yes, turned records replace it |

## Two faults that stopped the GPU

- **07:13** (Qwen4): `docs/qwen4-xe2lpg-log.md`.
- **10:10**: the first run on turned records. Qwen4's paths asked only whether a layer's records are turned, which until then meant Qwen4; Flash Next's went to kernels for another format. The first run gave
  garbage, the script went on, and the second hung. Now each model has its own check, and test scripts stop at the first senseless result. Proven after the restart: the same runs are right.
