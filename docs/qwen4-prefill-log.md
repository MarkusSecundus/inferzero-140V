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

## Smaller chunks (`--chunk 2048`, measured, not the default)

Three processes each, in turns with the above: 1,689 ms for 4,096 tokens against 1,630 (+2, +5 and +10 % in the three rounds), and **0.63 GiB less** at 32,768
tokens of context (21.02 -> 20.39 GiB). Expected was +13 - 15 %, from reading the experts' weights twice as often: so their products do not wait for the bus as much as for
the work a tile brings with it (a layer's tiles are nearly as many at half the tokens).
