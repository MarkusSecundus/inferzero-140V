# Qwen4 35B-A3B on the Arc 140V: work log from 2026-12-26

What was tried, what it gave, why. Laptop: Arc 140V (Xe2-LPG, 8 Xe cores), Balanced mode, plugged in; the file
UD-IQ4_XS; fast mode. The goal (the user): the best speed of prompts and generation, coding ability not worse than the
UD-IQ4_XS file has today, or by 1 % at most.

## Where it stands

| | Before (b6985aa3) | 12-26, morning build |
|---|---|---|
| Prompts of 64 / 300 / 1,000 / 4,096 tokens | 235 / 340 / 735 / 894 tok/s | 390 / 1,121 / 1,987 / 2,123 |
| 4,096 new tokens after 80,000 | 520 | 1,252 |
| Generation, plain | 29.7 | 34.0 |
| Generation with drafts, two code requests | 43.7 / 52.5 | 52.7 / 63.9 |
| The same after 80,000 tokens | 42 / 40 | 50 / 44 |

**The second round** (attention, choice of key blocks, mixers), the morning build against the present one, A B B A on a warmer laptop:

| | Morning build | Now |
|---|---|---|
| Prompts of 64 / 300 / 1,000 / 4,096 tokens | 373 / 1,000 / 1,761 / 1,864 | 391 / 1,044 / 1,914 / 2,264 |
| 4,096 new tokens after 80,000 (140,000 allowed) | 1,298 | 1,773 |
| A tool result of 3,987 tokens there | 1,206 | 1,642 |

Generation is as before. KL against precise mode (measured again after "The NaN rows" below were repaired), last 4,096 tokens of code: at 8,192 tokens 0.0076 (0.0082 before), at 40,960 0.0063 (0.0059 with the old
attention and choice; with the fault 0.0081), in chunks of 128 tokens 0.0066; English documentation 0.0181 (0.0174; with the fault 0.0191); a plain C++ source 0.0162 (0.0172; with the fault 0.0233).

(The first table: all on one morning after a restart. The night's first measurements of the old build, 750 and 709 tok/s, were lower: see "the same benchmark at two speeds" below.)

**Accuracy**, code, against precise mode (perplexity 2.2385): the prompt path, last 4,096 of 8,192 tokens, KL 0.0055 before
(perplexity 2.2360, the same best token at 98.17 %), 0.0076 after (2.2423, 97.61 %). The generation path, 800 tokens: one
token at a time KL 0.0053 -> 0.0056, four rows at a time 0.0063 -> 0.0056. The limit is 0.015.

That KL is this file against itself in f32 steps. It says nothing about the loss the file's 4 bits already have, and it cannot
prove "within 1 %" on tasks: that needs thousands of them. Perplexity on code moved by 0.2 %.

## The one idea behind most of it

The laptop's matrix units (XMX) do 63.6 T int8 products a second, half of that in 16-bit floats; memory gives ~102 GB/s. The old
kernels used 3 - 10 % of the first, because every 32 values had a scale of their own, so every 32 products ended
in a float sum. With **one scale a row** the matrix units run a whole row without a stop. The rest is getting numbers to them:
weights side by side in memory as the units want them, 16 rows at a time, and results out in 16-bit floats.

## The parts

### Experts of a prompt chunk (`moe_xm.cl` `xm_mm`, `ARC_MOE_XM`)

- 32 rows of an expert (16 gate and 16 up) times up to 64 tokens in one item, registers placed by hand, SiLU of the gate times up in the
  registers, results as halves.
- **First the accuracy, then the kernel**: the old kernels ran with input scales made coarser in the quantizer. KL 0.0055 today; one scale
  a row 0.0070; a scale a row times one a 32-block of the chunk 0.0065; with clipping 0.031. One scale a row it is.
- The IQ4 code table as a cubic in the code, in halves: no lookups. A code -127.7 with a negative factor becomes +128 and wraps: the
  row's bound is 0.8 % wider. IQ4_XS blocks can have a negative scale, so the bound takes absolute values.
- Time of a 4K chunk's experts: 1,771 ms before; 505 - 546 the first form; 473 with the rows' bounds from a table made once (`xm_rows`), headers
  asked ahead and 2D stores; 343 with the records turned (below).
- What the time went to was found by leaving parts out: the products alone are 2.4 of 9.3 ms a layer, the rest waited for small loads.

### Turned expert records (`ARC_MOE_TURN`)

A superblock's rows are 1,088 bytes apart in the file: 16 rows are 16 cache misses a message, and that ran at 20 GB/s. With 16 rows side by
side a message is one 512-byte block, 90 - 109 GB/s. The same bytes in another order, turned in memory after each read
(`ExpertStore::turn`, AVX2); **the expert file on the SSD is not touched**. The load takes 8 - 12 s instead of 5 - 8.

### Passes of 1 - 8 rows on them (`xm_gu1`, `xm_dn1`)

A drafted pass's experts 20.3 -> 15.3 ms, one token's 6.5 -> ~5.9. The MTP block's experts are Q5_K and stay on the old kernels.

### Mixers of a prompt chunk (`hc_xm.cl`, `ARC_HC_XM`)

The four residual streams as halves; adding the block's output and the norm in one launch; the low-rank products on the matrix units; up projection,
sigmoid and mean over the streams in one launch with no gate written. 1,797 ms a chunk -> 374.

**Second round (later the same morning), 4.41 -> 2.90 ms a mixer** (the kernels alone, 4,096 tokens). The hardware counters showed the two products reading 116 and 115 MB
instead of 68 and 70: their weights, 4.5 MB each, fell out of the 8 MB L2 cache between one tile of tokens and the next. Working through all tokens with a quarter of the weights at a
time keeps them there (down 1.45 -> 1.05 ms, up 1.30 -> 1.10). Then the step before the down projection, adding the last block's output to the streams, moved into it (1.56 + 1.05 -> 1.69):
four threads share 64 tokens of a stream, each reads, adds and writes back 16 of them and passes them to the others through local memory. 172 MB in 1.69 ms is what the memory gives.

### Mixers of 1 - 8 rows (`hx1_*`, `ARC_HC_TURN`)

Their two matrices turned in place (down) and read from the file's Q6_K turned (up); the old int8 copies are gone, 0.38 GiB less memory.
A drafted pass 50.4 -> 45.7 ms, one token 31.5 -> 30.1.

**Wrong for 5 - 8 rows until 2026-12-27.** Qwen4's `hx1_up` (Q6_K rows) makes 16 outputs a thread, once; 1 - 4 rows have 8 groups of 64 threads for the 512 pieces, 5 - 8 rows (256 registers) had 8 groups of 32: half of the pieces were never made.
Now as many groups as the pieces take. By the same count a GPU with 7 Xe-cores (Arc 130V) had too few for 1 - 4 rows too (read, not tested). Found through a picture in the server; it was not the picture: with reasoning off the prompt ends in a
piece of 5 - 8 tokens (by its length; not traced). Not seen before because generation has 1 - 4 rows, the warm-up runs 2 - 8 rows but looks at no result, and the KL was measured at 1 and 4 rows only. So: a change to small passes is checked at 1, 4, 5 and 8 rows.

### The output head in two steps (`head_q.cl`, `ARC_HEAD2`)

A 2-bit rotated copy (127 MB, 25 for the drafts' head) scores every token; the best 512 (drafts: 128) are computed again from the file's Q6_K rows.
4.6 -> 1.3 ms. The best tokens are exact; the rest keep their coarse scores: KL 0.00007 for the head alone, the same best token at 99.88 %. Sampling
with a very high temperature sees the coarse scores of rare tokens.

### The DeltaNet of a prompt chunk (`gdn_xm.cl`, `ARC_GDN_XM`)

`gdn_recur` sweeps each head's 128 x 128 state twice a token, in f32: 10 ms a layer. The recurrence is linear in the update vectors, so 16 tokens are solved at once: the
state times the keys and queries, the keys times each other, one 16 x 16 triangular inverse a head, the outputs and the state's update, all as products of halves on the matrix units.
**10 -> 0.98 ms a layer**, now bound by reading and writing its rows (103 GB/s). Against a run in doubles the outputs and the state are 0.05 - 0.07 % off after 4,096 tokens, no more than
after 16. In the engine: 4,096 tokens 1,677 -> 1,915 tok/s, KL 0.0076 -> 0.0079. The older chunked forms (`ARC_GDN_CHUNK`, `ARC_GDN_AHEAD`) had the same idea with
a barrier or a launch a step; here a thread owns 16 rows of a state and never waits for another.

### The attention of a prompt chunk (`attn_xm.cl`, `ARC_ATTN_XM`)

Beyond 2,048 tokens a row sees 512 blocks of 4 keys, chosen for it (QSA). The old kernel read a tile of 16 keys when any row of its work-group saw one of them, and masked the
other rows. Eight rows beside each other choose much the same: their blocks lie in ~820 - 1,060 tiles of 5,300, sixteen rows' in 1,150 - 1,480. So a list of tiles is made for every 8 rows, and a team of 16 threads goes
through it: 8 make the scores and weights (one a head), 8 the outputs, a step behind, through local memory. The kernel alone: a sparse layer 77 - 88 -> 45 ms, 4,096 tokens from
the start 27 -> 6.3. The first two versions, one thread doing all of a row group's work, were no faster than the old kernel: V was read 8 times, and a division by a variable
(~32 instructions) sat in the inner loop; both found with the counters and stall samples.

### The choice of key blocks (`qsa_xm.cl`, `ARC_QSA_XM`)

Scoring every block for every row and keeping each row's 512 best took 465 ms of a 4,096-token chunk at 80,000 tokens. Now queries and keys are int8 with a scale each, made
once a layer, and the scores 16-bit floats, 128 rows at a time (204 -> 65 ms). The choice (261 -> 81 ms) narrows the cut down by counting how many scores lie above 8 values at once;
the threads of a row hold its scores in registers and read them from memory once. A histogram in local memory took 150 ms, counting with the scores read again each time 148.
Checked against a sort on awkward rows (ties, zeros, one outlier): the same 512, up to scores 0.2 - 0.4 % apart at the cut.

### Halves between a chunk's products, their inputs side by side (`gemm_xt.cl`, `ARC_GEMM_XT`, `ARC_XT_HALF`)

The rotated products again, bit for bit the same sums as `gemm_xw.cl`, but a tile's 32 input rows lie in one piece of memory, and the results are halves in tiles of 16 tokens by 128 values, which is how
the DeltaNet and the mixers read them. The DeltaNet's last kernel and the mixers' write the rotated int8 inputs of the next product themselves. 1,896 -> 2,024 tok/s (4,096 tokens) for the halves, KL unchanged.

### Dense products of 1 - 8 rows (`dense_tm.cl`, `ARC_DENSE_TURN`)

The DeltaNet's input matrices (Q5_K, 519 MB a token) with 16 rows side by side, multiplied in halves on the matrix units, both in one launch for a drafted pass too. Four rows 44.5 -> 43.2 ms, one token
29.9 -> 29.6: a single token was at 90 of 102 GB/s before. The drafts' head takes the two-step form as well (2.2 ms a round before), and the draft block's Q5_K mixers are Q8_0 rows
instead of exact 32-bit floats (147 -> 39 MB a round, `ARC_MTP_HC_Q8`).

### Dense products of a prompt chunk

`ARC_H8` (rotated int8 inputs) with `gemm_xw.cl`, which existed and was off for Qwen4 on this GPU: 750 -> 855 tok/s alone. On by default now.

## Tried and dropped

| Idea | How tested | Why it lost, and is that known | Not tried | Sure it is a dead end? |
|---|---|---|---|---|
| Clipping the experts' inputs at a quantile | emulated in the quantizer, KL 0.031 | known: the few large values carry the signal | a clip chosen per layer | fairly, one scale without a clip is fine |
| A scale a 32-block beside the row's | emulated, KL 0.0065 against 0.0070 | known: it costs a table lookup a block for a difference as large as any rounding change | - | yes for speed |
| 2D prefetch of the next rows (records as in the file) | kernel alone, no change | assumed: the misses are bound by the memory system, not by their latency | prefetch into L3 only | with turned records there is nothing left to win |
| The experts' outputs as int8 with a scale every 32 values | in the engine, one process: 2,024 against 2,018 tok/s; KL 0.0112 against 0.0082 | known: no gain although a layer moves 168 MB less; why is not found (assumed: the scales are written 2 bytes at a time into lines shared by 32 threads) | the scales in the values' own lines; one scale a slot | as built yes; the bytes are still there to save |
| An exact router (`ARC_FN_RT32`) against the KL on English | English 0.0174 against 0.0178, code unchanged | known: the choice of experts flips by the noise of its input, not by the router's own rounding | - | yes |
| The DeltaNet's other prompt forms (`ARC_GDN_AHEAD=1`, `ARC_GDN_CHUNK=3`) | profile of a 4K chunk: 401 and 722 ms against 301 | assumed: both were written for GPUs with more bandwidth a core | an own blocked kernel in halves | no: 300 ms is three times what its bytes need |
| Smaller forms of the 8-bit dense matrices (`ARC_DENSE_BITS`: 6 or 5 bits made at load) | KL of the prompt path 0.0082 -> 0.0085 (6 bits); a token 30.2 -> 29.0 ms, a drafted pass 44.3 -> 42.9. At 80,000 tokens with 140,000 allowed: **slower**, 1,087 against 1,252 tok/s and 26.3 against 27.6 | known: their prompt form is then kept decoded, 0.42 GB more, and 1 % of the experts no longer fit | decoding the turned rows a chunk at a time; freeing the per-chunk buffers that are twice as big as halves need | no: off until the memory is there |
| Mixers: the last output added inside both products, written back by the second | kernels alone: down 2.27, up 1.92 ms (against 1.69 + 1.10) | known (counters): the output is read four times, once a stream, and the weights again from memory: 213 MB instead of 91 | - | yes, the team form reads everything once |
| Mixers: one thread for 16 tokens and all 272 outputs | down 2.27 ms; a barrier every 1 - 16 pieces to keep the threads together 2.5 - 3.3 | bytes as planned (172 MB), the memory bus not full; assumed: the L2 cache's bandwidth, four times the weights' bytes from it (~500 GB/s) | the weights in 8 bits | fairly |
| Mixers: the up projection's inputs fetched ahead into L1 | 1.35 - 1.45 ms against 1.11; all pieces of a stream asked for at once: no change | assumed: evicted before their use, 32 threads x 4 KB beside the weights | quantizing its output in the same launch (~20 ms a chunk) | no, for the last idea |

## Where a generated token's time goes now

30.3 ms, 2,247 MB read. The bytes alone are ~22 ms at 102 GB/s; the other 7 - 8 ms are lost at the borders of ~700 launches, 6 - 10 us each (a small kernel of
2 us of work takes 8). The largest: the DeltaNet's inputs (Q5_K, 5.8 ms), gate and up 4.0, the DeltaNet's output 2.9, the mixers 2.6 + 2.3, the experts' down 2.4,
the attention's inputs 2.1. Lists without the driver's own order (`ARC_ZE_UNORDERED=1`) alone gain nothing (30.5 ms).

## The GPU reset of 04:30, and the same benchmark at two speeds

- **The reset** (`gpu_hang.txt`, kind `lost`): the first run of `gemm_xt.cl`, a product kernel that asks for its next inputs before it has used the present ones. At the last step
  it asked for 2 KB past the end of the inputs' and the weights' buffers, where nothing is mapped. The same form in Neutrino-2 has slack behind its buffers; here there was none. Now it asks for its
  own place again at the last step. The kernels written before were checked for the same: the expert cache has 64 KB of slack a piece, the others stay inside. The cause is read from the code, not
  proven by a second run.
- **1,915 and then 1,580 - 1,750 tok/s** from the same program within minutes. The GPU's clock was at its 1,950 MHz throughout, generation unchanged; only `gemm_xw.cl` had become slower, by 1.5 - 2 times with
  2,048-byte rows and by 3 - 4 with 4,096-byte ones. Assumed, not proven: the laptop's memory was fragmented after two hours of loading and freeing 22 GB, the buffers came in small pages, and 32 rows
  on 32 pages miss in the address translation. `gemm_xt.cl` (a tile's 32 rows side by side) is the answer to that; not run yet.

## The GPU reset of 07:13

A run with chunks of 128 tokens on the new attention, not yet merged. The buffer of the tile lists was made at the first attention, with 64 bytes when that one was dense; chunks below 2,048
tokens without an MTP block (whose shared allocation holds the lists) then wrote them past its end. Found by reading; proven after the restart, the same run finishes (KL 0.0065). On the way a second
fault: in the shared allocation the lists lay over the attention's output at 4,096-token chunks with 140,000 tokens allowed. Both are allocated at full size from the start now, and the lists lie
over the queries and scores, which nobody needs any more by then. Lesson: a buffer made at its first use must be sized for every use, and a new kernel's first tests need small chunks and
the largest context, not only the benchmark's.

## Accuracy on English text, and what perplexity hides (2026-12-26, morning)

8,192 tokens of this repository's documentation, the last 4,096 scored, against precise mode: the build before this work KL 0.0144, now **0.0174**. That is above the project's 0.015 and inside fast mode's
~0.05. Code: 0.0055 before, 0.0082 now. No single part stands out: each of them switched off alone gives 0.0165 - 0.0178.
Perplexity is 6.830 before and 6.829 now (precise 6.885), but only with `ARC_HEAD2=0`: the head in two steps leaves tokens outside the best 512 with coarse scores, and a perplexity counts exactly those
(6.92 with it). Texts and KL do not see it. Measure perplexity with `ARC_HEAD2=0`.

## The NaN rows of the new prompt attention (2026-12-26, found at 10:52, after the merge)

Plain C++ source (`xcache.h`, the last 4,096 of 8,192 tokens), measured only after the second round was merged, had a KL of 0.0233 against precise mode where the attention of before has 0.0172. It was first
put down to the text ("a floor of about 0.015 for any small change"). That was wrong. Listed position by position (`runz --ppl-list`), the new attention was as good as the old one up to position 5,632 and two
to three times worse from there on, in both models; rounding does not do that. A probe that compares the kernel with exact sums on a layer's real inputs found rows of NaN in 3 of 10 layers.

- **Cause** (known, proven): eight rows go together over the tiles any of them sees, four tiles a step. The largest score so far started at -1e30, which is also a hidden key's value. A row that sees no key of
  the first four tiles took -1e30 times its scale, rounded, as its largest, and the hidden keys' weights became 2 to the power of that rounding's error: infinite, and NaN from there on. It starts at -1e10 now.
- **After**: no such value in any row of any layer; KL 0.0162, below the old attention's. Perplexity 3.157 (precise 3.136).
- **How it slipped through**: the harness compares with exact sums on random keys and values, with block choices in which every checked row sees one of the first tiles (a text's first tokens nearly always are
  chosen); its check on real inputs had covered only a first chunk, where nothing is hidden. The chat's KL (0.0076) looked fine. Lessons: a mean KL hides a fault that starts at one position, so look at it by
  position; test masked attention with rows that see nothing for a while; and a cause that is only assumed is not an answer to a number that rose.
- The new kernel's own rounding is up to twice the old one's (a second chunk, layer by layer: 0.31 - 0.57 % off exact sums against 0.17 - 0.51 %): a scale for 64 keys instead of 16. The KL does not show it.

At 80,000 tokens of context (140,000 allowed, drafts on), the build before against now: a prompt of 4,096 tokens 520 -> 1,252 tok/s, plain generation 25.6 -> 27.6, with drafts 40 - 42 -> 44 - 50. The 32 tokens
after a 4,000-token turn there are the same in both.
