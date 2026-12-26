# Qwen4 35B-A3B on the Arc 140V: work log from 2026-12-26

What was tried, what it gave, why. Laptop: Arc 140V (Xe2-LPG, 8 Xe cores), Balanced mode, plugged in; the file
UD-IQ4_XS; fast mode. The goal (the user): the best speed of prompts and generation, coding ability not worse than the
UD-IQ4_XS file has today, or by 1 % at most.

## Where it stands

| | Before | After the night of 12-26 |
|---|---|---|
| Prompt, 4,096 tokens in one chunk | 750 / 709 tok/s | 1,689 / 1,656 |
| Prompts of 16 / 64 / 300 / 1,000 tokens | 89 / 204 / 340 / 785 | 121 / 367 / 944 / 1,583 |
| One generated token on a fixed text, 4,096 tokens deep | 35.5 ms | 30.6 ms |
| A drafted pass of 4 rows on the same text | 59.2 ms | 46.0 ms |
| Generation with drafts, two code requests | 44.5 tok/s | 44 - 51 |
| GPU memory (32K of context) | 22.2 GiB | 21.8 GiB |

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

### Mixers of 1 - 8 rows (`hx1_*`, `ARC_HC_TURN`)

Their two matrices turned in place (down) and read from the file's Q6_K turned (up); the old int8 copies are gone, 0.38 GiB less memory.
A drafted pass 50.4 -> 45.7 ms, one token 31.5 -> 30.1.

### The output head in two steps (`head_q.cl`, `ARC_HEAD2`)

A 2-bit rotated copy (127 MB, 25 for the drafts' head) scores every token; the best 512 (drafts: 128) are computed again from the file's Q6_K rows.
4.6 -> 1.3 ms. The best tokens are exact; the rest keep their coarse scores: KL 0.00007 for the head alone, the same best token at 99.88 %. Sampling
with a very high temperature sees the coarse scores of rare tokens.

### The DeltaNet of a prompt chunk (`gdn_xm.cl`, `ARC_GDN_XM`; after the merge candidate b692fb3b)

`gdn_recur` sweeps each head's 128 x 128 state twice a token, in f32: 10 ms a layer. The recurrence is linear in the update vectors, so 16 tokens are solved at once: the
state times the keys and queries, the keys times each other, one 16 x 16 triangular inverse a head, the outputs and the state's update, all as products of halves on the matrix units.
**10 -> 0.98 ms a layer**, now bound by reading and writing its rows (103 GB/s). Against a run in doubles the outputs and the state are 0.05 - 0.07 % off after 4,096 tokens, no more than
after 16. In the engine: 4,096 tokens 1,677 -> 1,915 tok/s, KL 0.0076 -> 0.0079. The older chunked forms (`ARC_GDN_CHUNK`, `ARC_GDN_AHEAD`) had the same idea with
a barrier or a launch a step; here a thread owns 16 rows of a state and never waits for another.

### Dense products of a prompt chunk

`ARC_H8` (rotated int8 inputs) with `gemm_xw.cl`, which existed and was off for Qwen4 on this GPU: 750 -> 855 tok/s alone. On by default now.

## Tried and dropped

| Idea | How tested | Why it lost, and is that known | Not tried | Sure it is a dead end? |
|---|---|---|---|---|
| Clipping the experts' inputs at a quantile | emulated in the quantizer, KL 0.031 | known: the few large values carry the signal | a clip chosen per layer | fairly, one scale without a clip is fine |
| A scale a 32-block beside the row's | emulated, KL 0.0065 against 0.0070 | known: it costs a table lookup a block for a difference as large as any rounding change | - | yes for speed |
| 2D prefetch of the next rows (records as in the file) | kernel alone, no change | assumed: the misses are bound by the memory system, not by their latency | prefetch into L3 only | with turned records there is nothing left to win |
| The DeltaNet's other prompt forms (`ARC_GDN_AHEAD=1`, `ARC_GDN_CHUNK=3`) | profile of a 4K chunk: 401 and 722 ms against 301 | assumed: both were written for GPUs with more bandwidth a core | an own blocked kernel in halves | no: 300 ms is three times what its bytes need |
| Smaller forms of the 8-bit dense matrices (`ARC_DENSE_BITS`: 6 or 5 bits made at load) | KL of the prompt path 0.0076 -> 0.0085 (6 bits) / 0.0116 (5); a token 30.4 -> 29.6 / 28.7 ms | not dropped: a trial, off. 6 bits gain half of what their bytes promise, because today's Q6_K kernel is slower than the Q8_0 one | the matrices turned as the mixers' are | no |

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
