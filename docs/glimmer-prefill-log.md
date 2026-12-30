# Muse Glimmer 1.5 prompts on the Arc 140V: work log from 2026-12-30

What was tried, what it gave, why. Laptop: Arc 140V (Xe2-LPG, 8 Xe cores, 64 engines), Balanced mode, plugged in; the
file UD-Q4_K_XL (Meta's INT4); a chunk is 4,096 tokens unless said.
The goal (the user): prompts as fast as the chip allows, first; then generation, where drafting has to pay off.

**Where it stands (2026-12-30, 04:45).** All of it runs in the engine, on by default for this file on Xe2-LPG:

| | 2026-12-29 | Now |
|---|---|---|
| Prompt, 4,096 tokens | 260 tok/s | **725 - 733** warm, 828 in the first round on a rested chip |
| Prompt, 65 tokens, first token | 1,740 ms | 258 ms |
| One token at a time | 6.15 tok/s | 6.9 |
| With the DFlash2 drafter (greedy, C++, 160 tokens) | 8.1 tok/s | 13.4 |
| GPU memory, context 32,768 | 16.6 GiB | 15.0 GiB |
| KL against f32, 2,600 tokens (limit 0.015) | 0.0014 | 0.0020 |

What runs in a chunk (`--prof`, 5.5 s): the products 78 % at 46 - 49 TOPS (about what the warm chip's clock allows), the
attention 7 %, the passes over the rows between the products 14 %.

| Part | Files | Switch |
|---|---|---|
| The products on 4-bit panels, generation's too, the passes between them | `zero/kernels/gemm_g4.cl`, `zero/gemm/strategies/g4.h` | `ARC_GEMM_G4=0`, `ARC_G4_PANELS=0`; `ARC_G4_MIN` (rows, without the panels) |
| The attention | `zero/kernels/attn_sw.cl`, `zero/gemm/strategies/attn_sw.h` | `ARC_ATTN_SW=0`; then `ARC_ATTN_FXW=1`: `attn_fx` with a window |

The benches and the raw log (findings F1 - F77, with every number) are outside the repository:
`~/.inferzero/bench-states/glimmer/prefill/`.

## The limits

**The matrix units:** 64 engines x 512 int8 operations a clock = 32.8 TOPS a GHz. **The clock does not stay up**
(`src/chip_log.h` beside the bench):

| State | Clock | Whole chip | Ceiling |
|---|---|---|---|
| The first seconds | 1,950 MHz | not measured | 63.9 TOPS |
| Then, "heat limit" | 1,575 - 1,660 MHz | ~31.7 W | 52 - 54 TOPS |
| After ~20 s, "power limit" | 1,300 - 1,400 MHz | 17.5 - 21.9 W | 43 - 46 TOPS |

The last state sinks further the longer the chip has worked: 21.9 W at the start of an evening of tests, 17.6 W at its end.

**The model:** 50.3 G operations a token in its products (52 layers; E 6,656, F 19,968, 32 heads x 128, 2 key / value
heads). So at most ~1,270 tok/s at full clock and ~850 - 900 sustained, with everything else free. The first goal of
800 tok/s is out of reach for long prompts.

**Today's chunk**, `--prof`, 15.5 s: the products with the unpacking of their weights ~12.0 s (down 5.8, up 2.1, gate 1.6,
unpacking 1.4, the others 1.2), attention 1.5 s (not on the matrix units), the small kernels ~2.0 s.

## The file: Meta's INT4, without loss

- In every Q4_K superblock looked at, all eight sub-blocks have **the same scale and the same minimum** (10 matrices, up to
  195,000 blocks each, 100 %). So the weights are 4-bit codes with one scale and one offset for 256 values of a row.
  Every matrix must be checked when it is loaded, with the old route for one that fails.
- The offset is free: 1.3 - 13.7 codes, 7.50 on average. It cannot be rounded to a whole code or left out.
- The matrix units multiply packed 4-bit codes directly (`dpas.s4.s8`, inline vISA). Nothing has to be unpacked, and half
  the bytes are read. It does **not** double the products a clock (Intel's vISA documentation, DPAS.md, and measured).

## The kernel as it is

`y = s_token * sum over the groups of 256 columns (d * sum((code - 8) * a) + (8 d - m) * sum(a))`

- A work-group is a whole core: 32 threads of 256 registers, 256 tokens x 128 outputs. A thread has 32 tokens x 32 outputs,
  its sums always in registers.
- **Inputs and weights come through the L1 cache**, no local memory. Each thread fetches its share two windows (128 columns)
  ahead for the whole core; the next half window is loaded into a second set of registers during the products.
- **One loose split barrier for each 256 columns.** Without any, single runs fell from 60 to 15 TOPS (the threads drift apart).
- A group's sums are scaled just before the block's first product of the next group, which starts from zero by itself.
- The offsets are a small product of their own in 16-bit floats, under 1 % of the work.
- A tile's outputs are written during the next tile's products, as **16-bit floats**.
- Two token blocks (512 tokens) share a weight block (`rgroup 2`).
- `down` only (19,968 columns): the columns in **three pieces**, partial sums as 16-bit floats in the output array. A core
  goes over all its output blocks for one piece, so the piece's inputs stay in the L2 cache.

Median of short runs at full clock, random data, checked against doubles (today's times without the unpacking of the weights):

| Product | Engine today | `g4_mm` | TOPS (of 63.9) |
|---|---|---|---|
| down, 6,656 x 19,968 | 111 ms | 18.7 ms | 58 |
| up / gate, 19,968 x 6,656 | 40 / 30 ms | 18.1 ms | 60 |
| q / attention gate, 4,096 x 6,656 | 6.0 / 6.4 ms | 3.75 ms | 60 |
| o, 6,656 x 4,096 | 6.3 ms | 3.80 ms | 59 |
| k / v, 256 x 6,656 | ~0.5 ms | 0.31 ms | 45 |

Why k and v stay at 45 is not known (not the division of the work, that was checked); they are 1 % of the time.
Error against a typical output, rms: 2e-4 with 16-bit outputs, 2.8e-4 for down in three pieces, 9e-8 with 32-bit ones.

## In the engine

**The panels are the only copy of the weights.** Each matrix is uploaded, turned on the GPU (`g4_turn`, ~70 GB/s) and its
file rows freed: 8 % fewer bytes a token (13.76 instead of 14.91 GB), no staging buffers, loading 17 -> 14 s. Every superblock
of the file's layers has one scale and one minimum (checked at loading); the DFlash2 drafter's matrices too, so it runs on
the same kernels: 34 instead of 96 ms a pass.

**Generation (`g4_mv`)** reads the panels with the matrix units too: 99 - 105 GB/s on every large matrix, the memory's limit
(the old kernels: 92). **A pass of 2, 4 or 8 rows takes the time of one** (down: 0.656 ms at 1 and at 8 rows): the matrix
unit is at 5 % of its rate. This is what makes checking drafts cheap. Fetching ahead costs a third here: a thread reads one
unbroken stretch.

**Input scales: one for 256 columns.** One scale a token: KL 0.031, too coarse, although Meta trained the model for it.

**Between two products one pass over the rows** (`g4_pnq`): the product through its output norm into the residual, the next
norm, rounding, the next product's tiles, 91 GB/s. Before: four launches, and a float copy nobody read. 970 -> 340 ms.

**The attention (`attn_sw`)**: 1,403 ms on DP4a -> 939 as `attn_fx` with a window -> **401 ms**.
- `attn_fx` spent its time beside the products: rounding P to 8 bits, packing it, scaling every sum (matrix unit 13 % busy).
- Now V is turned into halves once a chunk (3 ms in all) and P goes into the product as the softmax leaves it. No rounding,
  no packing, and seven times closer to the exact values (rms 2.1e-4 against 1.6e-3 of a typical output).
- What limits it now: 12 KB of K and V a thread and step for 8 rows, ~130 bytes a clock and core out of L1.

**How far a KL can be read.** On texts of ~650 tokens a harmless change of the rounding moves the mean by 0.0003 - 0.0005 and
the largest value at random. I took two such moves for causes, one even for proven; measuring the values themselves showed
that it could not be. Fine comparisons need a longer text: 2,600 tokens (noise ~0.0002), 35 minutes of `ref_forward`.

## What made the product kernel faster

TOPS at full clock, `down` / `up` / `q`; versions 1 - 5 the best run, 6 and 7 the median.

| Version | TOPS | What changed |
|---|---|---|
| 1 | 47 / 47 / 46 | 4-bit weights straight into the matrix units, a ring of windows in local memory (as `gemm_xl.cl`) |
| 2 | 52 / 52 / 52 | Scaling a block's sums next to its next product, no clearing, the offsets apart |
| 3 | 42 / 47 / 46 | Outputs under the next tile's products, **but with branches between products: slower** |
| 4 | 53 / 52 / 49 | The same without branches, the order held by `fence_sw` |
| 5 | 60 / 57 / 58 | Through L1 instead of local memory, no barrier: fast, but unsteady |
| 6 | 58 / 56 / 57 | One loose barrier for each 256 columns: steady |
| 7 | 54 - 58 / 60 / 60 | 16-bit outputs; rewritten so that it is safe (rules below) |

The large steps, with their causes:

- **Barriers cost ~15 %, and no stall counter shows it.** Version 4 without its barriers: 59.0 against 51.5 TOPS, while the
  samples gave under 1 % "Synchronization". Barriers keep the four threads of an engine in step; all do their other work at
  the same time and the matrix unit has nothing to do. The cost is measured; "in step" is the explanation that fits.
- **Work at the end of a group** (integer to float, scale, clear) cost the first version a fifth of its speed: 47.7 TOPS with
  it, 60.5 without (wrong results on purpose).
- **Outputs cost by their bytes.** Without them 60.8 instead of 56.6 TOPS (q); as 16-bit floats 59.3. When, in what shape and
  with which cache policy they are written makes no difference.
- **Less memory traffic is less energy.** `down` in three pieces reads 0.93 GB instead of 1.57 a launch (VTune). At full clock
  that gains nothing; under the power limit it is 2.4 % faster, and always steadier.

## What did not work

| Idea | How tested | Result | Cause | Not tried | Dead end? |
|---|---|---|---|---|---|
| Tiles of 24 tokens x 48 outputs (12.5 % fewer loads from L1) | Full clock and sustained, up and down, 2 and 3 token blocks, evenly divided and not | A tie at best; 6.6 % slower at down's real size | The GPU does draw less, but a core's block is only 192 tokens, so more weights come from memory (from the watts; no cache counters). 6,656 outputs do not divide either | 16 x 64, 40 x 24 | ~90 % |
| A second fetch ahead, into the L2 cache | 40 paired rounds; sustained | 0.46 ms faster on down at full clock, **slower sustained** (up 42 against 43 TOPS) | More requests, lower clock (1,350 against ~1,395 MHz) | Only for the first seconds of a prompt | Yes while power limits |
| Six pieces for down | Sustained | 3 - 5 % slower than three | Partial sums written and read twice as often (assumed) | Two pieces | ~80 % |
| Four token blocks with three pieces | Sustained | 4 % slower | Inputs of 1,024 tokens no longer fit L2 beside the weights (assumed) | - | ~80 % |
| 8 or 16 token blocks on one weight block | Version 1, full clock | Half the speed | The same (assumed) | Again with version 7 | ~90 % |
| Outputs spread over more steps; in tiles; other cache policies | Version 7, medians | No difference | Only the bytes count | - | ~90 % |
| More barriers (2 or 4 a group) | Version 6 | 7 - 16 % slower | As above | One every two groups | Yes |
| Fetching 3 - 5 windows ahead into L1 | Versions 5 and 6 | Equal or worse; 5 very unsteady | L1 overflows (assumed) | - | ~80 % |
| Attention with 16 rows a thread | Bench: 128 tokens right, 300 behind 3,000 with the window | The GPU lost, then hung | **Unknown**: no spill, no address outside the buffers found | Loop lengths between, the window off, fewer registers | ~30 % (~2 % of a chunk to win) |
| Fetching ahead in `g4_mv` | One row, 8 groups ahead | A third slower | Only costs messages: the stretch is unbroken | - | ~90 % |
| `attn_q8x`, the bit-identical twin on the matrix units | A chunk | 1,403 -> 1,332 ms | 4 rows a product, half the operand empty: the sums were not the limit | - | Yes |

## How to measure kernels here

- **Sustained, not short.** Two of the choices above come out the other way round in a short test. ~18 s of load first, then
  each form alone for 4 - 5 s, forth and back (A B B A), its second half counted, clock and watts printed beside it
  (`sus.sh`). A stretch whose clock or watts are off is left out. Compare only inside one process.
- Short tests: forms in turns within a process, paired differences, median and slowest run. An average hid runs at a quarter
  of the speed; medians of two processes differ by 1 ms of 19.
- **Take one part out and time the rest** (results wrong on purpose). That found every large step here. Stall samples did not:
  "Active" there does not mean that the matrix unit works. Read "XMX active" from VTune's counters.
- **Check that the work divides over the cores** in the size measured. 24 x 48 "won" by 9 % at 6,912 outputs and lost by 6 % at
  6,656 for this reason alone. An uneven division cost about twice its idle share (seen, not explained).
- Judge 16-bit results against a typical output, not each against itself: outputs near zero fail a relative limit through
  rounding alone.
- **The f32 reference on the CPU** (`tools/ref_forward`) takes ~0.5 s a token for Glimmer plus ~10 s (2.1 s a token before
  2026-12-30; the same log-probs bit for bit, `REF_SLOW=1` for the old loop). It rounds the inputs itself, so a rounding can be
  judged before any kernel exists: `REF_Q=all REF_QB=row` (one scale a token) or `REF_QB=256`, compared at every position with a
  compact reference (`REF_ALL=1 REF_COMPACT=2048`) given as the last argument.
- Convert test data with `_mm_cvtps_ph` / `_mm_cvtph_ps`: the units take denormal 16-bit floats as they are, a home-made
  converter did not.

## Rules for kernels with inline vISA

Nearly every one of these was learned by breaking it:

1. **What inline code changes in place is defined once, before the loop, by inline code.** Defined as `= 0` it is folded to a
   constant (outputs all 0). Defined again in the loop, or under an `if`, the compiler keeps two copies and spills.
2. **It is also read by inline code only.** The compiler believes it never changes and may read it too early.
3. **Such a kernel must not spill:** the copy brought back is an old one, the results are wrong, small sizes can still be right.
   Ask the driver (`zeKernelGetProperties`, `spillMemSize`) and refuse to run it. `ClRt::spill_bytes()` always says 0.
4. **No branches between products.** At each one the compiler waits for nearly all outstanding work.
5. **The order in the source is not the order in the code.** The compiler gathers products with the same weights and moves the
   rest in front of them. `fence_sw` holds the order, in pieces of 4 - 8 products. Read the disassembly (`ocloc`).
6. **Fetches ahead stay inside the buffer**, like any load. One past its end was in the version that lost the GPU on
   2026-12-30 (that version also spilled; which of the two did it is not known).
7. Loads from one base address with fixed offsets (`flat[X+0x100]`): fewer registers and instructions.
8. **Every thread of a work-group passes the same number of barriers**, those without tokens too, or the GPU hangs.
9. A spill's cause is found by taking the kernel apart offline (2 s a try with `ocloc`), not by thinking: three guesses were wrong.

## For other kernels (not tested)

- `gemm_xl.cl` (Qwen4's rotated products, 71 - 78 % of the peak) has the ring in local memory and the barriers that cost 15 %
  here. The way through L1 is the first thing to try.
- Kernels that unpack 4-bit codes to bytes only to multiply them; kernels with a scale for each block of columns.
- **Qwen4's kernels were chosen with shorter tests.** Whether those choices hold under the power limit is not checked.

## Wrong on the way

So that nobody takes them from the raw log: the loss left in version 6 was "thinly spread" (it was the outputs); outputs cost
because of their burst (it was their bytes); phases in stall samples show how much time can be won (they do not); 575 tok/s
with the new kernel (at a clock the chip does not hold); k and v are slow because
their work divides badly over the cores (it does so only in the three-piece kernel, which is why only `down` uses that one).

## Open, in this order

1. Generation (below): the small kernels between the products for 1 - 16 rows (14 of the 27 ms a check of 16 takes longer
   than one row), the drafter's products and attention (33 - 37 ms a pass).
2. Prompts, small: q / k / v in halves (~1 %), the residual in halves (accuracy?), the SwiGLU rounded inside the up product
   (328 MB less traffic a layer), the attention with 16 rows a thread.

## Generation (2026-12-30)

`g4_mv` (in `gemm_g4.cl`) multiplies 1, 2, 4, 8 or 16 rows with the same panels. It reads 103 - 106 GB/s, the most this chip's memory gives a
kernel, so the rows after the first are free: the FFN's down matrix 0.646 ms for one row, 0.650 for two, 0.657 for eight, 0.667 for sixteen.

- **Input scales.** One for 256 columns, as the prompts have them, gave a KL of 0.0036 on 628 tokens; one for 32 columns (`-DS32`: eight
  products with sums of their own) gives 0.0011, as the old kernels did (0.0012), in the same time. Only the scales were changed: the cause is
  proven.
- **Plain and drafted text the same.** They parted at the 7th token of a test, at a near tie. Two causes: the sums were split over 64 threads
  for 1 - 2 rows and over 32 for more (now 32 for all, 1 % faster as well); and with a drafter loaded the prompt ran two launches between two
  layers instead of the fused one, because the drafter's capture used the same buffers (now it has its own place meanwhile, `G4Tiles`). The
  8-bit rounding turns a difference in the last bit into a new draw of the whole rounding noise: 0.16 rms on the logits after 65 tokens, while
  the KL stays the same. So two drafting settings can only be compared once the text no longer depends on them: a first comparison of cut-offs,
  14 against 20 tok/s, was one of different texts.
- **The output head** is INT4 as well but was left out, because it is loaded before the layers: one row 7.4 -> 6.6 ms, 8 rows 14.6 -> 6.7,
  16 rows 6.7 (its soft cap is in the kernel, `-DSOFTCAP`).
- **An attention for 1 - 16 rows** (`attn_few.cl`, `ARC_ATTN_FEW`). `attn_split` read the keys again for every four rows, 4 + 4 launches a
  layer for 16 rows, and past 8 rows the prompt's attention ran, whose sums are not a single token's. Now 8 rows a thread on the matrix units,
  one launch: 33.6 -> 6.5 ms for a check of 16 rows at 3,600 tokens. The keys are dealt out by their position to 8 partial sums, however many
  threads make them (4 with 16 rows, 8 with one: each the faster), and a row's bounds come from its own keys only, so its bits do not depend on
  the pass. The counters said arithmetic, not memory (13 GB/s): 1,230 instructions for 32 keys, 16 of them products. Leaner: the weights packed
  into bytes by 48 instructions of inline vISA instead of ~200, the output rescaled only when a row's maximum grew, infinities tested once;
  the next keys fetched into the L1 cache: 20 - 30 % less.
- **A check of 16 rows: 169 ms, one row 142.5.** The rest of the difference: products 7 ms, attention 5, the small kernels between the products
  14 (not fused yet for few rows).

## Drafting: a tree in one check (2026-12-30)

There is no MTP head for this model; Meta's "assistant" is the DFlash2 drafter. What to do with its 15 places was simulated first: the drafter's
candidates and the model's probabilities recorded at every token of three answers drawn at temperature 1 (1,986 tokens), each method walked
along the same text with the measured times.

| Method | tokens a pass | tok/s, simulated |
|---|---|---|
| a path of up to 7 drafts, cut at 30 % (until now) | 3.48 | 20.3 |
| a path of 15 | 4.04 | 23.6 |
| a tree of 15, the places' own probabilities (DDTree) | 4.66 | 27.2 |
| the same with DFlash2's pair score (PASTree) | 4.85 | 28.3 |
| a path of 15 that sees the sampler's random numbers | 4.34 | 25.3 |
| **a tree of 15 that sees them (DICE)** | 5.28 | 30.8 |
| a tree of 31, if 32 rows took 158 ms | 5.77 | 31.4 |

Built: the tree of 15, with the random numbers where the tokens are drawn. Measured, five prompts (three from coding sessions of 2,000 to 16,600 tokens), 250 tokens each, the
same text in every method:

| | path of 7 | path of 15 | tree | tree + numbers |
|---|---|---|---|---|
| tok/s, all | 17.1 | 18.2 | 21.7 | **23.2** |
| tokens a pass | 2.5 - 4.8 | 2.8 - 6.9 | 3.5 - 7.6 | 3.9 - 8.3 |

The pass is longer than the simulation's (a check 167 - 177 ms, drafting 33 - 37 against 146 and 25), hence the lower speeds.

**How a tree is checked with the bits of plain decoding** (`attn_few.cl` -DTREE, `strategies/attn_few.h`). A row has the position of its depth, but its key lies in
the cache at its row's place. `attn_tail` therefore lays the last two blocks of 16 keys out for every row, as they would be had its branch been decoded alone; the
attention reads those row by row and all earlier keys once for all rows. An accepted branch that was not the first is moved together afterwards (`attn_move`). Plain, path
and tree: the same 200 to 250 tokens on six texts, 60 of 60 rows of logits bit for bit at 3,600 and at 16,600 tokens.

**Shorter passes since.** The kernels between the products are the prompt's merged ones, laid out for 1 - 16 rows (`-DFEW`, a scale for 32 columns, floats between
the products: KL 0.0011): 15.2 -> 6.0 ms in a check of 16 rows, a token 1 - 2 ms less. The drafter's attention read 32-bit keys again for each of its 16 rows, 1.6 ms a
layer; now its context is int8 in the model's own blocks and `attn_few` does it (`-DSPAN`): 8.1 -> 0.7 ms a pass, the ring 168 -> 43 MB, the same number of passes on
two texts. A check 163 - 172 ms, drafting 28 - 29. The first of the five prompts: 23.7 -> 25.6 tok/s on the same text (the path of 7: 17.5).

**Dropped, both simulated on the three recorded answers:**
- *Copied text as a branch of the tree* (the continuation of the longest earlier match of the last tokens, from 2 to 12 tokens on, in place of the least likely
  drafts): -0.5 to +0.3 %, 18 of 1,986 tokens won at best. Assumed cause: DFlash2 sees the last 2,048 tokens and copies by itself. Not tried: answers that repeat a file
  from further back. No gain for such texts: 85 % sure; for long edits: 50 %.
- *Stopping where more drafts do not pay* (Zhang et al., "Cost-Aware Diffusion Draft Trees for Speculative Decoding", 2026,
  [arXiv 2606.01813](https://arxiv.org/abs/2606.01813)): with the measured times it never stops before 15. A pass costs ~190 ms whatever it checks, the last 8 rows 15 ms.
  It would matter where rows cost more. 95 % sure.

**Several requests at once** draft a path each, not a tree, and are checked together (3 drafts each: 195 ms against 337 in turn). Without drafts two take the time of one
(148 against 145 ms).

**Watch the passes, not only the text.** A table of the drafter's input that was too small made its drafts worse (55 passes instead of 49 on one text); the text was right
all the same, as it must be.

**A fault on the way**, seen only because every method must write the same text: a block of the branches that all rows of a thread see whole took its rounding bound from
the first row's scales. It needs rows 9 - 16 all deep in the tree; the first 200 tokens tested never had that.

## Reasoning prose: what the drafts miss (2026-12-30)

A coding session at temperature 1 ran at 30 - 70 tok/s in tool calls and at 17 - 19 in long reasoning, with ~193 ms a pass in both: 13 tokens a pass at best against
3.2 - 3.6. Recorded for this: four answers of almost pure reasoning after 11,700 to 18,200 tokens of such a session, 3,250 tokens, the drafter run at every one of them. The simulation
of the engine's method gives the tokens a pass of the real runs: 3.01, 3.73, 3.48, 3.50 against 3.00, 3.73, 3.47, 3.50.

**Found: words that could not be drafted.** The drafter read 65,536 of the head's 202,048 rows (`ARC_MTP_VOCAB`, the GPU kind's default), and 4.6 % of the tokens stood
outside that list; the same share in 477,000 tokens that other models wrote in coding sessions. The list was made from this repository's files and a few answers in Indonesian, Chinese and
Spanish, and filled up with the lowest token numbers of every script: " concise", " analogous", " continuity", " Probably" and "_wall" were missing. 27 % of
these tokens had not stood in the conversation before, so adding the conversation's own words would not do. Each one ends its pass.

| Tokens a pass, the same text | list of 65,536 | whole head |
|---|---|---|
| four answers of reasoning, simulated | 3.41 | **3.59** (+5.3 %) |
| four coding prompts, 300 tokens each | 4.69, 4.11, 9.09, 4.55 | 4.76, 4.48, 9.09, 4.55 |

Measured as shipped (`runz`, temperature 1, the same text in every run, that of plain decoding where it was compared): the first 450 tokens of one answer, old - new - new - old,
15.1 / 15.8 -> 16.5 / 16.9 tok/s (+8 %, 3.10 -> 3.41 tokens a pass); 350 of another 16.6 -> 18.1 (+9 %, one run each). Over the four whole answers less: +5.3 % tokens for ~2 % longer
passes. Drafting 28 -> 31 ms a pass; GPU buffers 16.82 -> 16.61 GiB.

With DFlash2 the head is read once for all 15 drafts, 697 MB at ~100 GB/s, so the whole of it costs ~4 ms of a ~195 ms pass. It is now the default beside a head in 4-bit panels
(`dfl_full_head`), and the list's own copy, 225 MB, is gone. `ARC_MTP_VOCAB=N` brings a list back. Not built: a better list. The listed tokens, then those in plain ASCII, 131,072 rows,
leave 0.02 - 0.06 % outside and would save ~2 ms, 1 % of a pass, for 470 MB more memory than now.

**Tried on the recordings and dropped** (tokens a pass on the four answers with the list, 3.41 as it is):

| Idea | Result |
|---|---|
| Zero Entropy's score, softmax(beta log u / q) (Yau, Re, Liang, "Zero Entropy Speculative Decoding", 2026, [arXiv 2612.25280](https://arxiv.org/abs/2612.25280)), beta 0.12 - 1 | 3.15 - 3.32 |
| Pando's mix of the drafter's probability and the noisy score (Dumoulin, Kwon, Pal, Li, Vivekraja, Verhelst, "Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding", 2026, [arXiv 2611.32269](https://arxiv.org/abs/2611.32269)), 0.1 / 0.25 / 0.4 | 3.43 / 3.39 / 3.33 |
| other alpha and sigma, 12 pairs | 3.17 - 3.41 |
| weights fitted for each depth, judged on the text left out: the three terms alone; with the model's own last probabilities after the same one or two words, the last block's guesses, the probability before a candidate | 3.34; 3.33 - 3.36 |
| a second pass of the drafter that knows the first draft | 3.31, and 29 ms more. The block predicts no better with a word filled in: it was not trained that way (assumed) |
| 31 drafts instead of 15 | 3.66 (+7 %); 32 rows would cost ~14 % more time (an estimate) |
| a small correction of the drafter's last state, n + U V'n, rank 8, trained on three answers, judged on the fourth (whole head: 3.59) | 3.48 - 3.54: the first draft gets worse, the training texts are learned by heart (ranks 2 and 32: the same in the error, not walked) |
| temperature 0.8 / 0.6 instead of 1 (another text; two answers, 3.97 and 3.23 at 1) | 4.23 and 3.15 / 4.23 and 3.23 |

How sure: the scores are at their best, 95 % (differences under 1 % are noise). The second pass, 90 %. The correction, 60 %: 2,400 places are few, 50,000 were not tried, nor training the drafter's own
layers. Acceptance does not fall along an answer (3.29, 3.19, 3.20, 4.07 by quarters), so training during the answer has no decay to repair. What limits the drafts now is how well the
drafter knows this model's prose; only a better drafter changes that.

## Other DFlash2 drafters, and shorter passes (2026-12-30, evening)

**Three drafters trained further than Meta's, none better here.** Passes needed for the same text at temperature 1 (fewer is better; every drafter writes the same tokens):

| Drafter | four coding prompts, 300 tokens each | reasoning, 850 | reasoning, 850 | reasoning, 700 |
|---|---|---|---|---|
| Meta's (Q4_K_M, its INT4) | 229 | **263** | **214** | 188 |
| [DBlaze-P8](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8) (Q8_0; all its weights trained on 6,000 prompts) | 229 | 264 | 217 | **182** |
| [W71](https://huggingface.co/Smashdowne/Muse-Glimmer-1.5-30B-R9700-DFlash-W71) (3-bit feed-forward; blocks of 32), 16 places | 232 | 267 | 224 | |
| the same, all 32 places (a test build) | 229 | | 223 | |
| [Q2_K-tuned2](https://huggingface.co/zcomputerwiz/dflash-Muse-Glimmer-1.5-30B-Q2_K-tuned) (coding agents' transcripts) | **226** | 277 | | |

Their authors report +2 to +6 % (DBlaze-P8, temperature 1) and +3.6 % on agents' work (Q2_K-tuned2, against its own first version) on other texts. How sure that none pays here: 85 %; 3,600 tokens of one user's kind of work. Not tried: DBlaze-P8
in 4-bit panels (a tie would stay one), merging drafters.

Two things learned from their files: W71's feed-forward matrices are 3-bit values in Q4_K blocks (all codes even) whose minimum is that of sixteen levels, so every value lies half a step too low:
0 of 4,485 drafts were right until the loader put that straight (`dfl_half_step`). And GGUF type 27 (64-bit integers, a drafter's own word list) was refused by the reader.

**Where a draft step's 31 ms went:** 24 on the GPU (17.7 of them the drafter's products), the rest on the CPU with the GPU idle.

| Change | A pass |
|---|---|
| the drafter's ten convolution projections (BF16 in the file, run as Q8_0) as 4-bit panels, `ARC_DFL_CONV4` | -2.6 ms, the same number of passes on one text (67 / 67) |
| the tree of drafts: 2.0 - 4.6 ms on the CPU, not arithmetic but the SSD: its ~480 rows of the pair score's two tables lie in the mapped file, and Windows drops those pages while the model fills the memory (72 page faults a pass). Now the rows a step lacks are asked for in one call (`plat::prefetch_rows`), those used lately and the most frequent words' are kept (17 MB); the same call for the model's table of words | 0.56 ms |
| the block's mask rows kept instead of unpacked again, written without a round trip; Q4_K rows unpacked in AVX2 (the same bits over the whole table of words, 9.5 -> 0.5 us a row) | 0.7 -> 0.35 ms |
| q, k, v and the gate, and gate and up, joined: one launch each instead of four and two (`g4_join`, `ARC_G4_JOIN`), in the model and in the drafter | GPU time of a check 163.3 -> 159.5 ms, 803 -> 595 launches |
| the CPU asleep for most of a wait (`ARC_WAIT_NAP`, `zero/clrt.h` WaitNap): the driver's wait keeps a core busy, and CPU and GPU share one power limit | on a hot chip a check 175.9 -> 173.1 ms, 20.5 -> 20.8 tok/s (A B B A, 600 tokens) |

**Together,** the version of the morning against this one, 600 tokens after a prompt of 16,000, temperature 1, eight runs in turns (A B B A, B A A B): a pass 198.6 -> 193.3 ms (-2.7 %), of it drafting 30.2 -> 25.9. Plain
generation 147.2 -> 144.5 ms a token (A B B A). The texts differ in places (last bits), so tokens a second of single runs do not compare. GPU buffers 17.24 -> 17.17 GiB at 131,072 tokens of context.

**Sleeping on Windows:** its own `Sleep` wakes 9 - 24 ms late (the clock ticks every 15.6 ms), the high-resolution waitable timer 0.1 - 0.6 ms, with a window and without, once 6.8. So only that timer is used, a GPU found done
on waking shortens the next nap whatever the clock said (else a late one would grow), and where every fourth is over 2 ms late there are no more. On for Muse Glimmer and, measured the same evening, Qwen4 ([qwen4-decode-log.md](qwen4-decode-log.md)); other models are not measured.

**The KL after joining: 0.0013 instead of 0.0011, and why it stays.** Two texts, token by token: 0.00108 -> 0.00130 and 0.00092 -> 0.00128, on the second almost all of it from one position (0.26). Every product of that text was then computed both ways: 72,072
products, the largest difference 1.6e-5 of a row's size. So only the last bits differ. The kernels as they were, with their work split among the threads in three other ways (only the last bits differ there too), give
0.00129, 0.00128 and 0.00126 on the same text, with a jump of 0.12 at another position and the first one raised as well (0.023, 0.016). The model has a few places where a last bit decides a rounding that decides a
lot; 0.0009 to 0.0013 is the spread of that noise. One text and one set of last bits cannot tell two kernels apart at this level.

**Dropped:** 4 or 8 work-groups a core instead of 2 in `g4_mv` (a check 172 and 171 ms against 167 in the same row of runs). **Not built:** the output head's rows reordered, so that the drafter reads only
the 131,072 likely ones of the same copy: ~2 ms a pass (an estimate); the drafter's small kernels merged: ~1 ms.

## Working buffers inside one another: 1.6 GiB less (2026-12-30, `ARC_G4_LEAN`)

With every matrix of the layers in 4-bit panels, much of what the engine kept for a chunk was for paths this model no longer takes, and most of the rest is never needed at the same time.
GPU buffers, a chunk of 4,096 tokens:

| | Before | After | Why |
|---|---|---|---|
| the products' buffer (`big_`) | 654 MB | 327 | gate and up are halves in a chunk; only passes of up to 16 rows write floats |
| the rows of prompts taken layer by layer (`x_all_`) | 545 | 0 | they save decoding the weights again for each chunk, and nothing is decoded here; the server allocated them for this model and never used them |
| the 8-bit rows and H8's copy of them (`aq_`, `h8_aq_`) | 491 | 0 | H8 is off, no product takes that form; the 82 MB still needed (the drafter, a few norms) lie inside `big_` |
| the attention's output, queries, scratch, V in halves (`o_`, `qi_`, `apart_`, `sw_vh_`) | up to 185 | 0 | inside `big_`: V's halves where q, k and v were once they are read, the output behind the gate |
| the float queries (`qrope_`) | 67 | 0.3 | only passes of up to 16 rows write them |
| the drafter's features (`dfl_acc_`, the product beside them) | 218 + 109 | 61 | the 2,048 positions its window holds instead of the two chunks they lie in; the product at `big_`'s end |
| the drafter's keys and values on their way (`dfl_ck_`, `dfl_cv_`) | 34 | 17 | 2,048 rows at once at most |

| GPU buffers | Before | After |
|---|---|---|
| `runz`, 32,768 tokens of context | 16.54 GiB | **14.92** |
| `serverz` as `zero-pi` starts it, 131,072 tokens | 17.17 | **15.55** |
| the same, two conversations | 18.17 | **16.55** |

These are the figures after loading. The product beside the features (109 MB) and V's halves (up to 67 MB at 131,072 tokens) were made by the first long prompt, so another 0.1 - 0.16 GiB is saved from then on.

**The map** is the comment at `lean_views` (`zero/engine_alloc.h`): what lies where in a chunk's attention, its feed-forward, between two layers, and in a pass of up to 16 rows. A shape that does not fit it gets buffers
of its own; several GPUs, other weights and `ARC_G4_LEAN=0` keep everything as it was.

**Checked bit for bit** (the logits after the prompt and of 40 - 60 drafted tokens, and the tokens a pass), before against after: prompts of 194, 3,611, 11,668 and 18,230 tokens; chunks of 512, 1,792 and 4,096; the
drafters DBlaze-P8 (8-bit) and W71; the server's answers with one conversation and with two at once.

**One GPU reset on the way:** a product's place had moved into `big_`, and the kernel that reads it still took the old buffer, which was no longer made: address 0. The short prompts' path without a drafter would not have
shown it. What finds such a thing before the GPU does: `runz --spill-scan --spill-dry` with `ARC_BUF_TRACE` makes every launch and runs none; a kernel form whose list of buffer arguments is shorter than in the old
layout's trace lacks one. `g4_into` now stops with a message.

**Two older differences found by it,** both rounding, neither in the server:

- `runz` took prompts longer than a chunk layer by layer, and there each input was rounded twice (8-bit rows, then the tiles) instead of once: logits up to 1.8 apart from the same prompt chunk by chunk, KL 0.000001
  after the prompt and 0.0004 a token later. Proven by sending chunks the same way: the prompt's logits are then the same bits. The lean layout goes chunk by chunk, so `runz` now gives what the server gives.
- Chunks that are no multiple of 512 rows (1,792) differ from the others by the last bits, KL 0.00003: the wide feed-forward product goes in three pieces only for full groups of 512, and its partial sums are stored
  as halves. Never in pieces, every chunk size gives the same bits.

## The NPU beside the GPU: a loss here (2026-12-30)

The Arc 140V's NPU runs the project's graphs ([npu-experiment.md](npu-experiment.md)). By default its compiler uses only part of
it: with the build flag `--config NPU_TILES="6"` 6 - 7 TOPS in int8 instead of 4.5, 5 in f16 instead of 3.4 (worth adding to
`npu_rt.h` for other machines). Under sustained load, in turns: the GPU alone 52.4 TOPS at 1,670 MHz; with the NPU beside it
38 - 40 at ~1,270, because both share one power limit. Together ~46: **12 % less than the GPU alone**. It would have to give more
than 12.5 TOPS for the same watts. Its fast form also needs one input scale a token, too coarse for this model. Not tried: 4-bit
constant weights, a drafter on the NPU. A dead end for prompts on this chip: ~85 %.
