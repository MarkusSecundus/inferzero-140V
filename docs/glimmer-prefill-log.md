# Muse Glimmer 1.5 prompts on the Arc 140V: work log from 2026-12-30

What was tried, what it gave, why. Laptop: Arc 140V (Xe2-LPG, 8 Xe cores, 64 engines), Balanced mode, plugged in; the
file UD-Q4_K_XL (Meta's INT4); a chunk is 4,096 tokens unless said.
The goal (the user): prompts as fast as the chip allows, first; then generation, where drafting has to pay off.

**Where it stands.** The new kernel for the matrix products (`g4_mm`) is finished in a test bench: 93 - 95 % of what the
chip allows on the large products, results checked. It is **not in the engine yet**. Its first form (one
input scale a token) turned out too inaccurate, see "Open". Every prompt speed below that is not marked "measured" is an estimate.

| Prompt, 4,096 tokens | tok/s |
|---|---|
| The engine today (measured) | 260 |
| With the new kernel, everything else as today, sustained (estimate) | ~480 |
| Everything but the products free, sustained (computed) | ~850 - 900 |

The kernels, the bench and the raw log (findings F1 - F49, with every number) are outside the repository:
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

## What made it faster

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

1. **Accuracy (answered 2026-12-30).** Inputs in 8 bits, all else exact, 628 tokens of C++ and English against f32, limit 0.015:
   one scale a token **0.0307, too coarse** (largest 0.48), although Meta trained the model for it; one scale for 256 columns
   **0.0021**. So the kernel takes scales for 256 columns. The 16-bit outputs are still to be checked, in the engine.
2. **Into the engine:** a strategy of its own beside `zero/gemm/strategies/h8_xt.h`, after the pattern of `GpuWeight::xj`; the
   check of the scales at loading; the three-piece form for `down` only.
3. **Generation must read the same weights.** Today it reads the Q4_K rows; holding both would take 15 GB more.
4. The other ~3.5 s of a chunk: attention onto the matrix units, the small kernels merged and in 16-bit floats.
5. Later (the user's idea): the NPU beside the GPU, `--npu on` ([npu-experiment.md](npu-experiment.md)). It gave 15 - 20 % on the
   125H. Its shares would have to be measured anew here, and both chips share the power limit above.
