# Qwen4 35B-A3B: where fast mode is inexact, and how it could carry a faster precise mode

For whoever maintains inferzero or wants to take parts of this branch. Measured on 2026-12-29 on an Arc 140V (Lunar Lake, Xe2-LPG, 32 GB
shared) with `Qwen4-35B-A3B-UD-IQ4_XS`, on this branch's kernels. Other GPUs and models: not measured.

## In short

- **Fast mode differs from precise mode in eight parts, and in no others** (generation: passes of up to 8 rows): with all eight made exact,
  4,064 of 4,064 places give the same probabilities to six digits. Two smaller ones join them deeper in a context, two more in prompts; with those
  exact too, the same there.
- **No one of them carries the error, and leaving one out is not enough.** The model amplifies small deviations: the smallest of the eight
  alone, 0.1 % off in the second layer, already gives half of the full KL.
- **In real conversations fast mode stays within the project's limit:** KL 0.007 - 0.010 over 2,592 tokens that the model wrote itself.
  Higher numbers (0.035) come from texts it would never write. 32 greedy tokens are the same as precise mode's in 20 of 42 cases; two
  runs of precise mode that differ by rounding alone: 33 of 42.
- **Fast mode's kernels could carry a new precise mode.** Guess: generation 10 - 20 % slower than fast mode, prompts 35 - 45 %, against
  today's precise mode about twice as fast in generation and several times in prompts. Nothing of it is built.
- **Today's precise mode disagrees with itself, and most of it is one default:** its prompt path and its small passes are KL 0.0127 apart, ten
  times what rounding explains. With `ARC_HC_W8=0` it is 0.0037 (below: "Precise mode's prompts"). It matters for every KL measured
  against a reference made by the prompt path.

## The eight parts

| | Part | Fast mode | Precise mode | Exact by itself with |
|---|---|---|---|---|
| 1 | Experts' input, gate / up and down | int8, one scale for a row of 2,048 (512) values | int8 in two passes, a scale every 32 | `ARC_MOE_TURN=0 ARC_MOE_XM=0` (scales), and `ARC_FN_EXP2=1 ARC_FN_Q2=1` (second pass) |
| 2 | Dense products' input (DeltaNet, attention, shared expert) | int8, one pass, a scale every 32 | two passes | `ARC_FN_Q2=1` |
| 3 | Router and shared expert's gate | int8 rows and input | the file's f32 rows, f32 input | `ARC_FN_RT32=1` |
| 4 | Attention's K / V cache | int8 | f16, scores in f32 | `ARC_FN_KV16=1` |
| 5 | DeltaNet's alpha / beta rows | int8 | f32 | `ARC_FN_AB32=1` |
| 6 | Mixers (hyper-connections) | sums in 16-bit floats | f32 | `ARC_HC_TURN=0 ARC_HC_XM=0` |
| 7 | Output head | a 2-bit copy scores all tokens, the best 512 again exactly | all rows, Q6_K | `ARC_HEAD2=0` |
| 8 | N-gram block (`ple_key`, `ple_value` in layer 1) | int8 rows and input | the file's BF16 rows, f32 input | `ARC_FN_PLE16=1` |

`ARC_FN_EXP2` and `ARC_FN_PLE16` are new with this document, made for the measurement. All are read when the model loads and are off by
default. They choose older, slower kernels: they show where the error is, not what an exact form has to cost.

**All eight at once:**

```
ARC_FN_PRECISE=0 ARC_FN_EXP2=1 ARC_FN_Q2=1 ARC_MOE_TURN=0 ARC_MOE_XM=0 ARC_FN_RT32=1 ARC_FN_KV16=1 ARC_FN_AB32=1
ARC_HC_TURN=0 ARC_HC_XM=0 ARC_HEAD2=0 ARC_FN_PLE16=1
```

**Deeper in a context** three switches more are needed. With the eight alone, passes of four rows are exact up to token 2,161, then KL 0.0023 (1,024 -
4,095) and 0.0055 (4,096 - 4,607), against 0.018 and 0.012 in fast mode; with these three 0.000000 at all 4,604 places of one English text:

```
ARC_QSA_XM=0 ARC_QSA_XM1=0 ARC_STEP1=0
```

- `ARC_QSA_XM`, `ARC_QSA_XM1`: the choice of key blocks for the sparse attention (from 4,096 tokens on) in int8.
- `ARC_STEP1`: one token's merged launches. They change rounding only, by their own description; the attention over other splits of the keys is one of them,
  which fits a difference that begins only where there are many keys. The two were not tried apart.

**Prompts** (chunks of more than 8 rows) need four switches beside the eight to give precise mode's numbers:

```
ARC_H8=0 ARC_W8_MINS=1 ARC_GDN_XM=0 ARC_DENSE_JIT=0
```

| | Part | Fast mode | Precise mode |
|---|---|---|---|
| 9 | Dense weights | rotated, int8 with one scale for 256 values (`ARC_H8`; decoded for each chunk: `ARC_DENSE_JIT`) | the file's values with their offsets (`ARC_W8_MINS`), int8 in two passes |
| 10 | DeltaNet's recurrence | in blocks of tokens (`ARC_GDN_XM`) | token by token |

Measured as a whole only: with the eight alone, prompts are KL 0.0213 from precise mode's (fast mode 0.0378), with these four 0.0000 at 4,064 of
4,064 places. `ARC_DENSE_JIT=0` may not matter for the numbers; it was not tried alone. Chunks of 512 tokens; longer ones not measured.

## What each part is worth

Eight pieces of 512 tokens (documentation, C++, chats), four rows a pass, KL against precise mode in passes of four rows, 4,064 places. The
standard error is ~0.0016, so differences below ~0.003 say nothing.

| Made exact | KL | places above 0.3 | whole run, s |
|---|---|---|---|
| nothing: fast mode | **0.0350** | 77 | 48 |
| 1, the scales only | 0.0294 | 62 | 53 |
| 1 and 2 with both passes | 0.0286 | 53 | 76 |
| 2 | 0.0345 * | 75 | 75 |
| 3 | 0.0349 * | 82 | - |
| 4 | 0.0361 * | 76 | 55 |
| 6 | 0.0368 * | 83 | 55 |
| 8 | 0.0363 | 79 | 55 |
| 1 (scales), 2, 3, 4, 5 | 0.0231 * | 52 | - |
| the same and 6, 7 | 0.0228 * | 52 | - |
| 1 - 7, so only the n-gram block inexact | **0.0171** | 31 | 94 |
| **1 - 8** | **0.0000** | 0 | 99 |
| for comparison: precise mode, 8 rows a pass instead of 4 (rounding alone) | 0.0012 | 2 | - |

\* against a reference made by the prompt path; the runs measured both ways differ by 0.0002 at most.

**Parts do not add up.** Taking one part away from fast mode changes next to nothing, and one part alone gives half of everything. So
improving fast mode piece by piece will not show in the KL, except for the experts' scales (-16 %), and a precise mode needs all eight.

## Why: small errors grow

The model's inner state (its four residual streams) was copied after every mixer, for 38 tokens one at a time, and compared with precise
mode. Mean relative error:

| after layer | 0 | 5 | 10 | 20 | 30 | 39 |
|---|---|---|---|---|---|---|
| fast mode, one row a pass | 1.3 % | 2.0 | 3.6 | 9.6 | 13.6 | 17.1 |
| fast mode, four rows a pass | 1.3 | 2.2 | 3.5 | 9.6 | 13.1 | 16.1 |
| precise mode, four rows against one | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.03 |

- With parts 1 - 7 exact, layer 0 shows no error at all. The n-gram block in front of layer 1 then puts the streams 0.08 % off, and that
  layer's experts turn it into 4.7 % of their own output. Which mechanism does that (another expert chosen, or a large value) was not looked at.
- It grows from token to token as well: rounding alone (precise mode, 8 rows against 4) gives KL 0.0000 for tokens 4 - 63 of a text, 0.0006 up
  to 255 and 0.0018 up to 511.
- KL follows how open the next token is: 0.003 where the real token had 95 % or more, 0.055 where it had less than 14 %.

## Real conversations

`runz --batch` has a new kind for this, `turns` (`zero/runz_state.h`): it goes through a rendered conversation, each mode with its own prompt
path, and compares only the assistant's turns: the probabilities at each token, and 32 tokens written greedily at a turn's start and every 64
tokens after it (the idea of counting where greedy texts part is Unsloth's "Divergence-300 @32",
[Unsloth Dynamic v3](https://unsloth.ai/docs/basics/unsloth-dynamic-v3-ggufs)). Four recorded coding-agent sessions, up to 29,783 tokens deep (private, not in
the repository; any rendered chat does):

| against precise mode, 2,592 tokens of 23 turns | KL | places above 0.3 | the same first token | 32 greedy tokens the same |
|---|---|---|---|---|
| precise mode, two rows a pass instead of four (rounding alone) | **0.0009** | 0 | 99.1 % | 33 of 42 |
| fast mode | **0.0079** | 2 | 97.0 % | 20 of 42 |
| fast mode, the experts' scales every 32 values (part 1) | 0.0067 | 1 | 97.3 % | 19 of 42 |

By session, fast mode: 0.0076, 0.0102, 0.0072, 0.0067. Where texts part, they do so by token 12 - 17 in half of the cases. A text that parts is not a worse
one: whether answers get worse was not measured (`docs/task-tests.md` has the means to). 42 texts are few: 20 or 19 is no difference, 20 or 33 is.

### The same with public texts

So that anyone can repeat it (2026-12-29): two texts of the repository as they are at `8ee231e3`, eight pieces of 512 tokens each, and a conversation of eight
made-up requests that precise mode answered itself (`bench/prompts/kl-conversation.txt`, 13,163 tokens, 3,753 of them scored). What the texts are, links and
perplexities: [gyro-s6-overview.md](gyro-s6-overview.md), section 7.

| KL against precise mode (the same first token) | English documents | C++ | Conversation | 32 greedy tokens the same |
|---|---|---|---|---|
| rounding alone | 0.0013 (99.1 %) | 0.0009 (99.3 %) | 0.0024 (99.2 %) | 44 of 60 |
| fast mode | 0.0243 (91.5 %) | 0.0188 (93.5 %) | 0.0199 (96.6 %) | 21 of 60 |
| fast mode, the experts' scales every 32 values | 0.0217 (92.3 %) | 0.0170 (94.2 %) | 0.0172 (96.4 %) | 22 of 60 |
| all inexact parts exact | 0.0000 (100 %) | 0.0000 (100 %) | 0.0029 (98.9 %) | 45 of 60 |
| precise mode's prompt path | 0.0058 (96.6 %) | 0.0051 (97.0 %) | - | - |
| ... `ARC_HC_W8=0` | 0.0027 (97.8 %) | 0.0011 (99.2 %) | - | - |
| fast mode's prompt path | 0.0263 (91.7 %) | 0.0208 (93.7 %) | - | - |

The public conversation is further away than the private sessions (0.0199 against 0.0079; 33 of its places are above 0.3). Why was not looked into. With every
switch of the list it is as far from precise mode as rounding is, no longer the same to the bit: it runs deeper than the 4,608 tokens the list was proved for.

## Precise mode's prompts

Precise mode's prompt path and its passes of four rows were 0.0127 apart. One default explains most of it: `ARC_HC_W8`, the mixers of a prompt chunk as
int8 products in two passes instead of 32-bit floats. It is on by default in precise mode too for Lunar Lake and other GPU kinds (`zero/gemm/kind_defaults.h`,
since 2026-12-08 to 12-10, for 5 - 10 % of prompt speed there).

| precise mode's prompt path against its small passes, 4,064 places | KL | places above 0.3 |
|---|---|---|
| as it is | 0.0127 | 24 |
| `ARC_HC_W8=0` | **0.0037** | 2 |
| rounding alone (8 rows a pass against 4) | 0.0012 | 2 |

What the rest is, 0.0037 against 0.0012, is not known. For a KL reference `ARC_HC_W8=0` costs only time. Whether precise mode should have it off by default is
the maintainer's choice: 0.0127 on these texts is inside the limit of 0.015, but it uses up most of it.

## A precise mode on fast mode's kernels

**What it would cost: a guess, not a measurement.** Generation waits for the memory: in a check of four rows its bytes take 32.8 of 40.3 ms, and
the units compute 15 - 20 % of the time. Exactness needs few more bytes and more arithmetic.

| Part | More bytes a pass | Guess for four rows |
|---|---|---|
| 3, 5, 8: router, alpha / beta, n-gram block in their full types | ~95 MB | ~1 ms |
| 1, 2: a second int8 pass inside the same launch, the weights read once | 0 | 2 - 4 ms |
| 6: mixers' sums in 32-bit floats | 0 | 1 - 2 ms |
| 7: the head can stay in two steps, the sampler's candidates are exact in it; all rows would be 300 MB, 3 ms | 0 | 0 |
| 4: K / V in 16 bits | grows with the depth | 0 at the start; ~1 ms at 80,000 tokens |

| | fast now | precise today | precise on fast mode's kernels (guess) |
|---|---|---|---|
| a check of four rows | ~40 ms | 85 - 90 ms | 45 - 48 ms |
| one token | ~28 ms | not measured | 31 - 33 ms |
| a prompt, warm chip | ~2,600 tok/s | ~250 tok/s (roughly, from one session) | 1,500 - 1,700 tok/s |

Prompts are the least certain: there the matrix units are the limit, and a second pass doubles the products of the experts and of the dense
matrices. A single pass with 16-bit float inputs costs the units as much as two int8 passes and needs no second set of scales: worth trying first.

**What to know before starting**
- All eight or none: see above.
- **Memory:** K / V in 16 bits are ~10 KB more a token, ~1.3 GB at a context of 131,072, taken from the expert cache.
- The switches above are the way to work: replace one old kernel at a time by an exact form of the fast one, and compare with the same part
  switched to its old kernel. Every step then has a reference that differs only by rounding.
- **It will not give the same bits as today's precise mode, and should not have to.** Faster kernels add in another order, and today's mode
  differs from itself by KL 0.0012 when only the rows a pass change. Better tests:
  1. against the f32 reference on the CPU (`tools/ref_forward.cpp`): at least as close as today's precise mode, prompts and generation each;
  2. prompt path against small passes: no more than rounding explains, ~0.001 - 0.002 (today 0.0127, or 0.0037 with `ARC_HC_W8=0`);
  3. `turns` against today's precise mode: greedy texts part about as often as by rounding alone (the table above).

## How not to measure it

Mistakes made here, each of which gave a wrong picture for hours:
- **A reference from the prompt path for passes of 1 - 8 rows.** `--ppl-kl-save` without `--ppl-score-step` feeds whole chunks, which are 0.0127
  off themselves. For small passes save it with `--ppl-score-step 4`. (On fast mode's 0.035 it made no difference: errors do not add up.)
- **Chats as plain text.** `--perplexity` read `<|im_start|>` as letters; the KL of such a text was 0.1 - 0.2. New: `--ppl-special`.
- **Text the model never writes.** System prompts, tool definitions and the user's turns have a perplexity of ~200 in either mode, and a KL of
  0.4 - 0.5 there. It says nothing about answers: score the assistant's turns (`turns`).
  Shown with one text, the first 512 tokens of the Python project in `bench\/prompts\/qwen-code-11k.ids.txt` (440 scored, passes of 4 rows):

  | The same code | perplexity, precise \/ fast | KL of fast mode | the same first token |
  |---|---|---|---|
  | inside the user's message, as the file has it | 165 \/ 145 | **0.239** | 87.5 % |
  | as plain text | 3.32 \/ 3.36 | **0.0084** | 97.0 % |
  | as the assistant's answer | 3.57 \/ 3.59 | **0.0098** | 96.6 % |

  In the user's message precise mode and the 32-bit reference expect the text to end (82 - 96 %) in the middle of a name they have seen
  before; at the worst places fast mode has the right token and they have not. No single one of the eight parts makes the difference there
  (KL 0.19 - 0.32 with any one exact, 0.006 with all).
- **One place as proof.** See the next section.
- **The first conversation of a process compared with a later one.** Until 2026-12-29 fast mode's first prompt took another kernel for the 8-bit dense
  matrices (`rd_decode` only from their second use on): the same text gave KL 0.0071 as the first, 0.0067 as any later one, no place with the same bits.
  Repaired; nothing of one conversation reaches the next (the second and the third time bit for bit, with another conversation between them too).
- **`ARC_DUMP_ROWS` for small passes:** it switches several of the fast kernels off, so it shows others than the ones in use.

## The place that started this: a coin toss

After 38 tokens of a story prompt, fast mode one token at a time gave the right next token 18 - 22 %, precise mode 66 %, fast mode four tokens at
a time 72 %. It looked like a fault of the one-token kernels. It is none:
- one and four rows a pass are equally far from precise mode, at every depth (the table above);
- with any single part exact, one token at a time, the right token gets 41 - 74 %: the place tips over by whatever changes;
- a build repeats its result to the last digit, so it is no race and no uninitialized memory. (18 % was a build of the morning, 22 % one of the
  afternoon; which change moved it was not looked at.)

## Not tested, not known

- Where the list was proved: passes of four rows up to 4,608 tokens, prompt chunks of 512 tokens. Not: prompt chunks of 4,096, prompts beyond 4,096
  tokens (`ARC_ATTN_XM` and the like), one token at a time (its story text apart), contexts of 10,000 tokens and more.
- Which of precise mode's two paths is nearer to the f32 reference, and what the last 0.0037 between them is.
- Whether the experts' finer scales (part 1, the only single part with a clear effect on such texts) could be had in the fast kernels for little
  time: a scale every 32 values instead of one a row. The kernels wait for memory, so probably; not tried.
- Drafting on top of exact parts; Flash Next; other GPUs.

## To repeat it

```
# the reference: precise mode, small passes                      (ARC_FN_PRECISE=1)
runz MODEL --ctx 8192 --chunk 4096 --perplexity TEXT --ppl-ctx 512 --ppl-chunks 8 --ppl-score-last 508 --ppl-score-step 4 --ppl-kl-save REF.kl
# a setting against it                                           (ARC_FN_PRECISE=0 and the switches)
runz MODEL --ctx 8192 --chunk 4096 --perplexity TEXT --ppl-ctx 512 --ppl-chunks 8 --ppl-score-last 508 --ppl-score-step 4 --ppl-kl REF.kl

# conversations: a file with one line per chat, "NAME turns 600 CHAT.txt" (rendered with the model's template)
ARC_FN_PRECISE=1 ARC_TURNS_SAVE=ref runz MODEL --mtp --ctx 49152 --chunk 4096 --batch cases.txt --repeats 1
ARC_FN_PRECISE=0 ARC_TURNS_REF=ref  runz MODEL --mtp --ctx 49152 --chunk 4096 --batch cases.txt --repeats 1
```

(`ARC_X=1 command` as in bash; in PowerShell `$env:ARC_X = "1"` first.) How the speed numbers were taken: `docs/qwen4-decode-log.md`, "The missing 6 ms of a check".
