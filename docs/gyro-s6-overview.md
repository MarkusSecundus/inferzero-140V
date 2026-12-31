# The branch gyro-s6: what it adds to inferzero, and how to take parts of it

For the maintainer. The branch stands on main's [`0fe71981`](https://github.com/rizagp/inferzero/commit/0fe71981) (2026-12-29), called "the base". It is
gyro-s5 (158 commits on `8ee231e3`, 2026-12-15) put onto that commit. Commit names in the tables below are gyro-s5's, for the history of a part; on
gyro-s6 everything is in a few commits by area.

## At a glance

- **What it is for:** one laptop, an Arc 140V (Lunar Lake, Xe2-LPG, 32 GB shared memory, Windows), and four models on it: Qwen4 35B-A3B, Muse Glimmer 1.5 30B (section 9), Flash Next as Gyro-S (trellis experts), and Neutrino-2 (Inkling 2 Mini compressed to 4.8 GB).
- **Size:** 175 files, about +38,400 / -550 lines (2026-12-31). A third are new kernels in files of their own, a fifth are documents.
- **Other GPUs keep the base's paths.** The new Qwen4 and Flash Next kernels are asked for by GPU kind (`gemm::Kind::Xe2LPG`), model and fast mode; each has a switch that turns it off. What does reach other GPUs is listed under "For every GPU". **Only the Arc 140V was tested.** Nothing ran on a discrete card, on Xe-LPG or on Linux.
- **Balanced and precise mode are the base's bit for bit**, compared on the 140V: logits of prompts of 52, 480 and 11,170 tokens and of the tokens after them, with and
  without drafts.
- **Fast is the default mode of Qwen4 and Flash Next here**, and conversations and system prompts are not saved to the disk unless asked for. Two commits of
  their own, easy to leave out.

**Qwen4 35B-A3B `UD-IQ4_XS`, fast mode, the same laptop, base against branch:**

| | Base | Branch | |
|---|---|---|---|
| Prompt of 300 tokens | 292 tok/s (289 - 296) | 1,135 tok/s (1,109 - 1,157) | 3.9x |
| Prompt of 1,000 tokens | 659 tok/s (652 - 667) | 2,062 tok/s (1,885 - 2,198) | 3.1x |
| Prompt of 4,096 tokens | 1,006 tok/s (975 - 1,026) | 2,485 tok/s (2,462 - 2,507) | 2.5x |
| Prompt of 16,384 tokens | 896 tok/s (863 - 937) | 2,366 tok/s (2,346 - 2,396) | 2.6x |
| Generation, one token at a time | 26.8 tok/s, a step 36.8 ms | 34.5 tok/s, a step 28.8 ms | +29 % |
| Generation with drafts (`--mtp`), 400 tokens of C++, greedy | 35.1 tok/s (34.6, 35.6) | 64.0 tok/s (62.9, 65.1) | 1.8x |
| GPU memory at 32,768 tokens of context, without / with `--mtp` | 20.40 / 21.51 GiB | 19.85 / 20.54 GiB | -0.6 / -1.0 GiB |
| 2026-12-31, the server at a limit of 131,072, `--mtp`: a prompt of 80,100 tokens | 584, 584 tok/s | 1,992, 2,031 tok/s | 3.4x |
| 4,226 more tokens behind it | 357, 396 tok/s | 1,576, 1,611 tok/s | 4.2x |
| 128 tokens generated there with drafts, greedy, a code review | 32.2, 33.1 tok/s | 53.6, 53.5 tok/s | 1.6x |
| GPU memory of that server | 22.72 GiB | 21.46 GiB | -1.3 GiB |
| The same without drafts: 128 tokens after 80,100 | 25.5, 25.0 tok/s | 34.0, 33.7 tok/s | 1.3x |

Measured on 2026-12-29 on a hot chip, on mains, Windows' power mode at Best performance (as most of the time in these weeks; the work logs say "Balanced", which is the power plan), driver 32.0.101.9175, every expert cached, chunks of 4,096, both programs in fast mode: two processes a
program and line in the order branch, base, base, branch (`runz --bench-pp N`, the second and third prompt of each process; generation: the mean of 128 tokens, a step: the
median). In brackets the lowest and highest. Drafts at temperature 1 are measured in section 3.

## How the branch is built

- **A few commits by area**, new files first, so that every commit compiles: the last ones are the default mode, the disk caches and a small server fix, each alone.
- **Where both sides had built the same thing**, our form runs only on Xe2-LPG in fast mode with the file types it was made for; the base's code runs everywhere else.
  The table of what was kept and dropped is in the CHANGELOG's entry on gyro-s6.
- The documents are a commit of their own. The generated lists (`src/arc_switches.h`, `scripts/switches.tsv`) and `docs/routes.md` are in the engine's: when taking parts,
  generate them again (`scripts/gen-switch-list.ps1`, `gen-switch-registry.ps1`, `gen-routes.ps1`).
- **Numbers:** each speed change has a row in `docs/before-after.md` with how it was measured. What was tried and dropped, and how sure that verdict is, stands in the work logs named with each area.

## 1. For every GPU: small, and worth taking first

The base has some of gyro-s5's shared changes in its own form (the MTP block that stops at its caches, `3b393dd3`); they are the base's here and not in this list. One was left behind: `ARC_QSA_GSKIP` and `ARC_QSA_TPW` (gyro-s5 `e025f8d3`), by which `attn_q8` loads only the key tiles its rows see, bit for bit: a 4K chunk at 80,000 tokens 375 -> 422 and 482 -> 562 tok/s on the 140V, before the attention had kernels of its own there. Other GPUs could still gain by it.

| What | Commit | Gain | Checked |
|---|---|---|---|
| **The MTP block's buffers sized for a piece, not a chunk** (`ARC_MTP_PIECE`) | `63037f44` | 216 MB at 4K chunks | bit for bit |
| **Kernels that find memory by address are declared to the driver** (`ZMem::addrs`, `declare_indirect`): without it Windows' request for unused memory can take the expert cache away, and the GPU is lost minutes later. With it two faults after a launch refused for lack of memory | `27d05cf2` | the loss came with this branch's new expert kernels; whether the base's can meet it was not looked into | 0 losses in 5 long runs, 6 in 7 without; [gpu-failsafe.md](gpu-failsafe.md), section 8; `bench/trim_check.ps1` |
| **A checkout with CRLF kernel files uses the kernels compiled for LF** | `7be20976` | no recompiling (6 s a kernel) | alone |
| **The server starts reading at the last message again**, not at the conversation's start, when a request is repeated or its last message changed (Inkling 2, Neutrino-2) | `af140843` | 105 s at 78,000 tokens | alone |
| **`serverz --list-models` without dry loads** (`tools/gyro_list_ctx.h`): a model is listed with the context it last had | `f31df754` | 1 - 3 s always; the base's list 0.8 s, but 17.5 s after the GPU's memory share or the driver changed | changes what the list shows; `ARC_LIST_CTX_AUTO=1`: as before |
| **The server's log says what the chip did** behind each answer: GPU clock, power or heat limit, watts, CPU use (`src/chip_log.h`) | `42dc23d2` | tells heat from slow code | Windows; no administrator rights |
| **`build.ps1` compiles two programs at a time** | `01e65779` | `runz` + `serverz` 121 -> 80 s | 8 cores |
| **A setting to look at: `ARC_HC_W8` in precise mode.** On by default there for Lunar Lake and other kinds. It puts the prompt path KL 0.0127 away from precise mode's own small passes; off, 0.0037 | none, a finding | accuracy of precise mode's prompts | [qwen4-fast-accuracy.md](qwen4-fast-accuracy.md) |

## 2. Qwen4 35B-A3B in fast mode on Xe2-LPG

The largest part. Default on that GPU kind for `UD-IQ4_XS` in fast mode; each line has its switch (`=0`: the older path).

| Step | What | Main files | Switches |
|---|---|---|---|
| Experts | a scale a row; records with 16 rows side by side in memory, turned at load (the file stays); a tile from its inputs to its outputs in one kernel | `moe_xm.cl`, `moe_xe.cl`, `expert_xm.h`, `expert_store.h` | `ARC_MOE_XM`, `ARC_MOE_TURN`, `ARC_MOE_XE`, `ARC_MOE_XS` |
| Mixers | 16-bit floats on the matrix units, a chunk's streams 16-bit from the first layer to the last | `hc_xm.cl`, `mixer_xm.h` | `ARC_HC_XM`, `ARC_HC_TURN`, `ARC_HX_ROWS` |
| DeltaNet | a chunk in blocks of 16 tokens; for 1 - 4 rows the state's updates wait in a list | `gdn_xm.cl`, `gdn_lz.cl` | `ARC_GDN_XM`, `ARC_GDN_XF`, `ARC_GDN_LZ` |
| Dense products | tiled inputs, through local memory; no second copy of the weights for prompts; rows side by side for generation | `gemm_xt.cl`, `gemm_xl.cl`, `rot_dec.cl`, `dense_tm.cl`, `h8_xt.h`, `engine_h8.h` | `ARC_GEMM_XT`, `ARC_GEMM_XL`, `ARC_DENSE_JIT`, `ARC_ROT_DEC`, `ARC_DENSE_TURN` |
| Attention | packed key blocks for prompts, tiles read once for all rows of a check, the choice of key blocks in int8 | `attn_xm.cl`, `attn_xp.cl`, `attn_rows.cl`, `qsa_xm.cl` | `ARC_ATTN_XM`, `ARC_ATTN_XP`, `ARC_ATTN_ROWS`, `ARC_QSA_XM`, `ARC_QSA_XM1` |
| Output head | a 2-bit copy scores every token, the best 512 again exactly | `head_q.cl`, `engine_headq.h` | `ARC_HEAD2` |
| Launches | 752 -> ~510 a token, the GPU no longer waits for the CPU between tokens | `expert_xm.h`, `mixer_xm.h` | `ARC_STEP1`, `ARC_STEP_LATE` |
| Memory | per-chunk buffers that are never in use at once share one allocation | `engine_alloc.h` `pack_views` | `ARC_BUF_PACK` |

- **They depend on each other:** the turned expert records and mixer rows are read by the new kernels only, for prompts and generation alike. Taking experts or mixers means taking all their kernels. Attention, DeltaNet, head and dense products can be taken one by one.
- **Needs:** XMX with 16 lanes. The kernels should compile for the B-series and Xe3-LPG, but sizes and register modes were tuned on eight cores; that is untested.
- **Check after merging:** `bench/buf_pack_check.ps1`: nothing at compile time sees when a shared buffer is used somewhere new.
- **Logs:** [qwen4-xe2lpg-log.md](qwen4-xe2lpg-log.md), [qwen4-prefill-log.md](qwen4-prefill-log.md), [qwen4-decode-log.md](qwen4-decode-log.md). For newcomers to the code: [qwen4-textbook.md](qwen4-textbook.md).

## 3. Drafting (Qwen4's MTP block)

| What | Gain on the 140V | Where it could go | Commit |
|---|---|---|---|
| **The drafter sees the sampler's random numbers** (`ARC_DRAFT_NOISE`, `src/draft_noise.h`): the numbers follow from seed, place and token, so the drafter can look before the token is drawn. Every token keeps its probability; a seed gives another text than before. Method: Zeng and Zanette, [arXiv 2611.27891](https://arxiv.org/abs/2611.27891) | 63.7 -> 68.6 tok/s at temperature 1 | **no kernel in it: any GPU, any model with an MTP block.** On by default only for Qwen4 on Xe2-LPG, since its constants were fitted there | `8c6d401b`, almost alone |
| **Drafts by the chance that all of them are right** (`ARC_MTP_RULE=70:40`) | +2.5 to +3.7 % on recorded agent sessions | any GPU; the thresholds depend on what a row costs | in `d69de35d` |
| Kernels for a check of 2 - 4 rows | a check of four 43.8 -> 40.6 ms | Xe2-LPG | `d69de35d` |
| A cheaper draft: one bit a weight for the coarse look at its head, 256 candidates handed to the CPU instead of 49,152 scores | a draft 1.29 -> 0.99 ms | the short list: any GPU with `ARC_HEAD2` | `c92eb343` |

## 4. Flash Next, Gyro-S (trellis experts)

The decoder for the TQ1_0 types (`src/tq_codebook.h`, `src/tq_rotation.h`, trellis kernels in `decode_moe.cl`, `moe_xg.cl`), without which the file does not load. On the 140V: a 4,096-token chunk 371 -> ~960 tok/s against the branch's own state of 25 December (single runs), drafted 23.1 -> 31.2. Fast mode only. Tests: `tests/test_tq.cpp`, `tests/test_tq_gpu.cpp`. Logs: [gyro-plan.md](gyro-plan.md), [gyro-s4-report.md](gyro-s4-report.md), [flash-next-xe2lpg-log.md](flash-next-xe2lpg-log.md).

## 5. Neutrino-2 (Inkling 2 Mini, 4.8 GB)

A model format the base does not know: converter (`tools/convert_neutrino.cpp`), decoder (`src/neutrino.h`), engine part (`engine_neutrino.h`, `engine_ntdraft.h`), three kernel files of its own, tests. ~47 tok/s plain, 54 - 124 with its draft head, prompts ~1,560 - 1,930 tok/s, 9.5 GiB with 131,072 tokens of context. **It touches little of the rest and is the easiest large part to take or leave.** It needs Xe2; the older forms do not compile on Xe-LPG or Alchemist. The weights' licence has conditions for passing on converted files: [neutrino2.md](neutrino2.md).

## 6. Tools

- **`runz --batch`** (`zero/runz_state.h`): several measurements in one process, in turns, with a drift check. Kinds: `text`, `pp`, `replay` (a recorded conversation gone through with drafts), `sample` (its answers written anew, a setting against another by the same random numbers), `turns` (its answers' KL and 32-token texts against a reference). `--state-save` / `--state-load`: a long prompt once instead of each time.
- **`--perplexity`:** `--ppl-list` (a line a token), `--ppl-variants` (settings compared at one depth), `--ppl-special` (a chat's marks as special tokens).
- **Checks:** `bench/buf_liveness.ps1` with `ARC_BUF_TRACE` (which buffers are in use at once), `buf_pack_check.ps1`, `trim_check.ps1`, `ARC_REDZONE` (writes past a buffer's end), `ARC_CRUMBS` (which kernel ran when a GPU was lost).

## 7. Accuracy: KL and perplexity

Measured on 2026-12-29 with Qwen4 35B-A3B `UD-IQ4_XS` on the Arc 140V, by gyro-s5, whose fast mode gives the same logits bit for bit (precise mode: gyro-s5's, whose base was two weeks older). What each inexact part of fast mode is worth, and how a precise mode on its kernels could look, is in [qwen4-fast-accuracy.md](qwen4-fast-accuracy.md).

**What the numbers mean**

- **KL** (Kullback-Leibler divergence, in nats): how far a setting's probabilities for the next token are from the reference's, all tokens counted, the mean over the scored places. 0: the same. The project's limit is 0.015, for fast mode ~0.05; this branch's owner holds fast mode to 0.02 (soft) and 0.05 (hard).
- **Same first token**: how often both have the same most likely token.
- **Perplexity**: how surprised the model is by the text itself. It needs no reference, but it says little about small differences: a setting can be further away and still guess this one text better. Compare it only within a column.
- **32 greedy tokens**: from a place in a conversation both write 32 tokens, always the most likely one; counted is how often the texts are the same to the end. The idea is [Unsloth's](https://unsloth.ai/docs/basics/unsloth-dynamic-v3-ggufs).
- **Rounding only**: precise mode against itself with other pass sizes. The same arithmetic in another order: no setting can be asked to be closer than that.

**The texts**

| Name | What | Tokens, scored places | Where |
|---|---|---|---|
| English | four documents of the base, one after the other: [architecture.md](https://github.com/rizagp/inferzero/blob/8ee231e33f823389b3a34a136dfa4887014ab043/docs/architecture.md), [CONTRIBUTING.md](https://github.com/rizagp/inferzero/blob/8ee231e33f823389b3a34a136dfa4887014ab043/CONTRIBUTING.md), [logging.md](https://github.com/rizagp/inferzero/blob/8ee231e33f823389b3a34a136dfa4887014ab043/docs/logging.md), [gpu-failsafe.md](https://github.com/rizagp/inferzero/blob/8ee231e33f823389b3a34a136dfa4887014ab043/docs/gpu-failsafe.md) | 8 pieces of 512, the last 508 of each: 4,064 | the links |
| C++ | the first 60,000 bytes of [zero/xcache.h](https://github.com/rizagp/inferzero/blob/8ee231e33f823389b3a34a136dfa4887014ab043/zero/xcache.h) | the same: 4,064 | the link |
| Conversation | eight made-up requests (C++, C#, a document to sum up, arithmetic, a bug, a story, JSON, an explanation), each answered by precise mode itself in up to 500 tokens at temperature 1.0, top-p 0.95, top-k 20; every other answer with reasoning. The third request contains [kernel-limits.md](https://github.com/rizagp/inferzero/blob/8ee231e33f823389b3a34a136dfa4887014ab043/docs/kernel-limits.md) | 13,163 long; only the model's own answers are scored: 3,753 places, 60 starts of 32 tokens | [`bench/prompts/kl-conversation.txt`](../bench/prompts/kl-conversation.txt) |
| Private sessions | four coding sessions of the branch's owner, not published | 2,592 places, 42 starts | - |

The base has test texts too, in `bench/prompts/`: ids for Qwen's tokenizer (`qwen-prose-3584`, `qwen-code-11k`, `-34k`) and a compact 32-bit reference for Flash Next, none for Qwen4.

**Against precise mode, a few tokens at a time** (the path generation takes: passes of 4 rows; reference: this branch's precise mode, passes of 4 rows)

| Setting | English: KL, same first token, perplexity | C++ | Conversation: KL, same first token, 32 tokens the same |
|---|---|---|---|
| Precise mode, the reference | -, -, 15.543 | -, -, 6.236 | - |
| Rounding only | 0.0013, 99.1 %, 15.571 | 0.0009, 99.3 %, 6.232 | 0.0024, 99.2 %, 44 of 60 |
| **Fast mode** | **0.0243, 91.5 %, 15.879** | **0.0188, 93.5 %, 6.367** | **0.0199, 96.6 %, 21 of 60** |
| Fast mode, the experts' inputs with a scale every 32 values | 0.0217, 92.3 %, 15.948 | 0.0170, 94.2 %, 6.405 | 0.0172, 96.4 %, 22 of 60 |
| Fast mode's kernels, every inexact part made exact | 0.0000, 100 %, 15.543 | 0.0000, 100 %, 6.236 | 0.0029, 98.9 %, 45 of 60 |

- The last row takes the eight switches on the two texts, all fifteen on the conversation. There it is as far away as rounding alone: it runs to 13,163 tokens, and beyond ~4,600 the switches are no longer exact to the bit.
- **The private sessions: fast mode KL 0.0079** (0.0067 - 0.0102), 97.0 %, 20 of 42; rounding only 0.0009, 99.1 %, 33 of 42. The public conversation reads higher: 33 of its 3,753 places are above 0.3. Why it does was not looked into.

**Against precise mode, prompts** (the 512 tokens in one chunk; the same reference)

| Setting | English: KL, same first token, perplexity | C++ |
|---|---|---|
| Precise mode's own prompt path | 0.0058, 96.6 %, 15.544 | 0.0051, 97.0 %, 6.224 |
| ... with `ARC_HC_W8=0` | 0.0027, 97.8 %, 15.533 | 0.0011, 99.2 %, 6.221 |
| Fast mode's prompt path | 0.0263, 91.7 %, 15.819 | 0.0208, 93.7 %, 6.387 |

- **Something for the base** (also in today's, see `QUEUE.md`): precise mode's prompt path is two to five times further from its own small passes with `ARC_HC_W8` on, its default on Lunar Lake and other kinds, than with it off.

**Against a 32-bit reference on the CPU** (`tools/ref_forward`, a program of its own; the first 480 tokens of each text, every place scored; mean KL, the same first token without near-ties)

| Setting | Prose, prompt | token by token | Python code, prompt | token by token | Conversation, prompt | token by token |
|---|---|---|---|---|---|---|
| Precise mode | 0.0045, 99.1 % | 0.0038, 99.1 % | 0.0011, 99.6 % | 0.0010, 98.9 % | 0.0010, 99.8 % | 0.0018, 99.6 % |
| Precise mode, `ARC_HC_W8=0` | 0.0034, 98.9 % | the same | 0.0006, 100 % | the same | 0.0018, 99.8 % | the same |
| **Fast mode** | **0.0305, 96.1 %** | **0.0271, 95.9 %** | **0.0132, 96.6 %** | **0.0109, 98.5 %** | **0.0155, 97.3 %** | **0.0192, 96.2 %** |
| The base's fast mode (`0fe71981`) | 0.0258, 96.1 % | 0.0183, 97.0 % | 0.0090, 97.6 % | 0.0068, 97.9 % | 0.0183, 96.6 % | 0.0119, 98.3 % |

- **Against the base's fast mode** the branch's is a little less exact on five of the six columns, for 2.5 times the prompt speed: one scale a row in the experts, 16-bit mixers and
  the head in two steps are its price ([qwen4-fast-accuracy.md](qwen4-fast-accuracy.md)).
- The two rows of precise mode are gyro-s5's. The base's of today, this branch's bit for bit: prose 0.0085 and Python code 0.0012 on the prompt path.

- Prose: `bench/prompts/qwen-prose-3584.ids.txt`. Conversation: the public one above. Python code: the first file of `qwen-code-11k.ids.txt` **as plain text**. As the file has it, inside a user's message, the same code says nothing: the reference itself has a perplexity of 141 there, fast mode's KL reads 0.28 and precise mode's prompt path 0.068 ([why](qwen4-fast-accuracy.md#how-not-to-measure-it)).
- Fast mode is inside the project's limit for it (~0.05), over this branch's own soft one (0.02) on prose. The eight parts explain all of it.

**To repeat it**

```powershell
# the reference, then a setting against it (text: the files above; ARC_FN_PRECISE=1 precise, 0 fast)
bin\runz.exe MODEL --ctx 8192 --perplexity TEXT --ppl-ctx 512 --ppl-chunks 8 --ppl-score-last 508 --ppl-score-step 4 --ppl-kl-save ref.kl
bin\runz.exe MODEL --ctx 8192 --perplexity TEXT --ppl-ctx 512 --ppl-chunks 8 --ppl-score-last 508 --ppl-score-step 4 --ppl-kl ref.kl
```

Without `--ppl-score-step`: the prompt path. A conversation: `runz --batch`, kind `turns`, described at the end of [qwen4-fast-accuracy.md](qwen4-fast-accuracy.md).

## 8. Other chips than the 32 GB Arc 140V (checked 2026-12-31, on that chip)

Nothing here has run on another chip. What could be tried in its place:

**Arc 130V (Xe2, 7 cores).** `ARC_HW_THREADS=448` makes the engine plan for seven cores. Qwen4 in fast mode: prompts of 480 and 11,240 tokens bit for bit as with eight, the tokens after them the same.
Six merged kernels of small passes are eight fixed parts, a core each; on another number of cores the separate launches they were made from run instead: a check of four rows 43.3 instead of 40.6 ms (n s f f s n, 165 passes each;
the same 44.1 with eight cores and those six off, so it is they and not the core left idle), KL token by token 0.0238 / 0.0105 on prose / code against 0.0228 / 0.0084. `ARC_XM_EIGHT=1` runs the eight parts on
any number of cores: all four test runs (two prompts, drafts of 3 and of 7) then have the bits of the Arc 140V, so nothing else depends on the number. On seven real cores the eighth part waits for a free one; which way is
faster only an owner can tell. Muse Glimmer: KL 0.00004 between seven and eight cores.

**Xe3: Arc B390 / B370 (12 / 10 cores), Panther Lake's 4-core iGPU, Wildcat Lake (1 - 2 cores).** Every kernel of this branch asks for `Kind::Xe2LPG`, so upstream's run there. What was checked without such a chip:
- All 140 forms of this branch's kernel files that Qwen4 and Muse Glimmer use build with Intel's offline compiler (`ocloc` 2026.2) for `ptl-h`, `ptl-u` and `wcl`, as for the Arc 140V (`lnl-m`). One spills, `attn_sw` (30 registers of 160;
  on the Arc 140V 13 of 128), and `xm_dn1`, which spills 17 on the Arc 140V, does not. That they build says nothing about their speed, and nothing about their results.
- Cores were counted as threads / 64, which is wrong where a core has more than 64 threads, as Xe3's are said to; now `zrt::cores64` asks the driver.
- Wildcat Lake's device IDs (0xFD80, 0xFD81) were in no range and the chip was taken for an Iris Xe without matrix units; now it is Xe3.

To do: an owner's runs, with the kernels turned on, for bits, KL and speed.

**16 GB of memory.** `ARC_GPU_MEM_GB=9.1 ARC_XRAM_GB=0` plans for what Intel's driver gives the GPU there (57 % by default). Qwen4 with 32,768 tokens of context: 8.10 GiB, 26 % of the experts cached, a prompt of 19,481
tokens at 1,508 tok/s, 250 tokens with drafts at temperature 1 at 22.4 tok/s, 74.8 % of the experts found in the cache (one run). Windows had 15 GB free beside it: a machine really short of memory is still to be tried.
Muse Glimmer needs ~15 GiB and does not fit.

## 9. Muse Glimmer 1.5 30B on Xe2-LPG (2026-12-30)

For files made from Meta's INT4 weights (Q4_K with one scale and one minimum a superblock, checked at load); other files take the base's paths. Default on Xe2-LPG, each line with its switch.

| What | Main files | Switches |
|---|---|---|
| Products on the 4-bit weights as they are, for prompts, generation and the drafter; no second copy of them | `gemm_g4.cl`, `g4.h` | `ARC_GEMM_G4`, `ARC_G4_PANELS`, `ARC_G4_JOIN` |
| A chunk's attention with its window, P and V in halves; one attention for 1 - 16 rows | `attn_sw.cl`, `attn_few.cl`, `attn_sw.h`, `attn_few.h` | `ARC_ATTN_SW`, `ARC_ATTN_FEW` |
| A tree of 15 DFlash2 drafts in one check, scored with the sampler's random numbers; drafts from the whole output head | `engine_drafters.h`, `src/draft_noise.h` | `ARC_DFL_TREE`, `ARC_DRAFT_NOISE`, `ARC_MTP_VOCAB` |
| Working buffers its path does not use are not made, the others lie inside one another | `engine_alloc.h` `lean_views` | `ARC_G4_LEAN` |

| UD-Q4_K_XL on the Arc 140V, 32,768 tokens of context | Before | After |
|---|---|---|
| Prompt of 1,000 tokens (2026-12-31, against `0fe71981`, as all lines with that date) | 209 - 214 tok/s | 635 - 641 tok/s |
| Prompt of 4,096 tokens | 260 tok/s | 725 - 733 tok/s, warm |
| Prompt of 16,384 tokens (2026-12-31) | 259 - 267 tok/s | 606 - 619 tok/s |
| With DFlash2, 160 tokens of C++, greedy (2026-12-31) | 6.9, 7.3 tok/s | 19.4, 20.2 tok/s |
| The server at a limit of 131,072, DFlash2 (2026-12-31; the base once, the branch twice): a prompt of 80,112 tokens | 193 tok/s | 460, 459 tok/s |
| 4,288 more tokens behind it | 131 tok/s | 335, 336 tok/s |
| 96 tokens generated there, greedy, a code review | 7.7 tok/s | 14.5, 14.6 tok/s |
| GPU memory of that server | 19.47 GiB | 15.55 GiB |
| The same without a drafter: 96 tokens after 80,112 (that prompt: 171, 485 and 515 tok/s) | 5.2 tok/s | 6.4, 6.4 tok/s |
| One token at a time | 6.15 tok/s | 6.9 - 7.0 tok/s |
| Five coding prompts with DFlash2, temperature 1, 250 tokens each, both on the new kernels | 17.1 tok/s (a path of up to 7 drafts) | 23.2 tok/s (the tree) |
| GPU memory with the drafter | 18.84 GiB | 14.92 GiB |

- **Accuracy:** KL against 32 bits on 2,600 tokens of C++ and English 0.0014 -> 0.0020 for prompts, 0.0013 for generation. Drafted text is plain decoding's; the texts and rows compared are in the log.
- **What it shares with the rest:** the sampler's random numbers with Qwen4's drafts; the tree needs the server's step to know its drafts' parents (`tools/server.cpp`).
- **Log:** [glimmer-prefill-log.md](glimmer-prefill-log.md), with what was tried and dropped, the NPU beside the GPU and three other DFlash2 drafters among it.

## 10. Not finished, known problems

- The repository's checks without a GPU pass, the style check included, but for one that fails on the base too (`serverz accepts --mode, --help lists it`). Its GPU tests were run on the Arc 140V only.
- `AGENTS.md`, `CONTRIBUTING.md` and `QUEUE.md` carry rules and rows of this branch's owner; read them as such.
- Flash Next Gyro-S's speed was not compared in turns, only in single runs.
- Fast mode's texts part from precise mode's more often than rounding explains (section 7). Whether answers are worse for it was not tested.
- `docs/before-after.md` measures some of the branch's steps against the branch's own state before, not against the base. The table at the top of this page is the only comparison with the base.
