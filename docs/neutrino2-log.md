# Neutrino-2: work log of the night of 2026-12-25

Written as the work went, for the user's questions afterwards: what was tried, what it gave, why. Newest at the end.
The state of things in short: the "Where it stands" table. Laptop: Arc 140V, Balanced mode, plugged in. All speeds
`runz --bench-pp 512 --n 128 --ctx 4096 --chunk 512` unless said. The user's instructions for the night: as fast as
possible, KL within the fast mode's limit (~0.05), no approvals to wait for, iterate on every idea, back explanations
with profiles, disassembly and hardware counters; then the KV cache compression if there is time.

## Where it stands

| When | Generation, tok/s | Prompt 512, tok/s | GPU memory | KL (248 tokens) |
|---|---|---|---|---|
| start of the night (f6fd6b79) | 23.4 (42.8 ms) | 230 | 5.7 GiB | 0.0011 |
| 03:05, attention and head in stored form, fused fronts, prompt experts on XMX | 32.0 (31.2 ms) | 459 | 6.1 GiB | see log |
| 04:30, the Xe2 trellis decoder, computed levels | 44.3 | 543 | | 0.0021 |
| 05:35, K / V as int8, attention on the matrix units | 42.9 (4,096 tokens deep 40.3) | 657 (4,096 tokens: 700) | | 0.0029 |
| 07:00, the rest of the prompt; several rows on the matrix units | 43 - 45 | ~870 (4,096: ~915) | 9.2 GiB with 131K tokens of context | 0.0025 |
| 09:10, the attention rewritten for deep contexts | 44 - 46 (80,000 deep: 28.5) | ~875 (4,096: ~955; 80,000: 750) | 9.7 GiB with 131K tokens of context | 0.0016 |

With the draft head (greedy): C++ code 78 - 83 tok/s, JSON 87 - 90, prose 49 - 55, C++ code 77,000 tokens deep 46.

A generated token at the start (profiled, 46.0 ms; plain 42.3): attention matrices 15.6 (as Q8_0, 1.3 GB read), experts
10.3, head 4.7 (0.49 GB), attention over K / V 3.3, `nt_act` / `nt_out` / `nt_rot` / routing 2.3, the small kernels
(controllers, depth mixes, norms, convolutions, router, sinks) ~9. About 1,300 launches a token.

Bytes a token must read at least: attention 0.71 GB (its stored 4 / 5 bits), experts 0.51, head 0.16, K / V 0.3 at 4K of
context: 1.7 GB, ~16.5 ms at the laptop's ~102 GB/s. The experts are bound by arithmetic (10 ms against 5 of reading).

## Plan for the night

1. The attention's matrices and the head read in their stored form. A pair of 4-bit codes is one lookup in a 256-entry
   table (two int8 levels), so the kernel should be bound by memory. All products of one attention input in one launch:
   everything rotated once at load (sinks, conv projections, the low-rank corrections' inner factor), one int8 row.
2. The prompt's experts decoded once a chunk inside the matrix units' product.
3. Expert decode with hardware counters. 4. The small kernels merged. 5. Draft head. 6. K / V compression.

## Log

**02:20-02:35, while the f32 reference ran (it blocks the GPU guard).**
- File layout 3: the levels' codes as 16-bit words of 32 rows too (converter, reader, test; reconverted, verified).
- Web: the licence (Fermion Community License 1.1) has no clause on reverse engineering or decompiling; it covers "compiled
  software published by Fermion" but not the NVIDIA serving runtime, which has terms of its own. Fermion-KV: no source
  yet ("ships as a compiled binary today, we will open source it later"); it is in PyPI's `fermion-research` wheels (the
  Metal libraries `libfermion_n2.dylib` / `fermion_n2.metallib` are under the community licence). Collider (Apache-2.0)
  only passes `--kv` on. The draft head: a repository of its own, FermionResearch/Neutrino-2-Draft,
  `neutrino-2-draft-server.weights`, 136 MB, the same licence.

**02:35-02:55, written while still waiting for the reference; nothing of this run yet:**
- `neutrino.cl` `nf_mv`: matrices of 3 / 4 / 5-bit codes and int8 rows, any number of them in one launch, two codes a
  lookup; `nt_tail`: the head's trellis rows. `nt_front`: one launch for everything between the large products of a
  layer visit (depth mix, controllers, norm, router and its choice, rotation), 36 sub-groups holding the row, in place of
  ~20 launches. `nt_rows` (K / V convolutions, norms, cache store) and `nt_oin` (attention merged, gated, turned) likewise.
- `nt_mm`: the prompt's experts on the matrix units, one decode for up to 64 tokens of an expert, sums in registers.
- Switches, read at every pass so `runz --batch` can compare them in one process: ARC_NT_ONE, ARC_NT_HEAD, ARC_NT_FRONT,
  ARC_NT_ROWS, ARC_NT_OIN, ARC_NT_MM (all 1), ARC_NT_NG, ARC_NT_KS, ARC_NT_KSO.
- Downloaded (the user: "don't wait for my approval with anything"): `neutrino-2-draft-server.weights` (136 MB, Fermion's own
  repository, SHA-256 as its README says) and the open port's `draft-head.patch` (its graph as a format reference), both in
  `.inferzero\bench-states\neutrino2\draft`. `convert_neutrino --draft` makes `llm\Neutrino-2-draft.gguf` of it (0.14 GB).
- Fermion's own figures to compare with: an M5 MacBook Air 50.3 tok/s without the draft head, 102 with it (structured
  output), 80 on math; 3.27 tokens accepted a step.

**02:58 The `#include <cmath>` loop is the model, not a bug.** The f32 reference on the exact text (3,120 tokens, 58 minutes of
CPU) picks the token the engine picked at 259 of the 260 generated positions, 88 of 89 in the looping part (the one
other: 0.54 against 0.45). Greedy decoding of this compressed model loops there; sampling is the way out.

**03:05 Everything of the last hour runs, right at the first try.** KL against that reference, token by token, positions
2,700 - 3,119: 0.0032 before, 0.0041 with all the new kernels (max 0.13), the same 409 of 414 top tokens.
`runz --batch`, 4 rounds, A B B A, medians: generation 23.36 (23.17-23.36) -> **32.04** (30.54-32.21) tok/s, a 512-token
prompt 229.5 (228-232) -> **459.3** (452-465).

**03:10-03:45 The expert decoder again (step 3), with counters. 10.3 -> 8.45 ms a token in the bench, exact.**
- Profile of a generated token then (31.1 ms): q/k/v 7.3, gate / up experts 6.6, down 3.6, attention over K / V 3.3, attention
  output 2.7, the fused front 3.8 (2.6 of it before the FFN), head 1.6, the rest 2.2.
- A launch costs ~10 us beyond its share of work (8 tiles 133 us, 4: 73, 2: 41, 1: 24; an empty launch 1.5). Handing out the
  items dynamically (an atomic counter) made it worse: 10.52-12.5 ms against 10.24. Not kept (bench `-DDYN`).
- VTune, the old form: 81 % active, so arithmetic: 25 clocks a step of 32 rows, 35 with everything around it.
- New form: the table takes in the turn, three of the four signs and the scramble's last step (32,768 entries, 128 KB of
  local memory), so a step is one lookup and one product: 19 clocks. The compiler turned the 16-bit shifts into 32-bit ones;
  the inner loop is now written in the GPU's own instructions (inline vISA works in OpenCL C with "rw" operands).
- With 32-lane sub-groups only half of the threads fit (a work-group has at most 1,024 items, and there is room for one table a
  core): 50 % active, 44 % stalled on the weights; asking for the weights a chunk ahead did not help (9.9 against 9.6).
  Sub-groups of 16 whose instructions work on 32 rows (NoMask) use all 64 threads: 8.45.
- **Trap 1:** an unsigned 16-bit `mul` in inline vISA goes to the accumulator, which keeps more than 16 bits for the shift after
  it: wrong indices. Signed multiplies do not. **Trap 2:** an inline `shr` of an OpenCL `ushort` is a signed shift (the
  compiler types it :w); an alias declared :uw is right.
- **What limits it now is the hardware's lookup rate** (measured with a small kernel of nothing but lookups): 2.24 clocks for 16
  lanes, 4.5 for 32, a core, whatever the table's size (16-128 KB), the lanes' banks, or the entry's width (16 or 32 bits; 64
  bits 5.9). So ~8 lookups a clock and core, 117 G/s: a token's 764 M lookups are 6.5 ms at least. The same table read through the
  cache instead: 6.4 clocks for 16 lanes, 3 times slower. Not tried: the texture sampler as a second source of lookups.
- For passes of several rows the lookups are shared: a further row costs 2 of ~36 clocks. Good for the draft head.
- In the engine (`zero/kernels/neutrino_x.cl`, `ARC_NT_X`, Xe2 only; the old kernels stay for the others): logits the same,
  KL the same to the last digit; generation 34.7 -> 37.1 tok/s.
- The prompt's experts: the first form with it was slower than the old one (490 against 519 tok/s) though it needs half the
  arithmetic. Not the L1 cache (the old kernel with 48-128 KB of local memory: the same speed). Stall samples: the threads
  wait at each group of 8 slots for that group's activations, since each group had a branch of its own. Four groups a
  branch, their loads sent together and before the decode: **543** (one group 490, two 530, eight 440; 32 rows an item with
  256 registers 490; 12 groups 509).

**03:45-04:30 The rest of a token (steps 3 and 6). 38.7 -> ~44.3 tok/s, KL as before (0.0021 on the short text, 0.0040 at 2,700-3,119).**
- **The fused front kernel, timed from inside** (the GPU's timestamp register at each of its steps, `ARC_NT_TS=1 ARC_NT_OPT=-DFR_TS=0`;
  clocks at ~2 GHz, the FFN's with loop messages): convolution and dot products 6.2K, controller down 13.3K, up 18.4K, router 10.7K,
  choice of experts ~9K, rotation 2.5K, int8 2.2K. So it waits for weights: one Xe-core reads 0.6-0.9 MB.
  - The router as int8 instead of f16 (half the bytes): the FFN front 51 -> 36 us a launch.
  - Partial sums went through local memory all-to-all (36 threads x 36 reads x 9 registers); now one thread a register sums it
    and all read the sums: 36 -> 32 us, the attention's front 24.5 -> 23.
- **Weights fetched ahead across kernels: tried at length, not kept.** A launch of prefetches only takes as long as reading
  (the next launch waits for its reads). Inside the expert kernels (compute-bound, memory half idle): -0.5 to -3 tok/s, each
  prefetch passes the same load unit that limits them; their own next weights: -1.5; the Xe-cores the front leaves idle:
  +-0. A small test shows the principle works (2 MB prefetched during arithmetic, the read after it 14 us shorter), so it is the load
  unit and the cache's size here (11 MB of attention and 11 of experts a layer visit through an 8 MB cache).
- **Found on the way:** with an event on each launch (a profile, `--prof-gen`, VTune) the driver empties the shared cache between
  launches; without, 1 MB read again costs 2.7 us instead of 26. So gains that come from that cache only show in plain runs.
- **The attention's matrices were held by local memory's lookup rate too** (stall samples: 19 % active, over half of the stalls the
  load unit refusing messages; 2 lookups for 4 weights = ~80 of a q/k/v launch's 145 us). The levels are now computed: they are
  a smooth odd function of the code, z (c0 + c1 z^2 + c2 z^4), fitted at load; 0.57 % rms error, what the int8 tables had (four
  terms 0.12 %, no better KL). The code's bits go straight into a half's mantissa, no conversion. 8 simple instructions a
  weight column, 32 rows each. q/k/v 145 -> 121 us (90 of ~106 GB/s), output 54 -> 46 us. `ARC_NT_POLY=0`: the tables.
- How rows are divided over threads (`ARC_NT_KS` / `SGS` / `KSO` / `SGO`): 9 threads a block of 32 rows in groups of 9 for q/k/v (44.3; 2 of
  16: 42.6), 6 of 12 for the output matrix (all within 1 %).

**04:30-05:05 The draft head (step 7). Plain 44 tok/s -> C++ code ~74, JSON ~82, prose ~48-50 (greedy, 200 tokens, short prompts).**
- `--dspark Neutrino-2-draft.gguf` (runz and the server) loads it: `zero/engine_ntdraft.h`, through the hooks of Inkling 2's DSpark drafter
  (the convolutions' saved inputs, verification, snapshots). The graph worked at the first run: 3 drafts a step on C++ code: 77.8 %
  accepted, 3.33 tokens a pass; 5 drafts 4.55, 7 drafts 5.13. JSON 3.70 / 5.26 / 6.45, prose 2.20 / 2.35 / 2.41.
- First form, everything on the general kernels: drafting 15.5 ms and checking 57.7 ms a step: no faster than plain.
- Checking several tokens in one pass: the one-token kernels take NR rows (2-8) in each launch: the weights are decoded once and each
  further row only adds its products. A pass over 4 tokens 57.7 -> 39.3 ms (one token: 22.6). **The text is the plain run's, token for
  token** (before, with other kernels for the check, it left it at a near-tie after 75 tokens).
- Drafting on its own kernels: the matrices in their 4-bit codes with inputs as halves (they are not rotated, so int8 would lose
  more), everything between them fused, the best token found on the GPU: 15.5 -> 6.0 ms for 3 drafts.
- The guesses come from the head's 4-bit, 3-bit and special rows (98,000 tokens; without the 3-bit ones 3.12 tokens a pass
  instead of 3.28 on code, 1.8 ms cheaper: about the same speed). `ARC_NT_DROWS=0`.
- A draft ends when the product of its guesses' probabilities falls under 0.5 (`ARC_NT_DCONF`), at most 6: code 70 -> 74, JSON 76 -> 82,
  prose 46 -> 48-50 tok/s against a fixed 3. A step may have no draft at all: then it is a plain pass.
- The first start with it builds ~100 kernel variants (each number of rows, of states mixed, ...): over a minute once. To do.
- Checking 4 tokens is now half experts (20 tiles instead of 8), as expected from the lookup limit. **Measured for later: the
  texture unit** serves 16 random lookups in 5.3 clocks from a table of up to 64 KB, fully beside local memory's (16 in 2.24): together
  ~40 % more lookups.

**05:05-05:35 The server, and fewer kernels to build.**
- `serverz --model Neutrino-2.gguf --dspark Neutrino-2-draft.gguf --ctx 8192`: ready in 5 s, the chat format with its reasoning, the prefix
  cache and the drafts all work. A greedy C++ question 62-65 tok/s with 91 % of the drafts accepted; one at temperature 0.7: 41 without
  drafts, 58 with: the server drafts for sampled requests too now (`ARC_DSP_SAMPLED=0`: not; Inkling 2's DSpark stays greedy only).
- The front kernels were built once for every number of mixed states, block starts and rows (~150 builds). These are arguments now: 5
  builds, 6 us a visit slower. Without any kernel in the cache a first run takes ~30 s longer, once.
- One convolution function for one row and for several: with two, the compiler rounded their sums differently.

**05:35-06:20 K and V as int8, attention on the matrix units (step 8, first half). A 4,096-token prompt 323 -> 700 tok/s; 512 tokens
543 -> 657; generation 41.5 -> 42.9 after 512 tokens, 37.3 -> 40.3 after 4,096; drafting on C++ code ~72 -> ~81.**
- Found by looking at long prompts at last: at 4,096 tokens the prompt ran at 310-325 tok/s, 57 % of it the prompt attention
  (`ink_attn`, 7.3 s of 12.7), which still used Inkling's float kernel.
- `zero/kernels/neutrino_a.cl`: the cache holds K and V as int8 with a scale a head and position (2.1 KB a token and layer visit
  instead of 4), K in the systolic units' layout. The attention after `attn_fx.cl` (Qwen's): 8 rows of a head against 32 keys at a
  time, scores and P V on DPAS, the online softmax between them. New here: the distance bias (one more DPAS for 8 rows x 16
  distances with the table stored backwards; each row needs it one column further along: a shuffle), the sink, the
  window, the gate. 7,276 -> 455 ms for the prompt above, 16 times faster.
- One token and verifications use the same kernel with the keys cut into chunks at fixed positions, so a token's chunks (and
  its rounding) are the same alone and among drafts: the drafted text is still the plain one.
- KL 0.0022 (prompt) / 0.0029 (token by token) on the short text (0.0011 / 0.0016 with f16), 0.0053 at 2,700-3,119 (0.0040).
  `ARC_NT_KV8=0`: f16 and the old kernels.

**06:05-06:25 How Fermion-KV works (the user asked for it if there was time).** Nothing is published, so read from their Metal package
(PyPI `fermion-research` 0.3.33, the platform-independent wheel, 9.4 MB, downloaded for this; its licence, the Neutrino-2 one, allows
modifying the compiled software and has no clause on reverse engineering; the NVIDIA runtime, under other terms, was not touched).
The kernel `fv51_kv_seal_blk`, turned back into LLVM's text form with Visual Studio's clang:
- modes `k4v2` (default from 98K of context on), `k3v2` ("compact"), `k4v3`: bits of K and of V;
- per K / V head and block of tokens: each of the 128 channels' mean and standard deviation (f16, of K and of V); each token less
  the mean, over the deviation; its RMS taken out as a scale (f16); signs by a hash of (seed, head, channel); a 128-point Hadamard
  transform; the values, now close to normal, rounded to the levels that are best for a normal distribution (Lloyd-Max);
  optionally the scale corrected for the rounding's loss of length, and optionally one more bit a value: the sign of the error's own
  transform (a sketch, "qjl"). New tokens stay in a plain tier until their block is full ("sealed");
- so attention needs, for every sealed block, the query scaled by the block's deviations and transformed, and the block's output
  transformed back;
- its size agrees with their claim: k3v2 with blocks of 64: 100 bytes a head and token, 0.84 GB at 131K tokens (they say 0.85).
- Simulated in the engine (the rounding applied to K and V, then stored as int8; prompt path, KL on the short text / at 2,700-3,119):
  int8 0.0017 / 0.0058. **All 48 visits**, rotation and a scale a token only: K4 V4 0.0057, K4 V3 0.0115, K4 V2 0.030, K3 V2 0.033 (short).
  **The 8 global visits only** (the other 40 have a window of 1,024 and do not grow): K4 V4 0.0043 / 0.0137, K4 V3 0.0056 / 0.019, K4 V2
  0.0086 / 0.028, K3 V2 0.0113 / 0.039. With Fermion's block statistics (64 tokens, mean and deviation): K4 V4 0.0020 / 0.0084, K4 V2
  0.0055 / 0.0225, K3 V2 0.0060 / 0.0276; the mean alone K4 V2 0.0044 / 0.0206; blocks of 256 K4 V2 0.0066 / 0.025.
- Decision: 8 bits stay the default (131K tokens: 2.2 GB); 4 + 4 bits with the rotation alone for the global visits as an option for very
  long contexts (1.1 GB): no blocks, no second tier, no transform a block; the statistics would halve its error.
- Built (`-DKV4` of `neutrino_a.cl`, `ARC_NT_KV=4`; by itself from 65,536 tokens of context on; 8 and 16 the other forms): KL 0.0031 / 0.0142, as
  simulated. At 30,000 tokens: generation 34.4 -> 35.7 tok/s, the prompt 795 -> 761; at 4,096 both 3-4 % slower: it is for memory and
  very long contexts. 131K tokens: 1.1 GB instead of 2.2 (f16 4.3).

**05:50-06:15 More of the prompt (written afterwards). 4,096 tokens 700 -> 915 tok/s, 512 tokens 657 -> ~870.**
- The router (f32, 445 ms of 6,030) and the controllers' last step (675) on the matrix units: ~10 and 110 ms; the queries' norms moved
  into the attention kernel (328 ms gone); `tanh` from one exp instead of the built-in one (experts' activation 361 -> 203 ms).
- The experts' products as halves, the scales already in, instead of 32-bit sums (half the ~400 MB a visit that passed through memory).
- At 30,000 tokens of prompt: 815 tok/s, then 35 tok/s of generation.
- The server: with the draft head no prefix of a long prompt was reused, since its 8,192-token window was taken for every ring's; now
  each ring counts its own (a second turn over 5,458 tokens: 18 read again, 2.1 s instead of 8).

**06:35-07:00 The experts once more.** The other models checked: Inkling 2 Mini Q4_0 and Qwen4 give the same logits bit for bit as the
build before Neutrino-2.
- **The texture unit as a second source of lookups: built, exact, not kept.** 2-8 of a chunk's 16 steps through a buffer image
  (Level Zero, `read_imageui`), their lookups sent before the others': one row +-1 %, a check pass 46.5 -> 45.7 ms. Stall samples say
  why: with the load unit relieved the threads are 70 % active, so arithmetic is the next limit right behind it.
- **Several rows: the products on the matrix units** instead of a DP4a a row and step (`-DDP`): a check of ~5 tokens 45.7 -> 42.8 ms,
  C++ code 78 -> 82.5 tok/s. For one row it costs more than it saves (43.8 -> 42.5 tok/s).
- Draft threshold 0.4 instead of 0.5 now that rows are cheaper (code the same, JSON 87 -> 89, prose 49 -> 53).

**07:00-07:20 Deep contexts (the user's request: 80,000 tokens deep, a limit of 140,000).**
- Measured, `--bench-pp 80000 --n 128 --ctx 140000 --chunk 4096`, one process a run, order 4 8 8 4:

  | K / V cache | prompt, average over the 80,000 | generation at 80,000 |
  |---|---|---|
  | 4-bit in the global layers (the default from 64K of context on) | 632, 625 tok/s | 28.4, 28.9 tok/s |
  | int8 | 653, 647 tok/s | 25.2, 25.4 tok/s |

  A token costs ~35 ms there against ~22.5 at short contexts: the difference is reading the keys and values.
- **A GPU hang marker at 07:14 (06:14 UTC), my mistake.** The same run with the old f16 cache (`ARC_NT_KV=16`), as a reference: its
  attention needs more than 15 s for a chunk of 4,096 tokens ~12,000 deep, and 15 s was the limit I had given `gpu_guard`. Slow work by
  all signs, not a stuck kernel: the process ended by itself, Windows logged no driver reset, nothing was left running. The rule stays
  the rule: no GPU work after it until the computer restarts (or the user clears the marker). So **not measured yet**: recall and
  KL at 80,000 tokens for the three cache types, and everything below this line that says "not run".
- A f16 reference at this depth needs `--chunk 256` (~12 minutes by the f16 attention's cost so far).
- What the deep numbers say (arithmetic on the sizes, no profile yet): a token reads 0.70 GB of 4-bit K / V at 80,000 tokens, 1.35 GB as
  int8, in ~13.4 and ~17.9 ms: ~52 and ~75 GB/s of the ~102 there are. So the attention kernel is the limit, most of all with 4 bits.
  Two ideas, in this order: (1) **skip the values of spans that do not matter** (`ARC_NT_VSKIP=N`, written, compiled offline, **not run**):
  the attention has a sink of weight 1, so a span of 32 keys all under 2^-N adds less than 32 x 2^-N of a row's weights; its scores
  still count, its values are not read. Decided by a row's own scores, so drafted text stays the plain text. Without the
  switch the kernel's machine code is the same as before. (2) **A form for one row:** the kernel always computes 8 rows, for
  one token 7 of them are copies (and the 4-bit form turns each by its transform).
- The test for recall is written (scratch `deepall.sh`): 48 facts ("The storage code of the cedar tower is 657514.") strewn over 83,157
  tokens of this repository's own documents and code, ~900 tokens of ordinary text after them, then all 48 facts again in another
  order. Scored: which codes come out right, the probability of their digits, and the ordinary text's KL against f16, for int8, 4-bit, and
  both with skipping. A second text has 64 facts in 124,968 tokens.
- `runz --perplexity --ppl-list F` (new): a line for each scored token.

**07:20-07:30 Written without the GPU (compiled offline, not run).**
- A likely reason for the half-speed reading above: the one-token attention never fetches its next keys ahead, the prompt form does.
  `ARC_NT_KPF=N`: N spans of 32 keys ahead (off). With both switches off the kernels' machine code is the same as before.
- The deep test with its texts is kept in `.inferzero\bench-states\neutrino2\deep-test` (now `many.sh`, `kd.ps1`, `ppd.sh`; needle.pl makes the texts): recall and KL first, then the speeds of
  int8 and 4-bit with `ARC_NT_KPF=2` and `ARC_NT_VSKIP=20`, there and back. It starts nothing while the hang marker is there.
- Still to run on the GPU after the last kernel changes (the loops of `nt_group`, 07:00, were run in the server only): KL short and at 3,000,
  drafted against plain text, the server, the two other models bit for bit.

**07:31-09:40 Deep contexts, continued after the restart.** Everything at a limit of 140,000 tokens.

- **How recall is tested.** Facts ("The storage code of the cedar tower is 657514.") strewn through this repository's own documents and code, then
  ordinary text (its KL), then all facts asked for in another order. Counted: codes whose digits are all the most likely ones, and
  the digits' mean -log p. f16 as the reference costs 168 s at 22,766 tokens (in chunks of 256) and grows with the square of the depth.

  | 22,766 tokens | codes right | -log p a code | KL of the text against f16 |
  |---|---|---|---|
  | f16 | 28 of 28 | 0.172 | - |
  | int8 | 28 of 28 | 0.165 | 0.0036 |
  | **keys int8, values 4-bit** | **28 of 28** | **0.173** | **0.0050** |
  | keys 4-bit, values int8 | 28 of 28 | 0.159 | 0.0096 |
  | both 4-bit (the default of the night) | 27 of 28 | 0.252 | 0.0114 |

  | 81,841 - 83,157 tokens, three texts, 232 facts | codes right | KL of the text against int8 |
  |---|---|---|
  | int8 | 42 + 89 + 95 = 226 | - |
  | **keys int8, values 4-bit** | 42 + 89 + 94 = 225 | 0.0047, 0.0048, 0.0042 |
  | both 4-bit | 42 + 91 + 94 = 227 | 0.0115, 0.0154, 0.0107 |

  And f16 itself at 81,841 tokens (24 minutes, chunks of 128): **90 of 92**, so nearly all of the misses are the model's own. KL of the
  ordinary text against it there: int8 0.0037, the new default 0.0049, the same as at 22,766 tokens: the error does not grow with the depth.

  So no form forgets: the one miss of the 4-bit form at 22,766 tokens was chance, as the larger count shows. What it does cost is in ordinary
  text: 3 times the KL, and that comes from the keys (their errors go through an exponential, the values are only averaged).
  **New default from 64K of context on: `ARC_NT_KV=84`, keys int8, values 4-bit.** int8 below that, as before.
- **Tools made for it** (each deep run cost 130 s of prompt before it could measure anything): `runz --perplexity --ppl-variants
  "A=1;B=2"` scores and times any number of settings from one snapshot after one prompt; `ARC_BENCH_POS=N` starts a benchmark at position N
  without a prompt (a token at 83,000: 37.1 ms so, 36.4 with the real text before it).
- **Why the attention was slow at depth** (VTune at 83,000 tokens, one token): 44 % active, 45 % waiting for loads, 57 GB/s, and ~1,420
  instructions a head and 32 keys, of which 16 are the matrix units' products. The kernel always computed 8 rows, for one token too.
  1. A form for 1, 2, 4 or 8 rows (`ARC_NT_NRW`), one row in 128 registers, so twice the threads: 35.6 -> 30.6 ms a token.
  2. The values in the matrix units' own layout, read in whole blocks instead of 16 bytes a lane; the ring's position a counter instead
     of an integer division a step (~30 instructions, the hardware has none).
  3. The loop rewritten: 64 keys a step; what belongs to a row as a whole (largest score, scales) one value a lane for all 8 rows;
     the outputs rescaled only when a row's largest score grows; weights to bytes by two moves in inline vISA instead of a shuffle through
     indirect registers; the 4-bit codes' offset folded in once. ~2,900 -> ~1,200 instructions for 64 keys.

  | the global visits' cache | a 4,096-token chunk at 76,000 | one token at 83,000 |
  |---|---|---|
  | both 4-bit, before | 473 tok/s (attention 4.78 s of 8.7) | 27.0 - 27.5 tok/s |
  | both 4-bit | 664 (2.15 s) | 33.5 |
  | int8, before -> now | 557 -> 591 | 25.3 -> 26.5 |
  | **keys int8, values 4-bit** | **684 (2.11 s)** | **29.5** |

  Short contexts gain a little too: 4,096 tokens of prompt 915 -> 955 tok/s, generation 44 - 46. KL of int8 on the short text 0.0019 (prompt),
  0.0016 (token by token).
- At 30,000 tokens (a limit of 40,000) int8 and the new form are equally fast (A B B A: prompt 774 / 783 / 785 / 734, generation 35.5 / 33.9 / 34.2 /
  33.4 tok/s, the laptop warm by then; 815 and 35.3 cooler), so int8 stays the default under 64K.
- **The whole way:** a prompt of 80,000 tokens 127 -> 107 s (750 tok/s on average), then 28.5 tok/s. With the draft head, C++ code 76,682 tokens
  deep: 45.9 tok/s, the same 300 tokens as without it.
- **The forms must agree exactly,** or drafted text would leave the plain one. They did not at first: the sum of the weights was added in another order
  for 2 and 4 rows. Now one order for all, fused products written out; 96 of 96 logits agree to the last printed digit in every pairing.
- **Tried, not kept:** leaving out the values of 32 keys whose weights are all small (`ARC_NT_VSKIP`): no gain even at 2^-10 of the sink's weight,
  since the attention at depth is spread wide and the sink is a small part of it. Fetching keys ahead (`ARC_NT_KPF`): 2 ms a token on the old
  kernel, nothing or worse on the new one. Taking a fixed mean out of keys and values before rounding: it holds only 22 % of the keys' power
  and 16 % of the values' (means of blocks of 64 tokens: 50 and 27 %).

## The day of 2026-12-25 (branch claude/upbeat-rosalind-35f293)

The user again: improve the speed on my own judgment. Speeds here are lower and noisier than the night's (the laptop warm and in use), so
everything is compared in one process, orders alternated.

**11:55-13:30 Drafting.**
- **Test:** eight prompts (C++, JSON, prose, a C# edit, reasoning, a file explained, a function rewritten, an edit as JSON), all settings in
  one process (`runz --batch` with the draft head). And what is really asked of the server, read from its log: Pi's turns 80,000 - 100,000 tokens deep,
  temperature 1, tool calls, ~62 % of the guesses accepted, 2.1 tokens a pass, 32 - 42 tok/s.
- **The best token in two stages.** A guess read the whole output head, 98 MB, ~1 ms. Its rows are rotated, so some of their columns are a fair
  sample of all: a rough score from 6 of 18 groups of columns, then the best 64 of ~3,070 blocks of 32 rows in full
  (`ARC_NT_DPICK`, `ARC_NT_DBLK`). A round's drafting 12.5 -> 10.0 ms, no guess lost; 68.5 -> 71.0 tok/s over six prompts.
- **Text that repeats.** 1,980 tokens of answers measured: after a repetition of 16 or more tokens the next one follows in 97 %, the next six in 76 %
  (after 40: 99 and 95 %); after 8 - 11 only 83 and 38 %. So from 16 on six guesses for nothing, no draft head (`ARC_NT_COPY`): edits
  +21 %, a function rewritten +15 %, other text the same.
- **The same through JSON** (`tools/text_copy.h`, in the server, `ARC_TEXT_COPY`): a tool call's text differs from the file's by its escapes, so tokens
  repeat for a line at most. Compared with the escapes undone, and written again for the guess: an edit call's text was covered to 87 %, 5.7 of 6
  guesses right. The first agent turns with tools run here at all: Neutrino's calls parse, 82 -> 91 tok/s on the first.
- **The guard that turns drafting off** (`DraftGuard`) is not used with this draft head any more: any disturbance of the timings set it off. The head
  stops by itself where it is not sure: at temperature 1.6 it still wins in every task (50.2 tok/s against 43.4 plain, 48.2 with the guard).
- **Tried, not kept: guesses drawn like the sampler's token.** For sampled requests the guess drawn with the very random number the sampler will use, from the
  draft head's own probabilities (the numbers were checked to be in step). No gain at any sharpness: 2.46 tokens a step for the best token, 2.36 - 2.46
  drawn. The model is mostly sure of itself where the small head is not: its misses are ignorance, not chance.
- **Leaving out experts with little weight** (`ARC_NT_DROP`, off): the last of a token's 8 has 6.8 % of the weight on average. Under 5 / 6 / 6.5 / 8 / 10 %
  left out: KL 0.0016 -> 0.0030 / 0.0042 / 0.0050 / 0.0104 / 0.0281 on the short text, 0.0071 -> 0.0073 / 0.0093 / 0.0105 / 0.0168 / 0.0445 at 3,000 tokens.
  At 6 % ~4 % faster checks. Not worth it unasked. (Giving the share to the others makes it worse: 0.0086 at 6.5 %.)

**13:30-15:00 What limits the prompt, and deep contexts.**
- **Leaving out keys at depth: measured, not possible.** Over 83,000 tokens of real text, 12 tokens x 8 visits x 24 heads: 99 % of a head's weight lies in 42 %
  of the blocks of 64 keys on average (30 - 61 % by visit), 99.9 % in 68 %. To lose under 1 % of the weight, 53 % of the blocks must be read for one
  token, more for several.
- **The attention cut in ~53 pieces a head** instead of 45 at 90,000 tokens, which fills the threads' last round: one token 303 -> 270 us a launch
  (-1.5 ms a token). Several rows are bound by memory already (94 GB/s).
- **The matrix units take 4-bit and 2-bit weights as they are** (vISA `dpas.u4.s8`, `dpas.u2.s8`; OpenCL C has no built-in for it): the words packed,
  32 values a product in 4 or 2 registers, no unpacking. As many products an instruction as with bytes, though. Not used yet; it would allow
  keys in 6 bits (4 + 2) and values without the ~190 unpacking instructions of each 64 keys.
- **The prompt's experts (38 % of a chunk) wait for their activations.** Timed with parts taken out: without the table's lookups 4 % faster, without
  the activations' loads 45 %. Stall samples: 50 % active, 40 % waiting for a load's result. Tried: 32 output rows an item, so each load
  serves two products (256 registers, half the threads): +1 - 2 %; the next chunk's rows prefetched: -27 % (+-0 with 32 rows); each core on one expert at
  a time: -3 %. None kept.
- **Buffers kept out of the 8 MB cache** (the user's idea: what is read once must not push out what is read again; Level Zero's uncached
  allocations): experts and attention matrices: no difference (45.1 / 45.5 tok/s, 29.6 / 29.5 at 80,000); K and V: 17 % slower at depth, since three
  query heads read the same keys.
- Beware: the laptop's speed moves by up to 20 % over a long series (45 -> 36 tok/s for the same build). Only neighbours in one process compare.

## What was tried and how sure the verdicts are (the user, 2026-12-25: for every idea dropped, how deep the causes were explored)

"Verified" is what a measurement showed directly; "assumed" is an explanation nobody tested. The confidence is that the idea is a dead end on this
laptop, not that the measurement is right. Written 2026-12-25, ~16:00.

### Dropped today

| Idea | How tested | Cause: verified / assumed | Not tried | Dead end? |
|---|---|---|---|---|
| **Guesses drawn with the sampler's own random number** (temperature 1) | Built whole (engine hook, sampler, server), the random numbers printed side by side and equal, the texts identical by seed. Sharpness 100 / 60 / 35 % and the best token, 12 requests each, ~3,100 guesses a setting, guard and early stop off: 2.36 / 2.41 / 2.46 against 2.46 tokens a step | Verified on ~40 printed draws only: the model has one candidate at 1.000 where the head has 3 - 5. Assumed: that this is so in general | The drawn number used for *when to stop* guessing; a head trained for it; several candidates checked at once (a tree) | **90 %** for the choice of the guess |
| **Leaving out weak experts** (kept as a switch, off) | KL at 7 thresholds on 248 short positions and 420 at 3,000 tokens; four rules; each eighth of the visits alone (the effects add up); GPU time 25.1 -> 23.3 ms of a 46 ms check | Verified: weights are flat (the 8th has 6.8 %), so little can go. Time falls less than the tiles (11 % fewer, 7 % less time): not looked into | A rule that knows the size of an expert's *output*, not its weight; thresholds for each visit; the prompt | **75 %** for weights alone, 50 % for a better rule |
| **Skipping keys at depth** | The weight of every block of 64 keys recorded at 83,157 tokens | Verified, but on one text, 12 tokens: < 1 % loss needs 53 % of the blocks for one token | Coarse keys for all and exact ones for the blocks that matter (two launches); other texts; blocks of 16 | **85 %** for skipping whole blocks, 50 % for coarse-to-fine |
| **Prompt experts: 32 output rows an item** (each load of activations used twice) | Exact in form, KL not checked. In one process, 6 rounds: 855 against 833 tok/s, then 816 / 816 | Verified: 50 % active, 39 - 42 % waiting for load results, in both forms. Assumed: half as many threads eat the gain | 24 rows; 32 rows with fewer groups and all threads; which cache level the waits come from | **50 %: open** |
| **Prompt experts: activations prefetched a chunk ahead** | -27 % with 16 rows (6 rounds alternated), +-0 with 32 | Assumed: too many extra messages (each thread asks for rows its neighbours ask for too). Not checked with counters | One thread of a group asking for all; prefetch into the big cache only; a shorter distance | **60 %** |
| **Prompt experts: each core on one expert at a time** | -3 % (6 rounds) | Not explored. The expectation (fewer reads from the shared cache) was not checked with counters | With the 32-row form measured cleanly (that run was disturbed); two experts a core | **50 %** |
| **Streamed buffers kept out of the cache** (the user's idea) | Level Zero's uncached allocation for experts, attention matrices, K / V, singly and together, in two orders | Verified: experts + matrices no effect (45.1 / 45.5 tok/s, 29.6 / 29.5 deep); K / V -17 % deep. So the flag does work for K / V; for the others it was not checked. Assumed: K / V suffers because three heads share the keys | Cache hints on single loads (uncached in the big cache, cached in the small one); whether anything small is really evicted today | **80 %** by whole buffers, 60 % by hints on loads |
| **Exact products for the 4-bit format on the matrix units doing twice the work** | A probe kernel, every half-byte set alone | Verified: `u4` weights are packed two depths a register; 32 values a product as with bytes, not 64 | - | **100 %** for "twice the work"; the format itself is worth using (below) |
| **Guesses from short repetitions** (under 16 tokens) | 1,980 tokens of eight answers, by length of the repetition | Verified: 83 % right after 8 - 11 tokens, the head is as good | Together with the head's own probability | 80 % |

One mistake to know about: a first run of the prompt variants (32 rows, one expert a core) went on beside another GPU job, so its numbers are not
used. The run without activation loads (1,250 -> 930 and 680 ms) was two single runs, before that; it is the reason to call the
prompt's experts **open**: up to 45 % less time if the activations cost nothing. Which level they wait for is the next thing to measure.

### Dropped in the night, seen again with these questions

| Idea | Cause: verified / assumed | Not tried | Dead end? |
|---|---|---|---|
| **The texture unit for lookups** | Verified: exact, 2 - 8 of 16 steps, +-1 %; with it the threads are 70 % active, so arithmetic is next | Cheaper steps for it (their coordinates and signs cost ~10 instructions more than a normal step) | 75 % |
| **Weights fetched ahead across kernels** | Verified: that the principle works alone (a 2 MB read 14 us shorter), and -0.5 to -3 tok/s inside the expert kernels. Assumed: the load unit and the cache's size | From the *memory-bound* kernels before the fronts (`nt_o`, `nt_qkv`), which have load units to spare | **55 %: open** |
| **Items handed out by a counter** | Verified slower (10.5 - 12.5 against 10.2 ms). Why was not explored | Handing out several at a time | 70 % |
| **One row's products on the matrix units** | Verified slower in one process (43.8 -> 42.5 tok/s) | - | 85 % |
| **Values skipped below 2^-10 of the sink's weight** | Verified today: the weight is spread, the sink has 0.5 % of it | see "skipping keys" | 90 % |
| **Keys fetched ahead for one token at depth** | Verified: that kernel is bound by memory (82 - 95 of ~104 GB/s) | - | 90 % |
| **A fixed mean taken out of keys and values** | Verified on two texts: 22 and 16 % of the power. The KL was not measured | Means of blocks of 64 tokens (50 and 27 %), which would make 4-bit keys better | 85 % for a fixed mean, **30 % for block means: open** |

### Kept today

The best token in two stages; guesses from copied text (by tokens from 16 on, by text through JSON escapes in the server); no draft guard for this head;
the attention in ~53 pieces a head. Each with its numbers above.

### Being worked on at the time of writing: the merged front steps (`nt_front`, 3.1 ms of a 22 ms token)

- Timed from inside, clocks at ~2 GHz, the FFN's step with loop messages: first loads 11 - 13 thousand, the mix 4, controller down 13, up 18, router 11, sums 1.5,
  **the choice of 8 experts 9 - 12**, rotation 2.4, int8 2.1; ~76 in all.
- **A wrong explanation, tested and withdrawn:** that the choice is slow because its code runs once and has to be fetched. The same logic with short
  loops took as long (12.1 against 11.7 thousand). So the claim for `nt_group` in the night (rolled loops: 15.6 -> 15.6 us, no gain either) was not
  verified and is likely wrong too.
- The better candidate: its 8 results are written one after another, each after a read of its expert's scale from memory. One gather for all gave ~3,000 of
  the 12,000 clocks; the rest was something else (below: jumps).
- Next: the grouping of several rows' experts by the last row's work-group (saves the launch `nt_group`, 0.75 ms a check of 5 tokens); `nt_outn` with
  block reads (1.5 ms); the first loads issued together; then the cache with native 4- and 2-bit products (keys in 6 bits: -18 % bytes at
  depth, estimated 5 % a token at 90,000); then the prompt's experts (above).

**~15:00-16:30 The launches between the products, and the deep cache in fewer bits.** (Clocks at ~2 GHz from inside the kernels, `ARC_NT_TS`; medians.)

- **What made the front steps slow: jumps.** Neither the code's length nor the experts' scales one after another (both explanations above were wrong or a small
  part): the disassembly showed that the compiler turns `&&`, `||`, `? :` on uniform values and OpenCL's `tanh` into branches, ~200 of them in one pass of
  straight code, and a jump costs tens of clocks when nothing else can run. The ranking of the 128 experts went from 7,400 to 2,100 clocks by `&` and `|`
  instead of `&&` and `||`, nothing else changed. So also: `tanh` from one `native_exp`, the mix's weights in lanes instead of one state after another (600 -> 345
  instructions), `select()` in the convolution.
- **What the first 12,000 clocks were:** not a chain of waits. With every load asked for before the first is waited for, all of them are there at once, but the
  first 6,000 clocks pass before the last is accepted: the one Xe-core that runs the step brings in ~150 KB there and ~0.9 MB later (controllers, router).
  Hardware counters: 28 - 41 % of the samples waiting to send.
- **Idle cores fetch for the busy one** (`ARC_NT_FRH`, 1): one more work-group on another core asks for the controllers' and the router's matrices, into the
  big cache only (inline vISA `lsc_load.ugm.uc.ca` without a destination). 2, 4 or 7 such groups were slower: they take the memory from the step's own first loads.
- Together: the FFN's step with loop messages 73,000 -> 45,000 clocks, without 43,000 -> 28,000, the attention's 61,000 -> 49,000 and 12,700 -> 10,600. In a plain
  token's profile 3.1 -> 2.15 ms.
- **The experts' sum** (`nt_outr` for `nt_out1` and `nt_outn`): a sub-group makes 64 columns of a row with block reads: 0.67 -> 0.38 ms a token, 1.5 -> 0.8 a check of 5.
  **The grouping** of several rows' experts (`nt_group`): keys of 16 lanes compared by broadcast instead of a loop of 64 single loads: 0.75 -> 0.30 ms a check.
  **K, V and Q's rows** (`nt_rows`): 0.44 -> 0.40.
- **The deep cache's codes as the matrix units take them** (`neutrino_a.cl`, `KB` / `VB`): `dpas.u4` and `dpas.u2` multiply packed 4- and 2-bit codes directly (checked against plain
  arithmetic, 1 - 8 rows, exact), so nothing is unpacked and keys can have 6 bits: 4 in one plane, 2 in another. A word of V now holds eight positions, so
  one thread writes eight positions of a head (`nt_kv4`) and keeps what others wrote.
- **A key's scale.** At 82,000 tokens 6-bit keys first gave 87 of 92 facts (int8 90) and three positions with a KL of ~1, all of them numbers copied from far back.
  The scale with the least error makes every product with the key smaller (1.2 % with 4 bits), beside the sink's and the bias's part of the score, which are not.
  With the scale that keeps the key's product with itself (and the values' unit 1.17 % larger; 64 levels up to the largest value instead of a fixed step):

  | 81,841 tokens, against f16 | KL before | KL now | facts of 92 |
  |---|---|---|---|
  | keys int8, values 4-bit | 0.0050 | 0.0045 | 90 |
  | **keys 6-bit, values 4-bit: the default from 64K on** | 0.0066 | **0.0049** | 87 -> **90** |
  | both 4-bit | 0.0147 | 0.0094 | 89 -> 91 |

  At 22,766 tokens 0.0049, 0.0050, 0.0099, 28 of 28 each. One, 2, 4 and 8 rows give the same digits in all three forms (96 of 96).
- **Speed at 90,000 tokens**, checks of 3 tokens, there and back: the attention 14.4 ms (int8 keys), **12.4** (6-bit), 10.4 (4-bit) of ~46. The global visits then read at ~94 GB/s,
  79 % of the samples waiting for loads: memory is the limit again. ~1.9 ms of it are the 40 visits with a window, ~47 us each, far from any limit: open.
- **4-bit keys in some visits only** (each of the 8 alone, before the new scale): +0.0004 to +0.0013 each, they add up. Not used.

**16:27 The GPU was lost, by a mistake of the comparison, not by these kernels.** Last night's `runz.exe` was started from this worktree's folder. A program takes
`zero\kernels` of the folder it is started in, so the old program ran the new kernels: another layout of the cache, other arguments. It says so in its log
("these kernels are not the ones next to this program"), which my script threw away. Consequences: no GPU work until the computer restarts; and the comparison "last night's
build against this one" of ~15:30 (45.8 against 46.4 tok/s) compared the old program with new kernels too and **says nothing about last night's speed**. An old build must be
started in its own checkout (as `regress.ps1` does).

| Idea of this part | How tested | Cause: verified / assumed | Not tried | Dead end? |
|---|---|---|---|---|
| **More than one helper group** for the front | 0, 1, 2, 4, 7, medians of the steps | Verified: the first loads take 17,000 - 26,000 clocks instead of 12,000 | Helpers that wait until the first loads are in; helpers in the launch *before* the front, whose cores are idle (`nt_outr`, `nt_oin`) | 40 %: **open**, ~0.25 ms a token |
| **Shorter code for the choice of experts** | Rolled loops against unrolled | Verified: the time was jumps | - | 95 % |
| **4-bit keys everywhere** | KL and recall at two depths, speed | Verified: twice the KL of ordinary text, no facts lost | A better step for each key; Fermion's means of blocks of tokens (half the error) | **30 %: open**, 2 ms of 46 at 90,000 |
| **4-bit keys in the least sensitive visits** | Each visit alone at 22,766 tokens | Verified: costs add up, no visit is free | After the new scale | 60 % |

**Not checked yet, because the GPU may not be used:** the KL of short texts and at 3,000 tokens after the last kernel changes, drafted against plain text, the server, the two
other models bit for bit, prompt speed at depth, and a clean comparison with last night's build.

**16:43-18:30 After the restart: the checks, a clean comparison, prompts deep in a context, repeated requests.**

- **All checks passed.** KL: prompt path 0.0019, token by token 0.0014, positions 2,700 - 3,119 0.0057 (0.0071 with the night's kernels), with the long contexts' cache 0.0088 (0.0120).
  Drafted text is the plain text in six runs (code, prose, JSON, an edit; both cache forms). Inkling 2 Mini Q4_0 and Qwen4 35B-A3B: the same logits bit for bit. The server: the same
  text with and without copied guesses, tool calls, the prefix cache.
- **Against last night's build,** each started in its own checkout, processes in the order A B B A, medians of 3 rounds each:

  | tok/s | night | day | |
  |---|---|---|---|
  | generation after 512 tokens | 41.9 | 44.7 | +7 % |
  | at 83,000 tokens | 29.0 | 31.6 | +9 % |
  | with the draft head: C++ code / JSON / prose | 69.2 / 74.8 / 47.9 | 74.3 / 79.4 / 54.1 | +7 / +6 / +13 % |
  | editing a file | 73.1 | 101.9 | +40 % |
  | prompt of 512 / 4,096 | 763 / 872 | 776 / 880 | +1 - 2 %, within the noise |
  | 1,024 new tokens at 83,000 | 587 | 568 | **-3 %**: the 6-bit keys take twice the products; mended below |

- **Prompt attention filled three quarters of the thread slots.** Counters at 83,000 tokens: 56 % active, 73 % occupied. A work-group was 4 x 3 sub-groups and a core has 32 slots
  with 256 registers, so two groups fit, 24 threads. Now 10 x 3: one group of 30, which also shares one set of fetches ahead. In one process, alternated: 1,024 new tokens at 83,000
  591 -> 621 tok/s, 4,096 522 -> 570, 200 430 -> 448; short contexts the same.
- **The windowed visits in pieces of 192 keys instead of 64** (`ARC_NT_CKW`): 17 pieces x 8 heads were 136 work-groups where 80 fit, two rounds. A pass of 3 tokens: attention 4.5 -> 4.2 ms,
  putting the pieces together 1.07 -> 0.91.
- **The server reads a repeated or changed last message alone.** Its only resume point for this family was the prompt's very end, so the same request again, or another last message, read the
  whole conversation: 105 s at 78,000 tokens. Now one more where the last message starts, in GPU and host memory, nothing on the SSD: 13,200 -> 157 ms at 10,300 tokens, the same text as a
  fresh server's.

| Idea of this part | How tested | Cause: verified / assumed | Not tried | Dead end? |
|---|---|---|---|---|
| **`nt_oin` merging its pieces with loads in groups** (kept, no gain) | 1.07 -> 0.85 - 0.91 ms together with fewer pieces; alone nothing | Verified with timestamps: the merge is 0.9 of ~7 us inside the kernel; the blocks' mix is 2.7, the low-rank part 1.7. The profile says 15 us a launch: where the other 8 go was not found | The mix in two steps (a transform across registers, then the 3 blocks): ~1 us a launch, 0.05 ms a token | 80 % for this kernel; **the 8 us: open** |
| **Other group sizes for prompt attention** | 1, 2, 4, 5, 10 row groups, 5 rounds alternated | Verified: 2 and 5 (30 threads too, in smaller groups) give nothing sure, 10 does, so the shared fetches matter as much as the slots | - | done |

**17:50-19:20 Prompts: +24 to +34 % against the night's build.** Whole chunks, settings alternated in one process unless noted; each step kept.

| Step | tok/s, 4,096 tokens | Why |
|---|---|---|
| **An expert tile's inputs side by side** (`nt_gathert`, `ARC_NT_SPAN`) | 952 -> 1,039 | A tile's 72 pieces of 2 KB lay a megabyte apart, a memory page each. Found by elimination: with every load from the nearest cache +11 %; the pieces shifted against each other +-0, so not lines that push each other out; in one block +8 % |
| **The attention's matrices in the turned space** (`nt_gemm` through `gemm_xw.cl`, `ARC_NT_XW`; processes A B B A) | 1,018 -> 1,159; 1,024 tokens 957 -> 1,103; 200 tokens 647 -> 771 | `gemm.cl` rescales after every 32 inputs: 28 % of the matrix units' peak. Turned, one scale a row is enough and a product is one integer sum: 47 %. The sink and the taps go with them, the norm, turn and rounding are one launch, and the matrices are no longer kept twice |
| **Convolutions down the rows, added in the same launch** (`nt_convn`, `ARC_NT_CONVN`) | 1,171 -> 1,217 | Each row was read four times, the result written and added by a second launch. The same digits |
| **The mix over depth with one exchange a row** (`nt_mixn`, `ARC_NT_MIXN`) | 1,222 -> 1,259 | One pass and barrier for each of up to 25 sums before |
| **Controllers with one rounding launch** (`nt_q1`, `nt_controls`, `ARC_NT_CTL`) | 1,261 -> 1,302 | The normed copies in f32 (75 MB a controller and chunk) were written and never read; what three controllers share was made three times |

Against last night's build (each in its own checkout, A B B A): prompts of 512 / 4,096 / 200 tokens 871 / 961 / 651 -> 1,123 / 1,286 / 839; at 83,000 tokens 1,024 / 300 new ones 627 / 515 -> 776 / 663;
generation there 29.0 -> 32.5, short 45.6 -> 47.0.

Accuracy after all of it: KL prompt path 0.0017, token by token 0.0013, at 2,700 - 3,119 0.0045; at 81,841 tokens 0.0053 against f16, 89 of 92 facts (f16 90; the forms tried today gave 87 - 91). Drafted
text is the plain text, the other two models are the same bit for bit, the server's tests pass.

| Idea of this part | How tested | Cause: verified / assumed | Not tried | Dead end? |
|---|---|---|---|---|
| **Another threshold for ending drafts deep in a context** | 78,000 real tokens, four tasks, temperature 1, two seeds each: 22 / 30 / 40 % gave 33.4 / 35.0 / 35.8 tok/s; short, six texts: 25 / 40 / 55 % 70.4 / 72.7 / 72.8 | The expectation (dearer passes, so more guesses) was wrong: a further row costs more there too. Not split into parts | Over 40 % deep; one threshold a text from the measured speed | 85 % |
| **Input pieces shifted against each other** | 66 and 130 rows, 5 rounds | Verified: +-0 | - | 95 % |

**Open for prompts, by expected gain:** (1) a tile's gate / up, activation and down in one work-group, so ~600 MB a layer visit stay in the big cache: ~9 % estimated, not simple; (2) the states between the launches as halves:
~4 %; (3) norm, turn and router of the experts' input in one launch: ~1 %. A chunk of 4,096 is ~3.15 s now: experts 40 %, attention 9 %, its products 11 %, the steps on the states ~18 %.

**20:00 Can the experts' lookup table be smaller, or computed? (the user's question; arithmetic and a CPU check of the codebook, nothing timed on the GPU)**

- **What is in the 128 KB:** the codebook is 1,024 entries of 4 int8 (4 KB). The rest is work done ahead: 4 turns, 3 of the 4 signs, the scramble's last step.
- **The codebook has no structure.** 1,024 different entries, 991 - 1,005 different pairs, no order, 50 % negative, its energy spread over the index bits as a random sequence's
  (single bits 0.4 - 1.5 %, pairs 3.7 - 6.2 %; random: 1.0, 4.4). Entropy 7.21 bits a value, a Gaussian of its width has 7.26. Compressed: 3,772 of 4,096 bytes at best (brotli; 7-Zip's LZMA2
  3,793, PPMd 3,876). The order of the entries alone is worth ~1,100 bytes (sorted: 3,092), but the weights' codes refer to it. So it is a random sample of the normal distribution, and
  nothing shorter than itself computes it. The 128 KB table goes down to 20.6 KB (LZMA), which does not see the rule that makes it.
- **A smaller table in local memory gains nothing:** 16 to 128 KB answered at the same rate (03:10 above).

| Idea | How looked at | Cause: verified / assumed | Not tried | Dead end? |
|---|---|---|---|---|
| **Entries computed** | The codebook's statistics | Verified: random | An approximation (costs accuracy: the nearest other entry is 6.7 % of the power away) | 97 % |
| **The 4 KB codebook in each thread's registers** (it has 8 KB) for all steps | Counted: turn and signs cost ~14 clocks a step more, 19 are used, the lookup limit is 36 | Assumed from instruction counts; the speed of indirect register reads on Xe2 is unknown | A minute's micro-benchmark | 85 % |
| ... for a part of the steps, beside local memory | The same count allows ~25 % fewer lookups on paper; the texture unit, a cheaper second source, allowed ~35 % and gave +-1 % | Assumed | As above | 75 % |

**Two ideas that came out of it, discarded by the user the same evening as not promising enough. Neither was tested: all numbers are estimates from earlier measurements. As dead ends:
the first 40 % (it could work, but only for passes without drafts, which are the rarer ones in use), the second 60 % (at best 3 % for 0.8 GB):**
1. **One Xe-core an expert, all three steps in one launch** (one token: 8 experts, this GPU has 8 cores, and every expert takes the same number of lookups). Gate / up takes ~117 us of which lookups need ~91, down 65 of 45, the
   activation 10: ~55 us a visit beyond the lookups, 2.7 ms a token. One launch instead of three stages the table once and waits once; maybe a third to a half of it, ~1 ms. Only for passes of one token: with drafts there
   are 13 - 20 experts for 8 cores.
2. **More memory for fewer lookups:** while the experts run ~40 % of the memory bandwidth is idle. A part of the weights kept as plain 4-bit values would use it: balanced at ~10 % of them, 6.5 -> 5.9 ms at best, for ~0.8 GB
   more memory and a little accuracy. It competes for the same bandwidth with fetching the next attention matrices during the experts.

**21:20-23:15 Prompts again: a chunk of 4,096 tokens in ~2.0 s instead of ~3.2** (the user: "go through all of the optimizations that you think still have individually at least 3 % speedup potential").

Each step timed alone in a small program with the model's own weights and a real text's routing (the attention against an exact result computed on the CPU), then in the engine.

| Step | tok/s, 4,096 tokens | What was found |
|---|---|---|
| **The experts' products (`nt_mm`): 32 output rows x 64 slots an item, 256 registers** | 1,142 -> 1,433 (A B B A; 1,024 tokens 1,095 -> 1,351; 300: 870 -> 1,037), the same bits | 26.5 -> 15.4 ms a layer visit. The day's verdict on this form ("+1 - 2 %, 50 %: open") was wrong because of the compiler, not of the idea: see "What the compiler does" below |
| **Gate and up rows of the same outputs side by side** (reordered at load), the activation in the product kernel | -> 1,518 | Half of what passes through memory between the two kernels |
| **The activation with one reciprocal** instead of four exact divisions, e^g as the square of e^(g/2) | -> 1,636 | The divisions took 4.9 of the kernel's 15 ms, now 0.6 |
| **A chunk's states as halves** (`ARC_NT_HST`), norm + turn + router of the experts' input in one launch, the draft head's context as matrix products (768 launches of 8 rows before) | 1,622 -> 1,840 | These steps wait for memory only: the mixes 208 -> 104 ms a chunk |
| **The attention's matrices** (`nt_pgemm`, `ARC_NT_PG`) | 1,785 -> 1,834 | The matrix units at 41 instead of 32 TOPS (59 with everything in the core's cache): whole pieces of 16 rows a message, asked for ahead |
| **The attention** (`nt_attnp`, `ARC_NT_ATTNP`) | 1,805 -> 1,849; **80,000 tokens deep 1,096 -> 1,231** | A global visit at 80,000 tokens 208 -> 150 ms, a windowed one 5.6 -> 4.35. As far from the exact result as before: 10.58 against 10.58 % (the 6- and 4-bit cache), 1.25 against 1.00 % (int8) |
| **The experts' inputs gathered in messages of 256 bytes**; queries, gates and attention outputs as halves (`ARC_NT_HQ`) | -> ~1,930 | Half a cache line written costs as much as a whole one: 118 -> 64 ms a chunk |

**What the compiler does (IGC 2026.2, 256 registers), found by its machine code; it explains several of the earlier "no gain":**
- A private array beyond some size (16 x 8 registers) stays in memory, whatever the loop. Named variables do not.
- A register written in parts only (inline code that fills an eighth at a time) counts as live from the kernel's start. In 20 variants of a loop that were 640 registers, all spilled.
- Inline code with an output operand that is also read makes a second copy of it when it has several outputs. Passed as inputs and changed in place, there is none (`__asm__ volatile` keeps the order).
- What is left to it moves: conversions sink below the next products, loads rise, and the values in between need registers. In `nt_attnp` every step on more than 4 registers is one block of inline code.
- An integer division by a value unknown when compiled: ~33 instructions and two changes of the rounding mode. Five of them and ~24 jumps a pass cost the attention ~14 %.
- An address the compiler knows to be the same in all lanes is spread over 16 lanes before each inline load.

**What the hardware does, measured:** a product of 8 x 8 on the matrix units takes 16 clocks, and one thread starts one only every 32: below two threads an EU in their products the units idle. The core's cache gives 170 - 230 B a
clock in blocks of 256 - 512 B, the shared one 50 - 70. Dot products of bytes take an operand without a type as signed.

**Three mistakes on the way. Two were found by the exact reference:** a weight that rounds to 256 is a byte of 0 (the largest key lost: now 244 at most), and the weights' sum may not be taken from the rounded bytes: hundreds of keys below half a
byte count together (outputs 5 - 7 % too large). The third by the check that drafted text equals plain text: the attention read the
values' scales of cache places never written, so a short prompt's first prediction depended on whether the draft head was loaded (0.44 against 0.75 for the same token). Their range is fixed now and the caches' scales start as zeros.

| Idea of this part | How tested | Cause: verified / assumed | Not tried | Dead end? |
|---|---|---|---|---|
| **128 slots a tile, 16 rows** | Alone, with registers pinned: 20.7 ms a visit against 16.0 | Verified by taking parts out: twice the activation loads of the 32-row form for the same products | With 32 rows it needs more registers than there are | 90 % |
| **Other work-groups for `gemm_xw.cl`** (columns shared, steps locked, 2D loads, prefetch) | 12 shapes alone | +4 % at best, 2D loads -30 %. Not explored further: the new kernel replaced it here | The new kernel for the other models (Qwen4 uses `gemm_xw.cl`) | open for Qwen4 |
| **The bias table turned round** (one gather for eight loads) | Alone: no gain, 30 instructions fewer a block | Assumed: a gather costs what eight block loads do | - | 80 % |
| **Barriers in the attention, other prefetch distances and kinds** | Alone, 80,000 tokens: 177 - 196 ms against 178 | Verified: the threads do not drift apart | The keys through local memory, one load for all threads | 70 % |
| **One instruction less in the one-token decoder** (as in the prompt's) | 6 rounds: 46.9 / 45.5 tok/s | Verified: it is bound by lookups | - | 95 % |
| **The most used experts kept as plain 4-bit values** (a sharper form of the idea discarded in the evening; not built) | Counted: the 4 most used of a visit are 22 % of all uses. But 8 experts already read 11.5 MB in 187 us, 60 % of the bandwidth, and a plain one is 4 MB | Arithmetic only: at best 157 us, -7 % of a token; 3 - 5 % likely, for 0.3 GB | 3-bit values | 65 % |
| **An expert's weights decoded once for several tiles through local memory** (not built) | Arithmetic: the lookup table must shrink to 64 KB, and decoding and multiplying take turns behind barriers | Assumed: 3 - 4 % of a prompt | Part of the lookups through the texture unit in the prompt kernel, whose arithmetic is not the limit: also ~4 % | **50 %: open** |

**Open, by expected gain:** the global visits' keys in 4 bits with the mean of an earlier block of 64 tokens taken out (the one before the last is always complete, so nothing has to be written twice; its mean stored beside the block, a score more a
block). It should be about as exact as 6 bits now: a token at 90,000 ~2 of 46 ms, prompts at 80,000 ~10 %, 0.27 GB less at 131K. It touches the cache's writer, both attention kernels and the snapshots. For generation alone nothing else above 3 % is
known: the experts are at the lookup limit (17.4 ms for ~20 experts of a pass of 3 tokens, 16 at least), the matrices at 77 - 92 % of the memory bandwidth, the small kernels have no divisions and few jumps left.

**00:15-00:50 At the full context, and the windowed visits again.**
- **Recall at 124,968 tokens** (60 facts scored): 57 with tonight's kernels and the 6- and 4-bit cache, 57 with the kernels before, 57 with f16 caches (55 minutes in chunks of 128). The three misses are the model's own. The KL against
  that reference, a second text, drafted against plain text and a server conversation at that depth are not done (the user: later; `QUEUE.md`).
- **The 40 visits with a window hold nothing more** (the user's question whether 1 ms is there). A visit reads 2.2 MB, and the kernels that only wait for memory take 8.9 us + bytes / 102.7 GB/s: 31 us at least. Measured with full windows: 32.5 us for
  one token, 37 for three; so 0.07 - 0.25 ms a pass at most, of 24 - 40. The afternoon's "~47 us, far from any limit" does not hold any more. Pieces of 384 keys: 42.5 us, so 192 stays. As a dead end: 90 %. Below the floor only with fewer bytes (values in
  4 bits: ~5 us a visit, at a cost in accuracy).
