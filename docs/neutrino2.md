# Neutrino-2: the weights, their GGUF and the engine's kernels

Neutrino-2 is Fermion Research's compressed version of Inkling 2 Mini
([FermionResearch/Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)): the same network, tokenizer and
hyperparameters, 4.8 GB instead of 14 GB (Q4_0). This page describes its files, the GGUF that
`tools/convert_neutrino.cpp` makes of them, what was checked, and how the engine runs it.

**Status (2026-12-25, night):** runs in `runz` and `serverz`, with its draft head, on one GPU. On the Arc 140V ~47 tok/s plain and
54 - 124 tok/s with the draft head (prose - editing a file), prompts at ~1,560 - 1,930 tok/s, 9.5 GiB of GPU memory with 131,072 tokens of context. Deep in a
context, 83,000 tokens: ~32 tok/s plain, prompts at 1,020 - 1,110, and facts from there are recalled as with f16 caches (below).
The kernels for it need Xe2. There are older, slower forms for other GPUs, but their two product kernels (`nt_mv`, `nf_mv`) do not compile for the 125H's
GPU and Alchemist (block reads in 32 lanes; offline compiler, 2026-12-25), so there Neutrino-2 does not run yet.
What was tried on the way, what it gave and why: [neutrino2-log.md](neutrino2-log.md). For whoever writes a Vulkan engine for an AMD RX 580 with this
repository as the reference: [neutrino2-vulkan-rx580.md](neutrino2-vulkan-rx580.md).

The format was worked out by [danslo/neutrino2-vulkan](https://github.com/danslo/neutrino2-vulkan) (MIT). The code
here is written anew and does not use Fermion's program. The weights, a converted file too, stay under the
[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md): whoever
passes a converted file on must include the licence, say that it was changed, and show "Powered by Neutrino, Fermion
Research" (the converter writes the last two into the GGUF's description).

## Converting

Four files are needed: `neutrino-2-server.weights`, `tokenizer.json`, `chat_template.jinja`, and the first 5 MB of
`neutrino-2-mac.weights`. The server file holds its matrices rotated but not the rotations; the Mac file has them as
plain numbers at its start (the whole Mac file works too). The converter downloads nothing:

```powershell
curl.exe -L -r 0-5242879 -o neutrino-2-mac.head https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-mac.weights
```

```powershell
.\build.ps1 tools\convert_neutrino.cpp
```

```powershell
bin\convert_neutrino.exe neutrino-2-server.weights Neutrino-2.gguf --rotations neutrino-2-mac.head --tokenizer tokenizer.json --chat-template chat_template.jinja
```

About 10 seconds, 4.8 GB. A file of an older layout (1 or 2, before 2026-12-25) is refused with a message: convert it again. The
converter stops with a message, and leaves no output, when

- the source is cut off or damaged (its size, and Fermion's SHA-256 of every entry);
- the source has an entry the converter does not know, or a parameter other than the ones below;
- a rotation is not one (signs other than ±1, a matrix that is not orthogonal);
- the written file, read back and put into the source's order, differs from the source in any code or scale.

The draft head is a repository of its own (FermionResearch/Neutrino-2-Draft, `neutrino-2-draft-server.weights`, 136 MB, the same
licence). Named `<model>-draft.gguf` next to the model, the server finds it by itself:

```powershell
bin\convert_neutrino.exe --draft neutrino-2-draft-server.weights Neutrino-2-draft.gguf
```

`convert_neutrino --unpack Neutrino-2.gguf out.gguf` writes the weights as plain Q8_0 tensors (27.7 GB), rounded to 8
bits after the rotation is undone (0.6 % error). It is for checking accuracy, not for use.

## The codes

**Trellis tiles** (`tc`; the experts, and the rare tokens' rows). A tile is 576 consecutive weights of a row in
18 x `rate` bytes, `rate` 4 to 8: 144 steps of `rate` bits, 4 weights a step, so 1 to 2 bits a weight. The tile is a
circular string of bits, the most significant first. A step's state is the 16 bits that end with its own bits, so
neighbouring steps share most of their state and each tile decodes alone. From the state `m` (16-bit arithmetic):

```
m ^= m >> 8;  m *= 0x88B5;  m ^= m >> 7;  m *= 0xDB2D;  m ^= m >> 9
entry  = codebook[m & 1023]                      4 int8 values
w[i]   = entry[(i + (m >> 14)) & 3]              turned by bits 14-15
w[i]   = -w[i]  if bit 10 + i of m is set
weight = w[i] / 36 * scale[row]
```

**Levels** (`nf`; the attention, the common tokens' rows). 3-, 4- or 5-bit indices, the first in the low bits, into
the best 8, 16 or 32 levels for a normal distribution (Lloyd-Max; the converter computes them and stores them), times
an f16 scale per group of 64 or 128 columns.

**The rotation.** A stored matrix is S = W R with R = diag(sign) (Qᵀ ⊗ H): `sign` ±1 per column, Q a small orthogonal
matrix, H the normalized Walsh-Hadamard matrix. To use S directly, the input is turned instead: W x = S (Rᵀ x), one
fast transform per input vector (`Rotation::apply`).

| Matrix | Columns | Q x H |
|---|---|---|
| attention in (q, k, v, gate, rel: one rotation a layer), experts' gate / up, embedding, head | 2304 | 9 x 256 |
| attention output | 3072 | 3 x 1024 |
| experts' down | 1152 | 9 x 128 |

## The GGUF

Architecture `inkling2_loop`, with the keys of an Inkling 2 Mini GGUF, and:

| Key | |
|---|---|
| `neutrino.layout` | 3; raised when the tensors' layout changes (1: 32-bit words of 16 rows; 2: so the levels only). A reader refuses any other number |
| `neutrino.token_embd.tc_rate`, `neutrino.output.tc_rate` | bits a step of the vocabulary's trellis rows (7, 8) |
| `neutrino.source_manifest_sha256` | the release it was made from |

Dimensions below are in GGUF order, the fastest first. **The words of consecutive rows are interleaved:** word `w` of
row `r` is at `(r / 32 * words_per_row + w) * 32 + r % 32`, words of 16 bits (I16), so that one sub-group block read gives every
lane its row's word. The levels' f16 scales per group are interleaved the same way.

| Tensor | Type, dimensions | |
|---|---|---|
| `neutrino.expert_codebook`, `neutrino.vocab_codebook` | I8 [4, 1024] | |
| `neutrino.levels_3`, `_4`, `_5` | F32 [8], [16], [32] | ascending |
| `P.rot_sign`, `P.rot_q` | F32 [columns], [nq, nq] | P: `blk.N.attn_in`, `blk.N.attn_out`, `blk.N.ffn_gate_up_exps`, `blk.N.ffn_down_exps`, `token_embd`, `output` |
| `blk.N.ffn_{gate_up,down}_exps.tc_index` | I32 [2, 128] | per expert: its first 16-bit word in `tc_data`, its rate |
| `blk.N.ffn_{gate_up,down}_exps.tc_scale` | F16 [2304, 128] | per output row |
| `blk.N.ffn_{gate_up,down}_exps.tc_data` | I16 [words] | the experts in order; a row is 4 tiles (gate / up) or 2 (down) |
| `blk.N.attn_{q,k,v,gate,rel,output}.nf_data` | I16 [32, words a row, rows / 32] | 4 bits; k and v of layers 6-17: 5 bits |
| `blk.N.attn_*.nf_scale` | F16 [32, groups, rows / 32] | |
| `blk.N.attn_{q,output}.lr_a`, `.lr_b` | F16 [32, rows], [columns, 32] | layers 6-17: a correction A B added to W, outside the rotation |
| `{token_embd,output}.row` | I32 [200058] | token -> its row: first the 4-bit rows, then the 3-bit, the trellis and the plain ones |
| `{token_embd,output}.q4_data`, `.q4_scale`, `.q3_data`, `.q3_scale` | as `nf` | |
| `{token_embd,output}.tc_data`, `.tc_scale` | I16 [words], F16 [rows] | the last block of 32 rows filled up with zeros |
| `{token_embd,output}.raw` | BF16 [2304, 58] | the special tokens, not rotated |
| the other tensors | F32, or Q8_0 | an Inkling 2 GGUF's names and shapes. Fermion's 8-bit form has a scale per 64 values: Q8_0 with every scale twice, exact |

A tile takes 9 x rate words, the first bit on top of the first word: 16 steps take `rate` whole words, so a kernel's
shifts are the same constants all along a tile, at any rate.

**The draft head's file** (`neutrino2_draft`): three layers of 4-bit matrices as `nf` tensors, not rotated
(`blk.N.attn_{q,k,v,output,k_ctx,v_ctx}`, `ffn_{gate,up,down}`), the norms as F32, `ctx_mix` (F32 [2304, 4, 4]: the weights of the
model's four states in each layer's context and in the first step's state), `step_bias`, `output_norm`, and the keys
`neutrino2_draft.windows` (1024, 8192, 1024), `.taps` (17, 29, 41: a state is taken after that visit, counted from 0, the ends of the
loop's passes; 48: the output norm's result).

`src/neutrino.h` has the decoder (`Reader`: any row of any matrix, as f32), the reference for the kernels.

## What was checked

- `tests/test_neutrino.cpp` without a file: the decoder against the definitions above written out bit by bit, the
  levels against published tables, the rotation against its dense matrix.
- The same test with the converted file and a GGUF of the original (Q4_0): every kind of tensor in every layer,
  every expert (17 rows of each). Cosine with the original:

  | | |
  |---|---|
  | norms, convolutions, queries, clips, router bias | 1.0000 |
  | router, loop controllers | 0.999 - 1.000 |
  | attention | 0.987 - 0.998 |
  | experts, rate 4 / 5 / 6 / 7 / 8 (the median row, the worst expert) | 0.74 / 0.81 / 0.86 / 0.90 / 0.90 |
  | embedding: 4-bit / 3-bit / trellis rows | 0.992 / 0.980 / 0.946 |
  | head: 4-bit / 3-bit / trellis rows | 0.994 / 0.979 / 0.901 |

  A wrong order, sign, rotation or name gives about 0.
- `test_neutrino --unpacked`: the unpacked file against the converted one, 0.6 % error at most.
- The unpacked file whole, on the f32 CPU reference (`tools/ref_forward.cpp`), beside Inkling 2 Mini Q4_0:

  | | Neutrino-2 | Inkling Q4_0 |
  |---|---|---|
  | "What is the capital of France? Answer with one word.", thinking off: "Paris" | 82.7 % | 93.8 % |
  | 123 tokens of C++ code after 125 of English and code, negative log-likelihood a token | 0.239 | 0.227 |

  One short text: it shows that the conversion is right, not how good the model is.

## In the engine

The network is Inkling 2's (`zero/engine_inkling.h`). What Neutrino-2 stores differently, and the kernels made for its speed, are in
files of their own: `zero/engine_neutrino.h`, `zero/engine_ntdraft.h` (the draft head), `zero/kernels/neutrino.cl` (every GPU),
`neutrino_x.cl` (the trellis decoder for Xe2) and `neutrino_a.cl` (attention and small products on the matrix units).

**Everything stays compressed on the GPU,** experts included: no expert file, no expert cache, no matrix decoded at load
beyond the fallback's.

- **Experts, one token to eight** (`nt_mv`): decoded inside the product. A table of 32,768 entries in local memory takes in
  the codebook, the turn, three signs and the scramble's last step, so a trellis step is one lookup and one DP4a. The inner loop
  is inline vISA: the compiler widens 16-bit shifts to 32. For several rows the products run on the matrix units.
- **Experts of a prompt chunk** (`nt_mm`): one decode for up to 64 tokens of an expert, an item 32 output rows, products on the matrix units, a tile's inputs side by
  side in memory (`nt_gathert`). A block of 32 gate / up rows is 16 gate rows and the 16 up rows of the same outputs (`nt_pair_rows`, at load), so the kernel gives the
  activation itself. Its registers are placed by hand (inline vISA): what the compiler made of plain code spilled or loaded everything twice.
- **A chunk's attention products** (`nt_gemm`): inputs and matrices stay turned, so int8 with one scale a row is enough and a product is one integer sum
  (`nt_pgemm`; the controllers' small ones in `gemm_xw.cl`, the Qwen models' H8 kernel). The mixes, convolutions and controllers of a chunk have kernels of their own
  (`nt_mixn`, `nt_convn`, `nt_q1`), and all states between the products are halves (`-DHST`).
- **A chunk's attention** (`nt_attnp`): 8 rows of a head over two steps of 64 keys at a time. Scores as halves against the row's largest so far, the weights as bytes of the steps'
  largest, their sum taken before they are rounded. The keys' low 2 bits meet a quarter of the query, so a score is one chain of products.
- **Attention's matrices and the head** (`nf_mv`): the 4- and 5-bit codes read directly. A code becomes its level by an odd
  polynomial, z (c0 + c1 z² + c2 z⁴), fitted at load; a table would be held back by local memory's lookup rate. q, k, v, gate and
  rel are one launch.
- **Between them** one fused launch each: `nt_front` (depth mix, controllers, norm, router, choice of experts, rotation),
  `nt_rows` (K / V convolutions, norms, cache), `nt_oin` (attention merged, gated, rotated), `nt_outr` (the experts' sum, convolution, residual).
  `nt_front` runs on one Xe-core; an idle one brings its matrices into the big cache meanwhile. These kernels run straight through once, so they are
  written without `&&`, `||` and `?:` on uniform values: the compiler makes jumps of them, tens of clocks each.
- **K and V as int8** (`nt_kv8`, `nt_attn`), a scale for each head and position, the attention on the matrix units, with a form for
  one row and one for a chunk's. For contexts of 64K tokens and more the global visits' keys have 6 bits and their values 4 (`nt_kv4`): signs
  flipped by a hash, a 128-point Hadamard transform, even levels, after Fermion's own KV compression but without its statistics for each
  block of tokens. The codes lie as the matrix units multiply them (`dpas.u4`, `dpas.u2` in inline vISA), so nothing is unpacked. A key's scale is
  the one that keeps its product with itself: with the least-error one, numbers copied from far back came out wrong now and then. The other
  visits have a window of 1,024 tokens and stay int8.
- **The draft head** guesses up to 6 tokens and stops when the product of its guesses' probabilities falls under 0.4; one pass of the model
  checks them. The checked text is the plain text, token for token. It drafts for sampled requests too. Its best token is found in two stages: a third of
  the columns for every row, all of them for the 64 best blocks.
- **Guesses from the text itself:** after a repetition of 16 tokens or more the next guesses are what followed the first time. The server also compares
  the text, through JSON escapes (`tools/text_copy.h`), so a tool call that quotes a file is guessed from the file as it was read.
- **Embedding:** a token's row is decoded on the CPU when it is read.
- **Several GPUs** are refused.

A machine without Xe2's matrix units runs the older forms of these kernels (`ARC_NT_X=0` shows them): right, but slower.

### Speed

The Arc 140V, Balanced mode, plugged in. The night's build against the evening's, each started in its own checkout, in turns (A B B A), tok/s:

| | Start of 2026-12-25 | After the night | **Evening** | Inkling 2 Mini Q4_0 |
|---|---|---|---|---|
| generation after 512 tokens | 23.4 | 45.6 | **47.0** | 20.9 |
| after 4,096 | - | 43.1 | **45.0** | - |
| after 83,000, a limit of 131,072 | - | 29.0 | **32.5** | - |
| prompt of 200 tokens | - | 651 | **839** | - |
| of 512 | 230 | 871 | **1,123** | 134 |
| of 4,096 | ~310 - 325 | 961 | **1,286** | - |
| 300 / 1,024 new tokens after 83,000 | - | 515 / 627 | **663 / 776** | - |

After that evening's work on prompts, against the build of the column before, both with 131,072 tokens of context, the laptop warm (A B B A):

| | Before | **After** |
|---|---|---|
| prompt of 300 tokens | 841 | **1,129** |
| of 1,024 | 1,074 | **1,563** |
| of 4,096 | 1,141 | **1,683** (cool, a small context: ~1,930) |
| 1,024 / 4,096 new tokens after 80,000 | 730 / 790 | **1,021 / 1,113** |
| generation after 300 - 4,096 / after 80,000 | 41.3 - 42.5 / 31.7 | 41.0 - 42.6 / 31.5 |

With the draft head, greedy, 160 tokens (measured before the prompt work, which does not touch it): C++ code 69 -> **74**, JSON 75 -> **79**, prose 48 -> **54**, editing a file 73 -> **102**;
right after a restart, the laptop cool, 97 for JSON and 124 for the edit. In a real conversation 78,000 tokens deep at temperature 1: 34 - 37 tok/s. In the server an agent's edits at temperature 1: 76 - 101.

### Memory

The server with the draft head, chunks of 4,096 and 131,072 tokens of context: ~9.5 GiB = weights ~5.7, buffers ~2.05, context 1.74. Of the
context the global visits' caches are 1.4 GB; they would be 2.2 all int8, 1.1 all 4-bit, 4.3 as f16.

### Accuracy

Mean KL against `tools/ref_forward` on the unpacked file (f32 on the CPU); the limit in fast mode is ~0.05:

| K / V | 248 tokens, prompt path | 248 tokens, token by token | positions 2,700 - 3,119 |
|---|---|---|---|
| int8 (contexts under 64K) | 0.0017 | 0.0013 | 0.0045 |
| the global visits' keys 6-bit, values 4-bit (64K and more) | - | 0.0023 | 0.0088 |
| their keys 4-bit too (`ARC_NT_KV=4`), the night's kernels | 0.0034 | 0.0030 | 0.0142 |
| f16 (`ARC_NT_KV=16`), as first written | 0.0011 | 0.0016 | 0.0040 |

(The last column hangs on single positions: one of int8's 420 has a KL of 0.72.)

**Deep in a context** there is no f32 reference (it would take weeks), so f16 caches are it, and a test of recall: facts ("The storage
code of the cedar tower is 657514.") strewn through this repository's documents and code, ordinary text after them, then every
fact asked for in another order. A fact counts when all its digits are the most likely ones.

| | 22,766 tokens: facts, KL of the ordinary text against f16 | 81,841 tokens: the same | that and two more texts of ~83,000: facts |
|---|---|---|---|
| f16 | 28 of 28 | 90 of 92 | - |
| int8 | 28 of 28, 0.0036 | 89 of 92, 0.0037 | 226 of 232 |
| values 4-bit, keys int8 (`ARC_NT_KV=84`) | 28 of 28, 0.0049 | 90 of 92, 0.0045 | (225 of 232, before the new scales) |
| **values 4-bit, keys 6-bit, the default from 64K on** | 28 of 28, 0.0050 | **89 - 90 of 92, 0.0049 - 0.0053** | - |
| both 4-bit | 28 of 28, 0.0099 | 91 of 92, 0.0094 | (227 of 232, before the new scales) |

So none of the forms forgets: the few misses are mostly the same facts in every form, f16 included, and the KL does not grow with the
depth. The ordinary text tells the forms apart. f16 needs small chunks at depth (`--chunk 128`): its attention is Inkling's and
slow there (81,841 tokens: 24 minutes).

`ARC_NT_CHECK=N` (or `N@P`: from position P) checks N layer visits' expert outputs against the CPU decoder and prints each one's error:
1.0 - 1.1 % on average. That is what int8 activations cost.

### What bounds it

- **The experts of one token: local memory.** It answers ~8 random lookups a clock and Xe-core, whatever the table's size: a token's 764
  million lookups take 6.5 ms at least, the kernels ~8.4. The texture unit as a second source of lookups gave nothing: arithmetic is
  the next limit right behind.
- **The attention's matrices: memory** (90 of ~106 GB/s).
- **Deep contexts: reading K and V,** ~12 ms a token at 80,000 tokens (~1.05 GB at ~85 GB/s). A pass over several drafts reads them
  once, so drafting helps more there. For a prompt chunk it is arithmetic: a third of the time at 76,000 tokens.
- **A check of several tokens: the experts.** Neighbouring tokens share some: 2 tokens use 13.0 different ones a layer visit, 4 use 20.2,
  8 use 30.5 (Inkling 2 Mini Q4_0's routing, 200 generated tokens of C++), against 8 for one.

### Switches

Defaults are the fast form. All are read when a pass runs, except `ARC_NT_KV` (at load).

| Switch | Default | |
|---|---|---|
| `ARC_NT_KV` | 0 | K / V cache: 16 f16, 8 int8, and for the global visits 84 values in 4 bits, 64 keys in 6 too, 4 both in 4; 0: 8, and 64 from 65,536 tokens of context on |
| `ARC_NT_XW` | 1 | 0 (at load): a chunk's attention products from Q8_0 rows by the shared layer |
| `ARC_NT_MIXN`, `ARC_NT_CONVN`, `ARC_NT_CTL` | 1 | 0: a chunk's mixes, convolutions, controllers as before 2026-12-25 |
| `ARC_NT_HST`, `ARC_NT_HQ` | 1 | 0: a chunk's states, or its queries, gates and attention outputs, as floats |
| `ARC_NT_PG` | 1 | 0: a chunk's attention products by `gemm_xw.cl` |
| `ARC_NT_ATTNP` | 1 | 0: a chunk's attention by `nt_attn`, as passes of a few tokens |
| `ARC_NT_CKW` | 192 | keys a piece of the windowed visits' attention, one token to eight |
| `ARC_NT_FRH` | 1 | work-groups on idle cores that fetch the front step's matrices, one token; 0: none |
| `ARC_NT_NRW` | 1 | 0: the attention always computes 8 rows, for one token too (the same results) |
| `ARC_NT_X` | 1 | the Xe2 decoder and all that builds on it; 0: the forms for every GPU |
| `ARC_NT_ONE`, `ARC_NT_HEAD`, `ARC_NT_FRONT`, `ARC_NT_ROWS`, `ARC_NT_OIN` | 1 | 0: back to the form before: the attention's matrices, the head, the three fused launches |
| `ARC_NT_MM`, `ARC_NT_SMALL` | 1 | 0: so in a prompt: the experts on the matrix units, the router and controllers there |
| `ARC_NT_SPEC`, `ARC_NT_DFAST` | 1 | 0: so for drafts: checking them with the one-token kernels, drafting on kernels of its own |
| `ARC_NT_POLY` | 3 | terms of the levels' polynomial; 0: tables |
| `ARC_NT_NG` | 8 | groups of 8 tokens a decode in `nt_mm` |
| `ARC_NT_KS`, `ARC_NT_SGS`, `ARC_NT_KSO`, `ARC_NT_SGO` | 9, 9, 6, 12 | how the attention's matrices are divided over threads |
| `ARC_NT_DCONF` | 40 | a draft ends when its guesses' joint probability is under this many percent |
| `ARC_NT_DROWS` | 1 | 0: guesses from the 4-bit rows only |
| `ARC_NT_DPICK`, `ARC_NT_DBLK` | 6, 64 | the draft head's best token: column groups of 18 in the first stage (0: one stage), blocks of rows in the second |
| `ARC_NT_COPY` | 16 | guesses from the text after a repetition of at least this many tokens; 0: none |
| `ARC_TEXT_COPY` | 1 | the server's guesses from text seen before, through JSON escapes; 0: none |
| `ARC_NT_DROP` | 0 | leaves out experts with less than this many thousandths of a token's weight (60: ~4 % faster, KL 0.0016 -> 0.0042): an accuracy cost, so off |
| `ARC_DSP_DRAFTS` | 6 | the most guesses a step |
| `ARC_DSP_SAMPLED` | 1 here | 0: no drafts for sampled requests |
| `ARC_NT_CHECK`, `ARC_NT_TS`, `ARC_NT_OPT`, `ARC_NT_FR` | - | for measuring: the experts' check, the front kernel's timestamps, build options for the kernels, the router's form (2: int8) |

### The bench

`bench/neutrino_bench.cpp` times a token's expert products (48 layer passes of 8 experts, a gate / up and a down launch each) with the
converted file's own weights, every form first checked against `src/neutrino.h`: 9.7 - 10.5 ms for the first DP4a form (kept for the
other GPUs), 8.45 for the Xe2 one; Inkling 2 Mini Q4_0's experts take 21.5 in the engine.
