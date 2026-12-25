# Neutrino-2: the weights and their GGUF

Neutrino-2 is Fermion Research's compressed version of Inkling 2 Mini
([FermionResearch/Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)): the same network, tokenizer and
hyperparameters, 4.8 GB instead of 14 GB (Q4_0). This page describes its files, the GGUF that
`tools/convert_neutrino.cpp` makes of them, and what was checked.

**Status (2026-12-25): the converter works; the engine has no kernels for the compressed form yet**, so runz and
serverz cannot run the converted file. The unpacked form (`--unpack`) is an ordinary Inkling 2 GGUF.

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

About 10 seconds, 4.8 GB. A file converted before 2026-12-25's layout 2 is refused with a message: convert it again. The
converter stops with a message, and leaves no output, when

- the source is cut off or damaged (its size, and Fermion's SHA-256 of every entry);
- the source has an entry the converter does not know, or a parameter other than the ones below;
- a rotation is not one (signs other than ±1, a matrix that is not orthogonal);
- the written file, read back and put into the source's order, differs from the source in any code or scale.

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
| `neutrino.layout` | 2; raised when the tensors' layout changes (1 had 32-bit trellis words, 16 rows interleaved). A reader refuses any other number |
| `neutrino.token_embd.tc_rate`, `neutrino.output.tc_rate` | bits a step of the vocabulary's trellis rows (7, 8) |
| `neutrino.source_manifest_sha256` | the release it was made from |

Dimensions below are in GGUF order, the fastest first. **The words of consecutive rows are interleaved:** word `w` of
row `r` is at `(r / n * words_per_row + w) * n + r % n`, so that one sub-group block read gives every lane its row's
word. The trellis has 16-bit words (I16) and n = 32; the levels 32-bit words (I32) and n = 16, their f16 scales per
group interleaved the same way.

| Tensor | Type, dimensions | |
|---|---|---|
| `neutrino.expert_codebook`, `neutrino.vocab_codebook` | I8 [4, 1024] | |
| `neutrino.levels_3`, `_4`, `_5` | F32 [8], [16], [32] | ascending |
| `P.rot_sign`, `P.rot_q` | F32 [columns], [nq, nq] | P: `blk.N.attn_in`, `blk.N.attn_out`, `blk.N.ffn_gate_up_exps`, `blk.N.ffn_down_exps`, `token_embd`, `output` |
| `blk.N.ffn_{gate_up,down}_exps.tc_index` | I32 [2, 128] | per expert: its first 16-bit word in `tc_data`, its rate |
| `blk.N.ffn_{gate_up,down}_exps.tc_scale` | F16 [2304, 128] | per output row |
| `blk.N.ffn_{gate_up,down}_exps.tc_data` | I16 [words] | the experts in order; a row is 4 tiles (gate / up) or 2 (down) |
| `blk.N.attn_{q,k,v,gate,rel,output}.nf_data` | I32 [16, words a row, rows / 16] | 4 bits; k and v of layers 6-17: 5 bits |
| `blk.N.attn_*.nf_scale` | F16 [16, groups, rows / 16] | |
| `blk.N.attn_{q,output}.lr_a`, `.lr_b` | F16 [32, rows], [columns, 32] | layers 6-17: a correction A B added to W, outside the rotation |
| `{token_embd,output}.row` | I32 [200058] | token -> its row: first the 4-bit rows, then the 3-bit, the trellis and the plain ones |
| `{token_embd,output}.q4_data`, `.q4_scale`, `.q3_data`, `.q3_scale` | as `nf` | |
| `{token_embd,output}.tc_data`, `.tc_scale` | I16 [words], F16 [rows] | the last block of 32 rows filled up with zeros |
| `{token_embd,output}.raw` | BF16 [2304, 58] | the special tokens, not rotated |
| the other tensors | F32, or Q8_0 | an Inkling 2 GGUF's names and shapes. Fermion's 8-bit form has a scale per 64 values: Q8_0 with every scale twice, exact |

A tile takes 9 x rate words, the first bit on top of the first word: 16 steps take `rate` whole words, so a kernel's
shifts are the same constants all along a tile, at any rate.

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

## In the engine (2026-12-25)

The converted file runs in `runz` as any model does. The network is Inkling 2's (`zero/engine_inkling.h`); what is
stored differently is in `zero/engine_neutrino.h` and `zero/kernels/neutrino.cl`:

- **Experts:** all of them on the GPU as the file has them, no expert file and no expert cache. A layer's experts take
  five launches after the routing: `nt_rot` (the input turned by the rotation, int8 with one scale a row), `nt_mv` (gate
  and up), `nt_act` (the activation, turned and quantized), `nt_mv` (down), `nt_out1` (one token: the weighted sum, the
  convolution, the residual) or `nt_sum`. The products pass on as integer sums, added with atomics: the same whatever
  the order of the work.
- **Attention and head, for now:** decoded to Q8_0 at load (3.4 s), so Inkling's kernels run them. Twice the bytes of
  their stored form; reading that form directly is a later step.
- **Embedding:** a token's row is decoded on the CPU when it is read.
- **Not yet:** the prompt kernel that decodes an expert once for a whole chunk (now once for every 8 of its tokens), the
  draft head, the server's chat template for this model. Several GPUs are refused.

Accuracy, against `tools/ref_forward` on the unpacked file (f32 on the CPU), 248 tokens of English and C++:

| | Mean KL | Largest | Same top token, near-ties left out |
|---|---|---|---|
| prompt path | 0.0011 | 0.027 | 240 of 240 |
| token by token | 0.0012 | 0.013 | 240 of 240 |

`ARC_NT_CHECK=N` (or `N@P`: from position P) checks N layer visits' expert outputs against the CPU decoder and prints
each one's error: 1.0 - 1.1 % on average, 1.5 % at most, at position 0 as at 2,990. That is what int8 activations cost.

Speed on the Arc 140V, Balanced mode, plugged in, `--bench-pp 512 --n 128 --ctx 4096 --chunk 512`:

| | Prompt, tok/s | Generation, tok/s | GPU memory |
|---|---|---|---|
| Neutrino-2 | 253 | 23.7 | 5.7 GiB |
| Inkling 2 Mini Q4_0 | 134 | 20.9 | 15.7 GiB |

A generated token's profiled 46.0 ms: experts 10.3 and the kernels around them 2, attention matrices 15.6, the head 4.7,
the attention itself 3.3, the small kernels the rest.

## On the GPU: measured before the engine's kernels (2026-12-25)

`bench/neutrino_bench.cpp` times a token's expert products (48 layer passes of 8 experts, a gate / up and a down launch
each) with the converted file's own weights, random activations and random experts, every form first checked against
`src/neutrino.h`. The Arc 140V, Balanced mode, plugged in:

| | ms a token |
|---|---|
| **the trellis decoder, 32 rows a sub-group, DP4a** | **9.7 - 10.5** |
| the same with 16 rows a sub-group: DP4a / the matrix units | 12.7 / 12.0 - 12.5 |
| Inkling 2 Mini Q4_0's experts in the engine (`moe_gateup` + `moe_down`, profiled) | 21.5 |
| four tokens a pass, 32 different experts / the same 8 for all | 32 / 13 |

- **How it is fast:** the stream as 16-bit words, 32 rows side by side: 16 steps take a whole number of words at any
  rate, so one kernel has constant shifts for all five, and the scramble's 16-bit integers run 32 to an instruction.
  The codebook sits in local memory with its four turns (16 KB). The full state table of Gyro's kernels would take
  256 KB here, and a work-group has 128.
- **The file's layout** follows from it: 16-bit words of 32 rows, layout 2.
- **What bounds it:** mostly arithmetic. Without the lookups 9.0 ms, with every weight in the cache 9.8. A launch costs
  ~25 µs beyond its items (32 expert tiles take 3.1 times as long as 8).
- **The matrix units don't help one token or four:** the decoding is the work, not the products.
- **Neighbouring tokens share experts** (Inkling Q4_0's routing on C++ code, 200 generated tokens): 2 tokens use 13.0
  experts a pass, 4 use 20.2, 8 use 30.5. So a verification pass of 4 costs ~2.5 times one token's experts.

The engine around them, Inkling 2 Mini Q4_0 on the same laptop (every expert in GPU memory, 15.65 GiB):

- **Generation, 20.9 tok/s, 47.8 ms a token.** Of the profiled GPU time (52.2 ms): experts 21.5, attention matrices
  11.3, the head 4.6, the attention itself 3.9, and 10.8 in the small kernels (controllers, depth mixes, norms,
  convolutions, router). Neutrino-2 changes the experts and the head; the rest stays unless it is made faster.
- **Prompt, 512 tokens, 130 tok/s.** The experts take 78 % of it, at 8 - 9 % of the matrix units' peak: the prompt
  kernel is where the most is to be gained.
