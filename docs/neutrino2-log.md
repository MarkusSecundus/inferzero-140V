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
