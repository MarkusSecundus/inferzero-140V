# How inferzero runs Qwen4: a textbook

For programmers who know CPUs, SIMD and caches well, compute shaders a little, and language models not at all. It explains one model (Qwen4 35B-A3B), one GPU (the Intel Arc 140V in a laptop) and one engine (inferzero), and
sets a straightforward implementation beside the tuned one.

| | |
|---|---|
| Read in order | chapters 1 - 4, then 11. After that any chapter stands alone |
| In a hurry | 1, 3, 4, 11, 12, 13 |
| Numbers | measured on the laptop of chapter 2 on 2026-12-26 and 27, unless marked as computed or estimated |
| Not covered | training, other models, other GPUs, several GPUs |

**The whole book in five sentences.** A language model is a long, fixed list of matrix products with a little state between two calls. Generating text calls it once a token, and each call must read ~2.3 GB of constants, so memory
bandwidth sets the speed. Reading a prompt calls it for 4,096 tokens at once, so the same constants serve 4,096 times, and arithmetic and the traffic of intermediate results set the speed. The tuned engine therefore has two pipelines: one that reads as few bytes as possible and
never lets the bus idle, and one that keeps the matrix units fed. Nearly every trick in it is one the reader knows from CPUs: smaller formats, better layout, cache blocking, batching, fewer synchronizations.

## Contents

**Part I. Foundations**

- [1. What a language model computes](#1-what-a-language-model-computes)
- [2. The machine](#2-the-machine)
- [3. Numbers: quantization and the two speed limits](#3-numbers-quantization-and-the-two-speed-limits)

**Part II. The model**

- [4. Qwen4 on one page](#4-qwen4-on-one-page)
- [5. Four residual streams and their mixers](#5-four-residual-streams-and-their-mixers)
- [6. Attention](#6-attention)
- [7. Gated DeltaNet](#7-gated-deltanet)
- [8. Mixture of experts](#8-mixture-of-experts)
- [9. The edges: n-gram table, output head, draft block, vision](#9-the-edges-n-gram-table-output-head-draft-block-vision)

**Part III. The engine**

- [10. Anatomy of inferzero](#10-anatomy-of-inferzero)
- [11. The straightforward pipeline](#11-the-straightforward-pipeline)
- [12. Generating a token, optimized](#12-generating-a-token-optimized)
- [13. Reading a prompt, optimized](#13-reading-a-prompt-optimized)
- [14. Memory and data layout](#14-memory-and-data-layout)
- [15. Drafting: several tokens a pass](#15-drafting-several-tokens-a-pass)

**Part IV. The craft**

- [16. Measuring, proving, failing](#16-measuring-proving-failing)

**Appendices**

- [Appendix A. Glossary](#appendix-a-glossary)
- [Appendix B. Where to look in the code](#appendix-b-where-to-look-in-the-code)

---

# Part I. Foundations

## 1. What a language model computes

*After this chapter you can explain what the engine's main loop does, which data it changes, and why reading a prompt
and writing an answer are two different workloads.*

### One step

A language model is a function: text in, one score for every possible next piece of text out. One step:

1. The tokenizer (CPU, a table lookup) cuts the text into **tokens**: common words, parts of rare ones, punctuation. A
   token is an integer; Qwen4's vocabulary has 248,320.
2. Each token selects one line of a table, the embedding: 2,048 numbers. This vector is the token's **row**; the values
   that flow through the model are its **activations**.
3. 40 **layers** run in order. Each computes something from the row and adds it: `x += f(x)`. (Qwen4 does so twice a
   layer and keeps four such vectors: chapters 4 and 5.)
4. The output head, a matrix of 248,320 x 2,048, turns the row into one score for each token of the vocabulary: the
   **logits**.
5. **Softmax** turns logits into probabilities: `p[i] = exp(l[i]) / sum(exp(l[j]))`. Logits 4, 3, 1 become 70.5 %,
   25.9 %, 3.5 %.
6. One token is picked: the most probable, or a random draw by these probabilities.

The picked token is appended to the text and the step runs again: a frame loop whose output is the next frame's input.

```
 prompt --> tokenizer --> tokens
                            |
                            v
              +--> embedding: token -> 2,048 numbers
              |             |
              |             v
              |    layer 0:   x += f0(x)    <-->  state 0
              |    layer 1:   x += f1(x)    <-->  state 1
              |      ...                            ...
              |    layer 39:  x += f39(x)   <-->  state 39
              |             |
              |             v
              |    output head: 2,048 numbers -> 248,320 logits
              |             |
              |             v
              +---- softmax, pick one token ----> text on the screen
```

The whole program:

```c
load(weights);  state = 0;
for (chunk in split(tokenize(prompt), 4096))     // prefill
  x = run_layers(embed(chunk), state);           // x: [rows of the chunk][2048]
t = pick(softmax(head * last_row(x)));           // [248320 x 2048] * [2048]
while (t != END) {                               // decode
  print(t);
  x = run_layers(embed(t), state);               // x: [1][2048]
  t = pick(softmax(head * x));
}
```

### Constants, state, temporaries

| Data | Like | Lifetime |
|---|---|---|
| **Weights**: ~35 billion numbers; one token uses 3.3 billion | static buffers | never change |
| **State**: what the layers remember of earlier tokens | a temporal filter's history | one set a conversation |
| Activations | transient render targets | one pass |

The weights come from training, which this book leaves out. The state has two kinds: the **KV cache**, which grows with
every token (chapter 6), and the DeltaNet states of fixed size (chapter 7). State only saves work: without it, every
step would run the whole text again and get the same result.

### Where the time goes

Nearly every `f(x)` is built from matrix-vector **products**: an output is one row of weights times the input, summed.

```c
for (r = 0; r < R; r++)          // the head: R = 248,320 outputs
  for (c = 0; c < C; c++)        //           C = 2,048 inputs
    y[r] += W[r][c] * x[c];      // 509 M multiply-adds, each weight used once
```

A token needs 3.3 billion multiply-adds (computed), one for each weight it uses. Products take about nine tenths of a
decoded token's GPU time (measured). A product with one vector is a **GEMV**, with many a **GEMM**.

### Prefill and decode

**Prefill** reads the prompt; **decode** generates tokens one at a time. Both compute the same function, on a different
number of rows:

| | Prefill | Decode |
|---|---|---|
| Rows a pass | a **chunk** of up to 4,096 | 1 |
| Why | all tokens are known | each input is the output before it |
| Uses of a weight once read | up to 4,096 | 1 |
| Speed on the laptop (measured) | 2,548 tokens/s | 35.9 tokens/s, without drafts |

Prefill is an instanced draw: the constants are fetched once and serve 4,096 instances. But the instances are not
independent. A row sees the state left by the rows before it; chapters 6 and 7 show how they still run in parallel.

The factor of 71 between the speeds comes from the third line. At one row the time goes into reading weights, at 4,096
rows into multiplying. So the engine has two sets of kernels: GEMVs built to read memory at full speed (chapter 12),
and GEMMs built to keep the matrix units supplied from registers and caches (chapter 13).

### Remember

- A step turns the last token into 248,320 scores; the picked one is the next input.
- Layers add to a vector of 2,048 numbers; they do not replace it.
- Weights are constants, state is the memory between tokens, all else is temporary.
- Prefill and decode are one function at 4,096 rows and at 1, with separate kernels.

### Check yourself

1. The GPU has room for thousands of rows. Why does decode not run the next four tokens together?
2. The engine loses its state after 4,096 tokens but still has the text. What does the next token cost?

<details><summary>Answers</summary>

1. The second token's input is the first one's output, which does not exist yet. The way out is to guess tokens and
   check the guesses in one pass (chapter 15).
2. The text must be read again: 4,096 / 2,548 = 1.6 s instead of 28 ms. The answer stays the same, up to rounding.

</details>

## 2. The machine

*After this chapter you can explain what the GPU is built of, what a launch and a memory read cost, and what a matrix
unit does.*

### The chip

The Arc 140V is a GPU on the same chip as the CPU.

```
Arc 140V, up to 1.95 GHz                               the nearest thing in a CPU
+-- Xe core (x 8) ------------------------------+      core
|  +-- vector engine (x 8) ------------------+  |      execution ports
|  |  hardware thread (x 8)                  |  |      SMT thread
|  |    128 registers of 64 bytes            |  |      32 AVX-512 registers
|  |  ALU, 16 x 32-bit lanes                 |  |      vector unit
|  |  matrix unit (XMX)                      |  |      AMX, roughly
|  +-----------------------------------------+  |
|  192 KB: L1 and local memory (128 KB at most) |      L1
+-----------------------------------------------+
   L2, 8 MB, for all 8 cores                           L3
   memory-side cache, 8 MB, for the whole chip
   LPDDR5X: 136.5 GB/s on paper, 101 - 104 measured    the same memory
```

In all: 64 engines, 512 threads, 1,024 lanes, 4 MB of registers (computed).

A hardware thread executes its instructions in order: nothing is reordered or renamed. A load is asynchronous: the
thread runs on until an instruction needs the loaded register. Then the engine switches to another of its 8 threads.
A CPU hides memory latency behind out-of-order execution and big caches; this GPU hides it behind other threads.

**Worked example.** A DRAM read takes over 400 ns. To keep 101 GB/s flowing, 101 GB/s x 400 ns = 40 KB must be on
the way at every moment. If each of 512 threads waits for one 64-byte read, only 32 KB are. With 512-byte
reads, 80 of them suffice.

### Words

Kernels here are written in OpenCL C and run through Level Zero, Intel's counterpart of D3D12.

| HLSL / D3D12 | Here | Note |
|---|---|---|
| compute shader, PSO | **kernel** | compiled at first use, cached on disk |
| `Dispatch` | **launch** | sized in work-items, not groups |
| thread | **work-item** | one lane |
| wave | **sub-group** | 16 work-items; one hardware **thread** runs one |
| `numthreads` group | **work-group** | stays on one core |
| `groupshared` | **local memory** (SLM) | |
| `GroupMemoryBarrierWithGroupSync` | `barrier(CLK_LOCAL_MEM_FENCE)` | |
| `WaveReadLaneAt` | `sub_group_broadcast` | |
| UAV | `__global` pointer | a raw 64-bit address |
| `#define` permutation | `-D` build option | |

A **barrier** makes a work-group's threads wait for each other. The usual pattern, from
[dense_tm.cl](../zero/kernels/dense_tm.cl): 32 threads each convert a part of the input vector into local memory, wait
at a barrier, then each multiplies its own rows of weights with the whole vector.

### Reading memory

```c
uint  a = p[index];                          // gather: 16 lanes, 16 addresses
uint8 b = intel_sub_group_block_read8(p);    // block read: 1 address, 8 registers = 512 bytes
```

The first is `_mm256_i32gather_epi32`, the second a plain aligned load, eight registers at once. The price of a read is
the number of cache lines it touches. One message over 16 rows of weights that lay 1,088 bytes apart (16 lines) ran at
20 GB/s; with the rows stored side by side, one 512-byte block, at 90 - 109 GB/s (measured; chapter 14).

### Registers

A kernel is compiled for 128 registers a thread, or for 256 with 4 threads an engine instead of 8. If live values
do not fit, the compiler **spills**: it parks registers in memory. On a CPU that is a hit in L1; here it is a memory
message, in every thread. An attention kernel that spilled 4 KB a thread took 3.6 ms a layer instead of 1.9 (measured on
an older Arc without matrix units). So 256 registers pay where a kernel would spill; elsewhere more threads hide latency
better. Alternating between the two modes adds 1.3 - 3.2 us a launch.

### What a launch costs

All launches go into one in-order **command list**, which submits each at once. The effect is a UAV barrier between
every two dispatches: a launch starts when the last thread of the one before has ended.

- **Fixed cost:** ~1.1 us for an empty launch. A token's 523 launches: ~0.6 ms of 27.8 (computed).
- **Tail:** while the slowest thread finishes, the others idle.
- **CPU side:** 2.8 us a launch, while the GPU works on earlier ones: free as long as the CPU stays ahead.
- **Read-back:** if the CPU needs a result, it waits until the list is empty, wakes, decides and submits. The GPU
  idles for tens to hundreds of us. Renderers avoid the same thing by reading back a frame late. Decode needs one a
  token: the next pass depends on the token chosen.

### The matrix unit

AVX-VNNI's `vpdpbusd` adds 4 int8 products into each of 8 lanes: 32 products. A GPU lane has the same as **DP4a**
(HLSL `dot4add_i8packed`). The matrix unit's instruction, `dpas`, chains 8 such steps, over 16 lanes, for 8 rows:

```
                              W: weights, 32 inputs x 16 outputs
                              int8, 8 registers = one block read
                              +------------------+
                              |     W[k][n]      |
                              +------------------+
A: activations, 8 rows x 32   C: sums, 8 rows x 16 outputs
int8, 4 registers             int32, 8 registers
+------------------+          +------------------+
|     A[r][k]      |  ----->  |     C[r][n]      |    C[r][n] += sum over k of A[r][k] * W[k][n]
+------------------+          +------------------+
```

That is 8 x 16 x 32 = 4,096 multiply-adds in one instruction, which keeps the unit busy for 16 clocks.

| Arithmetic | Multiply-adds/s, whole GPU | |
|---|---|---|
| f32 | 2 T | computed |
| DP4a, int8 | 7.5 T | measured |
| `dpas`, f16 | 15.9 T | half of int8 |
| `dpas`, int8 | 31.8 T | measured |

For scale: one AVX2 core at 5 GHz with two FMA units peaks at 2 x 8 x 5 = 80 G in f32.

The unit wants int8 or f16 operands in this fixed shape, already in registers, and knows nothing of scales. Feeding it
is the hard part (chapter 13).

### One memory for two processors

There is no PCIe upload and no VRAM: a GPU buffer is ordinary DRAM. The price is sharing: bytes the CPU reads come out
of the same 101 GB/s, and every gigabyte the GPU holds is missing from Windows' 32 GB.

As the laptop warmed, the GPU's clock fell from 1.95 to 1.55 GHz, yet a token took the same 27.6 - 28.5 ms (measured):
decode waits for memory, not for arithmetic. Chapter 3 computes why.

### Remember

- Hundreds of simple in-order threads hide latency; keep many large reads on the way.
- One block read brings 512 bytes from consecutive addresses. Scattered rows cost a cache miss each.
- 256 registers avoid spills, at half the threads.
- An empty launch costs ~1.1 us, a read-back up to hundreds.
- `dpas` int8 is 16 times f32 and 4 times DP4a.

### Check yourself

1. 256 threads each wait for one 64-byte read at a time, 400 ns each. What bandwidth can they reach at best?
2. Ten launches in a row compute almost nothing. Their code is already perfect. What can still be gained?
3. You merge two kernels to save a launch, and the result spills. What are your choices?

<details><summary>Answers</summary>

1. 256 x 64 bytes / 400 ns = 41 GB/s, less than half of the bus. Larger reads, or several per thread, fix it.
2. About 11 us and ten tails, by moving the work into neighbouring kernels.
3. 256 registers (half the threads, perhaps two mode switches), fewer live values, or two kernels again. Measure: the
   launch saved is worth ~1 us.

</details>

## 3. Numbers: quantization and the two speed limits

*After this chapter you can explain how a weight fits in 4.25 bits, why the position of a scale decides a kernel's
speed, and which hardware limit binds decode and which prefill.*

### Four formats

| Format | Sign / exponent / mantissa bits | Peak multiply-adds/s on this GPU | Used for |
|---|---|---|---|
| f32 | 1 / 8 / 23 | 2 T | states, final sums, the reference |
| f16 | 1 / 5 / 10, up to 65,504 | 15.9 T (matrix units) | scales, activations between kernels |
| bf16 | 1 / 8 / 7: the upper half of an f32 | - | a few matrices in the file |
| int8 | -128 ... 127 | 31.8 T (matrix units), 7.5 T (DP4a) | products |

### Block quantization

**Quantization** stores a number as a short integer code, times a **scale** shared with its neighbours. It is a
BC-compressed texture: blocks of fixed size, a few shared values a block, a short code an element.

The simplest type in a model file (GGUF format) is Q8_0, 32 weights a block. If a block's largest magnitude is 0.508:

```
scale = 0.508 / 127 = 0.004
0.1234 -> round(0.1234 / 0.004) = round(30.85) = 31 -> read back as 31 * 0.004 = 0.124
error: at most half a step, 0.002
size:  32 int8 + one f16 = 34 bytes / 32 weights = 8.5 bits a weight
```

Smaller types share more. A **superblock** holds 256 weights in sub-blocks; each sub-block's scale is itself a short
integer `s`, under one f16 scale `d`:

| Type | Sub-blocks | Bytes: codes + scales | Bits a weight | Weight = |
|---|---|---|---|---|
| Q8_0 (8 blocks) | 8 x 32 | 256 + 16 | 8.5 | `d * q` |
| Q6_K | 16 x 16 | 192 + 18 | 6.56 | `d * s * (q - 32)` |
| Q5_K | 8 x 32 | 160 + 16 | 5.5 | `d * s * q - m * t` |
| Q4_K | 8 x 32 | 128 + 16 | 4.5 | `d * s * q - m * t` |
| IQ4_XS | 8 x 32 | 128 + 8 | 4.25 | `d * (s - 32) * T[q]` |

Q5_K and Q4_K also store a minimum a sub-block (`t`, under a second f16, `m`). IQ4_XS instead reads its 4-bit code
through a table with finer steps around zero, where most weights lie:

```
T = -127 -104 -83 -65 -49 -35 -22 -10  1  13  25  38  53  69  89  113
```

In code: [quants.h](../src/quants.h), [iq_tables.h](../src/iq_tables.h); on the GPU
[decode.cl](../zero/kernels/decode.cl).

### Activations become int8 too

Before a product, a kernel quantizes the activations to int8: half the bytes of f16, and the GPU's fastest arithmetic.
The product is then

```
y = sum over runs ( scale_w * scale_x * sum over the run ( qw[i] * qx[i] ) )
```

A **run** is a stretch of inputs over which both scales are constant. Its inner sum is exact: 2,048 x 128 x 128 = 34 M
fits an int32. All loss comes from the roundings before it: the weights' in the file, the activations' on the fly.
(Fast prefill kernels round some weights again: chapter 13.)

### Where the scale sits

In one `dpas`, the matrix units' instruction, a lane sums 32 int8 products. For a row of 2,048 inputs:

| | One scale per 32 values | One scale a row |
|---|---|---|
| Integer runs | 64 of 32 products | 1 of 2,048 products |
| After each `dpas` | convert to float, scale, add | nothing: the next adds to the same int32 |

With a scale per 32 values, the engine's older expert kernel spent ~24 other instructions on each `dpas` and reached 7 %
of the matrix units' speed. The price of the coarser scale, with runs of 2 instead of 32:

| Inputs | 0.9 | -0.3 | 8 | 2 |
|---|---|---|---|---|
| A scale a run (0.9 / 127, 8 / 127): codes | 127 | -42 | 127 | 32 |
| read back | 0.900 | -0.298 | 8.000 | 2.016 |
| One scale (8 / 127): codes | 14 | -5 | 127 | 32 |
| read back | 0.882 | -0.315 | 8.000 | 2.016 |

Small values beside a large one lose digits.

### The yardstick: KL

**KL** (Kullback-Leibler divergence) compares the next-token probabilities `p` of a reference with the `q` of a faster
version: `sum(p * ln(p / q))`, averaged over the positions of a text; 0 means equal. One scale a row for the experts'
inputs moved it from 0.0055 to 0.0070 (measured on code); at 0.02 the project looks for a cause, 0.05 is never allowed.

- **Precise mode**, the default, stores activations as two int8, the value and its rounding error, and multiplies both.
  KL against the f32 reference: 0.013 on 480 tokens.
- **Fast mode** (`--fast`), this book's subject, uses one int8 and coarser scales. KL against precise mode:
  0.0056 - 0.0067 on code, 0.013 - 0.018 on English. The method: chapter 16.

### The two limits

A kernel needs at least its bytes divided by the memory bandwidth, and at least its multiply-adds divided by the peak
arithmetic. Here these are 101 GB/s (measured) and 31.8 T/s, which balance at **315 multiply-adds a byte**: below that
memory is the limit, above it arithmetic. Computed for the whole model, weights as in the file:

| Rows a pass | Multiply-adds | Weights read | Multiply-adds a byte | Memory time | Arithmetic time |
|---|---|---|---|---|---|
| 1 | 3.32 G | 2,650 MB | 1.25 | **26.2 ms** | 0.10 ms |
| 4 | 13.3 G | 4,288 MB | 3.1 | **42.5 ms** | 0.42 ms |
| 4,096 | 11.5 T | 19.1 GB | 600 | 0.19 s | **0.36 s** |

(4 rows: 8 different experts a row, all else read once. 4,096 rows: every expert read once, no head.)

**Decode is bound by memory**, by a factor of 250. 26.2 ms is 38 tokens/s at best; the same weights as f16 are 6,641 MB,
65.8 ms, 15 tokens/s. Quantization is first of all a bandwidth optimization. Today's engine reads 2,247 MB a token: its
head starts from a 2-bit copy (chapter 9), and the file's f32 and bf16 matrices are kept as int8.

**Prefill is bound by arithmetic**, as far as weights go. But activations travel between kernels too: a chunk moves
~72 GB in all (counted from the launches' sizes; caches serve a part). That is 160 multiply-adds a byte, back below 315,
and 0.71 s if all of it came from memory. The measured GPU time is 1.56 s.

The consequence:

- **Decode: read fewer bytes and never let the bus idle.** Smaller formats, better layout, no gaps between launches.
- **Prefill: feed the matrix units.** Long integer runs, tiles that stay in registers and caches, fewer trips to memory.

### Remember

- A quantized weight is a short code times a shared scale; superblocks quantize the scales as well.
- Integer sums are exact; only the roundings before them lose accuracy.
- A scale that changes every 32 values ends the integer run every 32 products.
- This GPU balances at 315 multiply-adds a byte. Decode has 1.25, a chunk's weights give 600.

### Check yourself

1. A new GPU has matrix units twice as fast and the same memory. What do decode and prefill gain at best?
2. The head (509 M weights) is Q6_K. What would Q4_K save a decoded token if the whole head were read?
3. One activation in a row is 100 times larger than the rest. What does one scale a row do to the rest, and why not clip
   the large one?

<details><summary>Answers</summary>

1. Decode nothing: arithmetic is 0.1 of 26 ms. Prefill's arithmetic floor halves to 0.18 s, but reading the weights once
   takes 0.19 s, and the activations more: memory becomes the limit.
2. 417 MB become 509 M x 4.5 / 8 = 286 MB. The 131 MB less are 1.3 ms of 26 at 101 GB/s.
3. The rest keep only the codes -1, 0 and 1. Clipping was tried on the experts' inputs: KL 0.031 instead of 0.0070,
   because the few large values carry the signal.

</details>

---

# Part II. The model

## 4. Qwen4 on one page

*After this chapter you can draw the whole model, say what each part costs, and say which parts let one token see
another.*

### The shape of it

The model is a fixed pipeline of 40 **layers**: the same structure, different weights. Each layer runs two **blocks**.
Block A fetches information from earlier tokens: a DeltaNet in three layers of four, an attention in the fourth. Block
B, a mixture of experts, transforms the token on its own. What flows from block to block is four **streams** of 2,048
values each (chapter 5).

```
 token id
    |  embedding: row [token id] of a 248,320 x 2,048 table, copied into the 4 streams
    v
 layer  0   DeltaNet    experts
 layer  1   DeltaNet    experts      (first adds the n-gram table's vector to the streams)
 layer  2   DeltaNet    experts
 layer  3   ATTENTION   experts
   ...      the same four, 9 more times, up to layer 39
    |  4 x 2,048
    v
 last mixer --> 2,048 values --> output head --> 248,320 scores, one for each possible next token


 one layer:
                         block A                            block B
 streams ---+-----------------------------(+)---+-----------------------------(+)---> streams
 4 x 2,048  |                              ^    |                              ^      4 x 2,048
            |                              |    |                              |
            +-> mixer --> DeltaNet or -----+    +-> mixer --> 8 of 256 --------+
                2,048     attention  2,048          2,048     experts    2,048
```

### One forward pass

For one token (the plain CPU version is `qwen4exp_layers` in [ref_forward.cpp](../tools/ref_forward.cpp)):

```c
float res[4][2048];                                  // the streams
for (s = 0; s < 4; s++) res[s] = embedding[token];
for (il = 0; il < 40; il++) {
    if (il == 1) ngram_layer(res, last_3_tokens);    // adds to all 4 streams

    mixer(il, A, res, &x, &w);                       // x[2048]: input, w[4]: weights of the streams
    y = il % 4 == 3 ? attention(il, x, kv[il])       // y[2048]; kv grows by one entry
                    : deltanet(il, x, state[il]);    // y[2048]; state is updated in place
    for (s = 0; s < 4; s++) res[s] += w[s] * y;

    mixer(il, B, res, &x, &w);
    p = softmax(router[il] * x);                     // p[256]
    y = shared_expert(il, x);                        // y[2048]
    for (e in best_8(p)) y += p[e] * expert(il, e, x);   // p rescaled: sum 1
    for (s = 0; s < 4; s++) res[s] += w[s] * y;
}
mixer(LAST, res, &x);                                // x[2048]
scores = head * x;                                   // scores[248320]
```

A chunk of a prompt runs the same code with one more dimension: `res[4096][4][2048]`.

### What each part costs

Weights read for one token (computed from the shapes; MB as stored in this file):

| Part | Its job | Times | M weights | MB | Chapter |
|---|---|---|---|---|---|
| Mixers | 4 streams -> one block input | 81 | 342 | 321 | 5 |
| Attention | look up earlier tokens by content | 10 | 286 | 316 | 6 |
| DeltaNet | recall them from a state of fixed size | 30 | 1,011 | 790 | 7 |
| Experts, router, shared expert | transform the token on its own | 40 | 1,153 | 764 | 8 |
| n-gram layer | add what the last 2 - 3 tokens suggest | 1 | 21 | 42 | 9 |
| Output head | score the vocabulary | 1 | 509 | 417 | 9 |
| **All** | | | **3,322** | **2,650** | |

The experts hold 32.2 G weights, but a token uses 8 of the 256 in each layer. All of them would be 17 GB a token: 0.17 s
at this laptop's 101 GB/s.

### Who sees other tokens

Three parts read what other tokens left behind:

- the attention: the keys and values of earlier tokens;
- the DeltaNet: its state, and a convolution over the 3 tokens before;
- the n-gram layer: the ids of the 2 tokens before, and a convolution reaching back 9 tokens.

Everything else (mixers, experts, router, head) is a pure function of one token's values: a `parallel_for` over tokens.
In prefill all tokens are known, so a chunk goes through each layer as one wide job, and only the three parts above need
care with order. In decode the next token is known only after the head has run, so the parallelism left is inside each
product. Layers run one after another in both cases.

### State carried between tokens

This is the save game: with it, generation resumes without reading the prompt again.

| State | Size (computed) | Grows |
|---|---|---|
| DeltaNet matrices: 30 layers x 32 x 128 x 128 f32 | 63 MB | no |
| DeltaNet convolution: 30 layers x 3 tokens x 8,192 f32 | 2.9 MB | no |
| Keys and values: 10 layers | 10.4 KB a token, 1.36 GB at 131,072 | yes |
| Keys of the attention's block index: 10 layers | 128 values for every 4 tokens | yes |
| n-gram convolution: 9 tokens x 8,192 f32 | 0.3 MB | no |
| The last two token ids | 8 bytes | no |

### Remember

- 40 layers, each: mixer, block A, add, mixer, block B, add.
- Block A looks at other tokens, block B never does.
- One token reads 3.32 G weights, 2,650 MB; DeltaNet and experts are 59 % of the bytes.
- Tokens of a prompt run side by side; layers never do.

### Check yourself

1. You change one token in the middle of a prompt. Whose streams stay valid?
2. A second conversation runs on the same GPU. What must exist twice?

<details><summary>Answers</summary>

1. Those of the tokens before it: information flows only forward in the text.
2. The state table above. Weights are constants and shared.

</details>

## 5. Four residual streams and their mixers

*After this chapter you can compute a block's input and explain why 81 small steps matter as much as a few big ones.*

### Additive layers

Animation systems stack additive layers on a base pose: each layer stores a small correction, not a new pose. Deep
networks do the same. A **residual connection** replaces `x = block(x)` with

```c
x = x + block(x);      // x[2048]: the running vector
```

The running vector starts as the token's embedding, and every block adds an edit to it. Two reasons:

- A block that has learned nothing yet outputs about zero and does no harm. Without the sum, each of 80 blocks in a row
  would have to pass on everything the later ones need.
- Training sends an error signal backwards through all blocks. A sum passes it on unchanged; a long chain of matrices
  would shrink or inflate it at every step.

### Four streams instead of one

**Hyper-connections** keep four such vectors, the streams, and add two learned decisions per block and token: how much
of each stream the block reads, and how strongly its output goes into each stream. That this makes a better model is its
designers' claim; we did not test it.

The functions involved:

| Name | Formula | Use |
|---|---|---|
| **sigmoid** | `1 / (1 + exp(-x))` | a gate: any number becomes a factor from 0 to 1 |
| **SiLU** | `x * sigmoid(x)` | a smooth `max(x, 0)` between two matrices; without it the two would equal a single one |
| **RMS norm** | `x[i] * g[i] / sqrt(mean(x*x) + 1e-6)` | gives a vector a standard size; `g` is learned |

### The mixer

The **mixer** makes one block input of 2,048 values out of the 4 x 2,048:

```c
// res[4][2048]: the streams
for (s = 0; s < 4; s++) xn[s] = rms_norm(res[s], g[s]);      // xn: 8,192 values, 1 vector for DOWN
lo   = silu(DOWN * xn / 4);                                  // DOWN: 256 x 8192   -> lo[256]
gate = UP * lo;                                              // UP:   8192 x 256   -> gate[4][2048]
for (i = 0; i < 2048; i++)
    x[i] = mean over s of  xn[s][i] * sigmoid(gate[s][i]);   // the block's input
w = 2 * sigmoid(INJECT * xn / 4);                            // INJECT: 4 x 8192   -> w[4], 0 to 2

y = block(x);                                                // y[2048]
for (s = 0; s < 4; s++) res[s] += w[s] * y;                  // one y, four strengths
```

One index `i`, with made-up values:

| Stream | `xn` | `gate` | `sigmoid(gate)` | product |
|---|---|---|---|---|
| 0 | 1.2 | 2.0 | 0.88 | 1.06 |
| 1 | 0.8 | 0.0 | 0.50 | 0.40 |
| 2 | -0.4 | -2.0 | 0.12 | -0.05 |
| 3 | 2.0 | 0.0 | 0.50 | 1.00 |

`x[i]` = (1.06 + 0.40 - 0.05 + 1.00) / 4 = 0.60. On the way back, an `INJECT` result of 0 gives the strength 2 x 0.5 =
1, the ordinary residual sum; a very negative one keeps the output out of that stream, a large positive one doubles it.

The streams themselves are never normalized: `xn` is a temporary copy. After layer 39 a last mixer, without `INJECT`,
turns the streams into the head's input.

### Low rank

If each of the 8,192 gates depended freely on all 8,192 inputs, that would take a matrix of 8,192 x 8,192. A
**low-rank** product squeezes the decision through 256 numbers instead:

| | Weights a mixer | 81 mixers |
|---|---|---|
| Full matrix | 8,192 x 8,192 = 67.1 M | 5.4 G |
| Rank 256 | 2 x 8,192 x 256 = 4.2 M | 0.34 G |

The full form would read more weights than the whole model does now (3.3 G). The price: only 256 independent numbers
steer all 8,192 gates.

### Why the engine cares

The 81 mixers of a token read 12 % of its bytes, 321 of 2,650 MB, but take 17 % of its time: 5.0 of 29.6 ms (measured,
profiler on).

One mixer has ~4 MB of weights: 39 us at 101 GB/s (computed). It takes ~62 us. The rest is latency, because every step
waits for all of the one before: `DOWN` needs the norm, `UP` needs `lo`, the block needs `x`, the next norm needs the
block's sum. Each such point is a barrier at which the GPU drains and refills. Large products hide that cost, small ones
do not. Chapter 12 fuses the steps into two launches.

### Remember

- Blocks do not replace the running vector, they add to it.
- The mixer reads four streams through 8,192 gates; the block's output returns with four strengths.
- Rank 256 makes the mixer 16 times smaller than a full matrix.
- Mixers are bound by latency as well as by bandwidth.

### Check yourself

1. `DOWN`, `UP` and `INJECT` are all zero. What do the four streams turn into?
2. A GPU has twice the memory bandwidth and the same latency. Does a mixer run twice as fast?

<details><summary>Answers</summary>

1. All gates are 0.5, all strengths 1. The streams start equal and receive equal sums: one ordinary residual vector,
   stored four times (until layer 1, where the n-gram layer adds a different vector to each, chapter 9).
2. No. Its 39 us of reading halve, the other 23 stay: ~42 us, 1.5 times as fast (estimated).

</details>

## 6. Attention

*After this chapter you can explain how a token looks up earlier tokens, what the KV cache holds, and why a long context
costs time.*

### The picture: a table with one row a token

Block A carries information from token to token. In 10 of the 40 layers it is **attention**: a lookup in a table that
grows by one row a token. A row has a **key** (what the token can be found by) and a **value** (what it hands over). The
current token makes a **query** and compares it with every key.

A hash map returns the value of the one key that matches. Attention matches softly: it returns the mean of all values,
weighted by how well their keys match.

1. Score: `s[i] = dot(q, k[i]) / sqrt(n)`, n = the vectors' length. Similar directions score high.
2. Softmax (chapter 1) turns scores into weights: `w[i] = exp(s[i]) / sum of all exp(s)`, positive, with the sum 1.
3. Result: `sum of w[i] * v[i]`.

With n = 2, three tokens in the table and the query (2, 0):

| Token | Key | Value | Dot | Score (/ 1.414) | exp | Weight |
|---|---|---|---|---|---|---|
| 1 | (2, 0) | (10, 0) | 4 | 2.83 | 16.92 | 0.768 |
| 2 | (0, 2) | (0, 10) | 0 | 0 | 1.00 | 0.045 |
| 3 | (1, 1) | (4, 4) | 2 | 1.41 | 4.11 | 0.187 |

Result: 0.768 * (10, 0) + 0.045 * (0, 10) + 0.187 * (4, 4) = (8.43, 1.20): mostly token 1.

Query, key and value are products of the block's input with trained matrices: what counts as "similar" is learned.

### Heads

Qwen4 makes 16 lookups at once, each with its own query: 16 **heads** of 256 values. They share two tables: query heads
0 - 7 read key / value head 0, heads 8 - 15 read head 1. This **grouped-query attention** makes the stored table 8 times
smaller than one table a head.

### Position: rotate, then compare

A dot product does not know where a token stands. **Rotary positions** put that into the vectors: 64 of a head's 256
values form 32 pairs, and each pair, seen as a 2D vector, is rotated by an angle proportional to the token's position.

Take a pair that turns 10 degrees a token, with q = k = (1, 0) before the rotation:

- query at position 5, key at 2: rotated by 50 and 20 degrees, dot = cos(30 degrees) = 0.866;
- query at position 103, key at 100: again 30 degrees apart, 0.866.

The score sees only the distance, and a stored key never needs an update.

Pair i turns by `10,000,000 ^ (-i / 32)` radians a token: pair 0 once in 6.3 tokens, pair 16 once in ~20,000, pair 31
once in 38 million. Fast pairs resolve neighbours, slow ones long distances. The other 192 values are not rotated.

### The whole block

Two details complete it. Before the rotation, queries and keys pass an RMS norm (chapter 5), which bounds the scores. And
each output value is multiplied by a **gate** between 0 and 1, computed from the same input: a head that found nothing
useful can be shut off.

```c
// one token at position t; x: the block's input [2048]
qg = Wq * x;  k = Wk * x;  v = Wv * x;          // [16][256 q + 256 gate], [2][256], [2][256]
for (g : 0..1)  K[t][g] = rotate(rmsnorm(k[g]), t),  V[t][g] = v[g];     // append one row
for (h : 0..15) {
  q = rotate(rmsnorm(qg[h].q), t);
  g = h / 8;                                    // which key / value head
  for (u : 0..t) s[u] = dot(q, K[u][g]) / 16;   // 16 = sqrt(256)
  w = softmax(s);
  o[h] = sigmoid(qg[h].gate) * sum over u of w[u] * V[u][g];             // [256]
}
return Wo * o;                                  // [2048] <- [4096]
```

In runnable C++: `qwen4exp_layers` in [ref_forward.cpp](../tools/ref_forward.cpp).

### Causal, therefore cacheable

The loop ends at `u = t`: attention is **causal**, a token sees itself and earlier tokens only. So a new token changes
nothing computed for the old ones, and their keys and values can be kept: the **KV cache**, an append-only array. A new
token computes one row, appends it and reads the rest.

Our engine stores int8 values, with one 4-byte scale per 256:

    2 heads x (256 + 256 + 8) bytes = 1,040 bytes a token and layer
    x 10 layers                     = 10.4 KB a token
    x 131,072 tokens                = 1.36 GB

### Why a long context costs time

The matrices cost the same for every token: 27 M multiply-adds a layer. The lookup costs 16 heads x (256 for the score +
256 for the mean) = 8,192 multiply-adds for each visible token, and reads its 1,040 bytes. At 131,072 tokens that is
1.36 GB for every generated token: 13.5 ms at 101 GB/s, on top of the ~27 ms of a whole token at a short context.

### Sparse attention: choose first, then look

**QSA**, Qwen4's sparse attention, bets that a query needs only few places. It finds them with a cheap test, like a broad
phase before exact collision tests:

1. A small extra matrix, the **indexer**, makes a key of 128 values for each token. Four consecutive tokens form a
   **block**; its **pooled key** is the mean of their four, normed and rotated.
2. The indexer also makes 4 queries of 128. A block's score is the sum of `max(dot, 0)` over them.
3. The best 512 blocks are kept, plus the tail: the last 0 - 3 tokens, which do not fill a block yet.
4. The 16 heads run normal attention over these at most 2,051 tokens.

```
 tokens    0 1 2 3 | 4 5 6 7 | 8 9 10 11 | ... | 80,000 80,001
 blocks       b0   |   b1    |    b2     | ... |     tail
 score       0.2   |   3.1   |    0.0    | ... |      -
 kept         no   |   yes   |    no     | ... |   always
```

Up to 2,051 tokens every block is kept, and QSA is exactly full attention. It is the model's definition, not a shortcut
of our engine. Unlike a broad phase it is not conservative: a useful block with a low score is missed.

One token in one layer, beside the 27 M of the matrices (computed):

| Tokens in context | Attention | Multiply-adds | Read |
|---|---|---|---|
| 2,048 | full | 17 M | 2.1 MB |
| 131,072 | full | 1,074 M | 136 MB |
| 131,072 | QSA: pooled keys (int8) + kept tokens | 17 M + 17 M | 4.3 + 2.1 MB |

The cost still grows with the context, but by 33 bytes a token and layer instead of 1,040. Measured for the whole model:
36.8 tokens/s at a short context, 34.2 at 80,000 tokens. The KV cache does not shrink: the next query may choose any
block.

### Remember

- Attention = one query against all keys -> softmax -> weighted mean of the values.
- Rotation makes a score depend on the distance between tokens, not on their positions.
- Causal means old rows never change, so they are cached: 10.4 KB a token.
- QSA scores blocks of 4 tokens with small keys and looks closely at 512 blocks at most.

### Check yourself

1. The last 100 tokens of the context are deleted. What must be done to the KV cache?
2. One word is inserted at the start of a long prompt. Scores depend only on distances. Can the cached keys be kept?
3. Why is a pooled key rotated by its block's position?

<details><summary>Answers</summary>

1. Lower the row counter by 100. The rows before never depended on the deleted ones. (The DeltaNet is not so lucky:
   chapter 7.)
2. No. Every later token now sees one more earlier token, so its activations, and the key and value made from them, are
   different. Only rows before the change stay valid.
3. The indexer must predict what the full lookup would find, which depends on distance too. Without the rotation, equal
   blocks 10 and 100,000 tokens back would score the same.

</details>

## 7. Gated DeltaNet

*After this chapter you can explain how 30 of the 40 layers remember a context of any length in 2.1 MB each, and what
that costs.*

### The picture: a memory of fixed size

Attention keeps every key and value. The **DeltaNet** keeps one matrix a head, the **state** S, 128 x 128 floats, and
folds each token into it. S is an associative memory:

- write: add the outer product of value and key, `S[j][i] += v[j] * k[i]`;
- read: multiply by a query, `S * q`.

After one write, `S * q = v * dot(k, q)`: a query equal to the key (length 1) returns v, one at a right angle to it
returns 0. After many writes the result is the sum of all values, each weighted by how well its key matches: attention
without the softmax and without the list.

### The correction: write only the difference

Writing the same key twice would return twice the value. So the DeltaNet first reads what the memory returns for this key
and writes only the difference to the wanted value, as a delta-compressed snapshot sends only what the receiver lacks.

Two numbers a head, computed from each token, control this:

- **decay** a, 0 to 1: S is multiplied by it first, so old content fades. This is the "gated" in the name;
- **step size** b, 0 to 1: how much of the difference is written.

```c
// one head, one token; S: [128 value dims][128 key dims]; q, k: length 1
S = a * S;                      // 1. decay
r = S * k;                      // 2. read what is stored for this key       [128]
d = b * (v - r);                // 3. the difference, scaled                 [128]
S = S + d * transpose(k);       // 4. write: S[j][i] += d[j] * k[i]
o = S * q / sqrt(128);          // 5. output: read with q, from the NEW state [128]
```

Because k has length 1, the new state returns `(1 - b) * r + b * v` for this key: exactly v at b = 1.

### Two tokens by hand

A state of 2 x 2, empty at first (rows separated by `;`):

| Step | Token 1: k = (1, 0), v = (4, 2), a = 1, b = 1 | Token 2: k = (0.6, 0.8), v = (1, 3), a = 0.9, b = 0.5 |
|---|---|---|
| 1. decay | [0, 0; 0, 0] | [3.6, 0; 1.8, 0] |
| 2. read | r = (0, 0) | r = (2.16, 1.08) |
| 3. difference | d = (4, 2) | d = 0.5 * (-1.16, 1.92) = (-0.58, 0.96) |
| 4. write | [4, 0; 2, 0] | [3.252, -0.464; 2.376, 0.768] |

Now read both keys back:

- key 2 returns (1.58, 2.04): halfway between r and v, as b = 0.5 demands;
- key 1 returns (3.252, 2.376), no longer (4, 2). Decay alone would give (3.6, 1.8); the rest is interference, because
  the keys are not at a right angle.

The memory is lossy: in 128 dimensions at most 128 keys can be at right angles to each other.

### The whole block

```c
// one token; x: the block's input [2048]
q, k, v, z = W * x;              // [16][128], [16][128], [32][128], [4096]
q, k, v = silu(conv4(q, k, v));  // SiLU: chapter 5; conv4: a channel's 4 weights over this token and the 3 before
q, k = q / length(q), k / length(k);
a, b = decay_and_step(x);        // [32], [32]
for (h : 0..31)
  o[h] = step(S[h], q[h % 16], k[h % 16], v[h], a[h], b[h]);     // the five lines above
return Wo * (rmsnorm(o) * sigmoid(z));                           // [2048] <- [4096]
```

- The convolution (8,192 channels) lets a key describe 4 tokens instead of one. Its 3 previous inputs are kept beside S.
- Value heads h and h + 16 share q and k; each has its own state, decay and step size.
- `b = sigmoid(wb * x)`; `a = exp(c * log(1 + exp(wa * x + bias)))` with a trained c <= 0 a head, so a never exceeds 1.
- The norm runs over each head's 128 values.

Code: [ref_forward.cpp](../tools/ref_forward.cpp) in plain C++, `gdn_recur` in [ops.cl](../zero/kernels/ops.cl).

### Costs

The state is 32 x 128 x 128 floats = 2.1 MB a layer, 63 MB for all 30. A token costs, in each layer (computed):

- 34 M multiply-adds for the matrices;
- 2.1 M for the step: four passes over 524,288 floats (decay, read, write, read);
- 2.1 MB read and, done simply, 2.1 MB written.

The 10th and the 100,000th token cost the same. An attention layer's KV cache outgrows the state after ~2,000 tokens.

### The price

**No way back.** An older state exists only as a copy made in time, 63 MB for the model. Chapters 10 (chats that return
to an earlier point) and 15 (rejected drafts) deal with this.

**A chain.** Each token's step needs the state the previous token left, the worst shape for a GPU. Chapter 13 shortens
the chain.

### Why three DeltaNet layers for one attention layer

| | Attention | DeltaNet |
|---|---|---|
| Keeps | every key and value | one matrix a head |
| Recall | every token as it was | approximate, fades |
| Memory a layer | 1,040 bytes a token; 136 MB at 131,072 | 2.1 MB, always |
| Work a token | grows with the context | constant |
| Many tokens at once | independent lookups | a chain |
| Going back | lower a counter | restore a copy |

DeltaNet layers carry a cheap summary; attention layers fetch details. With 40 attention layers the KV cache
would take 5.5 GB at 131,072 tokens instead of 1.36. Our sources do not give Qwen's own reason for exactly 3 : 1.

### Remember

- State = one 128 x 128 matrix a head; write = add an outer product, read = multiply by a vector.
- Order: decay, read with k, write the scaled difference, read with q from the new state.
- Constant memory and time, paid with lossy recall, no way back, a serial chain.

### Check yourself

1. A token arrives with a = 1 and b = 0. What does it change in the state, and what does it output?
2. Why not undo a write by subtracting `d * transpose(k)` and dividing by a?

<details><summary>Answers</summary>

1. It changes nothing, but still reads the memory with its q: its output is a normal one.
2. That needs d, k and a of every token: a list that grows again. And where a is tiny, rounding has destroyed the old
   content. For the last few tokens a list does pay off (chapter 15).

</details>

## 8. Mixture of experts

*After this chapter you can explain why a model of 35 G weights uses 3.3 G a token, and what that does to a memory
system.*

### The feed-forward block

Block A moves information between tokens. Block B works on each token alone, without memory: two matrices up, one down.

```c
// x: the block's input [2048]
g = silu(G * x);          // [512]   G: 512 x 2,048  "gate"
u = U * x;                // [512]   U: 512 x 2,048  "up"
y = D * (g * u);          // [2048]  D: 2,048 x 512  "down"; g * u value by value
```

A useful picture: a row of G tests for a pattern, U gives a strength, a column of D is what to add when it is found. One
such function is an **expert**: 3 x 512 x 2,048 = 3.15 M weights.

### The mixture

Each layer has 256 experts, plus one **shared expert** that always runs. A **router** picks 8 of the 256 for each token:

```c
p = softmax(R * x);                       // [256]   R: 256 x 2,048
best = the 8 largest of p;
w[e] = p[e] / (sum of p over best);       // renormalized: the 8 weights sum to 1
y = sum over e in best of w[e] * expert[e](x)
  + sigmoid(dot(s, x)) * shared(x);       // s: [2048], a volume knob for the shared one
```

In small, 2 of 4: router outputs (2, 1, 0, -1) -> softmax (0.644, 0.237, 0.087, 0.032) -> keep the best two ->
renormalized 0.731 and 0.269. The other two are never computed.

### The bargain

| | Experts | Weights | In the file (4.25 and 4.5 bits a weight) |
|---|---|---|---|
| One | 1 | 3.15 M | 1.70 MB |
| Used by a token | 40 x 8 = 320 | 1.0 G | 545 MB |
| One layer | 256 | 805 M | 436 MB |
| All | 10,240 | 32.2 G | 17.4 GB |

With all other matrices a token uses 3.3 G weights. Knowledge costs memory; speed depends only on what a token uses.

### What it does to a memory system

**The address comes late.** Which experts are needed is known only after the router ran, and its input depends on
everything before it: a pointer chase through 40 layers.

**Access is random, in pieces of 1.7 MB.** RAM does not mind: a piece takes ~17 us at 101 GB/s, against ~0.4 us of
latency. An SSD does: at the ~3.6 GB/s our loader reaches, one missing expert takes ~0.5 ms, all 320 of a token ~150 ms,
against ~27 ms for a whole token today. It is texture streaming without a lower mip to show meanwhile: a miss stalls the
token. Hence the goal to keep all experts in memory (chapter 14).

**A chunk needs sorting.** 4,096 tokens x 8 = 32,768 (token, expert) pairs a layer, on average 128 tokens an expert.
Handled token by token, every pair reads its expert again: 32,768 x 1.7 MB = 56 GB a layer. Sorted by expert, each is
read once: at most 436 MB, 128 times less. It is sorting draw calls by material: bind once, draw many.

```
 router's output           counting sort by expert         work (row counts invented)
 token 0: 17, 203, ...     expert 0: tokens 5, 9, 31 ...   one GEMM, 140 rows
 token 1: 17, 88, ...  ->  expert 1: tokens 2, 70 ...  ->  one GEMM, 12 rows
 token 2: 1, 203, ...      expert 2: -                     nothing
```

The groups are uneven. A router that chose at random would use every expert in such a chunk; in our benchmark's chunk of
artificial tokens at most 76 % are used (computed from the engine's counters). So the work is cut into tiles of equal
size, not into one job an expert (chapter 13).

In decode there is nothing to sort: 8 experts a layer, each read for one row.

### Remember

- An expert is a small function of one token: `down(silu(gate) * up)`, 1.7 MB.
- A router picks 8 of 256 a layer; the shared expert always runs.
- Memory pays for 35 G weights, bandwidth for 3.3 G a token.
- Access is random and known late; a chunk is sorted by expert so that each is read once.

### Check yourself

1. Four tokens go through the model together. Dense matrices are read once for all four. And the experts?
2. Would 512 experts of the same size, 8 used, make decode slower?

<details><summary>Answers</summary>

1. Each token has its own 8, so up to 32 a layer: up to four times the bytes, less where choices overlap (chapter 15).
2. Hardly, while all fit in memory: a token still reads 8 a layer, only the router doubles. But 35 GB do not fit here,
   and each miss costs an SSD read.

</details>

## 9. The edges: n-gram table, output head, draft block, vision

*After this chapter you can explain the four parts outside the regular layers: a 20 GiB lookup table, the most expensive
single matrix, a small model that guesses ahead, and the way a picture gets in.*

### The n-gram table

An **n-gram** is a run of n tokens. What usually follows "New York" is a fact to look up, not to compute. Qwen4 has a
table for such facts: 160,003,584 rows of 128 values, trained with the model. As int8 it takes 20.3 GiB, more than all
experts together, but a token reads only 16 rows of 136 bytes: 2,176 bytes.

The table is 16 **sub-tables** of about 10 million rows. The last 2 tokens choose a row in each of the first 8, the last
3 tokens in each of the other 8:

```c
// t0: this token's id, t1 and t2: the two before it; M[3]: 64-bit constants from the model file
uint64_t pair   = t0 * M[0] ^ t1 * M[1];
uint64_t triple = pair ^ t2 * M[2];
for (h = 0; h < 16; h++)
    row[h] = (h < 8 ? pair : triple) % size[h] + offset[h];   // size[h]: 16 primes above 10^7
```

With the ids t0 = 258, t1 = 259, t2 = 256:

| Sub-table | Hash | mod size | + offset = row |
|---|---|---|---|
| 0 | pair = 2,035,096,490,543,757 | 3,867,779 | 3,867,779 |
| 1 | the same | 3,408,518 | 13,408,537 |
| 8 | triple = 114,479,003,905,421 | 1,080,586 | 81,081,546 |

Nothing detects collisions. As in a Bloom filter, two n-grams that share a row in one sub-table almost never share the
other seven, because the sizes differ. At the start of a text, missing tokens count as the end-of-text token.

The engine leaves the table on the SSD, memory-mapped, and the CPU decodes the 16 rows a token: a streaming system with
tiny tiles. The addresses depend only on token ids, so in prefill they are known long before the GPU needs them
(chapter 14).

### How the rows enter the model

Before layer 1's first mixer, the 16 rows, joined to one vector `e` of 2,048 values, go through this:

```c
key   = KEY   * e;                                     // KEY:   8192 x 2048  -> key[4][2048]
value = VALUE * e;                                     // VALUE: 2048 x 2048  -> value[2048]
for (s = 0; s < 4; s++) {
    m = dot(rms_norm(key[s]), rms_norm(res[s])) / sqrt(2048);     // does the entry fit this stream?
    v[s] = value * sigmoid(sign(m) * sqrt(abs(m)));
    n[t][s] = rms_norm(v[s]);                          // t: this token; n is kept for 9 tokens
    c = C0 * n[t-9][s] + C1 * n[t-6][s] + C2 * n[t-3][s] + C3 * n[t][s];   // C: a weight per value
    res[s] += v[s] + silu(c);
}
```

The gate matters because the table knows only 2 - 3 tokens. The stream already carries layer 0's view of the whole
context and decides whether the entry fits. The convolution with a step of 3 (a **dilated** convolution) joins four
3-grams that do not overlap: 12 tokens in all.

The lookup itself needs no arithmetic; `KEY` and `VALUE` are 21 M weights, 0.6 % of a token's.

### The output head

After layer 39 the last mixer makes one vector `x` of 2,048 values. The **output head** is a matrix with one row for
each token of the vocabulary; a token's score is the dot product of its row with `x`. That is 248,320 dot products of
2,048 values: 509 M weights, 15 % of all that a token reads, 417 MB, 4.1 ms at 101 GB/s (computed). It is the largest
single product, and all but a few of its results are thrown away at once; chapter 12 uses that. In prefill only the
prompt's last token needs scores, so the head runs once.

**Sampling** picks the next token on the CPU. This model file's defaults are in brackets:

| Setting | Effect |
|---|---|
| temperature (1) | scores are divided by it before the softmax: below 1 favours the best token, 0 always takes it |
| top-k (20) | only the k best tokens stay |
| top-p (0.95) | of those, only the best ones that together reach probability p stay |

### The draft block

The model file has a 41st layer, the **draft block** (MTP, multi-token prediction). It guesses the token that
follows the one just sampled, from two things already there: that token and the four streams after layer 39.

```c
h = streams after layer 39;  t = sampled token;
for (d = 0; d < 3; d++) {                              // at most 3 guesses
    for (s = 0; s < 4; s++)                            // JOIN: 2048 x 4096
        r[s] = JOIN * concat(rms_norm(embedding[t]), rms_norm(h[s]));
    layer_40(r);                                       // mixer, attention, mixer, experts
    t = draft[d] = best token of head * last_mixer(r); // the model's head, a last mixer of its own
    h = r;                                             // the next guess builds on this one
}
```

A guess reads ~180 M weights, 5 % of a full token (computed, with the head cut to 49,152 frequent tokens). It works
because the streams already hold most of what the 40 layers found out. A guess is never trusted: the model checks it
(chapter 15). The block has its own keys and values, so every prompt token must pass through its attention too.

### Vision

The layers never see pixels. A separate network, the **vision encoder** (0.9 GB file), turns a picture into rows that
stand where token embeddings would:

```
 640 x 400 pixels --> scaled to 640 x 416 --> 40 x 26 patches of 16 x 16 pixels
     --> 27 layers, 1,152 values a patch, every patch sees every other
     --> each 2 x 2 patches joined --> 20 x 13 = 260 rows of 2,048 values --> the 4 streams
```

To the model this picture is 260 tokens with unusual embeddings: they take context and prefill time like text. Two
details differ. Their id in the n-gram hash is a fixed placeholder, and their position has three parts (time, row,
column), so that attention (chapter 6) can tell neighbours in the picture. The encoder runs once a picture and has no
part in decode.

### Remember

- The n-gram table trades 20 GiB of SSD for 2 KB of reads a token; a gate decides whether the entry fits.
- The output head is 15 % of a token's weights, and only a few of its 248,320 results matter.
- The draft block is one more layer that reuses the model's last streams, at ~5 % of a token's weights.
- A picture becomes rows in place of embeddings; the rest of the model does not change.

### Check yourself

1. Why can the n-gram table stay on the SSD when the output head, 50 times smaller, cannot?
2. Two different 3-grams end in the same 2 tokens. How many of their 16 rows are the same?
3. Why does the draft block get the token just sampled, when it already has the streams that produced it?

<details><summary>Answers</summary>

1. What counts is bytes read a token: 2 KB against 417 MB.
2. The first 8, chosen by the pair. The other 8 almost surely differ.
3. The streams hold scores for many possible tokens. Only sampling decided which one the text continues with.

</details>

---

# Part III. The engine

## 10. Anatomy of inferzero

*After this chapter you can follow a request through the program, from HTTP to a kernel launch, and find each layer in
the source.*

### The start

inferzero is one C++ process. A real start (log of 2026-12-27, kernels already compiled):

```
seconds  0     0.5              6.2              12.2   13.0           15.4
         |-----|----------------|----------------|------|--------------|
         GPU,   dense weights:   experts: 18 GB   rest   warm-up,       listening
         GGUF   read, convert,   SSD -> slots,           vision file,
         header upload           3 GB/s                  HTTP
```

1. Open the GPU and check its kernels (below). Read the header of the GGUF, the model's file: names, shapes, types.
2. Plan memory: what dense weights, states, KV cache and work buffers leave of the GPU's share is for experts.
3. Load the dense weights, some converted or reordered (chapter 14).
4. Fill the **expert cache** from the expert file, made once from the GGUF: one 4 KB-aligned record an expert.
5. Warm up with a 512-token prompt: a kernel's first use is slow.

### A request

```
CPU  tokenize, find prefix, submit chunks    | sample | submit pass | sample, send text | submit ...
GPU                    [chunk 1][chunk 2]... |        | [draft][verify]                 | [draft] ...
                       '------ prefill -----'           '----------- decode loop ------------------
```

```c
ids  = tokenize(apply_chat_template(messages));
keep = reusable_prefix(ids);                       // tokens whose results are still held
for (c = keep; c < n; c += 4096) forward(&ids[c], min(4096, n - c));
tok = sample(logits);
while (tok != END) {
  drafts   = draft(tok);                           // up to 3 guesses, chapter 15
  accepted = verify(tok, drafts);                  // one pass; wrong guesses rolled back
  stream(detokenize(tok, accepted));
  tok = sample(logits);
}
```

The GPU reduces the 248,320 scores to the few that can win; the CPU picks one. Measured: a new prompt of 3,331 tokens
gave its first token after 2.29 s; one of 864 tokens, 835 of them reusable, after 0.19 s.

### The layers

| Layer | Source | Job |
|---|---|---|
| Server | [server.cpp](../tools/server.cpp) | HTTP, chat format, conversations, sampling |
| Engine | [engine.h](../zero/engine.h): `forward`, `run_layer` | the loop over 40 layers |
| Blocks | [engine_qwen.h](../zero/engine_qwen.h), [engine_moe.h](../zero/engine_moe.h), [engine_flashnext.h](../zero/engine_flashnext.h) | attention and DeltaNet; experts; mixers |
| Planner | [gemm/layer.h](../zero/gemm/layer.h) | which kernel for this product |
| Runtime | [clrt.h](../zero/clrt.h) | OpenCL-style calls on Level Zero |
| Kernels | [kernels/](../zero/kernels) | the GPU's code |

No graph, no scheduler: a pass is plain C++ appending launches in order, like a renderer with hand-written passes.

### One launch in the code

The DeltaNet's input product for one token, simplified from [engine_dense_tm.h](../zero/xe2/engine_dense_tm.h):

```c
cl_kernel k = kernel("dt", "-cl-intel-256-GRF-per-thread -DQT=5 -DTR=1 -DKK=2048", "dt_mv");
set_args(k, 0, aq, asc, w.raw, C, M, N, ldc, c_off, add, C2, N0, ldc2);
size_t global = 8 * 512, local = 512;      // work-items: 8 groups of 32 threads, each fills a core
run("gemm_qkvz", k, 1, &global, &local);
```

- `kernel` returns one permutation: Q5_K weights, 1 row, 2,048 inputs.
- `set_args` binds buffers and constants; unchanged ones are skipped.
- `run` appends the launch and returns at once. The string is its name in the profiler.

A missing kernel is compiled at its first use, which can take seconds. The binary is stored under a hash of the source
text, the options, and the GPU with its driver version. So every shape can be a compile-time constant.

### Choosing a route

A **route** is the kernel, with its tile sizes, that computes a product ([all kernels](routes.md)). Special ones come
first:

```c
if (w.turned && rows <= 8) return dt_mv(...);   // weights reordered for this GPU's kernel
Plan p = plan_dense(w, rows, ...);              // 1 row: gemv; 2 - 8: gemv_mt; a chunk: a GEMM
```

- **Generic kernels** need only DP4a and run on every supported Intel GPU.
- **Special kernels** are tied to a GPU kind (by PCI device ID), a model and a mode: [zero/xe2/](../zero/xe2).
- **Switches** turn a special route off, to compare: `ARC_DENSE_TURN=0` (above), `ARC_MOE_XM=0` (a chunk's experts).
- **Self-check:** each start compares the generic DP4a product with the CPU's (a difference gives a warning), then the
  generic matrix-unit product with DP4a's, bit for bit (a difference keeps DP4a). Most of fast mode's special kernels
  round differently and are judged by KL (chapter 16).

### The expert cache

A streaming system: the expert file on the SSD, slots on the GPU, a table from expert to address that kernels
read, and a least-recently-used list ([xcache.h](../zero/xcache.h)). Here all 10,496 experts fit, so it matters only at
load. Where they do not fit:

- **Decode:** after each layer's router the CPU reads back which 8 experts were chosen and loads the missing ones: up to
  40 more read-backs a token, plus the SSD.
- **Prefill:** a chunk uses most experts of a layer. New ones go to the end that is evicted first, so a prompt
  does not flush the cache; the next layer's are read while the GPU works on this one. If at most half of all experts
  fit, up to 8,192 tokens pass one layer before the next, so an expert is read once for all of them.

### Reusing a prompt

A chat sends its whole history each turn; only the new end should be computed.

| | Contents | Going back to token n |
|---|---|---|
| KV cache | one entry a token | set the position to n |
| DeltaNet states | all tokens so far, folded into 63 MB | only where a snapshot was taken |

The first is a log, the second a physics state. So the engine keeps snapshots at the end of the system prompt, the start
of the last answer, the end of the last prompt and, in up to 1 GiB of RAM, at chunk boundaries. A request resumes from
the latest one inside the part it shares.

### When the GPU hangs

This GPU also draws the desktop, so a kernel that never ends can freeze the screen. With a wait limit set
(`ARC_GPU_WAIT_S`, off by default, on in test runs), the process names the last kernel launched, writes a marker file
and ends. A lost device does the same, limit or not. Later starts refuse the GPU until the computer has restarted
([gpu-failsafe.md](gpu-failsafe.md)).

### Remember

- The CPU appends launches ahead of the GPU and waits once a token.
- Kernels are permutations, compiled once and cached by a hash of source, options and driver.
- Special routes have a generic one behind them and a switch to compare.
- The KV cache can go back to any token, the DeltaNet states only to a snapshot.

### Check yourself

1. You add a comment to a kernel file. What happens at the next start?
2. The expert cache holds 99 % of the experts. Why can decode be much slower than at 100 %?
3. A user edits a word in the middle of a long chat. What must be computed again?

<details><summary>Answers</summary>

1. The hash changes, so every kernel built from that file, or from a later part of the same program, is compiled again. Results stay the same.
2. Any chosen expert may be missing, so every layer's choice is read back: ~40 GPU stalls a token, even when all are
   there.
3. Everything from the last snapshot before the edit. The KV cache alone would allow starting at the edit itself.

</details>

## 11. The straightforward pipeline

*After this chapter you can list the launches of a pipeline written straight from the formulas, and say where its time
goes.*

### The design

One good programmer, one week, the formulas of chapters 5 - 9:

- one kernel a formula, one launch a kernel, all in one in-order list;
- f32 activations; weights decoded in the kernel from the file's blocks. Weights as f16 would be simpler, but all of
  them take 69 GB (computed), and the laptop has 32;
- the DeltaNet states are updated in place at every token;
- the CPU reads all 248,320 logits, finds the best token and submits the next pass.

This design was never built for the GPU. **All its times below are estimates.** On the CPU it exists:
[ref_forward.cpp](../tools/ref_forward.cpp), plain loops over f32 activations, slow and easy to check. It is the
yardstick: a fast kernel counts as correct when the model's KL against this one stays small (chapter 16).

### Two layers as lists of launches

```c
mixer():                                                      //  6 launches
  norm(streams);  down(xn);  silu(lo);  up(lo);  gated_mean(xn, gate);  w = inject(xn);

experts():                                                    // 12, each for all 8 experts at once
  router(x);  best8();  gate(x);  up(x);  silu_mul();  down();
  sh_gate(x);  sh_up(x);  sh_silu_mul();  sh_down();  sh_factor(x);  weighted_sum();

deltanet_layer():                                             // 36
  mixer();                                                    //  6
  qkv(x);  z(x);  ab(x);                                      //  3
  conv_silu();  unit_length(q, k);  decay_and_step(ab);       //  3
  step(S);  norm(o);  gate(o, z);  out(o);                    //  4
  add(streams, w, y);                                         //  1
  mixer();  experts();  add(streams, w, y);                   // 19

attention_layer():                                            // 43
  mixer();                                                    //  6
  q_gate(x);  k(x);  v(x);                                    //  3
  norm(q, k);  rotate(q, k);  store(k, v);                    //  3
  index_q(x);  index_k(x);  pool_key();                       //  3
  norm_rotate(index_q);  score(blocks);  sort(scores);        //  3
  dots(q, K);  softmax();  sum(V);  gate();  out();           //  5
  add(streams, w, y);                                         //  1
  mixer();  experts();  add(streams, w, y);                   // 19
```

A token: 30 x 36 + 10 x 43 = 1,510 launches, and 15 at the edges (embedding 1, n-gram layer 8, last mixer 5, head 1):
**1,525**. Of these, 705 multiply by a weight matrix and 820 are small steps.

### One token, estimated

| | f16 (does not fit) | File's bits, full bus | File's bits, half the bus |
|---|---|---|---|
| Weights | 6,641 MB | 2,650 MB | 2,650 MB |
| States, read and written | 126 MB | 126 MB | 126 MB |
| Bus time | 67.0 ms | 27.5 ms | 55.0 ms |
| 1,525 gaps of 2.2 us | 3.4 ms | 3.4 ms | 3.4 ms |
| 820 small steps of 2.4 us | 2.0 ms | 2.0 ms | 2.0 ms |
| GPU idle while the CPU works | 0.5 ms | 0.5 ms | 0.5 ms |
| **Sum** | **73 ms, 14 tokens/s** | **33 ms, 30 tokens/s** | **61 ms, 16 tokens/s** |

What is assumed:

- **Bus:** 101 GB/s, or half of it. Half is the fair column: our own first kernels got 11 - 49 of 75 GB/s on another
  laptop (measured).
- **Gap:** 2.2 us between two launches, the average in an older build of ours (measured, 752 launches).
- **Small step:** 2.4 us, the average of five kinds in that build (measured).
- **Idle:** 0.4 ms to look up the n-gram rows (measured), ~0.1 to read and search the logits (estimated).

Our older kernels are not this pipeline. The first version had 892 launches a token. The first build tuned for this
GPU made 25.5 tokens/s with fused kernels, int8 products and an expert cache. Without tuning, on a Core Ultra 5 125H,
which has no matrix units, the engine made 7.4 tokens/s in precise mode and 12.8 in fast mode (all measured).

### One chunk of 4,096 tokens, estimated

| Part | The simple way | Seconds |
|---|---|---|
| Products, 11.5 T multiply-adds | f32 at its peak, 2 T/s | 5.8 |
| Attention, ~0.5 T (computed) | the same | 0.3 |
| DeltaNet states | a launch a token and layer: 122,880 x (27.7 us + 2.2 us gap) | 3.7 |
| Experts one by one | 40 layers x 256 experts x 4 launches: the gaps alone | 0.1 |
| **Sum** | | **9.9: ~410 tokens/s** |

- With int8 products on DP4a (7.5 T/s at the peak) the first line falls to 1.5 s and the sum to 5.6. No kernel reaches
  its peak, so reality is slower.
- The states are a chain: token 2 needs what token 1 left (chapter 7). 27.7 us is such a step in our older decode
  (measured). A loop over the tokens inside one kernel avoids the launches: our older kernel did that in 10 ms a
  layer, 0.3 s in all.
- Not in the sum: the sort. Far into a context, each of the 4,096 rows sorts 20,000 scores in each attention layer. A
  bitonic sort of 32,768 slots takes 120 passes over the data (computed), to keep 512.

Today's engine needs 1.6 s for such a chunk and 27 - 29 ms for a token.

### Where the time goes

| Weakness | Fixed in chapter |
|---|---|
| Every weight of the head is read to find one token | 12 |
| Rows lie in memory as in the file, 16 cache lines a message | 14 |
| 1,525 launches, each waiting for the one before | 12 |
| States written back for every token | 12 |
| GPU idle while the CPU picks a token | 12 |
| One token a pass | 15 |
| Matrix units unused, sums in f32 | 13 |
| A chunk's states computed token by token, its experts one by one | 13 |
| Sorting 20,000 scores to keep 512 | 12, 13 |

### Remember

- One kernel a formula means 36 launches a DeltaNet layer, 43 an attention layer, 1,525 a token.
- In decode the bytes dominate; launches and small steps add ~6 ms.
- In prefill it is arithmetic, and the chain of states.
- The simple version remains the reference for the fast one.

### Check yourself

1. Someone fuses all 1,525 launches into one. How much faster is the "half the bus" column at best?
2. The engine's KL against the CPU reference is 0. What can still be wrong with the answers?
3. A new GPU has twice the arithmetic and the same latencies. What does the chunk's 9.9 s become?

<details><summary>Answers</summary>

1. Gaps and small steps are 5.4 of 61 ms: 9 %. The bus comes first.
2. The reference reads the same quantized weights, so the loss from the file's 4 - 8 bits is invisible to it. So is a
   formula misread the same way in both.
3. Products and attention halve, 6.1 -> 3.05 s. The chain of states is short steps waiting for each other and stays:
   ~6.9 s.

</details>

## 12. Generating a token, optimized

*After this chapter you can explain how 523 launches do the work of 1,525, and what the last 4 ms above the bus limit
are.*

### A race against the bus

A token moves ~2,385 MB: 2,247 of weights, the rest mostly states (counted by the engine). At 101 GB/s that takes 23.6
ms, the **floor**. Today a token takes 27 - 29 ms. Arithmetic does not matter here (chapter 3). Two ways are left:
move fewer bytes, and keep the bus busy.

### One DeltaNet layer today

Averages over 64 tokens after a prompt of 4,096 (measured). "Boxes" are the launches of chapter 11 that went into this
one.

| Launch | What it does | us | MB | Boxes |
|---|---|---|---|---|
| Mixer down | adds the last block's output to the streams, norm, `DOWN`, `INJECT` | 32 | 2.4 | 4 |
| Mixer up | SiLU, `UP`, gates, mean, result to int8; writes the streams | 30 | 1.9 | 3 |
| Input product | q, k, v, z; a and b; convolution, SiLU, unit length | 183 | 17.5 | 5 |
| State step | decay and step size, step, norm, gate z, int8 | 36 | 2.4 | 4 |
| Output product | | 96 | 8.9 | 1 |
| Second mixer | the first two launches again | 61 | 4.3 | 7 |
| Router + shared | router; the shared expert's factor, gate and up | 38 | 3.1 | 4 |
| Side step | best 8 of 256; the experts' input to int8; the shared expert's SiLU and down | 23 | 1.1 | 3 |
| Experts gate, up | 8 experts | 101 | 9.0 | 2 |
| Experts down | SiLU x up, down, weighted sum of all nine | 62 | 4.8 | 3 |
| **11 launches** | | **662** | **55.4** | **36** |

The bytes alone need 548 us. The profiler adds up to 6 us to a launch, so the small ones are faster than shown.

### One attention layer today

Mixers and experts as above, 8 launches, 347 us. Between them:

| Launch | What it does | us | Boxes |
|---|---|---|---|
| Input product | q, gate, k, v | 206 | 3 |
| Inputs | norm, rotate, store k and v | 10 | 3 |
| Indexer product | its queries and key | 23 | 2 |
| Indexer inputs | queries normed and rotated; every 4th token two more launches for the new block's key | 11 | 2 |
| Scores | every block | 7 | 1 |
| Choice | the best 512 | 22 | 1 |
| Attention | dot products, softmax, sums; the keys divided among the threads | 63 | 3 |
| Combine | the threads' partial sums, gate, int8 | 21 | 1 |
| Output product | | 96 | 1 |
| **9.5 launches** | | **459** | **17** |

A token: 30 x 11 + 10 x 17.5 + 18 at the edges = **523 launches**.

### 1. Fewer bytes

- **The file's blocks go straight into the kernel**, decoded in registers just before the multiplication. 2,650 MB
  instead of 6,641 as f16: 40 ms less (computed). Cost: a hand-written decoder for each format.
- **The head in two steps** is a broad phase and a narrow phase ([head_q.cl](../zero/kernels/head_q.cl)). A 2-bit copy
  of the matrix, 127 MB, scores all 248,320 tokens; the best 512 are scored again with the file's 6-bit rows. 4.6 ->
  1.3 ms. Cost: 127 MB of memory, and coarse scores for all other tokens. KL 0.00007; the best token is the same at
  99.88 % of positions. `ARC_HEAD2=0` turns it off.

### 2. Rows side by side

A thread multiplies 16 rows at a time. In the file an expert's rows are 1,088 bytes apart, so one message touches 16
cache lines: 20 GB/s. With the 16 rows interleaved it reads one piece of 512 bytes: 90 - 109 GB/s. Cost: reordering at
load (chapter 14).

### 3. Fewer launches

| | us |
|---|---|
| Empty launch in an in-order list | 1.06 |
| the same with explicit barriers / with events | 1.74 / 1.48 |
| Switch between 128 and 256 registers | 1.3 - 3.2 more |
| Average gap in a token of 752 launches | 2.2 |

A fused launch saves the gap, the wait for the slowest thread and the trip of its result through memory. Three
patterns:

- **At the end of a product**, if a work-group holds all the values the small step needs. The input product took over
  the convolution and a, b: two launches of 16 us with their gaps became 10 us more in the big one.
- **Side by side**, if two steps do not depend on each other: the side step chooses the experts in one work-group
  while others compute the shared expert.
- **Computed twice.** Both mixer launches add the last block's output to the streams; only the second writes them.
  Adding 8,192 values again is cheaper than a launch.

The first three fusions: 752 -> 572 launches, 29.77 -> 29.00 ms. Cost: kernels for exactly one shape, each with a
general version behind it. `ARC_STEP1=0` brings the separate launches back.

### 4. A journal for the DeltaNet states

**Problem.** Each token reads all 63 MB of states and writes them back.

**Idea.** Write-combining. Memory keeps an old state B. The last updates (d, k, a), up to 16, wait in a list and join
in the products ([gdn_lz.cl](../zero/kernels/gdn_lz.cl)):

```
 S     = c * B       + sum over i of  w_i * d_i * k_i'         c   = product of all waiting a
 S * k = c * (B * k) + sum over i of  w_i * d_i * (k_i . k)    w_i = product of the a after i
```

`S * q` works the same way. B is still read every time, but a waiting update costs a dot product and a scaled vector
instead of writing 64 KB a head. When the list is full, one pass folds all of it into B.

**Gain.** 30.55 -> 29.87 ms, with the norm moved into the same launch. A step takes 23 us with an empty list, 28 with
12 updates waiting, ~50 when it folds, every 13th - 16th token.

**Cost.** Whoever else reads a state, such as a snapshot, must fold first. A gift: a token is taken back by dropping
its entry (chapter 15). `ARC_GDN_LZ=0` turns it off.

### 5. Choosing key blocks by counting

**Problem.** At 80,000 tokens each attention layer read 10 MB of pooled keys as floats, and 8 threads picked the best
512 of 20,000 blocks: 128 + 140 us.

**Idea.** Keep the pooled keys as int8, a quarter of the bytes. Find the cut by counting how many scores lie above 8
thresholds at once, then narrowing (chapter 13), on 27 threads that hold the scores in registers
([qsa_xm.cl](../zero/kernels/qsa_xm.cl)).

**Gain.** 29 + 17 us; a token at 80,000 tokens 33.2 -> 30.8 ms. Cost: 51 MB at 140,000 tokens; KL 0.0012 against the
old choice.

### 6. The GPU never waits for the CPU

**Problem.** Between two tokens the GPU idled for 0.39 ms, at 80,000 tokens 0.72. Most of that time the CPU hashed the
last tokens and fetched 16 n-gram rows.

**Idea.** Only layer 1 needs those rows. The CPU now submits layer 0 first, 0.7 ms of GPU work, and looks them up
meanwhile, as a renderer prepares the next pass while the GPU draws.

**Gain.** 1.4 %, at 80,000 tokens 1.8 %, same bits. One wait a token is left: the next pass needs the chosen token.

### 7. Small steps: threads and registers

A small step is all latency. What helped:

- **Compute once.** 18 threads prepared q and k, each computing 32 sines and cosines one after another, the same in
  all ten layers. With one table a pass: 26 - 29 -> 3 - 4 us a layer.
- **Shorter pieces.** Below 4,096 tokens the attention splits its keys into pieces of 64 or 128 instead of 256, so up
  to 32 teams of threads work at once: -0.21 ms a token.
- **Never more than 512 threads.** The shared expert's down product with 544 left its last work-group waiting for a
  free place; 384 with more rows each are faster.
- **128 registers for tiny kernels.** Two were built with 256 for no reason and caused 160 of 300 mode switches a
  token.

Together, techniques 3 - 7: 29.2 -> 27.2 ms a token, at 80,000 tokens 29.5 -> 34.2 tokens/s.

### What did not work

| Idea | Result | Why |
|---|---|---|
| Prefetch the next weights while small steps run | 0.3 - 0.4 % at most | The data comes early, but the next launch waits for everything on the GPU, the prefetch included, and the small step's own loads queue behind it |
| No order from the driver; kernels wait for a counter in memory | Three small steps and a read: 87 us, in order 85 | A core serves its loads in order: behind early weight requests the counter arrives ~5 us late. Not closed: fewer early loads are still to try |
| 240 idle threads of mixer down fetch mixer up's weights | 0.0 +- 0.1 % | Mixer up falls from 21.9 to 13.7 us, mixer down grows by as much: the bus was busy all along |

### What is left

Time minus bytes at 101 GB/s, summed over a token's launches: experts 1.9 ms, mixers 1.5, DeltaNet 0.9, attention 0.9.
A third of that is the profiler itself. The largest single item, mixer up, loses 0.9 ms over 81 launches.

Fewer bits would lower the floor. 877 MB of a token are 8-bit matrices; at 6 bits they would be 200 MB less, a floor
of 21.6 ms or 46 tokens/s (estimated). Tried only for the output products of the DeltaNet and the attention, 356 MB:
30.2 -> 29.0 ms in one run. But prefill then keeps its own decoded copy, 0.42 GB, and at 80,000 tokens with 140,000
allowed 1 % of the experts no longer fit: 27.6 -> 26.3 tokens/s. It is off until that memory is found.

### Remember

- Decode's floor is bytes / bandwidth: 23.6 ms. The rest is time in which the bus is not full.
- Fuse a small step into a neighbour that already holds its data; compute twice if that saves a launch.
- Reading a state is necessary, writing it is not: let updates wait and fold them together.
- Give the GPU work before the CPU starts thinking.
- An idea that keeps the bus busy with the same bytes earlier gains nothing if the bus was already busy.

### Check yourself

1. The DeltaNet's output product runs at 92 % of the bus's speed. What would a perfect kernel gain a token?
2. Why does the list hold 16 updates and not 100?
3. The n-gram lookup moved behind layer 0. Why can the choice of the next token not move the same way?

<details><summary>Answers</summary>

1. 8 us x 30 layers = 0.23 ms, below 1 %. Only fewer bytes help this one.
2. At 16, only a sixteenth of the writes is left, ~4 MB a token. But every waiting update is read at every token, 25
   KB a layer: at 85 updates the list would be as large as the state.
3. Layer 0 itself reads the token's embedding. Everything depends on it, unless one guesses: chapter 15.

</details>

## 13. Reading a prompt, optimized

*After this chapter you can explain why one scale a row makes matrix units fast, and how each part of a layer was
rebuilt around that.*

### The gap

A chunk of 4,096 tokens takes 1.58 s (measured). Its 11.5 T multiply-adds would take the matrix units 0.36 s at their
peak (computed). In decode each weight serves one token and the bus is the limit. Here each weight serves many tokens,
so arithmetic matters, and most of the traffic is activations.

### One scale a row

A `dpas` instruction adds up 32 int8 products a value. If every 32 values have a scale of their own, each `dpas` must
be followed by a conversion, a multiply and an add in floats:

```c
// a scale every 32 values                     // one scale a row
for (k = 0; k < 2048; k += 32) {               int s = 0;
    int s = dpas(w + k, x + k);                for (k = 0; k < 2048; k += 32)
    f += s * sw[k/32] * sx[k/32];                  s += dpas(w + k, x + k);
}                                              f = s * sw * sx;
```

The old expert kernel spent ~24 other instructions on each `dpas` and reached 7 % of the units' speed. On the right,
64 `dpas` run in a chain, and floats appear once. The sum cannot overflow: 127 x 127 x 2,048 = 33 M.

The price is accuracy. The scale is the row's largest value / 127, so one outlier makes the steps coarse for the whole
row. This was tested before any fast kernel was written, by making the scales coarser in the old ones: for the
experts' inputs KL (chapter 3) rose from 0.0055 to 0.0070, which was accepted. Clipping the outliers instead gave
0.031: they carry the signal.

### Rotate first

The dense products get a better remedy: spread the outliers before rounding. A **Walsh-Hadamard transform** multiplies
a vector by a matrix H of +1 and -1 whose rows are perpendicular, using only additions and subtractions, like an FFT
without the twiddle factors. Each output is a signed sum of all inputs, so one outlier becomes many medium values. If
weights and inputs are both transformed, the product stays the same: (Hx) . (Hw) = n (x . w).

```
 x        =  100    2   -3    1     step 100 / 127 = 0.79:  2 is stored as 2.4, -3 as -3.1
 H x / 2  =   50   47   52   51     step  52 / 127 = 0.41:  half the rounding error, for all four
```

The engine rotates blocks of 1,024 values, where a lone outlier shrinks by sqrt(1,024) = 32.

- **Rotated**: the DeltaNet's q, k, v, z and output products, the attention's q, gate, k, v and output products.
  [rot.cl](../zero/kernels/rot.cl) holds the transform, [h8.cl](../zero/kernels/h8.cl) applies it to weights and
  inputs, [gemm_xt.cl](../zero/kernels/gemm_xt.cl) multiplies (the same sums as the older
  [gemm_xw.cl](../zero/kernels/gemm_xw.cl)).
- **Not rotated**: the experts, whose weights stay 4-bit in memory (as int8 they would take 32 GB, computed); the
  mixers, which use 16-bit floats; the router and the shared expert, still on older kernels.

The rotated products run at 57 - 69 % of the units' peak, the shared expert's at 16 - 26 %. Rotating and decoding cost
62 ms a chunk.

### Experts: sort, then multiply

**Problem.** 4,096 tokens x 8 choices = 32,768 (token, expert) pairs, 128 an expert on average. In token order every
pair would load its expert's 1.7 MB again.

**Idea.** A counting sort by expert ([moe.cl](../zero/kernels/moe.cl)), then tiles of up to 64 tokens of one expert:

```c
route:    for each token: ids[8] = best 8 of 256;  atomic_inc(count[id])
scan:     first[e] = prefix sum of count;  cut each expert's run into tiles of <= 64
scatter:  for each pair: slot = atomic_inc(cursor[e]);  token_of[slot] = t
gather:   copy the inputs into slot order
```

One thread of [moe_xm.cl](../zero/kernels/moe_xm.cl) multiplies 32 rows by one tile:

```
               up to 64 tokens of one expert
              +-----------------------------+
 16 gate rows |  32 x 64 int32 sums = 8 KB  |  = 128 of the thread's 256 registers
 16 up rows   |                             |
              +-----------------------------+
 64 steps of 32 columns:  load 2 KB of inputs and 512 bytes of 4-bit codes, decode them, 16 dpas
 at the end:              silu(gate) * up in registers, stored as halves
```

The gate values never reach memory. The 4-bit code table is replaced by a cubic polynomial, so decoding needs no
lookups.

**Gain.** 1,771 -> 473 ms from the kernel, -> 343 ms from interleaving the weights' rows (chapter 14).

### Mixers: cache blocking

**Problem.** Hardware counters showed each of a mixer's two products reading ~115 MB instead of ~70. Its 4.5 MB of
weights fell out of the 8 MB L2 between one tile of tokens and the next, because the streams flow through the same
cache.

**Idea 1.** Loop interchange, as on a CPU ([hc_xm.cl](../zero/kernels/hc_xm.cl), up product):

```c
for (t = 0; t < 64; t++)              for (q = 0; q < 4; q++)        // 1 MB of weights: stays in L2
    for (all 4.5 MB of weights)  ->       for (t = 0; t < 64; t++)   // tiles of 64 tokens
        tile(t, weights);                     tile(t, weights[q]);
```

Down 1.45 -> 1.05 ms a mixer, up 1.30 -> 1.10.

**Idea 2.** One pass over the streams instead of several: add the last block's output, normalize, multiply down. The
norm's factor r = 1 / rms is known only after a whole row is read, but the product is linear: W (x r) = r (W x). So
the kernel multiplies the raw values, and r is applied to the sums. Four threads share 64 tokens: each reads, adds and
writes back 16 of them and passes them to the others through local memory. 1.56 + 1.05 -> 1.69 ms for 172 MB, the
bus's full speed.

**Gain.** 1,797 -> 374 ms a chunk (halves on matrix units, fewer launches) -> ~232 for the two products.

### DeltaNet: a recurrence in blocks of 16

**Problem.** Each token changes the state S that the next one reads (chapter 7). For one head, with decay a_t and gate
b_t:

```
 d_t = b_t (v_t - a_t S k_t)          what the state got wrong about key k_t
 S   = a_t S + d_t k_t'
 o_t = S q_t
```

(The output's constant factor 1 / sqrt(128) is left out.) In order, that is two sweeps over a 128 x 128 matrix per
token and head: 10 ms a layer.

**Idea.** The update is linear in d. Write S0 for the state before a block of 16 tokens. Ignoring the decays, the
state token t sees is S0 + d_0 k_0' + ... + d_(t-1) k_(t-1)', therefore

```
 d_t = b_t ( v_t  -  S0 k_t  -  sum over j < t of  d_j (k_j . k_t) )
```

S appears only as S0 k_t, which one matrix product gives for all 16 tokens. The sum needs only the 16 x 16 numbers G =
K K'. Together the 16 equations are a **triangular system**: token 0 depends on nothing, token 1 on token 0, and so
on. Its 16 x 16 inverse M is the same for all 128 rows of S. With decays, each term is multiplied by the decays
between j and t; c is the product of a block's decays up to t.

```c
P = S * K';  Q1 = S * Q';  G = K * K';  H = K * Q';      // S 128 x 128; K, Q 16 x 128
M = b * inverse(I + (G with decays, j < t) * b);         // 16 x 16, in f32
D = (V - c * P) * M;                                     // 128 x 16: all d_t at once
O = c * Q1 + D * (H with decays, j <= t);                // 128 x 16: the outputs
S = c15 * S + (D with decays) * K;
```

All but M are products of halves on the matrix units ([gdn_xm.cl](../zero/kernels/gdn_xm.cl)). A thread keeps 16 rows
of a state in registers for the whole chunk: 32 heads x 8 threads = 256, every thread of the GPU in 256-register mode.
Each computes M itself, so none waits for another.

**Gain.** 10 -> 0.98 ms a layer, limited by the bus. Against a run in doubles the error is 0.05 - 0.07 %, no larger
after 4,096 tokens than after 16.

### Attention: eight neighbours, sixteen threads

**Problem.** Beyond 2,048 tokens each row reads its own 512 blocks of 4 keys, stored in tiles of 16 keys. The old
kernel read a tile if any row of a whole work-group needed it.

**Idea.** Neighbouring tokens choose alike: eight rows together need 820 - 1,060 of 5,300 tiles at ~80,000 tokens,
sixteen need 1,150 - 1,480. So each group of 8 rows gets a list of its tiles, and a team of 16 threads walks it, 64
keys a step ([attn_xm.cl](../zero/kernels/attn_xm.cl)):

```
 8 producers, one a query head:  K tiles -> scores -> weights --+
                                                                |  local memory, two buffers
 8 consumers, 32 of 256 dims:    V tiles -> weighted sums  <----+  one step behind
```

A loaded byte of V serves 64 rows: 8 heads x 8 tokens. The first version, where one thread did everything for its
rows, loaded V eight times and was no faster than the old kernel.

**Gain.** 27 -> 6.3 ms a layer at the start of a context, 77 - 88 -> 45 at 80,000 tokens.

### Choosing 512 of 20,000 without sorting

At 80,000 tokens each row scores 20,000 blocks and keeps the best 512. Only the cut is needed, not the order. Positive
halves compare like integers, so the kernel searches the cut in the bits: count the scores above 8 thresholds at once,
keep the interval that holds the 512th, divide it by 8 again. Starting from the two powers of two below the maximum
(2,048 steps), three rounds reach a step of 4, or 0.2 - 0.4 % of a score. The scores stay in the registers of a row's
threads ([qsa_xm.cl](../zero/kernels/qsa_xm.cl)). A histogram in local memory took 150 ms a chunk, this takes 81. With
int8 scoring: 465 -> 146 ms.

### Every part at a glance

One chunk from the start of a context (measured; the plain pipeline's numbers are in chapter 11):

| Part | Straightforward | Ours | ms |
|---|---|---|---|
| Experts | each pair loads its expert | sorted tiles, one scale a row, results in registers | 655 |
| Mixers | f32 streams, a launch a step | halves, cache blocking, add + norm + down in one | 294 |
| DeltaNet | token by token | rotated int8 products, 16 tokens solved at once | 326 |
| Attention | every row reads every key | a tile list per 8 rows, a team of 16 threads | 161 |
| Choice of key blocks | score in f32, sort | int8, counting | 31 |
| Rotating, decoding | none | makes one scale safe | 62 |
| n-gram layer, head | the same work | head for the last token only | 26 |

### Where the other 1.2 s go

```
 0.36 s   arithmetic at the units' peak
 0.71 s   the 72 GB the profiler counted, at 101 GB/s
 0.81 s   the larger of the two limits, launch by launch
 1.21 s   what those launches took
 1.56 s   with the launches whose traffic it does not count (gathering, combining, quantizing)
 1.58 s   the chunk
```

(First three computed, the rest measured.) So at least half of the time is a floor set by today's data flow. The
experts alone read 17.4 GB of weights a chunk and write 5.4 GB of outputs that the next launch reads back (computed).
Storing those outputs as int8 saved 168 MB a layer but no time; why was not found. The rest is lost in launches that
fill neither the bus nor the units.

### Remember

- One scale a row lets the matrix units add integers without a stop.
- Rotating both sides leaves the product unchanged and spreads outliers, so one scale is safe.
- Sort work by the data it needs, then multiply in tiles.
- A linear recurrence can be solved a block at a time: products plus a small triangular system.
- When arithmetic gets fast, activations become the traffic. Keep them in registers, fuse the passes.

### Check yourself

1. Why does decode not use the rotated int8 products?
2. Why blocks of 16 tokens in the DeltaNet, not 256?
3. A 64-token prompt runs at ~390 tokens/s, a 4,096-token one at over 2,200. Why?

<details><summary>Answers</summary>

1. With one token the bus is the limit, not arithmetic. Int8 copies would be more bytes than the file's 5-bit rows,
   and rotating adds work.
2. The triangular system grows with the square of the block, its inverse faster still, and that part runs in floats
   outside the matrix units. K, G, D and S must also fit in registers.
3. 64 tokens make 512 pairs over 256 experts, so most tiles hold a few tokens, and nearly the same weights are read
   for far fewer tokens: the bus is the limit again.

</details>

## 14. Memory and data layout

*After this chapter you can lay out weights, activations and a KV cache for a GPU thread, and say where 22.67 GiB go.*

### Rows side by side

A thread reads memory in **messages**: one instruction that fills registers, here 512 bytes. A kernel that computes 16
outputs wants the same 32 bytes of 16 rows. In the file a row of an expert's gate matrix is 8 superblocks x 136 =
1,088 bytes long, so those pieces lie far apart:

```
 as in the file                            turned: 16 rows interleaved

 row  0  |##..............|  1,088 bytes   dword 0 of rows 0 1 2 ... 15   64 bytes = 1 register
 row  1  |##..............|                dword 1 of rows 0 1 2 ... 15
  ...                                       ...
 row 15  |##..............|                dword 7 of rows 0 1 2 ... 15

 512 bytes = 16 cache misses               512 bytes = one contiguous block
 20 GB/s                                   90 - 109 GB/s
```

(Measured.) This is AoS -> AoSoA: a row is the struct, the group width is the SIMD width, and lane r works on row r.
The bytes are the same, only their order changes.

The file on the SSD stays as it is. After each read, `turn` in [expert_store.h](../zero/expert_store.h) transposes the
record in memory with AVX2, before the GPU sees it. Loading became 3 - 4 s longer; the experts of a chunk fell from
473 to 343 ms. The mixers' matrices and the DeltaNet's input matrices are turned at load too. `ARC_MOE_TURN=0` shows
the difference.

### Activations in tiles

What flows between two launches is stored in the shape the next one loads:

| Values | Layout, outermost first | A piece |
|---|---|---|
| int8 inputs of a dense product | [tokens / 32] [columns / 32] [32 tokens] [32] | 1 KB: 32 tokens' share of one step |
| the four streams, halves | [tokens / 16] [stream] [values / 16] [16 tokens] [16] | 512 bytes: one message |
| outputs of a dense product, halves | tiles of [16 tokens] [128 values] | 4 KB |

Before, each token's row was contiguous, and a tile's 32 rows of 4,096 bytes lay on 32 memory pages. After hours of
loading and freeing 22 GB, the same product took 3 - 4 times as long. Assumed, not proven: the memory was fragmented
into small pages, and the address translation missed on each row.

Storing halves instead of floats between the products raised prefill from 1,896 to 2,024 tokens/s, with the same KL.

### The KV cache

Keys and values are int8 with one scale a key, in tiles of 16 keys (10.4 KB a token over the 10 attention layers):

```
 K:  [head] [tile of 16 keys] [64 groups of 4 dims] [16 keys] [4 bytes]      4 KB a tile
 V:  [head] [tile of 16 keys] [256 dims] [16 keys]                           4 KB a tile
```

One register of K holds 4 dimensions of 16 keys, the form `dot` and `dpas` take.

The sparse attention chooses blocks of 4 keys, but whole tiles are read. At 80,000 tokens a decoded token uses about
2.2 of a tile's 4 blocks. Tiles of 4 keys would save up to 0.4 ms of ~29 a token (estimated). But prefill wants 16
keys side by side in a register, so it would become slower or need a second copy, and every reader of the cache would
change. Not tried.

### One allocation, many buffers

Every buffer between two launches is sized for a whole chunk. The experts' outputs alone get 4,096 x 8 x 2,048 x 4
bytes = 268 MB (computed). Most are alive for a few launches only, so they share memory: transient resource aliasing,
as in a frame graph. `pack_views` in [engine_alloc.h](../zero/engine_alloc.h) places them:

```
 offset 0                                                             end
 experts' outputs      |################################################|
 convolution's output  |##################|
 block A's output                         |############|
 experts' inner values                                 |###########|
 mixer, key-block and draft buffers    |###|####|##|###|     (beside each other, near offset 0)
```

(Sizes not to scale.) Buffers that overlap here are never alive at the same time. Measured: 328 MB less, at chunks of
4,096 and 131,072 tokens allowed.

A frame graph knows lifetimes because passes declare them. Here they are measured: a trace lists every launch's
buffers, and [buf_liveness.ps1](../bench/buf_liveness.ps1) computes the span from first write to last read. The result
holds only for the traced configuration, and the compiler checks nothing: one new kernel that reads an old buffer too
late gets other data, without an error. So after every merge [buf_pack_check.ps1](../bench/buf_pack_check.ps1)
compares the logits with sharing on and off, bit for bit, and searches new traces for overlaps.

### The memory plan

A server with 131,072 tokens allowed:

| | GiB | |
|---|---|---|
| Experts: 10,496 slots of 1.7 MB | 16.77 | measured |
| Dense weights, output head included | 2.0 | computed from the file |
| KV cache | 1.3 | computed |
| DeltaNet states | 0.06 | computed |
| Work buffers, draft block, extra copies of weights | ~2.5 | the remainder |
| **All** | **22.67** | measured |

The expert **slots** are a streaming pool, like a texture cache: each holds one expert, and a table on the GPU gives
its address. Here every expert fits, so nothing is streamed. A longer context takes memory from the pool, and then
missing experts come from RAM or the SSD. So memory can matter more than a faster kernel: smaller dense matrices cut a
token from 30.2 to 29.0 ms, but needed 0.42 GB more for their prefill form. At 80,000 tokens 1 % of the experts no
longer fitted, and prefill fell from 1,252 to 1,087 tokens/s. The idea was dropped.

### Deep dive: latency or bus?

Bytes in flight = bandwidth x latency. For 101 GB/s at 400 ns that is 40 KB (computed). If each of the 512 threads
waits for one 64-byte line, 32 KB are in flight, and latency sets the speed. With one 512-byte message each it is 256
KB, and the bus sets the speed. So large messages hide latency. Pages follow the same rule: on an older Arc laptop,
scattered 256-byte reads over more than 1 GiB gave 21 GB/s, contiguous pieces of 4 KB and more the full 75. The L2
helps only with data read more than once. Decode reads each weight once a token, 2.2 GB in all, so no blocking can
help it. A prefill mixer reads its weights once for each of 64 tiles, so blocking pays there (chapter 13).

### Remember

- Choose the layout from the message: what one thread loads together must lie together.
- Interleave 16 rows, because a register has 16 lanes. Four to five times the bandwidth, for the same bytes.
- Convert at load, in memory. Leave the file alone.
- Aliased buffers need a check that runs after every merge.
- In long contexts, memory saved becomes expert slots, and slots are speed.

### Check yourself

1. Turning costs decode nothing in extra bytes. Why would interleaving 64 rows not be better still?
2. Someone adds a statistics kernel that reads the convolution's output at the end of a layer. What happens?
3. Why does the KV cache matter less for the memory plan than in a model with 40 attention layers?

<details><summary>Answers</summary>

1. A message of 512 bytes would then hold 2 dwords of each row instead of 8, for 64 outputs. The thread would need
   four times the registers for its sums, and the read is already one contiguous block.
2. The experts' outputs lie over it by then, so the statistics are wrong. The logits stay right, so the bitwise
   comparison passes; only the trace check finds it.
3. Only 10 layers keep keys and values. The other 30 have states of fixed size, 63 MB in all. With 40 attention layers
   it would be 5.1 GiB.

</details>

## 15. Drafting: several tokens a pass

*After this chapter you can explain how the model checks three guessed tokens in 1.6 times the time of one, and why
guessing does not change what it writes.*

### Four rows at 1.6 times the price

Most of a token's bytes are weights that every token needs. A pass over 4 tokens, 4 **rows**, reads those once:

| Weights read | 1 row | 4 rows |
|---|---|---|
| Dense matrices | 1,702 MB | 1,702 MB |
| Experts, 8 a layer and row | 545 MB | 2,180 MB if all differ; ~1,570 measured over real checks |
| Time (measured) | 27 - 28 ms | 43 - 45 ms |

That is 11 ms a row. But a pass needs its tokens at the start, and token 2 is the result of the pass over token 1. The
way out is a CPU's: predict the branch, run ahead, discard the work if the guess was wrong.

### The loop

1. **Draft.** The draft block (chapter 9) guesses up to 3 tokens, each from the one before. It stops when it gives its
   last guess less than 50 %.
2. **Verify.** One pass of the model over the last chosen token and the drafts. Row i yields the model's own choice
   for what follows row i.
3. **Accept** the drafts up to the first that differs from the model's choice. That choice is the next token.
4. **Roll back** what the rejected rows changed.

```
 row in the pass         "for"        " ("         "int"        " j"
 the model's choice      " ("         "int"        " i"         ...
                          |            |            |            |
 the next draft was      " ("  ok     "int"  ok    " j"  no     unused: it followed a wrong token

 result: " (", "int", " i" = 3 tokens from one pass, two drafts and the model's own correction
```

(Invented example.) With no draft accepted, a pass still yields one token.

### Why the text does not change

Take greedy choice, always the best token. A row sees only the tokens up to itself. Row 0 holds a right token, so its
choice is what plain decode would choose. If draft 1 equals it, row 1 holds a right token too, and so on. At the first
mismatch every row before was right, so the correction is right as well.

With sampling, the token is drawn from the row's own probabilities first; a draft is kept only if it is that token.

### What it gains

Four texts of 400 tokens (measured): 46.95 ms a step, 61 % of the drafts accepted, 54.6 tokens/s; so 2.56 tokens a
step.

```
 with drafts   2.56 tokens / 46.95 ms = 54.6 tokens/s
 plain         1    token  / 27.2  ms = 36.8 tokens/s         gain: 1.48 times
 break-even    46.95 / 27.2 = 1.73 tokens a step              = 24 % of three drafts accepted
```

After 80,000 tokens: 54.1 against 34.2.

Drafting took ~4 ms a step (measured, earlier build). Each guess needs scores from the head, so drafts score
only 49,152 of the 248,320 tokens: the common ones and the control tokens. One C++ text went from 35 to 42 tokens/s,
with 83.4 % accepted instead of 84.3. A rare token is never guessed, but the model still writes it: verifying uses the
whole head. So do drafts while over 8 % of recent text lies outside the cut, as in Chinese.

### Rolling back

| What the pass changed | How it is undone |
|---|---|
| KV cache | the position moves back; the next pass overwrites the rows |
| DeltaNet states | the rows' updates wait in the journal (chapter 12); the rejected are dropped |
| The convolutions' last inputs, the newest key block | small copies from before the pass, brought forward by the accepted rows |

Before the journal, a rejected draft meant running the recurrence again: ~1 ms a step.

### When it does not pay

- **Text that is hard to guess**, below the 24 %; high temperatures push towards it. Five texts had 43 - 83 %.
- **Experts on the SSD.** Every row brings its own. Flash Next, a larger model of the same design, gained nothing from
  its first drafter for that reason.

### Same model, different rounding

Passes of 1 and 4 rows run different kernels: for one row the DeltaNet's a and b are computed in halves, for four in
int8. The last digits differ, and where two tokens are almost equally likely, the texts part. Noise of one part in ten
million on the DeltaNet's outputs gave a KL of 0.03 at single tokens (measured), because an expert or key block at the
edge of the choice flips. Neither text is wrong, but "same text with and without drafts" cannot be the test for a
fault (chapter 16).

### Remember

- Rows share the dense weights, not the experts: 4 rows cost 1.6 times one.
- Accept the longest right prefix; the model's correction comes free.
- Drafts change the speed, not the text, up to rounding at near-ties.
- Below 1.73 tokens a step, drafting loses.

### Check yourself

1. Every draft is accepted. How fast is decode?
2. Why stop at 3 drafts?

<details><summary>Answers</summary>

1. 4 tokens in 46.95 ms: 85 tokens/s.
2. One more costs ~6.5 ms, 5.2 to verify and 1.3 to draft; a token now costs 18 ms. So over 35 % of them must be right,
   and one is right only if all before it are: at 75 % each, 32 %.

</details>

---

# Part IV. The craft

## 16. Measuring, proving, failing

*After this chapter you can tell a 1 % gain from noise, and a wrong result from a harmless one.*

### Measuring

| Method | Good for | Where it misleads |
|---|---|---|
| Whole runs, A B B A | final numbers; the order cancels slow drift (heat) | runs differ by 3 % |
| Settings in turn, token by token in one run | 1 % gains: two equal settings differ by 0.04 % over 80 tokens each | settings that leave work behind for the next token |
| Profiler, an event on each launch | long launches | adds up to 6 us a launch and empties the L2: small launches look far too slow |
| Timeline written by the kernels | gaps, stragglers, idle time | counts GPU clocks, and the clock changes |

An example for the second row: the list of waiting state updates (chapter 12) seemed to gain 3.5 % when switched at
every token. But each switch back made the old way pay for clearing the list. In blocks of 6 - 8 tokens, the first not
counted: 2.2 %.

For the **timeline**, every thread writes the GPU's clock into a buffer when it starts and ends. It showed 752
launches, 1.67 ms of gaps between them, and a GPU idle for 0.4 - 0.7 ms between two tokens.

As the laptop warmed up, the GPU fell from 1.95 to 1.55 GHz, while a token stayed at 27.6 - 28.5 ms. So decode waits
for memory, not for the clock.

### Look before you guess

- **Guess**: a token loses 7 - 8 ms at the borders of its ~700 launches, 6 - 10 us each. **Test**: an empty launch
  costs 1.1 us. Most of the loss lay inside the launches, waiting for their own loads.
- **Expectation**: a mixer's product reads 70 MB. **Hardware counter**: 116 MB. Its weights fell out of the L2
  (chapter 13).
- **Puzzle**: a new attention kernel was no faster than the old one. **Counters and stall samples**: V was read 8
  times, and a division by a variable, ~32 instructions, sat in the inner loop.

Disassembly shows the rest: spilled registers, loops not unrolled, loads that wait for each other.

### Proving

**Bit for bit.** If a change should not alter results, dump the logits before and after (`runz --dump-logits`) and
compare the files. One different bit is a finding. So split a change into a part that keeps the bits and a part that
does not.

**KL.** If rounding changes, compare distributions (chapter 3). Fast mode is held against precise mode: above 0.02 the
cause must be found, 0.05 is never allowed.

The mean KL is noisier than it looks. When two experts are almost tied, a change of 1 in 10,000,000 decides which one
runs. The same old code on the same 800 tokens, with only the last bit of some scales flipped at random (measured):

| | Mean KL | Without the 10 largest tokens | Largest token |
|---|---|---|---|
| old code | 0.00556 | 0.00396 | 0.38 |
| last bits flipped, three seeds | 0.00695, 0.00510, 0.00537 | 0.00394, 0.00384, 0.00386 | 1.22, 0.31, 0.33 |
| all new kernels | 0.00667 | 0.00399 | 0.85 |

Chance moves the mean by +-20 %, the mean without the ten largest by +-3 %. The new kernels' rise lay in two of 800
tokens: chance too. Without the noise runs, saying so would have been an excuse.

### Three real bugs

**The NaN rows.** On C++ source the new prefill attention had a KL of 0.0233, the old one 0.0172. "This text reacts to
any small change" was the first answer, and it was wrong. Listed by position, the KL was fine up to token 5,632 and
two to three times worse after it. A row's running maximum started at -1e30, which also marks a hidden key, so a row
that saw no key in its first four tiles got infinite weights, then NaN. *Lesson: look at errors by position. An
assumed cause is not an answer.*

**Mixed-up chunks.** To save a pass, the next mixer adds a block's output to the streams. The command-line tool ran
long prompts layer by layer, two chunks in turn, so the next mixer belonged to the other chunk. A token that should
have had 73 % got 18 %. *Lesson: deferred work needs an owner. Compute the same thing in two ways, here whole and in
pieces.*

**Mixers of 5 - 8 rows.** 512 pieces of work were launched as 8 groups of 64 threads. From 5 rows on the kernel uses
256 registers, a group has 32 threads, and half of the outputs were never written. Generation has 1 - 4 rows; the
fault surfaced when a prompt ended in a piece of 5 - 8 tokens. The warm-up ran these sizes, but nothing looked at the
results. *Lesson: compute group counts from the work, and test every size at which the code changes shape.*

### The GPU that gets lost

A kernel that hangs or touches unmapped memory costs the process its GPU: Windows resets it. Some losses were our own
faults, such as a buffer sized for its first use only. Six on 2026-12-26 are **unexplained**. Three came while kernels
were being compiled, three did not. Little free RAM alone does not do it: 64 other runs, down to 2 MB free, lost
nothing. The cause is open.

What limits the damage ([gpu-failsafe.md](gpu-failsafe.md)):

- a wait limit, on in every test run, that names the last kernel and ends the process;
- a marker file after a hang or loss: no more GPU work until the computer restarts;
- [gpu_guard.ps1](../bench/gpu_guard.ps1), which gives every test a time limit;
- guard zones behind every buffer (`ARC_REDZONE`), checked for writes past the end.

### Ten rules

1. Compute the floor first: bytes / bandwidth, operations / peak.
2. Measure the hardware yourself, with small programs.
3. Change one thing at a time; measure old and new in turn.
4. Distrust the profiler for launches under 10 us.
5. When a kernel falls short, read counters before writing another variant.
6. Fix the data's layout before the arithmetic.
7. Test an idea's accuracy with slow code first.
8. Keep a slow, simple reference; compare bit for bit where possible.
9. Run a new kernel alone first: smallest and largest sizes, and masks that hide everything.
10. Write down what failed, how it was tested, and whether its cause is known.

### Remember

- Noise has a size. Measure it before you interpret a difference.
- Averages hide faults that begin at one position.
- Two builds that agree can both be wrong.

### Check yourself

1. Build B is 2 % faster than A, one run each, A first. What do you know?
2. A change gives identical logits for one chunk of 4,096 tokens. Which of the three bugs could it still have?

<details><summary>Answers</summary>

1. Nothing: runs differ by 3 %, and the order may favour one. Run A B B A, or switch within one run.
2. All three. The first needs hidden keys, the second two chunks, the third a pass of 5 - 8 rows.

</details>

---

## Appendix A. Glossary

| Term | Meaning | Chapter |
|---|---|---|
| activation | a value that flows through the model, as opposed to a weight | 3 |
| block, superblock | 32 weights with a scale; 256 weights with their scales, the unit of the file's 4- to 6-bit formats | 3 |
| chunk | up to 4,096 prompt tokens given to the GPU at once | 13 |
| context | all tokens the model has seen in this conversation | 1 |
| decode | generating tokens, one or a few at a time | 1, 12 |
| DeltaNet | the block that keeps a fixed-size state instead of all earlier tokens | 7 |
| `dpas` | the matrix units' instruction: 8 rows x 16 lanes x 32 int8 products | 2 |
| expert | one of 256 small feed-forward networks of a layer; 8 are used for a token | 8 |
| GEMV, GEMM | matrix times vector; matrix times many vectors | 1 |
| halves | 16-bit floats (f16) | 3 |
| KL | how far two next-token distributions are apart; 0 = the same | 3, 16 |
| KV cache | the keys and values of all earlier tokens | 6 |
| launch | one dispatch of a kernel | 2 |
| logits | the model's score for each token of the vocabulary | 1 |
| mixer | makes one vector out of the four residual streams before each block | 5 |
| MTP | the model's own draft block ("multi-token prediction") | 9, 15 |
| prefill | reading a prompt | 1, 13 |
| QSA | Qwen4's sparse attention: the best 512 blocks of 4 keys | 6 |
| residual stream | the running vector every block adds to; Qwen4 has four | 5 |
| router | the small product that picks a token's experts | 8 |
| SLM | shared local memory = `groupshared` | 2 |
| softmax | turns scores into weights that sum to 1 | 1 |
| state | the DeltaNet's 128 x 128 matrix per head | 7 |
| sub-group | 16 work-items that run as one hardware thread = a wave | 2 |
| turned | 16 rows of a matrix stored side by side | 14 |
| XMX | Intel's matrix units | 2 |

## Appendix B. Where to look in the code

| Topic | Files |
|---|---|
| One pass through the model | [engine.h](../zero/engine.h) (`forward`, `run_layer`) |
| Mixers, n-gram layer, key-block choice | [engine_flashnext.h](../zero/engine_flashnext.h), [engine_hc_xm.h](../zero/xe2/engine_hc_xm.h), [hc_xm.cl](../zero/kernels/hc_xm.cl), [qsa_xm.cl](../zero/kernels/qsa_xm.cl) |
| DeltaNet | [engine_qwen.h](../zero/engine_qwen.h), [gdn_xm.cl](../zero/kernels/gdn_xm.cl) (chunks), [gdn_lz.cl](../zero/kernels/gdn_lz.cl) (1 - 4 rows) |
| Attention | [engine_attn_xm.h](../zero/xe2/engine_attn_xm.h), [attn_xm.cl](../zero/kernels/attn_xm.cl) (chunks), [ops_attn.cl](../zero/kernels/ops_attn.cl) |
| Experts | [engine_moe.h](../zero/engine_moe.h), [engine_moe_xm.h](../zero/xe2/engine_moe_xm.h), [moe_xm.cl](../zero/kernels/moe_xm.cl), [xcache.h](../zero/xcache.h) |
| Dense products | [layer.h](../zero/gemm/layer.h) (which kernel), [dense_tm.cl](../zero/kernels/dense_tm.cl), [gemm_xt.cl](../zero/kernels/gemm_xt.cl), [gemm_xw.cl](../zero/kernels/gemm_xw.cl) |
| Head, drafts | [head_q.cl](../zero/kernels/head_q.cl), [engine_drafters.h](../zero/engine_drafters.h), [mtp_generation.h](../zero/mtp_generation.h) |
| Level Zero layer, kernel cache | [clrt.h](../zero/clrt.h) |
| The plain pipeline, as a reference | [ref_forward.cpp](../tools/ref_forward.cpp) |

The work behind chapters 12 - 16, with every measurement and every idea that failed: [qwen4-decode-log.md](qwen4-decode-log.md), [qwen4-xe2lpg-log.md](qwen4-xe2lpg-log.md), [qwen4-140v-report.md](qwen4-140v-report.md).
