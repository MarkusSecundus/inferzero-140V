# Qwen4 35B-A3B on the Arc 140V, one token at a time: work log from 2026-12-26, 17:10

`Qwen4-35B-A3B-UD-IQ4_XS`, fast mode, Xe2-LPG (8 cores, 64 EUs, 512 hardware threads at 128 registers, 8 MB L2, ~102 GB/s). The goal: plain generation from 33 tok/s towards 45, the
speed at which a token's 2,247 MB alone could be read, without losing quality. The night before: `docs/qwen4-xe2lpg-log.md`.

Findings are written down as they are made, with how they were tested, what is proven and what is only assumed. Times "in turn" are measured with the settings changing from token to token
within one run (`ab.sh`, below), the only way found to see 1 % here: whole runs differ by 3 %.

## Where a token's time goes (17:06, `--bench-pp 512 --n 128 --prof-gen`, `ARC_LAUNCH_STATS=1`)

29.9 ms a token, 760 launches, 2,247 MB = 22.2 ms at 101 GB/s. Lost, by kind of launch (its time less its bytes at 101 GB/s):

| Launches | Lost, ms | Launches a token |
|---|---|---|
| Mixers: down 0.65, up 0.81, quantizing 0.65 | 2.1 | 243 |
| Small steps that read next to nothing: attention's inputs 0.34, choice of experts 0.30, attention 0.30, convolution 0.28, a / b 0.25, combining the experts 0.22, gated norm 0.18, choice of key blocks 0.19, others 0.3 | 2.3 | ~250 |
| Experts: gate / up 0.53, down 0.54 | 1.1 | 80 |
| Shared expert 0.47 and router 0.34 | 0.8 | 80 |
| Dense products | 0.65 | 80 |
| DeltaNet's recurrence | 0.3 | 30 |

A drafted step: drafting 3.8 ms, checking 44.6 (995 launches, 3,273 MB = 32.4 ms), rolling back 1.1, for 2.82 tokens.

## Finding 1: weights fetched ahead beside small steps (17:20)

**The idea.** Weights never change, so asking for them early can break nothing and changes no bit. While small steps run, or a launch waits for the one before it, memory is idle; the next big
matrix could already be on its way into the L2 cache.

**How launches overlap.** The main command list is in order: each launch waits for the one before. A second immediate command list on the same queue has an order of its own, so nothing in the main
list waits for its launches (`zrt::launch_ahead`, `zero/kernels/ahead.cl`: a thread sends 1 KB prefetch messages, to L2 only, and ends).

**What a small test says** (`pfb.cpp`; wall times without events, since events make the driver empty the L2 between launches; microseconds for one step):

| Arithmetic on 256 of the 512 threads, then a read of 2 MB | us |
|---|---|
| Work alone / read alone | 60.4 / 21.0 |
| Work, read | 81.2 |
| Prefetch launched BEFORE the work, work, read | 101.4 |
| Work, prefetch launched right AFTER it (beside it), read | **64.6** |

- The read then costs 4 us instead of 21: the data is there. With 13 us of work and 1 MB: 24.2 -> 17.3.
- **Beside work on all 512 threads it gains nothing** (123.2 -> 121.8): a prefetch thread finds no free slot until the work ends. Placed before such work it takes slots from it.
- **Inside a kernel on all threads**, each thread asking for its 2 KB first thing: 1 MB saves 12 of 14 us if the work is longer than the fetch (100 us), 6 of 12 beside 21 us of work. As the last
  thing a thread does it gains nothing: the launch is not over before its prefetches are.
- L2 only and L1 + L2 are equal; L1 only is much worse than no prefetch. 4 KB a thread is a little worse than 16 - 64.
- Reading 1 MB a second time takes 2.7 us instead of 10.8: the L2 keeps data across launches.

**First try in the engine** (before the mixers, whose kernels use all threads, i.e. the worst place): 33.6 -> 33.2 / 32.6 tok/s with small / large amounts. Text the same.

**Second try** (after the small steps, 17:23): each point gains 0.3 - 0.4 % at most, some lose (3 MB beside the DeltaNet's steps +0.9 %). Why so little: finding 2 - the small steps are far shorter
than the profile says, so there is little to hide a fetch behind.

## How to measure here

- **In turn, token by token** (`ARC_AB="A=1|A=2|.."`, a development switch; `ab.sh`): the settings change from token to token, forth and back; the middle three fifths of each one's times. Two equal
  settings differ by 0.04 % with 80 tokens each. Runs one after the other differ by 3 %.
- **What a launch really costs**: `ARC_DUP=name` runs it twice (its cost with its data in the cache), `ARC_DUP=name:-1` leaves it out (its whole cost in place; the text is garbage then, so with
  `--bench-pp`, which has no end of text). The profile (`--prof-gen`) puts an event on each launch, which adds up to 6 us to each and empties the L2: **its times for small launches are wrong.**

## Finding 2: what each step really costs (17:33, left out in turn, 54 - 60 tokens each, +-0.1 ms)

| Step | Launches | ms a token | its bytes at 101 GB/s | Lost | Again with its data cached, us a launch |
|---|---|---|---|---|---|
| mixer down (`hx1_down`) | 81 | 2.57 | 1.93 | 0.64 | 8 |
| mixer up (`hx1_up`) | 81 | 3.0 (median; mean 3.7) | 1.50 | 1.5 | - |
| mixer quantizing (`hx1_quant`) | 82 | 0.76 | 0 | 0.76 | 2.2 |
| q / k / v / z of the DeltaNet (`dt_mv`) | 30 | 5.68 | 5.15 | 0.53 | 163 (17 MB do not fit) |
| a / b | 30 | 0.20 | 0.04 | 0.16 | 0 |
| convolution | 30 | 0.29 | 0 | 0.29 | - |
| recurrence | 30 | 1.61 | 1.26 | 0.35 | - |
| gated norm | 30 | 0.05 | 0 | 0.05 | 0 |
| DeltaNet's output | 30 | 2.87 | 2.65 | 0.22 | 50 |
| router + shared gate / up | 40 | 1.51 | 1.22 | 0.29 | 14 |
| experts gate / up | 40 | 3.91 | 3.55 | 0.36 | 56 |
| experts down | 40 | 1.92 | 1.89 | 0.03 | 19 |
| shared down | 40 | 0.51 | 0.44 | 0.07 | 6 |
| combining the experts | 40 | 0.15 | 0 | 0.15 | 1 |
| choice of experts | 40 | - | 0 | - | 1 - 2 |
| q / k / v of the attention | 10 | 2.12 | 1.99 | 0.13 | - |
| the attention's inputs (`attn_prep`) | 10 | 0.42 | 0 | 0.42 | 20 |
| choice of key blocks, its product (`qsa_ix`) | 10 | 0.45 | 0.14 | 0.31 | 0 |
| attention | 10 | 0.52 | 0.06 | 0.46 | 20 |
| attention's output | 10 | 1.09 | 0.88 | 0.20 | 41 |
| head | 4 | 1.52 | 1.37 | 0.14 | - |

They add up to ~31 ms against 30.4 - 30.9 for a token in those runs. So the mixers lose 2.9 ms (36 us each of 78), the attention's small steps 1.2 (120 us a layer), the DeltaNet's 0.85.
What was believed the night before, that the time is lost at the borders of ~700 launches, is wrong: an empty launch costs 1.4 - 1.8 us.

## Finding 3: switching between 128 and 256 registers a thread (17:27)

Launches of both kinds in turn cost 1.3 - 3.2 us more each than launches of one kind (`pfb.cpp`: 1.4 -> 4.6 us in one run, 1.8 -> 3.1 in another). The L2 keeps its data across a switch. A token switches 300
times of 755 launches: `moe_route1` and `moe_combine` are built with 256 registers for no reason of their own (160 of the switches), then `dt_mv`, `gdn_recur`, `attn_dsplit`.

## GPU hang, 17:39 (my measuring code)

A build of `hx1_down` / `hx1_up` / `hx1_quant` / `dt_mv` that wrote each thread's clock (`%tsc`) and an atomic counter to a buffer given by its raw address (`-DTSL=<address>`) hung the GPU at the first
pass of 2 rows. No graphics reset in Windows' log. The kernels the model uses are not concerned.

- **Cause**: the address stood in the kernel as a constant. IGC marks a kernel for "indirect" access only when it reads an address from memory (three small kernels, `.ze_info`: a constant address and an
  address given as a number have no `indirect_stateless_count`, one read from a table has 1). Without the mark the driver ignores `zeKernelSetIndirectAccess` and does not make the buffer resident, so the
  GPU waits for a page that never comes. The mark is proven; that the driver goes by it is assumed (it fits, and nothing else in the machine code is unusual: no spills, right barriers and sizes).
- **Rule**: never a constant or by-value address in a kernel. A buffer is an argument, or its address comes from a table in a buffer (as the experts' `xaddr`), built with `-DXCACHE`.
- The measuring kernels take the buffer as an argument now (`-DTSL`, `TS_ARG`); checked in the compiled kernels, not run yet: the computer has to restart first.

## Next (17:45, before the restart)

1. The timeline of a token from inside the kernels: `ENVS="ARC_TSL=<file>" abs.sh "" 48`, then `tsl_show.pl <file>`. It should say where the 36 us a mixer go.
2. `moe_route1` and `moe_combine` with 128 registers (160 fewer switches a token, 0.2 - 0.5 ms; no other change).
3. Mixers, in this order: the quantizing step at the end of `hx1_up` (a work-group = 4 streams x 256 outputs, so a scale of 32 values is made inside it; the experts' one scale a row needs all 8 groups:
   take a scale each 256 values there); `hx1_down`'s 240 threads without work (272 pieces for 512 threads) ask for `hx1_up`'s weights; then both products in fewer launches.
4. The attention's small steps, 120 us lost a layer: `attn_prep` runs on 18 threads and takes 42 us, `qsa_ix` 45 us for 1.4 MB, the attention itself 52 us.
5. Fetching ahead beside what is still left of small steps (finding 1), once they are as short as they get.

## Finding 4: a mixer from inside (17:53, after the restart; every thread's clock, medians of 80 mixers; at 1,950 MHz)

| | us | its bytes at 101 GB/s |
|---|---|---|
| `hx1_down`: inputs made after 7 (5 - 14), last thread done | 27.4 | 23.8 |
| gap | 1.5 | |
| `hx1_up`: its input made after 8, weights there after 17 - 18, products 2.7, end | 21.7 | 17.5 |
| gap | 2.4 | |
| `hx1_quant` | 1.6 | 0 |
| gap to `dt_mv` (128 -> 256 registers) | 4.5 | |

A mixer loses ~15 us, not the 36 of finding 2: **leaving a launch out makes the others faster too** (assumed: less power used, higher clocks), so finding 2's costs are too high where a launch computes much.
`dt_mv` runs 172.9 us for 171.8 us of bytes: it is at the bus's limit.

## Finding 5: a whole token from inside (17:58; `ARC_TSL=file`, `tl.pl`: every thread's clock at the start and end of each kernel, put into the kernels' source automatically; two tokens)

28.59 ms on the GPU at 1,950 MHz; 29.0 from outside (0.4: the logits read, the next token given). 752 launches; the gaps between them 1.67 ms in all.

| Launch | n | ms a token | us each | Gap before | Tail (middle thread done to last) | MB a token (read + written) | Lost, ms |
|---|---|---|---|---|---|---|---|
| q / k / v / z (`dt_mv`) | 30 | 5.34 | 172.9 | 5.1 | 7.6 | 521 | 0.19 |
| experts gate / up | 40 | 3.68 | 90.5 | 1.5 | 6.6 | 359 | 0.13 |
| DeltaNet's output (`gemv`) + recurrence | 30 + 30 | 3.24 + 0.90 | 106.7 + 27.7 | 1.3, 2.2 | 41.7 | 268 + 127 | 0.23 |
| mixer down | 80 | 2.40 | 27.8 | 2.3 | 2.6 | 193 | 0.49 |
| experts down | 40 | 2.16 | 51.5 | 2.3 | 3.7 | 191 | 0.26 |
| attention's q / k / v (`gemv`) | 10 | 2.07 | 202.2 | 4.5 | 71.7 | 201 | 0.08 |
| mixer up | 80 | 1.85 | 22.0 | 1.2 | 0.5 | 150 | 0.37 |
| router + shared gate / up | 40 | 1.55 | 35.2 | 3.5 | 11.5 | 123 | 0.33 |
| head, coarse | 1 | 1.22 | 1,221 | 1.5 | 1.4 | 127 | 0 |
| attention's output | 10 | 0.93 | 91.5 | 1.3 | 31 | 89 | 0.04 |
| shared down | 40 | 0.67 | 15.6 | 1.0 | 1.0 | 45 | 0.22 |
| attention | 10 | 0.35 | 32.1 | 2.5 | 0.4 | 6 | 0.29 |
| mixer quantizing | 80 | 0.30 | 1.6 | 2.1 | 0.4 | 0 | 0.30 |
| attention's inputs | 10 | 0.28 | 25.9 | 1.6 | 0.4 (18 threads) | 0 | 0.28 |
| a / b | 30 | 0.22 | 5.9 | 1.5 | 0.4 | 4 | 0.18 |
| choice of experts | 40 | 0.22 | 3.6 | 1.9 | (1 thread) | 0 | 0.22 |
| key blocks' product | 10 | 0.21 | 17.5 | 3.0 | 6.3 | 14 | 0.07 |
| convolution | 30 | 0.19 | 4.6 | 1.8 | 0.5 | 0 | 0.19 |
| combining the experts | 40 | 0.15 | 1.7 | 2.0 | 0 | 0 | 0.15 |
| gated norm | 30 | 0.12 | 1.7 | 2.3 | 0.2 | 0 | 0.12 |
| the rest (n-gram layer, exact head, small ones) | ~30 | 0.6 | | | | 23 | 0.35 |

- **The floor**: ~2,440 MB a token with the DeltaNet's states (127 MB read and written), 24.2 ms at 101 GB/s: ~41 tok/s with the bytes of today, not 45. Lost: ~4.5 ms.
- The recurrence takes 27.7 us for 4.2 MB (153 GB/s): what it writes stays in the L2 at first and goes to memory during the output's product after it, which therefore looks slow (84 GB/s). Together they
  run at 98 GB/s.
- This table replaces findings 2 and 4 as the measure of where time goes.

**Why fetching ahead gained so little (18:02, the timeline with `ARC_AHEAD=1/1/2/4`):** the data arrives (the DeltaNet's output product 106.7 -> 88.0 us, the attention's 91.5 -> 62.2), but the step beside the
fetch gets slower (`gemm_ab` 5.9 -> 16.4 us, `attn_prep` 25.9 -> 55.1: its own loads queue behind the prefetches) and **the next launch of the main list still waits until the fetch is over** (gaps 2 - 5 -> 9 - 14 us).
`evb.cpp`: work, a prefetch of 2 MB beside it, work again: 35 us against 25 without the prefetch - the same with an in-order list, with barriers and with an event from each launch to the next. So a launch
that depends on anything waits for everything on the GPU (how the driver does it: not looked into). Conclusion: beside steps of 2 - 6 us there is nothing to gain; beside longer ones (`attn_prep` 26 us, the
attention 32) only as much as fits into them.
An empty launch: 1.06 us in an in-order list, 1.74 with barriers, 1.48 with events: the in-order list is the best of the three.

## Finding 6: launches that order themselves (18:10, `chn.cpp` / `chn.cl`; possible, not used so far)

**The idea.** No order from the driver at all: a kernel starts while the one before still runs, asks for its first weights, then waits until a counter says that every work-group before it is done; at its end
each group adds one. It only waits for launches given to the GPU before it, whose threads are all placed before its own, so it cannot wait for ever; every wait has a limit all the same (it worked: a first
version whose read of the counter the compiler had moved out of the loop gave up in ms, no hang).

- What it needs: the counter read with an uncached load in inline vISA (`lsc_load.ugm.uc.ca`; IGC moves its own built-in out of the loop); ONE thread a group asks and the others wait at the group's barrier (all
  512 asking: 9 us an empty launch); a fence before the signal of scope "local" (scope "tile" costs 8 us).
- Then an empty launch costs 1.2 us (in-order list 1.06 - 1.35), and from the last thread's end to the next launch's first thread going on it is 0.5 us.
- **But overlap gained nothing yet**: three steps of 2 us and a read of 8 MB 87 us against 85 in order. The timeline shows why: a core's load unit works off its requests in order. After 64 threads have asked for
  1 KB of weights each, whatever is asked for next (the counter, the inputs) comes ~5 us later: the first group goes on 0.5 us after the signal, the last one 5 us. **The same holds in today's kernels**:
  `hx1_up` and `hx1_down` have their inputs only after 7 - 8 us, because they ask for the weights first.
- A kernel that computes is slowed by waiting groups beside it (13 -> 19 us).
- Open: fewer early loads (256 KB in all is ~2.5 us of the bus), only as much as the wait takes; one kind of register mode for all (a switch waits for everything). Hoped for: ~1 us less a launch, ~0.7 ms a token,
  and the ends of the big launches overlapped. Confidence that something is in it: fair. Not a dead end; put behind the plan below, which has less risk.

## Plan (18:15), from finding 5's table: fewer steps that wait for each other

| Step | Today, us (with gap) x n | Change | Hoped for, ms |
|---|---|---|---|
| attention: inputs 27.5, key blocks' product 20.5, tail 1.9, attention 34.6, combine 5.9, gate 4.6 | 95 x 10 | more threads (they use 18 and 48 of 512), the product beside the inputs | 0.6 |
| mixer quantizing | 3.7 x 80 | at the end of `hx1_up` | 0.3 |
| choice of experts | 5.5 x 40 | a group of its own in the shared down's launch, which does not need it | 0.2 |
| combining the experts | 3.7 x 40 | at the end of the experts' down | 0.15 |
| a / b, convolution, gated norm | 7.4 + 6.4 + 4.0 x 30 | rows of the big product; its end; the recurrence's end | 0.5 |
| 256 registers for no reason | 160 switches | 128 | 0.1 - 0.3 |
| the DeltaNet's state in halves | 127 -> 64 MB | (changes the numbers a little: KL) | 0.6 |

**The GPU losses in this log (from 18:08 on) are very probably one fault of ours, found on 28 December: `docs/gpu-failsafe.md`, section 8.** What follows is what was thought at the time.

## GPU reset, 18:08 (a long prompt without the drafter; not today's work, being looked into)

`runz` on 80,000 tokens, chunks of 4,096, `--ctx 140000`, WITHOUT `--mtp`: device lost after ~20 s of prompt (Windows event 141, engine timeout), noticed in layer 2 after `moe_scatter`. The kernels of a prompt
chunk are those merged into gyro-s5 this morning; nothing changed today runs in one. What is different from every run before: without the MTP block the shared allocation (`ARC_BUF_PACK`) is off, so the
buffers lie apart, and 140,000 tokens are allowed. Assumed so far: a read or write past a buffer's end that finds other memory in the usual layout and none here (as the resets of 04:30 and 07:13). With the
drafter (the default of zero-pi) the same prompts ran many times. Test for after the restart: `ARC_REDZONE=64` (64 KB behind every buffer, checked for writes; a read past the end then hits no unmapped memory).
Another possible cause: only 0.33 GiB of RAM were free (23.0 GiB for the GPU).

**Added to the plan (18:20, found by reading):** deep in a context the choice of key blocks reads all pooled keys as floats (`qsa_score_rt`, `L.pk`: 128 floats a block of 4 tokens): at 80,000 tokens 10 MB a layer,
~100 MB a token = 1 ms that short benchmarks do not show. A prompt chunk makes int8 keys of them each time (`qs_keys`); kept as int8 beside the floats, a token would read a quarter: -0.75 ms at 80,000.

**What reading found (18:20).** An audit of the prompt kernels between the two places where the engine waits (experts, mixers, rotated products, DeltaNet, routing) found no access past a buffer's end in this
configuration. So the reset is not explained yet; short memory (0.33 GiB free) and the kernels outside that window are left. But it found another fault:

## Fault: long prompts in `runz` mixed up the chunks (since the mixers' halves of this morning, in gyro-s5)

With streamed experts `runz` takes a prompt of more than one chunk layer by layer, two chunks of 4,096 in turn inside a layer (`forward_layer_major`). The new mixers leave a block's output for the next mixer
to add (`hx_add`, `hx_due_`), and here the next mixer is the other chunk's: from layer 0 on each chunk got the other's expert outputs.

- **Who is concerned**: `runz` with a text of more than 4,096 tokens (also `--state-save` of one), Qwen4 and Flash Next. The server only where less than half of the experts are in memory
  (`kLayersShare`; it says "long prompts: layer by layer"): not Qwen4 (100 %), not Flash Next at 140,000 tokens (59 %).
- **Why no check saw it**: the KL runs give the text in chunks (`--perplexity`), the benchmarks are one chunk, `buf_pack_check.ps1` compares two runs with the same fault, and the comparison with the build
  before compared two builds that both had it.
- **Repair**: `run_layer` adds the output at once when several chunks take turns (`!hc_lfuse_seq_`). To prove after the restart: the logits of a 12,000-token prompt layer by layer = in chunks
  (`--feed-step 4096`), bit for bit. That comparison belongs into the checks.

## Written, not run yet (18:20)

| Switch | What | Launches less a token |
|---|---|---|
| `ARC_HC_QEND` | the mixer's quantizing at the end of `hx1_up` (`-DHX_QEND`: a work-group has 256 outputs of all four streams) | 80 |
| `ARC_MOE_SIDE` | choice of experts, their input and the shared expert's down projection side by side in one launch (`moe_side1`) | 40 |
| `ARC_GDN_ONE` | the a / b rows and the convolution in the DeltaNet's big product (`dt_mv -DDT_GDN`) | 60, and 30 register mode switches |
| `ARC_GDN_NORM_EPI=1` (exists) | the gated norm at the end of the recurrence | 30 |

## The chunk fault's repair proven (18:27)

12,000 tokens given whole = in pieces of 4,096, bit for bit, when the output is added in a step of its own in both (`ARC_HX_FLUSH=1`; by itself the server's way adds it inside the next mixer, which rounds a
little differently). The faulty way gave the next token 18 % where it is 73 %. `ARC_REDZONE=64`: no buffer written past its end in either.

## Three merged launches (18:31): 29.77 -> 29.00 ms a token in turn (-2.6 %, against a second copy of the base -2.1 %)

| | In turn | Results |
|---|---|---|
| `ARC_HC_QEND` | -1.2 % | bit for bit (24 tokens' logits) |
| `ARC_MOE_SIDE` | -0.5 % (within the noise of this run, +-0.5 %) | bit for bit |
| `ARC_GDN_ONE` | -1.0 % | KL 0.0009, same text: the a / b rows are multiplied as halves, not int8 |

572 launches a token instead of 752; gaps 1.67 -> 1.19 ms. The timeline: `dt_mv` with the convolution and a / b inside takes 182.7 us instead of 172.9, so of the 16 us of the two steps (with their gaps) 6 are
won. They were not empty: 139 KB of a / b weights, 330 KB of taps and history read and written = ~5 us of the bus.

## Finding 7: a token 80,000 tokens deep (18:34, 140,000 allowed; `deep.sh`): 31.38 ms, the attention's own steps 4.3 of them

| Step, 10 layers | us each | ms a token | Threads | |
|---|---|---|---|---|
| `qsa_select`: the best 512 of 20,000 blocks | 140 | 1.42 | 8 | latency |
| `qsa_score_rt`: the scores | 128 | 1.29 | 630 | 10.2 MB of pooled keys as floats, the bus's limit |
| `attn_decode` | 76 | 0.78 | 512 | ~2 MB; the last thread is done 32 us after the middle one |
| `attn_prep` | 28 | 0.33 | 18 | latency |
| `qsa_ix` | 17 | 0.22 | 640 | 1.4 MB |
| `qsa_tq`, `attn_combine`, `attn_gate_quant` | 7, 6, 2.5 | 0.20 | 5 - 256 | latency |

Everything else as at the start of a context. Benchmarks of short texts do not show this, and contexts of agents are long: the next target.

## GPU hang, 18:39: the second at 140,000 tokens with little memory free

The first start of the build with `ARC_QSA_XM1` (below), in the warm-up (`forward` of 3 rows at the start of a context, where the new kernels do not run yet: the choice of blocks is dense there), while many
kernels were being compiled. What the unexplained cases share: `--ctx 140000`, 23.0 - 23.3 GiB for the GPU, **0.33 - 0.40 GiB of RAM free** (at 16:55 the same settings had left 1.34). Two other runs with 0.33 free
went well. Assumed, not proven: Windows runs short of memory and takes pages the GPU is using (compiling in the same process needs several hundred MB more). Consequences:
- deep tests from now on with `--ctx 88000 --chunk 2048` (~1.1 GiB less), never at 140,000 tokens right after a kernel change;
- new kernels first in a program of their own against a CPU reference, then in the engine at a small context with all pass sizes, then deep;
- the engine itself should leave more RAM free (it counts Windows' video budget, not the free RAM): a point for the memory work in QUEUE.md.

## The choice of key blocks for small passes, `ARC_QSA_XM1` (18:53): 33.2 -> 30.8 ms a token at 80,000 tokens (-7 %, two pairs in turn: -6.9, -7.7)

The prompt's kernels (`qsa_xm.cl`) for passes of 1 - 8 rows: the pooled keys kept as int8 beside the floats (`pk8`, 132 bytes a block; 4.6 MB a layer at 140,000 tokens, 51 MB in all), a new block added when
one is complete (`qs_key1`), the queries written as int8 by `qsa_tq`; the choice by counting in registers with the list of tiles for `attn_decode` (`qs_select -DQS_LIST`).

| us a layer | Before | Now |
|---|---|---|
| scores | 128 | 28.9 (2.6 MB, the bus's limit) |
| choice and list | 140 (8 threads) | 17.3 (27 threads) |

- **Checked**: alone against the CPU (`qsb1.sh`: 6 context lengths x 6 pass sizes, scores within 0.6 %, 512 blocks, the list right, no buffer written past its end); in the engine the built-in list check
  (`ARC_ATTN_PLAN=qsl=2`); text at 80,000 tokens the same, KL 0.0012 against the old choice (14 tokens).
- To do: the floats are then only needed to make the int8 copy; without them the pooled keys would take 137 MB less at 140,000 tokens (the session files hold them).

**What is left of the attention at depth**: `attn_decode` 78 us a layer is the bus's limit: ~490 tiles of 16 keys x 8 KB x 2 heads, though only ~1 block of 4 keys in each is chosen. Keys and values stored by
blocks of 4 would need a quarter (-0.6 ms a token), but the prompt's attention wants its 16 keys side by side in a register: a second layout or slower prompts. Not tried.

## The DeltaNet's state no longer written back for every token, `ARC_GDN_LZ` (19:12)

A token changes a head's state by S <- a S + d k'. All 2.1 MB a layer have to be read for each token, but the updates (d, k, a) can wait in a list of up to 16, take part in the products, and go into the state
together (`gdn_lz.cl`, `gdn_lz.h`). The gated norm and its int8 rows are made in the same launch. Rejected drafts are taken back by dropping list entries: no second run of the recurrence (was ~1 ms a
step), no copies of its inputs, no write into `S_next`.

- **Speed**, in turn in blocks of 6 - 8 tokens (`ARC_AB_B`): plain 30.55 -> 29.87 ms (-2.2 %), a drafted step 51.35 -> 49.43 ms (-3.7 %). Changing the setting at every token had shown -3.5 and -5 %: too much, since
  each change back folds all layers' lists into their states, and the old way's tokens paid for it. Rule: settings that leave something behind need blocks, their first token not counted.
- A step alone: 22.9 us with an empty list, 28.2 with 12 waiting, ~50 with the fold (every 13th - 16th token).
- **Checked**: alone against the recurrence in doubles (`glb.sh`: 191 rows in passes of 1 - 4, rows taken back, 10 folds: state 1.2e-6 off, all int8 sums right, nothing written past a buffer's end); in the engine
  beside the old step, 700 layer steps: outputs 1e-7 off, not one int8 value different.
- Everything that reads or replaces the states folds or drops the list first: snapshots, saved conversations (two `save_state`s), prompt checkpoints, `keep_block`, `reset`, passes of more than 4 rows.

## Finding 8: how sensitive the model is to rounding (19:07)

The new step gave the same text but a KL of 0.03 at 2 of 24 tokens against the old one, though every layer's result was the same to seven digits. So the OLD step was run with noise of 1.5e-7 on its output scales, three
seeds: KL 0.003 - 0.031 at the same 5th token, 0.011 - 0.022 at the same 11th, 0.001 - 0.003 on average. **One part in ten million is enough**: where two experts or key blocks are almost equal, any difference
decides, and what follows is a little different. Consequences:
- a KL of up to ~0.003 on average over a few dozen tokens between two builds says nothing by itself; compare layer by layer, or with noise of the same size, before looking for a fault (or before calling it harmless);
- passes of one row and of several that do not round bit for bit alike (Flash Next's dense products, and Qwen4 with these switches on) give texts that part sooner or later without a fault in either. That is
  the likely answer to "why can text with drafts differ" on Flash Next; to prove there: the same noise test.

## The DeltaNet's waiting updates, 80,000 tokens deep (19:16)

31.02 -> 30.39 ms a token (-2.0 %, blocks of 8). The text parts at the 8th token, where two words were nearly tied (0.561 / 0.435 against 0.485 / 0.511). On fixed text (`st.sh`: 800 tokens of code after 4,095, one token a
pass; KL against precise mode) 0.0059 -> 0.0067, four rows a pass 0.0066 both ways. OPEN: whether 0.0059 -> 0.0067 is chance; the noise test of finding 8 on this text has to show it.

## A token from inside again (19:18), after the merged launches

| | GPU ms a token | launches |
|---|---|---|
| short context (start of the evening: 28.59) | 27.35 | 547 |
| 80,000 tokens deep | 29.55 | 568 |

Deep, an attention layer's steps in us: inputs 29.4 (18 threads), key product 17.8, queries 9.4 (5 threads), scores 29.1, choice 17.8 (27 threads), attention 74.2, combine 6.9, gate 2.4: 1.87 ms a token of 10 layers.

- **Inputs and queries**: one thread computes 32 powers, sines and cosines one after the other, the same angles in all ten layers. `ARC_ROPE_TAB` (one table a pass, bit-identical) existed since 2026-12-11 and was off on iGPUs only
  because the 125H showed little. Now on for Xe2-LPG, and the queries (`qsa_tq -DQSA_RT`) take their angles from it too. NOT RUN YET (`ARC_RT=0`, a development switch, turns both off). Hoped for: -0.28 ms.
- Below 4,096 tokens the attention runs in splits of 256 keys: 48 threads, 32 us a layer. Shorter splits there (a rule of the position alone, so drafts keep the same values): up to -0.2 ms, short contexts only.
- Attention deep: ~2.2 of the 4 blocks of a 16-key tile are chosen, whole tiles are read. A cache in blocks of 4 keys would save up to ~0.4 ms; every reader of the cache would change. Not tried.

## GPU lost, 19:29 (warm-up, 88,000 tokens allowed, my new switch OFF)

`runz --mtp`, a pass of 8 rows, layer 1, last launch `gemv_mt`; Windows event 141 at once after the last compiled kernel was written (19:29:50.9). ~18 kernels had been compiled in the 2 minutes before, 1.1 GiB of RAM free.
The run before it (19:22) only reached its time limit in the same compiling, no loss.

- **Pattern**: the three losses without an explanation (18:08, 18:39, 19:29) all came in runs that were compiling kernels with nearly no RAM free. (18:08: assumed, a set of options not run before.) None in runs with compiled
  kernels at 80,000 - 140,000 tokens, none in compiling runs at 8,192.
- **Not the compiler's own memory**: one build of the ops file takes 160 MB at most (measured with `ocloc`). The cause is still OPEN; ~45 builds in one process may keep memory (not measured).
- **My mistake**: the rule "small context with all pass sizes first" was not followed after the edit of `ops_flashnext.cl`; the short runs before had no `--mtp`, so ~45 kernels were left to compile in the deep run.
  Rule, sharper: after ANY change of a kernel file, `sm.sh` (`--mtp`, 8,192) until a run compiles nothing; only then a deep run.
- Each such build compiles all 89 kernels of the file (7.8 s) for the one that is used.

## One table of angles (`ARC_ROPE_TAB` on for Xe2-LPG, `qsa_tq -DQSA_RT`) (19:47)

Same bits at a short context (with the sparse attention forced) and in a drafted run. `attn_prep` 26 - 29 -> 3 - 4 us, plus one table launch of 3 - 5 us a pass. In turn (blocks of 8): short 28.53 -> 28.24 ms (-1.0 %), 80,000 tokens
deep 29.99 -> 29.64 (-1.1 %).

## Finding 9: between two tokens the GPU waited for the CPU (19:47, `ARC_STEP_LATE`)

The timeline of two tokens in a row shows the GPU idle for 388 us between them at a short context and 720 us at 80,000 tokens: 1.4 and 2.4 % of a token, more than any one kernel still loses. A clock on the CPU side (`ARC_HT=1`, medians):

| Before the first layer was given to the GPU | us | |
|---|---|---|
| the n-gram rows of the PLE layer (hash, rows of the mapped file, conversion) | 401 | now after layer 0 is given: the GPU has 0.7 ms of work there, the PLE layer (layer 1) alone reads them |
| the token's input row: 16 rows cleared, 1 filled | 45 | now 1 row: 17 |
| its copy: 512 KB | 96 | now 32 KB: 62 (mostly the first command after an idle queue) |

- The same bits with the 15 unused rows filled with NaN (`ARC_STEP_LATE=2`), plain and drafted: nobody reads them.
- In turn: short -1.35 %, deep -1.8 %. With the table of angles: **short 28.92 -> 28.24 ms (-2.3 %), 80,000 tokens deep 30.53 -> 29.64 (-2.9 %)**.
- Drafted steps: a check's uploads no longer wait for the GPU (they were blocking for 2 - 8 rows), nor does a draft's input row. Idle between the check and the next draft 725 -> 293 us, between drafts 157 - 281 -> 71 - 77, from the last
  draft to the check 331 -> 89: ~1 ms of ~48. (Most of the first number is `runz` alone: it read 4 rows of 248,320 logits a step and searched them; now it finds the largest on the GPU as the server does.) In turn -2.4 % and -0.3 % in
  two runs: too noisy, steps differ in rows.

**After the restart (19:38)**: the compiling run at 8,192 tokens with `--mtp`, 12 kernels, 1.0 - 1.5 GiB free: fine, the process grew by 135 MB. So compiling with little memory free does not by itself lose the GPU.

## Merged and shortened steps (20:25; all bit-identical unless noted)

How they were measured: `tl2.pl` on a timeline of two tokens in a row with different settings (`ARC_AB="A|B|A,X=1"`, so that tokens 40 and 41 differ): each launch's time in both, at the same clock. Good to ~10 us a token, far
below what the in-turn measurement sees (0.3 %).

| Change | Switch | GPU time a token | in turn |
|---|---|---|---|
| `moe_side1`: the shared down with 6 rows a thread, 384 threads, not 4 rows and 544: with more than 512 the last group waits for a free place | (`SHD_R`) | | -0.8 % (5: -0.8, -0.6, +0.2; 8: -0.6) |
| the experts' sum made at the end of their down projection (a work-group takes 256 rows of all eight experts); no `moe_combine` | `ARC_XM_COMB` | -0.1 ms | (in the noise) |
| attention below 4,096 tokens: pieces of 64 keys (128 from 2,048), up to 32 splits, not pieces of 256. KL 0.0005 | `ARC_DS_SHORT` | -0.21 ms | -0.6 % |

**Tried and dropped:**
- **Loads asked for earlier inside `moe_side1`** (its weights before its input): +0.1 - 0.2 %. Tested in turn twice. Cause (finding 1, assumed to be the same): the inputs then queue behind the weights. Dead end: high confidence.
- **The DeltaNet step's waiting updates fetched ahead** (before or after the state's loads): alone 26.3 -> 26.5 - 27.3 us with 8 waiting. The step is at 23 us for 21 us of data with an empty list. Dead end: high confidence.
- **`hx1_down`'s 240 idle threads fetch `hx1_up`'s weights** (1 - 7 KB each, up to all of them; same bits): 0.0 +- 0.1 % at every amount. The timeline shows the fetch works (`hx1_up` 21.9 -> 13.7 us) and `hx1_down` grows by as much:
  the bus is busy all through both, and `hx1_up` has ~6 us of its own that do not depend on its weights (its input from the first half's sums, a barrier, the products, the epilogue). Verified by timeline. What was not tried:
  making that input in `hx1_down` itself (needs all its groups' sums: the self-ordering of finding 6). Confidence that fetching alone cannot help: high.

## Finding 10: the GPU's clock falls, the speed does not (20:10)

The timeline counts GPU clock cycles. In runs within half an hour the same memory-bound steps took 1.00, 0.88, then 0.79 as many cycles: the GPU ran at ~1.95, 1.72 and 1.55 GHz, while a token took the same 27.6 - 28.5 ms. So nearly all of a
token waits for the memory, whose speed does not follow the GPU's clock. Consequences: compare timelines only within one run; time spent computing or starting launches weighs more when the GPU is warm.

## Three more small steps (20:33) and one that is not needed

- `hq_pick` (the head's candidates): one thread walked down a histogram of 1,024 bins, one memory access each; now 16 bins at a time from local memory. `ple_gate`: the four streams in a work-group each. The attention's combine and gate in one
  launch (`attn_comb_gate`, `ARC_COMB_GATE`). All bit-identical (24 tokens, short context, with and without the sparse attention).
- **Rows a thread of the generic products** (1, 2 or 4 up to 4,096 rows; same bits): 27.085 / 27.072 / 27.071 ms a token: no difference, removed. They run at the memory's limit however many threads there are. High confidence.
- A token is at **27.07 ms (36.9 tok/s)** here (`--bench-pp 512`, 750 tokens). Ceiling with today's weights: ~2,385 MB = 23.6 ms (42 tok/s); deep in a context ~41.

## GPU lost, 20:42: NOT while compiling, and with tonight's kernels off

`st.sh` (one token a pass on fixed text, 8,448 tokens allowed, 2.8 GiB of RAM free) with every new switch off and a noise test in the DeltaNet's old step: the scales read by the CPU, changed by 1.5e-7, written back, 30 times a token. After
165 s and ~3,300 tokens: device lost, Windows event 141, last kernel `gated_norm_quant`, layer 4, one row.

- **The pattern noted at 19:29 (compiling with little memory free) is wrong**: nothing was compiled here and memory was free. The kernels that ran are months old and ran many millions of times.
- What the four unexplained losses of tonight still have in common (18:08, 18:39, 19:29, 20:42): the GPU was given work after it had run dry, again and again: pauses of seconds while the CPU compiled, or ~100,000 short waits here. A fault
  of the driver or the hardware when it goes from idle to busy would fit. **Assumed, not tested.** Against it: ordinary generation goes idle once a token and has not failed.
- Resets Windows has on record (from its dump files' names): 13 Mar; 20 Nov (2); 23 Nov; 8 Dec; 16 Dec (3); 25 Dec (3); 26 Dec 04:30, 07:13, 10:10, 17:39, 18:08, 18:40, 19:29, 20:42. 04:30, 07:13, 10:10 and 17:39 were faults of our own code.
- Until it is understood: no test that makes the CPU wait for the GPU many times a token.

**The noise test so far** (KL against precise mode, 800 tokens): old code 0.00556; with noise 0.00601, 0.00563, 0.00588. Tonight's code gave 0.0067 (max 0.86 at one token, which alone is 0.0011 of the mean). So chance moves it by +-0.0003
in these three, and **the rise to 0.0067 is not explained yet**. Next: the KL position by position (`--ppl-list`), and the noise made by the GPU itself.

## What others report about such GPU losses (20:55, web search; the first item read at its source)

- **https://github.com/IGCIT/Intel-GPU-Community-Issue-Tracker-IGCIT/issues/1692** (26 Dec 2026, open, no answer by Intel): another Arc 140V laptop (Core Ultra 9 288V, Windows build 26300), 68 events `LiveKernelEvent 141` in two months from
  YouTube in Chrome alone: 28 with driver 9150, 18 with 9175 (the one here), 22 with 9261 (the newest, 11 Dec). Related there: #1681, 141 when a video starts (Arrow Lake), #1677 (Arc B390). So the event occurs on this chip and driver without any
  compute program, and the newest driver does not cure it for them. Whether ours is the same fault is not known.
- A second way it could reach us, not tested: another program's work (a browser's video) hangs, Windows resets the GPU, and our program loses its device whatever it runs.
- llama.cpp #18946 (Arc 140V, Windows, memory nearly full, Vulkan): a lost device among out-of-memory errors; no cause, no cure. Nothing found about a GPU going from idle to busy. A driver switch to turn off direct submission
  (`EnableDirectSubmission`): its name is not in the installed driver's files, so it cannot be tried here.

## The KL rise from 0.0056 to 0.0067 explained: chance (20:58)

800 tokens of code after 4,095, one token a pass, KL against precise mode, token by token (`--ppl-list`, `klpos.pl`). The noise: each DeltaNet output scale's LAST BIT up, down or left, by a kernel (`-DGL_NOISE`), the old code otherwise.

| | mean | without the 10 largest tokens | largest token |
|---|---|---|---|
| old code (twice: the same list) | 0.00556 | 0.00396 | 0.38 |
| old code, last bits flipped, seeds 1 / 2 / 3 | **0.00695** / 0.00510 / 0.00537 | 0.00394 / 0.00384 / 0.00386 | 1.22 / 0.31 / 0.33 |
| the choice of key blocks (`ARC_QSA_XM1`) alone | 0.00587 | 0.00382 | 0.50 |
| waiting updates (`ARC_GDN_LZ`) alone; the big product (`ARC_GDN_ONE`) alone | 0.00607; 0.00595 | 0.00383; 0.00409 | 0.71; 0.47 |
| all of tonight's changes | 0.00667 | 0.00399 | 0.85 |

- The whole rise lies in two of the 800 tokens, positions 4438 and 4133. Last bits alone move the first between 0.08 and 1.22, the second between 0.31 and 0.85. Without each run's ten largest tokens all rows are the same (0.0038 - 0.0041).
- So the changes cost no accuracy that can be told from rounding. For such comparisons: **the mean without the 10 largest tokens** is steady to +-3 %, the plain mean only to +-20 %.

## GPU lost again, 20:57 (the noise test, old code)

After 166 s, ~4,500 tokens in one process, 0.42 GiB of RAM free at the start. The marker's byte count belongs to the launch before the last one, so the program was inside the driver's call that takes a launch, or in the engine's answer to
"out of device memory" there (`zrt::oom_hook`, which shrinks the expert cache and waits first): the message is that wait's. Which of the two the log does not say; the engine now writes a line when the driver refuses a launch.
- The user: nothing else ran on the computer at any of the losses but the Claude app (~1 GB). So another program's hang (a browser's video) is ruled out.
- Left: too little memory (the driver cannot keep everything in place), or the driver itself. The corrected PCIe errors in Windows' log (WHEA 17, 31 at each start of the computer, the SSD's link) come at no loss's time.
- From now on: the free RAM and the program's memory recorded every 2 s beside every GPU run, and runs of under ~100 s: both losses in plain generation came after 165 s in one process, none in the ~150 shorter runs.
- Corrected (21:00): Steam starts with the computer and was running at 20:57 at least (7 helper processes, 0.7 GB, with graphics access). 23.2 of 31.5 GiB are free before a run, the engine takes 21.5 - 23. So another program is not ruled out,
  and the memory is tighter than thought. Steam closed from the next round on.

## The switches of this round (21:02)

- `ARC_STEP1`: the launches merged or shortened for one token, a bit each (all on without it; 0: none). 1 a mixer's sum and quantizing in `hx1_up`; 2 `moe_side1`; 4 the experts' sum in `xm_dn1`; 8 the DeltaNet's a / b rows and convolution in its
  big product; 16 shorter pieces of keys below 4,096; 32 `attn_comb_gate`; 64 128 registers for two small kernels. In the entries above by their first names: `ARC_HC_QEND`, `ARC_MOE_SIDE`, `ARC_XM_COMB`, `ARC_GDN_ONE`, `ARC_DS_SHORT`,
  `ARC_COMB_GATE`, `ARC_SMALL_GRF`.
- `ARC_GDN_LZ` the DeltaNet's waiting updates; `ARC_QSA_XM1` the choice of key blocks for small passes (its int8 keys are made at load); `ARC_STEP_LATE` the n-gram rows looked up while the GPU works (2: a test, the unused rows NaN).
- Tests: `ARC_REDZONE=KB` guard zones behind every buffer; `ARC_PLAIN=1` with `runz --mtp`: its buffers and states, no drafts.
- The measuring tools (settings in turn from token to token `ARC_AB`, the timeline from inside the kernels `ARC_TSL`, the CPU's clock `ARC_HT`, the scripts) are not in the program: the tree that has them and the scripts are in
  `~/.inferzero/bench-states/qwen4/decode` (`dev_tree`, `scripts`).

## A hint on the GPU losses, from the settings (21:03; not tested)

The memory plan leaves `ARC_DRIVER_RESERVE_GB` to the driver: 1.2 GB until 2026-11-08, 0.5 since. Of the 20 resets Windows has on record here one is from before that day (13 March), 19 are from after it. That may as well come from the much heavier
testing since then. Raising it changes nothing for a short context (all experts fit either way), only for long ones, where the expert cache then gets smaller.

## The shared-buffer check failed first, for want of eyes (21:25)

`bench\buf_pack_check.ps1` said FAIL on both models (the logits were the same bits with the sharing on and off): `mtp_e_`, `qsa_qxp_`, `conv_out_` and `z_` looked in use all the time. None was; the check could not see it:
- `write_nowait` (the uploads without a wait) wrote nothing into the trace, so `mtp_e_` looked read and never written. It does now.
- `bench\buf_liveness.ps1` read argument lists wrongly where a macro holds more arguments (`DT_GARG`, `HX_QARG`, `XM_CARG`) or a list has two alternatives (`#ifdef .. #else`), and did not know the outputs of the new kernels. It expands such macros, takes the
  first alternative, and has the outputs in its list.
With the old recordings only `mtp_e_` was left; the check repeated with the new build: see below.

## Final checks (21:07 - 21:48, after a restart, Steam closed)

- **Bits**: with every new switch off (`ARC_STEP1=0,ARC_GDN_LZ=0,ARC_QSA_XM1=0`) 40 tokens' logits are those of gyro-s5's build; so is a prompt of 3,987 tokens in any case. The table of angles and the late n-gram rows: the same bits. New against old forms: KL
  0.0014 over 40 tokens. Inkling 2 0EDDF9E8 and Neutrino-2 0.00197 / 0.00188 as before.
- **KL against precise mode**, old forms -> new (in brackets without the 10 largest tokens): English documentation, 4,096 tokens in, 600 tokens: one a pass 0.0129 (0.0112) -> 0.0133 (0.0114), four 0.0136 (0.0117) -> 0.0140 (0.0118). C++ 36,864 tokens in,
  500 tokens: 0.0037 (0.0028) -> 0.0036 (0.0024), four 0.0040 (0.0026) -> 0.0037 (0.0026). Code at 4,096: above.
- **Shared buffers**: PASS on Flash Next Gyro-S and Qwen4 (runz at both chunk sizes, the server).
- **The server** (`srv3.ps1`: three rounds of A, A + a turn, B, drafts on): rounds 2 and 3 the same text in all three; the first A differs from the later ones (it is read from position 0, they from 13: other chunks), with the old forms too. This is the test
  of the waiting updates: every change of conversation saves and restores the states.
- A prompt of 11,940 tokens in `runz`, whole against in pieces: 76.2 / 77.6 % for the same next token (the output added in another place, so not the same bits); before the repair 18 %.
- **No GPU loss in 64 runs** (until 22:07), the longest 241 s, the lowest free RAM 2 MB (at 21:34:53). So little free memory alone does not lose the GPU. What else was different from before: Steam closed. Whether that matters is not tested.

**Final speeds (21:48 - 22:07)**, gyro-s5's build against the new one, A B B A with pauses of 15 s (deep plain: the new build with the old forms, whose bits are the same):

| | before | after |
|---|---|---|
| plain, short (`--bench-pp 512 --n 400`, median) | 29.2 / 29.2 ms | 27.1 / 27.3 ms (-7 %) |
| plain, 80,000 tokens deep, 300 tokens | 29.52 / 29.52 tok/s | 34.21 / 34.20 (+16 %) |
| drafted, 80,000 deep, 400 tokens | 46.1 / 47.1 | 54.0 / 54.2 (+16 %) |
| drafted, short, one request of 500 tokens | 54.8 / 58.6 | 55.4 / 55.2 (fewer drafts taken in this text: 63 against 69 %) |
| drafted, short, four texts of 400 tokens (code, story, review, code) | 51.8 | 54.6 (+5 %): 46.95 against 48.44 ms a pass, 61.2 against 59.9 % of the drafts taken |

Whether the drafts suffer: no. Over five texts the new forms had more drafts taken in four (82.9 / 79.0 %, 42.6 / 39.9, 64.2 / 58.4, 81.8 / 65.5) and fewer in one. The texts part at a near tie, and how many drafts are taken depends on the text.

## GPU lost, 22:16: the user's own start of the server (`zero-pi -Model UD-IQ4 -ctx 131072`)

The first loss outside the tests, with gyro-s5's new build. In the warm-up, a pass of 4 rows, layer 3, last launch `gemv_mt`, 75 s after the start; Windows event 141. Steam was not running (looked up 15 minutes later, the same Windows session it was closed in).

| Time | |
|---|---|
| 22:15:55 | loaded: 22.67 GiB for the GPU, 1.67 GiB of RAM free, 3.9 a second later |
| 22:16:03 - 22:16:58.8 | ten kernels compiled one after the other, ~6.1 s each, little for the GPU to do in between |
| 22:16:58.87 | the first launch after the tenth: the driver refuses it, "out of device memory" (the new log line) |
| 22:16:59.37 | the next wait: device lost |
| 22:17:04.6 | Windows files the report. After the other losses of the evening it came 5.6 - 6.8 s after the engine's last line: the same course |

- **The refusal does not show a lack of memory.** Intel's compute-runtime (its public source, read 2026-12-26, not the installed build) gives this error for every failed attempt to make memory resident, whatever Windows' reason, and "device lost" only once the GPU's
  fence carries the hang mark. A GPU already lost can therefore look like this. The free RAM was no lower than in good runs (1.6 - 2.0 GB for minutes, `memrec.txt`); it was not recorded beside this start.
- `TdrDelay` is 8 s on this laptop (registry). If the loss was a time-out, what hung was launched before 22:16:51.4, at least one compile earlier, and `gemv_mt` is only where it was noticed. If it was a memory fault, it can be any launch since. Which of the two: not known
  (Windows' dump needs administrator rights; not read).
- **Like 19:29**: the warm-up, passes of 2 - 8 rows, `gemv_mt` as the first launch after a compile. 18:39 was in the warm-up while compiling too. So three of the six losses came while kernels were compiled with 22 - 23 GiB loaded. The other three did not (18:08 open), so
  compiling is not the only way to it. Warm-ups that compile at 8,192 - 16,384 tokens (~1.4 GiB less) have not lost the GPU (21:46: 8 kernels, 2.8 GB free).
- **Steam is ruled out as a necessary cause.** The cause itself stays OPEN.

**Why anything was compiled at all: a fault, repaired.** Nine of the 44 kernel files in the main folder have CRLF line ends: they were checked out before `.gitattributes` said LF, and git does not rewrite a file that has not changed. The cache's key is the
hash of the text, and a kernel's text holds all parts before its own (`ops_attn_g.cl` and `ops_vit.cl` have CRLF), so the main folder built again what the tests in the worktree had built. Proof: each of the ten binaries has a twin, byte for byte the same,
made 20:28:17 - 20:29:29. `read_file` (`zero/clrt.h`) now reads CRLF as LF: all 44 files and all 11 joined parts are the same text from both folders (a check without the GPU). This takes away the ten compiles, not the cause of the loss.

Not tried: the warm-up before the expert cache is filled (~17 GiB more RAM free while compiling); kernels compiled alone (QUEUE.md), so that a pause is a fraction of a second; pauses of 6 s without compiling, to tell the pause from the compiler.

**Checked on the GPU after the restart (22:34 - 22:36)**, the server with the main folder's kernel files and the options `zero-pi` gives, every pass of a first start's warm-up (`srv4.ps1 -First`), one start each:

| Context | Ready after | Kernels compiled | Lowest free RAM (while loading) | One request (3,331 tokens in, 200 out, drafts on) |
|---|---|---|---|---|
| 16,384 | 22.9 s | 0 | 933 MB | 1,630 tok/s, then 61.7 |
| 131,072 (the start that lost the GPU) | 19.3 s | 0 | **17 MB** | 1,606 tok/s, then 64.0; the same text |

40 tokens' logits in `runz` are those of the merged build (4e626368), bit for bit. No loss in the three runs. That is no proof that starts are safe now, only that they no longer compile.

## Drafted steps, analysed (2026-12-28, 21:54 - 22:20; nothing in the program changed yet)

`runz --mtp`, up to 3 drafts, 8,192 tokens allowed unless said. Prototypes and scripts: `~/.inferzero/bench-states/qwen4/decode/drafted` (`dev.patch`: the switches `ARC_DRULE`, `ARC_XM_TM`, `ARC_WAIT_SLEEP`, `ARC_DTRACE`).

**Where a step goes**: 50.5 ms for 2.53 tokens (158 steps): drafting 4.0, checking 46.0, taking back 0.4. The check reads 3,214 MB, 31.8 ms at 101 GB/s; by the profile (45.8 ms; its times for small launches are too long, "How to measure here") ~14 ms are lost:

| Part of the check | ms | Lost against the bus, ms |
|---|---|---|
| experts down | 6.5 | 1.95 |
| mixers down + up (162 launches) | 6.7 | 3.0 |
| experts gate / up | 9.7 | 1.2 |
| 412 launches that read next to nothing | 3.9 | 3.9 |
| the DeltaNet's recurrence | 1.65 | 0.8 |
| dense products | ~16 | ~2.5 |

895 launches against ~550 for one token: most of `ARC_STEP1`'s merges are for one row only. 80,000 tokens deep: 54.2 ms a check; attention, its combining and the choice of key blocks 4.2 ms against 1.4.

**What a pass costs** (every pass the same size, code text): 2 rows 35.2 ms, 3 40.5, 4 47.9, 5 53.4, 6 57.0, 8 64.2; one token ~28.5. A draft ~1.3 ms. From 5 rows on, taking drafts back costs ~2 ms (0.4 below).

### 1. Which drafts to make and to check: +9 % measured on four texts, the largest find

- The drafter's confidence is honest: a draft at 90 % and more is right 87 - 94 % of the time, one below 40 % in 36 % or less (677 chains of 7 drafts, four texts). Today a further draft is made while the LAST one had over 50 %, and every draft made is checked.
- Better: go by the chance that ALL so far are right (the product), and do not check the last drafts when it came out low: making one costs 1.3 ms, checking it 5 - 7.
- Measured, 250 tokens each, two rounds in turns, tok/s (go on from 60 %, check from 40 %): C++ task 55.3 -> 58.1, story 38.9 -> 46.1, code 62.7 -> 68.3, review 63.7 -> 64.2. Both thresholds at 50 %: 52.0 / 43.9 / 66.0 / 61.2.
- **More than 3 drafts do not pay**: up to 7 (60 / 50 %) 54.8 / 39.8 / 66.6 / 60.7, though the simulation (`sim.pl`) had promised another 4 %. Why it is wrong there: not looked into. Fairly sure for these texts.
- **Not proven yet**: all of this is greedy text. On 15 December 70 % instead of 50 % gained 10 % on a benchmark and nothing on 16 real agent turns at temperature 1. The rule must pass that test before it becomes the default.

### 2. The experts' tiles: +1.6 %, the same bits

In a check of four rows a third of the experts at most serve more than one row (20.8 different ones of 32: 66 % one row, 20 % two, 9 % three, 5 % four), but `xm_gu1` / `xm_dn1` always compute four, and `xm_dn1` makes its input anew in each of an expert's 64 pieces. Tiles of one row at most: experts down 6.24 -> 5.36 ms, gate / up unchanged (it runs near the bus's limit), 57.9 -> 58.9 tok/s, the same text; of two rows 58.5. Expected was more: the wasted
arithmetic is not what holds these kernels back. Next: the down projection's input made once an expert (0.7 ms are still lost there).

### 3. One token's merged launches for 2 - 4 rows too: 1 - 2 ms of 50 (estimated)

The choice of experts is `moe_route`, `moe_scan`, `moe_scatter`, then `moe_quant`, `swiglu_quant`, the shared down projection: six launches one after the other, 40 times a check; one token has them side by side in `moe_side1`. The same for the experts' sum, the DeltaNet's a / b and convolution and the attention's gate. Not tried.

### 4. The mixers: 3.0 ms lost in 162 launches

Not looked into for four rows. Finding 4 is about one.

### Dropped: the CPU sleeping while it waits

The program keeps about one CPU core busy in generation: it asks the GPU again and again whether it is done. Sleeping the first 20 ms of each long wait saves ~1.2 W of the CPU's and gains no speed: 58.23 -> 58.29 tok/s at 1,880 MHz (8 rounds), 56.32 -> 56.40 held at the power limit (5 rounds, 17 - 18 W, ~1,500 MHz). Known: at the limit drafted generation is only ~3 % slower than below it, so there is little to win back. Dead end for speed, high confidence; worth
something for the battery.

## Drafted steps: the kernels, then the rule (2026-12-28 22:30 - 2026-12-29)

The four finds of the section before, carried out: first the kernels of a check of 2 - 4 rows, then the thresholds of the draft rule with the new times. A recorder inside the kernels (each thread writes the GPU's clock at its start and end, a launch's line in a buffer) showed where the time goes; it is not in the program, but kept with its tools in `~/.inferzero/bench-states/qwen4/decode/drafted` (`engine_tsl.h`, `dev3-kernels-and-recorder.patch`, `vars.sh`: variants in turns in one process, `vard.sh`: the same 80,000 tokens deep).
"us" below are scaled to one GPU clock by the big dense product, which reads at the memory's full speed; single recordings scatter by several us, so all numbers are means of three or more.

| Part, us a launch or a layer | Before | After | What was done | Switch |
|---|---|---|---|---|
| experts down and the sum of the experts | 163 + a launch | 145 | `xm_dn4`: a slot's input made once a core instead of in each of an expert's 64 pieces; the threads take equal shares; 128 registers; the sum in the same launch | `ARC_XM_DN4` |
| routing, slots, two inputs in int8, the shared expert's down projection | 34.7 (six launches) | 19 | `moe_side4`: side by side in one launch | `ARC_SIDE4` |
| DeltaNet: a / b rows, convolution, history, copies for taking back | three launches, two copies | 0 | inside the big product's launch, as for one token | `ARC_DT_SPEC` |
| a mixer, down + up | 57.4 | 51.9 | `hx1_downg`: a core's threads on one piece of the input | `ARC_HX_PG` |
| the DeltaNet's step, 4 / 2 / 1 rows | 33 / 35 / 28 | 27 / 27 / 26 | see below | - |
| attention up to 4,096 tokens, ms a check | 0.55 | 0.20 | the rows side by side in one launch | `ARC_ATTN_ROWS` |
| attention 80,000 tokens deep, 4 rows | 224 | ~125 | `attn_rows.cl`: each tile of keys read once for all rows | `ARC_ATTN_JOIN` |

904 -> 514 launches a check. Where the ~34 ms (at full clock) of a check of four rows go now: ~26 ms are kernels that read weights at the memory's full speed (experts, dense products, head), 4 the mixers (~3.4 needed for their bytes), 1 the gaps between launches, 3 everything else. **What better kernels could still win is 2 - 3 ms at the very most, in ~300 small launches.** (Corrected the same day: those 34 ms are clock cycles divided by the full clock, not time; a check takes 40 ms, and the split in real time is in the last section.)

### The DeltaNet's step: what held it back

The compiler put all of a thread's loads in front (the inputs, then 2 KB of state for each of 16 rows). By time stamps the threads then stood in line for 15 - 20 us until their messages were taken, and when the first product began everything had arrived: loading and arithmetic one after the other. Now: four rows ahead only, the next one asked for when one has been used; the waiting updates' part worked off beside the first rows, their products with this pass's keys made once a work-group; a row's products with all tokens at once. With 128 or 256 registers and 2, 4 or 8 rows ahead it takes 25 - 27 us; its 2 MB alone need ~20. The form that writes the updates back spilled up to 390 times until the state's rows were loaded before the updates' weights are worked out; found by trying one change at a time, the reason in the compiler is not known.

### The attention deep in a context: five forms

`ar_attn` alone, 80,000 tokens deep, four rows, us a layer: 156 first; 142 without branches in the loop (a branch an element keeps the compiler from interleaving: 24 % of the stalls were waits for arithmetic); 133; 105 with each load of 512 bytes one message (the block read makes two of it in 128-register kernels); ~98 with two threads working on two tiles together. Its bytes need ~75: the rest is not explained.

**128 registers and twice the threads: 166 us, without a spill.** A thread then holds half as many pairs of row and head, so each tile goes through a core's load unit more often: 64 KB a tile against 40, 1.6 times, as is the time. That this unit is the limit is concluded from the ratio, not measured with a counter. The form with two tiles was only compiled for 128 registers (75 spills), not timed: the same reason speaks against it. Confidence that 256 is right here: high.

So "all kernels at 128 registers" is not the goal: a change of mode between two launches costs ~2 us, ~100 times a check = 0.2 ms, and where registers save loads they are worth more.

### Tried and dropped

- **Even shares for the experts' gate / up** (the threads cut the work into equal numbers of steps): ~1 %, inside the noise. Cause seen: the launch reads its weights at the memory's full speed already; idle threads at its end cost nothing. Dead end, high confidence.
- **Tiles for one or two rows** instead of always four: +1 to 1.6 %. The arithmetic saved was not the limit. `xm_dn4` took its place.
- **More prefetches at a kernel's start** (mixers): threads stood in line for 11 - 23 us and the inputs' loads waited behind them; one to five steps ahead made no difference. High confidence for these kernels.
- **The deep attention's rows side by side**, each reading its own tiles: 243 us against 212 one after the other: a row finds the one before's tiles in the cache only when that one has finished. The joint form solves it.
- **More than three drafts**: not measured again. The new kernels make passes of 2 - 4 rows cheaper and leave those of 5 - 8 as they were, so it can only have become worse.

### The rule for drafts, with the new times

A pass of 1 / 2 / 3 / 4 rows takes 28.7 / 32.8 / 36.7 / 40.6 ms (before 28.5 / 34.7 / 39.6 / 43.8), a draft 1.3. Judged on 2,542 recorded steps of real agent turns at temperature 1, every rule on the same steps: go on from 70 %, check from 40 % (`ARC_MTP_RULE=70:40`, the default for Qwen4 in fast mode on Xe2-LPG; `0`: the old rule, also with a `--mtp-min-p` of one's own) +2.5 % over the old rule. The best is flat: 60 - 75 and 30 - 45 all lie within 0.4 %. With the slower kernels the rule was worth +3.7 %: cheaper checks leave less to save. When no draft is worth a check, the token runs alone (only where one conversation runs).

**On seven real sessions** (gone through again at their own text, three settings in turns, 8 steps each, one process a session, a hot chip on mains; the DeltaNet's step is the new one in all three):

| Session | old kernels, old rule, tok/s | new kernels, old rule | new kernels, new rule |
|---|---|---|---|
| 1 | 47.7 | 51.0 | 50.7 |
| 2 | 47.3 | 49.5 | 50.8 |
| 3 | 51.0 | 55.3 | 56.8 |
| 4 | 56.4 | 62.5 | 65.1 |
| 5 | 47.2 | 55.1 | 52.9 |
| 6 | 39.1 | 39.6 | 43.7 |
| 7 | 54.8 | 63.7 | 63.2 |
| all | **48.5** | **52.5** | **54.0** |
| ms a pass of 1 / 2 / 3 / 4 rows | - / 34.9 / 39.4 / 44.0 | - / 32.7 / 36.4 / 40.4 | 28.5 / 32.7 / 36.7 / 40.9 |

Each setting sees other stretches of a session, so a session's tokens a step differ by chance (+-4 %); the times of the passes do not have that error, and the sum over all sessions little of it. That the new kernels leave the drafts as good as they were was counted apart: three whole sessions with one setting each took 660 / 1,246 / 947 steps with the old kernels and 663 / 1,242 / 951 with the new for the same text.

**KL against precise mode**, the last tokens of 8,192 of three texts, by rows a pass (code / English / C++, mean):

| Rows | old kernels | new kernels |
|---|---|---|
| 1 | 0.0069 / 0.0141 / 0.0110, 0.0107 | the old kernels but for the DeltaNet's step, which is the new one on both sides |
| 2 | 0.0073 / 0.0160 / 0.0130, 0.0121 | 0.0077 / 0.0162 / 0.0139, 0.0126 |
| 3 | 0.0068 / 0.0160 / 0.0137, 0.0122 | 0.0077 / 0.0175 / 0.0140, 0.0130 |
| 4 | 0.0069 / 0.0184 / 0.0142, 0.0132 | 0.0052 / 0.0176 / 0.0153, 0.0127 |
| 5, 8 | 0.0116, 0.0138 | the same to the last digit: other kernels |

**The mixer's new kernel is not used for one row.** There KL of the C++ text rose from 0.0110 to 0.0150 with it. With the last bit of the DeltaNet's output scales nudged at random, five seeds, 1,200 tokens: 0.0119 / 0.0128 / 0.0132 / 0.0132 / 0.0133 with the old, 0.0144 / 0.0136 / 0.0124 / 0.0142 / 0.0140 with the new. Probably chance (its sums are the more exact ones: at most 9 steps in 16-bit floats before they go into 32 bits, the old one's 16), not proven by five seeds; and a token took 28.1 ms with either.

## Fault: some texts' first tokens gave NaN in passes of 1 - 8 rows (since 2026-12-26, found and repaired 2026-12-29)

**What happened.** After the six tokens "# How inferzero works" fast mode wrote token 0 for ever; the six-token prompt itself gave its best token 6 % where precise mode gives 28 % to another. Found only because the KL was measured once from the start of a text: all KL checks score tokens after 4,096.

**Cause, proven by one change.** `xm_dn1` (and its copy of last night, `xm_dn4`) kept the experts' activation silu(g) u in 16-bit floats times 64, so everything above 1,023 became infinite, and infinity times a scale of 0 is NaN. The first tokens of some texts give 8,000 to 33,000: with the factor at 64, 32 or 8 the pass fails, with 2, 1 or 1/16 it does not (all else the same). In since `f484c14e` (the re-laid expert records, `ARC_MOE_TURN`).

**Repair.** The factor is 1/16 (`XM_HS`): room up to a million. The digits of the tested tokens are the same as with a factor of 1.

**Checked with the repair**: KL against precise mode, the last of 8,192 tokens of three texts, mean: 0.0110 / 0.0118 / 0.0134 / 0.0121 / 0.0136 at 1 / 2 / 4 / 5 / 8 rows (before 0.0107 / 0.0126 / 0.0127 / 0.0116 / 0.0138). `serverz` with several turns, two conversations and a 19,544-token text: eight answers of eight right, before the repair and after it.

**For later checks**: KL from a text's first token too (`--ppl-ctx 64 --ppl-score-last 58`, a precise reference beside it). Prompt chunks have kernels of their own; they gave sensible tokens on the same text, but how near their 16-bit floats come to 65,504 there was not measured.

## Solved: one place where fast mode, one token at a time, is far from precise mode (2026-12-29)

**The answer** (the same day; all of it in `docs/qwen4-fast-accuracy.md`): no fault of the one-token kernels. One and four rows a pass are equally far from precise mode, and the place tips over by whatever changes. Fast mode's error comes from eight parts, all found; the model amplifies each. The assumption below (a flipped choice of an expert) was not needed to explain it, and the KL of "text starts" is that of texts the model would not write: in conversations it is 0.007 - 0.010. What follows is the state before.

**Where.** `tests/draft_prompt_story.txt` (35 tokens), then the greedy tokens 36, 69388, 995: 38 tokens in all. The probabilities of the next one:

| How the 38 tokens went in | token 524 | token 855 | best |
|---|---|---|---|
| precise mode, one at a time | **0.660** | 0.012 | 524 |
| fast, all at once | 0.697 | 0.030 | 524 |
| fast, four at a time | 0.721 | 0.008 | 524 |
| fast, 35 at once, then one at a time | 0.356 | 0.192 | 524 |
| **fast, one at a time** | **0.182** | 0.239 | **855** |
| the same, `ARC_GDN_LZ=0` | 0.147 | 0.340 | 855 |
| the same, `ARC_STEP1=0,ARC_GDN_LZ=0,ARC_QSA_XM1=0` | 0.227 | 0.190 | 524 |
| the same, `gdn_lz.cl` of 2026-12-28 | 0.630 | 0.019 | 524 |
| the same, with the repair above | 0.182 | 0.239 | 855 |

**What it did.** The plain text takes 855 as its 4th token, the drafted one 524: they part there. The other five places looked at, where plain, drafted and old kernels part, are near ties (50.0 / 49.4 %, 31.9 / 29.9, 23.1 / 21.4, 23.6 / 17.8, 11.8 / 10.3 with six others above 9).

**What is known**
- Not from last night's work alone: the DeltaNet's step from before 26 December is off by as much. The kernel of 28 December being right here is no proof for it either: any rounding seems to decide.
- Not the overflow above: not a digit changed with its repair.
- One token at a time is not worse in general. KL against precise mode, tokens 64 - 512 of an English text: one row 0.0228, `ARC_GDN_LZ=0` 0.0214, the old step 0.0223, four rows 0.0229 (max 0.34 - 0.61). **All of them above the soft limit of 0.02**, in a text start whose perplexity is 13; tokens after 4,096 of the same file: 0.014 - 0.018.
- **A text's first 64 tokens are worse still, in every form**, one pass over all of them included: KL 0.018 - 0.034 English, 0.033 - 0.041 code, 0.026 - 0.046 C++ (1, 2, 4, 8 and 58 rows a pass, 58 tokens each, with the repair). So this part is fast mode's, not the small passes'.
- The error builds up over tokens: with the 35 prompt tokens in one pass and only three single steps it is half as large.

**Assumed, not tested.** A choice at a near tie flips somewhere (the 8 experts of 256; key blocks play no part this early) and the state carries it on. It fits "any rounding decides", and finding "One part in ten million is enough" further up.

**The investigation, in this order**
1. Make the dump honest: `ARC_DUMP_ROWS` (the streams after each block) turns off `dt_gdn`, `gl_step`, `ar_attn` and `attn_comb_gate` (`!dbg_rows`), so it looks at other kernels than those that failed. It also needs every token's rows, not only the prompt's last.
2. The error of each block's output against precise mode, for each of the 38 tokens, one at a time and four at a time: a slow rise or a jump, and at which layer and token.
3. The experts chosen (`ARC_DUMP_ROUTES`) in both, and the margin between the 8th and the 9th where they differ.
4. The proof: precise mode's choice of experts, or its output of the one block, put into the fast run. The cause is what brings 524 back to ~0.66. Then with last-bit noise, five seeds, how often the place tips over.
5. How frequent such places are: KL position by position over the first 512 tokens of several texts and of chats (which start with the template), the share of places above 0.3; and why text starts lie above 0.02 at all (step 2's curve for a typical place).
6. What it costs to repair: the DeltaNet's or router's input in 32 bits for the first N tokens, or for the layer found.

Tokens, scripts and settings: `~/.inferzero/bench-states/qwen4/decode/divergence` (`st3.txt`, `st.sh`, `st2.sh`, `short.sh`; the NaN: `f6.sh`, `nan.sh`).

## More drafts accepted at temperature 1: four ideas from papers, three judged on a real session, one built (2026-12-29)

**How.** One agent session (10 answers, 17,931 tokens, 1,577 to ~90,000 tokens deep, temperature 1, top-k 20, top-p 0.95), its context rebuilt to the token. For every token the model's 20 best and the drafter's 48 best for drafts 1 - 3 along the text really written were recorded (a temporary change of `runz --batch replay`), then each method walked through the same text with the measured times (28.7 / 32.8 / 36.7 / 40.6 ms for 1 - 4 rows, a draft 1.3, a step 1.4). Settings chosen on four fifths of the answers, judged on the rest. The simulated steps are the engine's: 1,174 against 1,173 for the first 2,293 tokens.

| Method | tok/s, simulated | against today | by answer |
|---|---|---|---|
| today: the drafter's best token, 70:40 | 62.8 | | |
| **1. the drafter sees the sampler's random numbers** | 66.4 | **+5.8 %** | +1 to +12, none worse |
| for comparison: drafts drawn from the drafter's distribution, checked by rejection | 67.3 | +7.3 % | +1 to +16, none worse |
| 2. a copied token's bonus in the drafter's scores | 62.9 | +0.2 % (thresholds alone: +0.3) | -1 to +1 |
| for comparison: copied text instead of the drafter's | 62.8 | 0 | -4 to +1 |
| 4. the drafter's second choice checked too, its row at 2.6 ms (its experts, below) and 0 / 0.5 / 1 ms for the branch | 64.5 / 64.0 / 63.7 | +2.8 / +2.0 / +1.6 % | -3 to +5 |
| 1 with 2 | 66.1 | +5.4 % | |
| 1 with 4, 0 / 0.5 / 1 ms for the branch | 67.7 / 67.4 / 67.2 | +7.9 / +7.4 / +7.1 % (1 alone in that run: +6.0) | +2 to +15 |

**Why there is room here and was none on Neutrino-2.** There the model was sure where its small head was not. Here, where the drafter is 40 - 70 % sure (16 % of the tokens), the model has a single candidate in 8 % of the cases only; its best token gets 0.66, the drafter's 0.49, and two distributions as near as these could agree 0.64 of the time.

**Idea 1 is not ours**: Guanning Zeng and Andrea Zanette, "Speculative Decoding Is Less Speculative Than You Think", 2026, [arXiv 2611.27891](https://arxiv.org/abs/2611.27891). From them: the drafter shown the sampler's Gumbel numbers, its score softmax((alpha d + T g) / sigma) (their equation 3), that score as the confidence that steers the drafting, the numbers keyed by seed, place and token, and the proof that the output stays the target's. Before them Majid Daliri, Christopher Musco and Ananda Theertha Suresh shared the sampler's randomness with the drafter, "Coupling without Communication and Drafter-Invariant Speculative Decoding", 2024, [arXiv 2408.07978](https://arxiv.org/abs/2408.07978). Ours: one chain of up to 3 drafts where they build trees, the cut at the drafter's first 95 %, the constants and thresholds fitted to this model. Our sigma is theirs divided by T, the same at temperature 1. The code was written from the description, none was taken.

**How it works.** The sampler takes the largest of log p + noise, the noise a hash of seed, place and token: the same distribution as today's. The drafter takes the largest of a log q + the same noise among its own top 95 %, and uses the softmax of these sums as its confidence. The text cannot depend on the drafts: the noise is fixed before them. Best settings: a 1.15, softmax temperature 0.4, go 75 - 85 %, check 50 %. Texts for a given seed change once. To do: `tools/sampler.h` (`draw`, `draw_wide`, `sample_sparse`), the choice in `mtp_draft`, the grammar path; no kernel.

**Built** (`src/draft_noise.h`; `Sampler::set_noise`, `Engine::noise_pick`; `ARC_DRAFT_NOISE`: 0 off, 2 the drafter does not look; the default for Qwen4 in fast mode on Xe2-LPG). a 1.15, softmax temperature 0.4, the drafter's first 95 % among its 48 best, on from 80 %, checked from 50 %; in the simulation every a from 1 to 1.3 and softmax temperature from 0.4 to 0.6 is within 0.3 % of that.

Measured in the engine: `runz --batch`, kind `sample`: at each answer of the session the model writes one of its own (up to 1,000 tokens, temperature 1), once with the drafter blind and once seeing, from the same state and by the same random numbers:

| | blind | seeing |
|---|---|---|
| tok/s, second part of the session (5,900 tokens each) | 61.3 | 66.7, +8.8 % |
| tok/s, first part (3,400 tokens each) | 68.5 | 72.2, +5.4 % |
| together | 63.7 | **68.6, +7.6 %** |
| tokens a step | 2.67 / 3.03 | 3.17 / 3.29 |
| drafts checked, right a step (second part) | 2.09, 1.67 | 2.75, 2.17 |
| ms a step (second part) | 43.5 | 47.5: more rows checked, no kernel is slower |

The probabilities are the same (`tests/test_sampler.cpp`: 120,000 draws against the exact ones, +0.7 standard deviations; allowed tokens alone +0.3; two places in a row independent), and the drafter's view tells every token drawn. The two texts part after 9 to 150 tokens, as two blind drafters that draft different amounts do (7 to 86): the rounding of passes of different sizes, not the drafts.

At temperature 0.6 (one short run, 1,400 tokens each): 61.3 -> 64.7 tok/s.

**What it opens: more than three drafts.** 84 % of the steps check all three now. With up to 5 (`--mtp-drafts 5`, the same seeds, 500 tokens an answer) 3.51 tokens a step against 3.02, but a pass of 5 / 6 rows takes 54.0 / 58.7 ms, 13 more than one of 4: at one chip speed 62.7 against 69.2 tok/s. With kernels for 5 - 6 rows that cost 3.9 ms a row, as those for 2 - 4 do, it would be ~71, +2.5 % (worked out). The other place left: a draft's 1.3 ms, three times a step; 0.8 would be +3 %. Neither looked into then; the second since: "The draft block" below.

**How sure (before it was built).** Known: hit rates of draft 1 / 2 / 3 over all places 0.806 / 0.780 / 0.757 -> 0.851 / 0.805 / 0.780. The recorded text is a little less likely than the model's probabilities say (0.806 against 0.829 for today's method; 1 % of its tokens lie outside the top 95 %, so small differences of context or build). With freely drawn noise the gain a draft is 3.6 points, not 4.5: **+4 to +6 % is the honest range**. One session, one kind of work (code with thinking): others not tried.

**Idea 4 and the experts** (the user's question: other options for a place, but only while they need no expert that the main prediction does not load). At 409 places where the drafter was under 90 % sure, its 8 best tokens were each run from the same state and the experts noted (`ARC_DUMP_ROUTES`):
- **No option lasts.** Beside the main prediction (4 rows, 20 different experts a layer) the second choice needs no expert of its own in 18 % of the layers, and gets through 0.1 of the 40 layers before the first new one; the best of all 2,863 options through 8. An option's experts in a layer are known only when it has run through the layer before, so they cannot be chosen in advance either.
- **But another token for the SAME place is cheaper than the next one**: 2.1 new experts a layer against 4.0. Its row costs ~2.6 ms, not 3.9 (1.2 + 84 experts at 0.017 ms: worked out, not timed). At 3.9 ms, as first judged here, idea 4 came to only +0.7 to +1.3 %. It is right in 45 % of the cases where the first choice is wrong.
- **Choosing by the experts too brings next to nothing**, even if they were known beforehand. Saved a place, with nothing counted for the branch: 1.08 ms with the second choice always, 1.21 with the best of likelihood and experts, 0.58 with the option of the fewest new experts, 1.39 with every option that pays and no limit of rows.
- So idea 4 is worth 1 - 2 % on top of idea 1, for a branch in the DeltaNet's waiting updates, its convolution, the attention's mask and the positions. After idea 1, if at all.
  (Since 2026-12-31 on the list below, "Dropped".)

**Dropped**
- *All further work on Qwen4's drafts*, by the user on 2026-12-31: what is left brings about 1 % each, too little to notice. Open at that point, none of them built:
  - *A better word list for the drafter* (`ARC_MTP_VOCAB`: inferzero's own shortcut; Qwen's drafter reads the whole head, and the check does too). Counted on recordings: 1.19 % of 17,931 tokens written by Qwen4 stand outside the
    49,152 and 2.8 % of the steps end on one; 4.0 % of 321,400 tokens in four other coding sessions, written by other models. With those sessions' words in place of a part of the lowest ids 0.37 % at the same size; with 98,304
    rows 0.01 %, but a longer coarse pass. Expected +1 %, more on texts with many rare words (scaled from Muse Glimmer's list, not measured). Confidence that it helps a little: 80 %.
  - *Qwen4's DFlash2 drafter* (incoai): never measured on this chip. Expected to lose except on long edits, as every row checked costs ~4 ms, more beyond four. Confidence: 65 %.
  - *Kernels for 5 - 6 rows, for up to 5 drafts*: ~+2.5 %, worked out ("What it opens" above).
- *The drafter's second choice checked too* (4), dropped by the user on 2026-12-31: +1 to +2 % on top of idea 1 is too little for a branch through the state of 30 DeltaNet layers, the convolution, the attention's mask and the positions.
  How tested: simulated on the one recorded session, never built; the row's 2.6 ms are worked out, the branch's 0 - 1 ms assumed. Why it is small: a token is worth ~15 ms, so the second choice has to be right in ~17 % of its
  uses; right in 45 % of the first one's misses, it pays only where the first is wrong ~40 % of the time or more, and idea 1 already mends part of those (worked out). Not tried: the engine's real times, other kinds of text, a
  tree over several places. Confidence that it stays small: fair. It would be worth another look if a pass became much longer or the drafts much worse, as with Muse Glimmer, whose tree of drafts pays.
- *Copied text in the scores* (2): the model's best token is 5.5 points likelier than the drafter's, so a better CHOICE has room, but what stood earlier in the context does not tell which. Not tried: more than the longest earlier match (how often each continuation came), a bonus by the drafter's confidence. Confidence 85 % for text like this; an edit that repeats a file may differ.
- *Options dropped at their first new expert*, and *options chosen by their experts*: above. Confidence 95 %.
- *Rejection* is 1.5 points better than idea 1, but needs the drafter's probabilities at the check, a second draw from what is left, and drafts dropped unchecked for reasons that do not depend on the drawn token. A second step, if at all.
- From the third report, simulated on the older recording: calibrated confidences +0.0 %, thresholds that learn (even the best for each session, known beforehand) +0.8 %, block verification 1 % at most.

**Where the other ideas come from** (a search of the literature on 2026-12-29, the papers read in part or through summaries: look a number up before using it): drafts drawn and checked by rejection, [arXiv 2211.17192](https://arxiv.org/abs/2211.17192) and [2302.01318](https://arxiv.org/abs/2302.01318); block verification, [2403.10444](https://arxiv.org/abs/2403.10444); copied text merged with a drafter's scores, [2604.14885](https://arxiv.org/abs/2604.14885), in its classic form [1612.04426](https://arxiv.org/abs/1612.04426); other tokens for a place on models with a DeltaNet, [2608.20961](https://arxiv.org/abs/2608.20961); a draft block trained on its own chain, [2607.25852](https://arxiv.org/abs/2607.25852). A gate like our draft rule's, by the product of the drafter's confidences, is also in [2610.07659](https://arxiv.org/abs/2610.07659), found after ours was built.

**Not judged:** the drafter trained on its own chained drafts (papers: draft 2 0.50 -> 0.62, draft 3 0.25 -> 0.49); needs training elsewhere.

Recorder, scripts, simulator: `~/.inferzero/bench-states/qwen4/decode/draft-dists` (`recorder.patch`, `rec.sh`, `stat.pl`, `dsim.cpp`; the experts: `places.patch`, `routes.sh`, `ov.pl`, `val4.pl`, `dsim_free.cpp`). The recording and the session are private.

## The draft block: a draft in 0.99 ms instead of 1.29 (2026-12-29)

**Where a draft's time went.** The drafter is one more layer of the model (blk.40) and a head of 49,152 rows. A draft read ~84 MB of weights (69 now), 0.86 ms at the ~98 GB/s that launches of these sizes can reach, and took 1.29 ms: 36 - 39 launches, the GPU idle for 76 - 168 us between two drafts. The first draft of a step took 1.75 - 2.4 ms, since it carries the 1 - 3 tokens accepted before it.

Medians over 400 tokens of code (greedy, `--mtp`), from a draft's start to its token, by the accepted tokens it carries:

| ms a draft | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| before | 1.29 | 1.75 | 1.98 | 2.42 |
| accepted tokens leave only keys and values; dense matrices turned; the head's coarse pass with one bit | 1.19 | 1.31 | 1.49 | 1.55 |
| the mixers on the main layers' kernels | 1.11 | 1.21 | 1.29 | 1.36 |
| the candidates as a short list in host memory | **0.99** | **1.09** | **1.14** | **1.18** |

(The runs lie minutes apart and the chip's state differs a little: the list alone, on against off in one sitting, is 1.054 -> 0.987.)

1. **Accepted tokens stop at the caches** (`ARC_MTP_LAST`). Their rows went through the attention's output, the second mixer, the experts and the head's mixer, and nobody read the result. Now the last row goes on alone behind the keys and values. The same text and the same drafts. Up to -0.4 ms on a step's first draft.
2. **The block's dense matrices with 16 rows side by side** (`ARC_MTP_TURN`: input projection, q / k / v, output). Expected more: they already ran near the memory's speed. Only the first draft's input projection gained, 115 -> 80 us.
3. **One bit a weight in the head's coarse pass** (`ARC_HEAD1`): 12.6 MB instead of 25, 245 -> ~105 us. The error of the coarse scores doubles, so 256 candidates are scored again exactly, not 128. Judged on 847 recorded inputs of an agent session before a kernel was written; "lost" is what a draft could have been chosen from and is not among the candidates:

   | coarse pass | MB | best token lost, 128 / 256 | probability lost, 128 / 256 |
   |---|---|---|---|
   | 2 bits (before) | 25 | 0 / 0 | 0.01 / 0.00 % |
   | **1 bit** | 12.6 | 0.12 % / 0 | 0.41 / **0.08 %** |
   | 1 bit, 4 main directions of the inputs kept exact | 12.6 + 0.8 | 0 / 0 | 0.05 / 0.01 % |
   | 1 bit, not rotated | 12.6 | 0.47 / 0.24 % | 1.12 / 0.51 % |
   | 1 bit, three quarters of the values | 9.4 | 1.06 / 0.59 % | 2.64 / 1.21 % |
   | 2 bits, half of the values | 12.6 | 0.59 / 0.24 % | 1.69 / 0.75 % |
   | 1 bit, half of the values | 6.3 | 3.07 / 1.77 % | 5.37 / 2.87 % |

   The method is known from vector search: Jianyang Gao and Cheng Long, "RaBitQ", 2024, [arXiv 2405.12497](https://arxiv.org/abs/2405.12497): the signs of rotated vectors as the code, and the estimate <code, x> |v|^2 / <code, v>. Not from the paper: the Walsh-Hadamard transform as the rotation, the kernels, the numbers of candidates. Qwen4 only: Flash Next's head was not judged and keeps two bits.
4. **The three mixers on the main layers' kernels** (`ARC_MTP_HX`): the block's output is added inside the next mixer instead of by a launch of its own, and the up matrices are read as Q6_K instead of Q8_0. Copies of 12.4 MB beside the ones a prompt chunk needs, paid for by the head's 12.6. -70 us.
5. **A short list instead of all scores** (`ARC_DRAFT_LIST`): `hq_exact` writes {score, row} of its candidates into memory the CPU reads directly, and the token's embedding is read from host memory too. Before, 196 KB were copied and searched while the GPU waited: idle between two drafts 76 - 168 -> 19 - 35 us. With a fixed number of drafts the drafts (459, 246 accepted) and the text are the same with and without it. Without the sampler's numbers (greedy) the confidence lacks the probability outside the 256, so the rule may draft a little differently.

**Why it ends here.** VTune's counters while drafting: where the threads are not idle, they wait for memory about five times as long as they compute (the one-bit head 26.7 % stalled against 5.6 % active, the experts 18.9 against 4.1, the dense matrices 26.8 against 4.5). The one-bit kernel's disassembly says the same: ~218 instructions for 512 bytes, ~43 us of computing in its 102. The matrix kernels read 77 - 85 GB/s in real time (first noted here as 103 - 130: cycles at an assumed full clock, see the last section), where a launch that only reads gets 90 - 100: at most ~0.35 ms a step is left in them. What is left of a draft beside them: ~75 us in small kernels, ~45 in gaps between launches.

**Not done, and what it would bring** (worked out, not tried; a step is ~47 ms, its drafts ~2.5):
- *Fewer bits for the block's experts and q / k / v* (Q5_K -> 4 bits): -75 us a draft, +0.4 % at the most, and it pays only if fewer than 0.4 % of the accepted tokens are lost. Too small to measure either way.
- *Sending a draft's launches before the token before it is known*: ~20 us a draft, for launches that must be called off when the rule stops. Confidence that it is not worth it: 90 %.
- *Merging the small kernels*: at most ~50 us a draft, +0.2 %.
- *The check pass's scores* were looked at for the same waste: there is none, the GPU already picks the candidates (`compact_logits`; 3 of 156 passes copied whole rows).

What would still count is above: kernels for 5 - 6 rows with up to 5 drafts (~+2.5 %, a little more now that a draft is cheaper).

**Measured on the session, temperature 1.0** (old: the five switches at 0; a process each):

| | old | new |
|---|---|---|
| a step outside the check pass, answers written by the model (five seeds, 9,462 tokens each) | 4.5 ms | **3.5 ms** |
| tok/s of these answers, as they came | 66.8 | 67.1 |
| tokens a step, as they came | 2.98 | 2.94 |
| the same recorded text, three drafts at every step (4,001 tokens): outside the check pass | 4.4 ms | 3.2 ms |
| the same, tok/s | 54.0 | 57.3 (the check pass was 1.2 ms shorter too, in the same kernels: the chip, not this work) |

So a step of ~44.7 ms is 1.0 ms shorter: **+2.3 % at the same number of tokens a step**. In the answers themselves only +0.6 % came out, because the new runs took 1.1 % more steps and one of them met a slower chip (45.9 ms a step, 43.0 when repeated).

**Are the 1.1 % more steps the drafter's fault? No, chance.** The texts of two settings part after some tokens, so their steps cannot be compared one by one. Therefore both drafters were recorded along the same text (48 best tokens for each of three drafts, 5,000 places), and the hit rate was worked out with the sampler's rule and 400 draws of the same noise a place:

| right drafts in a row, of three | old | new | difference |
|---|---|---|---|
| first part of the session | 1.9275 | 1.9284 | +0.0010 +- 0.0006 |
| second part | 2.0848 | 2.0843 | -0.0005 +- 0.0006 |

The drafter's best token is the same at 97.8 - 99.1 % of the places, and where it differs neither is better. With the likeliest token as the draft (no noise) the same: +0.008 +- 0.009 a place over 1,560 places. The main model's scores without a drafter are the same bits as before.


Scripts: `~/.inferzero/bench-states/qwen4/decode/draft-dists/head` (`headsim.cpp`, `headsim2.cpp`, `hits.cpp`, `recorder_list.patch`; the recordings are private); `.../drafted/drafter_with_clocks.patch` (the draft clock and the recorder of a chain's launches).

## The missing 6 ms of a check: a wrong clock in the scale, no lost time (2026-12-29)

**The question.** Added up launch by launch, a check of four rows came to ~34 ms; in use it takes 40 - 42. Where are the 6 ms?

**They do not exist.** The recorder counts GPU clock cycles, and its scripts turned them into time at the full 1,950 MHz. The chip runs slower once it is warm. Cycles and real time of the same passes, one run from cool to warm (`ARC_MTP_RULE=0:0`, four rows, medians of ~80 passes; the cycle counter read by a tiny kernel at both ends of a pass, the time by the CPU):

| seconds into the run | real time | cycles | "ms at 1,950 MHz" | real clock |
|---|---|---|---|---|
| 0 - 4 | 39.6 ms | 76.0 M | 39.0 | 1,918 MHz |
| 4 - 7 | 40.1 | 71.5 M | 36.7 | 1,885 (falling) |
| 7 - 11 | 40.8 | 67.1 M | **34.4** | 1,663 |
| 14 - 18 | 40.9 | 70.1 M | 36.0 | 1,716 |
| another run, already warm | 41.1 | 56.7 M | 29.1 | 1,333 |

A check takes the same time at 1,333 MHz as at 1,918, within 4 %: it waits for the memory. So **the clock and the power limit cost a drafted step almost nothing**. The CPU does not either: all launches are sent after 4 - 6 ms of the 40. Starting a pass and noticing its end cost ~0.6 ms at most (39.0 of 39.6 ms at full clock).

**What the memory gives.** A kernel that only reads, on the engine's own matrices between warm passes: 104 - 107 GB/s at best and 91 - 105 on average, whatever the pattern (128 - 512 threads, 2 - 64 KB a thread, groups of 1 - 64 threads, 4 or 8 loads ahead). That is 78 % of the 136 GB/s on paper; a hard limit of this machine, high confidence. A launch for a matrix of 17 - 20 MB gets ~98, of 9 MB 99, of 2.4 MB 92, of 1.8 MB 89.

**A check of four rows in real time** (eight warm passes recorded, each scaled by its own wall time, 40.3 ms; 20.4 different experts a layer, counted with `ARC_DUMP_ROUTES`; 3,202 MB):

| | launches | ms | only reading the same bytes | more than that |
|---|---|---|---|---|
| experts gate / up | 40 | 9.8 | 9.1 | 0.65 |
| experts down | 40 | 5.75 | 4.8 | 0.9 |
| DeltaNet q / k / v / gate, a / b, convolution | 30 | 6.1 | 5.4 | 0.7 |
| outputs of DeltaNet and attention, 8 bits | 40 | 4.45 | 3.6 | 0.9 |
| attention q / k / v, 8 bits | 10 | 2.4 | 2.0 | 0.4 |
| mixers | 160 | 5.05 | 3.6 | **1.4** |
| router and shared expert gate / up | 40 | 1.65 | 1.2 | 0.45 |
| shared expert down with the routing | 40 | 0.95 | 0.5 | 0.45 |
| DeltaNet's step | 30 | 1.15 | 0.6 | 0.55 |
| head, coarse | 1 | 1.35 | 1.3 | 0.05 |
| n-gram rows, key blocks' choice | 12 | 0.6 | 0.6 | 0 |
| attention's small launches, the rest | ~65 | 1.0 | 0 | 1.0 |
| **all** | | **40.3** | **32.8** | **7.4** |

(The third column for the DeltaNet's step and the n-gram rows is worked out, not measured.)

- **81 % of a check is the time its bytes need.** With ~3.5 ms of drafting and the rest around it (~1.9 needed), an average drafted step of ~44 ms is at ~79 % of what this memory allows.
- The 7.4 ms are spread over ~500 launches; no single thing holds more than 1.4. They are an upper bound, not a promise: a launch also writes its outputs and waits for the one before it.
- **Fewer bytes are the larger lever**: outputs and attention q / k / v are 557 MB of 8-bit rows; in 6 bits (Q6_K) 115 MB less, ~1.2 ms of a step (+2.7 %), the mixers' down rows another 39 MB, ~0.4 ms (worked out; the KL is open).
  **Dropped by the user, 2026-12-31:** Unsloth kept just these matrices at 8 bits because they are sensitive (its page on Qwen3.5, linked in QUEUE.md).

**What was wrong because of the scale:** every "us" and GB/s in the two sections about drafted steps that comes from the recorder is cycles at an assumed full clock, too small by the real clock's distance from it (10 - 30 %). Comparisons within one recording stay right (old against new kernel, share of a pass), and so does everything timed by the CPU: ms a pass, ms a draft, tok/s. The draft block in real time: products 77 - 85 GB/s, three drafts 3.4 ms of which ~2.2 are its bytes.

**Rule from now on:** a recorded pass is written with its wall time and scaled by it. Tools: `~/.inferzero/bench-states/qwen4/decode/drafted/realtime` (`engine_tsl.h` with the pass clock and the read tests, `hooks.patch`, `rcw.sh`, `tlw.pl`, `pclk.pl`).

## The CPU asleep during waits, for Qwen4 too (2026-12-30, `ARC_WAIT_NAP`)

The driver's wait keeps a core spinning until the GPU is done. Muse Glimmer's passes slept through most of it first ([glimmer-prefill-log.md](glimmer-prefill-log.md), "Other DFlash2 drafters, and shorter passes"); Qwen4's
are four times shorter. Measured on the Arc 140V (Balanced, plugged in) in one hot process, the nap on and off in blocks of 8 s (on, off, off, on), 30 s of warm-up first; the time from one wait's end to the next, compared at the
same mix of kinds of passes, since the blocks draft differently:

| | Off -> on | One core busy |
|---|---|---|
| one token at a time, two runs of 3,400 tokens | +0.30 %, -0.11 % | 96 -> 27 % |
| MTP drafts, temperature 1, two runs of 7,000 tokens | -0.68 %, -1.20 % a pass | 95 - 99 -> 37 - 38 % |
| the same, awake 9 ms before the end instead of ~3 (a test) | -1.06 % | 99 -> 49 % |

In every block all but a few passes slept. The chip draws the same 17 - 17.7 W either way, it is at its limit: the CPU cores take 0.15 - 0.4 W less, the GPU 0.2 - 0.5 more. That buys about 1 % where a pass is long, nothing where it is
27 ms. So the gain is above all a core left to other programs. The server in turns (off, on, on, off; prompts of 64 - 19,392 tokens): long prompts 2,125 / 1,982 tok/s without, 2,271 / 1,967 with, inside the spread of a
chip getting warmer; no wait overslept.

- **A step that looks slower is not:** the first draft after a check took 1.29 instead of 0.56 ms. It is queued behind the check, and without the nap the check's end is seen ~0.6 ms late, while the GPU is already at the draft: the time
  moves from one wait to the next. (Assumed from the two changes being of one size, -0.8 and +0.6 ms; waking 9 ms before the end instead of 3 left it as it was, so it is not a core still at a low clock.)
- **A wait is now known by its launches and its rows.** By launches alone, a chunk of 200 tokens could have counted as one of 4,000, and the thread slept for seconds after the GPU was done. Not seen in three tries made for it
  with Muse Glimmer (a long prompt; prompts of mixed lengths; four long ones, then a short one: their launches happened to differ), closed all the same.

Seen beside it, not caused by it: of six answers at one seed, one came out in two versions over four server runs, each with the nap and without. Probably the server's drafting guard, whose plain steps come at times that
depend on the speed (`src/draft_guard.h`): fast mode's passes of one row and of several differ in the last bits, which can turn a drawn word. Not proven; `ARC_MTP_AUTO=0` would leave those steps out.

## Launches side by side, `ARC_ZE_UNORDERED` (2026-12-31): no gain on the Arc 140V, it stays off

**The question.** Upstream's unordered lists with launch groups (skipzx-lab #192, the Qwen models' groups catduckgnaf #135, inside recorded lists lact-lab #246) let independent launches overlap and made Qwen4 up to 5 %
faster on Alchemist, where they are the default. In December the switch was tried here without any groups (30.5 against 30.3 ms a token). Do they shorten Qwen4's passes now?

**What could overlap at all** (`ARC_LAUNCH_STATS=2`: the longest chain of launches that wait for each other, by whole buffers):

| | launches | of them beside another one | which |
|---|---|---|---|
| one token, short context | 500 | 22 | in each of the 10 attention layers q / k / v with the key blocks' product, `qsa_tail` with `attn_dsplit` |
| one token, 11,000 tokens deep | ~520 | ~21 | the same products, `attn_prep` or `qs_key1` with `qsa_tq` |
| drafted steps (drafts, a check of 3 - 4 rows, what follows) | ~635 | ~9 % | small steps of the attention and of the choice of key blocks |

Everything else is one chain: mixer, DeltaNet, its output, mixer, router, experts, mixer. The merged launches of 26 - 29 December already hold what was independent there. What is left is small, or waits for memory.

**Measured**, the four kinds of lists in turns every 1.6 - 3 s in one hot process, each kind of pass compared with itself (the first passes after a change left out; a temporary meter):

| against today's lists | groups, unordered | recorded lists of 64 (`ARC_BATCH=64`) | recorded, unordered, groups |
|---|---|---|---|
| one token at a time, two runs of 1,900 tokens | +1.3 %, +0.1 % | -0.5 %, +1.3 % | -0.1 %, +2.5 % |
| MTP drafts at temperature 1, 4,200 tokens | +0.7 % | +1.2 % | +1.1 % |

(+ is slower.) Two plain runs differ by up to ~2.5 points for the same lists, so nothing under ~1 % can be told from them; no kind was faster in both. The drafts are clearer, as all their six kinds of passes agree: a draft
of 31 - 41 launches takes 0 - 3 % longer with barriers and 4 - 27 % longer from recorded lists.

- **Why, unordered:** every launch outside a group gets a barrier, dearer here than the in-order list's own wait (an empty launch 1.74 against 1.06 us, "Finding 5"). ~480 of them cost ~0.3 ms (worked out), more than ~20 small overlaps
  give back.
- **Why, recorded:** assumed, not looked into: a short draft reaches the GPU only when its list is closed. `ARC_BATCH=64` lost 4 - 8 % on this chip in November too (`docs/arc140v-plan.md`).
- `bench/order_probe` says "GO, 11 - 12 % faster a layer" on this chip. Its layer has 6 independent small launches of 24; Qwen4's has none in 30 of 40 layers.
- **Not tried:** groups around the attention's small steps, which have none. At most ~0.1 - 0.2 ms of 28 (estimated from the timelines of 26 December, a gap of 2 - 3 us and the shorter of two steps saved per pair), and less than
  the barriers cost. Merging those pairs into one launch would bring the same without barriers (~0.5 %).
- **Confidence** that the switch is a dead end for Qwen4 here: high. The time between a pass and what its bytes need is in launches that depend on each other; only fewer bytes or fewer launches shorten it.
