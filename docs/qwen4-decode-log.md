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
