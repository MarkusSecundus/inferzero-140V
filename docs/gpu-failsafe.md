# GPU failsafe: hangs, lost devices and error handling

Status (2026-11-23): steps 1-4 of the order below built, with two changes from the design, and the rest still to do.

- **Built:**
  - `gpu_fatal` and the exit codes 3 / 4 / 5 (`src/gpu_fail.h`, `ZE_CHECK`, the launch and wait paths in `zero/clrt.h`);
  - the wait limit with the last kernel's name;
  - the hang marker, `runz --clear-hang`, `ARC_IGNORE_HANG`, `ARC_GPU_FAULT_TEST`;
  - `bench/gpu_guard.ps1` / `.sh`;
  - the launchers: no restart on 3 / 4, and the marker printed. That covers `zero-server.ps1` after a stop while
    loading, `zero-launcher.sh` and its systemd unit (`RestartPreventExitStatus=3 4`), and the docker entrypoint,
    which stays up idle instead of being restarted.
- **Changed from the design:**
  - The limit is **off by default on every GPU** until the longest real waits are measured (`ARC_WAIT_STATS=1`,
    section 2). A wait with a limit may also poll a CPU core in the driver, where the unlimited wait sleeps, and
    that needs its own check on the iGPU. `gpu_guard` sets the limit for every test run instead.
  - The OpenCL path (`src/clrt.h`, which `attn_bench` uses) checks the marker but has no wait limit. `gpu_guard`
    covers it.
- **The `catch (...)` audit (section 1), done:** of the 25 silent ones,
  - the parse fallbacks and the expected out-of-memory tries are narrowed to `std::exception`;
  - the unexpected ones (an engine bound again in a destructor, the access line, `/metrics`, an MCP server's tools)
    log a `W` line with what was being done;
  - a few stay `catch (...)` with a comment that says why: the logger's own lock, the `noexcept` metrics, and the
    out-of-memory appends in the terminal and MCP readers, where a log line could throw again.
  - `serverz` has the top-level `catch` now, as `runz` had.
- **Not built yet:**
  - a top-level `catch` in the other tools' `main`;
  - a split model's shards ending through `gpu_fatal` after their own limit (they still throw `GpuWaitError` as before);
  - the server's `503` to open requests;
  - `--edge` in `attn_bench` / `xw_peak` (section 6).
- **The tests of section 7, run 2026-11-23 on the 125H with the user's go-ahead**, each through `gpu_guard`:
  - `ARC_GPU_FAULT_TEST=hang` on the 4B: the message, the marker (`kind=hang`, `program=runz`, this boot) and exit
    code 3. The next start was refused by `gpu_guard` and by `runz` itself (code 3, the restart message), and
    `runz --clear-hang` deleted the marker.
  - `ARC_GPU_FAULT_TEST=lost`: exit code 4, `kind=lost`.
  - `gpu_guard -TimeoutS 5` with a 30 s sleep: killed at 5 s, code 124, no marker, the lock gone.
  - The 4B's `--dump-logits` (a prompt and 32 generated tokens): runz at 0e9c42a, from before the failsafe, against
    e9253d2 with the guard's limit on (170 s). The two files are the same bit for bit.

Written after two forced restarts of the development laptop on 2026-11-23. A new attention kernel (X8_SLM R3) hung at a 20-token test. Windows did not reset the GPU, and more GPU work was then sent to it. The Core Ultra 5 125H's iGPU also drives the screen, so the screen froze. The second restart followed Modern Standby while the machine was busy.

## Goals

1. A hang is noticed, named (the kernel and the program), and the process ends in seconds, not never.
2. One hang stays one hang: nothing in inferzero starts GPU work again until the machine restarts.
3. Errors are handled the same way everywhere: what can be recovered is caught where the work started; what can't ends the process with a clear message and a distinct exit code.
4. No cost on the normal path: the same results bit for bit, and no measurable time.

What it cannot do: if the driver can't stop a kernel that never finishes, the first hang may still freeze the screen until the process exits or the machine restarts. The failsafe keeps that to one, and says which kernel it was.

## 1. Error classes

Every failure is one of three kinds, each with one way of handling it.

| Kind | Examples | Handled by |
|---|---|---|
| **Request error** | bad JSON, prompt longer than the context, unknown model, a file that won't open | `throw` a `std::runtime_error`, caught where the work began: the server fails that one request and goes on, and a tool's `main` prints `error: ...` and returns 1 |
| **Resource error** | out of GPU memory while loading or growing a buffer | `throw GpuError{OutOfMemory}` from the allocation calls only. The loader may catch it and retry with a smaller plan (as it does now); everywhere else it is a request error |
| **GPU fault** | a wait past its limit (a hang), device lost, any other Level Zero failure mid-work | **never caught to carry on**, since the device's state is unknown. One function, `gpu_fatal(kind, detail)`, ends the process (section 3) |

The one exception is a split model (`zero/mgpu/`): a shard's wait past its limit still throws `GpuWaitError`, which `TpEngine` catches to stop the other shards, as now. After that it calls `gpu_fatal` too: the split model is not trusted again.

### try / catch rules

- Catch by `const std::exception&` (or a subclass), never by value.
- `catch (...) {}` that swallows silently is not allowed. Each existing one (for example in `tools/server.cpp`) either logs `LOG_WRN` with what was being done, or is narrowed to the exception it expects.
- No GPU call runs in a `catch` block or a destructor after a GPU fault (the driver's cleanup can hang). `gpu_fatal` uses `_Exit`, not `exit`.
- A `catch` that recovers says in a comment what state it leaves behind (as `run_steps` does with `bind(cur_slot_)`).
- Every program's `main` has one top-level `catch (const std::exception&)`: `LOG_ERR("error: %s")`, return 1. `runz` has it; `serverz` and the tools get the same.

## 2. One wait, with a limit (`zero/clrt.h`)

Today `sync()` and `wait_guarded()` have two paths: an unlimited wait, and 100 ms pieces with a limit used only by split models. Tidy them into one function, `wait_for(what, fn)`, so every list, event and queue wait goes through it.

- **No limit:** one call with `UINT64_MAX`, as now (zero cost).
- **A limit:** 100 ms pieces. Each piece re-reads the limit and the split model's abort flag. Past the limit: `on_timeout(what)`, which is `throw GpuWaitError` on a split model's shard and `gpu_fatal(Hang, what)` otherwise.

The limit (`ARC_GPU_WAIT_S`), as built (2026-11-23; the design above proposed 120 s on iGPUs by default):

| GPU | Default | Why |
|---|---|---|
| every GPU, one-GPU waits | **off** unless `ARC_GPU_WAIT_S` is set (at least 5 s; any value with `ARC_GPU_FAULT_TEST`) | the longest real single waits are not measured yet, and a wait with a limit may poll a CPU core in the driver where the unlimited one sleeps |
| test runs | `bench/gpu_guard.ps1` / `.sh` set it a little below their timeout | the program's own limit names the kernel before the watchdog kills it |
| `bench/gpu_sweep.ps1` / `.sh` | per runz run, 600 s plus its prompt at 20 tok/s, at least 4,096 tokens (`-WaitS` / `--wait-s` sets the 600; 0: none; an `ARC_GPU_WAIT_S` set before is kept), since 2026-12-10 | without it a hung kernel waited 34 minutes until the GPU was lost (#125, an A770 at `ARC_GRF=all=128`); a prompt is one wait to its end (the laptop's 27B: 16K tokens one wait of 125 s), so a fixed limit would stop long contexts |
| split model's shards | `TpEngine`'s own limit; past it the marker is written too (`split=1`) | the failover goes on as before |

- **A driver call that never returns** (2026-12-16, `src/driver_watch.h`): the limits above are on our waits, so none
  fires when the driver itself stands still. Seen on the 125H: Qwen4 on two simulated GPUs, a 1,980-token picture, the
  memory over Windows' budget. Four threads waited for each other's locks inside the Level Zero driver (two launches,
  the driver's own thread and its memory-trim callback), at 0 % CPU. A watcher thread now ends the process
  as a hang (code 3, the marker) when one call stays open for `ARC_GPU_WAIT_S`, 180 s when it is not set;
  `ARC_GPU_WAIT_S=0` starts no watcher. It covers
  launches and every `ZE_CHECK` call, not a split model's worker threads (`TpEngine` gives up on those). The cost is
  two stores a call. `ARC_GPU_FAULT_TEST=stuck` makes the first launch stand still.
- **An encoder that no longer fits** (2026-12-16, `src/encoder_room.h`): a load keeps room for the image / audio encoder,
  which is uploaded with the first picture or clip. Another program may have taken that room since. So before the
  upload, and before its buffers grow for a larger picture, its bytes are compared with the card's free memory:
  Windows' budget less this process's use, Sysman's figure on Linux. Too little: the expert cache gives up slots, up
  to 1 GiB at a time and 8 times, as for a launch out of memory; still too little: the request ends with an error
  that names both. The log says both figures at the first upload, or that the system does not tell: no check
  then. Discrete cards only.
- **The longest wait:** `ARC_WAIT_STATS=1` prints the run's longest single GPU wait at the end, to pick a default for
  iGPUs later.
- **The last kernel launched:** each launch stores its kernel's name pointer in `gpufail::last_kernel`
  (`src/gpu_fail.h`; one store, no string copy). The hang message names it:
  `GPU hang: GPU 0: the work it was given did not finish within 60 s (ARC_GPU_WAIT_S) (the last kernel launched:
  attn_x8, in attn_bench)`. It is the last one *queued*: the launches are asynchronous, so the kernel that hung can
  be an earlier one of the same wait (#125: `moe_route1`, after which the engine waits to read a token's experts,
  named for a hang in any kernel of that layer before it). `ARC_ZE_SYNC_EACH=1` waits after every launch, so the
  name is the kernel that hung (slow; for reproducing a hang only).
  On a split model the name is shared by all its GPUs' threads, so it can be another GPU's. A split GPU's own wait
  past its limit names that GPU's last kernel, `GPU 0: its work did not finish within 120 s (the GPU hangs?; the last
  kernel launched on it: ple_gate)`, and writes it in the hang marker (`zrt::last_k`, kept per thread; #131).
- **A write past a buffer's end:** `ARC_ZE_GUARD=1` (a test mode, 2026-12-22) gives every buffer a 64 KiB guard zone
  after its end. After each kernel the host waits and reads the guard zones of the buffers the kernel was given, and a
  changed byte names the kernel and the buffer (its size, and the file and line that made it). On a GPU with nothing
  mapped past a buffer such a write is a page fault; on the laptop's iGPU it lands in other memory, and this finds it.
  Writes only, and slow; run with `ARC_BATCH=0`. It found #131's fault, `ple_gate` on a split model.
## 3. `gpu_fatal`: the one way out after a GPU fault

`gpu_fatal(kind, detail)`, in `zero/clrt.h`, used by `ZE_CHECK` (through `ze_fail_hook`, which exists), by `wait_for`'s timeout, and by device-lost results:

1. `LOG_ERR` one line: the kind, the detail, the last kernel, the program.
2. Writes the hang marker (section 4) for hangs and lost devices. An out-of-memory error at a Level Zero call mid-work doesn't write it.
3. Flushes the log, then `_Exit` with a code per kind:

| Exit code | Meaning |
|---|---|
| 1 | an error as today (request or other) |
| 3 | the GPU's work did not finish within the limit (a hang) |
| 4 | device lost (the driver reset the GPU) |
| 5 | another Level Zero failure mid-work |
| 6 | `runz --must-fit`: the model and the context do not fit the GPU share (3 before 2026-11-23, which is now a hang) |

The launchers (`scripts/zero-server.ps1`, `zero-launcher.sh`, and the docker entrypoint) don't restart the server on 3 or 4. They print the marker's text and "restart the computer before using the GPU again". A restart loop on a hung GPU is what made today worse.

The server answers the requests still open with `503 GPU failure: <kind>` before exiting, if it can without touching the GPU: a flag the HTTP threads check, and a 1-second grace. No GPU call is made after the fault.

## 4. The hang marker: one hang stays one

The file is `%USERPROFILE%\.inferzero\gpu_hang.txt` (on Linux `~/.inferzero/gpu_hang.txt`), written atomically (a temporary file, then a rename), as `key=value` lines:

```
time=2026-11-23T03:51:40Z
program=attn_bench
kernel=attn_x8
kind=hang
gpu=Intel(R) Arc(TM) Graphics
boot=<this boot's id>
grid=4096x1x1
local=256x1x1
pci=0000:00:02.0
integrated=1
queued=3
queued_kernels=attn_prep@17/512,attn_q8@17/512,attn_x8@17/512
layer=17
rows=512
elapsed_s=84.2
```

- **What ran** (since 2026-11-30, #114), so a rare hang can be read from the marker alone. These are the last launch *queued*, not the one that hung: launches are asynchronous, so the kernel that hung may be an earlier one of the same pass.
  - `grid=` / `local=`: the last launch's global and work-group sizes.
  - `layer=` / `rows=`: the last layer queued and its token rows (`-1`: none yet, or a model whose forward pass does not go through
    `run_layer`, such as Flash Next's or DeepSeek-V4.1's own layer loops).
  - `bytes=`: that launch's bytes, where its code knows them (`launch_bytes`).
  - `pci=` / `integrated=`: the GPU's PCI address and whether it's an iGPU, read when the device opened (no GPU call after the fault).
  - `elapsed_s=`: seconds since the process started.
  - `queued=` / `queued_kernels=` (since 2026-12-22): how many kernels were queued on that GPU since its last finished
    host wait, and the newest 64 of them, oldest first, each `name@layer/rows`. The kernel that hung is among them.
- **The boot id:** on Linux `/proc/sys/kernel/random/boot_id`. On Windows the boot time (now minus `GetTickCount64`), counted as the same boot within ±2 minutes.
- **The check:** every program built on `clrt.h` checks the marker when it opens the device, before creating a queue. A marker from this boot means it refuses, exit code 3:

  `inferzero: a GPU hang at 03:51 in attn_x8 (attn_bench): restart the computer before using the GPU again (or delete <path>, or set ARC_IGNORE_HANG=1)`
- **Clearing it:** a restart clears it by itself (a marker from an older boot is deleted with an info line). A marker
  more than 12 hours old (its `time=`) is stale and is deleted too (`kStaleS`; on Windows Fast Startup keeps the time
  since boot over a "Shut down"). `runz --clear-hang` deletes it.
- **A marker that can't be read** is ignored with a warning, never treated as a hang: a corrupt file must not lock anyone out.

### Linux discrete cards: probe and clear

On Linux, the `xe` driver resets an engine whose job runs past its timeout, and the card usually works again a moment
later. metalchef1's B60 (#114) lost its device in `decode_w8_sb` on the first 24K prompt after a driver install;
llama.cpp ran on the same card minutes later, while our marker asked for a restart. So since 2026-11-30 (the user:
"probe and clear"):

- **When:** a marker from this boot, of a hang or a lost device, that names a discrete card (`integrated=0`) and its
  PCI address (`pci=`), under Linux. The decision is `probe_allowed` in `src/gpu_fail.h`, tested host-only by
  `tests/test_hang_probe.cpp`.
- **The probe** (`hang_probe`, `zero/clrt.h`), on the card the marker names, in a context of its own, before any
  other GPU work:
  - it fills a 1 MiB buffer with one pattern and its first 4 KiB with another, using the driver's fill kernels on
    the compute engine;
  - it copies the buffer back to host memory and compares every word;
  - it waits at most 10 s for the GPU;
  - a watchdog runs from the start of the Level Zero runtime (its init, the device list, the context on the card that
    hung) to the probe's end: past 30 s, a blocked call ends the process with code 3 and the marker stays.
- **Passed:** the marker is deleted with one warning line ("the GPU (0000:03:00.0) was reset by the driver after a lost
  device in decode_w8_sb at ...; a test fill and copy on it ran correctly, so the marker was cleared"), and the program goes on.
- **Failed:** exit code 3, as before, with what went wrong.
- **Unchanged:**
  - an iGPU still needs a restart, because a hung iGPU can freeze the screen (the laptop, 2026-11-23);
  - Windows is as before;
  - a marker written before this change (no `pci=` or `integrated=`) is refused as before;
  - `ARC_IGNORE_HANG=1` still runs anyway;
  - the OpenCL-only path (`src/clrt.h`) has no probe, so it refuses, and a Level Zero program started first clears
    the marker;
  - `bench/gpu_guard.sh` refuses on a marker from this boot, with no probe. It is the laptop's tool for test runs,
    and the developer clears the marker by hand.
- **The driver's job timeout:** `xe` reads it per engine from
  `/sys/class/drm/card*/device/tile0/gt0/engines/ccs*/job_timeout_ms` (root can raise it). A kernel that runs longer
  is reset as a hang. A very long prompt chunk on a slow card can reach it; inferzero's own wait limit
  (`ARC_GPU_WAIT_S`) is separate.
- **A card hidden by `ZE_AFFINITY_MASK`** cannot be probed: the program warns, goes on with its own cards, and the
  marker stays (`marker_elsewhere`). Without a mask, a card that is no longer there refuses the start.
- **With several GPUs:** the marker names the card whose wait failed (its `pci=`), so the probe tests that card,
  whichever GPU 0 is.

## 5. `bench/gpu_guard.ps1` / `gpu_guard.sh`: the watchdog for test runs

For our own GPU tests, mostly the laptop's:

```powershell
.\bench\gpu_guard.ps1 -TimeoutS 60 -- .\bin\attn_bench.exe --edge
```

1. **Refuses to start** when the marker is from this boot and at most 12 hours old (as the engine counts it; both
   guards since #130, where `gpu_guard.sh` refused on a day-old record the engine had stopped counting), or when
   another GPU job is running. That means one of the GPU programs (`runz`, `serverz`, `attn_bench`, `xw_peak`, `gpu_bench`, `ref_forward`), or a lock file `~/.inferzero/gpu_guard.lock` held by a live PID. A lock whose PID is gone is stale and is removed.
2. **Keeps the machine and the screen awake** for the run: `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)`, a request of this process only, not a settings change. Released at the end, also on Ctrl+C (`try / finally`). On Linux, `systemd-inhibit` when it is there. It is tried once first: over SSH polkit can refuse it, and in a container there may be no system bus. When it is refused, the run goes on without it and one warning line says so.
3. **Runs the command** with its output to the console and a log file, and returns its exit code.
4. **On timeout:** kills the process tree. If it is still alive 10 s later (stuck in the driver), it writes the marker with `kind=hang, killed=no` and says so; no further runs start.
5. Exit code 3 or 4 from the command means the marker is there: it prints it and stops.

It has to work in PowerShell 5.1 and 7 (`tests/test_ps_compat.ps1`), and the bash form the same on Linux. On the laptop, every GPU test by the Developer or the Researcher runs through it.

## 6. New kernels with barriers or roles: the edge cases first

The R3 hang was a case no sweep reached first: 20 tokens, shorter than one span.

- `attn_bench --edge` and `xw_peak --edge`: N = 1, 15, 16, 17, 20, 31, 32, 33 and 65; a tail where `M_valid` isn't a multiple of the token group; one span; a partial last block. Each runs as its **own process** under `gpu_guard -TimeoutS 20`, smallest first. One that fails or times out stops the list.
- A kernel loop whose end depends on data (`while`, spin waits) gets an iteration cap, and the result is checked at start, as the bit-for-bit checks are now.
- A static check before any run: every barrier is reached by every work-item on every path. That means counting barriers per path, and no `return` or `continue` that skips one in some sub-groups but not others. It goes into the review checklist.

**Known hang causes so far:**

- **R3 (2026-11-23):** a barrier kernel on a case no sweep reached first, 20 tokens, shorter than one span (above).
- **A pinned expert tier on an iGPU beside its buffers (2026-11-27):** a test build let the laptop's 125H take
  `ARC_XRAM_GB=64`, so 14.7 GiB of pinned host memory sat beside 17.4 GiB of GPU buffers on 32 GB. With `ARC_XBUF=1` the
  35B hung in `moe_quant`. Since then an integrated GPU ignores a hand-set tier (`zero/engine_stream.h`). Memory pressure
  can hang an iGPU, so test builds that bypass an iGPU guard don't run on the laptop.
- **No room kept for Qwen4's image encoder (2026-12-04):** the server's encoder reserve counted only `qwen35` /
  `qwen35moe`, so Qwen4-35B-A3B (`qwen4exp`) got none. Its expert cache took the whole share: 19.94 GiB in use of a
  21.18 GiB budget and about 2 GiB of RAM free before any image. The first image request then put the encoder past the
  budget: generation fell from 11 to 2.8 tok/s. After a saved conversation was switched in, the same request hung
  `moe_gateup_q`. The reserve now counts `qwen4exp` (`tools/server_catalog.h` `encoder_reserve`).

**Checks that stop on the host before a fault:**

- `ARC_CHECK_ROUTES=1` (a debug check, off by default; `zero/engine_moe.h`) reads every MoE layer's routing back on
  the host:
  - each expert id must be in range and each weight finite;
  - before the gate / up kernels, each routed expert must be in the expert cache with its own slot's address in the table.

  A bad one stops the run with the layer, the token and the position, not as a GPU fault in the expert kernels. It
  waits for the GPU a few times a layer, so it is slow. The results are unchanged.

## 7. Testing the failsafe without a real hang

- `ARC_GPU_FAULT_TEST=hang`: `wait_for` acts as if the limit passed on the first wait of the first prompt. Expected: the message, the marker, exit code 3, and the next start refused.
- `ARC_GPU_FAULT_TEST=lost`: the same path as a device lost (code 4).
- `ARC_GPU_FAULT_TEST=stuck`: the first launch never returns; the watcher ends the process (code 3, the marker).
- `ARC_GPU_FAULT_TEST=noroom`: an encoder finds no free memory. Expected: the expert cache gives up
  slots, then the message with both figures, nothing uploaded, and a server that goes on answering requests without a picture.
- `gpu_guard` with a command that sleeps past `-TimeoutS` (no GPU at all): the kill, the marker, the refusal.
- The results unchanged with the default limit on: `runz --dump-logits` the same before and after on the 4B, and the 27B's 4K prompt time the same within noise.

These run only with the user's go-ahead, with the user at the machine.

## 8. The lost Arc 140V of 26 and 28 December 2026: found and repaired

**What it was: a fault of ours.** The experts of a mixture model are found by address: a kernel gets a table of addresses, not the 16.8 GiB themselves. Level Zero must be told so (`zeKernelSetIndirectAccess`), or the driver takes that memory for unused. The engine did that for programs built
with the option `-DXCACHE` and for no others. The new expert kernels of Qwen4 on Xe2-LPG (`moe_xm.cl` since 26 December, 02:17; `moe_xe.cl` since 28 December) and `moe_xs` in `gemm.cl` were built without it.

**What then happens.** Windows asks a process for GPU memory that it has not used since the request before (`PeriodicTrim`, `d3dukmdt.h`). The driver then gives away what no launch was declared to use: at the second request, or at the first if the experts were loaded before the reference point. How often
Windows asks depends on how full the memory is: every 90 s with 21 of 25.5 GiB in use, **dozens of times a second with 24**.

| Recorded with `ARC_CRUMBS=1`, without the repair | 21 GiB in use, steady work | a cold start of the server, 24 GiB (below) |
|---|---|---|
| requests until the experts were gone | 2, after ~180 s | 2, 9 s after the first launch |
| memory in use | 20.81 -> 4.04 GiB: **16.77, the whole expert cache** | 22.96 -> 0.93 GiB |
| the GPU was lost | 0.75 s later, `xm_gu1`, one token | 70 s later, `xe_mm`, at the 55th kernel compiled |

What was given away holds its contents until something else gets the memory, so everything can go on for a while with right results. That is why it looked like chance, like heat, like too little RAM, like the compiler.

| | Lost |
|---|---|
| `runz`, without the declaration, runs that lived long enough | **6 of 7**, after 153 - 240 s: prompts and generation. In the seventh the experts were gone too; it ended 31 s later |
| `runz`, with it | **0 of 5 runs of 202 - 238 s** |
| the server started cold, without | **lost** after 137 s, 55 of 206 kernels compiled |
| the server started cold, with it | **ready after 402 s**, 13,692 requests from Windows, 7 answers |

**The cold start** is the case that failed most often (the user's memory of it, and the loss of 26 December, 22:16, with the same messages in the same order): `serverz` with drafting at 230,000 tokens of context, 22.8 GiB for the GPU (what the program of 27 December took at 140,000), 1.6 GiB of RAM free, every kernel
compiled anew. Our kernel cache off (`ARC_NO_KCACHE=1`) is not enough for that: the driver keeps one of its own (`%LOCALAPPDATA%\NEO\neo_compiler_cache`, off with `NEO_CACHE_PERSISTENT=0`). While kernels compile the driver may give away ordinary buffers (4.5 GiB once), which does no harm: it knows them and
brings them back with the next launch that has them as arguments.

**The repair** does not hang on a build option any more: the expert cache's tables are marked (`ZMem::addrs`), and any kernel that is given one is declared (`zrt::declare_indirect`, `zero/clrt.h`). The results are the same bit for bit (32 tokens after a prompt of 3,987), and no cost in speed could be seen: 4,096 tokens at 3,096 and 2,972 tok/s with it, 2,606 and 3,183 without; the chip's heat moves these numbers more.

**The compiler has a say in it, so the engine looks at every load.** The driver heeds the declaration only for kernels that the compiler has marked as reading memory by address (`indirect_stateless_count` in the binary's `.ze_info`; Intel's compute-runtime, `hasIndirectAccess`), and says
nothing otherwise. Today all of these kernels are marked (looked up in the cached binaries of driver 32.0.101.9175). Kernels are compiled anew for every driver, and another compiler might mark otherwise: `zrt::read_marks` reads the mark at each load. If it is missing, the engine says so and
keeps the experts in GPU memory by hand (`zeContextMakeMemoryResident`), which does not depend on the compiler. Tested alone (`ARC_ADDR_DECL=2`): the check below passes.

`ARC_ADDR_DECL`, for tests only: 0 neither (the fault comes back), 2 as if no kernel were marked.

**The check:** `bench\trim_check.ps1 -Model <.gguf>` (~4 minutes) waits for Windows' request and fails if memory in use was given away. Run it when a kernel with addresses in it is new. It says `FAIL` without the repair and `PASS` with it or with the fallback alone. Its first two forms passed without the repair as well: one ran in precise mode, which takes other kernels; the
other saw only one request. So it needs two, ~4 minutes, and says which kernels with addresses ran.

**Two more faults, found by reading the code around it** (older; only after a launch was refused for lack of memory, when the expert cache gives back a gigabyte, `XCache::shrink`):

- A token whose experts are partly cached reads a copy of the address table. The copy kept the old addresses, some of them in the piece just freed. It is written again now (`row_copy`).
- The cached experts of such a token run before `ensure()`, so the cleanup took the layer before for the one in use and could give away experts the refused launch needed: wrong results without a message. It knows the layer now (`XCache::running`). Not seen to happen, found by reading.

Shown with `ARC_XCACHE_GB=10 ARC_XCPU=0` and `ARC_FAKE_OOM=1511` or `2003` (one launch in so many reported as refused; 24 tokens): the program of 27 December lost the GPU in one of the two. Now nine cleanups in either, and the same bits as without any.

**Which losses does it explain?** Shown for the load of 28 December, 10:49, for the provoked ones, and by the same course for 26 December, 22:16. For the others nothing was recorded, but the kernels concerned ran and the pattern fits: 26 December from 18:08 on (22 - 23 GiB in use, so Windows did not wait 90 s),
28 December 06:37 and 09:00. Losses before 26 December 02:17 have other causes.

**What had misled us**

- "The last kernel launched" is the last one *queued*. In the losses during prompts it was 2,400 - 2,600 launches ahead of the one that ran.
- "Out of device memory" may be the driver's answer for a GPU that is already lost (28 December, 12:00: the same loss ended with code 5 and without a marker).
- The first suspect was the driver's own list of memory to give away, in which Intel repaired a fault on 24 November 2026 (compute-runtime b7505059). It is not needed for the explanation, and whether it does any harm here is not known.

**The tools**

- `ARC_CRUMBS=1` (one GPU): every launch signals when it is done, a thread follows. After a loss the marker says which kernel really ran (`ran=`), since when (`ran_ms=`: ~8,000 would be Windows' time-out, a few hundred a bad access), what came before and after, and Windows' requests with the memory in
  use before and half a second after (`trim_..._before=`). At the end of a run without a loss it prints the requests too, and at once a warning when experts were given away (`ARC_CRUMBS=2`: when anything was, for steady work).
- `zero/trim_log.h`: the listener for Windows' requests.

## Order

1. The error classes and `gpu_fatal` (sections 1 and 3), the `catch (...)` audit, and the exit codes in the launchers.
2. `wait_for` with the limit and the last kernel's name (section 2); the longest-wait measurement before the 120 s default.
3. The hang marker (section 4).
4. `gpu_guard.ps1` / `.sh` (section 5), and from then on every laptop GPU test through it.
5. `--edge` in attn_bench and xw_peak (section 6). Then R3 again.

The steps come in one or two commits, with a CHANGELOG entry, a note in `docs/tuning.md` (what happened, what the failsafe does), and `docs/logging.md` for the new messages.

## See also

- [docs/device-lost-recording.md](device-lost-recording.md): an earlier "device lost" case (2026-11-10, recording a meeting with Qwen3-ASR). There the crashes were Windows' TDR resets and a freed allocation in the argument cache, and what `ARC_ZE_SYNC_EACH` / `ARC_ZE_WATCH` show.
