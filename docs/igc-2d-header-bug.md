# The 2D block load header miscompile in `moe_xs` (side branch `igc-2d-header-bug`)

Status on 2026-12-16: found and explained from the disassembly; no minimal reproduction yet, not reported to Intel.
This branch holds the code that shows it. Everything below is what was known when the branch was made.

## 1. What it is

`gemm.cl moe_xs` (the experts' gate / up with the IQ4_XS weights decoded inside the GEMM, `ARC_MOE_XS`) has a form
that reads each tile's activation rows with one 2D block load per 8 rows (`-DMOE_XA2D`, `ARC_MOE_XS=3`):

```c
ushort dd[16];
intel_sub_group_2d_block_read_8b_8r32x2c(aq, K, M, K, (int2)(s * 256 + j * 64, r0 + mg), dd);
```

`s` is the superblock (256 values of K), `j` the 64-value chunk in it, `r0` the tile's first slot row, `mg` 0 or 8.
A sub-group handles `XS_TPS` tiles a pass (the loop over `q`, unrolled, with `if (t >= t_end) break;` between tiles:
uniform within the sub-group, since `t` depends only on the sub-group's index).

- **`XS_TPS=1`: correct.** Logits bit for bit with the decode + GEMM path, repeatable (2 processes).
- **`XS_TPS=2`: wrong.** Logits differ from the reference, and differ between two runs of the same command. Both with
  1 and 2 column groups (`XS_CG`).
- The same kernel with ordinary row loads (`intel_sub_group_block_read_us`) of the same gathered buffer, with 2 tiles:
  correct, bit for bit. So the gather (`moe.cl moe_gather_a`) and the data are right; the 2D load in the 2-tile code
  is what goes wrong.
- The same 2D load in `gemm -DMOE_TILES -DMOE_X2D` (one tile per loop iteration, no local memory): correct (default for
  the down projection since 831d4064).

## 2. The cause, from the disassembly

A 2D block load takes its surface and coordinates from a header register: qword 0 the base address, dword 2 width - 1,
3 height - 1, 4 pitch - 1, **5 the x coordinate (bytes)**, 6 the y coordinate (rows), 7 the block shape. The compiler
splits `x = s * 256 + j * 64` into the header's dword 5 (`s << 8`) and an immediate offset on the send (`0x40000` =
+64, `0x80000` = +128 ...).

**1 tile (correct)**, `XS_TPS=1`: before the tile's first load, dword 5 and 6 are both written (`r254.6` holds `s`):

```
(W)     shl (1|M0)               r187.5<1>:d   r254.6<0;1,0>:d   8:w
(W)     mov (1|M0)               r187.6<1>:d   r206.0<0;1,0>:d
        ...
        send.ugm (1|M0)          r23      r187  null:0  0x0   0x02800003  {I@4,$3} // load_block2d.ugm.d8.a64
```

**2 tiles (wrong)**, `XS_TPS=2`: the first tile's code (asm lines ~458-956, 8 loads) writes only dword 6 (y) before
its loads; nothing in it writes dword 5:

```
L5744:
(W)     shl (1|M0)               r1.0<1>:q     r254.6<0;1,0>:ud  3:w
(W)     mov (1|M0)               r105.6<1>:d   r142.0<0;1,0>:d
        ...
        send.ugm (1|M0)          r24      r105  null:0  0x0   0x02800003  {I@4,$18} // load_block2d.ugm.d8.a64
```

Dword 5 is written only in the second tile's code (asm line 1138):

```
L14832:
(W)     shl (1|M0)               r105.5<1>:d   r254.6<0;1,0>:d   8:w
(W)     mov (1|M0)               r105.6<1>:d   r145.0<0;1,0>:d
        ...
        send.ugm (1|M0)          r22      r105  null:0  0x0   0x02800003  {I@4,$13} // load_block2d.ugm.d8.a64
```

The only other write of `r105.5` is before the loops (`mov r105.2:uq 0x7FF`: dwords 4 and 5, x = 0). So the first
tile's loads use x = 0 until a second tile has run, and after that the column of the superblock the last second tile
ran: from superblock 1 on, the first tile reads the previous superblock's activations. Every listed write of `r105`
in the 2-tile kernel (`grep r105` over the asm): lines 365-370 (setup), then only dword 6 in the first tile, dwords 5
and 6 at 1138, then dword 6 again.

It looks like the compiler treated dword 5 as already set when it reaches the first tile, which holds only if the
second tile of the previous iteration ran and `s` did not change (neither is true).

**Why this is not our code:** the source computes the same `(int2)` coordinate in both tiles; the `break` between
tiles is uniform within the sub-group at run time (all the 2D load extension asks); the 1-tile build of the same
source is right; the arguments (64-byte aligned base, width = pitch = K = 2048 bytes, height = the slot count, x a
multiple of 64) meet the extension's rules and are the same in the correct `MOE_TILES` use.

**Not explained yet:** why results changed from run to run. The stale x is deterministic per hardware thread; the
variation may come from which tiles a thread gets (work-group scheduling) or from rows past the chunk's slots (stale
data from earlier chunks, only in rows whose sums are dropped). A minimal reproduction should tell.

## 3. Versions

- GPU: Arc 140V (Lunar Lake, Xe2-LPG), Windows 11, driver 32.0.101.9175 (the kernel cache folder `drv-32.0.101.9175`).
- `ocloc` 2026.2 (`ocloc --version`: 32.0.101.9028 (26.35)), disassembly with `ocloc disasm -file X.bin -dump dir
  -device lnl`.
- Build options of the two binaries (from `ARC_KLIST=1`):
  - correct: `-cl-std=CL3.0 -cl-mad-enable -cl-intel-256-GRF-per-thread -DACT32 -DQTYPE=101 -DMOE_XS -DXS_NSB=8
    -DXS_WY=8 -DXS_TPS=1 -DXS_CG=1 -DXMX -DTP=8 -DMOE_XA2D -DNO_SG8` (cache file `26a6f2c4cbec58a1.bin`)
  - wrong: the same with `-DXS_TPS=2` (`51448614f3af1ecc.bin`)
  The hashes change whenever `gemm.cl` changes; `ARC_KLIST=1` prints the current ones.

## 4. Reproducing it with this branch

Build `runz` (`.\build.ps1 zero\runz.cpp`), then (each GPU run through `bench\gpu_guard.ps1`):

```powershell
$env:ARC_FN_PRECISE = "0"      # fast mode
$env:ARC_MOE_X2D = "3"         # at process start: makes the gather buffer moe_aqs_
$env:ARC_MOE_XS = "3"          # the 2D form
$env:ARC_MOE_XS_2D_ANY_TPS = "1"   # this branch only: lift the 1-tile limit
$env:ARC_MOE_XS_TPS = "2"      # 2 tiles a sub-group: wrong; 1: right
bin\runz.exe <Qwen4-35B-A3B-UD-IQ4_XS.gguf> --mtp --ctx 16384 --text-file <a ~4K-token text> --n 64 --dump-logits x.bin
```

Compare `x.bin` against a run with `ARC_MOE_XS=0` (`Get-FileHash`). For the assembly, add `ARC_KLIST=1` and a
4K-token prompt (short prompts don't reach the expert GEMM), find the line with `-DMOE_XA2D` and `-DXS_TPS=2`, and
`ocloc disasm` its `.bin` from `%USERPROFILE%\.inferzero\kernels\drv-<driver>\`; the kernel is `.text.moe_xs.asm`.

Measured (4K tool turn, `turn_tool4k.txt`, 64 tokens):

| Form | Logits against `ARC_MOE_XS=0` |
|---|---|
| `XS=3`, TPS 1, CG 2 (2 processes) | bit for bit, and the same as each other |
| `XS=3`, TPS 2, CG 1 (2 processes) | differ, and differ from each other |
| `XS=3`, TPS 2, CG 2 | differ |
| `XS=3`, TPS 1, with `ARC_MOE_XS_SYNC=1` (queue drained after the gather), `ARC_MOE_XS_2DUP=1` (2D in the up pass only), `ARC_MOE_XS_GRF128=1` (default register file) | all bit for bit; these were all at TPS 1, so they only show those factors don't break the 1-tile form |
| `XS=1` (row loads) and `XS=2` (tiled gather), TPS 1 | bit for bit |

## 5. Speed of the forms (why the 2D form is worth having)

The Arc 140V, Balanced mode, fresh prompts, one process each batch (`runz --batch`, cases alternated):

| Batch | Default (decode + GEMM) | `XS=1` row loads | `XS=2` tiled gather | `XS=3` 2D loads (TPS 1) |
|---|---|---|---|---|
| 4 rounds: 4K chunk | 725.9 (695.5-753.5) | 703.0 (692.2-778.0) | 764.7 (704.8-790.2) | **804.7 (780.1-818.7)** |
| same: 4K tool turn | 734.3 (646.5-761.1) | 767.7 (704.4-775.6) | 690.5 (685.1-749.7) | 758.5 (707.3-786.9) |

A noisy process (the default's generation drifted +4.1 % over the run); only the 2D form's 4K chunk is clearly ahead
(its whole range above the default's best). Earlier, in quieter processes: `XS=1` 717.3 against 694.3 (4K chunk) and
700.7 against 668.8 (tool turn); in a slow process 571.4 against 564.0.

The 6-round batch (one process, generation drift +0.5 %: a quiet one), medians and ranges:

| | Default | `XS=1` row loads | `XS=3` 2D loads (TPS 1) |
|---|---|---|---|
| 4K chunk | 728.9 (687.0-755.2) | 753.7 (708.6-760.0), +3.4 % | **778.3** (651.4-787.5), **+6.8 %** |
| 4K tool turn | 694.2 (614.9-747.5) | 729.6 (724.4-769.3), +5.1 % | **754.8** (740.9-791.3), **+8.7 %** |

Same tokens in every case. The order default < row loads < 2D loads holds in both prompts: the 2D form is the
fastest found, about another +3 % over the new default.

Costs of `XS=2` / `XS=3`: the gather buffer `moe_aqs_` (S rows of n_embd int8 + scales: ~72 MB at 4K chunks, ~144 MB
at 8K) and one gather a layer (~61 ms a 4K chunk for `moe_gather_a`). Today it is made only when the process starts
with `ARC_MOE_X2D=3`.

`XS=2`'s gather (`moe_gather_t`) was rewritten on this branch to write coalesced (a work-item one slot's 64-byte chunk,
consecutive work-items consecutive slots); before, it was 5 % slower than the default for its scattered writes.

## 6. What this branch holds beyond gyro-s5 (5768c3c9)

- `ARC_MOE_XS` default 1 on Xe2-LPG (the fused decode with row loads; confirmed in a normal-speed process).
- `moe_gather_t` coalesced (`XS=2`), bit for bit.
- The 2D form back as `XS=3` (`-DMOE_XA2D`, gather by `moe_gather_a`), limited to one tile, with
  `ARC_MOE_XS_2D_ANY_TPS=1` to lift the limit, and the diagnostic switches `ARC_MOE_XS_SYNC`, `ARC_MOE_XS_2DUP`,
  `ARC_MOE_XS_GRF128` (debug only: remove before such code goes to a main branch).
- No CHANGELOG / before-after rows yet for these.

## 7. Next steps

1. **Minimal reproduction** (scratch folder, not the repo): a ~40-line kernel with a 2D block load in a loop of two
   unrolled "tiles" with a uniform `break` between them, the coordinate's x depending on the loop counter; a small
   host that fills a buffer with known bytes and checks what each tile read. It should fail with 2 tiles and pass
   with 1. Shrinking can make the bug vanish: keep the local memory, the barrier and 256 registers if needed.
2. Check the newest Intel driver (a download and install: the user's decision) to see if it is fixed already.
3. Report at github.com/intel/intel-graphics-compiler (issues) with the reproduction, `ocloc` commands, the
   disassembly excerpt above, the versions. Posting is public: the user reviews and posts (or approves posting).
4. For inferzero: decide whether `XS=3` becomes the default (+3 % over `XS=1` in the 6-round batch; still to check:
   the gather buffer's memory against the expert cache at 80K / 140K context, and the buffer made by default rather
   than only under `ARC_MOE_X2D=3`), keeping the one-tile limit and bit-for-bit checks whenever `moe_xs`'s shape changes.
