# bench\buf_liveness.ps1: which per-chunk GPU buffers are never live at the same time, from an ARC_BUF_TRACE file.
# Make the trace (one prompt; its row count is the -T below):
#   $env:ARC_BUF_TRACE = "trace.txt"; bin\runz.exe model.gguf --mtp --ctx 16384 --text-file prompt.txt --n 2
# then: bench\buf_liveness.ps1 -Trace trace.txt -T <rows of the pass> [-MinMB 4] [-Out intervals.tsv]
# It traces what one configuration (model, mode, chunk size, GPU kind) runs: a sharing it finds holds for that one.
#  (-T 0: the whole trace as one pass; -Pairs: each buffer's list of the others live at the same time)
param([string]$Trace, [int]$T = 3987, [double]$MinMB = 4, [string]$Out = "", [switch]$Pairs)
# ARC_BUF_TRACE analysis, exact form: the per-chunk buffers' (engine_alloc.h) live intervals in one forward pass (the
# layers marked "L <il> $T" and the launches after them up to the next pass), and which large ones are never live
# at the same time. Each buffer argument is a read (const), a write, or a read and a write:
#  - gemm / gemv / moe_xs / moe_rg's C: read and written when the launch's accumulate is not 0, else written;
#  - the outputs checked by reading their kernels (the list below): written;
#  - hc_norm_quant's res: read and written; any other non-const argument: read and written (the safe default).
# A buffer whose first access after the pass is a read lives on to its end (and from its start, if read before
# written in the pass).
# (the repository: kernel signatures from zero\kernels, buffer names from their sites)
$wt = Split-Path $PSScriptRoot -Parent
$writeOnly = @{
  "moe_gateup_q.h" = 1; "moe_down_q.y" = 1; "mtp_concat_hc.out" = 1; "ple_gate.gated" = 1; "ple_gate.nrm" = 1
  "gdn_conv.out" = 1; "hc_down1.part" = 1; "hc_down1.rinv" = 1; "hc_norm_quant.xn" = 1; "hc_norm_quant.aq" = 1
  # (moe_xm.cl, hc_xm.cl, head_q.cl, 2026-12-26: read)
  "xm_mm.out" = 1; "xe_mm.out" = 1; "xs_mm.out" = 1; "xs_stage.w" = 1; "xs_stage.sc" = 1; "xm_gather.out" = 1;
      "xm_gather.span" = 1; "xm_quant.out" = 1; "xm_quant.fs" = 1
  "xm_scale.fs" = 1; "xm_scale.rt" = 1; "xm_combine.out" = 1; "xm_gu1.out" = 1; "xm_dn1.out" = 1
  "xm_quant1.a" = 1; "xm_quant1.fs" = 1; "xm_rows.xs" = 1; "hx_in.xh" = 1; "hx_out.x" = 1; "hx_in1.xh" = 1;
      "hx_ple_gate.gs" = 1; "hx_ple_tail.out" = 1
  "hx_down.p" = 1; "hx_lo.a" = 1; "hx_lo.g" = 1; "hx_up.mixed" = 1; "hx_quant.aq" = 1
  "hx_quant.asc" = 1; "hx_down.rinv" = 1; "hx_stage_down.o" = 1; "hx_stage_up.o" = 1; "dt_mv.C2" = 1; "qx_list.tl" = 1;
      "qx_list.cnt" = 1; "qx_attn.out" = 1; "xp_list.tl" = 1; "xp_list.cnt" = 1; "xp_attn.out" = 1; "qs_keys.k8" = 1;
      "qs_keys.ks" = 1; "qs_query.q8" = 1; "qs_query.qs" = 1; "qs_score.sc" = 1; "qs_select.mask" = 1; "xg_rotq.a" = 1;
      "xg_rotq.fs" = 1; "xg_gather.out" = 1; "xg_gather.span" = 1; "xg_mm.out" = 1; "xg_quant.out" = 1;
      "xg_quant.fs" = 1; "xg_quant1.out" = 1; "xg_quant1.fs" = 1; "xg_combine.out" = 1; "xg_gu1.out" = 1;
      "xg_dn1.out" = 1; "hx1_down.p" = 1
  "hx1_down.sq" = 1; "hx1_down.gw" = 1; "hx1_up.mp" = 1; "hx1_quant.mixed" = 1; "hx1_quant.aq" = 1
  "hx1_quant.asc" = 1; "hx1_quant.a1" = 1; "hx1_quant.f1" = 1; "hq_in.qa" = 1; "hq_in.as" = 1
  "hq_in.sa" = 1; "hq_score.lg" = 1
  # (one token's merged launches and the choice of key blocks for small passes, 2026-12-26 evening: read)
  "hx1_up.mixed" = 1; "hx1_up.aq" = 1; "hx1_up.asc" = 1; "hx1_up.absum" = 1; "xm_dn1.hco" = 1
  "dt_mv.cout" = 1; "dt_mv.ab" = 1; "gl_step.aq" = 1; "gl_step.asc" = 1; "gl_step.absum" = 1
  "moe_side1.a1" = 1; "moe_side1.f1" = 1; "moe_side1.out" = 1; "attn_comb_gate.aq" = 1; "attn_comb_gate.asc" = 1
  "attn_comb_gate.absum" = 1; "attn_dsplit.part" = 1; "qsa_tq.q8" = 1; "qsa_tq.qs" = 1; "rope_table_q.rt" = 1
  "gx_conv.y" = 1; "gx_conv.g" = 1; "gx_recur.o" = 1; "gx_norm.out" = 1; "gx_gates.g" = 1; "gx_fuse.o" = 1;
      "rd_decode.wq" = 1
  "gx_nrot.out" = 1; "gx_nrot.asc" = 1; "gx_state.cstate" = 1; "xt_rot.out" = 1; "xt_rot.asc" = 1
  "gemm_xt.C" = 1; "gemm_xl.C" = 1
  # (a check of 2 - 4 rows of drafts, 2026-12-29: read)
  "xm_dn4.hco" = 1; "moe_side4.a1" = 1; "moe_side4.f1" = 1; "moe_side4.out" = 1; "hx1_downg.p" = 1; "hx1_downg.sq" = 1;
      "hx1_downg.gw" = 1
  "ar_union.ul" = 1; "ar_attn.part" = 1; "dt_mv.cpre" = 1; "dt_mv.craw" = 1
  "hc_norm_quant.asc" = 1; "hc_norm_quant.absum" = 1; "hc_gemm_f32.C" = 1; "moe_quant.hq" = 1; "moe_quant.hsc" = 1
  "attn_combine.out" = 1; "attn_prep.qout" = 1; "attn_prep.qi" = 1; "attn_prep.qsc" = 1; "attn_decode.part" = 1
  "swiglu_quant.aq" = 1; "swiglu_quant.asc" = 1; "swiglu_quant.absum" = 1; "attn_gate_quant.aq" = 1;
      "attn_gate_quant.asc" = 1
  "attn_gate_quant.absum" = 1; "gated_norm_quant.aq" = 1; "gated_norm_quant.asc" = 1; "gated_norm_quant.absum" = 1
  "hc_gate_mean_quant.aq" = 1; "hc_gate_mean_quant.asc" = 1; "hc_gate_mean_quant.absum" = 1; "hc_lo_quant2.aq" = 1
  "hc_lo_quant2.asc" = 1; "hc_lo_quant2.absum" = 1; "decode_w8_vb.wq" = 1; "decode_w8_vb.wh" = 1; "decode_w8_sb.wq" = 1
  "decode_w8_sb.wh" = 1; "qsa_qpack.qp" = 1; "qsa_tq.qx" = 1; "qsa_score_x.sc" = 1; "qsa_score_rt.sc" = 1;
      "attn_q8.out" = 1; "attn_fx.out" = 1; "gdn_recur.o" = 1; "gdn_recur.Sout" = 1
}
$accK = @{ "dt_mv" = 1; "gemm" = 1; "gemm_xw" = 1; "gemv" = 1; "gemv_mt" = 1; "moe_xs" = 1; "moe_rg" = 1 }
$lines = [IO.File]::ReadAllLines($Trace)

# ---- kernel signatures: name -> list of signatures; each a list of (const pointer, pointer, name)
$sig = @{}
foreach ($cl in Get-ChildItem "$wt\zero\kernels" -Recurse -Include *.cl) {
  $src = [IO.File]::ReadAllText($cl.FullName)
  # (a macro that stands for more parameters, #define DT_GARG , __global float* cstate, ..: its longest definition in
  # the file)
  $mac = @{}
  foreach ($d in [regex]::Matches($src,
      '(?m)^[ \t]*#define[ \t]+(\w+)[ \t]+(,[ \t]*(?:__global|__constant|int|float)[^\r\n]*)')) {
    $v = $d.Groups[2].Value -replace '//.*$', ''
    if (-not $mac.ContainsKey($d.Groups[1].Value) -or $mac[$d.Groups[1].Value].Length -lt $v.Length) {
        $mac[$d.Groups[1].Value] = $v }
  }
  foreach ($m in [regex]::Matches($src, '__kernel\s+void\s+(\w+)\s*\(([^{]*?)\)\s*\{', 'Singleline')) {
    # (of #ifdef A / #else B / #endif in the list the first alternative: both would move the arguments after them)
    $plist = $m.Groups[2].Value -replace '(?s)#else\b.*?#endif', '#endif'
    # (twice: one may stand in another)
    foreach ($again in 1, 2) { foreach ($w in @($mac.Keys)) { if ($plist -cmatch "\b$w\b") {
        $plist = $plist -creplace "\b$w\b", $mac[$w] } } }
    $ps = @(($plist -replace '//[^\n]*', '' -replace '#[^\n]*', '') -split ',' | ForEach-Object { $_.Trim() } |
        Where-Object { $_ })
    $arr = @($ps | ForEach-Object {
        $isp = $_.Contains('*')
        $nm = if ($isp -and $_ -match '\*\s*(?:restrict\s+)?(\w+)') { $Matches[1] } elseif ($_ -match '(\w+)\s*$') {
            $Matches[1] } else { "" }
        [pscustomobject]@{ cst = ($_ -match '\bconst\b') -and $isp; ptr = $isp; name = $nm } })
    if (-not $sig.ContainsKey($m.Groups[1].Value)) { $sig[$m.Groups[1].Value] = @() }
    $sig[$m.Groups[1].Value] += , $arr
  }
}
function ArgOf([string]$k, [int]$i) { if ($sig.ContainsKey($k) -and $i -lt $sig[$k][0].Count) {
    return $sig[$k][0][$i] } return $null }
function IsConst([string]$k, [int]$i) {
  if (-not $sig.ContainsKey($k)) { return $false }
  foreach ($s in $sig[$k]) { if ($i -ge $s.Count -or -not $s[$i].cst) { return $false } }
  return $true
}
function AccIndex([string]$k) { if (-not $sig.ContainsKey($k)) { return -1 }; $s = $sig[$k][0]; for ($i = 0;
    $i -lt $s.Count; $i++) { if ($s[$i].name -eq 'accumulate' -or ($k -eq 'dt_mv' -and $s[$i].name -eq 'add')) {
    return $i } }; return -1 }
# (r, w) of argument i of kernel k at a launch with scalar values sc
function Get-ArgDir([string]$k, [int]$i, $sc) {
  if (IsConst $k $i) { return @($true, $false) }
  $a = ArgOf $k $i
  $nm = if ($a) { $a.name } else { "" }
  if ($accK.ContainsKey($k) -and $nm -eq 'C') {
    $ai = AccIndex $k
    if ($ai -ge 0 -and $sc.ContainsKey($ai)) { return @(($sc[$ai] -ne 0), $true) }
    return @($true, $true)
  }
  if ($writeOnly.ContainsKey("$k.$nm")) { return @($false, $true) }
  $script:unk = "$k.$nm"
  return @($true, $true)
}

# ---- buffers
$mem = @{}; $srcCache = @{}
foreach ($l in $lines) {
  if ($l[0] -ne 'M') { continue }
  $p = $l -split ' ', 6
  $site = $p[5]; $nm = $site
  if ($site -match '^(.*):(\d+)$' -and $Matches[1] -ne '?') {
    $file = $Matches[1]; $ln = [int]$Matches[2]
    if (-not [IO.Path]::IsPathRooted($file)) { $file = Join-Path $wt $file }
    if (-not $srcCache.ContainsKey($file)) { $srcCache[$file] = if (Test-Path $file) {
        [IO.File]::ReadAllLines($file) } else { $null } }
    $sl = $srcCache[$file]
    if ($sl -and $ln -ge 1 -and $ln -le $sl.Count) {
      $txt = $sl[$ln - 1]
      if ($txt -match '(\w+(\[\w+\])?)\s*=\s*(sub|buf|from|clCreate\w*)\(') { $nm = $Matches[1] + "@" +
          $ln } elseif ($txt -match '(\w+_)\s*=') { $nm = $Matches[1] + "@" + $ln } else {
          $nm = (Split-Path $file -Leaf) + ":" + $ln }
    }
  }
  $mem[$p[1]] = [pscustomobject]@{ id = $p[1]; ptr = [Convert]::ToUInt64($p[2], 16); size = [uint64]$p[3];
      owner = $p[4] -eq '1'; name = $nm; site = $site; ev = New-Object System.Collections.Generic.List[long] }
}
$owners = @($mem.Values | Where-Object { $_.owner })

# ---- the pass (-T 0: the whole run as one pass, every chunk, decode, draft and verification pass of the trace: a
#      sharing must hold in all of them)
if ($T -eq 0) {
  $start = 0; while ($start -lt $lines.Count -and $lines[$start][0] -eq 'M') { $start++ }
  $end = $lines.Count
} else {
  $start = [Array]::IndexOf($lines, "L 0 $T"); if ($start -lt 0) { throw "no pass with T $T" }
  $end = $lines.Count
  for ($i = $start + 1; $i -lt $lines.Count; $i++) { if ($lines[$i] -match '^L \d+ (\d+)$' -and
      [int]$Matches[1] -ne $T) { $end = $i; break } }
}
function Parse([string]$l) {
  $p = $l -split ' '; $sc = @{}; $bufs = @()
  for ($j = 3; $j -lt $p.Count; $j++) {
    if ($p[$j] -match '^(\d+)=(-?\d+)$') { $sc[[int]$Matches[1]] = [int64]$Matches[2] }
    elseif ($p[$j] -match '^(\d+):(\w+)$') { $bufs += , @([int]$Matches[1], $Matches[2]) }
  }
  return @($p[2], $sc, $bufs)
}
$unkIn = @{}; $unkOut = @{}
# (a launch's or copy's line -> its buffers' event lists and each one's 2 x written + read: the same lines come back at
# every token, each is parsed once)
$known = New-Object 'System.Collections.Generic.Dictionary[string,object]'
[long]$seq = 0
for ($i = $start; $i -lt $end; $i++) {
  $l = $lines[$i]
  if (-not $l -or $l[0] -ceq 'M' -or $l[0] -ceq 'L') { continue }
  $u = $null
  if (-not $known.TryGetValue($l, [ref]$u)) {
    $evs = New-Object System.Collections.Generic.List[object]; $rw = New-Object System.Collections.Generic.List[long]
    if ($l[0] -eq 'K') {
      $kn, $sc, $bufs = Parse $l
      foreach ($b in $bufs) { if ($mem.ContainsKey($b[1])) { $script:unk = $null; $d = Get-ArgDir $kn $b[0] $sc;
          if ($script:unk) { $unkIn[$b[1] + " " + $script:unk] = 1 }; $evs.Add($mem[$b[1]].ev);
          $rw.Add([long][bool]$d[0] + 2 * [long][bool]$d[1]) } }
      $u = @($evs, $rw)
    } elseif ($l[0] -in 'R', 'W', 'H') {
      $p = $l -split ' '
      if ($mem.ContainsKey($p[1])) { $evs.Add($mem[$p[1]].ev); $rw.Add($(if ($l[0] -eq 'W') { 2 } else { 1 })) }
      $u = @($evs, $rw)
    } else { $u = $false }
    $known[$l] = $u
  }
  if ($u -is [bool]) { continue }
  $evs = $u[0]; $rw = $u[1]
  for ($j = 0; $j -lt $evs.Count; $j++) { $evs[$j].Add(4 * $seq + $rw[$j]) }
  $seq++
}
$N = $seq
# (a view with its buffer's site, inside it: a part of it, Engine::from. What touches the whole touches the part: the
# part's events are both's. So a part has its
# own live intervals, and the whole's say nothing of what goes only through its parts. Until 2026-12-26 such views had
# no name and were left out)
# (two event lists in order into one; the same launch in both: read and written as either says)
function Join-Ev($a, $b) {
  $o = New-Object System.Collections.Generic.List[long]
  $i = 0; $j = 0; $n = $a.Count; $m = $b.Count
  while ($i -lt $n -or $j -lt $m) {
    if ($j -ge $m) { $o.Add($a[$i]); $i++; continue }
    if ($i -ge $n) { $o.Add($b[$j]); $j++; continue }
    $x = $a[$i]; $y = $b[$j]; $p = $x -shr 2; $q = $y -shr 2
    if ($p -lt $q) { $o.Add($x); $i++ } elseif ($q -lt $p) { $o.Add($y); $j++ } else { $o.Add($x -bor $y); $i++; $j++ }
  }
  return , $o
}
$bySite = @{}
foreach ($m in $mem.Values) { if ($m.site -match 'engine_alloc\.h') { if (-not $bySite.ContainsKey($m.site)) {
    $bySite[$m.site] = New-Object System.Collections.Generic.List[object] }; $bySite[$m.site].Add($m) } }
$whole = @{}  # (a part's id -> its buffer's id)
foreach ($g in $bySite.Values) {
  if ($g.Count -lt 2) { continue }
  $s = @($g | Sort-Object { $_.size })
  $add = @{}
  for ($i = 0; $i -lt $s.Count; $i++) {
    if ($s[$i].owner) { continue }
    $c = $s[$i]; $all = $null
    for ($j = $i + 1; $j -lt $s.Count; $j++) {
      $w = $s[$j]
      if ($w.size -gt $c.size -and $c.ptr -ge $w.ptr -and $c.ptr + $c.size -le $w.ptr + $w.size) {
        $whole[$c.id] = $w.id  # (the largest one last)
        $all = Join-Ev $(if ($null -ne $all) { , $all } else { , $c.ev }) $w.ev
        $c.name = "{0}+{1:N1}MB" -f $w.name, (($c.ptr - $w.ptr) / 1MB)
      }
    }
    if ($null -ne $all) { $add[$c.id] = $all }
  }
  foreach ($k in $add.Keys) { $mem[$k].ev = $add[$k] }
}
function Get-Whole($b) { if ($whole.ContainsKey($b.id)) { return $whole[$b.id] } return $b.id }
# (after the pass: whether each buffer's next access is a read)
$after = @{}
for ($i = $end; $i -lt $lines.Count; $i++) {
  $l = $lines[$i]
  if ($l[0] -eq 'K') {
    $kn, $sc, $bufs = Parse $l
    foreach ($b in $bufs) { if (-not $after.ContainsKey($b[1])) { $script:unk = $null; $d = Get-ArgDir $kn $b[0] $sc;
        if ($script:unk) { $unkOut[$b[1]] = $script:unk }; $after[$b[1]] = $d[0] } }
  } elseif ($l[0] -in 'R', 'W', 'H') { $p = $l -split ' '; if (-not $after.ContainsKey($p[1])) {
      $after[$p[1]] = $l[0] -ne 'W' } }
}
"pass: trace lines $start..$end, $N launches / copies"

$res = @()
foreach ($b in $mem.Values) {
  if ($b.ev.Count -eq 0) { continue }
  $iv = New-Object System.Collections.Generic.List[long[]]; $open = $null; $liveIn = $false; $anyW = $false
  foreach ($e in $b.ev) {
    $s = $e -shr 2
    if ($e -band 1) { if ($open) { $open[1] = $s } else { $liveIn = $true; $open = [long[]]@(0, $s) } }
    if ($e -band 2) { $anyW = $true; if ($open) { $iv.Add($open) }; $open = [long[]]@($s, $s) }
  }
  $liveOut = ($after.ContainsKey($b.id) -and $after[$b.id]) -or ($whole.ContainsKey($b.id) -and
      $after.ContainsKey($whole[$b.id]) -and $after[$whole[$b.id]])
  if ($open) { if ($liveIn -or $liveOut) { $open[1] = $N }; $iv.Add($open) }
  # (merge touching intervals: a read-and-write leaves two that meet. $iv is in start order as built; not piped
  #  through Sort-Object, which unrolled a single interval into two numbers: a buffer with one interval overlapped none)
  $mv = New-Object System.Collections.Generic.List[long[]]; $last = $null
  foreach ($x in $iv) { if ($last -and $x[0] -le $last[1]) { if ($x[1] -gt $last[1]) { $last[1] = $x[1] } } else {
      $last = [long[]]@($x[0], $x[1]); $mv.Add($last) } }
  $span = 0; foreach ($x in $mv) { $span += $x[1] - $x[0] + 1 }
  $res += [pscustomobject]@{ b = $b; iv = $mv; keep = ($liveIn -or $liveOut); written = $anyW; span = $span }
}
# (and views without a site, Engine::from, that lie in an allocation behind views of engine_alloc.h: a second way into
# the same bytes)
$packs = @($owners | Where-Object { $o = $_; @($mem.Values | Where-Object { -not $_.owner -and
    $_.site -match 'engine_alloc\.h' -and $_.ptr -ge $o.ptr -and $_.ptr -lt $o.ptr + $o.size }).Count -gt 1 })
foreach ($r in $res) { if (-not $r.b.owner -and $r.b.site -match '^\?') { foreach ($o in $packs) {
    if ($r.b.ptr -ge $o.ptr -and $r.b.ptr -lt $o.ptr + $o.size) { $r.b.name = "view in " + $o.name;
    $r.b.site = "engine_alloc.h view"; break } } } }
$big = @($res | Where-Object { $_.written -and $_.b.size -ge $MinMB * 1MB -and $_.b.site -match 'engine_alloc\.h' } |
    Sort-Object { $_.b.size } -Descending)
"---- per-chunk buffers written in the pass, >= $MinMB MB: name, MB, intervals, live share, kept across passes"
foreach ($r in $big) { "{0,-24} {1,8:N1} MB {2,4} iv {3,6:P0} {4}" -f $r.b.name, ($r.b.size / 1MB), $r.iv.Count,
    ($r.span / [double]$N), $(if ($r.keep) { "kept" } else { "" }) }
# (both lists in order, their own intervals apart: one walk along both; asked twice for a pair, by the check and by the
# packing)
$ovl = @{}
function Overlap($a, $b) {
  $k = if ([string]::CompareOrdinal($a.b.id, $b.b.id) -lt 0) { $a.b.id + " " + $b.b.id } else { $b.b.id + " " +
      $a.b.id }
  if ($ovl.ContainsKey($k)) { return $ovl[$k] }
  $p = $a.iv; $q = $b.iv; $i = 0; $j = 0; $n = $p.Count; $m = $q.Count; $hit = $false
  while ($i -lt $n -and $j -lt $m) {
    $x = $p[$i]; $y = $q[$j]
    if ($x[1] -lt $y[0]) { $i++ } elseif ($y[1] -lt $x[0]) { $j++ } else { $hit = $true; break }
  }
  $ovl[$k] = $hit
  return $hit
}
function SameMem($a, $b) { return ($a.b.ptr -lt $b.b.ptr + $b.b.size) -and ($b.b.ptr -lt $a.b.ptr + $a.b.size) }
"---- sharing today (views of one allocation) checked: pairs of them live at once"
for ($i = 0; $i -lt $big.Count; $i++) { for ($j = $i + 1; $j -lt $big.Count; $j++) {
    if ((SameMem $big[$i] $big[$j]) -and (Get-Whole $big[$i].b) -ne (Get-Whole $big[$j].b) -and
    (Overlap $big[$i] $big[$j])) { "  CONFLICT? {0} / {1}" -f $big[$i].b.name, $big[$j].b.name } } }
if ($Pairs) {  # (for placing buffers at offsets of one allocation: which of the others each one is live with)
  "---- live at the same time as (the same list)"
  for ($i = 0; $i -lt $big.Count; $i++) {
    $w = @(); for ($j = 0; $j -lt $big.Count; $j++) { if ($i -ne $j -and (Overlap $big[$i] $big[$j])) {
        $w += $big[$j].b.name } }
    "{0,-22} {1}" -f $big[$i].b.name, ($w -join ' ')
  }
}
"---- greedy packing (one slot: never live at once), largest first"
$slots = @()
foreach ($r in ($big | Where-Object { -not $_.keep })) {
  $placed = $false
  foreach ($s in $slots) { $ok = $true; foreach ($o in $s.m) { if (Overlap $r $o) { $ok = $false; break } }; if ($ok) {
      $s.m += , $r; $placed = $true; break } }
  if (-not $placed) { $slots += , [pscustomobject]@{ m = @($r) } }
}
$after2 = 0
foreach ($s in $slots) { $mx = ($s.m | ForEach-Object { $_.b.size } | Measure-Object -Maximum).Maximum; $after2 += $mx;
    "slot {0,5:N0} MB: {1}" -f ($mx / 1MB), (($s.m | ForEach-Object { $_.b.name }) -join ', ') }
$own = @{}
foreach ($r in ($big | Where-Object { -not $_.keep })) { $o = $owners | Where-Object { $r.b.ptr -ge $_.ptr -and
    $r.b.ptr -lt $_.ptr + $_.size } | Sort-Object size | Select-Object -First 1; if ($o) { $own[$o.id] = $o.size } }
$now = 0; foreach ($v in $own.Values) { $now += $v }
"today: {0:N0} MB in {1} allocations behind them; packed: {2:N0} MB" -f ($now / 1MB), $own.Count, ($after2 / 1MB)
if ($Out) { $big | ForEach-Object { "{0}`t{1}`t{2}`t{3}" -f $_.b.name, $_.b.size, $_.keep, (($_.iv | ForEach-Object {
    "$($_[0])-$($_[1])" }) -join ' ') } | Out-File $Out -Encoding utf8 }

"---- unchecked non-const arguments (read and written by default) on these buffers: in the pass; first after it"
foreach ($r in $big) { $id = $r.b.id; $ins = @($unkIn.Keys | Where-Object { $_.StartsWith($id + " ") } |
    ForEach-Object { ($_ -split ' ', 2)[1] }); $o = if ($unkOut.ContainsKey($id)) { $unkOut[$id] } else { "" };
    if ($ins.Count -or $o) { "{0,-22} in: {1} | after: {2}" -f $r.b.name, ($ins -join ', '), $o } }
