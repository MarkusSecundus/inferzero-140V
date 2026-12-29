# bench\buf_pack_check.ps1: checks the per-chunk buffer pack (ARC_BUF_PACK, zero/engine_alloc.h pack_views) after a
# rebase, merge or cherry-pick: the pack holds only while the buffers it overlaps are never live at the same time,
# which nothing at compile time checks. A change that uses one of them somewhere new breaks the logits quietly.
#   powershell -File bench\buf_pack_check.ps1 -Model <Qwen4 35B-A3B .gguf> [-Out folder] [-NoServer]
# On a GPU where the pack is on (Xe2-LPG, the Arc 140V; Qwen4's form in fast mode, one GPU, one slot), ~5 minutes:
#  1. runz at 4K and 8K chunks, a ~10K-token prompt and 48 MTP-drafted tokens: the logits with ARC_BUF_PACK=0 and
#     with the pack on, compared byte for byte;
#  2. the runs with the pack on traced (ARC_BUF_TRACE), and the server's path too (serverz at -ServerCtx, a long chat
#     request, its follow-up and a short one): bench\buf_liveness.ps1 -T 0 -MinMB 0 must find no two views of one
#     allocation live at the same time. The traces are gone through at the end, all at once, a core each; each must hold
#     the pack's main buffers by name (until 2026-12-26 a trace could miss some, and the check passed without them).
# Prints PASS or FAIL with the reasons; exit code 0 / 1 (2: could not run). Rebuild runz and serverz first.
# Windows PowerShell 5.1 and PowerShell 7.
param([string]$Model, [string]$Out = "", [switch]$NoServer, [int]$ServerCtx = 140000, [int]$Port = 8095,
    [int]$TimeoutS = 400)
$ErrorActionPreference = "Stop"
$wt = Split-Path $PSScriptRoot -Parent
if (-not $Model -or -not (Test-Path -LiteralPath $Model)) {
    Write-Host "usage: buf_pack_check.ps1 -Model <Qwen4 .gguf> [-Out folder] [-NoServer]"; exit 2 }
if (-not $Out) { $Out = Join-Path ([IO.Path]::GetTempPath()) ("buf_pack_check_" +
    (Get-Date -Format "yyyyMMdd_HHmmss")) }
New-Item -ItemType Directory -Force $Out | Out-Null
$running = @(Get-Process serverz, runz -ErrorAction SilentlyContinue)
if ($running.Count) {
    Write-Host "serverz / runz running (pid $(($running | ForEach-Object { $_.Id }) -join ', ')): stop them first";
    exit 2 }
$runz = Join-Path $wt "bin\runz.exe"; $serverz = Join-Path $wt "bin\serverz.exe";
    $guard = Join-Path $wt "bench\gpu_guard.ps1"
$utf8 = New-Object Text.UTF8Encoding $false
# (the prompt: the start of docs/before-after.md, ~12K tokens: two chunks at 8K, room for 48 more in 16K)
$src = [IO.File]::ReadAllText((Join-Path $wt "docs\before-after.md"), $utf8)
$prompt = Join-Path $Out "prompt.txt"
[IO.File]::WriteAllText($prompt, $src.Substring(0, [Math]::Min(30000, $src.Length)), $utf8)
$fails = New-Object System.Collections.Generic.List[string]
$saved = @{}; foreach ($v in Get-ChildItem env: | Where-Object { $_.Name -like "ARC_*" }) { $saved[$v.Name] = $v.Value }
function Reset-ArcEnv {
  Get-ChildItem env: | Where-Object { $_.Name -like "ARC_*" } | ForEach-Object { Remove-Item "env:$($_.Name)" }
  $env:ARC_FN_PRECISE = "0"  # (fast mode: the pack's configuration)
}
function Get-Lines([string]$f) { if (Test-Path $f) { return @(Get-Content $f -Encoding UTF8) } return @() }
# (a gpu_guard log: the command's stdout in -Log, its stderr, where the engine's messages go, in -Log + ".err")
function Get-Log([string]$f) { return @(Get-Lines $f) + @(Get-Lines "$f.err") }
# (no two views of one allocation live at once, in a trace)
$traces = New-Object System.Collections.Generic.List[object]
function Start-Trace([string]$trace, [string]$what) { $traces.Add(@($trace, $what)) }
function Test-Traces {
  $runs = @(foreach ($t in $traces) {
      $rep = Join-Path $Out ("liveness_" + $t[1] + ".txt")
      $pa = "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $wt 'bench\buf_liveness.ps1')`" " +
        "-Trace `"$($t[0])`" -T 0 -MinMB 0"
      $pr = Start-Process powershell -ArgumentList $pa -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $rep -RedirectStandardError "$rep.err"
      [pscustomobject]@{ p = $pr; rep = $rep; what = $t[1] }
    })
  foreach ($x in $runs) { $x.p.WaitForExit(); Test-Report $x.rep $x.what }
}
function Test-Report([string]$rep, [string]$what) {
  $r = Get-Lines $rep
  if (-not ($r | Where-Object { $_ -match '^---- greedy packing' })) {
      $fails.Add("${what}: the liveness analysis did not finish ($rep, $rep.err)"); return }
  $miss = @("my_", "mh_", "o_", "z_", "conv_out_", "hc_xn_") | Where-Object { $n = $_; -not ($r | Where-Object {
      $_ -cmatch "^$n@\d" }) }
  if ($miss) {
      $fails.Add("${what}: the trace does not name $($miss -join ', '): the analysis does not cover the pack ($rep)");
      return }
  $c = @($r | Where-Object { $_ -match 'CONFLICT' })
  if ($c.Count) { $fails.Add("${what}: views of one allocation live at the same time: " + (($c | ForEach-Object {
      $_.Trim() }) -join '; ')) }
  else { Write-Host "  ${what}: no views of one allocation live at once" }
}
try {
  foreach ($c in 4096, 8192) {
    $hash = @{}
    foreach ($pk in "0", "1") {
      Reset-ArcEnv
      $env:ARC_BUF_PACK = $pk
      $trace = Join-Path $Out "trace_$c.txt"
      if ($pk -eq "1") { $env:ARC_BUF_TRACE = $trace }
      $log = Join-Path $Out "runz_${c}_$pk.log"; $dump = Join-Path $Out "logits_${c}_$pk.bin"
      Write-Host "runz, chunk $c, ARC_BUF_PACK=$pk ..."
      & powershell -NoProfile -ExecutionPolicy Bypass -File $guard -TimeoutS $TimeoutS -Log $log -- `
        $runz $Model --mtp --ctx 16384 --chunk $c --text-file $prompt --n 48 --dump-logits $dump *> $null
      $ec = $LASTEXITCODE
      Remove-Item env:ARC_BUF_TRACE -ErrorAction SilentlyContinue
      if ($ec -ne 0) { $fails.Add("runz chunk $c pack $pk exit $ec ($log)"); throw "stopped" }
      $hash[$pk] = (Get-FileHash $dump).Hash
      if ($pk -eq "1" -and -not (Get-Log $log | Where-Object { $_ -match 'share one allocation' })) {
        Write-Host "the pack is off in this configuration (no 'share one allocation' line in $log): nothing to check"
        exit 0
      }
    }
    if ($hash["0"] -eq $hash["1"]) { Write-Host "  chunk ${c}: logits bit for bit with the pack off and on" }
    else { $fails.Add("chunk ${c}: the logits differ with the pack off and on") }
    Start-Trace (Join-Path $Out "trace_$c.txt") "runz chunk $c"
  }
  if (-not $NoServer) {
    Reset-ArcEnv
    $trace = Join-Path $Out "trace_server.txt"
    $env:ARC_BUF_TRACE = $trace
    $slog = Join-Path $Out "server.log"
    Write-Host "serverz, ctx $ServerCtx, port $Port ..."
    $ga = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $guard, "-TimeoutS", $TimeoutS, "-Log", $slog, "--",
        $serverz, "-m", $Model,
      "--port", $Port, "--ctx", $ServerCtx, "--alias", "check", "--mode", "fast", "--mtp", "--session-cache-gb", 1,
          "--session-dir", (Join-Path $Out "sessions"), "--no-mmproj")
    $g = Start-Process powershell -ArgumentList $ga -PassThru -WindowStyle Hidden
    Remove-Item env:ARC_BUF_TRACE
    $ok = $false
    for ($i = 0; $i -lt 150 -and -not $g.HasExited; $i++) {
      Start-Sleep 2
      try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3).status -eq "ok") { $ok = $true;
          break } } catch {}
    }
    if (-not $ok) { $fails.Add("serverz did not come up ($slog)") }
    else {
      function Send-Chat($msgs, [int]$n) {
        $b = @{ model = "check"; messages = $msgs; max_tokens = $n; temperature = 0 } | ConvertTo-Json -Depth 5
        $r = Invoke-RestMethod "http://127.0.0.1:$Port/v1/chat/completions" -Method Post `
          -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 300
        return [string]$r.choices[0].message.content
      }
      $m1 = @(@{ role = "user"; content = "Summarize this text in two sentences.`n`n" + [IO.File]::ReadAllText($prompt,
          $utf8) })
      $a1 = Send-Chat $m1 48
      Send-Chat ($m1 + @(@{ role = "assistant"; content = $a1 }, @{ role = "user";
          content = "Now name three things it measures." })) 48 | Out-Null
      Send-Chat @(@{ role = "user"; content = "Hi" }) 8 | Out-Null  # (the trace's unflushed end is this request's)
    }
    Get-CimInstance Win32_Process -Filter "Name = 'serverz.exe'" | Where-Object {
        $_.CommandLine -match "--port\s+$Port\b" } |
      ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
    $g.WaitForExit(60000) | Out-Null
    if ($ok) {
      # (killed: the trace ends mid-line; cut it at the last pass's start)
      $tl = [IO.File]::ReadAllLines($trace)
      $last = -1; for ($i = $tl.Count - 1; $i -ge 0; $i--) { if ($tl[$i].StartsWith("L 0 ")) { $last = $i; break } }
      $cut = Join-Path $Out "trace_server_cut.txt"
      [IO.File]::WriteAllLines($cut, [string[]]$tl[0..([Math]::Max(0, $last - 1))])
      if (-not (Get-Log $slog | Where-Object { $_ -match 'share one allocation' })) {
          $fails.Add("serverz: the pack was off (no 'share one allocation' line in $slog)") }
      Start-Trace $cut "server"
    }
  }
  Test-Traces
} catch {
  if ($_.Exception.Message -ne "stopped") { $fails.Add("error: $($_.Exception.Message)") }
} finally {
  Get-ChildItem env: | Where-Object { $_.Name -like "ARC_*" } | ForEach-Object { Remove-Item "env:$($_.Name)" }
  foreach ($k in $saved.Keys) { Set-Item "env:$k" $saved[$k] }
}
if ($fails.Count) {
  Write-Host "FAIL (files in $Out):"
  $fails | ForEach-Object { Write-Host "  $_" }
  Write-Host "Find the buffer and the new use (bench\buf_liveness.ps1 -T 0 -Pairs on the trace),"
  Write-Host "then move it out of the pack (engine_alloc.h pack_views) or turn the pack off where it no longer"
  Write-Host "holds (buf_pack_on); ARC_BUF_PACK=0 meanwhile."
  exit 1
}
Write-Host "PASS (files in $Out)"
exit 0
