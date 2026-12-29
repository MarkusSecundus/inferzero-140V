# bench\trim_check.ps1: does the driver give away GPU memory that the engine still uses? Windows asks every process
# about every 90 s for GPU memory it no longer needs; the driver
# then gives away what no launch was declared to use since the last time. A kernel that reaches memory by an address it
# reads from a table must be declared
# (zero/clrt.h declare_indirect, ZMem::addrs); one that was not lost the GPU now and then for two days
#  (docs/gpu-failsafe.md, section 8). Run it after a change that brings a new
# kernel with addresses in it, or a new way of keeping weights:
#   powershell -File bench\trim_check.ps1 -Model <.gguf> [-Runz "extra runz options"] [-Seconds 200] [-Out folder]
# In fast mode by default (Qwen4 and Flash Next take other kernels in precise mode, -Precise). It works through prompts
# and generation for that long, ~4 minutes with the load, and reads what ARC_CRUMBS=1 says of Windows' requests: two are
# needed, at 90 and 180 s. If it fails, the GPU may be lost.
# Prints PASS or FAIL; exit code 0 / 1 (2: could not tell: no request came, or no such kernel ran). Windows only.
# Windows PowerShell 5.1 and PowerShell 7.
param([string]$Model, [string]$Runz = "--ctx 16384 --chunk 4096", [int]$Seconds = 200, [string]$Out = "",
    [switch]$Precise)
$ErrorActionPreference = "Stop"
$wt = Split-Path $PSScriptRoot -Parent
if (-not $Model -or -not (Test-Path -LiteralPath $Model)) {
    Write-Host "usage: trim_check.ps1 -Model <.gguf> [-Runz options] [-Seconds 200] [-Out folder]"; exit 2 }
if (@(Get-Process serverz, runz -ErrorAction SilentlyContinue).Count) {
    Write-Host "serverz / runz running: stop them first"; exit 2 }
if (-not $Out) { $Out = Join-Path ([IO.Path]::GetTempPath()) ("trim_check_" + (Get-Date -Format "yyyyMMdd_HHmmss")) }
New-Item -ItemType Directory -Force $Out | Out-Null
$utf8 = New-Object Text.UTF8Encoding $false
$log = Join-Path $Out "runz.log"; $batch = Join-Path $Out "batch.txt"
# (with -Runz "... --mtp" a drafted text too: the checks of drafts have kernels of their own that read the table)
$drafted = if ($Runz -match '--mtp\b') {
    "drafted text 256 $((Join-Path $wt 'tests\draft_prompt_code.txt') -replace '\\', '/')`n" } else { "" }
[IO.File]::WriteAllText($batch, "prompt pp 64 4096`nshort pp 256 300`n$drafted", $utf8)
$saved = @{}; foreach ($v in "ARC_CRUMBS", "ARC_FN_PRECISE") { $saved[$v] = [Environment]::GetEnvironmentVariable($v) }
try {
  $env:ARC_CRUMBS = "2"  # (2: any fall of the memory in use counts, the GPU never pauses here)
  $env:ARC_FN_PRECISE = if ($Precise) { "1" } else { "0" }
  # (as many rounds as the time takes: ~12 s a round on an Arc 140V, the load ~25 s)
  $rounds = [Math]::Max(3, [int][Math]::Ceiling($Seconds / 12))
  & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $wt "bench\gpu_guard.ps1") -TimeoutS ($Seconds * 4 +
      120) -Log $log -- (Join-Path $wt "bin\runz.exe") $Model @($Runz -split ' ' | Where-Object {
      $_ }) --batch $batch --repeats $rounds *> $null
  $code = $LASTEXITCODE
} finally { foreach ($v in $saved.Keys) { [Environment]::SetEnvironmentVariable($v, $saved[$v]) } }
$text = @(foreach ($f in $log, "$log.err") { if (Test-Path $f) { Get-Content $f -Encoding UTF8 } })
$text | Where-Object { $_ -match 'launches followed|^trim_|gave .* of this process away' } | ForEach-Object {
    Write-Host "  $_" }
if ($text | Where-Object { $_ -match 'gave .* of this process away' }) {
    Write-Host "FAIL: memory in use was given away ($Out)"; exit 1 }
if ($code -ne 0) { Write-Host "FAIL: runz ended with code $code ($Out)"; exit 1 }
if ($text | Where-Object { $_ -match "from a table: none" }) {
    Write-Host "no kernel that reads addresses from a table ran: nothing was checked ($Out)"; exit 2 }
$asked = @($text | Where-Object { $_ -match '^trim_\d+_ms_before=periodic .*half a second later' }).Count
if ($asked -lt 2) {
    Write-Host ("$asked request(s) from Windows: the first alone says nothing (memory newer than the one " +
      "before is spared): try -Seconds 260 ($Out)"); exit 2 }
Write-Host "PASS: the memory in use stayed when Windows asked ($Out)"
exit 0
