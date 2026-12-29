# Builds one or more inferzero targets with MSVC (Visual Studio Build Tools with the C++ workload).
# Usage: .\build.ps1 tools\clinfo.cpp [bench\gemv_bench.cpp ...]
# The compiler is found by scripts\vcvars.ps1 (vswhere, then the usual folders on every drive, then a Developer
# prompt's own cl); $env:ARC_VCVARS = the path of a vcvars64.bat overrides it.
# Several sources are compiled two at a time, each one's messages printed when it is done; $env:ARC_BUILD_JOBS = how
# many at once (1: one after the other, stopping at the first that fails).
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Sources)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
. (Join-Path $PSScriptRoot "scripts\vcvars.ps1")
$vcvars = Find-VcVars
if ($null -eq $vcvars) {
  throw "No Visual Studio C++ compiler found: install Visual Studio Build Tools with the 'Desktop development with C++' workload (README, step 3), or set `$env:ARC_VCVARS to a vcvars64.bat."
}
$out = Join-Path $root "bin"
New-Item -ItemType Directory -Force $out | Out-Null
# (the sum of the kernel files these programs belong to: their start warns where it reads others, src\kernels_sum.h)
$sumDef = ""
if (Test-Path (Join-Path $root "scripts\kernels-sum.ps1")) {
  . (Join-Path $root "scripts\kernels-sum.ps1")
  $sum = Get-KernelsSum (Join-Path $root "zero\kernels")
  if ($sum) { $sumDef = "/DINFERZERO_KERNELS=k$sum " }
}
$jobs = if ($env:ARC_BUILD_JOBS) { [Math]::Max(1, [int]$env:ARC_BUILD_JOBS) } else { 2 }
$running = New-Object System.Collections.Generic.List[object]
$failed = New-Object System.Collections.Generic.List[string]
# Waits until one of the running builds is done and prints its messages in one piece
function Complete-OneBuild {
  while (-not ($b = $running | Where-Object { $_.p.HasExited } | Select-Object -First 1)) {
      Start-Sleep -Milliseconds 100 }
  $b.p.WaitForExit()
  foreach ($log in $b.log, "$($b.log).err") {
    $text = [IO.File]::ReadAllText($log, [Console]::OutputEncoding).TrimEnd()
    if ($text) { Write-Output $text }
    Remove-Item -LiteralPath $log
  }
  if ($b.p.ExitCode -ne 0) { $failed.Add($b.src) }
  [void]$running.Remove($b)
}
foreach ($src in $Sources) {
  $full = Join-Path $root $src
  $name = [IO.Path]::GetFileNameWithoutExtension($full)
  # (_CRT_SECURE_NO_WARNINGS: no "getenv / fopen may be unsafe" deprecation notes)
  # (the f32 references and checks: /fp:precise, every ref_* and *_ref program (ref_forward, ref_whisper, ref_qwen3a,
  #  gemma4v_ref, gemma4a_ref; the last three got /fp:fast before 2026-11-12, audit #2), tests, vision_testz; the rest
  #  /fp:fast;
  #  /utf-8: the sources are UTF-8, their string literals stay byte for byte;
  #  /W4 /permissive-: our own sources build warning-free, third_party is an external include without warnings)
  $fp = if ($name -match '^(ref_|test_|vision_test)' -or $name -match '_ref$') { '/fp:precise' } else { '/fp:fast' }
  # (/bigobj: serverz has more sections than a default object file holds;
  #  /MT: the C++ runtime inside each exe, so a PC without the Visual C++ Redistributable runs them; /openmp: the
  #  OpenMP runtime vcomp140.dll, which may be shipped next to them (copied into bin below). The LLVM OpenMP of
  #  /openmp:llvm has no redistributable DLL. Logits bit-identical, speeds the same (2026-10-29))
  $pre = if ($vcvars) { "`"$vcvars`" >nul && " } else { "" }  # ("": a Developer prompt, cl already set up)
  # (/d1trimfile: __FILE__ in error messages relative to the source folder, so the exes hold no user's path; the
  #  doubled backslash keeps the closing quote a quote.
  #  /guard:cf: Control Flow Guard, as the server parses pages, PDFs, Office files and images from the internet
  #  (web_fetch, web_view): an indirect call can only reach a function's start. No change to the arithmetic: logits
  #  bit-identical (Gemma 4 E4B, 2026-11-03). /GS, /DYNAMICBASE, /NXCOMPAT and /HIGHENTROPYVA are MSVC's x64 defaults.
  #  /CETCOMPAT (linker only): the exes may run with the CPU's shadow stack (Intel CET, Core Ultra has it), so an
  #  overwritten return address ends the process instead of running code; the code itself is the same (2026-11-09))
  # (/FI src\cpu_check.h: a CPU without AVX2 / FMA gets a line saying so instead of an illegal instruction, audit
  #  2026-11-12 #4)
  # (/cgthreads8: up to 8 threads for optimizing and generating code, 4 by default; the same code. That phase is most of
  #  a build here: 28 of runz's 37 s, 65 of serverz's 84 s, 2026-12-28)
  $cmd = "$pre" +
      "cl /nologo /utf-8 /std:c++20 /O2 /cgthreads8 /Oi /arch:AVX2 /FI`"$root\src\cpu_check.h`" " +
      "/FI`"$root\src\log.h`" $fp /EHsc " +
      "/bigobj /MT /W4 /permissive- /Zc:__cplusplus /guard:cf /d1trimfile:`"$root\\`" " +
      "/external:I`"$root\third_party`" /external:W0 /openmp /D_CRT_SECURE_NO_WARNINGS /I`"$root\third_party`" " +
         "$sumDef/Fe`"$out\$name.exe`" /Fo`"$out\\`" `"$full`" " +
         "/link /guard:cf /CETCOMPAT /MANIFEST:EMBED /MANIFESTINPUT:`"$root\tools\utf8.manifest`""  # (UTF-8 code page: paths with any characters)
  if ($jobs -eq 1 -or $Sources.Count -eq 1) {
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "build failed: $src" }
    continue
  }
  # (two sources of one name, zero\ssd_bench.cpp and bench\ssd_bench.cpp, write the same files: not at once)
  while ($running.Count -ge $jobs -or @($running | Where-Object { $_.name -eq $name }).Count) { Complete-OneBuild }
  $log = [IO.Path]::GetTempFileName()
  $p = Start-Process cmd.exe -ArgumentList "/s /c `"$cmd`"" -NoNewWindow -PassThru `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  $null = $p.Handle  # (Windows PowerShell 5.1 gives no ExitCode without it)
  $running.Add([pscustomobject]@{ p = $p; src = $src; name = $name; log = $log })
}
while ($running.Count) { Complete-OneBuild }
if ($failed.Count) { throw "build failed: $($failed -join ', ')" }
# the OpenMP runtime the exes load (vcomp140.dll, redistributable: Visual Studio's Redist folder), next to them
if (-not (Test-Path (Join-Path $out "vcomp140.dll"))) {
  $pre = if ($vcvars) { "`"$vcvars`" >nul && " } else { "" }
  # (read with set after vcvars ran: an %...% in the same command line is expanded before it runs)
  $redist = ((cmd /c "$pre set VCToolsRedistDir") | Where-Object { $_ -like "VCToolsRedistDir=*" } | Select-Object -First 1) -replace '^VCToolsRedistDir=', ''
  $dll = if ($redist) { Get-ChildItem -Path (Join-Path $redist "x64") -Recurse -Filter vcomp140.dll -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch 'debug|onecore' } | Select-Object -First 1 }
  if ($dll) { Copy-Item $dll.FullName $out } else { Write-Warning "vcomp140.dll not found under ${redist}: the exes need it (Visual C++ Redistributable)" }
}
