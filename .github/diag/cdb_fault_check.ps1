# Diagnostics (wip branch only): the fault reader against a real cdb log (run 22, the march base on WARP) and two
# mutants of that log; exits 1 when a reading is wrong or a mutant is not caught
. (Join-Path $PSScriptRoot 'cdb_fault.ps1')
$bad = 0
$L = @(Get-Content (Join-Path (Join-Path $PSScriptRoot 'fixtures') 'cdb_run22_base.txt'))
$r = Read-Fault $L
$frames = @($r.top -split '\|' | Where-Object { $_ })
Write-Output "FAULTCHECK real sig=$($r.sig) code=$($r.code) frames=$($frames.Count) top0=$($frames[0])"
if ($r.sig -ne 'd3d10warp+0x22e9f6') { $bad = 1; Write-Output 'FAULTCHECK wrong signature' }
if ($r.code -ne 'c0000005') { $bad = 1; Write-Output 'FAULTCHECK wrong code' }
if ($frames.Count -ne 5) { $bad = 1; Write-Output 'FAULTCHECK want 5 frames' }
if ($frames[0] -ne 'd3d10warp!IsSubroutineCall+0x6' -or $frames[1] -ne 'd3d10warp!ShaderJIT::ParseDclsDXIL+0x1119') { $bad = 1; Write-Output 'FAULTCHECK wrong frames' }
# mutant 1: the process exited (no exception) -> no fault
$m1 = $L | ForEach-Object { $_ -replace '^Last event: .*', 'Last event: e3c.1c2c: Exit process 0:e3c, code 0' }
if ($null -ne (Read-Fault $m1)) { $bad = 1; Write-Output 'FAULTCHECK exit read as a crash' }
# mutant 2: the module list lost d3d10warp -> the signature must say unknown, not borrow another module
$m2 = $L | Where-Object { $_ -notmatch '\sd3d10warp\s+\(' }
$r2 = Read-Fault $m2
if ($r2.sig -notlike 'unknown+*') { $bad = 1; Write-Output "FAULTCHECK missing module read as $($r2.sig)" }
Write-Output "FAULTCHECK compared=7 bad=$bad"
exit $bad
