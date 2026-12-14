# Diagnostics (wip branch only): the debugger command string against what the fault and section readers need.
# A fake cdb answers only the sections the command string asks for (.echo <MARK>), with the bodies of a real cdb log
# (run 24, a localisation break; its heap sections are empty because that run's string had none). Two strings go
# through it: the one Get-CdbCmds -Localise builds (every reader must find its section, all 15 heap sections ran) and
# the same string with its heap commands taken out (the run 24 defect: the check must see 0 heap sections).
# -FakeIgnores is the fake's mutant: it prints every section whatever it is asked; the check must then fail, since
# it can no longer tell the two strings apart.
param([switch]$FakeIgnores)
. (Join-Path $PSScriptRoot 'cdb_fault.ps1')
$fx = @(Get-Content (Join-Path (Join-Path $PSScriptRoot 'fixtures') 'cdb_run24_base_local.txt'))
$body = @{}; $sec = ''
foreach ($ln in $fx) { if ($ln -match '^CDB_') { $sec = $ln.Trim(); $body[$sec] = @() } elseif ($sec) { $body[$sec] += $ln } }
function Invoke-FakeCdb([string]$Cmds) {
    $marks = if ($FakeIgnores) { @($body.Keys) + @($CdbRegs | ForEach-Object { "CDB_HEAP_$_" }) }
    else { @([regex]::Matches($Cmds, '\.echo (CDB_[A-Za-z0-9_]+)') | ForEach-Object { $_.Groups[1].Value }) }
    foreach ($m in $marks) {
        $m
        if ($body.ContainsKey($m)) { $body[$m] }
        elseif ($m -like 'CDB_HEAP_*') { "    heap command ran for $($m.Substring(9))" }
    }
}
$bad = 0
$good = Get-CdbCmds -Localise
$broken = ($good -split '; ' | Where-Object { $_ -notmatch '^(\.echo CDB_HEAP_|!heap )' }) -join '; '
$heapCmds = ([regex]::Matches($good, '!heap -p -a @r[a-z0-9]+')).Count
$g = Invoke-FakeCdb $good; $b = Invoke-FakeCdb $broken
$rg = Read-Local $g; $fg = Read-Fault $g; $rb = Read-Local $b
Write-Output "CMDCHECK good heap_cmds=$heapCmds heap_sections=$($rg.heap_sections) exr=$($rg.exr.Count) regs=$($rg.regs.Count) disasm=$($rg.disasm.Count) ver=$($rg.ver.Count) sig=$($fg.sig) top=[$($fg.top)]"
Write-Output "CMDCHECK broken heap_sections=$($rb.heap_sections) (the run 24 string)"
if ($heapCmds -ne $CdbRegs.Count) { $bad = 1; Write-Output 'CMDCHECK the string does not hold one heap command per register' }
if ($rg.heap_sections -ne $CdbRegs.Count) { $bad = 1; Write-Output 'CMDCHECK good string: heap sections missing' }
if ($rg.exr.Count -lt 1 -or $rg.regs.Count -lt 1 -or $rg.disasm.Count -lt 1 -or $rg.ver.Count -lt 1) { $bad = 1; Write-Output 'CMDCHECK good string: a section reader found nothing' }
if ($fg.sig -ne 'd3d10warp+0x22ebde' -or -not $fg.top) { $bad = 1; Write-Output 'CMDCHECK good string: fault not read' }
if ($rb.heap_sections -ne 0) { $bad = 1; Write-Output 'CMDCHECK broken string not caught: heap sections reported without heap commands' }
Write-Output "CMDCHECK compared=6 bad=$bad fake_ignores=$FakeIgnores"
exit $bad
