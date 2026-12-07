# Tests of scripts/ci-log-stall-watch.psm1.
# Author: Moroya Sakamoto
#
# A command that keeps printing (stdout, or stderr only) runs to its own exit code; a command
# that prints and then goes silent is killed after StallSeconds with Hung set, OnHang called
# first, its last line reported and nothing it would have printed later in the log; a command
# that exits while a detached grandchild still holds both redirected files returns normally and
# the logs stay readable. Every line is in the times file with its stream and a non-decreasing
# elapsed time that shows a silent stretch; OnSnapshot runs at its interval while the command
# runs and not at all when no interval is given. The lines a hang prints for each process report
# one with no process-table row or one that has exited, without losing the others. A silent command
# whose progress probe keeps moving runs to its own exit code; one whose probe stays put, or reads
# nothing, is stopped as a hang (ProgressSamples counts the readable samples, 0 when the probe never
# read anything). The compile token moves on a new object file, a new compiler or a whole CPU step,
# and not on a CPU gain under the step, and is $null (no sample) when it sees no object file and no
# compiler. The tree of a process holds its descendants only, and a compiler outside the command's
# tree does not keep a still command alive. Fails when nothing was compared.
#
#   pwsh -NoProfile -File scripts/test-ci-log-stall-watch.ps1

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
Import-Module (Join-Path $PSScriptRoot "ci-log-stall-watch.psm1") -Force

$failures = 0
$checks = 0
function Check([bool] $ok, [string] $what) {
    $script:checks++
    if (-not $ok) { $script:failures++; Write-Output "FAIL: $what" }
}

$pwshExe = (Get-Process -Id $PID).Path
$dir = Join-Path ([IO.Path]::GetTempPath()) ("stall-watch-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $dir | Out-Null

# -EncodedCommand: the script text crosses Start-Process's argument joining unchanged on every
# OS (quotes and ';' inside a -Command argument are re-split differently on Windows and Unix)
function Encode([string] $script) { [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($script)) }

function Run([string] $name, [string] $script, [int] $stall, [scriptblock] $onHang = $null, [int] $snapEvery = 0, [scriptblock] $onSnap = $null, [scriptblock] $probe = $null) {
    $log = Join-Path $dir "$name.log"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-StallWatched -FilePath $pwshExe -ArgumentList @('-NoProfile', '-NonInteractive', '-EncodedCommand', (Encode $script)) `
        -LogPath $log -StallSeconds $stall -PollSeconds 1 -OnHang $onHang -SnapshotSeconds $snapEvery -OnSnapshot $onSnap -ProgressProbe $probe
    $sw.Stop()
    $text = Read-Shared $log
    if ($null -eq $text) { $text = '' }
    $err = Read-Shared "$log.stderr"
    if ($null -eq $err) { $err = '' }
    # the function's whole output is one result object (anything else printed went to the host)
    Check (@($r).Count -eq 1) "${name}: the function returned $(@($r).Count) objects, want 1"
    return [pscustomobject]@{ R = $r; Text = $text; Err = $err; Seconds = $sw.Elapsed.TotalSeconds; Log = $log }
}

try {
    # 1. keeps printing on stdout for longer than the stall window, then exits 3
    $a = Run 'steady' "1..6 | ForEach-Object { 'tick' + `$_; Start-Sleep -Milliseconds 700 }; exit 3" 3
    Check (-not $a.R.Hung) "steady output was reported as a hang"
    Check ($a.R.ExitCode -eq 3) "steady: exit code $($a.R.ExitCode), want 3"
    Check ($a.Text -match 'tick6') "steady: the last line is missing from the log"

    # 2. prints only on stderr, longer than the stall window: still progress, exit 0
    $b = Run 'stderr' "1..6 | ForEach-Object { [Console]::Error.WriteLine('err' + `$_); Start-Sleep -Milliseconds 700 }; exit 0" 3
    Check (-not $b.R.Hung) "stderr-only output was reported as a hang"
    Check ($b.R.ExitCode -eq 0) "stderr: exit code $($b.R.ExitCode), want 0"
    Check ($b.Err -match 'err6') "stderr: the stderr lines are not in the stderr file"
    Check ($b.R.StderrPath -eq "$($b.Log).stderr") "stderr: StderrPath '$($b.R.StderrPath)'"

    # 3. prints, then goes silent for 60 s: killed after ~2 s of silence
    $hookMark = Join-Path $dir "on-hang.txt"
    $c = Run 'hang' "'started'; 'step 13 of 21'; Start-Sleep -Seconds 60; 'never printed'" 2 {
        param($p)
        Set-Content -LiteralPath $hookMark "pid=$($p.Id) alive=$(-not $p.HasExited)"
        'printed by the hook'
    }
    Check ($c.R.Hung) "a silent command was not reported as a hang"
    Check ((Test-Path $hookMark) -and ((Get-Content $hookMark) -match 'alive=True')) "hang: OnHang did not run before the kill"
    Check ($null -eq $c.R.ExitCode) "hang: an exit code was reported for a killed command"
    Check ($c.R.LastLine -eq 'step 13 of 21') "hang: last line '$($c.R.LastLine)', want 'step 13 of 21'"
    Check ($c.R.StalledSeconds -ge 2) "hang: stalled $($c.R.StalledSeconds) s, want >= 2"
    Check ($c.Seconds -lt 30) "hang: took $([int]$c.Seconds) s, the command was not killed"
    Check ($c.Text -notmatch 'never printed') "hang: the command kept running after the kill"

    # 4. a silent child of the command is killed too (the whole tree)
    $marker = Join-Path $dir "child-alive.txt"
    $child = Encode "Start-Sleep -Seconds 6; Set-Content -LiteralPath '$marker' x"
    # the child alone writes the marker; the parent only waits on it
    $d = Run 'tree' "'parent'; & '$pwshExe' -NoProfile -NonInteractive -EncodedCommand $child" 2
    Check ($d.R.Hung) "tree: a silent child was not reported as a hang"
    Start-Sleep -Seconds 7
    Check (-not (Test-Path $marker)) "tree: the child process survived the kill"

    # 5. control for 4: the same child, not killed, does write the marker (else 4 proves nothing)
    $marker2 = Join-Path $dir "child-ran.txt"
    $child2 = Encode "Start-Sleep -Seconds 1; Set-Content -LiteralPath '$marker2' x"
    $e = Run 'tree-control' "'parent'; & '$pwshExe' -NoProfile -NonInteractive -EncodedCommand $child2" 30
    Check (-not $e.R.Hung) "tree control: reported as a hang"
    Check (Test-Path $marker2) "tree control: the child never wrote its marker, so case 4 compares nothing"

    # 6. the command exits while a detached grandchild still holds both redirected files and
    #    writes to them: no error, the command's own exit code, the logs readable meanwhile
    $done6 = Join-Path $dir "grandchild-done.txt"
    $gc = Encode "Start-Sleep -Seconds 2; 'grandchild late'; [Console]::Error.WriteLine('grandchild err'); Start-Sleep -Seconds 6; Set-Content -LiteralPath '$done6' x"
    $f = Run 'detached' "Start-Process -FilePath '$pwshExe' -ArgumentList '-NoProfile','-NonInteractive','-EncodedCommand','$gc' -NoNewWindow; 'parent done'; exit 0" 60
    Check (-not $f.R.Hung) "detached: reported as a hang"
    Check ($f.R.ExitCode -eq 0) "detached: exit code $($f.R.ExitCode), want 0"
    Check ($f.Text -match 'parent done') "detached: the log was not readable while the grandchild held it"
    Check ($f.Text -match 'grandchild late') "detached: a grandchild line inside the drain window was lost"
    Check (-not $f.R.Drained) "detached: reported drained while the grandchild still held the pipes"
    Check ($f.Seconds -lt 20) "detached: took $([int]$f.Seconds) s, it waited on the grandchild"
    $deadline = (Get-Date).AddSeconds(20)
    while (-not (Test-Path $done6) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 300 }
    Check (Test-Path $done6) "detached: the grandchild never finished, so case 6 compares nothing"

    # 7. the times file: every line with its stream and the seconds since the start, so a silent
    #    stretch of ~3 s between two lines reads as such (case 1's steady lines are ~0.7 s apart)
    $g = Run 'times' "'first'; [Console]::Error.WriteLine('to err'); Start-Sleep -Seconds 3; 'after the gap'" 10
    Check ($g.R.TimesPath -eq "$($g.Log).times") "times: TimesPath '$($g.R.TimesPath)'"
    $rows = @((Read-Shared $g.R.TimesPath) -split "`r?`n" | Where-Object { $_ } | ForEach-Object {
        $f = $_ -split "`t", 3
        [pscustomobject]@{ T = [double]::Parse($f[0], [Globalization.CultureInfo]::InvariantCulture); S = $f[1]; L = $f[2] }
    })
    Check ($rows.Count -eq 3) "times: $($rows.Count) rows, want 3 (one per line on either stream)"
    if ($rows.Count -eq 3) {
        $first = $rows | Where-Object { $_.L -eq 'first' }
        $err7 = $rows | Where-Object { $_.L -eq 'to err' }
        $after = $rows | Where-Object { $_.L -eq 'after the gap' }
        Check ($first.S -eq 'out' -and $after.S -eq 'out' -and $err7.S -eq 'err') "times: streams $($rows.S -join ',')"
        Check (($after.T - $first.T) -ge 2.5) "times: the 3 s gap reads as $($after.T - $first.T) s"
        Check (($after.T - $first.T) -lt 10) "times: the gap reads as $($after.T - $first.T) s, longer than it was"
        Check ($first.T -ge 0) "times: a negative elapsed time $($first.T)"
    }
    # the command's own log keeps its text unchanged (no time prefix)
    Check (($g.Text -split "`r?`n")[0] -eq 'first') "times: the log's first line is '$(($g.Text -split "`r?`n")[0])', want 'first'"

    # 8. snapshots every 2 s over a ~7 s command: at least 2, taken while it ran (alive), and none
    #    without an interval
    $snapMark = Join-Path $dir "snaps.txt"
    $h = Run 'snapshots' "1..7 | ForEach-Object { 'tick' + `$_; Start-Sleep -Seconds 1 }" 30 $null 2 {
        param($p)
        Add-Content -LiteralPath $snapMark "alive=$(-not $p.HasExited)"
    }
    $snapRows = @(Get-Content -LiteralPath $snapMark -ErrorAction SilentlyContinue)
    Check ($h.R.Snapshots -ge 2) "snapshots: $($h.R.Snapshots) taken, want >= 2"
    Check ($snapRows.Count -eq $h.R.Snapshots) "snapshots: $($snapRows.Count) rows written, Snapshots says $($h.R.Snapshots)"
    Check ((@($snapRows | Where-Object { $_ -ne 'alive=True' })).Count -eq 0) "snapshots: one was taken after the command exited"
    $noSnap = Join-Path $dir "nosnaps.txt"
    $i = Run 'no-snapshots' "1..4 | ForEach-Object { 'tick' + `$_; Start-Sleep -Seconds 1 }" 30 $null 0 { Add-Content -LiteralPath $noSnap x }
    Check ($i.R.Snapshots -eq 0 -and -not (Test-Path $noSnap)) "no interval: OnSnapshot ran $($i.R.Snapshots) times"

    # 9. the process lines a hang prints (OnHang): a process with no row in the process table
    #    (it exited between Get-Process and the table's snapshot) and one that has exited are each
    #    reported, without an error, and do not stop the line of a process that has a row (under
    #    Set-StrictMode -Version Latest a field of a missing row threw, and the hang's whole
    #    report was lost: "OnHang failed: ... 'CommandLine' ...")
    $alive = Start-Process -FilePath $pwshExe -ArgumentList '-NoProfile', '-Command', 'Start-Sleep -Seconds 30' -PassThru
    $norow = Start-Process -FilePath $pwshExe -ArgumentList '-NoProfile', '-Command', 'Start-Sleep -Seconds 30' -PassThru
    $gone = Start-Process -FilePath $pwshExe -ArgumentList '-NoProfile', '-Command', 'exit 0' -PassThru
    $gone.WaitForExit()
    try {
        $rows = @([pscustomobject]@{ ProcessId = $alive.Id; ParentProcessId = 7; CommandLine = 'alive-cmd x.rsp-free' })
        $lines = @(Get-ProcessDetailLines 'test' @($gone, $norow, $alive) $rows)
        $text = $lines -join "`n"
        Check ($lines[0] -eq '== processes test (3)') "detail: header '$($lines[0])'"
        Check ($text -match "pid=$($alive.Id) .*`n    cmd: alive-cmd x\.rsp-free") "detail: the live process's command line is missing:`n$text"
        Check ($text -match "pid=$($gone.Id)\b[^`n]*(exited|not readable)") "detail: the exited process is not reported:`n$text"
        Check ($text -match "pid=$($norow.Id) [^`n]*`n    cmd: \(no row in the process table") "detail: a live process with no row is not reported as such:`n$text"
        Check (Get-ProcessRowField $rows $alive.Id 'ParentProcessId') -eq 7 "row field: parent of a listed process"
        Check ($null -eq (Get-ProcessRowField $rows $gone.Id 'CommandLine')) "row field: a process with no row gives a value"
        # a process that throws while it is read (here: it has no ProcessName) is reported and does
        # not stop the next one
        $odd = [pscustomobject]@{ Id = 424242; HasExited = $false }
        $odd | Add-Member -MemberType ScriptProperty -Name Threads -Value { throw 'threads gone' }
        $two = @(Get-ProcessDetailLines 'odd' @($odd, $alive) $rows)
        Check (($two -join "`n") -match "pid=424242 not readable: ") "detail: a process that throws is not reported:`n$($two -join "`n")"
        Check (($two -join "`n") -match "pid=$($alive.Id) ") "detail: the process after one that throws is missing"
        $none = @(Get-ProcessDetailLines 'none' @() $rows)
        Check ($none.Count -eq 1 -and $none[0] -eq '== processes none (0)') "detail: no process gives '$($none -join '|')'"
    }
    finally {
        foreach ($p in $alive, $norow) { if (-not $p.HasExited) { $p.Kill() } }
    }

    # 10. silent for ~6 s with a 2 s stall window, but the probe moves at every poll (a build whose
    #     executor prints nothing until the end while its compilers keep working): not a hang, its
    #     own exit code, the samples counted
    $script:tick10 = 0
    $j = Run 'silent-progress' "'start'; Start-Sleep -Seconds 6; 'end'; exit 4" 2 $null 0 $null { $script:tick10++; "t$script:tick10" }
    Check (-not $j.R.Hung) "silent with progress: stopped as a hang"
    Check ($j.R.ExitCode -eq 4) "silent with progress: exit code $($j.R.ExitCode), want 4"
    Check ($j.Text -match 'end') "silent with progress: the command did not reach its end"
    Check ($j.R.ProgressSamples -ge 3) "silent with progress: $($j.R.ProgressSamples) samples, want >= 3"
    Check ($j.R.ProgressMoves -ge 2) "silent with progress: $($j.R.ProgressMoves) moves, want >= 2"

    # 11. the same silence, the probe readable but never moving (a compiler that waits forever):
    #     a hang, with every sample counted and none moving
    $k = Run 'silent-still' "'start'; Start-Sleep -Seconds 60; 'never printed'" 2 $null 0 $null { 'same' }
    Check ($k.R.Hung) "silent and still: not stopped"
    Check ($k.R.ProgressSamples -ge 1 -and $k.R.ProgressMoves -eq 0) "silent and still: samples $($k.R.ProgressSamples) moves $($k.R.ProgressMoves)"
    Check ($k.Seconds -lt 30) "silent and still: took $([int]$k.Seconds) s"

    # 12. a probe that reads nothing ($null, or a throw) is no progress and counts no sample: the
    #     caller fails on ProgressSamples 0
    $l = Run 'probe-blind' "'start'; Start-Sleep -Seconds 60" 2 $null 0 $null { $null }
    Check ($l.R.Hung) "blind probe: not stopped"
    Check ($l.R.ProgressSamples -eq 0) "blind probe: $($l.R.ProgressSamples) samples, want 0"
    $m = Run 'probe-throws' "'start'; Start-Sleep -Seconds 60" 2 $null 0 $null { throw 'cannot read' }
    Check ($m.R.Hung -and $m.R.ProgressSamples -eq 0 -and $m.R.ProgressErrors -ge 1) "throwing probe: hung $($m.R.Hung) samples $($m.R.ProgressSamples) errors $($m.R.ProgressErrors)"
    # without a probe, nothing is sampled (the result says so; a caller without a probe does not check)
    Check ($a.R.ProgressSamples -eq 0) "no probe: $($a.R.ProgressSamples) samples"

    # 13. the compile token: unchanged for the same files and compilers, moved by a new object file,
    #     a rewritten one, a compiler that starts, or a CPU gain of a whole step; not by a gain under it
    $objDir = Join-Path $dir "objs"
    New-Item -ItemType Directory -Path (Join-Path $objDir "sub") | Out-Null
    Set-Content -LiteralPath (Join-Path $objDir "sub\a.obj") "aa"
    Set-Content -LiteralPath (Join-Path $objDir "note.txt") "not an object"
    $p1 = @([pscustomobject]@{ Id = 11; CPU = 3.2 })
    $t0 = Get-CompileProgressToken $objDir $p1
    Check ($t0 -eq (Get-CompileProgressToken $objDir $p1)) "token: the same inputs give '$t0' and another"
    Check ($t0 -match '^objs=1:') "token: counts '$t0', want 1 object (the .txt is not one)"
    Check ($t0 -ne (Get-CompileProgressToken $objDir @([pscustomobject]@{ Id = 11; CPU = 3.9 }) 0.5)) "token: a 0.7 s gain with a 0.5 s step did not move it"
    Check ($t0 -eq (Get-CompileProgressToken $objDir @([pscustomobject]@{ Id = 11; CPU = 3.9 }))) "token: a 0.7 s gain under a 1 s step moved it"
    Check ($t0 -ne (Get-CompileProgressToken $objDir @([pscustomobject]@{ Id = 11; CPU = 4.2 }))) "token: a whole 1 s step did not move it"
    Check ($t0 -ne (Get-CompileProgressToken $objDir @($p1[0], [pscustomobject]@{ Id = 12; CPU = 0.0 }))) "token: a new compiler did not move it"
    Check ($t0 -ne (Get-CompileProgressToken $objDir @())) "token: a compiler that ended did not move it"
    Set-Content -LiteralPath (Join-Path $objDir "b.obj") "b"
    $t1 = Get-CompileProgressToken $objDir $p1
    Check ($t1 -ne $t0 -and $t1 -match '^objs=2:') "token: a new object file gives '$t1'"
    (Get-Item -LiteralPath (Join-Path $objDir "b.obj")).LastWriteTimeUtc = [DateTime]::UtcNow.AddMinutes(5)
    Check ((Get-CompileProgressToken $objDir $p1) -ne $t1) "token: a rewritten object file did not move it"
    # nothing seen (a wrong directory and no compiler) is no sample: $null, so ProgressSamples stays 0
    Check ($null -eq (Get-CompileProgressToken (Join-Path $dir "no-such-dir") @())) "token: a missing dir and no compilers give '$(Get-CompileProgressToken (Join-Path $dir 'no-such-dir') @())', want `$null"
    Check ((Get-CompileProgressToken (Join-Path $dir "no-such-dir") $p1) -match '^objs=0:0:0\|compilers=11\|') "token: a missing dir with a compiler is not a sample"

    # 14. the tree of a process: itself and its descendants, not a process outside it, and a row that
    #     is its own parent or a cycle does not loop
    $rows14 = @(
        [pscustomobject]@{ ProcessId = 10; ParentProcessId = 1 },
        [pscustomobject]@{ ProcessId = 11; ParentProcessId = 10 },
        [pscustomobject]@{ ProcessId = 12; ParentProcessId = 11 },
        [pscustomobject]@{ ProcessId = 20; ParentProcessId = 99 },
        [pscustomobject]@{ ProcessId = 30; ParentProcessId = 30 },
        [pscustomobject]@{ ProcessId = 40; ParentProcessId = 41 },
        [pscustomobject]@{ ProcessId = 41; ParentProcessId = 40 }
    )
    $tree = Get-TreeProcessIds $rows14 10
    Check (($tree.Keys | Sort-Object) -join ',' -eq '10,11,12') "tree: '$(($tree.Keys | Sort-Object) -join ',')', want 10,11,12"
    Check ((Get-TreeProcessIds @() 7).Keys -join ',' -eq '7') "tree: an empty table gives '$((Get-TreeProcessIds @() 7).Keys -join ',')', want the root"
    Check (((Get-TreeProcessIds $rows14 40).Keys | Sort-Object) -join ',' -eq '40,41') "tree: a cycle gives '$(((Get-TreeProcessIds $rows14 40).Keys | Sort-Object) -join ',')'"

    # 15. a compiler outside the command's tree that keeps gaining CPU does not keep a still command
    #     alive when the probe gives the token only the tree's compilers; the same compiler inside the
    #     tree does (else the first half compares nothing)
    $script:cpu15 = 0.0
    $fakeRows = @([pscustomobject]@{ ProcessId = 500; ParentProcessId = 77 })
    $outside = {
        param($p)
        $script:cpu15 += 2.0
        $tree = Get-TreeProcessIds $fakeRows ([int]$p.Id)
        $all = @([pscustomobject]@{ Id = 500; CPU = $script:cpu15 })
        Get-CompileProgressToken $objDir @($all | Where-Object { $tree.ContainsKey([int]$_.Id) })
    }
    $n = Run 'outside-compiler' "'start'; Start-Sleep -Seconds 60" 2 $null 0 $null $outside
    Check ($n.R.Hung) "outside compiler: a moving compiler outside the tree kept a still command alive"
    Check ($n.R.ProgressMoves -eq 0) "outside compiler: $($n.R.ProgressMoves) moves, want 0"
    $script:cpu15 = 0.0
    $inside = {
        param($p)
        $script:cpu15 += 2.0
        $tree = Get-TreeProcessIds @([pscustomobject]@{ ProcessId = 500; ParentProcessId = [int]$p.Id }) ([int]$p.Id)
        $all = @([pscustomobject]@{ Id = 500; CPU = $script:cpu15 })
        Get-CompileProgressToken $objDir @($all | Where-Object { $tree.ContainsKey([int]$_.Id) })
    }
    $o = Run 'inside-compiler' "'start'; Start-Sleep -Seconds 6; exit 5" 2 $null 0 $null $inside
    Check (-not $o.R.Hung -and $o.R.ExitCode -eq 5) "inside compiler (control): hung $($o.R.Hung) exit $($o.R.ExitCode), want a run to exit 5"
}
finally {
    Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
}

if ($checks -eq 0) { Write-Output "FAIL: nothing was compared"; exit 1 }
if ($failures -gt 0) { Write-Output "stall watch: $failures of $checks checks failed"; exit 1 }
Write-Output "stall watch: $checks checks passed"
exit 0
