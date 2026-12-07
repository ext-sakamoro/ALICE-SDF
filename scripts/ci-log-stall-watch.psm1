# Runs a command with its output in log files and stops it when it stops making progress.
# Author: Moroya Sakamoto
#
# A build that hangs without output otherwise holds the self-hosted runner until the job's
# timeout-minutes, and the job log only says "The operation was canceled". Here the command's
# whole process tree is killed after StallSeconds without a new line on stdout or stderr, and
# the caller gets Hung = $true and the last line printed, so the failure names the hang and
# where it stopped.
#
#   Import-Module ./scripts/ci-log-stall-watch.psm1
#   $r = Invoke-StallWatched -FilePath x.bat -ArgumentList @('a', 'b') -LogPath out.log -StallSeconds 1200
#   $r.Hung / $r.ExitCode / $r.LastLine / $r.StalledSeconds / $r.StderrPath / $r.DroppedLines
#
# The process is started here (System.Diagnostics.Process with ArgumentList: each argument
# reaches the command as given) and its stdout / stderr lines are written to $LogPath and
# "$LogPath.stderr" by this module. A process the command leaves running (a detached grandchild,
# or a server such as mspdbsrv that a compiler starts outside the tree) can keep the pipes open
# after the command exits: the module waits a bounded time for the streams to end, then closes
# its files and counts any later line as dropped, so it neither waits on such a process nor
# fails because one still writes. Both files are opened shared, readable while they are written.
# -OnHang runs before the kill with the process object, so the caller can record what the tree
# is doing (its output goes to the host; its errors are reported, not thrown).
# Every line is also written to "$LogPath.times" as "<seconds since start>\t<out|err>\t<line>",
# so a silent stretch can be read afterwards (the two logs keep the command's own text).
# -OnSnapshot (with -SnapshotSeconds > 0) runs every SnapshotSeconds while the command runs, with
# the process object, so the caller can record what the tree is doing before any hang.
#
# -ProgressProbe (optional) is read at every poll with the process object and returns a token (any
# value; $null or a throw is an unreadable sample). A token that differs from the previous readable
# one is progress, like a new line: a command that is silent but whose probe moves (UE 5.8's build
# executor prints every action line only when the whole build ends, 19-20 min after the last line
# of a green build, while its compilers keep starting and writing object files) is not stopped.
# The result's ProgressSamples counts the readable samples: a caller that passes a probe fails the
# step when it is 0 (a probe that never read anything watched nothing). Get-CompileProgressToken
# builds such a token from object files and compiler processes, and gives $null (no sample) while it
# sees neither, so a probe pointed at the wrong directory with no compiler counts nothing.
# Get-TreeProcessIds gives the ids of a process and its descendants from a process table, so the
# caller can give the token only the compilers of its own command (a compiler of another job on
# the same machine must not keep a stuck command alive).
#
# Get-ProcessDetailLines gives the lines an OnHang / OnSnapshot handler prints for the compilers
# (command line and response file from a Win32_Process row, thread states), tolerating a process
# that exited or has no row.
#
# Tests: scripts/test-ci-log-stall-watch.ps1

# the callers run under Latest; the module's own scope does not inherit it, so it is set here too
Set-StrictMode -Version Latest

if (-not ('AliceCi.StallRunner' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Diagnostics;
using System.IO;
using System.Threading;

namespace AliceCi {
    public sealed class StallRunner : IDisposable {
        readonly object gate = new object();
        readonly ManualResetEventSlim outEnd = new ManualResetEventSlim(false);
        readonly ManualResetEventSlim errEnd = new ManualResetEventSlim(false);
        StreamWriter outW, errW, timesW;
        readonly Stopwatch clock = Stopwatch.StartNew();
        bool closed;
        long lines, dropped;
        string last = "";

        public Process Proc { get; private set; }
        public long Lines { get { lock (gate) return lines; } }
        public long Dropped { get { lock (gate) return dropped; } }
        public string LastLine { get { lock (gate) return last; } }

        static StreamWriter Open(string path) {
            var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.ReadWrite | FileShare.Delete);
            return new StreamWriter(fs) { AutoFlush = true };
        }

        public static StallRunner Start(string file, string[] args, string outPath, string errPath, string timesPath) {
            var r = new StallRunner();
            r.outW = Open(outPath);
            r.errW = Open(errPath);
            r.timesW = Open(timesPath);
            var psi = new ProcessStartInfo(file) {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };
            foreach (var a in args) psi.ArgumentList.Add(a);
            var p = new Process { StartInfo = psi };
            p.OutputDataReceived += (s, e) => r.Take(r.outW, "out", e.Data, r.outEnd);
            p.ErrorDataReceived += (s, e) => r.Take(r.errW, "err", e.Data, r.errEnd);
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            r.Proc = p;
            return r;
        }

        void Take(StreamWriter w, string stream, string line, ManualResetEventSlim end) {
            if (line == null) { end.Set(); return; }
            lock (gate) {
                if (closed) { dropped++; return; }
                w.WriteLine(line);
                timesW.WriteLine(clock.Elapsed.TotalSeconds.ToString("F1", System.Globalization.CultureInfo.InvariantCulture) + "\t" + stream + "\t" + line);
                lines++;
                if (line.Trim().Length > 0) last = line;
            }
        }

        // true when both streams ended within the time (no process holds them any more)
        public bool WaitStreams(int milliseconds) {
            var deadline = DateTime.UtcNow.AddMilliseconds(milliseconds);
            if (!outEnd.Wait(milliseconds)) return false;
            var rest = (int)Math.Max(0, (deadline - DateTime.UtcNow).TotalMilliseconds);
            return errEnd.Wait(rest);
        }

        public void Close() {
            lock (gate) {
                if (closed) return;
                closed = true;
                outW.Dispose();
                errW.Dispose();
                timesW.Dispose();
            }
        }

        public void Dispose() { Close(); }
    }
}
'@
}

# reads a file another process may still hold open for writing; $null when it cannot be read
function Read-Shared([string] $Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    try {
        $fs = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete)
        try { return (New-Object IO.StreamReader($fs)).ReadToEnd() } finally { $fs.Dispose() }
    }
    catch { return $null }
}

function Invoke-StallWatched {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)] [string] $FilePath,
        [string[]] $ArgumentList = @(),
        # stdout goes here; stderr goes to "$LogPath.stderr" (both replaced at the start)
        [Parameter(Mandatory = $true)] [string] $LogPath,
        [Parameter(Mandatory = $true)] [ValidateRange(1, 86400)] [int] $StallSeconds,
        [ValidateRange(1, 3600)] [int] $PollSeconds = 5,
        # how long to wait, after the command exits, for the output streams to end
        [ValidateRange(0, 600)] [int] $DrainSeconds = 5,
        [scriptblock] $OnHang = $null,
        # 0: no snapshots; otherwise OnSnapshot runs every SnapshotSeconds (checked at each poll)
        [ValidateRange(0, 86400)] [int] $SnapshotSeconds = 0,
        [scriptblock] $OnSnapshot = $null,
        # read at every poll; a changed token is progress (see the header)
        [scriptblock] $ProgressProbe = $null
    )
    $errPath = "$LogPath.stderr"
    $timesPath = "$LogPath.times"
    $runner = [AliceCi.StallRunner]::Start($FilePath, [string[]] $ArgumentList, $LogPath, $errPath, $timesPath)
    $proc = $runner.Proc
    try {
        $seen = -1
        $lastGrowth = [DateTime]::UtcNow
        $hung = $false
        $stalled = 0
        $snapshots = 0
        $lastSnap = [DateTime]::UtcNow
        $samples = 0
        $probeMoves = 0
        $probeErrors = 0
        $token = $null
        while (-not $proc.WaitForExit($PollSeconds * 1000)) {
            if ($OnSnapshot -and $SnapshotSeconds -gt 0 -and ([DateTime]::UtcNow - $lastSnap).TotalSeconds -ge $SnapshotSeconds) {
                $lastSnap = [DateTime]::UtcNow
                try { & $OnSnapshot $proc | Out-Host; $snapshots++ } catch { Write-Host "stall watch: OnSnapshot failed: $($_.Exception.Message)" }
            }
            if ($ProgressProbe) {
                $t = $null
                try { $t = & $ProgressProbe $proc } catch { $probeErrors++; $t = $null }
                if ($null -ne $t) {
                    $samples++
                    $ts = [string] $t
                    if ($null -ne $token -and $ts -ne $token) {
                        $probeMoves++
                        $lastGrowth = [DateTime]::UtcNow
                    }
                    $token = $ts
                }
            }
            $now = $runner.Lines
            if ($now -ne $seen) {
                $seen = $now
                $lastGrowth = [DateTime]::UtcNow
                continue
            }
            $stalled = [int]([DateTime]::UtcNow - $lastGrowth).TotalSeconds
            if ($stalled -ge $StallSeconds) {
                $hung = $true
                break
            }
        }
        $lastLine = $runner.LastLine
        if ($hung) {
            if ($OnHang) {
                # to the host, not the pipeline: the function's only output is the result object
                try { & $OnHang $proc | Out-Host } catch { Write-Host "stall watch: OnHang failed: $($_.Exception.Message)" }
            }
            # the whole tree: the batch file's cmd, UAT, UBT and the compilers it started
            try { $proc.Kill($true) } catch { }
            $proc.WaitForExit(30000) | Out-Null
        }
        $drained = $runner.WaitStreams($DrainSeconds * 1000)
        $exit = if ($hung) { $null } else { $proc.ExitCode }
    }
    finally {
        $runner.Close()
    }
    return [pscustomobject]@{
        Hung           = $hung
        ExitCode       = $exit
        LastLine       = $lastLine
        StalledSeconds = $stalled
        StderrPath     = $errPath
        # each line with its seconds since the start and its stream (out / err)
        TimesPath      = $timesPath
        # how many times OnSnapshot ran
        Snapshots      = $snapshots
        # false when a process outside the command still held its output after it exited
        Drained        = $drained
        DroppedLines   = $runner.Dropped
        # readable probe samples, how many of them moved the token, and the probe's throws
        ProgressSamples = $samples
        ProgressMoves  = $probeMoves
        ProgressErrors = $probeErrors
    }
}

# The value of field $Name of the row of process $Id in $Rows (Win32_Process rows, or any objects
# with a ProcessId), or $null when no row has that id. A process that exits between Get-Process
# and the process-table snapshot has no row, and reading a field of $null under
# Set-StrictMode -Version Latest throws.
function Get-ProcessRowField($Rows, [int] $Id, [string] $Name) {
    foreach ($r in @($Rows)) {
        if ($null -ne $r -and [int] $r.ProcessId -eq $Id) { return $r.$Name }
    }
    return $null
}

# What each process in $Procs is doing, for the log of a hang: CPU, handles, thread states and,
# from its row in $Rows (Win32_Process), the command line, with the first lines of each response
# file (@file.rsp) it names (cl.exe reads its options and the source from one). A process with no
# row, or one that has exited, is reported as such; each process is read on its own, so one that
# cannot be read does not lose the lines of the others.
function Get-ProcessDetailLines([string] $Title, $Procs, $Rows) {
    $procs = @($Procs)
    $lines = @("== processes $Title ($($procs.Count))")
    foreach ($c in $procs) {
        $id = $c.Id
        try {
            if ($c.HasExited) {
                $lines += "  pid=$id exited before it was read"
                continue
            }
            $states = @($c.Threads | Group-Object { if ("$($_.ThreadState)" -eq "Wait") { "Wait:$($_.WaitReason)" } else { "$($_.ThreadState)" } } |
                ForEach-Object { "$($_.Name)x$($_.Count)" }) -join " "
            $lines += ("  {0} pid={1} cpu={2:N1}s handles={3} threads=[{4}]" -f $c.ProcessName, $id, $c.CPU, $c.HandleCount, $states)
            $cmd = Get-ProcessRowField $Rows $id 'CommandLine'
            if ($null -eq $cmd) {
                $lines += "    cmd: (no row in the process table: it exited, or the table was not read)"
                continue
            }
            $lines += "    cmd: $cmd"
            foreach ($rsp in @([regex]::Matches("$cmd", '@"?([^"\s]+\.rsp)"?') | ForEach-Object { $_.Groups[1].Value })) {
                if (Test-Path -LiteralPath $rsp) { Get-Content -LiteralPath $rsp -TotalCount 40 | ForEach-Object { $lines += "    rsp: $_" } }
            }
        }
        catch {
            $lines += "  pid=$id not readable: $($_.Exception.Message)"
        }
    }
    return $lines
}

# A progress token for a compile: the object files under $ObjRoot (count, the newest write time
# and the total size), the ids of the compiler processes in $Processes (objects with Id and CPU,
# such as Get-Process cl, link) and their summed CPU seconds in whole steps of $CpuStepSeconds. Any
# new or rewritten object, any compiler that starts or ends, or a CPU gain of a whole step changes
# it; a compiler that waits without CPU leaves it as it is. The CPU is summed over the compilers
# present now, so one that ends lowers the sum: its id leaving the list moves the token anyway.
# $null when there is no object file and no compiler (nothing seen, not a sample).
function Get-CompileProgressToken([string] $ObjRoot, $Processes, [double] $CpuStepSeconds = 1.0) {
    $objs = @(Get-ChildItem -LiteralPath $ObjRoot -Recurse -Filter *.obj -File -ErrorAction SilentlyContinue)
    $newest = 0L
    $bytes = 0L
    foreach ($o in $objs) {
        $bytes += $o.Length
        if ($o.LastWriteTimeUtc.Ticks -gt $newest) { $newest = $o.LastWriteTimeUtc.Ticks }
    }
    $procs = @($Processes | Where-Object { $null -ne $_ })
    if ($objs.Count -eq 0 -and $procs.Count -eq 0) { return $null }
    $ids = @($procs | ForEach-Object { [int] $_.Id } | Sort-Object) -join ","
    $cpu = 0.0
    foreach ($p in $procs) { if ($null -ne $p.CPU) { $cpu += [double] $p.CPU } }
    $steps = [math]::Floor($cpu / $CpuStepSeconds)
    return "objs=$($objs.Count):${newest}:$bytes|compilers=$ids|cpu-steps=$steps"
}

# The ids of process $RootId and of every descendant in $Rows (Win32_Process rows, or any objects
# with ProcessId and ParentProcessId), as a hashtable of id -> $true. A row whose parent is itself
# or a cycle does not loop; a process outside the tree is not included.
function Get-TreeProcessIds($Rows, [int] $RootId) {
    $inTree = @{ $RootId = $true }
    $rows = @($Rows | Where-Object { $null -ne $_ })
    $grew = $true
    while ($grew) {
        $grew = $false
        foreach ($q in $rows) {
            $id = [int] $q.ProcessId
            if ($inTree.ContainsKey([int] $q.ParentProcessId) -and -not $inTree.ContainsKey($id)) {
                $inTree[$id] = $true
                $grew = $true
            }
        }
    }
    return $inTree
}

Export-ModuleMember -Function Invoke-StallWatched, Read-Shared, Get-ProcessRowField, Get-ProcessDetailLines, Get-CompileProgressToken, Get-TreeProcessIds
