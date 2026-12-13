# Diagnostics (wip branch only): one-at-a-time delta debugging of the WARP first-dispatch crash of the march program.
# Every case is the march diagnostic test in its bytes case (one march dispatch, the same rays), built with DXC.
# A case is named by the sha256 of its WGSL and runs three times; three equal outcomes make its outcome, anything
# else is "flaky" and stops the search. Every run is under the console debugger (cdb); a crash outcome is its
# signature: the faulting module and the offset into it, read from the debugger's instruction pointer and module list
# (run 21 showed the exit status is not stable for one shader: access violation and heap corruption). The exception
# code, the top frames and the last phase marker (module / pipeline / submit / scope / poll, with the dispatch index)
# are recorded on the run line, outside the signature. A heap corruption (c0000374) names where it was detected, not
# where it was written: when one shows, the baseline runs again under full page heap, and the search runs there.
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [int]$Cap = 600,
    # for a dry run off Windows: a directory holding dxc (the SDK's is found otherwise)
    [string]$DxcDir = '',
    # FXC /Od confirmation of the end set (each FXC /Od case takes up to 25 min, so it is its own run)
    [switch]$Fxc,
    # for a dry run off Windows: the debugger to run each case under (the SDK's cdb is found otherwise)
    [string]$Cdb = '',
    [string]$Gflags = ''
)
$ErrorActionPreference = 'Continue'
$T = 'sheet_field::gpu::tests::diag_warp_first_march'
$Work = (Get-Location).Path
$Managed = @('ALICE_SDF_DIAG_STUB', 'ALICE_SDF_DIAG_MARCH', 'WGPU_DX12_COMPILER', 'WGPU_VALIDATION',
    'WGPU_GPU_BASED_VALIDATION', 'ALICE_SDF_DIAG_DUMP_ONLY', 'ALICE_SDF_DIAG_DUMP_DIR', 'ALICE_SDF_DIAG_RESULT_FILE')
$Kits = if ($DxcDir) { Get-Item (Join-Path $DxcDir 'dxcompiler.dll') } else { Get-ChildItem 'C:\Program Files (x86)\Windows Kits\10\bin\10.*\x64\dxcompiler.dll' -ErrorAction SilentlyContinue |
    Sort-Object { [version]($_.Directory.Parent.Name) } | Select-Object -Last 1 }
if (-not $Kits) { Write-Output 'STOP no dxcompiler.dll in the Windows SDK'; exit 1 }
$Dxc = $Kits.Directory.FullName
$Dbg = 'C:\Program Files (x86)\Windows Kits\10\Debuggers\x64'
if (-not $Cdb) { $Cdb = Join-Path $Dbg 'cdb.exe' }
if (-not $Gflags) { $Gflags = Join-Path $Dbg 'gflags.exe' }
if (-not (Test-Path $Cdb)) { Write-Output "STOP no cdb at $Cdb"; exit 1 }
$Sym = Join-Path $Work 'sym'
New-Item -ItemType Directory -Force -Path $Sym | Out-Null
$PageHeap = $false
$env:PATH = "$Dxc$([IO.Path]::PathSeparator)$env:PATH"
$env:CARGO_MANIFEST_DIR = $Work
$env:ALICE_SDF_DIAG_CASE = 'bytes'
$env:ALICE_SDF_DIAG_PHASE = '1'
$env:ALICE_SDF_DIAG_POLL_LOG = '1'
$env:ALICE_SDF_DIAG_WAIT_MS = [string](($Cap - 60) * 1000)
New-Item -ItemType Directory -Force -Path dump, logs | Out-Null
Write-Output "DXC dir $Dxc"
& (Join-Path $Dxc "dxc.exe") --version 2>&1 | ForEach-Object { "DXC_VERSION $_" }

function Set-CaseEnv([hashtable]$Vars) {
    foreach ($k in $Managed) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    if (-not $Vars.ContainsKey('WGPU_DX12_COMPILER')) { $env:WGPU_DX12_COMPILER = 'dxc' }
    foreach ($k in $Vars.Keys) {
        if ($Vars[$k] -ne '') { Set-Item "Env:$k" $Vars[$k] }
    }
}

# sxd av: break on an access violation only when unhandled (second chance); a heap corruption breaks on its own
$CdbCmds = 'sxd av; g; .echo CDB_BREAK; .lastevent; .ecxr; .echo CDB_IP; ? @$ip; .echo CDB_STACK; kb 12; .echo CDB_MODULES; lm; .echo CDB_END; q'
function Start-Debugged([string]$Out, [string]$Err) {
    $a = @('-G', '-lines', '-y', "`"cache*$Sym;srv*https://msdl.microsoft.com/download/symbols`"", '-c', "`"$CdbCmds`"",
        "`"$Exe`"", $T, '--exact', '--nocapture')
    $p = Start-Process -FilePath $Cdb -ArgumentList ($a -join ' ') -NoNewWindow -PassThru `
        -RedirectStandardOutput $Out -RedirectStandardError $Err
    $null = $p.Handle
    return $p
}

# the fault from a cdb log: exception code, instruction pointer -> module + offset (from lm), top frames
function Read-Fault([string[]]$Lines) {
    if (-not ($Lines | Where-Object { $_ -match '^CDB_BREAK' })) { return $null }
    $code = 'none'
    foreach ($ln in $Lines) { $m = [regex]::Match($ln, 'Last event: .*code ([0-9a-fA-F]{8})'); if ($m.Success) { $code = $m.Groups[1].Value.ToLower(); break } }
    # no exception (the process exited, or the debugger never broke): not a crash
    if ($code -eq 'none') { return $null }
    $ip = $null
    foreach ($ln in $Lines) { $m = [regex]::Match($ln, '^Evaluate expression: .* = ([0-9a-fA-F`]+)\s*$'); if ($m.Success) { $ip = [Convert]::ToUInt64(($m.Groups[1].Value -replace '`', ''), 16); break } }
    $mod = 'unknown'; $off = 'none'; $sec = ''
    foreach ($ln in $Lines) {
        if ($ln -match '^CDB_(MODULES|STACK|END|IP)') { $sec = $ln; continue }
        if ($sec -eq 'CDB_MODULES' -and $null -ne $ip) {
            $m = [regex]::Match($ln, '^([0-9a-fA-F`]+)\s+([0-9a-fA-F`]+)\s+(\S+)')
            if ($m.Success) {
                $lo = [Convert]::ToUInt64(($m.Groups[1].Value -replace '`', ''), 16)
                $hi = [Convert]::ToUInt64(($m.Groups[2].Value -replace '`', ''), 16)
                if ($ip -ge $lo -and $ip -lt $hi) { $mod = $m.Groups[3].Value; $off = '0x{0:x}' -f ($ip - $lo) }
            }
        }
    }
    # top frames: the call-site column of kb (the last field holding module!symbol or +0x)
    $top = @(); $sec = ''
    foreach ($ln in $Lines) {
        if ($ln -match '^CDB_') { $sec = $ln; continue }
        if ($sec -eq 'CDB_STACK' -and $top.Count -lt 5 -and $ln -match '^[0-9a-f]{2} ') {
            $f = @($ln -split '\s+' | Where-Object { $_ -match '!|\+0x' })
            if ($f.Count -gt 0) { $top += $f[-1] }
        }
    }
    return @{ sig = "$mod+$off"; code = $code; top = ($top -join '|') }
}

function Start-Test([string]$Out, [string]$Err) {
    $p = Start-Process -FilePath $Exe -ArgumentList "$T --exact --nocapture" -NoNewWindow -PassThru `
        -RedirectStandardOutput $Out -RedirectStandardError $Err
    $null = $p.Handle
    return $p
}

# the case's WGSL and its DXIL (dxc with validation on), before the device sees it; returns the WGSL sha256
function Invoke-Dump([string]$Tag, [hashtable]$Vars) {
    $dir = Join-Path (Join-Path $Work "dump") $Tag
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    Set-CaseEnv $Vars
    $env:ALICE_SDF_DIAG_DUMP_ONLY = '1'
    $env:ALICE_SDF_DIAG_DUMP_DIR = $dir
    $p = Start-Test (Join-Path "logs" "dump_$Tag.out") (Join-Path "logs" "dump_$Tag.log")
    if (-not $p.WaitForExit(300000)) { Stop-Process -Id $p.Id -Force; Write-Host "DUMP $Tag timed out"; return 'none' }
    $p.WaitForExit()
    $wgsl = Join-Path $dir 'march.wgsl'
    if (-not (Test-Path $wgsl)) { Write-Host "DUMP $Tag no wgsl (exit $($p.ExitCode))"; return 'none' }
    $sha = (Get-FileHash -Algorithm SHA256 $wgsl).Hash.ToLower().Substring(0, 16)
    & (Join-Path $Dxc "dxc.exe") -nologo -T cs_6_0 -E march_main -Fc (Join-Path $dir "dxil.asm") (Join-Path $dir "march_sm60.hlsl") *> (Join-Path $dir "dxc.txt")
    $vrc = $LASTEXITCODE
    $asmf = Join-Path $dir "dxil.asm"
    $asm = if (Test-Path $asmf) { Get-Content $asmf } else { @() }
    # the declaration side of the DXIL: the resource table, then every alloca and groupshared (addrspace 3) line
    $res = @(); $in = $false
    foreach ($l in $asm) {
        if ($l -match '^; Resource Bindings:') { $in = $true }
        elseif ($in -and $l -match '^;\s*$') { if ($res.Count -gt 3) { $in = $false } }
        if ($in) { $res += $l }
    }
    $res | Set-Content (Join-Path $dir "resources.txt")
    @($res + ($asm | Where-Object { $_ -match '\balloca\b|addrspace\(3\)' })) | Set-Content (Join-Path $dir "decls.txt")
    $loop = (Select-String -Path (Join-Path "logs" "dump_$Tag.log") -Pattern '^STEP loop check' | Select-Object -Last 1).Line
    Write-Host "DUMP $Tag sha=$sha dxc_validate_rc=$vrc resource_lines=$($res.Count) allocas=$(($asm | Where-Object { $_ -match '\balloca\b' }).Count) $loop"
    return $sha
}

function Invoke-Once([string]$Tag, [int]$I, [hashtable]$Vars) {
    Set-CaseEnv $Vars
    $resf = Join-Path (Join-Path $Work "logs") "res_${Tag}_$I.txt"
    Remove-Item $resf -ErrorAction SilentlyContinue
    $env:ALICE_SDF_DIAG_RESULT_FILE = $resf
    $outf = Join-Path (Join-Path $Work "logs") "out_${Tag}_$I.bin"
    Remove-Item $outf -ErrorAction SilentlyContinue
    $env:ALICE_SDF_DIAG_OUT_FILE = $outf
    $log = Join-Path "logs" "d_${Tag}_$I.log"
    $dbgf = Join-Path "logs" "d_${Tag}_$I.out"
    $t0 = Get-Date
    $p = Start-Debugged $dbgf $log
    if (-not $p.WaitForExit($Cap * 1000)) {
        Stop-Process -Id $p.Id -Force
        Get-Process -Name 'cdb' -ErrorAction SilentlyContinue | Stop-Process -Force
        Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($Exe)) -ErrorAction SilentlyContinue | Stop-Process -Force
        $o = 'inconclusive'
        Write-Host "RUN $Tag $I outcome=$o s=$([int]((Get-Date) - $t0).TotalSeconds)"
        return $o
    }
    # WaitForExit with a timeout returns before the redirected output is flushed; the no-argument form waits for it
    $p.WaitForExit()
    $res = if (Test-Path $resf) { (Get-Content $resf -Raw).Trim() } else { '' }
    # the debuggee's own output (PHASE / STEP lines) reaches the debugger's console, so both files are read
    $Lines = @(); foreach ($lf in @($dbgf, $log)) { if (Test-Path $lf) { $Lines += @(Get-Content $lf) } }
    $phase = ($Lines | Where-Object { $_ -match '^PHASE ' } | Select-Object -Last 1)
    if (-not $phase) { $phase = 'PHASE none' }
    $ft = Read-Fault $Lines
    if ($res -match 'CTRL_CMP compared=(\d+) mismatched=(\d+)') {
        $o = if ([int]$Matches[1] -gt 0 -and [int]$Matches[2] -eq 0) { 'correct' } elseif ([int]$Matches[1] -eq 0) { 'zero-compared' } else { 'wrong' }
    } elseif ($ft) {
        # the signature is the faulting module + offset only; code, phase and top frames are recorded beside it
        $o = "crash fault=$($ft.sig)"
        $script:Codes += $ft.code
    } elseif ($res -match 'BYTES_OUT') {
        $o = 'ran'
    } elseif ($res -match 'DispatchDidNotFinish') {
        $o = 'inconclusive'
    } elseif ($res -match '^ERR') {
        $o = 'error'
    } else {
        $o = 'no-result'
    }
    $extra = if ($ft) { "code=$($ft.code) top=[$($ft.top)] " } else { '' }
    $extra += ($phase -replace '^PHASE ', 'phase=' -replace ' ', '_')
    # a run that is not a crash keeps its output words (sha256 printed) for the comparison with lavapipe
    $osha = if (Test-Path $outf) { (Get-FileHash -Algorithm SHA256 $outf).Hash.ToLower().Substring(0, 16) } else { 'none' }
    Write-Host "RUN $Tag $I outcome=$o $extra out_sha=$osha s=$([int]((Get-Date) - $t0).TotalSeconds) result=[$res]"
    return $o
}

function Invoke-Case([string]$Tag, [hashtable]$Vars, [int]$Runs = 3) {
    $sha = Invoke-Dump $Tag $Vars
    $outs = @(); for ($i = 1; $i -le $Runs; $i++) { $outs += (Invoke-Once $Tag $i $Vars) }
    $u = @($outs | Sort-Object -Unique)
    $o = if ($u.Count -eq 1) { $u[0] } else { 'flaky' }
    Write-Host "CASE $Tag sha=$sha outcome=$o"
    return $o
}

function Last-Outcome($r) { return ($r | Select-Object -Last 1) }

$script:Codes = @()
function Set-PageHeap([bool]$On) {
    $img = [IO.Path]::GetFileName($Exe)
    $arg = if ($On) { "/p /enable $img /full" } else { "/p /disable $img" }
    & $Gflags ($arg -split ' ') 2>&1 | ForEach-Object { "GFLAGS $_" }
    $script:PageHeap = $On
    Write-Host "PAGEHEAP $On image=$img rc=$LASTEXITCODE"
}

# 1. the positive control (same pipeline, layout and dispatch size, every binding declared), its mutant (one local
# declared twice: naga refuses it, so the control's check must come out red), then the baseline
$ctrl = Last-Outcome (Invoke-Case 'control' @{ ALICE_SDF_DIAG_MARCH = 'control' })
$cmut = Last-Outcome (Invoke-Case 'control_mutant' @{ ALICE_SDF_DIAG_MARCH = 'control_broken' } 1)
$script:Codes = @()
$base = Last-Outcome (Invoke-Case 'base' @{})
$a = Get-Content (Join-Path (Join-Path 'dump' 'control') 'resources.txt') -ErrorAction SilentlyContinue
$b = Get-Content (Join-Path (Join-Path 'dump' 'base') 'resources.txt') -ErrorAction SilentlyContinue
$eq = ($a -and $b -and (($a -join "`n") -eq ($b -join "`n")))
Write-Host "RESOURCES_EQUAL $eq control_lines=$(@($a).Count) base_lines=$(@($b).Count)"
if ($cmut -ne 'zero-compared') { Write-Host "STOP control mutant outcome=$cmut (must be zero-compared: the control's check has no teeth)"; exit 1 }
if ($ctrl -ne 'correct') { Write-Host "STOP control outcome=$ctrl (the harness has not shown a non-crash)"; exit 1 }
Write-Host "CODES base=[$(($script:Codes | Sort-Object -Unique) -join ',')]"
# a heap corruption names where it was detected: the baseline again under full page heap, so the fault is the writer
if (($script:Codes -contains 'c0000374') -or ($script:Codes -contains '80000003')) {
    Set-PageHeap $true
    $base = Last-Outcome (Invoke-Case 'base_pageheap' @{})
    Write-Host "SEARCH under page heap, baseline outcome=$base"
}
if ($base -eq 'flaky') { Write-Host "STOP baseline flaky (the fault is not one module+offset)"; if ($PageHeap) { Set-PageHeap $false }; exit 0 }
if ($base -notlike 'crash*') { Write-Host "STOP baseline outcome=$base (no crash to search)"; if ($PageHeap) { Set-PageHeap $false }; exit 0 }

# 2. one-at-a-time removal of the march's functions (each removal = that function's body stubbed), kept when the
# crash signature is unchanged; repeated until a full pass removes nothing (1-minimal)
$feats = @('kink_exact', 'walk_first_root', 'crossing_inside', 'k_closest', 'sample_sheet')
$removed = @()
$pairs = @{}
# until a pass removes nothing (then the set is 1-minimal); each pass that continues removed one, so at most
# one more pass than there are functions
for ($pass = 1; $pass -le $feats.Count + 1; $pass++) {
    $changed = $false
    foreach ($f in $feats) {
        if ($removed -contains $f) { continue }
        $cand = @($removed + $f)
        $tag = 'rm_' + ($cand -join '+')
        $o = Last-Outcome (Invoke-Case $tag @{ ALICE_SDF_DIAG_STUB = ($cand -join ',') })
        if ($o -eq 'flaky') { Write-Host "STOP flaky at $tag"; if ($PageHeap) { Set-PageHeap $false }; exit 0 }
        if ($o -eq 'inconclusive') { Write-Host "STOP inconclusive at $tag (kept apart, not read as a change)"; if ($PageHeap) { Set-PageHeap $false }; exit 0 }
        if ($o -eq $base) {
            $removed = $cand; $changed = $true
            Write-Host "STEP pass=$pass remove $f kept (same crash)"
        } else {
            $pairs[$f] = @{ tag = $tag; outcome = $o }
            Write-Host "STEP pass=$pass remove $f needed (outcome $o)"
        }
    }
    if (-not $changed) { Write-Host "MINIMAL pass=$pass removed nothing (1-minimal over the listed functions)"; break }
}
$needed = @($feats | Where-Object { $removed -notcontains $_ })
$crashTag = if ($removed.Count -eq 0) { 'base' } else { 'rm_' + ($removed -join '+') }
Write-Host "END removed=[$($removed -join ',')] needed=[$($needed -join ',')] order=[$($feats -join ',')] crash_case=$crashTag"
if ($needed.Count -eq 0) { Write-Host 'END every listed function removed and still the same crash: the march body itself is needed (next stage: the cut switches)'; if ($PageHeap) { Set-PageHeap $false }; exit 0 }

# 3. the end set: the crash case and, for each needed function, its partner (that function also removed); the mutant
# is the crash case itself (the partner with that one removal reverted), measured again under FXC /Od, and once with
# the D3D12 debug layer and GPU-based validation
$crashVars = @{ ALICE_SDF_DIAG_STUB = ($removed -join ',') }
foreach ($f in $needed) {
    $pt = $pairs[$f].tag
    Write-Host "PAIR needed=$f crash=$crashTag partner=$pt partner_outcome=$($pairs[$f].outcome)"
    $cw = Join-Path (Join-Path 'dump' $crashTag) 'march.wgsl'; $pw = Join-Path (Join-Path 'dump' $pt) 'march.wgsl'
    $cd = Join-Path (Join-Path 'dump' $crashTag) 'decls.txt'; $pd = Join-Path (Join-Path 'dump' $pt) 'decls.txt'
    if ((Test-Path $cw) -and (Test-Path $pw)) {
        git diff --no-index --stat $cw $pw | ForEach-Object { "WGSL_DIFF $_" }
        git diff --no-index $cd $pd | Set-Content (Join-Path 'dump' "decls_$f.diff")
        git diff --no-index $cw $pw | Set-Content (Join-Path 'dump' "wgsl_$f.diff")
        Write-Host "DECLS_DIFF $f lines=$(@(Get-Content (Join-Path 'dump' "decls_$f.diff")).Count)"
    } else { Write-Host "DIFF $f missing dump" }
    $pv = @{ ALICE_SDF_DIAG_STUB = ((@($removed + $f)) -join ',') }
    if ($Fxc) {
        $fx = $crashVars.Clone(); $fx['WGPU_DX12_COMPILER'] = 'fxc'
        $px = $pv.Clone(); $px['WGPU_DX12_COMPILER'] = 'fxc'
        $null = Invoke-Case "fxc_crash_$f" $fx
        $null = Invoke-Case "fxc_partner_$f" $px
    } else { Write-Host "FXC deferred needed=$f" }
}
$vv = $crashVars.Clone(); $vv['WGPU_VALIDATION'] = '1'; $vv['WGPU_GPU_BASED_VALIDATION'] = '1'
$null = Invoke-Case 'validation_crash' $vv 1
if ($PageHeap) { Set-PageHeap $false }
exit 0
