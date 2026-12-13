# Diagnostics (wip branch only): one-at-a-time delta debugging of the WARP first-dispatch crash of the march program.
# Every case is the march diagnostic test in its bytes case (one march dispatch, the same rays), built with DXC.
# A case is named by the sha256 of its WGSL and runs three times; three equal outcomes make its outcome, anything
# else is "flaky" and stops the search. A crash outcome is its signature: exit status (NTSTATUS), the faulting
# module and offset from the Application log (event 1000, or "absent"), and the last phase marker the process
# printed (module / pipeline / submit / scope / poll, with the dispatch index).
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [int]$Cap = 600,
    # for a dry run off Windows: a directory holding dxc (the SDK's is found otherwise)
    [string]$DxcDir = '',
    # FXC /Od confirmation of the end set (each FXC /Od case takes up to 25 min, so it is its own run)
    [switch]$Fxc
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
    $t0 = Get-Date
    $p = Start-Test (Join-Path "logs" "d_${Tag}_$I.out") $log
    if (-not $p.WaitForExit($Cap * 1000)) {
        Stop-Process -Id $p.Id -Force
        Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($Exe)) -ErrorAction SilentlyContinue | Stop-Process -Force
        $o = 'inconclusive'
        Write-Host "RUN $Tag $I outcome=$o s=$([int]((Get-Date) - $t0).TotalSeconds)"
        return $o
    }
    # WaitForExit with a timeout returns before the redirected output is flushed; the no-argument form waits for it
    $p.WaitForExit()
    $code = '{0:X8}' -f $p.ExitCode
    $res = if (Test-Path $resf) { (Get-Content $resf -Raw).Trim() } else { '' }
    $phase = (Select-String -Path $log -Pattern '^PHASE ' | Select-Object -Last 1).Line
    if (-not $phase) { $phase = 'PHASE none' }
    Start-Sleep -Seconds 3
    $ev = Get-WinEvent -FilterHashtable @{ LogName = 'Application'; Id = 1000; StartTime = $t0 } -ErrorAction SilentlyContinue |
        Where-Object { $_.Properties[0].Value -like 'alice_sdf*' } | Select-Object -First 1
    $fault = if ($ev) { "module=$($ev.Properties[3].Value) offset=$($ev.Properties[7].Value) exc=$($ev.Properties[6].Value)" } else { 'module=absent' }
    if ($res -match 'CTRL_CMP compared=(\d+) mismatched=(\d+)') {
        $o = if ([int]$Matches[1] -gt 0 -and [int]$Matches[2] -eq 0) { 'correct' } elseif ([int]$Matches[1] -eq 0) { 'zero-compared' } else { 'wrong' }
    } elseif ($res -match 'BYTES_OUT') {
        $o = 'ran'
    } elseif ($res -match 'DispatchDidNotFinish') {
        $o = 'inconclusive'
    } elseif ($res -match '^ERR') {
        $o = 'error'
    } elseif ($p.ExitCode -eq 0) {
        $o = 'no-result'
    } else {
        $o = "crash code=$code $fault $($phase -replace '^PHASE ', 'phase=' -replace ' ', '_')"
    }
    # a run that is not a crash keeps its output words (sha256 printed) for the comparison with lavapipe
    $osha = if (Test-Path $outf) { (Get-FileHash -Algorithm SHA256 $outf).Hash.ToLower().Substring(0, 16) } else { 'none' }
    Write-Host "RUN $Tag $I outcome=$o out_sha=$osha s=$([int]((Get-Date) - $t0).TotalSeconds) result=[$res]"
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

# 1. the positive control (same pipeline, layout and dispatch size, every binding declared), then the baseline
$ctrl = Last-Outcome (Invoke-Case 'control' @{ ALICE_SDF_DIAG_MARCH = 'control' })
$base = Last-Outcome (Invoke-Case 'base' @{})
$a = Get-Content (Join-Path (Join-Path 'dump' 'control') 'resources.txt') -ErrorAction SilentlyContinue
$b = Get-Content (Join-Path (Join-Path 'dump' 'base') 'resources.txt') -ErrorAction SilentlyContinue
$eq = ($a -and $b -and (($a -join "`n") -eq ($b -join "`n")))
Write-Host "RESOURCES_EQUAL $eq control_lines=$(@($a).Count) base_lines=$(@($b).Count)"
if ($ctrl -ne 'correct') { Write-Host "STOP control outcome=$ctrl (the harness has not shown a non-crash)"; exit 0 }
if ($base -notlike 'crash*') { Write-Host "STOP baseline outcome=$base (no crash to search)"; exit 0 }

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
        if ($o -eq 'flaky') { Write-Host "STOP flaky at $tag"; exit 0 }
        if ($o -eq 'inconclusive') { Write-Host "STOP inconclusive at $tag (kept apart, not read as a change)"; exit 0 }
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
if ($needed.Count -eq 0) { Write-Host 'END every listed function removed and still the same crash: the march body itself is needed (next stage: the cut switches)'; exit 0 }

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
exit 0
