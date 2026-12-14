# Diagnostics (wip branch only): a removal search over the declarations of the march program behind the WARP
# first-dispatch crash (run 22: d3d10warp!IsSubroutineCall <- ShaderJIT::ParseDclsDXIL, at the same module + offset for
# the march and for the control, which runs none of the march's code). Every case is the march diagnostic test in
# its bytes case built with DXC, with the control's body; a unit takes one declaration source out of the never-run
# code (see $Units). A case's WGSL is dumped first and must pass naga (all flags), the crate's loop check and the dxc
# validator before it is dispatched. A case runs three times under the console debugger (cdb); three equal outcomes
# make its outcome, anything else is "flaky" and stops the search. A crash outcome is the faulting module + offset
# (cdb_fault.ps1); the exception code, top frames and phase marker are recorded beside it. A heap corruption
# (c0000374) names where it was detected, so the base then runs again under full page heap and the search runs there.
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [int]$Cap = 600,
    # for a dry run off Windows: a directory holding dxc (the SDK's is found otherwise)
    [string]$DxcDir = '',
    # for a dry run off Windows: the debugger to run each case under (the SDK's cdb is found otherwise)
    [string]$Cdb = '',
    [string]$Gflags = '',
    # localisation run: full page heap on for the test program from the start, the march and the control three times
    # each, no removal search; the fault is read at the access that leaves a page-heap block
    [switch]$Localise,
    # cause-chain run: the alloca counts of the march's DXIL as wgpu builds it with and without debug flags, the march
    # with WGPU_DEBUG=1 and =0 (CPU parity), and the minimal repro at three sizes; full page heap throughout
    [switch]$Chain
)
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'cdb_fault.ps1')
$TMarch = 'sheet_field::gpu::tests::diag_warp_first_march'
$T = $TMarch
$Entry = 'march_main'
$Work = (Get-Location).Path
$Managed = @('ALICE_SDF_DIAG_STUB', 'ALICE_SDF_DIAG_MARCH', 'WGPU_DX12_COMPILER', 'WGPU_VALIDATION',
    'WGPU_GPU_BASED_VALIDATION', 'ALICE_SDF_DIAG_DUMP_ONLY', 'ALICE_SDF_DIAG_DUMP_DIR', 'ALICE_SDF_DIAG_RESULT_FILE',
    'ALICE_SDF_DIAG_LV_PTR', 'ALICE_SDF_DIAG_DECL_OUT', 'ALICE_SDF_DIAG_LIST', 'ALICE_SDF_DIAG_CASE', 'WGPU_DEBUG',
    'ALICE_SDF_DIAG_REPRO_N', 'ALICE_SDF_DIAG_REPRO_VEC', 'ALICE_SDF_DIAG_REPRO_MUT')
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

# a case's variables; the key TEST names the test to run (the march diagnostic by default), ENTRY its entry point
function Set-CaseEnv([hashtable]$Vars) {
    foreach ($k in $Managed) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    if (-not $Vars.ContainsKey('WGPU_DX12_COMPILER')) { $env:WGPU_DX12_COMPILER = 'dxc' }
    if (-not $Vars.ContainsKey('ALICE_SDF_DIAG_CASE')) { $env:ALICE_SDF_DIAG_CASE = 'bytes' }
    $script:T = if ($Vars.ContainsKey('TEST')) { $Vars['TEST'] } else { $TMarch }
    $script:Entry = if ($Vars.ContainsKey('ENTRY')) { $Vars['ENTRY'] } else { 'march_main' }
    foreach ($k in $Vars.Keys) {
        if ($k -in @('TEST', 'ENTRY')) { continue }
        if ($Vars[$k] -ne '') { Set-Item "Env:$k" $Vars[$k] }
    }
}

$CdbCmds = Get-CdbCmds -Localise:($Localise -or $Chain)
function Start-Debugged([string]$Out, [string]$Err) {
    $a = @('-G', '-lines', '-y', "`"cache*$Sym;srv*https://msdl.microsoft.com/download/symbols`"", '-c', "`"$CdbCmds`"",
        "`"$Exe`"", $T, '--exact', '--nocapture')
    $p = Start-Process -FilePath $Cdb -ArgumentList ($a -join ' ') -NoNewWindow -PassThru `
        -RedirectStandardOutput $Out -RedirectStandardError $Err
    $null = $p.Handle
    return $p
}

# the fault reader (module + offset, code, top frames) is its own file so a check can run it on a real cdb log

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
    & (Join-Path $Dxc "dxc.exe") -nologo -T cs_6_0 -E $Entry -Fc (Join-Path $dir "dxil.asm") (Join-Path $dir "march_sm60.hlsl") *> (Join-Path $dir "dxc.txt")
    $vrc = $LASTEXITCODE
    if ($Chain) {
        # the DXIL as wgpu-hal 24 builds it (-E -T -HV 2018 -no-warnings -Ges), and with the debug flags it adds under
        # InstanceFlags::DEBUG (-Zi -Od); the allocas of each, and both readings of WARP's counter at 0x2004
        foreach ($m in @(@{ n = 'o3'; a = @() }, @{ n = 'od'; a = @('-Zi', '-Od') })) {
            $asmm = Join-Path $dir "dxil_$($m.n).asm"
            & (Join-Path $Dxc "dxc.exe") -nologo -E $Entry -T cs_6_0 -HV 2018 -no-warnings -Ges @($m.a) -Fc $asmm (Join-Path $dir "march_sm60.hlsl") *> (Join-Path $dir "dxc_$($m.n).txt")
            $mrc = $LASTEXITCODE
            $al = & python (Join-Path $PSScriptRoot 'dxil_allocas.py') $asmm 0x2004 2>&1
            Write-Host "ALLOCAS_CASE $Tag mode=$($m.n) dxc_rc=$mrc $al"
        }
    }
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
    # naga's own validation (all flags) runs in the dump on Windows; the dry run off Windows has no such line
    $naga = [bool](Select-String -Path (Join-Path "logs" "dump_$Tag.log") -Pattern '^STEP naga validate ok' -Quiet)
    $nalloc = ($asm | Where-Object { $_ -match '\balloca\b' }).Count
    # the alloca shapes, counted (the declaration units are judged by what they took out of this list)
    $shapes = ($asm | ForEach-Object { $m = [regex]::Match($_, '\balloca (\[[^\]]*\]|[^,]+)'); if ($m.Success) { $m.Groups[1].Value } } |
        Group-Object | Sort-Object Name | ForEach-Object { "$($_.Count)x$($_.Name -replace ' ', '')" }) -join ','
    $script:DumpOk = ($vrc -eq 0) -and ($loop -match 'loop check ok') -and ($naga -or -not $IsWindows)
    $script:DumpAllocas = $nalloc
    Write-Host "DUMP $Tag sha=$sha dxc_validate_rc=$vrc naga=$naga valid=$($script:DumpOk) resource_lines=$($res.Count) allocas=$nalloc shapes=[$shapes] $loop"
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
    } elseif ($res -match '(CPU_CMP|REPRO_CMP) .*compared=(\d+) hits=(\d+) mismatched=(\d+)') {
        # a comparison with the CPU: equal on every compared output, at least one compared and one hit
        $o = if ([int]$Matches[2] -gt 0 -and [int]$Matches[3] -gt 0 -and [int]$Matches[4] -eq 0) { 'parity-ok' } else { 'parity-bad' }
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

function Invoke-Case([string]$Tag, [hashtable]$Vars, [int]$Runs = 3, [switch]$AllowInvalid) {
    $script:DumpOk = $false
    $sha = Invoke-Dump $Tag $Vars
    # every variant is parsed (naga), loop-checked and validated by dxc before it reaches the device; one that is not
    # valid is not dispatched (the control's mutant is the one case run anyway: its refusal is what it tests)
    if (-not $script:DumpOk -and -not $AllowInvalid) { Write-Host "CASE $Tag sha=$sha outcome=invalid"; return 'invalid' }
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
function End-Search([int]$Rc) { if ($PageHeap) { Set-PageHeap $false }; exit $Rc }

# run 24: localisation under full page heap (no removal search). The march (base) and the control run three times
# each with page heap on from the first case; both must fault at the same site three times, else the run stops there.
# Per run: the signature, the access (read / write, address), the page-heap block the address or a register is in and
# that block's allocation stack, and the disassembly at the faulting instruction.
function Show-Local([string]$Tag, [int]$I) {
    $f = Join-Path 'logs' "d_${Tag}_$I.out"
    $r = Read-Local @(Get-Content $f -ErrorAction SilentlyContinue)
    if ($r.event) { Write-Host "EVENT $Tag $I $($r.event)" }
    foreach ($x in $r.exr) { Write-Host "EXR $Tag $I $x" }
    foreach ($x in $r.regs) { Write-Host "REGS $Tag $I $x" }
    foreach ($x in $r.disasm) { Write-Host "DISASM $Tag $I $x" }
    foreach ($x in $r.heap) { Write-Host "HEAPINFO $Tag $I $x" }
    foreach ($x in $r.ver) { Write-Host "WARPVER $Tag $I $x" }
    # heap_sections: how many of the registers' heap commands cdb ran (0 = the leg did not run)
    Write-Host "LOCALRUN $Tag $I heap_sections=$($r.heap_sections) of=$($CdbRegs.Count) heap_blocks=$($r.heap_blocks)"
}
# run 25: the cause chain. Full page heap on before the first case. The march's DXIL is counted as wgpu builds it with
# and without the debug flags (in each dump). Arms on the march, same build and same shader, the CPU-parity case:
# WGPU_DEBUG=1 (-Zi -Od) and WGPU_DEBUG=0 (VALIDATION kept), three runs each. Then the minimal repro (one entry point,
# a chain of N locals) with WGPU_DEBUG=1 at three sizes: u32 above and below the table, and vec4<u32> with fewer
# allocas than the table but more dwords (which of the two the counter counts). Each break is read as in run 24.
if ($Chain) {
    Set-PageHeap $true
    & $Gflags /p 2>&1 | ForEach-Object { "GFLAGS_STATE $_" }
    $RT = 'sheet_field::gpu::tests::diag_warp_alloca_repro'
    $cases = @(
        @{ tag = 'march_debug'; vars = @{ ALICE_SDF_DIAG_CASE = 'cpu'; WGPU_DEBUG = '1' } },
        @{ tag = 'march_nodebug'; vars = @{ ALICE_SDF_DIAG_CASE = 'cpu'; WGPU_DEBUG = '0' } },
        @{ tag = 'repro_u32_9000'; vars = @{ TEST = $RT; ENTRY = 'main'; WGPU_DEBUG = '1'; ALICE_SDF_DIAG_REPRO_N = '9000' } },
        @{ tag = 'repro_u32_1000'; vars = @{ TEST = $RT; ENTRY = 'main'; WGPU_DEBUG = '1'; ALICE_SDF_DIAG_REPRO_N = '1000' } },
        # the comparison's mutant: every output + 1, so the CPU comparison must count mismatches
        @{ tag = 'repro_u32_1000_mut'; vars = @{ TEST = $RT; ENTRY = 'main'; WGPU_DEBUG = '1'; ALICE_SDF_DIAG_REPRO_N = '1000'; ALICE_SDF_DIAG_REPRO_MUT = '1' } },
        @{ tag = 'repro_vec4_2500'; vars = @{ TEST = $RT; ENTRY = 'main'; WGPU_DEBUG = '1'; ALICE_SDF_DIAG_REPRO_N = '2500'; ALICE_SDF_DIAG_REPRO_VEC = '4' } }
    )
    foreach ($c in $cases) {
        $o = Last-Outcome (Invoke-Case $c.tag $c.vars)
        for ($i = 1; $i -le 3; $i++) { Show-Local $c.tag $i }
        Write-Host "ARM $($c.tag) outcome=$o"
    }
    End-Search 0
}

if ($Localise) {
    Set-PageHeap $true
    & $Gflags /p 2>&1 | ForEach-Object { "GFLAGS_STATE $_" }
    $sites = @{}
    foreach ($c in @(@{ tag = 'base'; vars = @{} }, @{ tag = 'control'; vars = @{ ALICE_SDF_DIAG_MARCH = 'control' } })) {
        $o = Last-Outcome (Invoke-Case $c.tag $c.vars)
        for ($i = 1; $i -le 3; $i++) { Show-Local $c.tag $i }
        $tops = @(1..3 | ForEach-Object {
                $L = @(Get-Content (Join-Path 'logs' "d_$($c.tag)_$_.out") -ErrorAction SilentlyContinue)
                $ft = Read-Fault $L
                if ($ft) { "$($ft.sig) [$($ft.top)]" } else { 'none' } } | Sort-Object -Unique)
        $sites[$c.tag] = $tops
        Write-Host "SITE $($c.tag) outcome=$o distinct=$($tops.Count) site=$($tops -join ' / ')"
    }
    $same = ($sites['base'].Count -eq 1) -and ($sites['control'].Count -eq 1) -and ($sites['base'][0] -eq $sites['control'][0]) -and ($sites['base'][0] -ne 'none')
    Write-Host "LOCAL same=$same base=[$($sites['base'] -join ' / ')] control=[$($sites['control'] -join ' / ')]"
    if (-not $same) { Write-Host 'STOP base and control do not fault at one page-heap site three times each' }
    End-Search 0
}

# run 23: a removal search over the march's declarations, with the control as the base. The control runs none of
# the march's code yet crashed at the same module + offset as the march (run 22), so what is searched is which
# declarations ParseDclsDXIL needs to see. Each unit takes one declaration source out of the never-run code:
$Units = [ordered]@{
    # class arrays: the live lists (into the storage scratch), the level-record copies (through a pointer, one per
    # function), two 8-element local arrays (to module scope)
    'list' = @{ cls = 'arrays'; env = 'ALICE_SDF_DIAG_LIST'; val = 'scratch' }
    'lv_exact' = @{ cls = 'arrays'; env = 'ALICE_SDF_DIAG_LV_PTR'; val = 'exact_s_here' }
    'lv_sample' = @{ cls = 'arrays'; env = 'ALICE_SDF_DIAG_LV_PTR'; val = 'sample_sheet' }
    'lv_scell' = @{ cls = 'arrays'; env = 'ALICE_SDF_DIAG_LV_PTR'; val = 's_cell' }
    'arr_vals' = @{ cls = 'arrays'; env = 'ALICE_SDF_DIAG_DECL_OUT'; val = 'arr_vals' }
    'arr_cc' = @{ cls = 'arrays'; env = 'ALICE_SDF_DIAG_DECL_OUT'; val = 'arr_cc' }
    # class functions: each function body stubbed (its calls stay)
    'fn_kink' = @{ cls = 'functions'; env = 'ALICE_SDF_DIAG_STUB'; val = 'kink_exact' }
    'fn_walk' = @{ cls = 'functions'; env = 'ALICE_SDF_DIAG_STUB'; val = 'walk_first_root' }
    'fn_cross' = @{ cls = 'functions'; env = 'ALICE_SDF_DIAG_STUB'; val = 'crossing_inside' }
    'fn_kclose' = @{ cls = 'functions'; env = 'ALICE_SDF_DIAG_STUB'; val = 'k_closest' }
    'fn_sample' = @{ cls = 'functions'; env = 'ALICE_SDF_DIAG_STUB'; val = 'sample_sheet' }
    # class tail: march_main's code after the control's return deleted (every declaration the march brings)
    'tail' = @{ cls = 'tail'; env = 'ALICE_SDF_DIAG_DECL_OUT'; val = 'tail' }
}
$Order = @($Units.Keys)
function Get-Vars([string[]]$Removed) {
    $v = @{ ALICE_SDF_DIAG_MARCH = 'control' }
    foreach ($u in ($Order | Where-Object { $Removed -contains $_ })) {
        $e = $Units[$u].env; $x = $Units[$u].val
        if ($e -eq 'ALICE_SDF_DIAG_LIST') { $v[$e] = $x } elseif ($v.ContainsKey($e)) { $v[$e] = "$($v[$e]),$x" } else { $v[$e] = $x }
    }
    return $v
}
function Get-Tag([string[]]$Removed) {
    $r = @($Order | Where-Object { $Removed -contains $_ })
    if ($r.Count -eq 0) { return 'control' } else { return 'ctl-' + ($r -join '+') }
}
$Seen = @{}
function Test-Removed([string[]]$Removed) {
    $tag = Get-Tag $Removed
    if ($Seen.ContainsKey($tag)) { return $Seen[$tag] }
    $o = Last-Outcome (Invoke-Case $tag (Get-Vars $Removed))
    $Seen[$tag] = $o
    if ($o -eq 'flaky') { Write-Host "STOP flaky at $tag"; End-Search 0 }
    if ($o -eq 'inconclusive') { Write-Host "STOP inconclusive at $tag (kept apart, not read as a change)"; End-Search 0 }
    return $o
}

# 1. the control's mutant (one local declared twice: naga refuses it, so the control's check must come out red),
# then the control itself, which is the search's base: it must crash, and its signature is what every step compares
$cmut = Last-Outcome (Invoke-Case 'control_mutant' @{ ALICE_SDF_DIAG_MARCH = 'control_broken' } 1 -AllowInvalid)
if ($cmut -ne 'zero-compared') { Write-Host "STOP control mutant outcome=$cmut (must be zero-compared: the control's check has no teeth)"; exit 1 }
$base = Test-Removed @()
Write-Host "CODES control=[$(($script:Codes | Sort-Object -Unique) -join ',')]"
if (($script:Codes -contains 'c0000374') -or ($script:Codes -contains '80000003')) {
    Set-PageHeap $true
    $Seen.Remove('control')
    $base = Test-Removed @()
    Write-Host "SEARCH under page heap, base outcome=$base"
}
if ($base -notlike 'crash fault=*') { Write-Host "STOP base (control) outcome=$base (no crash to search)"; End-Search 0 }
Write-Host "BASE signature=[$base]"

# 2. the validity legs on the base: the debug test build already runs with the D3D12 debug layer (run 22: the layer is
# on the crashing stack, no error, one write-combine warning); this case adds GPU-based validation, one run (naga and
# dxc run in every dump above)
$vv = Get-Vars @(); $vv['WGPU_VALIDATION'] = '1'; $vv['WGPU_GPU_BASED_VALIDATION'] = '1'
$null = Invoke-Case 'control_layer' $vv 1
$ll = @(Get-Content (Join-Path 'logs' 'd_control_layer_1.out') -ErrorAction SilentlyContinue) + @(Get-Content (Join-Path 'logs' 'd_control_layer_1.log') -ErrorAction SilentlyContinue)
# the layer leg says nothing unless the layer was loaded: the debugger's module list at the break names it
$sdk = [bool]($ll | Where-Object { $_ -match '\bd3d12SDKLayers\b' })
Write-Host "LAYER sdklayers_loaded=$sdk errors=$(@($ll | Where-Object { $_ -match 'D3D12 ERROR' }).Count) corruption=$(@($ll | Where-Object { $_ -match 'D3D12 CORRUPTION' }).Count) gbv=$(@($ll | Where-Object { $_ -match 'GPU-BASED VALIDATION' }).Count) warnings=$(@($ll | Where-Object { $_ -match 'D3D12 WARNING' }).Count)"

# 3. coarse to fine: each class out whole (arrays, then functions, then the tail), kept when the signature stays
$removed = @()
foreach ($cls in @('arrays', 'functions', 'tail')) {
    $cand = @($removed + @($Order | Where-Object { $Units[$_].cls -eq $cls -and $removed -notcontains $_ }))
    $o = Test-Removed $cand
    if ($o -eq $base) { $removed = $cand; Write-Host "STEP coarse class $cls out: kept (same signature)" }
    else { Write-Host "STEP coarse class $cls out: needed (outcome $o)" }
}
# then halving (ddmin over the units still in), down to single units, until a full single pass removes nothing
$present = @($Order | Where-Object { $removed -notcontains $_ })
$n = 2
while ($present.Count -ge 2) {
    $size = [math]::Ceiling($present.Count / $n)
    $reduced = $false
    for ($c = 0; $c -lt $present.Count; $c += $size) {
        $chunk = @($present[$c..([math]::Min($c + $size, $present.Count) - 1)])
        $o = Test-Removed @($removed + $chunk)
        if ($o -eq $base) {
            $removed = @($removed + $chunk); $present = @($present | Where-Object { $chunk -notcontains $_ })
            Write-Host "STEP halving n=$n out [$($chunk -join ',')]: kept"
            $n = [math]::Max($n - 1, 2); $reduced = $true; break
        } else { Write-Host "STEP halving n=$n out [$($chunk -join ',')]: needed (outcome $o)" }
    }
    if (-not $reduced) { if ($n -ge $present.Count) { break }; $n = [math]::Min($n * 2, $present.Count) }
}
for ($pass = 1; $pass -le $Order.Count + 1; $pass++) {
    $changed = $false
    foreach ($u in @($present)) {
        $o = Test-Removed @($removed + $u)
        if ($o -eq $base) { $removed = @($removed + $u); $present = @($present | Where-Object { $_ -ne $u }); $changed = $true; Write-Host "STEP single pass=$pass out $u kept" }
    }
    if (-not $changed) { Write-Host "MINIMAL pass=$pass removed nothing (1-minimal over the units)"; break }
}

# 4. the end set: the smallest still-crashing set (the units still in), and for each unit its partner with that unit
# also out (a different outcome); the DXIL declarations (resource table, allocas) and the WGSL diffed per pair
$crashTag = Get-Tag $removed
Write-Host "END present=[$($present -join ',')] removed=[$($removed -join ',')] order=[$($Order -join ',')] crash_case=$crashTag allocas=$(@(Get-Content (Join-Path (Join-Path 'dump' $crashTag) 'decls.txt') -ErrorAction SilentlyContinue | Where-Object { $_ -match '\balloca\b' }).Count)"
if ($present.Count -eq 0) { Write-Host 'END every unit out and still the same signature: the trigger is outside the listed declarations (resources or the control itself)'; End-Search 0 }
foreach ($u in $present) {
    $pt = Get-Tag @($removed + $u)
    Write-Host "PAIR needed=$u crash=$crashTag partner=$pt partner_outcome=$($Seen[$pt])"
    $cd = Join-Path (Join-Path 'dump' $crashTag) 'decls.txt'; $pd = Join-Path (Join-Path 'dump' $pt) 'decls.txt'
    $cw = Join-Path (Join-Path 'dump' $crashTag) 'march.wgsl'; $pw = Join-Path (Join-Path 'dump' $pt) 'march.wgsl'
    if ((Test-Path $cd) -and (Test-Path $pd)) {
        git diff --no-index $cd $pd | Set-Content (Join-Path 'dump' "decls_$u.diff")
        git diff --no-index $cw $pw | Set-Content (Join-Path 'dump' "wgsl_$u.diff")
        git diff --no-index --stat $cw $pw | ForEach-Object { "WGSL_DIFF $u $_" }
        $dl = @(Get-Content (Join-Path 'dump' "decls_$u.diff") | Where-Object { $_ -match '^[-+][^-+]' })
        Write-Host "DECLS_DIFF $u lines=$($dl.Count)"
        $dl | Select-Object -First 40 | ForEach-Object { "DECLS_LINE $u $_" }
    } else { Write-Host "DIFF $u missing dump" }
}
End-Search 0
