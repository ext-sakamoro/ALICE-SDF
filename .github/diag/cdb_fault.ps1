# Diagnostics (wip branch only): the fault in a cdb log written by warp_search.ps1's command string
# (`.lastevent; .ecxr; ? @$ip; kb 12; lm` between echo markers). Returns $null when the debugger did not break on an
# exception (the process exited); otherwise the exception code, the faulting module + offset (the instruction
# pointer against the module list) and the call sites of the top five frames.
# kb prints "RetAddr : Args to Child : Call Site" per frame, with no frame number, so the call site is the text
# after the last " : " of a frame line (run 22: a parser that expected numbered frames printed none).
function Read-Fault([string[]]$Lines) {
    if (-not ($Lines | Where-Object { $_ -match '^CDB_BREAK' })) { return $null }
    $code = 'none'
    foreach ($ln in $Lines) { $m = [regex]::Match($ln, 'Last event: .*code ([0-9a-fA-F]{8})'); if ($m.Success) { $code = $m.Groups[1].Value.ToLower(); break } }
    # no exception (the process exited, or the debugger never broke): not a crash
    if ($code -eq 'none') { return $null }
    $ip = $null
    foreach ($ln in $Lines) { $m = [regex]::Match($ln, '^Evaluate expression: .* = ([0-9a-fA-F`]+)\s*$'); if ($m.Success) { $ip = [Convert]::ToUInt64(($m.Groups[1].Value -replace '`', ''), 16); break } }
    $mod = 'unknown'; $off = 'none'; $sec = ''; $top = @()
    foreach ($ln in $Lines) {
        if ($ln -match '^CDB_') { $sec = $ln.Trim(); continue }
        if ($sec -eq 'CDB_MODULES' -and $null -ne $ip) {
            $m = [regex]::Match($ln, '^([0-9a-fA-F`]+)\s+([0-9a-fA-F`]+)\s+(\S+)')
            if ($m.Success) {
                $lo = [Convert]::ToUInt64(($m.Groups[1].Value -replace '`', ''), 16)
                $hi = [Convert]::ToUInt64(($m.Groups[2].Value -replace '`', ''), 16)
                if ($ip -ge $lo -and $ip -lt $hi) { $mod = $m.Groups[3].Value; $off = '0x{0:x}' -f ($ip - $lo) }
            }
        }
        if ($sec -eq 'CDB_STACK' -and $top.Count -lt 5) {
            $m = [regex]::Match($ln, '^[0-9a-fA-F`]{8,}\s+:.*\s:\s+(\S+)')
            if ($m.Success) { $top += $m.Groups[1].Value }
        }
    }
    return @{ sig = "$mod+$off"; code = $code; top = ($top -join '|') }
}

# The debugger's command string, built in one place so a check can read what cdb will be given. Without -Localise:
# break on a second-chance access violation (or a heap failure). With -Localise: break at the first access violation
# (first chance; under full page heap that is the access leaving a block) and read the exception record, registers,
# the code around the instruction, the page-heap block each register points into, and WARP's version.
$CdbRegs = @('rax', 'rbx', 'rcx', 'rdx', 'rsi', 'rdi', 'rbp', 'r8', 'r9', 'r10', 'r11', 'r12', 'r13', 'r14', 'r15')
function Get-CdbCmds([switch]$Localise) {
    if (-not $Localise) {
        return 'sxd av; g; .echo CDB_BREAK; .lastevent; .ecxr; .echo CDB_IP; ? @$ip; .echo CDB_STACK; kb 12; .echo CDB_MODULES; lm; .echo CDB_END; q'
    }
    $heap = ($CdbRegs | ForEach-Object { ".echo CDB_HEAP_$_; !heap -p -a @$_" }) -join '; '
    return 'sxe av; g; .echo CDB_BREAK; .lastevent; .ecxr; .echo CDB_IP; ? @$ip; ' +
        '.echo CDB_STACK; kb 20; .echo CDB_EXR; .exr -1; .echo CDB_REGS; r; .echo CDB_DISASM; ub @$ip L8; u @$ip L4; ' +
        "$heap; .echo CDB_VER; lmvm d3d10warp; .echo CDB_MODULES; lm; .echo CDB_END; q"
}

# The localisation sections of a cdb log: the event line, exception record, registers, disassembly, the heap section
# of each register (how many ran, and how many found a block) and WARP's version.
function Read-Local([string[]]$Lines) {
    $r = @{ event = ''; exr = @(); regs = @(); disasm = @(); heap = @(); ver = @(); heap_sections = 0; heap_blocks = 0 }
    $sec = ''
    foreach ($ln in $Lines) {
        if ($ln -match '^CDB_') {
            $sec = $ln.Trim()
            if ($sec -like 'CDB_HEAP_*') { $r.heap_sections++ }
            continue
        }
        if ($sec -eq 'CDB_BREAK' -and $ln -match '^Last event:') { $r.event = $ln.Trim() }
        if ($sec -eq 'CDB_EXR' -and $ln -match 'ExceptionCode|Attempt to|Parameter\[') { $r.exr += $ln.Trim() }
        if ($sec -eq 'CDB_DISASM' -and $ln.Trim()) { $r.disasm += $ln.Trim() }
        if ($sec -eq 'CDB_REGS' -and $ln -match '^\s*r[a-z0-9]+=') { $r.regs += $ln.Trim() }
        if ($sec -like 'CDB_HEAP_*' -and $ln.Trim()) {
            if ($ln -match 'bytes inside of|found in') { $r.heap_blocks++ }
            $r.heap += "$($sec.Substring(9)) $($ln.Trim())"
        }
        if ($sec -eq 'CDB_VER' -and $ln -match 'File version|Image name|Timestamp') { $r.ver += $ln.Trim() }
    }
    return $r
}
