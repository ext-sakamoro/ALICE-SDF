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
