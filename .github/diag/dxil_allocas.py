"""Diagnostics (wip branch only): the allocas of a DXIL disassembly (dxc -Fc), in the order they are declared.

Prints one line: the number of allocas, how many are scalar (not an array, vector or struct), their total size in
dwords (each alloca rounded up to whole dwords, as WARP's ParseAllocaDecl computes (getTypeAllocSize + 3) >> 2), and
for a target index (default 0x2004) the two readings of WARP's running counter: the alloca at that ordinal, and the
alloca whose dword offset is that index. A line that cannot be sized fails the run (exit 2), as does a file with no
alloca at all (exit 3).
"""

import re
import sys

PRIM = {"i1": 1, "i8": 1, "i16": 2, "half": 2, "i32": 4, "float": 4, "i64": 8, "double": 8}


def split_top(s):
    """Split a struct body at top-level commas."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[{<(":
            depth += 1
        elif ch in "]}>)":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def size_of(t, structs):
    t = t.strip()
    if t in PRIM:
        return PRIM[t]
    m = re.fullmatch(r"\[(\d+) x (.+)\]", t)
    if m:
        return int(m.group(1)) * size_of(m.group(2), structs)
    m = re.fullmatch(r"<(\d+) x (.+)>", t)
    if m:
        return int(m.group(1)) * size_of(m.group(2), structs)
    if t.startswith("{") and t.endswith("}"):
        return sum(size_of(x, structs) for x in split_top(t[1:-1]))
    if t.startswith("%") and t in structs:
        return size_of(structs[t], structs)
    raise ValueError(f"cannot size type {t!r}")


def main():
    path = sys.argv[1]
    target = int(sys.argv[2], 0) if len(sys.argv) > 2 else 0x2004
    text = open(path, encoding="utf-8", errors="replace").read()
    structs = dict(re.findall(r"^(%[\w.$]+) = type (\{.*\})\s*$", text, re.M))
    types = re.findall(r"=\s*alloca\s+(.+?),\s*align\s+\d+", text)
    if not types:
        print(f"ALLOCAS file={path} total=0")
        return 3
    sizes = []
    for t in types:
        try:
            sizes.append((t, (size_of(t, structs) + 3) // 4))
        except ValueError as e:
            print(f"ALLOCAS file={path} unsized={e}")
            return 2
    scalar = sum(1 for t, _ in sizes if t.strip() in PRIM)
    dwords = sum(d for _, d in sizes)
    at_ord = sizes[target] if target < len(sizes) else None
    off, at_dw = 0, None
    for t, d in sizes:
        if off == target:
            at_dw = (t, d)
            break
        if off > target:
            break
        off += d
    fmt = lambda x: "none" if x is None else f"{x[0].replace(' ', '')}:{x[1]}"
    print(
        f"ALLOCAS file={path} total={len(sizes)} scalar={scalar} dwords={dwords} target={target:#x} "
        f"ordinal_at_target={fmt(at_ord)} dword_offset_at_target={fmt(at_dw)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
