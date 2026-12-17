#!/usr/bin/env python3
"""aspl_count.py <mode> <semantics id hex> <file.aspl>...: an independent reader of the plane-record sidecar (ASPL).

Written from the format text (the module doc of src/sheet_field/plane_file.rs), not from the Rust reader, so that a
comparison with the crate checks both. The text names three things it does not define, and those come from
src/sheet_field/plane_cell.rs: D_MAX = 6, MAX_RIMS = 3, and which octahedral codes are canonical (a code on the map's
edge, 0 or 4095 in one coordinate, only with the other at 2048 or above). It decodes no plane: every check is on the
bytes. Standard library only.
Run by tests/test_sheet_field_plane_file_second_reader.rs.

Modes:
  count     one line of counts per file
  records   every sheet, cell, split and leaf of one file, in file order (the codes as stored)
  verdicts  one character per damaged copy of one file, 1 = read, 0 = refused: every single-bit flip (byte order, low
            bit first), then every truncation (0 to len - 1 bytes)

The whole file is refused (never a cell) on any of:
  (a) a split node at depth D_MAX = 6 (its leaves would be deeper)
  (b) a leaf's surface plane count outside 1-3 (the rim count is 2 bits, 0-3 = MAX_RIMS)
  (c) a pairing byte at or past the leaf's surface count, or pairing bytes decreasing
  (d) a cell's tree not ending exactly where the next cell starts (the last one at the stream's end)
  (e) a split node with child mask 0
  (f) a reserved bit set: leaf header bits 4-7, the split node's 7 low bits
  (g) a combine byte that is not a valid code for the leaf's surface count, or with bits 5-7 set
  (h) a rim-combine byte not valid for the number of rim planes paired with its surface plane
  (i) bricks not strictly ascending within a level
  (j) an empty brick mask, or a brick's `first` other than the running cell count of the sheet
  (k) summed mask bits other than `cells`, offset[0] != 0, offsets not strictly increasing, or the last offset not
      below the stream bytes; a sheet with 0 cells must have 0 stream bytes
  (l) bytes after the last sheet
  (m) a stored octahedral code that is not canonical
and on a short read, a magic other than b"ASPL", a version other than 1, or another semantics identifier.

A refused file prints `ASPL REFUSED <file>: <check> <why>` and exits 1 (except in `verdicts`)."""
import struct
import sys

MAGIC, VERSION, D_MAX, MAX_RIMS = b'ASPL', 1, 6, 3
ARITY = {0: 1, 1: 2, 2: 2, 3: 3, 4: 3, 5: 3, 6: 3}


class Refused(Exception):
    pass


def refuse(why):
    raise Refused(why)


class Reader:
    def __init__(self, b, start=0, end=None):
        self.b, self.o, self.end = b, start, len(b) if end is None else end

    def take(self, n, what):
        if self.o + n > self.end:
            refuse(f'short read: {what} needs {n} bytes at {self.o}, {self.end - self.o} left')
        v = self.b[self.o:self.o + n]
        self.o += n
        return v

    def u8(self, what):
        return self.take(1, what)[0]

    def u32(self, what):
        return struct.unpack('<I', self.take(4, what))[0]


def combine_ok(code, n):
    """A 5-bit combine code valid over n planes: kind <= 6 with arity n, `a` 0 for kinds 0-4, `a` <= 2 for kinds 5-6."""
    kind, a = code & 7, (code >> 3) & 3
    if kind > 6 or ARITY[kind] != n:
        return False
    return a == 0 if kind <= 4 else a <= 2


def combine_name(code):
    """The combine's kind, and for kinds 5-6 `:abc` with (b, c) the other two indices ascending."""
    kind, a = code & 7, code >> 3 & 3
    if kind < 5:
        return str(kind)
    b, c = (i for i in range(3) if i != a)
    return f'{kind}:{a}{b}{c}'


def leaf(r, depth, st):
    at = r.o
    h = r.u8('leaf header')
    if h & 0xF0:
        refuse(f'(f) leaf header {h:#04x} has a reserved bit set')
    ns, nr = h & 3, (h >> 2) & 3
    planes = []
    if not 1 <= ns <= 3:
        refuse(f'(b) leaf with {ns} surface planes')
    if nr > MAX_RIMS:
        refuse(f'(b) leaf with {nr} rim planes')
    for i in range(ns + nr):
        p = r.take(5, 'plane')
        v = p[0] | p[1] << 8 | p[2] << 16
        qx, qy = v & 0xFFF, v >> 12
        if (qx in (0, 4095) and qy < 2048) or (qy in (0, 4095) and qx < 2048):
            refuse(f'(m) plane {i} code ({qx}, {qy}) is not canonical')
        planes.append([qx, qy, p[3] | p[4] << 8])
    c = r.u8('combine byte')
    if c & 0xE0 or not combine_ok(c, ns):
        refuse(f'(g) combine byte {c:#04x} on {ns} surface planes')
    rim = [r.u8('rim-combine byte') for _ in range(ns)]
    pairing = [r.u8('pairing byte') for _ in range(nr)]
    for j, p in enumerate(pairing):
        if p >= ns:
            refuse(f'(c) pairing byte {p} with {ns} surface planes')
        if j and p < pairing[j - 1]:
            refuse(f'(c) pairing bytes out of order {pairing}')
    for i, rc in enumerate(rim):
        k, side = pairing.count(i), rc & 3
        if side in (0, 1):
            if k or rc >> 2:
                refuse(f'(h) rim-combine {rc:#04x} side {side} with {k} paired rim planes')
        elif side == 2:
            if rc & 0x80 or not k or not combine_ok((rc >> 2) & 0x1F, k):
                refuse(f'(h) rim-combine {rc:#04x} with {k} paired rim planes')
        else:
            refuse(f'(h) rim-combine {rc:#04x} side 3')
    sides = ','.join(('I', 'O', 'P' + combine_name(rc >> 2))[rc & 3] for rc in rim)
    st['records'].append(f'L {depth} {planes[:ns]} {planes[ns:]} {combine_name(c)} {sides} {pairing}')
    st['leaves'] += 1
    kind = f's{ns}r{nr}'
    st['leaf_n'][kind] = st['leaf_n'].get(kind, 0) + 1
    st['leaf_B'][kind] = st['leaf_B'].get(kind, 0) + r.o - at
    hist = st['depth_hist']
    hist.extend([0] * (depth + 1 - len(hist)))  # a mutant without check (a) can go deeper
    hist[depth] += 1
    st['surface_planes'] += ns
    st['rim_planes'] += nr


def node(r, depth, st):
    b = r.b[r.o] if r.o < r.end else None
    if b is None:
        refuse(f'short read: node at {r.o}')
    if not b & 0x80:
        return leaf(r, depth, st)
    at = r.o
    r.u8('split node')
    if b != 0x80:
        refuse(f'(f) split node byte {b:#04x} has a reserved bit set')
    if depth >= D_MAX:
        refuse(f'(a) split node at depth {depth} (leaves would be deeper than D_MAX {D_MAX})')
    mask = r.u8('child mask')
    if mask == 0:
        refuse('(e) split node with child mask 0')
    st['records'].append(f'S {depth} {[k for k in range(8) if mask >> k & 1]}')
    st['splits'] += 1
    st['split_B'] += r.o - at  # the bytes this node took, measured, not priced
    for k in range(8):
        if mask >> k & 1:
            node(r, depth + 1, st)


def parse(b, ids):
    """The counts of the ASPL file `b`, or Refused with the check that refused it."""
    st = dict(sheets=0, levels=0, bricks=0, cells=0, splits=0, leaves=0, depth_hist=[0] * (D_MAX + 1),
              surface_planes=0, rim_planes=0, split_B=0, leaf_n={}, leaf_B={}, records=[], stream_B=0, index_B=0, file_B=len(b))
    r = Reader(b)
    if r.take(4, 'magic') != MAGIC:
        refuse('magic is not ASPL')
    ver = r.u32('version')
    if ver != VERSION:
        refuse(f'version {ver}, this parser reads {VERSION}')
    sid = r.take(32, 'semantics identifier').hex()
    if sid not in ids:
        refuse(f'semantics identifier {sid} is not one of the {len(ids)} given')
    st['semantics_id'] = sid
    sheets = r.u32('sheets')
    st['sheets'] = sheets
    for s in range(sheets):
        i0 = r.o
        digest = r.take(32, 'level-index digest').hex()
        levels = r.u32('levels')
        st['levels'] += levels
        running, places = 0, []
        for lv in range(levels):
            nb = r.u32('bricks')
            prev = None
            for _ in range(nb):
                brick = r.u32('brick')
                mask = struct.unpack('<16I', r.take(64, 'cell mask'))
                first = r.u32('first')
                if prev is not None and brick <= prev:
                    refuse(f'(i) sheet {s} level {lv}: brick {brick} after {prev}')
                pc = sum(bin(w).count('1') for w in mask)
                if pc == 0:
                    refuse(f'(j) sheet {s} level {lv} brick {brick}: empty mask')
                if first != running:
                    refuse(f'(j) sheet {s} level {lv} brick {brick}: first {first}, {running} cells before it')
                places += [(lv, brick, 32 * w + k) for w in range(16) for k in range(32) if mask[w] >> k & 1]
                running += pc
                prev = brick
            st['bricks'] += nb
        cells = r.u32('cells')
        if cells != running:
            refuse(f'(k) sheet {s}: cells {cells}, masks hold {running}')
        offs = [r.u32('offset') for _ in range(cells)]
        nstream = r.u32('stream bytes')
        st['index_B'] += r.o - i0
        if cells == 0 and nstream:
            refuse(f'(k) sheet {s}: 0 cells but {nstream} stream bytes')
        if cells and offs[0] != 0:
            refuse(f'(k) sheet {s}: offset[0] = {offs[0]}')
        for i in range(1, cells):
            if offs[i] <= offs[i - 1]:
                refuse(f'(k) sheet {s}: offset[{i}] = {offs[i]} after {offs[i - 1]}')
        if cells and offs[-1] >= nstream:
            refuse(f'(k) sheet {s}: last offset {offs[-1]} not below the stream bytes {nstream}')
        st['records'].append(f'SHEET {levels} {digest}')
        base = r.o
        r.take(nstream, 'node stream')
        for i in range(cells):
            end = base + (offs[i + 1] if i + 1 < cells else nstream)
            st['records'].append('C {} {} {}'.format(*places[i]))
            cr = Reader(b, base + offs[i], end)
            node(cr, 0, st)
            if cr.o != end:
                refuse(f'(d) sheet {s} cell {i}: tree ends at {cr.o - base}, next cell at {end - base}')
        st['cells'] += cells
        st['stream_B'] += nstream
    if r.o != len(b):
        refuse(f'(l) {len(b) - r.o} bytes after the last sheet')
    return st


def line(path, st):
    h = ','.join(map(str, st['depth_hist']))
    return (f"ASPL {path} sheets {st['sheets']} levels {st['levels']} bricks {st['bricks']} cells {st['cells']} "
            f"splits {st['splits']} leaves {st['leaves']} depth_hist [{h}] surface_planes {st['surface_planes']} "
            f"rim_planes {st['rim_planes']} stream_B {st['stream_B']} index_B {st['index_B']} file_B {st['file_B']} "
            f"split_B {st['split_B']} leaves_by_kind " + (','.join(f"{k}:{st['leaf_n'][k]}:{st['leaf_B'][k]}B"
                                                                   for k in sorted(st['leaf_n'])) or '-'))


def verdicts(b, ids):
    def read(x):
        try:
            parse(x, ids)
            return '1'
        except Refused:
            return '0'

    out, x = [], bytearray(b)
    for i in range(len(b)):
        for k in range(8):
            x[i] ^= 1 << k
            out.append(read(bytes(x)))
            x[i] ^= 1 << k
    return ''.join(out + [read(b[:n]) for n in range(len(b))])


def main(argv):
    if len(argv) < 4 or argv[1] not in ('count', 'records', 'verdicts'):
        print(__doc__)
        return 2
    mode, ids = argv[1], {argv[2].strip().lower()}
    for path in argv[3:]:
        with open(path, 'rb') as f:
            b = f.read()
        if mode == 'verdicts':
            print(verdicts(b, ids))
            continue
        try:
            st = parse(b, ids)
        except Refused as e:
            print(f'ASPL REFUSED {path}: {e}')
            return 1
        print(line(path, st) if mode == 'count' else '\n'.join(st['records']))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
