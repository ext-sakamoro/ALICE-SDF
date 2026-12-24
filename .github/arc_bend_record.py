"""Temporary, not for main: writes what the new corpus scene moves, each file from its own generator.

It stops when anything that was there before moves: an earlier golden row, bound, bytecode or binary body.
Every comparison prints how many it compared, and 0 is an error.
"""
import hashlib
import os
import pathlib
import re
import subprocess
import sys

NEW = "arc_bend"
OLD = "443238e4a561285522719dad6a7cec11e988f39406108593c375cd5762cb133d"
FIX = pathlib.Path("tests/fixtures")
GOLDEN, SEM = pathlib.Path("tests/test_det_golden.rs"), pathlib.Path("src/semantics.rs")


def run(*cmd, ok=True, **env):
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if ok and p.returncode:
        print(p.stdout[-6000:])
        sys.exit(f"exit {p.returncode}: {' '.join(cmd)}")
    return p.stdout


def same(what, before, after, added=1):
    """`before` is `after` without the new scene, name by name"""
    kept = {n: v for n, v in after.items() if n != NEW}
    moved = [n for n in before if kept.get(n) != before[n]]
    print(f"RECORD {what}: {len(before)} compared, {len(moved)} moved, {len(after) - len(kept)} added", flush=True)
    if not before or moved or len(kept) != len(before) or len(after) - len(kept) != added:
        sys.exit(f"{what}: {moved[:5]} moved, {sorted(set(kept) - set(before))[:5]} not expected")


def edit(path, old, new, times=1):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != times:
        sys.exit(f"{path}: {old[:60]!r} is there {text.count(old)} times, not {times}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def git(path):
    return subprocess.run(["git", "show", f"HEAD:{path}"], stdout=subprocess.PIPE, check=True).stdout


def sha(b):
    return hashlib.sha256(b).digest()


# the golden row
def table():
    text = GOLDEN.read_text(encoding="utf-8")
    start = text.index("const GOLDEN: &[(&str, &str)] = &[")
    return re.findall(r'"([^"]*)",\s*"([0-9a-f]{64})"', text[start : text.index("];", start)])


printed = re.findall(r'\("([^"]+)", "([0-9a-f]{64})"\),', run("cargo", "test", "--locked", "--test", "test_det_golden", "--", "--nocapture", "tree_evaluator_bits", ALICE_SDF_PRINT_DET_GOLDEN="1"))
before = dict(table())
same("golden rows", before, dict(printed))
order = [n for n, _ in printed]
ahead = order[order.index(NEW) - 1]
row = dict(printed)[NEW]
text = GOLDEN.read_text(encoding="utf-8")
at = re.compile(r'    \(\s*"' + re.escape(ahead) + r'",\s*"[0-9a-f]{64}",?\s*\),\n').search(text, text.index("const GOLDEN: &["))
GOLDEN.write_text(text[: at.end()] + f'    ("{NEW}", "{row}"),\n' + text[at.end() :], encoding="utf-8")
run("rustfmt", "--edition", "2021", str(GOLDEN))
same("golden table", before, dict(table()))


# the identifier
def pin(rows):
    return sha("".join(f"{n}={h}\n" for n, h in sorted(rows)).encode())


def fold(golden):
    text = SEM.read_text(encoding="utf-8")
    pins = re.findall(r'\(\s*"([^"]+)",\s*hex32\(\s*"([0-9a-f]{64})",?\s*\),?\s*\)', text[text.index("pub const SDF_SEMANTICS_PINS") : text.index("pub const DET_MATH_FUNCTIONS")])
    rest = text[text.index("pub const DET_MATH_PINS") :]
    det = re.findall(r'\(\s*"([^"]+)",\s*hex32\(\s*"([0-9a-f]{64})",?\s*\),?\s*\)', rest[: rest.index("\n];")])
    if len(pins) != 3 or len(det) != 37:
        sys.exit(f"read {len(pins)} pins and {len(det)} functions")
    entries = [(n, golden if n.startswith("golden ") else bytes.fromhex(d)) for n, d in pins]
    entries += [(f"det-math {n}", bytes.fromhex(d)) for n, d in det]
    return hashlib.sha256(b"".join(len(n.encode()).to_bytes(4, "big") + n.encode() + d for n, d in sorted(entries, key=lambda e: e[0].encode()))).hexdigest()


old_pin = pin(before.items())
if fold(old_pin) != OLD:
    sys.exit(f"the table without the row folds to {fold(old_pin)}")
new_pin = pin(table())
ID = fold(new_pin)
print(f"RECORD identifier: {OLD} -> {ID}, golden {old_pin.hex()} -> {new_pin.hex()}")
edit(SEM, old_pin.hex(), new_pin.hex())
edit(SEM, f"//! {OLD}", f"//! {ID}")
edit(SEM, f"/// Hex: `{OLD}`", f"/// Hex: `{ID}`")
edit(SEM, f'=\n    hex32("{OLD}")', f'=\n    hex32("{ID}")')
edit(pathlib.Path("tests/sdf_semantics_id.rs"), f'RECORDED_HEX: &str = "{OLD}"', f'RECORDED_HEX: &str = "{ID}"')
for p in ["tests/test_bincode1_fixtures.rs", "alice-law-conformance.toml", "CHANGELOG.md"]:
    edit(pathlib.Path(p), "@ID8@", ID[:8])


# the binary files: the old ones re-stamped, then the new scene written by the test's own writer
def scenes(names, blob):
    out, at = {}, 0
    for n in names.decode().split():
        size = int.from_bytes(blob[at : at + 4], "little")
        out[n] = blob[at + 4 : at + 4 + size]
        at += 4 + size
    if at != len(blob):
        sys.exit("corpus.bin has a rest")
    return out


B = FIX / "bincode1"
print(run(sys.executable, "scripts/restamp_asdf_fixtures.py", "--old", OLD, "--new", ID))
print(run(sys.executable, "scripts/restamp_asdf_fixtures.py", "--verify-against", "HEAD", "--new", ID))
stamped = scenes((B / "corpus.names").read_bytes(), (B / "corpus.bin").read_bytes())
chain = (B / "chain500.asdf").read_bytes()
run("cargo", "test", "--locked", "--test", "test_bincode1_fixtures", "write", "--", "--ignored", ALICE_SDF_WRITE_BINCODE1_FIXTURES="1")
same("binary files", {**stamped, "chain500": chain}, {**scenes((B / "corpus.names").read_bytes(), (B / "corpus.bin").read_bytes()), "chain500": (B / "chain500.asdf").read_bytes()})
first = scenes(git(B / "corpus.names"), git(B / "corpus.bin"))
bodies = {n: b[:16] + b[48:] for n, b in first.items()}
same("binary bodies against HEAD", bodies, {n: b[:16] + b[48:] for n, b in scenes((B / "corpus.names").read_bytes(), (B / "corpus.bin").read_bytes()).items()})

# the bounds and the bytecode: the names start with the scene's place in the list
for test, var, name in [
    ("test_lipschitz_golden", "ALICE_SDF_RECORD_LIPSCHITZ", "lipschitz_golden.tsv"),
    ("test_compile_bytecode_golden", "ALICE_SDF_RECORD_BYTECODE", "compile_bytecode_golden.tsv"),
]:
    run("cargo", "test", "--locked", "--test", test, ok=False, **{var: "1"})

    def rows(text):
        return {l.split("\t")[0].split(":", 1)[1]: l.split("\t")[1:] for l in text.splitlines() if l and l[0] != "#"}

    now = rows((FIX / name).read_text(encoding="utf-8"))
    same(name, rows(git(FIX / name).decode()), now)
    print(f"RECORD {name}: {NEW} {now[NEW]}")

# the heightmap image with this identifier
P = FIX / "provenance"
ex = pathlib.Path("examples/tmp_stamp.rs")
ex.write_text(
    """use alice_sdf::terrain::{Heightmap, HeightmapImageConfig};
fn main() {
    let cfg = HeightmapImageConfig::new(40.0, 16.0, 12.0);
    let plain = std::fs::read("tests/fixtures/provenance/heightmap_plain.png").unwrap();
    let (hm, _) = Heightmap::from_image_bytes(&plain, &cfg).unwrap().into_parts();
    std::fs::write("tests/fixtures/provenance/heightmap_stamped.png", hm.to_png(&cfg).unwrap()).unwrap();
}
""",
    encoding="utf-8",
)
run("cargo", "run", "--locked", "--example", "tmp_stamp", "--features", "image,terrain")
ex.unlink()
old_png, new_png = (P / "heightmap_stamped_443238e4.png").read_bytes(), (P / "heightmap_stamped.png").read_bytes()
if old_png != git(P / "heightmap_stamped.png") or new_png[new_png.index(b"IDAT") :] != old_png[old_png.index(b"IDAT") :]:
    sys.exit("the image data moved")
if ID.encode() not in new_png:
    sys.exit("the image does not carry the identifier")
edit(pathlib.Path("tests/test_provenance.rs"), f"heightmap_stamped.png  {sha(old_png).hex()}", f"heightmap_stamped.png  {sha(new_png).hex()}")

# the files of the Unreal corpus test
run("cargo", "run", "--locked", "--example", "unreal_corpus_oracle", "--features", "ffi,hlsl", "--", "--plugin", "unreal-plugin", "--golden", "target/unreal-golden")
run("rustfmt", "--edition", "2021", "--check", "src/semantics.rs", "tests/sdf_semantics_id.rs", "tests/test_det_golden.rs", "tests/test_provenance.rs")
run("git", "add", "-A", "--", "src", "tests", "unreal-plugin", "alice-law-conformance.toml", "CHANGELOG.md")
print(run("git", "diff", "--cached", "--stat"))
print(run("git", "diff", "--cached", "--", "unreal-plugin/Source", "unreal-plugin/Shaders/CorpusOracle/SdfCorpusOracle.usf", "tests/fixtures/*.tsv", "src/semantics.rs", "tests/test_det_golden.rs"))
moved = run("git", "diff", "--cached", "--name-only", "--diff-filter=MD", "--", "unreal-plugin/Shaders/CorpusOracle/Corpus").split()
if moved:
    sys.exit(f"earlier shader files moved: {moved[:5]}")
pathlib.Path("arc_bend.patch").write_bytes(subprocess.run(["git", "diff", "--cached", "--binary"], stdout=subprocess.PIPE, check=True).stdout)
print("RECORD done")
