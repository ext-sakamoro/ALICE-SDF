"""Temporary check: point alice-physics at one commit, prove what was resolved, run tests and count them

override <sha> <version> <manifest>...   the branch requirement becomes that commit, the version range stays
run <log dir> <min> <name> -- <command>  runs, keeps the log, fails on a red run or fewer than <min> passed tests
"""
import json, re, subprocess, sys
from pathlib import Path

URL = "https://github.com/ext-sakamoro/ALICE-Physics"


def resolved():
    out = subprocess.run(["cargo", "metadata", "--format-version", "1", "--all-features"], check=True, capture_output=True, text=True).stdout
    return sorted((p["name"], p["version"], p["source"] or "path") for p in json.loads(out)["packages"] if p["name"].startswith("alice-"))


def override(sha, version, manifests):
    for m in manifests:
        p = Path(m)
        lines = p.read_text(encoding="utf-8").split("\n")
        at = [i for i, l in enumerate(lines) if l.startswith("alice-physics = ") and 'branch = "main"' in l]
        assert len(at) == 1, (m, len(at))
        wide = lines[at[0]].replace('branch = "main"', f'rev = "{sha}"')
        # the range before the change must refuse this version, or the check would not test the range
        lines[at[0]] = wide.replace("<9", "<8")
        assert lines[at[0]] != wide, m
        keep, lock = p.read_text(encoding="utf-8"), Path("Cargo.lock").read_text(encoding="utf-8")
        p.write_text("\n".join(lines), encoding="utf-8")
        r = subprocess.run(["cargo", "metadata", "--format-version", "1"], capture_output=True, text=True)
        assert r.returncode != 0 and "candidate versions found which didn't match" in r.stderr, r.stderr[-2000:]
        print(f"{m}: <8 refuses {version}, as expected")
        p.write_text(keep, encoding="utf-8")
        Path("Cargo.lock").write_text(lock, encoding="utf-8")
    for m in manifests:
        p = Path(m)
        t = p.read_text(encoding="utf-8")
        p.write_text("\n".join(l.replace('branch = "main"', f'rev = "{sha}"') if l.startswith("alice-physics = ") else l for l in t.split("\n")), encoding="utf-8")
    got = resolved()
    for g in got:
        print("resolved", *g)
    phys = [g for g in got if g[0].startswith("alice-physics")]
    assert len(phys) == 2 and all(v == version and s.endswith("#" + sha) for _, v, s in phys), phys
    print(f"PHYSICS {version} {sha}")


def run(logs, least, name, cmd):
    Path(logs).mkdir(parents=True, exist_ok=True)
    print(f"::group::{name}: {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    text = []
    for line in p.stdout:
        print(line, end="", flush=True)
        text.append(line)
    rc = p.wait()
    print("::endgroup::")
    text = "".join(text)
    (Path(logs) / f"{name}.log").write_text(text, encoding="utf-8")
    plain = re.sub(r"\x1b\[[0-9;]*m", "", text)
    rows = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", plain)
    passed, failed, ignored = (sum(int(r[i]) for r in rows) for i in range(3))
    ok = rc == 0 and failed == 0 and passed >= least
    row = f"{'ok' if ok else 'RED'} {name}: exit {rc}, {len(rows)} binaries, {passed} passed, {failed} failed, {ignored} ignored (at least {least})"
    print("RESULT " + row)
    with open(Path(logs) / "summary.txt", "a", encoding="utf-8") as f:
        f.write(row + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "override":
        override(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == "show":
        for g in resolved():
            print("resolved", *g)
    elif sys.argv[1] == "run":
        i = sys.argv.index("--")
        run(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[i + 1:])
    else:
        rows = (Path(sys.argv[2]) / "summary.txt").read_text(encoding="utf-8").splitlines()
        print("\n".join(rows))
        assert len(rows) == int(sys.argv[3]), f"{len(rows)} runs, expected {sys.argv[3]}"
        assert all(r.startswith("ok ") for r in rows), "a run is red"
