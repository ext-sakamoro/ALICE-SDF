#!/usr/bin/env python3
"""RustSec advisories in every Cargo.lock a repository tracks, not only the root one.

    lock_audit.py [--repo DIR] [--db DIR --no-fetch] [--today YYYY-MM-DD] [--cargo-audit PATH]

A security workflow that runs `cargo audit` at the repository root reads the root Cargo.lock only; the lockfiles of
examples, bindings, fuzz targets and tools beside it are never read (2026-12: the examples / bindings lockfiles of two
repositories carried an advisory crate no scan saw). This lists every tracked file named Cargo.lock
(`git ls-files`, so a lockfile the repository does not commit is not read) and runs `cargo audit --file <lock> --json`
on each with an empty directory as both its working directory and its CARGO_HOME, so it reads neither
./.cargo/audit.toml nor $CARGO_HOME/audit.toml (a user-level file there would accept advisories, undated, and could
turn the notices off); the advisory database is passed with --db (default: the real CARGO_HOME's advisory-db, so the
fetched copy is reused) and the ignores are applied here. Yanked crates are not checked (--no-yanked: the check reads
the crates.io index under the real CARGO_HOME, and a yanked crate is not an advisory).

Ignores: the `ignore` list of the repository's `.cargo/audit.toml` (the one place cargo audit's accepted advisories
are kept; a `--ignore` flag on a command line is scripts/audit_ignore_check.py's finding). Each id in it must carry,
on its own line, a comment `# until YYYY-MM-DD: <reason>` (it applies in every lockfile until that day),
`# in <path of a tracked Cargo.lock> until YYYY-MM-DD: <reason>` (in that lockfile only, until that day) or
`# in <path of a tracked Cargo.lock> permanent: <reason>` (no day: for a lockfile that keeps the crate on purpose, such
as a canary; in that lockfile only). A scoped ignore leaves the same advisory in any other lockfile a finding; one
id may carry a line per lockfile (each line is checked, and each must accept something where it applies). An id
without one, an id past its day, a permanent id naming a lockfile the repository does not track, and an id no
lockfile reports where it applies (it accepts nothing) are findings.

Fails (exit 1) on: an advisory in any lockfile that no valid ignore accepts, whether a vulnerability or an
informational `unmaintained` / `unsound` notice (cargo audit reports those as warnings and exits 0 on them; cargo deny
reads only the root lockfile, so a notice in another lockfile was read by nothing); a lockfile cargo audit read 0
crates from, or whose output is not its JSON report; any ignore finding above. Exit 2 when the repository tracks no
Cargo.lock (nothing was compared). The other warnings (a plain notice) are printed and do not fail. Prints one line per
lockfile and a summary.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

FAILING_WARNINGS = ("unmaintained", "unsound")
# `# until DAY: reason`, `# in LOCK until DAY: reason` or `# in LOCK permanent: reason`
RULE = re.compile(r'"(RUSTSEC-\d{4}-\d{4})"\s*[,\]]?\s*#\s*(?:in\s+(\S+)\s+)?'
                  r'(?:until\s+(\d{4}-\d{2}-\d{2})|(permanent))\s*:\s*(\S.*)$')


def tracked_locks(repo: Path) -> list[str]:
    r = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--", "Cargo.lock", "*/Cargo.lock"],
                       capture_output=True, check=True)
    return sorted({p for p in r.stdout.decode("utf-8").split("\0") if p and p.rsplit("/", 1)[-1] == "Cargo.lock"})


def ignores(repo: Path, today: datetime.date, locks: list[str]) -> tuple[dict[str, list[str | None]], list[str]]:
    """({id: the lockfiles its valid lines apply in, None for every lockfile}, findings) of .cargo/audit.toml (an id
    may carry one line per lockfile)"""
    cfg = repo / ".cargo" / "audit.toml"
    if not cfg.is_file():
        return {}, []
    text = cfg.read_text(encoding="utf-8")
    try:
        ids = tomllib.loads(text).get("advisories", {}).get("ignore", [])
    except tomllib.TOMLDecodeError as e:
        return {}, [f".cargo/audit.toml: not TOML ({e})"]
    rules: dict[str, list[tuple[str | None, str | None]]] = {}
    for line in text.splitlines():
        m = RULE.search(line)
        if m and (m[2] or m[3]):  # (a permanent ignore names its lockfile)
            rules.setdefault(m[1], []).append((m[2], m[3]))
    out: dict[str, list[str | None]] = {}
    findings = []
    for i in dict.fromkeys(ids):
        if i not in rules:
            findings.append(f".cargo/audit.toml: ignore {i} has no `# until YYYY-MM-DD: <reason>` on its line (or "
                            f"`# in <Cargo.lock> until YYYY-MM-DD: <reason>` / `# in <Cargo.lock> permanent: <reason>`)")
            continue
        for scope, until in rules[i]:
            if (why := rule_finding(i, scope, until, today, locks)) is None:
                out.setdefault(i, []).append(scope)
            else:
                findings.append(why)
    return out, findings


def rule_finding(i: str, scope: str | None, until: str | None, today: datetime.date, locks: list[str]) -> str | None:
    """why one line of ignore id `i` accepts nothing (None: it is valid)"""
    if scope is not None and scope not in locks:
        return f".cargo/audit.toml: ignore {i} names {scope}, which the repository does not track"
    if until is None:
        return None
    try:
        day = datetime.date.fromisoformat(until)
    except ValueError:
        return f".cargo/audit.toml: ignore {i} has the day {until!r}, not a date"
    if today > day:
        return f".cargo/audit.toml: ignore {i} is past its day {until}: fix the dependency or renew it"
    return None


def default_db() -> str:
    home = os.environ.get("CARGO_HOME") or str(Path.home() / ".cargo")
    return str(Path(home) / "advisory-db")


def audit(cargo_audit: str, lock: Path, db: str, no_fetch: bool) -> tuple[dict | None, str]:
    cmd = [cargo_audit, "audit", "--no-yanked", "--file", str(lock), "--json", "--db", db]
    if no_fetch:
        cmd.append("--no-fetch")
    with tempfile.TemporaryDirectory() as empty:  # (no audit.toml of the repository or of the user is applied)
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=empty,
                           env={**os.environ, "CARGO_HOME": empty})
    try:
        return json.loads(r.stdout), ""
    except ValueError:
        return None, (r.stderr.strip() or r.stdout.strip())[-400:] or f"exit {r.returncode}, no output"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--db", help="the advisory database directory (cargo audit --db; default: the advisory-db of "
                                 "$CARGO_HOME or ~/.cargo)")
    ap.add_argument("--no-fetch", action="store_true", help="do not fetch the database (cargo audit --no-fetch)")
    ap.add_argument("--today", help="the day ignores are read at (YYYY-MM-DD, default today in UTC)")
    ap.add_argument("--cargo-audit", default=shutil.which("cargo-audit"),
                    help="the cargo-audit binary (default: the one on PATH; run directly, since the empty CARGO_HOME "
                         "would hide cargo's own subcommands)")
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    today = (datetime.date.fromisoformat(a.today) if a.today
             else datetime.datetime.now(datetime.timezone.utc).date())
    if not a.cargo_audit:
        print("lock audit: no cargo-audit on PATH (nothing compared)", file=sys.stderr)
        return 2
    locks = tracked_locks(repo)
    if not locks:
        print(f"lock audit: {repo.name} tracks no Cargo.lock (nothing compared)", file=sys.stderr)
        return 2
    accepted, findings = ignores(repo, today, locks)
    used: set[tuple[str, str | None]] = set()
    crates = 0
    for rel in locks:
        report, err = audit(a.cargo_audit, repo / rel, a.db or default_db(), a.no_fetch)
        if report is None:
            findings.append(f"{rel}: cargo audit gave no report: {err}")
            continue
        n = int((report.get("lockfile") or {}).get("dependency-count") or 0)
        crates += n
        if n == 0:
            findings.append(f"{rel}: cargo audit read 0 crates")
        vulns = list((report.get("vulnerabilities") or {}).get("list") or [])
        warnings = report.get("warnings") or {}
        for kind in FAILING_WARNINGS:
            vulns += [w for w in warnings.get(kind) or [] if w.get("advisory")]
        open_ = []
        for v in vulns:
            adv, pkg = v.get("advisory") or {}, v.get("package") or {}
            scopes = accepted.get(adv.get("id"), [])
            hit = [s for s in scopes if s in (None, rel)]
            if hit:
                used.update((adv["id"], s) for s in hit)
                continue
            kind = "" if "kind" not in v else f" ({v['kind']})"
            if scopes:
                kind += f" (accepted only in {', '.join(sorted(scopes))})"
            open_.append(f"{adv.get('id')} {pkg.get('name')} {pkg.get('version')}{kind}")
        for item in open_:
            findings.append(f"{rel}: {item}")
        warns = sorted(f"{kind} {w.get('package', {}).get('name')}" for kind, ws in warnings.items()
                       if kind not in FAILING_WARNINGS for w in ws)
        print(f"{rel}: {n} crates, {len(open_)} advisories" + (f" (notes: {', '.join(warns)})" if warns else ""))
    for i, scope in sorted(((i, s) for i, ss in accepted.items() for s in ss if (i, s) not in used),
                           key=lambda t: (t[0], t[1] or "")):
        where = "in any lockfile" if scope is None else "where it applies"
        findings.append(f".cargo/audit.toml: ignore {i}{'' if scope is None else ' in ' + scope} matches no advisory "
                        f"{where} (it accepts nothing)")
    for f in findings:
        print(f"found: {f}")
    print(f"lock audit: {len(locks)} lockfiles, {crates} crates, {len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
