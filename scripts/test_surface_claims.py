#!/usr/bin/env python3
"""Tests of scripts/surface_claims.sh.

`Pin` needs no network: a malformed pin exits 2 before anything is fetched. `Planted` fetches the checker at
this repository's pin and shows it has teeth on a small repository: a #[wasm_bindgen] export that the crate does
not declare is a finding (exit 1), the same repository with the surface declared, tabled in its README and built
and run by a push-triggered step is clean, and a repository with no crate manifest compared nothing (exit 2).

The check itself (the checker at the pin on this repository) runs in ci.yml's wiring-guard job and in
scripts/preflight.sh.

usage: python3 scripts/test_surface_claims.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "surface_claims.sh"


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", *args], cwd=cwd,
                   check=True, capture_output=True, text=True)


def bash() -> str:
    return shutil.which("bash") or "bash"


class Pin(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="surface-claims-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "scripts").mkdir()
        (self.tmp / ".github").mkdir()
        shutil.copy(SCRIPT, self.tmp / "scripts" / "surface_claims.sh")

    def run_with(self, pin: str) -> subprocess.CompletedProcess:
        (self.tmp / ".github" / "surface-claims-pin").write_text(pin)
        return subprocess.run([bash(), str(self.tmp / "scripts" / "surface_claims.sh")], capture_output=True,
                              text=True)

    def test_a_short_rev_exits_2(self):
        r = self.run_with("rev abc\nchecker-sha256 " + "b" * 64 + "\n")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("needs 'rev <40 hex>'", r.stderr)

    def test_a_missing_sha256_exits_2(self):
        r = self.run_with("rev " + "a" * 40 + "\n")
        self.assertEqual(r.returncode, 2, r.stderr)


class Planted(unittest.TestCase):
    """the checker at this repository's pin (needs the network to fetch it)"""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="surface-claims-planted-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.r = self.tmp / "r"
        (self.r / "src").mkdir(parents=True)
        (self.r / ".github" / "workflows").mkdir(parents=True)
        git("init", "-q", "-b", "main", cwd=self.r)

    def write(self, declared: str, table: bool, workflow: bool) -> None:
        (self.r / "Cargo.toml").write_text(
            f'[package]\nname = "planted"\nversion = "0.1.0"\n\n[package.metadata.alice]\nsurfaces = {declared}\n')
        (self.r / "src" / "lib.rs").write_text("use wasm_bindgen::prelude::*;\n#[wasm_bindgen]\npub fn f() {}\n")
        rows = "| rust | x | y |\n| browser | x | y |\n" if table else ""
        (self.r / "README.md").write_text(f"# planted\n\n<!-- surfaces -->\n| surface | how | note |\n|---|---|---|\n"
                                          f"{rows}<!-- /surfaces -->\n")
        wf = self.r / ".github" / "workflows" / "ci.yml"
        if workflow:
            wf.write_text("on:\n  push:\njobs:\n  w:\n    runs-on: ubuntu-latest\n    steps:\n"
                          "      - run: cargo build --target wasm32-unknown-unknown\n"
                          "      - run: node --test tests/\n")
        else:
            wf.write_text("on:\n  push:\njobs:\n  w:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo\n")
        git("add", "-A", cwd=self.r)
        git("commit", "-qm", "c", cwd=self.r)

    def check(self) -> subprocess.CompletedProcess:
        return subprocess.run([bash(), str(SCRIPT), str(self.r)], capture_output=True, text=True)

    def test_an_undeclared_browser_export_is_a_finding(self):
        self.write('["rust"]', table=False, workflow=False)
        r = self.check()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("found-not-declared", r.stdout)

    def test_a_declared_browser_surface_no_step_builds_is_a_finding(self):
        self.write('["rust", "browser"]', table=True, workflow=False)
        r = self.check()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("ci-not-built", r.stdout)

    def test_the_consistent_repository_is_clean_and_compared_something(self):
        self.write('["rust", "browser"]', table=True, workflow=True)
        r = self.check()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r"compared: [1-9][0-9]*, findings 0")

    def test_the_pinned_rev_with_a_wrong_sha256_exits_2_and_runs_nothing(self):
        # the repository has a finding, so a checker that ran would exit 1 and print its report: exit 2 with the
        # sum message and no report shows the sum check refused the fetched file before running it
        self.write('["rust"]', table=False, workflow=False)
        rev = next(line.split()[1] for line in (ROOT / ".github" / "surface-claims-pin").read_text().splitlines()
                   if line.startswith("rev "))
        s = self.tmp / "s"
        (s / "scripts").mkdir(parents=True)
        (s / ".github").mkdir()
        shutil.copy(SCRIPT, s / "scripts" / "surface_claims.sh")
        (s / ".github" / "surface-claims-pin").write_text(f"rev {rev}\nchecker-sha256 {'0' * 64}\n")
        r = subprocess.run([bash(), str(s / "scripts" / "surface_claims.sh"), str(self.r)], capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(f"says {'0' * 64}", r.stderr)
        self.assertNotIn("found-not-declared", r.stdout)
        self.assertNotIn("compared", r.stdout)

    def test_a_repository_with_no_crate_compared_nothing(self):
        (self.r / "README.md").write_text("x\n")
        git("add", "-A", cwd=self.r)
        git("commit", "-qm", "c", cwd=self.r)
        r = self.check()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
