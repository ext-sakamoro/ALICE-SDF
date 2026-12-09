#!/usr/bin/env python3
"""lock_audit.py on throwaway repositories with a fixture advisory database (no network): the real cargo audit reads
the lockfiles; without it these tests skip, and with LOCK_AUDIT_REQUIRE_TOOL=1 (the security job) they fail"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lock_audit as la  # noqa: E402

GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
ADVISORY = """```toml
[advisory]
id = "RUSTSEC-2099-0001"
package = "badcrate"
date = "2099-01-01"

[versions]
patched = [">= 1.0.1"]
```

# a fixture advisory

fixture
"""


def informational(crate: str, rid: str, kind: str) -> str:
    return (f'```toml\n[advisory]\nid = "{rid}"\npackage = "{crate}"\ndate = "2099-01-01"\n'
            f'informational = "{kind}"\n\n[versions]\npatched = []\n```\n\n# a fixture {kind} notice\n\nfixture\n')


NOTICES = {"oldcrate": ("RUSTSEC-2099-0010", "unmaintained"), "rawcrate": ("RUSTSEC-2099-0011", "unsound"),
           "fyicrate": ("RUSTSEC-2099-0012", "notice")}


def lock(*pkgs: tuple[str, str]) -> str:
    body = "".join(f'\n[[package]]\nname = "{n}"\nversion = "{v}"\n'
                   f'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "{"0" * 64}"\n'
                   for n, v in pkgs)
    return "version = 4\n" + body


def git(d: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(d), *args], check=True, capture_output=True, env=GIT_ENV)


HAVE = shutil.which("cargo-audit") is not None


@unittest.skipUnless(HAVE or os.environ.get("LOCK_AUDIT_REQUIRE_TOOL") == "1", "cargo-audit is not installed")
class LockAudit(unittest.TestCase):
    def setUp(self):
        self.assertTrue(HAVE, "cargo-audit is required here (LOCK_AUDIT_REQUIRE_TOOL=1) and not installed")
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.db = self.root / "db"
        (self.db / "crates" / "badcrate").mkdir(parents=True)
        (self.db / "crates" / "badcrate" / "RUSTSEC-2099-0001.md").write_text(ADVISORY)
        for crate, (rid, kind) in NOTICES.items():
            (self.db / "crates" / crate).mkdir()
            (self.db / "crates" / crate / f"{rid}.md").write_text(informational(crate, rid, kind))
        git(self.db, "init", "-q", "-b", "main")
        git(self.db, "add", "-A")
        git(self.db, "commit", "-qm", "db")
        self.repo = self.root / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-q", "-b", "main")

    def put(self, rel: str, text: str, track: bool = True) -> None:
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        if track:
            git(self.repo, "add", rel)

    def run_check(self, *extra: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = la.main(["--repo", str(self.repo), "--db", str(self.db), "--no-fetch", "--today", "2026-12-09",
                          *extra])
        return rc, out.getvalue()

    def test_an_advisory_in_a_sub_lockfile_is_a_finding_the_root_scan_alone_misses(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("examples/viewer/Cargo.lock", lock(("goodcrate", "2.0.0"), ("badcrate", "1.0.0")))
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: examples/viewer/Cargo.lock: RUSTSEC-2099-0001 badcrate 1.0.0", out)
        self.assertIn("Cargo.lock: 1 crates, 0 advisories", out)
        self.assertIn("lock audit: 2 lockfiles, 3 crates, 1 findings", out)

    def test_clean_lockfiles_pass_and_print_what_was_read(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("fuzz/Cargo.lock", lock(("badcrate", "1.0.1")))  # (patched)
        rc, out = self.run_check()
        self.assertEqual(rc, 0, out)
        self.assertIn("lock audit: 2 lockfiles, 2 crates, 0 findings", out)

    def test_an_untracked_lockfile_is_not_read(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("target/x/Cargo.lock", lock(("badcrate", "1.0.0")), track=False)
        rc, out = self.run_check()
        self.assertEqual(rc, 0, out)
        self.assertIn("lock audit: 1 lockfiles", out)

    def test_no_tracked_lockfile_compares_nothing_and_fails(self):
        self.put("README.md", "x\n")
        rc, out = self.run_check()
        self.assertEqual(rc, 2, out)
        self.assertIn("tracks no Cargo.lock", out)

    def test_a_lockfile_with_no_crates_is_a_finding(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("tools/t/Cargo.lock", "version = 4\n")
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: tools/t/Cargo.lock: cargo audit read 0 crates", out)

    def test_a_lockfile_cargo_audit_cannot_read_is_a_finding(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("b/Cargo.lock", "this is not a lockfile [[[\n")
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: b/Cargo.lock: cargo audit gave no report", out)

    def test_a_dated_ignore_with_a_reason_accepts_the_advisory_in_every_lockfile(self):
        self.put("Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put("sub/Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = [\n  "RUSTSEC-2099-0001",  # until 2026-12-31: fixed '
                                      'upstream in 1.0.1, bump pending\n]\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 0, out)
        # (the repository's config is not what accepted it: the tool runs from an empty directory)
        self.assertIn("Cargo.lock: 1 crates, 0 advisories", out)

    def test_an_ignore_past_its_day_without_a_date_or_unused_is_a_finding(self):
        self.put("Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = [\n  "RUSTSEC-2099-0001",  # until 2026-12-08: old\n'
                                      '  "RUSTSEC-2099-0002",\n  "RUSTSEC-2099-0003",  # until 2027-01-01: nothing\n]\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("ignore RUSTSEC-2099-0001 is past its day 2026-12-08", out)
        self.assertIn("found: Cargo.lock: RUSTSEC-2099-0001 badcrate 1.0.0", out)  # (an expired ignore accepts nothing)
        self.assertIn("ignore RUSTSEC-2099-0002 has no `# until YYYY-MM-DD: <reason>`", out)
        self.assertIn("ignore RUSTSEC-2099-0003 matches no advisory in any lockfile", out)

    def test_the_last_day_of_an_ignore_still_accepts(self):
        self.put("Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = ["RUSTSEC-2099-0001"]  # until 2026-12-09: last day\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 0, out)

    def test_unmaintained_and_unsound_notices_in_a_sub_lockfile_are_findings_and_a_plain_notice_is_not(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("examples/e/Cargo.lock", lock(("oldcrate", "0.1.0"), ("rawcrate", "0.2.0"), ("fyicrate", "0.3.0")))
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: examples/e/Cargo.lock: RUSTSEC-2099-0010 oldcrate 0.1.0 (unmaintained)", out)
        self.assertIn("found: examples/e/Cargo.lock: RUSTSEC-2099-0011 rawcrate 0.2.0 (unsound)", out)
        self.assertNotIn("RUSTSEC-2099-0012", out.replace("notice fyicrate", ""))
        self.assertIn("examples/e/Cargo.lock: 3 crates, 2 advisories (notes: notice fyicrate)", out)
        self.assertIn("2 findings", out)

    def test_a_dated_ignore_accepts_an_unmaintained_notice(self):
        self.put("Cargo.lock", lock(("oldcrate", "0.1.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = ["RUSTSEC-2099-0010"]  # until 2027-01-01: no patched '
                                      'version, replacement planned\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 0, out)

    def test_a_user_level_audit_toml_in_cargo_home_accepts_nothing(self):
        self.put("Cargo.lock", lock(("badcrate", "1.0.0"), ("oldcrate", "0.1.0")))
        home = self.root / "home"
        home.mkdir()
        (home / "audit.toml").write_text('[advisories]\nignore = ["RUSTSEC-2099-0001", "RUSTSEC-2099-0010"]\n'
                                         'informational_warnings = []\n')
        old = os.environ.get("CARGO_HOME")
        os.environ["CARGO_HOME"] = str(home)
        self.addCleanup(lambda: os.environ.__setitem__("CARGO_HOME", old) if old is not None
                        else os.environ.pop("CARGO_HOME", None))
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: Cargo.lock: RUSTSEC-2099-0001 badcrate 1.0.0", out)
        self.assertIn("found: Cargo.lock: RUSTSEC-2099-0010 oldcrate 0.1.0 (unmaintained)", out)

    def test_a_permanent_ignore_accepts_only_in_its_own_lockfile(self):
        self.put("Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put("canary/Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = [\n  "RUSTSEC-2099-0001",  # in canary/Cargo.lock '
                                      'permanent: the canary keeps the crate on purpose\n]\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: Cargo.lock: RUSTSEC-2099-0001 badcrate 1.0.0 (accepted only in canary/Cargo.lock)", out)
        self.assertNotIn("found: canary/Cargo.lock", out)
        self.assertIn("1 findings", out)

    def test_a_permanent_ignore_alone_in_its_lockfile_passes_and_has_no_day(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("canary/Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = ["RUSTSEC-2099-0001"]  # in canary/Cargo.lock '
                                      'permanent: the canary keeps the crate on purpose\n')
        rc, out = self.run_check("--today", "2099-12-31")
        self.assertEqual(rc, 0, out)

    def test_a_permanent_ignore_on_an_untracked_or_clean_lockfile_is_a_finding(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("canary/Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = [\n  "RUSTSEC-2099-0001",  # in gone/Cargo.lock '
                                      'permanent: a lockfile that is not tracked\n  "RUSTSEC-2099-0010",  # in '
                                      'canary/Cargo.lock permanent: clean lockfile\n  "RUSTSEC-2099-0011",  # in '
                                      'canary/Cargo.lock permanent:\n]\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("ignore RUSTSEC-2099-0001 names gone/Cargo.lock, which the repository does not track", out)
        self.assertIn("ignore RUSTSEC-2099-0010 in canary/Cargo.lock matches no advisory where it applies", out)
        self.assertIn("ignore RUSTSEC-2099-0011 has no `# until YYYY-MM-DD: <reason>`", out)  # (no reason)
    def test_a_dated_ignore_scoped_to_one_lockfile_does_not_accept_in_another(self):
        self.put("Cargo.lock", lock(("oldcrate", "0.1.0")))
        self.put("ex/Cargo.lock", lock(("oldcrate", "0.1.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = ["RUSTSEC-2099-0010"]  # in ex/Cargo.lock until '
                                      '2027-01-01: no patched version, comes in through the example only\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: Cargo.lock: RUSTSEC-2099-0010 oldcrate 0.1.0 (unmaintained) (accepted only in "
                      "ex/Cargo.lock)", out)
        self.assertNotIn("found: ex/Cargo.lock", out)
        self.assertIn("1 findings", out)

    def test_a_dated_scoped_ignore_expires_and_a_permanent_one_needs_a_lockfile(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("ex/Cargo.lock", lock(("oldcrate", "0.1.0"), ("badcrate", "1.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = [\n  "RUSTSEC-2099-0010",  # in ex/Cargo.lock until '
                                      '2026-12-08: old\n  "RUSTSEC-2099-0001",  # permanent: no lockfile named\n]\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("ignore RUSTSEC-2099-0010 is past its day 2026-12-08", out)
        self.assertIn("found: ex/Cargo.lock: RUSTSEC-2099-0010 oldcrate 0.1.0 (unmaintained)", out)
        self.assertIn("ignore RUSTSEC-2099-0001 has no `# until YYYY-MM-DD: <reason>`", out)
        self.assertIn("found: ex/Cargo.lock: RUSTSEC-2099-0001 badcrate 1.0.0", out)
    def test_one_advisory_can_carry_a_line_per_lockfile(self):
        self.put("Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put("canary/Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put("ex/Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = [\n  "RUSTSEC-2099-0001",  # in canary/Cargo.lock '
                                      'permanent: the canary keeps it\n  "RUSTSEC-2099-0001",  # in ex/Cargo.lock until '
                                      '2026-12-31: the example only\n]\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("found: Cargo.lock: RUSTSEC-2099-0001 badcrate 1.0.0 (accepted only in canary/Cargo.lock, "
                      "ex/Cargo.lock)", out)
        self.assertIn("1 findings", out)
        rc, out = self.run_check("--today", "2027-01-01")  # (the dated line expired, the permanent one stands)
        self.assertIn("found: ex/Cargo.lock: RUSTSEC-2099-0001 badcrate 1.0.0 (accepted only in canary/Cargo.lock)",
                      out)
        self.assertNotIn("found: canary/Cargo.lock", out)

    def test_each_line_of_an_advisory_must_accept_something(self):
        self.put("Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put("canary/Cargo.lock", lock(("badcrate", "1.0.0")))
        self.put("ex/Cargo.lock", lock(("goodcrate", "2.0.0")))
        self.put(".cargo/audit.toml", '[advisories]\nignore = [\n  "RUSTSEC-2099-0001",  # in canary/Cargo.lock '
                                      'permanent: the canary keeps it\n  "RUSTSEC-2099-0001",  # in ex/Cargo.lock until '
                                      '2026-12-31: gone from the example\n]\n')
        rc, out = self.run_check()
        self.assertEqual(rc, 1, out)
        self.assertIn("ignore RUSTSEC-2099-0001 in ex/Cargo.lock matches no advisory where it applies", out)
        self.assertIn("1 findings", out)

class Defaults(unittest.TestCase):
    def test_the_default_database_is_the_advisory_db_of_cargo_home(self):
        old = os.environ.get("CARGO_HOME")
        try:
            os.environ["CARGO_HOME"] = "/x/home"
            self.assertEqual(la.default_db(), str(Path("/x/home") / "advisory-db"))  # (the platform's separator)
            del os.environ["CARGO_HOME"]
            self.assertEqual(la.default_db(), str(Path.home() / ".cargo" / "advisory-db"))
        finally:
            if old is not None:
                os.environ["CARGO_HOME"] = old

    def test_no_cargo_audit_compares_nothing_and_fails(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = la.main(["--repo", ".", "--cargo-audit", ""])
        self.assertEqual(rc, 2, out.getvalue())
        self.assertIn("no cargo-audit", out.getvalue())


if __name__ == "__main__":
    unittest.main()
