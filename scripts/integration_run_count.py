#!/usr/bin/env python3
"""Check that `cargo test --tests` ran every integration test binary.

The integration step (ci.yml "Test (integration)" and scripts/preflight.sh) runs
`cargo test --tests --no-fail-fast`. `--tests` also builds and runs the lib's
unit tests, and without `--no-fail-fast` cargo stops at the first failing
target, so a red lib test once meant that no integration binary ran while the
step still only reported the lib failure. Nothing failed on that: this script
reads the step's log and counts the `Running tests/<name>.rs` lines (one per
integration binary cargo started), and fails when the count is below the floor.

The floor is computed, not typed in: the integration test targets of this
package from `cargo metadata --no-deps` (kind "test"), minus the targets whose
required-features are not all enabled by the default features (plus any given
with --features). A floor of 0 is itself a failure (the check would measure
nothing).

Usage:
  integration_run_count.py <log> [--features a,b] [--manifest-path Cargo.toml]
  integration_run_count.py <log> --floor N      (a given floor, for the tests)
Prints `integration binaries run: N of floor F` and exits 0, or prints a
`::error::` line and exits 1.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import ansi  # scripts/ansi.py: CSI, character-set selectors and OSC

# Marks this script as a parser of cargo / libtest output for
# scripts/cargo_output_parser_check.py (its tests must carry a coloured sample).
CARGO_OUTPUT_PARSER = True

# cargo's line for an integration binary: `     Running tests/name.rs (target/debug/deps/name-hash)`.
# The path is printed with the host's separator, so Windows writes `tests\name.rs`.
RUNNING_TEST = re.compile(r"^\s*Running tests[/\\][^\s]+\.rs\b", re.M)


def running_count(log: str) -> int:
    """The number of `Running tests/<name>.rs` lines (integration binaries cargo started)."""
    return len(RUNNING_TEST.findall(ansi.strip(log)))


def enabled_features(features: dict[str, list[str]], requested: list[str]) -> set[str]:
    """The package's own features enabled by `default` plus `requested`, closed over the feature table.

    Entries that name a dependency (`dep:x`, `x/y`, `x?/y`) are not keys of the table, so the lookup skips them.
    """
    todo = ["default", *requested] if "default" in features else list(requested)
    seen: set[str] = set()
    while todo:
        f = todo.pop()
        if f in seen or f not in features:
            continue
        seen.add(f)
        todo.extend(features[f])
    return seen


def floor_from_metadata(meta: dict, manifest: Path, requested: list[str]) -> int:
    """The integration test targets of the package at `manifest` whose required-features are all enabled."""
    want = manifest.resolve()
    pkgs = [p for p in meta["packages"] if Path(p["manifest_path"]).resolve() == want]
    if len(pkgs) != 1:
        raise SystemExit(f"::error::{len(pkgs)} packages in cargo metadata have the manifest {manifest}")
    pkg = pkgs[0]
    on = enabled_features(pkg["features"], requested)
    return sum(
        1
        for t in pkg["targets"]
        if "test" in t["kind"] and set(t.get("required-features", [])) <= on
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log")
    ap.add_argument("--features", default="", help="features enabled besides the defaults, comma-separated")
    ap.add_argument("--manifest-path", default="Cargo.toml")
    ap.add_argument("--floor", type=int, help="use this floor instead of computing it")
    args = ap.parse_args(argv)
    if args.floor is not None:
        floor = args.floor
    else:
        out = subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--no-deps", "--manifest-path", args.manifest_path],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
        requested = [f for f in args.features.split(",") if f]
        floor = floor_from_metadata(json.loads(out), Path(args.manifest_path), requested)
    n = running_count(Path(args.log).read_text(encoding="utf-8", errors="replace"))
    if floor <= 0:
        print(f"::error::the integration test floor is {floor}: this check would measure nothing")
        return 1
    if n < floor:
        print(
            f"::error::{n} integration binaries ran, expected at least {floor} "
            f"(`Running tests/<name>.rs` lines in {args.log})"
        )
        return 1
    print(f"integration binaries run: {n} of floor {floor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
