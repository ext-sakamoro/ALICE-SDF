#!/usr/bin/env bash
# scripts/surface_claims.sh — ALICE-Law G15 (surface claims) on this repository: the surfaces each crate
# declares in [package.metadata.alice] surfaces are the ones found in its source, the README surface tables list
# exactly those, and a push-triggered workflow step builds every declared binding surface (browser and python also
# run what was built).
#
# The checker (scripts/surface_claims_check.py) is ALICE-Law's own, fetched at the revision
# .github/surface-claims-pin names and refused unless its SHA-256 is the one written there. It runs with no
# baseline: any finding fails (exit 1), and nothing compared or an unreadable input fails (exit 2), as does a fetch
# that failed or a malformed pin.
#
# usage: scripts/surface_claims.sh [REPO]   (REPO defaults to this repository; the pin is always this repository's)
set -euo pipefail
repo=$(cd "${1:-$(dirname "$0")/..}" && pwd)
cd "$(dirname "$0")/.."

py=$(command -v python3 || command -v python || true)
if [[ -z "$py" ]]; then
  echo "no python3 or python on PATH" >&2
  exit 2
fi

pin=.github/surface-claims-pin
rev=$(awk '$1 == "rev" { print $2 }' "$pin")
checker_sum=$(awk '$1 == "checker-sha256" { print $2 }' "$pin")
if [[ ! "$rev" =~ ^[0-9a-f]{40}$ || ! "$checker_sum" =~ ^[0-9a-f]{64}$ ]]; then
  echo "$pin: needs 'rev <40 hex>' and 'checker-sha256 <64 hex>'" >&2
  exit 2
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git init -q "$tmp/law"
if ! git -C "$tmp/law" fetch -q --depth 1 https://github.com/ext-sakamoro/ALICE-Law "$rev"; then
  echo "ALICE-Law $rev: fetch failed" >&2
  exit 2
fi
git -C "$tmp/law" show "FETCH_HEAD:scripts/surface_claims_check.py" > "$tmp/surface_claims_check.py"
got=$("$py" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$tmp/surface_claims_check.py")
if [[ "$got" != "$checker_sum" ]]; then
  echo "scripts/surface_claims_check.py at $rev has sha256 $got, $pin says $checker_sum" >&2
  exit 2
fi
"$py" "$tmp/surface_claims_check.py" --repo "$repo"
