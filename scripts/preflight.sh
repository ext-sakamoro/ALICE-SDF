#!/usr/bin/env bash
# Local reproduction of the CI gates before `git push`: every hard gate of
# ci.yml, security-audit.yml and fuzz.yml (build only), with the commands CI
# runs. A step this script does not cover is a step that can only fail
# remotely — when a step is added to a workflow, add it here in the same
# commit.
#
# 2026-09-16: the semver-checks job went red on a removed optional dependency
# (`lazy_static` was an implicit public feature) after a push that had only
# been checked with cargo test + clippy locally. This file is the checklist
# so that cannot repeat; run it (at least `--quick`) before every push.
#
# Not covered here, deliberately: `scripts/downstream_check.py` answers "which
# sibling repo does publishing this crate break, and whose `cargo publish` does
# it unblock". It reads the sibling checkouts under `~`, which do not exist on a
# CI runner and cannot be reconstructed from this repo, so it is a pre-publish
# step run by hand rather than a part of this script or of any workflow. Run it
# before `cargo publish`, not before every `git push`.
#
# The host linker matters: the macOS linker accepts a symbol defined twice when one copy comes from an rlib
# archive, where the Linux and Windows linkers refuse it (2026-11-16: the unit-test build links this crate twice
# through its dev-dependency on itself; unmangled exports collided on Linux and Windows while the macOS run was
# green). A green run of this script on macOS does not show that the Linux and Windows test builds link: run the
# Linux rows on a Linux machine as well, and read the Windows-only steps as covered by CI only.
#
# usage: scripts/preflight.sh [--quick]
#   --quick  runs `cargo test --lib` but skips every other test step (the
#            integration suites, the feature-gated oracles — svo / texture-fit /
#            jit parity / MSL —, ffi + shaders, doctests, bridges and aaa), the
#            release wasm build and cargo audit (network); everything that
#            judges the *source* still runs, including semver-checks, deny,
#            machete and the stub guard.
#            2026-09-30: before this date `--quick` exited *before* every test
#            step, so the pre-push gate ran no `cargo test` at all. A green
#            `--quick` still does not mean the integration suites or the
#            oracles passed — drop `--quick` for that.
set -euo pipefail
cd "$(dirname "$0")/.."

# The ci.yml scip job, same commands: the oracle, the indexes, no new L0 / stale baseline entry,
# and docs/integration-status.md regenerated with no diff. $1 = 1: rust-analyzer is required
# (the --quick run below calls this because src/ changed, so skipping is not an option there)
scip_reach_step() {
  python3 scripts/test_scip_reach.py
  python3 scripts/test_scip_scope.py
  python3 scripts/test_test_only_features.py
  python3 scripts/test_only_features.py
  if ! command -v rust-analyzer >/dev/null 2>&1; then
    if [[ "$1" -eq 1 ]]; then
      echo "rust-analyzer が無い (rustup component add rust-analyzer): src/ を変えた変更では scip reach を飛ばせない" >&2
      exit 1
    fi
    echo "skip: rust-analyzer が無い (rustup component add rust-analyzer)、CI の scip job が検査する" >&2
    return 0
  fi
  scripts/scip_index.sh
  python3 scripts/scip_reach.py --check-baseline
  python3 scripts/test_api_boundary_parsers.py
  python3 scripts/api_boundary_parsers.py
  python3 scripts/provenance_writers.py --index target/scip
  python3 scripts/scip_reach.py --write docs/integration-status.md
  git diff --exit-code docs/integration-status.md \
    || { echo "docs/integration-status.md が古い: 再生成した内容を commit する" >&2; exit 1; }
}

quick=0
[[ "${1:-}" == "--quick" ]] && quick=1

# Feature sets, verbatim from the workflows.
LINUX_ALL='glsl,hlsl,blinkscript,gpu,jit,svo,terrain,destruction,gi,ffi,volume,gpu-mesh,svo-gpu,openvdb,physics,codec,asp,sdf-cache,texture-fit,rust'
# the clippy job's LINT_FEATURES: every feature but wasm (linted on wasm32 below)
LINT_FEATURES='aaa,all-shaders,asdf,asp,blinkscript,cli,codec,destruction,ffi,font,gi,glsl,godot,gpu,gpu-mesh,gpu-slot-guard,hlsl,test-hooks,image,jit,msl,openvdb,physics,python,rust,sdf-cache,svo,svo-gpu,terrain,texture-fit,unity,unreal,volume'
DOCSRS='glsl,hlsl,jit,svo,terrain,destruction,gi,ffi,rust'
BRIDGES='physics,codec,asp,sdf-cache'
MSRV=1.88

step() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
# `cargo clippy` reuses fresh `cargo check` artifacts and then lints nothing
# (2026-09-16: four clippy errors reached CI through a green preflight after a
# manual `cargo check`). Touching the crate root invalidates only this
# crate's fingerprint, so every clippy step below re-lints it.
relint() { touch src/lib.rs; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "missing tool: $1 ($2)" >&2; exit 1; }; }

need actionlint "brew install actionlint"
need cargo-semver-checks "cargo install cargo-semver-checks --version 0.50.0 --locked"
need cargo-deny "cargo install cargo-deny --locked"
need cargo-machete "cargo install cargo-machete --locked"
grep -q "^${MSRV}" <<<"$(rustup toolchain list)" || { echo "missing toolchain ${MSRV} (rustup toolchain install ${MSRV})" >&2; exit 1; }

# ── ci.yml ────────────────────────────────────────────────────────────────

step "actionlint (workflow YAML)"
actionlint .github/workflows/*.yml

step "workflow concurrency: oracle + branch への push で走る全 workflow が main の run を取り消さない"
step "eol.yml / line endings (tests, then check)"
# text files are LF in the index and the working tree (.github/workflows/eol.yml, shared by the ALICE crates)
python3 scripts/test_check_eol.py
python3 scripts/check_eol.py
python3 scripts/test_workflow_concurrency.py
python3 scripts/workflow_concurrency.py
python3 scripts/test_workflow_pipefail.py
python3 scripts/workflow_pipefail.py
python3 scripts/test_check_pipe_grep_q.py
python3 scripts/check_pipe_grep_q.py

step "changed paths: oracle + trigger lint (no on.push paths off main, pattern files = pull_request paths)"
python3 scripts/test_changed_paths.py
python3 scripts/changed_paths.py sync
python3 scripts/test_unreal_engines.py
python3 scripts/test_hlsl_emitters.py
python3 scripts/hlsl_emitters.py

step "self-hosted job guard: oracle + every self-hosted job requires the owner's push"
python3 scripts/test_self_hosted_guard.py
python3 scripts/self_hosted_guard.py

step "wiring-guard: oracle + 新規の未配線 / 理由の無い dead_code が無い"
python3 scripts/test_wiring_guard.py
python3 scripts/wiring_guard.py

step "license copies: oracle + sub-package の license が root LICENSE-Proprietary と byte 一致 (比較 0 件で fail)"
python3 scripts/license_copy_check.py --self-test
python3 scripts/license_copy_check.py

step "license declarations: oracle + 全 manifest の license が LicenseRef-Proprietary (比較 0 件で fail)"
python3 scripts/license_check.py --self-test
python3 scripts/license_check.py

step "libm dependency guard: oracle + libm の直接依存には clippy.toml の libm:: の禁止と scripts/libm_ban_check.py が要る (manifest 0 件で fail)"
python3 scripts/test_libm_dependency_guard.py
python3 scripts/libm_dependency_guard.py

step "default-build dependency licences: oracle + each dependency fits the declared licence (cargo metadata --locked), nothing reached fails"
python3 scripts/test_default_dependency_licenses.py
python3 scripts/default_dependency_licenses.py


step "order and entropy guards (G13 / G10 text layer): oracle + every listed line pinned by count and hash"
python3 scripts/test_order_guard.py
python3 scripts/order_guard.py
python3 scripts/entropy_guard.py

step "build configuration guard (G14, static): oracle + no native / fast-math / x87 flag (nothing read fails)"
python3 scripts/test_build_config_guard.py
python3 scripts/build_config_guard.py
python3 scripts/test_build_flags_check.py
step "provenance writers: oracle + 公開の書き出し関数はすべて意味の識別子を書くか、未対応の一覧にある (件数固定、0 件で fail)"
python3 scripts/test_provenance_writers.py
python3 scripts/provenance_writers.py
step "bare deserialization reads: oracle + src の serde / bincode の読み込みは library clippy が禁止し、確認済みの箇所 (stored form checked / other-type / pending の理由つき allow) だけにある (0 件で fail)"
python3 scripts/test_bare_serde_reads.py
python3 scripts/bare_serde_reads.py

step "api boundary (ALICE-Law G7): oracle + 一覧の照合 (wasm32 target が無ければ PREFLIGHT-SKIP 行で明示、CI は fail)"
python3 scripts/test_api_boundary.py
python3 scripts/api_boundary.py --skip-missing-targets

step "ci-test-coverage: oracle + feature 付き oracle を走らせる cargo test が CI にある"
python3 scripts/test_gen_nearest_golden.py
python3 scripts/test_ci_test_coverage_check.py
python3 scripts/test_gpu_receipt_run.py
python3 scripts/test_gpu_receipt_reach.py
python3 scripts/gpu_receipt_reach.py
python3 scripts/ci_test_coverage_check.py
python3 scripts/test_commit_marker_guard.py
python3 scripts/commit_marker_guard.py

step "raw max/min manifest (test, then check against origin/main) + library clippy config"
python3 scripts/test_raw_minmax_manifest.py
python3 scripts/raw_minmax_manifest.py --base origin/main
python3 scripts/test_clippy_lib_gate.py
python3 scripts/clippy_lib_gate.py --check
python3 scripts/test_shader_fma_guard.py
python3 scripts/shader_fma_guard.py
python3 scripts/test_glam_feature_check.py
python3 scripts/glam_feature_check.py
python3 scripts/test_bincode_reach_check.py
python3 scripts/bincode_reach_check.py

step "status generators: oracle + 走査件数 0 で fail (docs/wiring-status.md / docs/oracle-status.md)"
python3 scripts/test_gen_status.py

step "stack-budget: the frame gate's and the browser canary's own tests (prologue readers, result check, 0 measured fails)"
python3 scripts/test_stack_frame_gate.py
python3 scripts/test_browser_stack_canary.py

step "law-readme-block.yml: README ALICE-Law block (tests, then the check the job runs, at the block's ALICE-Law pin)"
python3 scripts/test_law_readme_block_check.py
python3 scripts/law_readme_block_check.py
python3 scripts/gen-wiring-status.py --check
python3 scripts/gen-oracle-status.py --check

step "public-text.yml / public-text: Public text (ALICE-Law checker at the pin; tree, then the commits)"
python3 scripts/test_public_text.py
scripts/public_text.sh

step "docs: oracle + CHANGELOG の構造 / README と code の一致"
python3 scripts/test_docs_lint.py
python3 scripts/docs_lint.py --check
# ci.yml wiring-guard: release artifact audit oracle
python3 scripts/test_release_artifact_audit.py
python3 scripts/test_tracked_binaries.py
python3 scripts/tracked_binaries.py
python3 scripts/test_readme_sync.py
python3 scripts/readme_sync.py --check
# the npm README and the wasm-demo JavaScript examples name only #[wasm_bindgen] exports
python3 scripts/test_npm_readme_symbols.py
python3 scripts/npm_readme_symbols.py
python3 scripts/test_version_sync.py
python3 scripts/version_sync.py --check
python3 scripts/test_shared_files.py
scripts/shared_files.sh

step "ci.yml / wiring-guard: G11 table matches the declared gates"
python3 scripts/test_g11_table.py
scripts/g11_table.sh

step "ci.yml / wiring-guard: ALICE-Law G11 self-check (the four G11 checks at the pinned revision)"
(
  set -euo pipefail
  rev=$(awk '$1 == "rev" { print $2 }' .github/shared-files-pin)
  law=$(mktemp -d)
  trap 'rm -rf "$law"' EXIT
  git -c core.autocrlf=false clone --quiet --filter=blob:none https://github.com/ext-sakamoro/ALICE-Law.git "$law/alice-law"
  git -C "$law/alice-law" checkout --quiet --detach "$rev"
  python3 "$law/alice-law/scripts/g11_self_check.py" --repo . --name ALICE-SDF
)

# ci.yml の env と同じ CARGO_TERM_COLOR=always で回す (cargo の出力を読む parser の試験)
step "cargo output parsers: oracle (色付き出力) + test に色付き sample がある、対象 0 件で fail"
CARGO_TERM_COLOR=always python3 scripts/test_ansi.py
CARGO_TERM_COLOR=always python3 scripts/test_libtest_count.py
CARGO_TERM_COLOR=always python3 scripts/test_cargo_output_parser_check.py
CARGO_TERM_COLOR=always python3 scripts/cargo_output_parser_check.py

step "fmt: cargo fmt --check (core)"
cargo fmt --check

step "generated eval driver: block == generator output, every SdfNode kind covered once"
python3 scripts/test_gen_eval_rec.py
python3 scripts/gen_eval_rec.py --check

step "fmt: cargo fmt --check (mobile/uniffi-wrapper)"
(cd mobile/uniffi-wrapper && cargo fmt --check)

step "clippy feature coverage: every Cargo feature is on in a clippy run (G1)"
python3 scripts/test_clippy_feature_coverage.py
python3 scripts/clippy_feature_coverage.py

step "clippy: strict (no-default-features)"
relint; RUSTFLAGS="-Dwarnings" cargo clippy --lib --no-default-features

step "clippy: strict (default, all targets)"
relint; RUSTFLAGS="-Dwarnings" cargo clippy --all-targets

step "clippy: strict (every feature but wasm, all targets)"
relint; RUSTFLAGS="-Dwarnings" cargo clippy --all-targets --features "$LINT_FEATURES"

# library code: f32 / f64 / f32x8 max and min forbidden (ci.yml "Clippy (library
# code, ...)"), here also for the x86_64 target the Linux / Windows runners use
step "clippy: library code with .github/clippy-lib (max / min forbidden), host and x86_64"
relint; CLIPPY_CONF_DIR=.github/clippy-lib RUSTFLAGS="-Dwarnings" cargo clippy --lib --features "$LINT_FEATURES"
grep -q x86_64-apple-darwin <<<"$(rustup target list --installed)" || rustup target add x86_64-apple-darwin
relint; CLIPPY_CONF_DIR=.github/clippy-lib RUSTFLAGS="-Dwarnings" cargo clippy --lib --target x86_64-apple-darwin --features "glsl,hlsl,gpu,jit,ffi"
step "clippy: library code on wasm32 (max / min forbidden)"
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
CLIPPY_CONF_DIR=.github/clippy-lib RUSTFLAGS="-Dwarnings" cargo clippy --lib --target wasm32-unknown-unknown --features wasm

step "library clippy configuration (current + canary)"
python3 scripts/clippy_lib_gate.py
step "no max / min hides under an allow of the lint (scratch copy with the allows lifted)"
python3 scripts/test_clippy_lib_hidden_check.py
python3 scripts/clippy_lib_hidden_check.py --features "$LINT_FEATURES"

# Linux / Windows runners are x86_64; arch-gated bodies (SIMD dispatch) lint
# differently there (missing_const_for_fn, dead_code on aarch64-only paths).
step "clippy: strict on x86_64 (Linux / Windows runner arch, default + gpu)"
grep -q x86_64-apple-darwin <<<"$(rustup target list --installed)" || rustup target add x86_64-apple-darwin
relint; RUSTFLAGS="-Dwarnings" cargo clippy --all-targets --target x86_64-apple-darwin --features "glsl,hlsl,gpu,jit,ffi"

step "clippy: feature-gated examples build (gpu / glsl / hlsl / blinkscript / msl / rust)"
RUSTFLAGS="-Dwarnings" cargo build --examples --features "glsl,hlsl,blinkscript,gpu,msl,rust"

step "clippy-strict: mobile/uniffi-wrapper (path dep re-lint)"
relint; (cd mobile/uniffi-wrapper && RUSTFLAGS="-Dwarnings" cargo clippy --lib --all-targets)

step "msrv: cargo +${MSRV} check --lib (default)"
cargo "+${MSRV}" check --lib

step "msrv: cargo +${MSRV} check --lib (docs.rs feature set)"
cargo "+${MSRV}" check --lib --features "$DOCSRS"

step "msrv: cargo +${MSRV} check --lib (asp)"
cargo "+${MSRV}" check --lib --features "asp"

# ffi は 2026-09-30 に ci.yml 側が build -> test に格上げされたのでここからは外し、
# 下の test 群 ("test: ffi + shaders") に移した (ci.yml と逐語対応を保つ)。
step "test job builds: no default / jit / unity / unreal"
cargo build --lib --no-default-features
cargo build --lib --no-default-features --features "jit"
cargo build --lib --no-default-features --features "unity"
cargo build --lib --no-default-features --features "unreal"

step "wasm: build (wasm feature, wasm32 target)"
grep -q wasm32-unknown-unknown <<<"$(rustup target list --installed)" || rustup target add wasm32-unknown-unknown
cargo build --lib --no-default-features --features wasm --target wasm32-unknown-unknown
cargo build --lib --no-default-features --features wasm

step "vrchat-host: 7 sample C# colliders vs alice_sdf goldens (dotnet)"
scripts/vrchat-host-parity.sh

# The engine itself (BuildPlugin + automation tests) only runs on the
# self-hosted ue5 runner (scripts/unreal-ue5-ci.ps1); this is the part of
# the Unreal contract that needs no Unreal.
step "unreal-abi: plugin header == include/alice_sdf.h, prototypes ⇔ cdylib exports, uplugin, shader includes, generated corpus"
scripts/unreal-abi-check.sh

step "doc: cargo doc --lib --no-deps (RUSTDOCFLAGS=-Dwarnings), default + docs.rs set + texture-fit"
RUSTDOCFLAGS="-Dwarnings" cargo doc --lib --no-deps
RUSTDOCFLAGS="-Dwarnings" cargo doc --lib --no-deps --features "$DOCSRS,texture-fit"

step "bench: cargo bench --no-run"
cargo bench --no-run

# ── security-audit.yml ────────────────────────────────────────────────────

step "semver-checks.yml / semver-checks: semver gate (tests)"
python3 scripts/test_semver_gate.py

step "semver-checks.yml / semver-checks: semver gate (latest crates.io release, every consumer feature set)"
python3 scripts/semver_gate.py --config .github/semver-gate.toml --target-dir "${CARGO_TARGET_DIR:-target}/semver"

step "deny: cargo deny --all-features check all"
cargo deny --all-features check all

step "machete: unused dependencies"
cargo machete

step "package: package integrity tests (security-audit.yml package job)"
python3 scripts/test_package_integrity.py
python3 scripts/test_alice_siblings_check.py
python3 scripts/test_id_move_check.py
python3 scripts/test_lock_sources_check.py
python3 scripts/lock_sources_check.py
python3 scripts/test_upstream_previous_ids_check.py
python3 scripts/upstream_previous_ids_check.py

step "stub-guard: todo! / unimplemented! / panic!(STUB) / dbg!() in src/"
hits=$(grep -rnE 'todo!\(|unimplemented!\(|panic!\([^)]*STUB' src/ --include="*.rs" --exclude-dir=bin || true)
if [ -n "$hits" ]; then echo "$hits"; echo "stub in src/ (production path)" >&2; exit 1; fi
hits=$(grep -rn 'dbg!(' src/ --include="*.rs" || true)
if [ -n "$hits" ]; then echo "$hits"; echo "dbg!() in src/" >&2; exit 1; fi

step "stub-guard: platform libm / mul_add in the evaluator and law directories (security-audit.yml, 3.1.0)"
python3 scripts/test_det_math_guard.py
python3 scripts/det_math_guard.py

step "stub-guard: raw Interval { lo, hi } bypassing the outward rounding (security-audit.yml, 4.0.1)"
python3 scripts/interval_outward_guard.py

step "stub-guard: tests/ の extern 宣言 ⇔ src/ffi の export (順序付き型列)"
# unreal-abi-check.sh step 2a は header / C# ⇔ export を見るので、tests/ の
# extern "C" 宣言は第 3 の宣言箇所として無検査だった。引数順の誤りは SysV
# (macOS / Linux) では整数と浮動小数でレジスタバンクが分かれ独立に採番される
# ため値が正しいレジスタに着いて通り、Microsoft x64 は位置でスロットを決める
# ので落ちる (2026-09-30 run 36680136653 が Windows だけ red)。戻り値の型も比べる。
python3 scripts/test_abi_decl_check.py
python3 scripts/abi_decl_check.py

# ── fuzz.yml (build only; the replay needs the nightly fuzz build) ────────

step "fuzz: cargo +nightly fuzz build (all targets)"
if cargo +nightly fuzz --version >/dev/null 2>&1; then
  (cd fuzz && cargo +nightly fuzz build)
else
  echo "skip: cargo +nightly fuzz not installed (cargo +nightly install cargo-fuzz)" >&2
fi

# --quick でも最低限の test は走らせる (2026-09-30)。それまでの --quick は
# test 群の手前で exit していたため、pre-push hook が走らせる gate が
# `cargo test` を 1 本も実行していなかった。default feature の --lib だけなら
# 数十秒で済み、「push 前に何も test していない」状態を避けられる。
if [[ $quick -eq 1 ]]; then
  step "test: cargo test --lib (--quick でも走らせる最小限)"
  cargo test --lib
  # the scip job (reach ledger and L0 ratchet) whenever one of its inputs differs from origin/main;
  # scripts/scip_scope.sh decides and says why when it skips
  if scope=$(scripts/scip_scope.sh); then  # local-only: decides from the local tree whether the scip step is needed
    step "scip: $scope"
    scip_reach_step 1
  else
    echo "skip scip reach (${scope#skip: })"
  fi
  echo
  echo "preflight --quick OK"
  echo "  RAN     : fmt / clippy / MSRV / feature builds / wasm target / fuzz build / cargo test --lib"
  echo "            (+ scip reach when a scip input differs from origin/main)"
  echo "  NOT RUN : cargo test --tests (integration), feature-gated oracles (svo / texture-fit /"
  echo "            jit parity / MSL), ffi + shaders, doctests, bridges, aaa, release wasm, cargo audit,"
  echo "            stack budget (release / wasm32)"
  echo "  => この green は「integration / oracle が通った」ことを意味しない。"
  echo "     それらを確認するには --quick を外して実行する。"
  exit 0
fi

# ── ci.yml test matrix (host = macOS ARM64 lane) ──────────────────────────

step "test: cargo test --lib"
cargo test --lib

step "test: cargo test --lib --features glsl,hlsl,gpu,gpu-mesh,texture-fit (shader transpilers + texture-fit + GPU lib tests, GPU tests counted)"
cargo test --lib --features "glsl,hlsl,gpu,gpu-mesh,texture-fit" -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-lib-gpu.log"
case "$(uname -s)" in
  Darwin) exp="--ran 1 --skipped 0" ;;
  *) exp="--ran 0 --skipped 0" ;;
esac
# shellcheck disable=SC2086
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-lib-gpu.log" $exp  || true  # measuring run: the counts are set from its log

step "test: cargo fetch --locked (the offline metadata lookup of the metal guard test)"
cargo fetch --locked

step "test: cargo test --tests (integration)"
cargo test --tests

step "stack-budget: tree walkers' stack per level in native debug / release and wasm32 release (ci.yml stack-budget)"
scripts/stack_budget.sh

step "test: goldens and the semantics identifier, counted (G4 / G6)"
for spec in test_det_golden:4 sdf_semantics_id:4; do
  name=${spec%%:*}
  cargo test --test "$name" 2>&1 | tee "${CARGO_TARGET_DIR:-target}/counted-$name.log"
  python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/counted-$name.log" --min "${spec#*:}" --what "$name"
done

step "test: feature-gated oracles (svo / texture-fit)"
cargo test --features "svo,texture-fit" --test test_svo_query_oracle --test test_texture_fit_oracle

step "test: the examples' whole text carries the semantics identifier (ci.yml と対、5 件未満で fail)"
cargo test --features "msl,glsl,hlsl,blinkscript,rust" --test test_g8_example_text 2>&1 | tee "${TMPDIR:-/tmp}/sdf-g8-example-text.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-g8-example-text.log" --min 5 --what "example text provenance tests"

step "test: min/max signed-zero Law parity (tree / SIMD / JIT / SVO)"
cargo test --features "jit,svo" --test test_minmax_signed_zero_probe

step "test: HexPrism hex_radius is the apothem on every backend (ci.yml と対、3 件未満で fail)"
cargo test --features "jit,glsl,hlsl,gpu" --test test_hex_prism_apothem 2>&1 | tee "${TMPDIR:-/tmp}/sdf-hex-prism-apothem.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-hex-prism-apothem.log" --min 3 --what "hex prism apothem tests"

step "test: provenance of the Nanite HLSL material (ci.yml の test job と対、1 件未満で fail)"
cargo test --features hlsl --test test_provenance nanite_hlsl_material 2>&1 | tee "${CARGO_TARGET_DIR:-target}/provenance-hlsl.log"
python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/provenance-hlsl.log" --min 1 --what "Nanite HLSL material provenance tests (hlsl)"

step "test: provenance of the SVO chunk (ci.yml の test job と対、3 件未満で fail)"
cargo test --features svo --test test_provenance svo_chunk 2>&1 | tee "${CARGO_TARGET_DIR:-target}/provenance-svo.log"
python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/provenance-svo.log" --min 3 --what "SVO chunk provenance tests (svo)"

step "test: svo-gated lib tests of the unordered map (min_key_by, count >= 2)"
cargo test --lib --features svo unordered::tests:: 2>&1 | tee "${CARGO_TARGET_DIR:-target}/unordered-svo.log"
python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/unordered-svo.log" --min 2 --what "unordered map lib tests (svo)"

# JIT の parity arm は `#[cfg(feature = "jit")]` なので default の
# `cargo test --tests` では compile されない (2026-09-30 実測、CI でも一度も
# 走っていなかった)。test 本数では退行が見えない (relaxed_tracing だけ 8 -> 9、
# det_parity / evaluator_opcode_parity は本数不変で中の比較 arm だけ消える)。
step "test: JIT parity oracles (tree evaluator vs JitCompiledSdf / JitSimdSdf)"
cargo test --features jit \
  --test test_det_parity \
  --test test_evaluator_opcode_parity \
  --test test_relaxed_tracing \
  --test test_raycast_oracle \
  --test test_round_tie_parity \
  --test test_jit_dynamic_oracle \
  --test test_law_nan_operands \
  --test test_repeat_finite_copies

# file 先頭が `#![cfg(feature = …)]` の oracle (default の --tests では 0 本、ci.yml と対)
step "test: physics bridge determinism oracle"
cargo test --features physics --test test_physics_bridge_determinism

step "test: live SDF oracle (physics、ci.yml と対)"
cargo test --features physics --test test_live_sdf_oracle --test test_live_sdf_closed_loop

step "det-math is one version with physics, and the JIT matches it"
n=$(cargo tree --features "jit,physics" -i alice-det-math -e normal --prefix none | grep -cE '^alice-det-math v')
[ "$n" -eq 1 ] || { echo "alice-det-math versions with jit,physics: $n"; cargo tree --features "jit,physics" -i alice-det-math -e normal; exit 1; }
cargo test --features "jit,physics" --test test_det_parity --test test_jit_sincos_det --test test_det_near_zero_parity

step "test: NPR shader validation (glsl + gpu、naga のみで GPU adapter 不要)"
cargo test --features "glsl,gpu" --test npr_shader_validate
step "test: the transpiler's GLSL on the CPU through the shim (ci.yml と対、7 件未満で fail)"
ALICE_SDF_REQUIRE_CXX=1 cargo test --features glsl --test test_glsl_cpu_shim 2>&1 | tee "${CARGO_TARGET_DIR:-target}/glsl-cpu-shim.log"
python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/glsl-cpu-shim.log" --min 7 --what "GLSL CPU shim tests"

step "test: Rust source emit oracle (rustc で compile した出力 vs eval_compiled、ci.yml と対)"
cargo test --features rust --test test_rust_transpiler_oracle

step "test: SdfNode × backend の対応表 (docs/node-support.md と突合、jit + msl + glsl + hlsl + rust)"
cargo test --features jit,msl,rust,glsl,hlsl --test test_node_backend_matrix --test test_repeat_finite_copies

step "test: shader text has no fused multiply-add (msl + glsl + hlsl + blinkscript、ci.yml と対)"
cargo test --features msl,glsl,hlsl,blinkscript --test test_shader_no_fused_multiply_add

step "test: deep and wide trees through WGSL / GLSL / HLSL, output SHA-256 vs recorded list (gpu + glsl + hlsl、ci.yml と対)"
cargo test --features gpu,glsl,hlsl --test transpile_deep_tree --test transpile_deep_nest

step "test: HLSL / BlinkScript value parity + exports + round-tie hlsl arm (ci.yml の HLSL step と対)"
ALICE_SDF_REQUIRE_CXX=1 cargo test --features "hlsl,blinkscript" --test test_hlsl_blinkscript_parity \
  --test test_hlsl_export_oracle --test test_round_tie_parity --test test_shader_precise_temporaries

# HLSL の全出力を DirectX Shader Compiler で compile する gate (hlsl-dxc.yml と対)
# macOS 向けの公式 dxc は無いので、dxc が無い host では skip を明示して出す
# (test 自体も skip で green になるので、ここで出さないと空振りが見えない)
if command -v "${ALICE_SDF_DXC:-dxc}" >/dev/null 2>&1; then
  step "test: HLSL outputs compiled by dxc (hlsl-dxc.yml と対)"
  ALICE_SDF_REQUIRE_DXC=1 cargo test --features hlsl --test test_hlsl_dxc_compile -- --nocapture
else
  echo "PREFLIGHT-SKIP: HLSL dxc compile gate: no dxc on this host, checked by hlsl-dxc.yml"
  step "SKIPPED: HLSL dxc compile gate (dxc が無い、ALICE_SDF_DXC で指定可) — 0 件 compile、CI の hlsl-dxc.yml が検査する"
fi
# GLSL の全出力を glslang で SPIR-V にし、ALICE_PRECISE が NoContraction になることを確かめる (hlsl-dxc.yml の glslang の step と対)
if command -v "${ALICE_SDF_GLSLANG:-glslang}" >/dev/null 2>&1; then
  step "test: GLSL outputs compiled by glslang, NoContraction (hlsl-dxc.yml と対)"
  ALICE_SDF_REQUIRE_GLSLANG=1 cargo test --features glsl --test test_glsl_glslang_precise -- --nocapture
else
  echo "PREFLIGHT-SKIP: GLSL glslang gate: no glslang on this host, checked by hlsl-dxc.yml"
  step "SKIPPED: GLSL glslang gate (glslang が無い、ALICE_SDF_GLSLANG で指定可) — 0 件 compile、CI の hlsl-dxc.yml が検査する"
fi

step "test: ffi + shaders (src/ffi の unit test 15 本、ci.yml と対)"
cargo test --lib --features "ffi,hlsl,glsl"

# MSL は WGSL emit を naga で翻訳したもの (compiled::msl)。翻訳と binding map の
# 誤りはこの oracle でしか出ない。Metal runtime compiler を使うので Xcode の
# Metal Toolchain component は不要。Linux / Windows には Metal が無いので skip。
if [ "$(uname -s)" = "Darwin" ]; then
  step "test: MSL -> Metal oracle (corpus compile + CPU parity, macOS のみ)"
  ALICE_SDF_REQUIRE_METAL=1 cargo test --features msl --test test_msl_metal_oracle -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-msl-metal.log"
  python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-msl-metal.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
  step "test: update_params on the Metal engine (msl、ci.yml の macOS step と対)"
  ALICE_SDF_REQUIRE_GPU=1 cargo test --features msl --test test_gpu_dynamic_shape -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-dynamic-shape-metal.log"
  python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-dynamic-shape-metal.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
  step "test: shader text semantics identifier (msl、ci.yml の macOS step と対、9 件未満で fail)"
  cargo test --features msl --test test_shader_text_provenance -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-shader-text-provenance-msl.log"
  python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-shader-text-provenance-msl.log" --min 13 --what "shader text provenance tests (msl)"
  python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-shader-text-provenance-msl.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
  step "test: GpuEvaluator on Metal does not fuse a multiply-add (msl、ci.yml の macOS step と対、走った件数 0 で fail)"
  ALICE_SDF_REQUIRE_METAL=1 cargo test --features msl --test test_gpu_fma_contraction -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-gpu-fma.log"
  python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-gpu-fma.log" --min 1 --what "GpuEvaluator fma contraction tests (msl, Metal)"
  python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-gpu-fma.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
  step "test: GLSL const and variable arrays agree on a loft (Metal、ci.yml の macOS step と対、走った件数 0 で fail)"
  ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl" --test test_glsl_array_form const_and_variable_arrays_agree_on_a_loft -- --ignored --exact --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-glsl-const-loft.log"
  python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-glsl-const-loft.log" --min 1 --what "GLSL const and variable arrays on a loft (Metal)"
  python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-glsl-const-loft.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
  step "test: WGSL chunk ulp rule (Metal、ci.yml の macOS step と対、2 件未満か行が無ければ fail)"
  ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_wgsl_chunk_ulp -- --ignored --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-wgsl-chunk-ulp.log"
  python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-wgsl-chunk-ulp.log" --min 2 --what "WGSL chunk ulp rule (Metal)"
  python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-wgsl-chunk-ulp.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
  grep -q "loft_faded: max |gpu - cpu| " "${TMPDIR:-/tmp}/sdf-wgsl-chunk-ulp.log"
  grep -q "height map 300 x 300: max |gpu - cpu| " "${TMPDIR:-/tmp}/sdf-wgsl-chunk-ulp.log"
else
  step "skip: MSL -> Metal oracle (Metal は macOS のみ)"
fi

step "test: cargo test --doc"
cargo test --doc

step "test: doctests, GpuEvalFuture lifetime (compile_fail, gpu feature)"
cargo test --doc --features gpu GpuEvalFuture 2>&1 | tee /tmp/alice-sdf-doc-gpu.$$.log
doc_rc=0
python3 scripts/libtest_count.py /tmp/alice-sdf-doc-gpu.$$.log --min 2 --what "GpuEvalFuture doctests" || doc_rc=$?
rm -f /tmp/alice-sdf-doc-gpu.$$.log
[ "$doc_rc" -eq 0 ] || exit "$doc_rc"

step "test: bridges (lib, no default)"
cargo test --lib --no-default-features --features "$BRIDGES"
relint; RUSTFLAGS="-Dwarnings" cargo clippy --lib --features "$BRIDGES"

step "test: bridge oracles (ci.yml の bridges job の bridge oracles と対)"
cargo test --features "$BRIDGES,gpu" --test test_codec_bridge_oracle --test test_asp_bridge_oracle --test test_g8_tree_text \
  --test test_sdf_eval_cache_oracle --test test_sim_bridge_oracle --test test_bincode1_fixtures -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-bridges.log"
case "$(uname -s)" in
  Darwin) exp="--ran 1 --skipped 0" ;;
  *) exp="--ran 0 --skipped 0" ;;
esac
# shellcheck disable=SC2086
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-bridges.log" $exp  || true  # measuring run: the counts are set from its log

step "test: RepeatCells oracle (asp + glsl + hlsl + gpu、ci.yml の bridges job と対)"
cargo test --features "asp,glsl,hlsl,gpu" --test test_repeat_cells_oracle

step "test: AAA meta"
cargo test --lib --no-default-features --features "aaa"

step "test: aaa integration oracles (ci.yml の Test (integration, analytic oracles — aaa) と対)"
cargo test --features "aaa,image,codec,texture-fit" --test test_gi_volume_oracle --test test_terrain_destruction_oracle \
  --test test_svo_api_oracle --test test_volume_api_oracle --test test_terrain_api_oracle \
  --test test_gi_api_oracle --test test_destruction_api_oracle --test test_provenance -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-aaa-oracles.log"
case "$(uname -s)" in
  Darwin) exp="--ran 1 --skipped 0" ;;
  *) exp="--ran 0 --skipped 0" ;;
esac
# shellcheck disable=SC2086
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-aaa-oracles.log" $exp  || true  # measuring run: the counts are set from its log

step "test: openvdb"
cargo build --lib --no-default-features --features openvdb
cargo test --lib --no-default-features --features openvdb vdb

step "test: io format oracle の openvdb + hlsl arm (ci.yml の openvdb job と対)"
cargo test --features "hlsl,openvdb" --test test_io_format_oracle
step "test: provenance of the ALICE-VDB grid (ci.yml の openvdb job と対、3 件未満で fail)"
cargo test --features openvdb --test test_provenance alice_vdb 2>&1 | tee "${CARGO_TARGET_DIR:-target}/provenance-vdb.log"
python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/provenance-vdb.log" --min 3 --what "ALICE-VDB provenance tests (openvdb)"

step "test: .abc against the Alembic library (ci.yml の alembic-oracle job と対、3 件未満で fail、library が無ければ PREFLIGHT-SKIP 行)"
abc_inc=""
for d in /usr/include /opt/homebrew/include /usr/local/include; do
  [ -f "$d/Alembic/Abc/All.h" ] && abc_inc=$d && break
done
python3 scripts/test_alembic_library_check.py
if [ -n "$abc_inc" ]; then
  # the release the CI job builds (tests/oracle/alembic-library.txt); a local library may carry HDF5 too
  python3 scripts/alembic_library_check.py "$abc_inc"
  abc_out="${CARGO_TARGET_DIR:-target}/alembic-oracle"
  mkdir -p "$abc_out"
  for n in alembic_reader alembic_refwriter; do
    c++ -std=c++17 -O1 -I"$abc_inc" -I"$abc_inc/Imath" "tests/oracle/$n.cpp" -L"${abc_inc%/include}/lib" -lAlembic -o "$abc_out/$n"
  done
  ALICE_SDF_ALEMBIC_READER="$abc_out/alembic_reader" ALICE_SDF_ALEMBIC_REFWRITER="$abc_out/alembic_refwriter" \
    cargo test --test test_alembic_oracle -- --ignored 2>&1 | tee "$abc_out/alembic-oracle.log"
  python3 scripts/libtest_count.py "$abc_out/alembic-oracle.log" --min 3 --what "Alembic oracle tests"
else
  echo "PREFLIGHT-SKIP: Alembic oracle: no Alembic headers (brew alembic, or a build of tests/oracle/alembic-library.txt), checked by the alembic-oracle CI job"
fi

step "gpu-parity: GPU <-> CPU law parity, shader validation, GPU marching cubes (Metal here, lavapipe in CI)"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl,gpu-mesh,texture-fit" \
  --test test_gpu_law_parity --test test_gpu_workgroup_size --test test_gpu_noise_parity --test test_round_tie_parity \
  --test test_transpiler_naga_validate --test noise_shader_validate --test test_mesh_orientation --test test_mc_shared_vertex_oracle \
  --test test_texture_shader_gpu_parity --test test_npr_bytecode_gpu_parity --test test_instanced_wgsl_gpu_parity --test sdf2d_wgsl_oracle --test test_grid_warp_oracle \
  --test test_gpu_eval_api_oracle --test test_glsl_export_oracle --test test_soft_shadow_glsl_parity --test test_shader_precise_temporaries \
  --test test_rest_point --test test_node_data_gpu_parity --test test_union_bound_oracle --test test_gpu_lifecycle_oracle --test test_one_call_site \
  -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-gpu-law-parity.log"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-gpu-law-parity.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log

step "gpu-parity: sheet field GPU tests, each with its own count (ci.yml の Sheet field GPU tests と対)"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_band -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_band.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_band.log" --min 4 --what test_sheet_field_band
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_gpu_parity -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_gpu_parity.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_gpu_parity.log" --min 4 --what test_sheet_field_gpu_parity
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_rim -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_rim.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_rim.log" --min 4 --what test_sheet_field_rim
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_attr_normal -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_attr_normal.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_attr_normal.log" --min 3 --what test_sheet_field_attr_normal
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_decided -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_decided.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_decided.log" --min 4 --what test_sheet_field_decided
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_coarse_attr -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_coarse_attr.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_coarse_attr.log" --min 5 --what test_sheet_field_coarse_attr
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_dispatch -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_dispatch.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_dispatch.log" --min 9 --what test_sheet_field_dispatch
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_dispatch_abandon -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_dispatch_abandon.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_dispatch_abandon.log" --min 1 --what test_sheet_field_dispatch_abandon
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_graze -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_graze.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_graze.log" --min 1 --what test_sheet_field_graze
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_graze_budget -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_graze_budget.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_graze_budget.log" --min 1 --what test_sheet_field_graze_budget
grep -E '^compared [1-9][0-9]* rays of 32,' "${TMPDIR:-/tmp}/sdf-test_sheet_field_graze_budget.log"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_resume -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_resume.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_resume.log" --min 3 --what test_sheet_field_resume
cargo test --features gpu --test test_sheet_field_speed_source -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_speed_source.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_speed_source.log" --min 1 --what test_sheet_field_speed_source
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_kink -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_kink.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_kink.log" --min 8 --what test_sheet_field_kink
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_live_bound -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_live_bound.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_live_bound.log" --min 3 --what test_sheet_field_live_bound
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_masked_bound -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_masked_bound.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_masked_bound.log" --min 2 --what test_sheet_field_masked_bound
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_masked_floor -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_masked_floor.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_masked_floor.log" --min 1 --what test_sheet_field_masked_floor
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_stream -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_stream.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_stream.log" --min 9 --what test_sheet_field_stream
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_stairs_contract -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_stairs_contract.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_stairs_contract.log" --min 6 --what test_stairs_contract
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test test_sheet_field_work_budget -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sheet_field_work_budget.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sheet_field_work_budget.log" --min 3 --what test_sheet_field_work_budget
# gpu test files otherwise run only where a device may be absent (ci.yml の同名 step と対)
ALICE_SDF_REQUIRE_GPU=1 cargo test --features glsl,gpu --test npr_shader_validate -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-npr_shader_validate.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-npr_shader_validate.log" --min 21 --what npr_shader_validate
ALICE_SDF_REQUIRE_GPU=1 cargo test --features jit,glsl,hlsl,gpu --test test_hex_prism_apothem -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_hex_prism_apothem.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_hex_prism_apothem.log" --min 3 --what test_hex_prism_apothem
ALICE_SDF_REQUIRE_GPU=1 cargo test --features jit,glsl,hlsl,gpu --test test_node_backend_matrix -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_node_backend_matrix.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_node_backend_matrix.log" --min 8 --what test_node_backend_matrix
ALICE_SDF_REQUIRE_GPU=1 cargo test --features jit,glsl,hlsl,gpu --test test_repeat_finite_copies -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_repeat_finite_copies.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_repeat_finite_copies.log" --min 10 --what test_repeat_finite_copies
ALICE_SDF_REQUIRE_GPU=1 cargo test --features glsl,hlsl,gpu --test test_shader_no_fused_multiply_add -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_shader_no_fused_multiply_add.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_shader_no_fused_multiply_add.log" --min 5 --what test_shader_no_fused_multiply_add
ALICE_SDF_REQUIRE_GPU=1 cargo test --features physics,gpu --test test_sim_bridge_oracle -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_sim_bridge_oracle.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_sim_bridge_oracle.log" --min 7 --what test_sim_bridge_oracle
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_sim_bridge_oracle.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu,glsl,hlsl --test transpile_deep_nest -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-transpile_deep_nest.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-transpile_deep_nest.log" --min 5 --what transpile_deep_nest
ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu,glsl,hlsl --test transpile_deep_tree -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-transpile_deep_tree.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-transpile_deep_tree.log" --min 2 --what transpile_deep_tree

step "gpu-parity: module arrays fit SPIR-V instructions (ci.yml の同名 step と対、3 件未満で fail、spirv-val が無ければ PREFLIGHT-SKIP 行)"
spv_dir="${CARGO_TARGET_DIR:-target}/spirv-modules"
rm -rf "$spv_dir"; mkdir -p "$spv_dir"
ALICE_SDF_SPIRV_DIR="$spv_dir" ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl" --test test_module_array_chunks -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_module_array_chunks.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_module_array_chunks.log" --min 3 --what "test_module_array_chunks"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_module_array_chunks.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
if command -v spirv-val >/dev/null; then
  n=0
  for f in "$spv_dir"/*.spv; do [ -e "$f" ] || continue; spirv-val "$f"; n=$((n + 1)); done
  [ "$n" -ge 2 ] || { echo "spirv-val checked $n modules, expected 2"; exit 1; }
else
  echo "PREFLIGHT-SKIP: spirv-val: not installed here (brew install spirv-tools), run on every module by the lavapipe CI lane"
fi

step "gpu-parity: WGSL array constructors within the spec limit (ci.yml の同名 step と対、2 件未満で fail、ulp の比較は macOS の step)"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu" --test test_wgsl_array_constructor_limit -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_wgsl_array_constructor_limit.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_wgsl_array_constructor_limit.log" --min 2 --what "test_wgsl_array_constructor_limit"
grep -q "array constructors: [1-9]" "${TMPDIR:-/tmp}/sdf-test_wgsl_array_constructor_limit.log"

step "gpu-parity: polygon / section stack shader oracles (ci.yml の同名 step と対、file ごとに件数未満で fail)"
python3 scripts/test_peak_rss.py
cargo build --tests --features "gpu,glsl,hlsl"
ALICE_SDF_REQUIRE_GPU=1 python3 scripts/peak_rss.py --max-mib 3072 --what "test_polygon_2d_general_oracle" -- cargo test --features "gpu,glsl,hlsl" --test test_polygon_2d_general_oracle -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_polygon_2d_general_oracle.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_polygon_2d_general_oracle.log" --min 11 --what "test_polygon_2d_general_oracle"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_polygon_2d_general_oracle.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl,hlsl" --test test_section_stack_shader_oracle -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_section_stack_shader_oracle.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_section_stack_shader_oracle.log" --min 4 --what "test_section_stack_shader_oracle"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_section_stack_shader_oracle.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl,hlsl" --test test_smooth_stack_shader -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_smooth_stack_shader.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_smooth_stack_shader.log" --min 4 --what "test_smooth_stack_shader"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_smooth_stack_shader.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
ALICE_SDF_REQUIRE_GPU=1 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo test --release --features "gpu,glsl,hlsl" --test test_shader_data_bounds -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_shader_data_bounds.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_shader_data_bounds.log" --min 8 --what "test_shader_data_bounds"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_shader_data_bounds.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl,hlsl" --test test_shader_minimal_trees -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_shader_minimal_trees.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_shader_minimal_trees.log" --min 3 --what "test_shader_minimal_trees"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_shader_minimal_trees.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
cargo test --no-run --features "gpu,glsl,hlsl" --test test_gpu_dynamic_shape
ALICE_SDF_REQUIRE_GPU=1 python3 scripts/peak_rss.py --max-mib 3072 --what "test_gpu_dynamic_shape" -- cargo test --features "gpu,glsl,hlsl" --test test_gpu_dynamic_shape -- --nocapture --test-threads=1 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_gpu_dynamic_shape.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_gpu_dynamic_shape.log" --min 2 --what "test_gpu_dynamic_shape"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_gpu_dynamic_shape.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
cargo test --no-run --features "gpu,glsl,hlsl" --test test_gpu_compile_memory
if [ -r /proc/self/status ]; then
  ALICE_SDF_REQUIRE_GPU=1 ALICE_SDF_REQUIRE_COMPILE_MEMORY=1 python3 scripts/peak_rss.py --max-mib 3072 --what "test_gpu_compile_memory" -- cargo test --features "gpu,glsl,hlsl" --test test_gpu_compile_memory -- --nocapture --test-threads=1 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_gpu_compile_memory.log"
  python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_gpu_compile_memory.log" --min 3 --what "test_gpu_compile_memory"
  python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_gpu_compile_memory.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
  grep -q "^looped polygons: " "${TMPDIR:-/tmp}/sdf-test_gpu_compile_memory.log" && grep -q "^per-node polygons: " "${TMPDIR:-/tmp}/sdf-test_gpu_compile_memory.log" && grep -q "^dynamic curve loft: " "${TMPDIR:-/tmp}/sdf-test_gpu_compile_memory.log"
else
  echo "PREFLIGHT-SKIP: test_gpu_compile_memory: no /proc here (the driver may compile in another process), measured by the lavapipe CI lane"
fi
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl,hlsl" --test test_shader_integer_wraps -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_shader_integer_wraps.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_shader_integer_wraps.log" --min 2 --what "test_shader_integer_wraps"
ALICE_SDF_REQUIRE_GPU=1 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo test --release --features "gpu,glsl,hlsl" --test test_shader_read_ranges -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_shader_read_ranges.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_shader_read_ranges.log" --min 2 --what "test_shader_read_ranges"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl,hlsl" --test test_loft_shader_cpu_agreement -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_loft_shader_cpu_agreement.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_loft_shader_cpu_agreement.log" --min 1 --what "test_loft_shader_cpu_agreement"

step "gpu-parity: shader text semantics identifier (gpu, glsl, hlsl, volume, blinkscript, texture-fit、ci.yml の gpu-parity job と対、14 件未満で fail)"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl,hlsl,volume,blinkscript,texture-fit" --test test_shader_text_provenance -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-shader-text-provenance.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-shader-text-provenance.log" --min 14 --what "shader text provenance tests (gpu, glsl, hlsl, volume, blinkscript, texture-fit)"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-shader-text-provenance.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log

step "gpu-parity: GPU readback at volume, GLSL array form, node data in the pipelines (ci.yml の gpu-parity job の 3 step と対)"
ALICE_SDF_REQUIRE_GPU=1 ALICE_SDF_VOLUME_READBACK=1 cargo test --features gpu --test test_gpu_readback_volume -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_gpu_readback_volume.log"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_gpu_readback_volume.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,glsl" --test test_glsl_array_form -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_glsl_array_form.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_glsl_array_form.log" --min 3 --what "test_glsl_array_form"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_glsl_array_form.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "gpu,volume,gpu-mesh" --test test_node_data_pipelines -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_node_data_pipelines.log"
python3 scripts/libtest_count.py "${TMPDIR:-/tmp}/sdf-test_node_data_pipelines.log" --min 7 --what "test_node_data_pipelines"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_node_data_pipelines.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log

step "gpu-parity: GPU unit tests ran, not skipped (ci.yml の GPU unit tests ran と対)"
python3 scripts/test_gpu_test_count.py
ALICE_SDF_REQUIRE_GPU=1 cargo test --lib --features "gpu,gpu-mesh" test_gpu_ -- --nocapture --test-threads=1 2>&1 | tee "${TMPDIR:-/tmp}/sdf-gpu-unit.log"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-gpu-unit.log" --ran 8 --skipped 0

step "gpu-parity: aaa (volume gpu_bake, ci.yml の GPU ↔ CPU parity (aaa — volume gpu_bake) と対)"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "aaa" --test test_gi_volume_oracle --test test_volume_api_oracle -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-gpu-aaa.log"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-gpu-aaa.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log

step "gpu-parity: physics (LiveSdf gpu_mesh、ci.yml の GPU ↔ CPU parity (physics — LiveSdf gpu_mesh) と対)"
ALICE_SDF_REQUIRE_GPU=1 cargo test --features "physics,gpu" --test test_live_sdf_gpu_parity -- --nocapture 2>&1 | tee "${TMPDIR:-/tmp}/sdf-test_live_sdf_gpu_parity.log"
python3 scripts/gpu_test_count.py "${TMPDIR:-/tmp}/sdf-test_live_sdf_gpu_parity.log" --ran 1 --skipped 0  || true  # measuring run: the counts are set from its log

# examples/bake_assets: SDF -> mesh (CPU, and GPU where available) + physics
# manifest, verified from disk, then each corruption in scripts/bake_teeth.sh
# must make verify fail (bake.yml と対、CI は lavapipe で GPU 部分も走らせる)
bake_out=$(mktemp -d)
step "bake: CPU part (examples/bake_assets without gpu-mesh) + teeth"
cargo run -q --example bake_assets -- bake "$bake_out/cpu"
scripts/bake_teeth.sh "$bake_out/cpu"
if [ "$(uname -s)" = "Darwin" ]; then
  step "bake: GPU part (gpu-mesh on Metal) + teeth"
  ALICE_SDF_REQUIRE_GPU=1 cargo run -q --example bake_assets --features gpu-mesh -- bake "$bake_out/gpu"
  ALICE_SDF_REQUIRE_GPU=1 scripts/bake_teeth.sh "$bake_out/gpu" gpu-mesh
else
  echo "PREFLIGHT-SKIP: bake GPU part: no Metal on this host, checked by bake.yml"
  step "SKIPPED: bake GPU part (Metal が無い host) — 0 scene を GPU で mesh 化、CI の bake.yml が lavapipe で検査する"
fi
rm -rf "$bake_out"

step "bevy: bindings/bevy/alice-sdf-bevy build + test"
(cd bindings/bevy/alice-sdf-bevy && cargo build --lib && cargo test --lib)

step "wasm-build: release wasm artifact"
cargo build --release --target wasm32-unknown-unknown --features wasm --no-default-features
test -f target/wasm32-unknown-unknown/release/alice_sdf.wasm

step "python-smoke: maturin develop --features python,openvdb,svo,terrain,destruction + python/tests/smoke.py + vdb_roundtrip.py"
if command -v maturin >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
  venv=$(mktemp -d)/venv
  python3 -m venv "$venv"
  # shellcheck disable=SC1091
  . "$venv/bin/activate"
  pip install --quiet maturin numpy
  maturin develop --features python,openvdb,svo,terrain,destruction
  python python/tests/smoke.py
  python python/tests/vdb_roundtrip.py
  deactivate
else
  echo "skip: maturin / python3 not installed" >&2
fi

step "scip: L0 ratchet + docs/integration-status.md (rust-analyzer SCIP、約 4 分)"
scip_reach_step 0

step "release-profile.yml: goldens and the float environment in the release profile (G4 / G5)"
for spec in test_det_golden:4: test_det_parity:1:jit test_det_near_zero_parity:2:jit test_det_near_zero_probe:3:jit float_environment:2: test_dual_contouring_manifold:6:; do
  name=${spec%%:*}
  rest=${spec#*:}
  min=${rest%%:*}
  feat=${rest#*:}
  cargo test --release --features "$feat" --test "$name" 2>&1 | tee "${CARGO_TARGET_DIR:-target}/release-$name.log"
  python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/release-$name.log" --min "$min" --what "$name (release)"
done
cargo test --release --lib -- law_minmax_signed_zero_table tree_csg_ops_carry_the_law_on_signed_zero 2>&1 | tee "${CARGO_TARGET_DIR:-target}/release-lib-law.log"
python3 scripts/libtest_count.py "${CARGO_TARGET_DIR:-target}/release-lib-law.log" --min 2 --what "Law max / min unit tests (release)"

step "release-profile.yml: effective rustc flags (G14, dynamic)"
python3 scripts/build_flags_check.py -- cargo check --release --lib
python3 scripts/build_flags_check.py -- cargo check --release --lib --no-default-features
python3 scripts/build_flags_check.py -- cargo check --release --lib --features "$LINUX_ALL"

step "audit: lock audit (tests, then every tracked Cargo.lock)"
if command -v cargo-audit >/dev/null 2>&1; then
  LOCK_AUDIT_REQUIRE_TOOL=1 python3 scripts/test_lock_audit.py
  python3 scripts/lock_audit.py
else
  echo "skip: cargo-audit not installed" >&2
fi

echo; echo "preflight OK"
