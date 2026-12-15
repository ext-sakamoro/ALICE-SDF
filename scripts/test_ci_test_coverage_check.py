#!/usr/bin/env python3
"""scripts/ci_test_coverage_check.py の oracle.

検査器が「走っていない feature 付き test を走っていると読む」形の空振りを固定する.
期待値は fixture の構造 (どの file / cfg をどの step が走らせるか) から決まり、検査器を呼んで作らない.

run: python3 scripts/test_ci_test_coverage_check.py
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('ci_test_coverage_check', HERE / 'ci_test_coverage_check.py')
cov = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cov  # dataclass が sys.modules から module を引く
spec.loader.exec_module(cov)

CARGO = '''\
[package]
name = "demo"
version = "0.1.0"

[features]
default = ["cli"]
cli = []
gpu = ["dep:wgpu"]
glsl = []
physics = ["dep:alice-physics"]
volume = []
gi = []
aaa = ["volume", "gi"]
'''

PLAIN = '#[test]\nfn a() {}\n'
GATED_GPU = '#![cfg(feature = "gpu")]\n#[test]\nfn a() {}\n'
GATED_ALL = '#![cfg(all(feature = "glsl", feature = "gpu"))]\n#[test]\nfn a() {}\n'


def workflow(steps: str, on: str = 'on:\n  push:\n    branches: [main]\n', extra_job: str = '',
             require_gpu: bool = True) -> str:
    # the job requires its device by default (the GPU rule is tested on its own below)
    env = '    env:\n      ALICE_SDF_REQUIRE_GPU: "1"\n' if require_gpu else ''
    return on + '\njobs:\n  test:\n    runs-on: ubuntu-latest\n' + env + extra_job + '    steps:\n' + textwrap.indent(
        textwrap.dedent(steps), ' ' * 6)


class Repo:
    def __init__(self, tests: dict[str, str], wf: str | dict[str, str]):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / 'Cargo.toml').write_text(CARGO, encoding='utf-8')
        (root / 'tests').mkdir()
        for name, body in tests.items():
            (root / 'tests' / f'{name}.rs').write_text(body, encoding='utf-8')
        wfd = root / '.github' / 'workflows'
        wfd.mkdir(parents=True)
        for name, body in ({'ci.yml': wf} if isinstance(wf, str) else wf).items():
            (wfd / name).write_text(body, encoding='utf-8')
        self.root = root

    def check(self):
        return cov.check(self.root)

    def close(self):
        self.tmp.cleanup()


class CoverageTest(unittest.TestCase):
    def run_case(self, tests, wf):
        r = Repo(tests, wf)
        self.addCleanup(r.close)
        return r.check()

    def kinds(self, violations):
        return sorted(v.split(':', 1)[0] for v in violations)

    # ---- file 単位

    def test_plain_file_run_by_tests_is_covered(self):
        v, stats = self.run_case({'t': PLAIN}, workflow('- run: cargo test --tests\n'))
        self.assertEqual(v, [])
        self.assertEqual(stats['files'], 1)
        self.assertEqual(stats['invocations'], 1)

    def test_gated_file_under_default_features_is_unrun(self):
        # 実測した形: `cargo test --tests` は default feature なので gpu 付き file は 0 本になる
        v, _ = self.run_case({'g': GATED_GPU}, workflow('- run: cargo test --tests\n'))
        self.assertEqual(self.kinds(v), ['unrun'])
        self.assertIn('tests/g.rs', v[0])

    def test_gated_file_with_feature_and_test_flag_is_covered(self):
        v, _ = self.run_case({'g': GATED_GPU}, workflow('- run: cargo test --features gpu --test g\n'))
        self.assertEqual(v, [])

    def test_all_requires_every_feature(self):
        v, _ = self.run_case({'g': GATED_ALL}, workflow('- run: cargo test --features gpu --test g\n'))
        self.assertEqual(self.kinds(v), ['unrun'])
        v, _ = self.run_case({'g': GATED_ALL}, workflow('- run: cargo test --features "glsl,gpu" --test g\n'))
        self.assertEqual(v, [])

    def test_feature_flag_spellings(self):
        for flag in ('--features=glsl,gpu', '-F "glsl gpu"', '--features glsl --features gpu', '--all-features'):
            with self.subTest(flag=flag):
                v, _ = self.run_case({'g': GATED_ALL}, workflow(f'- run: cargo test {flag} --test g\n'))
                self.assertEqual(v, [])

    def test_meta_feature_is_expanded(self):
        body = '#![cfg(all(feature = "volume", feature = "gi"))]\n#[test]\nfn a() {}\n'
        v, _ = self.run_case({'g': body}, workflow('- run: cargo test --features aaa --test g\n'))
        self.assertEqual(v, [])

    def test_other_test_target_does_not_cover(self):
        v, _ = self.run_case({'g': GATED_GPU, 'h': PLAIN},
                             workflow('- run: cargo test --features gpu --test h\n'))
        self.assertEqual(self.kinds(v), ['unrun'])
        self.assertIn('tests/g.rs', v[0])

    def test_lib_and_doc_only_do_not_cover(self):
        for cmd in ('cargo test --lib --features gpu', 'cargo test --doc --features gpu',
                    'cargo test --bins --features gpu'):
            with self.subTest(cmd=cmd):
                v, _ = self.run_case({'g': GATED_GPU}, workflow(f'- run: {cmd}\n'))
                self.assertEqual(self.kinds(v), ['unrun'])

    def test_no_run_builds_but_does_not_cover(self):
        # measured form: ci.yml's `cargo test --no-run --features gpu --message-format=json` (a build for the
        # slot-guard check) was counted as running every gpu file, so gpu files no step executes passed
        for cmd in ('cargo test --no-run --features gpu --message-format=json',
                    'cargo test --features gpu --test g --no-run'):
            with self.subTest(cmd=cmd):
                v, _ = self.run_case({'g': GATED_GPU}, workflow(f'- run: {cmd}\n'))
                self.assertEqual(self.kinds(v), ['unrun'])
        v, _ = self.run_case({'g': GATED_GPU},
                             workflow('- run: cargo test --no-run --features gpu\n- run: cargo test --features gpu --test g\n'))
        self.assertEqual(v, [])

    # ---- a gpu file must run once where its device must be present

    def test_a_gpu_file_without_a_required_run_is_a_finding(self):
        v, _ = self.run_case({'g': GATED_GPU},
                             workflow('- run: cargo test --features gpu --test g\n', require_gpu=False))
        self.assertEqual(self.kinds(v), ['gpu_unrequired'])
        self.assertIn('tests/g.rs', v[0])

    def test_a_gpu_arm_without_a_required_run_is_a_finding(self):
        body = '#[cfg(feature = "gpu")]\n#[test]\nfn a() {}\n'
        v, _ = self.run_case({'h': body}, workflow('- run: cargo test --features gpu --test h\n', require_gpu=False))
        self.assertEqual(self.kinds(v), ['gpu_unrequired'])

    def test_the_device_requirement_is_read_from_job_step_and_command(self):
        for steps in ('- run: ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test g\n',
                      '- env:\n    ALICE_SDF_REQUIRE_GPU: "1"\n  run: cargo test --features gpu --test g\n',
                      '- env:\n    ALICE_SDF_REQUIRE_METAL: "1"\n  run: cargo test --features gpu --test g\n'):
            with self.subTest(steps=steps):
                v, _ = self.run_case({'g': GATED_GPU}, workflow(steps, require_gpu=False))
                self.assertEqual(v, [])
        v, _ = self.run_case({'g': GATED_GPU},
                             workflow('- run: ALICE_SDF_REQUIRE_GPU=0 cargo test --features gpu --test g\n',
                                      require_gpu=False))
        self.assertEqual(self.kinds(v), ['gpu_unrequired'])

    def test_one_required_run_covers_a_file_also_run_where_it_may_skip(self):
        wf = workflow('- run: cargo test --features gpu --test g\n'
                      '- run: ALICE_SDF_REQUIRE_GPU=1 cargo test --features gpu --test g\n', require_gpu=False)
        v, _ = self.run_case({'g': GATED_GPU}, wf)
        self.assertEqual(v, [])

    def test_a_no_run_build_is_not_a_required_run(self):
        wf = workflow('- run: cargo test --features gpu --test g\n'
                      '- run: ALICE_SDF_REQUIRE_GPU=1 cargo test --no-run --features gpu --test g\n', require_gpu=False)
        v, _ = self.run_case({'g': GATED_GPU}, wf)
        self.assertEqual(self.kinds(v), ['gpu_unrequired'])

    def test_gpu_files_with_no_gpu_run_at_all_fail(self):
        # the gpu arm's feature is not a cargo feature of the package: no step can enable it, the file is reported
        # as unrun; a cfg the checker cannot satisfy would otherwise leave 0 gpu runs without a finding
        body = '#[cfg(feature = "gpu")]\n#[test]\nfn a() {}\n'
        v, stats = self.run_case({'h': body}, workflow('- run: cargo test --test h\n'))
        self.assertEqual(stats['gpu_runs'], 0)
        self.assertTrue(v, "0 gpu runs passed without a finding")

    # ---- the GPU receipt rule: suites that run on a real GPU machine, held at landing

    def receipt_case(self, tests, wf, rule):
        r = Repo(tests, wf)
        self.addCleanup(r.close)
        (r.root / 'scripts').mkdir()
        (r.root / 'scripts' / 'gpu-receipt-suites.txt').write_text(rule, encoding='utf-8')
        return r.check()

    def test_a_suite_in_the_gpu_receipt_rule_counts_as_run_with_its_device(self):
        wf = workflow('- run: cargo test --tests\n')
        v, _ = self.run_case({'g': GATED_GPU}, wf)
        self.assertEqual(self.kinds(v), ['unrun'])          # not run by CI, no rule
        v, stats = self.receipt_case({'g': GATED_GPU}, wf, 'path tests/**\nsuite g 1\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['receipt_suites'], 1)
        body = '#[cfg(feature = "gpu")]\n#[test]\nfn a() {}\n'   # an arm, too
        v, _ = self.receipt_case({'h': body}, workflow('- run: cargo test --test h\n', require_gpu=False),
                                 'path tests/**\nsuite h 1\n')
        self.assertEqual(v, [])

    def test_a_suite_not_in_the_rule_is_still_unrun(self):
        v, _ = self.receipt_case({'g': GATED_GPU, 'k': GATED_GPU}, workflow('- run: cargo test --tests\n'),
                                 'path tests/**\nsuite g 1\n')
        self.assertEqual(self.kinds(v), ['unrun'])
        self.assertIn('tests/k.rs', v[0])

    def test_a_rule_the_receipt_cannot_apply_is_a_finding_and_counts_nothing(self):
        for rule in ('suite g 1\n', 'path tests/**\n', '# none\n', 'path tests/**\nsuite g 0\n',
                     'path tests/**\nsuite g x\n', 'path tests/**\nsuite g 1\nsuite g 2\n',
                     'path tests/**\nsuite nope 1\n', 'path tests/**\nsuites g 1\n'):
            with self.subTest(rule=rule):
                v, _ = self.receipt_case({'g': GATED_GPU}, workflow('- run: cargo test --tests\n'), rule)
                self.assertIn('gpu_receipt_rule', self.kinds(v))
                self.assertIn('unrun', self.kinds(v))      # a broken rule covers nothing

    def test_no_target_flag_runs_every_test_file(self):
        v, _ = self.run_case({'g': GATED_GPU}, workflow('- run: cargo test --features gpu\n'))
        self.assertEqual(v, [])

    def test_harness_args_after_double_dash_are_ignored(self):
        v, _ = self.run_case({'g': GATED_GPU},
                             workflow('- run: cargo test --test g -- --features gpu --nocapture\n'))
        self.assertEqual(self.kinds(v), ['unrun'])

    def test_no_default_features_drops_default(self):
        body = '#![cfg(feature = "cli")]\n#[test]\nfn a() {}\n'
        v, _ = self.run_case({'g': body}, workflow('- run: cargo test --no-default-features --tests\n'))
        self.assertEqual(self.kinds(v), ['unrun'])
        v, _ = self.run_case({'g': body}, workflow('- run: cargo test --tests\n'))
        self.assertEqual(v, [])

    # ---- 別 package / 別 directory

    def test_step_working_directory_does_not_cover(self):
        # 実物: mobile/uniffi-wrapper で `cargo test --tests` が走る step がある
        steps = ('- run: cargo test --tests\n'
                 '- working-directory: sub\n  run: cargo test --tests --features gpu\n')
        v, _ = self.run_case({'g': GATED_GPU}, workflow(steps))
        self.assertEqual(self.kinds(v), ['unrun'])

    def test_job_default_working_directory_does_not_cover(self):
        extra = '    defaults:\n      run:\n        working-directory: sub\n'
        wf = {'ci.yml': workflow('- run: cargo test --tests\n'),
              'sub.yml': workflow('- run: cargo test --features gpu --test g\n', extra_job=extra)}
        v, stats = self.run_case({'g': GATED_GPU}, wf)
        self.assertEqual(self.kinds(v), ['unrun'])
        self.assertEqual(stats['invocations'], 1)

    def test_other_package_does_not_cover(self):
        for cmd in ('cargo test -p other --features gpu --test g',
                    'cargo test --manifest-path sub/Cargo.toml --features gpu --test g'):
            with self.subTest(cmd=cmd):
                v, _ = self.run_case({'g': GATED_GPU}, workflow(f'- run: {cmd}\n'))
                self.assertEqual(self.kinds(v), ['unrun'])
        v, _ = self.run_case({'g': GATED_GPU}, workflow('- run: cargo test -p demo --features gpu --test g\n'))
        self.assertEqual(v, [])

    # ---- run の書き方

    def test_folded_block_scalar(self):
        # 実物: gpu-parity job の `run: >` で --test を複数行に分けて書いている
        steps = '- name: gpu\n  run: >\n    cargo test --features "gpu"\n    --test g\n    -- --nocapture\n'
        v, _ = self.run_case({'g': GATED_GPU}, workflow(steps))
        self.assertEqual(v, [])

    def test_literal_block_with_continuation_and_chain(self):
        steps = ('- run: |\n    set -e\n    cargo build\n'
                 '    cargo test \\\n      --features gpu \\\n      --test g\n')
        v, _ = self.run_case({'g': GATED_GPU}, workflow(steps))
        self.assertEqual(v, [])
        v, _ = self.run_case({'g': GATED_GPU}, workflow('- run: cargo build && cargo test --features gpu --test g\n'))
        self.assertEqual(v, [])

    def test_workflow_not_on_push_or_pr_is_ignored(self):
        wf = workflow('- run: cargo test --features gpu --test g\n', on='on:\n  workflow_dispatch:\n')
        v, stats = self.run_case({'g': GATED_GPU}, {'ci.yml': workflow('- run: cargo test --tests\n'), 'manual.yml': wf})
        self.assertEqual(self.kinds(v), ['unrun'])
        self.assertEqual(stats['invocations'], 1)

    # ---- 関数単位の cfg

    def test_item_cfg_needs_its_own_feature(self):
        body = PLAIN + '#[cfg(feature = "gpu")]\n#[test]\nfn b() {}\n'
        v, _ = self.run_case({'t': body}, workflow('- run: cargo test --tests\n'))
        self.assertEqual(self.kinds(v), ['unrun_item'])
        self.assertIn('tests/t.rs:3', v[0])
        v, _ = self.run_case({'t': body}, workflow('- run: cargo test --tests\n- run: cargo test --features gpu --test t\n'))
        self.assertEqual(v, [])

    def test_item_cfg_not_feature_is_covered_by_default(self):
        body = PLAIN + '#[cfg(not(feature = "gpu"))]\n#[test]\nfn b() {}\n'
        v, _ = self.run_case({'t': body}, workflow('- run: cargo test --tests\n'))
        self.assertEqual(v, [])

    def test_item_cfg_without_feature_is_not_checked(self):
        body = PLAIN + '#[cfg(target_os = "macos")]\n#[test]\nfn b() {}\n#[cfg(test)]\nmod m {}\n'
        v, stats = self.run_case({'t': body}, workflow('- run: cargo test --tests\n'))
        self.assertEqual(v, [])
        self.assertEqual(stats['cfgs'], 0)

    def test_item_cfg_combined_with_file_cfg(self):
        body = GATED_GPU + '#[cfg(feature = "glsl")]\n#[test]\nfn b() {}\n'
        wf = workflow('- run: cargo test --features gpu --test g\n- run: cargo test --features glsl --test g\n')
        v, _ = self.run_case({'g': body}, wf)
        self.assertEqual(self.kinds(v), ['unrun_item'])

    def test_multiline_and_commented_cfg(self):
        body = '#![cfg(all(\n    feature = "glsl",\n    feature = "gpu"\n))]\n// #[cfg(feature = "physics")]\n' + PLAIN
        v, _ = self.run_case({'g': body}, workflow('- run: cargo test --features gpu --test g\n'))
        self.assertEqual(self.kinds(v), ['unrun'])
        v, stats = self.run_case({'g': body}, workflow('- run: cargo test --features glsl,gpu --test g\n'))
        self.assertEqual(v, [])
        self.assertEqual(stats['cfgs'], 1)

    def test_platform_predicate_is_assumed_satisfiable(self):
        body = '#![cfg(all(feature = "gpu", target_os = "macos"))]\n' + PLAIN
        v, _ = self.run_case({'g': body}, workflow('- run: cargo test --features gpu --test g\n'))
        self.assertEqual(v, [])

    # ---- 空振り

    def test_no_test_files_fails(self):
        v, _ = self.run_case({}, workflow('- run: cargo test --tests\n'))
        self.assertEqual(self.kinds(v), ['empty_scan'])

    def test_no_cargo_test_fails(self):
        v, _ = self.run_case({'t': PLAIN}, workflow('- run: cargo build\n'))
        self.assertEqual(self.kinds(v), ['empty_scan'])

    # ---- cfg 式

    def test_eval_cfg(self):
        f = {'a'}
        self.assertIs(cov.eval_cfg(cov.parse_cfg('feature = "a"'), f), True)
        self.assertIs(cov.eval_cfg(cov.parse_cfg('feature = "b"'), f), False)
        self.assertIs(cov.eval_cfg(cov.parse_cfg('any(feature = "b", feature = "a")'), f), True)
        self.assertIs(cov.eval_cfg(cov.parse_cfg('not(feature = "b")'), f), True)
        self.assertIs(cov.eval_cfg(cov.parse_cfg('all(feature = "a", unix)'), f), None)
        self.assertIs(cov.eval_cfg(cov.parse_cfg('all(feature = "b", unix)'), f), False)
        with self.assertRaises(ValueError):
            cov.parse_cfg('feature = "a" garbage')


class OutputEncodingTest(unittest.TestCase):
    """Windows runner の stdout (cp1252) で日本語の集計行が UnicodeEncodeError にならない."""

    def test_runs_under_cp1252_stdout(self):
        import os
        import subprocess
        env = dict(os.environ, PYTHONIOENCODING='cp1252')
        r = subprocess.run([sys.executable, str(HERE / 'ci_test_coverage_check.py'), '--root', str(HERE.parent)],
                           env=env, capture_output=True)
        self.assertNotIn(b'UnicodeEncodeError', r.stderr)
        self.assertIn('ci-test-coverage:', r.stdout.decode('utf-8'))


ITEM_OFF = '#[test]\nfn a() {\n    #[cfg(not(feature = "cli"))]\n    let _ = 1;\n}\n'
LANE_OFF = 't=(--test x)\ncargo test --no-fail-fast --no-default-features "${t[@]}" -- --nocapture 2>&1 | tee "$out/off.log"\n'


class ScriptLaneTest(unittest.TestCase):
    """run: steps that call a repo script: the script's cargo test lines count as the step's (scripts/x.sh)."""

    def run_case(self, wf, scripts):
        r = Repo({'x': ITEM_OFF}, wf)
        self.addCleanup(r.close)
        (r.root / 'scripts').mkdir()
        for name, body in scripts.items():
            (r.root / 'scripts' / name).write_text(body, encoding='utf-8')
        return r.check()

    def kinds(self, violations):
        return sorted(v.split(':', 1)[0] for v in violations)

    def test_a_called_script_runs_the_off_arm(self):
        v, stats = self.run_case(workflow('- run: cargo test --tests\n- run: scripts/lane.sh\n'), {'lane.sh': LANE_OFF})
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_an_uncalled_script_does_not_count(self):
        v, stats = self.run_case(workflow('- run: cargo test --tests\n'), {'lane.sh': LANE_OFF})
        self.assertEqual(self.kinds(v), ['unrun_item'])
        self.assertEqual(stats['script_runs'], 0)

    def test_a_called_script_with_the_wrong_features_does_not_count(self):
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: scripts/lane.sh\n'),
                             {'lane.sh': 't=(--test x)\ncargo test "${t[@]}"\n'})
        self.assertEqual(self.kinds(v), ['unrun_item'])

    def test_a_called_script_with_no_cargo_test_compares_nothing(self):
        v, stats = self.run_case(workflow('- run: scripts/lane.sh\n'), {'lane.sh': 'echo nothing\n'})
        self.assertEqual(self.kinds(v), ['empty_scan'])
        self.assertEqual(stats['invocations'], 0)

    def test_an_unreadable_expansion_is_refused_by_name(self):
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: scripts/lane.sh\n'),
                             {'lane.sh': 'cargo test $FLAGS --test x\n'})
        self.assertIn('script_unreadable', self.kinds(v))
        self.assertIn('$FLAGS', [x for x in v if x.startswith('script_unreadable')][0])

    def test_a_bash_call_and_a_nested_script_are_followed(self):
        v, stats = self.run_case(workflow('- run: cargo test --tests\n- run: bash scripts/outer.sh\n'),
                                 {'outer.sh': 'set -e\nscripts/lane.sh\n', 'lane.sh': LANE_OFF})
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_dollar_at_expands_to_the_calling_lines_arguments(self):
        lane = 'cargo test "$@" -- --nocapture\n'
        v, stats = self.run_case(workflow('- run: cargo test --tests\n- run: bash scripts/lane.sh --no-default-features --test x\n'),
                                 {'lane.sh': lane})
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: bash scripts/lane.sh --test x\n'), {'lane.sh': lane})
        self.assertEqual(self.kinds(v), ['unrun_item'])

    def test_a_wrapper_scripts_own_cargo_test_argument_still_counts(self):
        # scripts/run_tests.sh N -- cargo test ...: the wrapper runs "$@" (no cargo test of its own), the step's
        # cargo test is the one that runs
        v, stats = self.run_case(workflow('- run: scripts/run_tests.sh x=1 -- cargo test --no-default-features --test x\n'),
                                 {'run_tests.sh': 'shift\nshift\n"$@" 2>&1 | tee log\n'})
        self.assertEqual(v, [])
        self.assertEqual(stats['invocations'], 1)
        # an unlisted script in front of the cargo test is a wrapper the checker does not read
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: scripts/run.sh x=1 -- cargo test --no-default-features --test x\n'),
                             {'run.sh': 'shift\nshift\n"$@"\n'})
        self.assertTrue(any('runs behind scripts/run.sh' in x for x in v), v)

    # ---- reach: a cargo test counts only where every run of the script reaches it

    def reach(self, script):
        return self.run_case(workflow('- run: cargo test --tests\n- run: scripts/lane.sh --no-default-features --test x\n'),
                             {'lane.sh': script})

    def assert_refused(self, script, why):
        v, stats = self.reach(script)
        self.assertIn('script_unreadable', self.kinds(v), v)
        self.assertIn('unrun_item', self.kinds(v), v)  # not counted either
        self.assertTrue(any(why in x for x in v if x.startswith('script_unreadable')), v)
        self.assertEqual(stats['script_runs'], 0)

    def test_a_function_that_is_never_called_is_refused(self):
        self.assert_refused('lane() {\n  cargo test --no-default-features --test x\n}\n', 'which no call the checker reaches runs')

    def test_an_if_body_is_refused(self):
        self.assert_refused('if false; then\n  cargo test --no-default-features --test x\nfi\n', 'inside an if / case / loop body')

    def test_case_and_loop_bodies_are_refused(self):
        self.assert_refused('case $1 in\n  a) cargo test --no-default-features --test x ;;\nesac\n', 'inside an if / case / loop body')
        self.assert_refused('for k in a; do\n  cargo test --no-default-features --test x\ndone\n', 'inside an if / case / loop body')

    def test_a_heredoc_body_is_refused(self):
        self.assert_refused("cat > t.sh <<'EOF'\ncargo test --no-default-features --test x\nEOF\n", 'heredoc body')

    def test_a_cargo_test_after_cd_is_refused(self):
        self.assert_refused('cd mobile/sub && cargo test --no-default-features --test x\n', 'joined by && or ||')
        self.assert_refused('cd mobile/sub\ncargo test --no-default-features --test x\n', 'follows `cd mobile/sub`')

    def test_after_or_and_after_exit_are_refused(self):
        self.assert_refused('true || cargo test --no-default-features --test x\n', 'joined by && or ||')
        self.assert_refused('exit 0\ncargo test --no-default-features --test x\n', 'follows `exit 0`')

    def test_dollar_at_in_a_function_is_the_calls_arguments(self):
        # the script is called with --no-default-features, the function without: the off arm is not run
        v, _ = self.reach('lane() {\n  cargo test "$@"\n}\nlane --test x\n')
        self.assertEqual(self.kinds(v), ['unrun_item'])
        v, stats = self.reach('lane() {\n  cargo test "$@"\n}\nlane --no-default-features --test x\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_a_function_called_reachably_and_inside_a_body_counts_once(self):
        v, stats = self.reach('lane() {\n  cargo test --no-default-features --test x\n}\nlane\nif false; then\n  lane\nfi\n')
        self.assertEqual(self.kinds(v), ['script_unreadable'])
        self.assertEqual(stats['script_runs'], 1)

    def test_a_cargo_test_behind_another_command_is_refused(self):
        self.assert_refused('timeout 60 cargo test --no-default-features --test x\n', 'runs behind timeout')

    # ---- allow-list: every command before the cargo test on its path must be known to leave the path unchanged

    def test_a_reached_function_that_exits_is_refused(self):
        self.assert_refused('stop() {\n  exit 0\n}\nstop\ncargo test --no-default-features --test x\n', 'follows `exit 0`')

    def test_set_dash_dash_before_dollar_at_is_refused(self):
        self.assert_refused('set -- --test x\ncargo test "$@"\n', 'follows `set -- --test`')

    def test_shift_before_dollar_at_is_refused(self):
        self.assert_refused('shift\ncargo test "$@"\n', 'follows `shift`')

    def test_pushd_is_refused(self):
        self.assert_refused('pushd mobile/sub\ncargo test --no-default-features --test x\n', 'follows `pushd mobile/sub`')

    def test_an_unknown_command_is_refused_by_name(self):
        self.assert_refused('python3 tools/prepare.py\ncargo test --no-default-features --test x\n', 'follows `python3 tools/prepare.py`')

    def test_a_command_substitution_in_an_assignment_is_refused(self):
        self.assert_refused('flags=$(cat flags.txt)\ncargo test --no-default-features --test x\n', 'follows `flags=$(cat flags.txt)`')

    def test_inert_commands_keep_the_path(self):
        v, stats = self.reach('set -uo pipefail\nout="${CARGO_TARGET_DIR:-target}/x"\nexport RUST_BACKTRACE=1\n'
                              'echo start\n:\nlocal_var=1\ncargo test --no-default-features --test x\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_fail_only_commands_need_set_e(self):
        lines = 'out=target/x\nlog=$(mktemp)\ntrap \'rm -f "$log"\' EXIT\nmkdir -p "$out"\nrm -rf "$out/old"\n'
        self.assert_refused(lines + f'cargo test --no-default-features --test x | tee "$log"\n', 'follows `log=$(mktemp)`')
        v, stats = self.reach('set -euo pipefail\n' + lines + f'cargo test --no-default-features --test x | tee "$log"\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_rm_only_on_a_literal_or_an_assigned_variable(self):
        for path in ('/', '"$HOME"', '~/x', '"$unset_var"'):
            self.assert_refused(f'set -euo pipefail\nrm -rf {path}\ncargo test --no-default-features --test x\n', 'follows `rm -rf')
        v, _ = self.reach('set -euo pipefail\nout="${CARGO_TARGET_DIR:-target}/x"\nrm -rf "$out" build/tmp\n'
                          'cargo test --no-default-features --test x\n')
        self.assertEqual(v, [])

    def test_an_unset_check_is_admitted_only_under_set_e(self):
        self.assert_refused('echo "${OUT:?}"\ncargo test --no-default-features --test x\n', 'follows `echo')
        v, _ = self.reach('set -euo pipefail\necho "${OUT:?}"\ncargo test --no-default-features --test x\n')
        self.assertEqual(v, [])

    def test_a_redirect_writes_only_to_dev_null_stderr_or_an_assigned_variable(self):
        self.assert_refused('echo x > Cargo.toml\ncargo test --no-default-features --test x\n', 'follows `echo x')
        self.assert_refused('set -euo pipefail\necho x | tee src/lib.rs\ncargo test --no-default-features --test x\n', 'follows `tee src/lib.rs`')
        v, _ = self.reach('set -euo pipefail\nlog=$(mktemp)\necho a > /dev/null\necho b >&2\necho c >> "$log"\ncargo test --no-default-features --test x\n')
        self.assertEqual(v, [])

    def test_build_environment_assignments_are_refused(self):
        for line in ('RUSTFLAGS=-Dwarnings', 'export CARGO_TARGET_DIR=elsewhere', 'readonly RUSTC_WRAPPER=sccache',
                     'export RUSTDOCFLAGS'):
            self.assert_refused(f'{line}\ncargo test --no-default-features --test x\n', 'follows `' + line.split()[0])

    def test_a_redirect_glued_to_a_word_splits_as_bash_splits_it(self):
        for line in ('echo a>Cargo.toml', 'echo a>>Cargo.toml', 'echo x 2>Cargo.toml'):
            self.assert_refused(f'{line}\ncargo test --no-default-features --test x\n', 'follows `echo')
        v, _ = self.reach('set -euo pipefail\nlog=$(mktemp -d)\necho a>"$log/x" 2>/dev/null\necho b>&2\ncargo test --no-default-features --test x\n')
        self.assertEqual(v, [])

    def test_the_lexer_splits_words_and_operators_as_bash_does(self):
        lex = cov._lex
        self.assertEqual(lex('echo a>"$log/x" 2>/dev/null'), ['echo', 'a', '>', '$log/x', '2>', '/dev/null'])
        self.assertEqual(lex('echo "2">f x2>f 12>>g'), ['echo', '2', '>', 'f', 'x2', '>', 'f', '12>>', 'g'])
        self.assertEqual(lex('v=$(mktemp -d) a&&b||c;d|e &>l'),
                         ['v=$(mktemp -d)', 'a', '&&', 'b', '||', 'c', ';', 'd', '|', 'e', '&>', 'l'])

    def test_a_build_env_prefix_on_the_cargo_test_is_refused(self):
        self.assert_refused('RUSTFLAGS=-Dwarnings cargo test --no-default-features --test x\n', 'RUSTFLAGS set in front')
        v, stats = self.reach('CARGO_TARGET_DIR=target/off cargo test --no-default-features --test x\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_a_profile_prefix_is_allowed_and_a_flags_prefix_on_a_run_line_is_refused(self):
        v, stats = self.reach('CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo test --no-default-features --test x\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: CARGO_PROFILE_RELEASE_LTO=off cargo test --no-default-features --test x\n'), {})
        self.assertEqual(v, [])
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: RUSTFLAGS=-Dwarnings cargo test --no-default-features --test x\n'), {})
        self.assertIn('script_unreadable', self.kinds(v), v)
        self.assertIn('unrun_item', self.kinds(v), v)       # not counted either
        self.assertTrue(any('RUSTFLAGS set in front' in x for x in v), v)

    def test_env_in_front_of_cargo_is_resolved(self):
        self.assert_refused('env RUSTFLAGS=-Dwarnings cargo test --no-default-features --test x\n', 'RUSTFLAGS set in front')
        for opt in ('-i', '-u', '-S'):
            self.assert_refused(f'env {opt} X cargo test --no-default-features --test x\n', f'runs behind env {opt}')
        v, stats = self.reach('env RUST_BACKTRACE=1 CARGO_TARGET_DIR=t time -p nice -n 5 command cargo test --no-default-features --test x\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: env RUSTFLAGS=-Dwarnings cargo test --no-default-features --test x\n'), {})
        self.assertTrue(any('RUSTFLAGS set in front' in x for x in v), v)

    def test_an_unknown_wrapper_in_front_of_cargo_is_refused(self):
        for w in ('exec', 'timeout 600', 'xargs', 'sudo', 'stdbuf -oL', 'command -p'):
            self.assert_refused(f'{w} cargo test --no-default-features --test x\n', f'runs behind {w.split()[0]}')

    def test_a_brace_group_on_a_run_line_is_read_inside(self):
        wf = workflow('- run: cargo test --tests\n- run: |\n    set -o pipefail\n    { cargo test --no-default-features --test x \\\n      --nocapture 2>&1 1>&3 | tee log; } 3>&1\n')
        v, stats = self.run_case(wf, {})
        self.assertEqual(v, [])
        self.assertEqual(stats['invocations'], 2)
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: { RUSTFLAGS=-Dwarnings cargo test --no-default-features --test x; }\n'), {})
        self.assertTrue(any('RUSTFLAGS set in front' in x for x in v), v)

    def test_a_listed_repo_wrapper_is_followed_through_its_dashes(self):
        wf = workflow('- run: cargo test --tests\n- run: X=1 python3 scripts/peak_rss.py --max-mib 3 --what x -- cargo test --no-default-features --test x\n')
        v, stats = self.run_case(wf, {'peak_rss.py': '# measures the run\n'})
        self.assertEqual(v, [])
        self.assertEqual(stats['invocations'], 2)
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: python3 scripts/peak_rss.py -- RUSTFLAGS=-Dwarnings cargo test --no-default-features --test x\n'),
                             {'peak_rss.py': '\n'})
        self.assertTrue(any('RUSTFLAGS set in front' in x for x in v), v)
        v, _ = self.run_case(wf, {})                     # listed, but not in this repository
        self.assertTrue(any('a listed wrapper this repository does not have' in x for x in v), v)
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: timeout 600 cargo test --no-default-features --test x\n'), {})
        self.assertTrue(any('runs behind timeout' in x for x in v), v)

    def test_cargo_config_is_admitted_only_on_the_allowed_side(self):
        for arg in ("--config 'build.rustflags=[\"-Dwarnings\"]'", '--config=build.rustflags=x', '--config extra.toml',
                    '-Zunstable-options -Z config-include'):
            self.assert_refused(f'cargo test {arg} --no-default-features --test x\n', 'passes')
        v, stats = self.reach("cargo test --config 'profile.release.lto=false' --config=profile.dev.opt-level=1 "
                              "--no-default-features --test x\n")
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)
        v, _ = self.run_case(workflow("- run: cargo test --tests\n- run: cargo test --config build.rustflags=x --no-default-features --test x\n"), {})
        self.assertTrue(any('passes --config build.rustflags=x' in x for x in v), v)

    def test_printf_dash_v_is_refused(self):
        self.assert_refused('printf -v IFS "%s" x\ncargo test --no-default-features --test x\n', 'follows `printf -v IFS`')

    def test_set_e_after_a_refused_command_does_not_admit(self):
        self.assert_refused('cd mobile/sub\nset -e\nmkdir -p x\ncargo test --no-default-features --test x\n', 'follows `cd mobile/sub`')

    def test_a_function_with_an_inert_body_keeps_the_path(self):
        v, stats = self.reach('note() {\n  echo "$1"\n}\nnote start\ncargo test --no-default-features --test x\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_the_condition_of_an_if_runs(self):
        v, stats = self.reach('if cargo test --no-default-features --test x > log; then\n  echo ok\nfi\n')
        self.assertEqual(v, [])
        self.assertEqual(stats['script_runs'], 1)

    def test_a_script_called_inside_a_body_is_refused(self):
        v, stats = self.run_case(workflow('- run: cargo test --tests\n- run: scripts/outer.sh\n'),
                                 {'outer.sh': 'if false; then\n  scripts/lane.sh\nfi\n', 'lane.sh': 'cargo test --no-default-features --test x\n'})
        self.assertIn('script_unreadable', self.kinds(v))
        self.assertEqual(stats['script_runs'], 0)

    def test_a_heredoc_with_shell_keywords_does_not_open_a_body(self):
        # `:` reads the heredoc and does nothing: only the body's shell keywords could refuse the cargo test
        v, _ = self.reach(": <<'PY'\nfor x in y:\n    if x:\n        pass\nPY\ncargo test --no-default-features --test x\n")
        self.assertEqual(v, [])

    def test_a_no_run_line_runs_nothing_and_is_not_refused(self):
        v, _ = self.run_case(workflow('- run: cargo test --tests\n- run: scripts/lane.sh\n'),
                             {'lane.sh': 'list=$(cargo test ${f[@]+"${f[@]}"} --no-default-features --no-run | x)\n'})
        self.assertEqual(self.kinds(v), ['unrun_item'])


class RealRepoTest(unittest.TestCase):
    """実 repo を走査して、0 件で空振りしていないことだけを確かめる (違反の有無は本体の実行が判定する)."""

    def test_real_repo_scans_something(self):
        _, stats = cov.check(HERE.parent)
        self.assertGreater(stats['files'], 0)
        self.assertGreater(stats['invocations'], 0)
        self.assertGreater(stats['cfgs'], 0)


if __name__ == '__main__':
    unittest.main()
