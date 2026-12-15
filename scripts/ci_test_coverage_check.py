#!/usr/bin/env python3
"""CI の `cargo test` が tests/*.rs の feature 付き部分を実際に compile して走らせているかを検査する.

`#![cfg(feature = "x")]` を先頭に持つ test file は、feature x を付けずに `cargo test --tests`
すると空の binary になり、`running 0 tests` のまま green になる (2026-10-04 実測:
`npr_shader_validate` 19 本と `test_physics_bridge_determinism` 9 本が 3 OS すべてで 0 本だった).
関数単位の `#[cfg(feature = "x")]` も同じで、test 数が変わらず中の比較 arm だけが消える.

検査内容:
  1. tests/*.rs の各 file を走らせる `cargo test` が CI に 1 つ以上ある
     (file 先頭の `#![cfg(...)]` を満たす feature 集合で)
  2. file 内の `#[cfg(...)]` のうち feature を含むものそれぞれに、それを満たす feature 集合で
     その file を走らせる `cargo test` が 1 つ以上ある

CI 側は push / pull_request で起動する .github/workflows/*.yml の `run:` から `cargo test` を読む.
`run:` が repo の shell script (`scripts/x.sh` / `bash scripts/x.sh` / `sh scripts/x.sh`) を呼ぶ時は、その
script の `cargo test` も同じ step の呼び出しとして読む (script が呼ぶ script も辿る). script の中の 1 行の
配列 `name=(a b ...)` は `"${name[@]}"` / `${name[@]}` で、`"$@"` は script を呼んだ行の引数で展開する. それ以外の `$` を `--` より前に含む
`cargo test` は読めないので、黙って飛ばさず script_unreadable として fail する (`--no-run` を字面で持つ行は
test を 1 本も走らせないので、残りの引数が読めなくても数え方は変わらない: no_run として数える).
`working-directory` が repo 直下でない step と、`-p` / `--manifest-path` で別 package を指す
step は repo 直下の tests/ を走らせないので数えない.

検査対象 (test file / cargo test 呼び出し) が 0 件なら fail する (空振りを green にしない).

run: python3 scripts/ci_test_coverage_check.py [--root .]
"""
from __future__ import annotations

import argparse
import re
import shlex
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- cfg 式


def _tokenize_cfg(s: str) -> list[str]:
    toks = re.findall(r'"(?:[^"\\]|\\.)*"|[A-Za-z_][A-Za-z0-9_]*|[(),=]', s)
    return toks


def parse_cfg(expr: str):
    """`all(feature = "a", not(unix))` → ('all', [('feature', 'a'), ('not', ('atom', 'unix'))])."""
    toks = _tokenize_cfg(expr)
    pos = 0

    def node():
        nonlocal pos
        name = toks[pos]
        pos += 1
        if name in ('all', 'any', 'not') and pos < len(toks) and toks[pos] == '(':
            pos += 1
            kids = []
            while toks[pos] != ')':
                kids.append(node())
                if toks[pos] == ',':
                    pos += 1
            pos += 1
            return ('not', kids[0]) if name == 'not' else (name, kids)
        if pos < len(toks) and toks[pos] == '=':
            value = toks[pos + 1].strip('"')
            pos += 2
            return ('feature', value) if name == 'feature' else ('kv', name, value)
        return ('atom', name)

    tree = node()
    if pos != len(toks):
        raise ValueError(f'cfg 式を読み切れない: {expr!r}')
    return tree


def eval_cfg(tree, features: set[str]):
    """True / False / None (feature 以外の述語 = OS など、満たしうるとみなす)."""
    kind = tree[0]
    if kind == 'feature':
        return tree[1] in features
    if kind in ('atom', 'kv'):
        return None
    if kind == 'not':
        v = eval_cfg(tree[1], features)
        return None if v is None else not v
    vals = [eval_cfg(k, features) for k in tree[1]]
    if kind == 'all':
        if False in vals:
            return False
        return True if all(v is True for v in vals) else None
    # any
    if True in vals:
        return True
    return None if None in vals else False


def mentions_gpu(tree) -> bool:
    """Whether a cfg tree asks for the `gpu` feature (a test or arm that needs a device); `not(feature = "gpu")` is
    the arm for builds without it and does not count."""
    if tree[0] == 'feature':
        return tree[1] == 'gpu'
    if tree[0] == 'not':
        return False
    if tree[0] in ('all', 'any'):
        return any(mentions_gpu(k) for k in tree[1])
    return False


REQUIRE_GPU = 'ALICE_SDF_REQUIRE_GPU'
# the variables that make a test fail (not skip) without its device: any adapter, or the Metal one
REQUIRE_VARS = (REQUIRE_GPU, 'ALICE_SDF_REQUIRE_METAL')


def mentions_feature(tree) -> bool:
    if tree[0] == 'feature':
        return True
    if tree[0] == 'not':
        return mentions_feature(tree[1])
    if tree[0] in ('all', 'any'):
        return any(mentions_feature(k) for k in tree[1])
    return False


# ---------------------------------------------------------------- tests/*.rs


@dataclass
class TestFile:
    path: Path
    file_cfgs: list = field(default_factory=list)       # [(line, expr, tree)]
    item_cfgs: list = field(default_factory=list)       # [(line, expr, tree)]


_CFG_RE = re.compile(r'^\s*#(!?)\[cfg\((.*)\)\]\s*$', re.S)


def scan_test_file(path: Path) -> TestFile:
    tf = TestFile(path)
    lines = path.read_text(encoding='utf-8').split('\n')
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith('//') or not stripped.startswith(('#[cfg(', '#![cfg(')):
            i += 1
            continue
        start = i
        buf = stripped
        while buf.count('[') > buf.count(']') and i + 1 < len(lines):
            i += 1
            buf += ' ' + lines[i].strip()
        i += 1
        m = _CFG_RE.match(buf)
        if not m:
            continue
        expr = m.group(2)
        tree = parse_cfg(expr)
        if m.group(1) == '!':
            tf.file_cfgs.append((start + 1, expr, tree))
        elif mentions_feature(tree):
            tf.item_cfgs.append((start + 1, expr, tree))
    return tf


# ---------------------------------------------------------------- Cargo.toml


@dataclass
class Package:
    name: str
    features: dict[str, list[str]]

    def expand(self, names) -> set[str]:
        out: set[str] = set()
        stack = list(names)
        while stack:
            f = stack.pop()
            if f in out or f.startswith('dep:') or '/' in f:
                continue
            out.add(f)
            stack.extend(self.features.get(f, []))
        return out


def load_package(cargo_toml: Path) -> Package:
    data = tomllib.loads(cargo_toml.read_text(encoding='utf-8'))
    return Package(data['package']['name'], data.get('features', {}))


# ---------------------------------------------------------------- workflows


@dataclass
class Invocation:
    where: str
    args: list[str]

    no_default: bool = False
    all_features: bool = False
    features: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    any_tests: bool = False        # --tests / --all-targets
    other_target: bool = False     # --lib / --bin(s) / --example(s) / --bench(es)
    doc: bool = False
    other_package: bool = False
    no_run: bool = False           # --no-run: compiles the tests, runs none
    require_gpu: bool = False      # a REQUIRE_VARS variable = 1 in the step's effective env (job, step or command)


def parse_invocation(where: str, args: list[str], package: Package, require_gpu: bool = False) -> Invocation:
    inv = Invocation(where, args)
    inv.require_gpu = require_gpu
    it = iter(args)
    for a in it:
        if a == '--':
            break
        key, _, val = a.partition('=')
        if key in ('--features', '-F'):
            v = val if val else next(it, '')
            inv.features += [f for f in re.split(r'[\s,]+', v) if f]
        elif a == '--all-features':
            inv.all_features = True
        elif a == '--no-default-features':
            inv.no_default = True
        elif key == '--test':
            inv.tests.append(val if val else next(it, ''))
        elif a in ('--tests', '--all-targets'):
            inv.any_tests = True
        elif a in ('--lib', '--bins', '--examples', '--benches'):
            inv.other_target = True
        elif key in ('--bin', '--example', '--bench'):
            inv.other_target = True
            if not val:
                next(it, '')
        elif a == '--doc':
            inv.doc = True
        elif a == '--no-run':
            inv.no_run = True
        elif key in ('-p', '--package'):
            if (val if val else next(it, '')) != package.name:
                inv.other_package = True
        elif key == '--manifest-path':
            p = val if val else next(it, '')
            if Path(p).as_posix() not in ('Cargo.toml', './Cargo.toml'):
                inv.other_package = True
    return inv


def runs_file(inv: Invocation, stem: str) -> bool:
    # `cargo test --no-run` builds the test binaries and executes none of them: it runs no file
    if inv.other_package or inv.doc or inv.no_run:
        return False
    if inv.tests:
        return stem in inv.tests
    if inv.any_tests:
        return True
    return not inv.other_target


def enabled_features(inv: Invocation, package: Package) -> set[str]:
    if inv.all_features:
        return package.expand(package.features.keys())
    base = [] if inv.no_default else ['default']
    return package.expand(base + inv.features)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(' '))


def _block(lines: list[str], i: int, parent_indent: int) -> tuple[list[str], int]:
    """lines[i:] のうち parent_indent より深い行 (空行を含む) を返す."""
    out = []
    while i < len(lines) and (not lines[i].strip() or _indent(lines[i]) > parent_indent):
        out.append(lines[i])
        i += 1
    while out and not out[-1].strip():
        out.pop()
    return out, i


def _scalar(lines: list[str], i: int, key_indent: int, value: str) -> tuple[str, int]:
    """`key: value` の value (block scalar `|` / `>` は続く行を畳む)."""
    value = value.strip()
    if value[:1] in ('|', '>'):
        body, j = _block(lines, i + 1, key_indent)
        texts = [ln.strip() for ln in body]
        if value.startswith('>'):
            # 折り畳み: 空行以外は空白で繋ぐ
            return ' '.join(t for t in texts if t), j
        return '\n'.join(texts), j
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
        value = value[1:-1]
    return value, i + 1


def _env_of(lines: list[str], key_indent: int) -> dict[str, str]:
    """The `env:` mapping written at `key_indent` in `lines` (a job's or a step's own keys)."""
    for i, ln in enumerate(lines):
        if _indent(ln) == key_indent and re.match(r'^\s*env:\s*$', ln):
            body, _ = _block(lines, i + 1, key_indent)
            out = {}
            for b in body:
                m = re.match(r'^\s*([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$', b)
                if m:
                    out[m.group(1)] = m.group(2).strip().strip('"\'')
            return out
    return {}


def _working_dir_of(lines: list[str]) -> str | None:
    for ln in lines:
        m = re.match(r'^\s*working-directory:\s*(.*)$', ln)
        if m:
            return m.group(1).strip().strip('"\'')
    return None


def _is_root(wd: str | None) -> bool:
    return wd is None or wd.rstrip('/') in ('', '.', './', '${{ github.workspace }}')


def _triggered_on_push_or_pr(lines: list[str]) -> bool:
    for i, ln in enumerate(lines):
        m = re.match(r'^(on|"on"|\'on\'|true):\s*(.*)$', ln)
        if not m:
            continue
        rest = m.group(2).strip()
        if rest:
            return bool(re.search(r'\b(push|pull_request)\b', rest))
        body, _ = _block(lines, i + 1, 0)
        return any(re.match(r'^\s{2}(push|pull_request)\s*:', b) for b in body)
    return False


def _commands(script: str) -> list[str]:
    script = re.sub(r'\\\n\s*', ' ', script)       # bash の行継続
    script = re.sub(r'`\n\s*', ' ', script)         # pwsh の行継続
    out = []
    for line in script.split('\n'):
        out += [c.strip() for c in re.split(r'&&|\|\||;', line) if c.strip()]
    return out


GROUP_WORDS = ('{', '(', '!')


def _run_commands(script: str) -> list[list[str]]:
    """the commands of a run: script as words, split by the same lexer as a script line: a brace or subshell group
    `{ ...; } 3>&1` is opened and closed by its own words (its redirects copy descriptors or write a log), so the
    commands inside are read like any others"""
    script = re.sub(r'\\\n\s*', ' ', script)       # bash の行継続
    script = re.sub(r'`\n\s*', ' ', script)         # pwsh の行継続
    out = []
    for line in script.split('\n'):
        try:
            segs = _segments(line)
        except ValueError:
            segs = [(';', line.split())]
        for _, toks in segs:
            while toks and toks[0] in GROUP_WORDS:
                toks = toks[1:]
            if toks and toks[0] not in ('}', ')'):
                out.append(toks)
    return out


def scan_workflow(path: Path, package: Package) -> list[Invocation]:
    lines = path.read_text(encoding='utf-8').split('\n')
    if not _triggered_on_push_or_pr(lines):
        return []
    top_wd = None
    jobs_at = None
    for i, ln in enumerate(lines):
        if re.match(r'^defaults:\s*$', ln):
            body, _ = _block(lines, i + 1, 0)
            top_wd = _working_dir_of(body)
        if re.match(r'^jobs:\s*$', ln):
            jobs_at = i
    if jobs_at is None:
        return []

    invs: list[Invocation] = []
    jobs_body, _ = _block(lines, jobs_at + 1, 0)
    offset = jobs_at + 1
    job_indent = min(_indent(l) for l in jobs_body if l.strip())
    j = 0
    while j < len(jobs_body):
        ln = jobs_body[j]
        if not ln.strip() or _indent(ln) != job_indent:
            j += 1
            continue
        job_lines, k = _block(jobs_body, j + 1, job_indent)
        job_start = offset + j + 1
        job_wd = top_wd
        job_key = min((_indent(l) for l in job_lines if l.strip()), default=job_indent + 2)
        job_env = _env_of(job_lines, job_key)
        steps_at = None
        for n, jl in enumerate(job_lines):
            if re.match(r'^\s*defaults:\s*$', jl):
                body, _ = _block(job_lines, n + 1, _indent(jl))
                job_wd = _working_dir_of(body) or job_wd
            if re.match(r'^\s*steps:\s*$', jl) and steps_at is None:
                steps_at = n
        if steps_at is not None:
            steps_indent = _indent(job_lines[steps_at])
            steps, _ = _block(job_lines, steps_at + 1, steps_indent - 1)
            item_indent = None
            s = 0
            while s < len(steps):
                sl = steps[s]
                if re.match(r'^\s*-\s', sl) and (item_indent is None or _indent(sl) == item_indent):
                    item_indent = _indent(sl)
                    body, s2 = _block(steps, s + 1, item_indent)
                    first = ' ' * (item_indent + 2) + sl.strip()[1:].lstrip()
                    step = [first] + body
                    step_line = job_start + steps_at + 1 + s
                    wd = _working_dir_of(step) or job_wd
                    env = {**job_env, **_env_of(step, item_indent + 2)}
                    _collect_runs(step, item_indent + 2, wd, f'{path.name}:{step_line}', package, invs,
                                  any(env.get(v) == '1' for v in REQUIRE_VARS), path.parents[2])
                    s = s2
                else:
                    s += 1
        j = k
    return invs


# repo scripts called by a run: step: their cargo test lines count as that step's, and a line the parser cannot read
# is a finding (script_unreadable), never skipped. Filled by _collect_runs, reset by check()
SCRIPT_FINDINGS: list[str] = []
SCRIPT_CALL = re.compile(r'^(?:\./)?(scripts/[\w.-]+\.sh)$')
ARRAY = re.compile(r'^\s*(?:local\s+)?([A-Za-z_]\w*)=\((.*)\)\s*$')


def called_script(toks: list[str], root: Path | None) -> tuple[str, list[str]] | None:
    """the repo-relative path of the shell script a command runs (`scripts/x.sh`, `bash scripts/x.sh`) and the
    arguments it passes, if any"""
    if root is None or not toks:
        return None
    i = 1 if toks[0] in ('bash', 'sh') and len(toks) > 1 else 0
    m = SCRIPT_CALL.match(toks[i])
    return (m.group(1), toks[i + 1:]) if m and (root / m.group(1)).is_file() else None


HEREDOC = re.compile(r'(?<!<)<<(?!<)-?\s*([\'"]?)([A-Za-z_]\w*)\1')
FUNC_DEF = re.compile(r'^(\s*)(?:function\s+)?([A-Za-z_][\w-]*)\s*(?:\(\s*\))?\s*\{?\s*$')
CARGO_TEST = re.compile(r'\bcargo\s+test\b')
SEPARATORS = (';', '&&', '||', '|', '&', ';;')


def _logical_lines(raw: list[str]) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """(line number, text) of each command line with its backslash continuations joined, and of each heredoc body
    line (a heredoc body is data for the command that reads it: it never runs as this script's commands)"""
    lines: list[tuple[int, str]] = []
    bodies: list[tuple[int, str]] = []
    k = 0
    while k < len(raw):
        start, buf = k + 1, raw[k]
        while buf.endswith('\\') and k + 1 < len(raw):
            k += 1
            buf = buf[:-1] + ' ' + raw[k].lstrip()
        k += 1
        code = '' if buf.lstrip().startswith('#') else buf
        lines.append((start, code))
        for m in HEREDOC.finditer(code):
            while k < len(raw) and raw[k].strip() != m.group(2):
                bodies.append((k + 1, raw[k]))
                k += 1
            k += 1
    return lines, bodies


# the operators bash splits a word on, longest first: separators, then redirections (an IO number in front of a
# redirection is part of it when it starts the word, as in bash: `2>f` is fd 2, `a2>f` is the word a2 and `>`)
OPERATORS = ('&&', '||', '|&', ';;', '&>>', '&>', '>>', '>|', '>&', '<<<', '<<-', '<<', '<&', '<>', ';', '|', '&',
             '>', '<')
REDIRECT = re.compile(r'^\d*(?:&>>|&>|>>|>\||>&|<<<|<<-|<<|<&|<>|>|<)$')


def _closing(code: str, i: int, open_: str, close: str) -> int:
    """the index after the `close` matching the `open_` at code[i] (nested, quotes skipped)"""
    depth, k = 0, i
    while k < len(code):
        c = code[k]
        if c == '\\':
            k += 2
            continue
        if c in ('"', "'"):
            end = code.find(c, k + 1)
            if end < 0:
                raise ValueError('no closing quotation')
            k = end + 1
            continue
        if c == open_:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return k + 1
        k += 1
    raise ValueError(f'no closing {close}')


def _lex(code: str) -> list[str]:
    """the words and operators of one logical line as bash splits them: quotes removed, $( ) / ${ } / ` ` / <( )
    kept whole inside their word, an operator glued to a word split off (`a>f` is a, >, f), `#` at a word start ends
    the line"""
    out: list[str] = []
    word: list[str] = []
    started = False
    i = ws = 0             # ws: where the current word starts in the raw text

    def end_word():
        nonlocal word, started
        if started:
            out.append(''.join(word))
        word, started = [], False

    while i < len(code):
        c = code[i]
        if not started:
            ws = i
        if c in ' \t':
            end_word()
            i += 1
            continue
        if c == '#' and not started:
            break
        if c == '\\':
            if i + 1 < len(code):
                word.append(code[i + 1])
            started, i = True, i + 2
            continue
        if c == "'":
            end = code.find("'", i + 1)
            if end < 0:
                raise ValueError('no closing quotation')
            word.append(code[i + 1:end])
            started, i = True, end + 1
            continue
        if c == '"':
            k = i + 1
            while k < len(code) and code[k] != '"':
                if code[k] == '\\' and k + 1 < len(code) and code[k + 1] in '$`"\\':
                    word.append(code[k + 1])
                    k += 2
                    continue
                if code.startswith('$(', k):
                    end = _closing(code, k + 1, '(', ')')
                    word.append(code[k:end])
                    k = end
                    continue
                word.append(code[k])
                k += 1
            if k >= len(code):
                raise ValueError('no closing quotation')
            started, i = True, k + 1
            continue
        if code.startswith(('$(', '<(', '>('), i):
            end = _closing(code, i + 1, '(', ')')
            word.append(code[i:end])
            started, i = True, end
            continue
        if code.startswith('${', i):
            end = _closing(code, i + 1, '{', '}')
            word.append(code[i:end])
            started, i = True, end
            continue
        if c == '`':
            end = code.find('`', i + 1)
            if end < 0:
                raise ValueError('no closing backquote')
            word.append(code[i:end + 1])
            started, i = True, end + 1
            continue
        op = next((o for o in OPERATORS if code.startswith(o, i)), None)
        if op:
            at, i = i, i + len(op)
            if op[0] in '<>' and started and code[ws:at].isdigit():
                op, word, started = ''.join(word) + op, [], False     # an IO number: `2>`
            end_word()
            out.append(op)
            continue
        word.append(c)
        started, i = True, i + 1
    end_word()
    return out


def _segments(code: str) -> list[tuple[str, list[str]]]:
    """the commands of a line with the separator before each, from the same split bash makes"""
    out: list[tuple[str, list[str]]] = []
    sep, cur = ';', []
    for t in _lex(code):
        if t in SEPARATORS:
            if cur:
                out.append((sep, cur))
            sep, cur = t, []
        else:
            cur.append(t)
    if cur:
        out.append((sep, cur))
    return out


SET_FLAGS = re.compile(r'^[-+][euxo]+$')
# the commands known to leave the path to a later cargo test unchanged (allow-list: anything else before a cargo test
# makes it script_unreadable). Not on it on purpose: cd / pushd (another directory or package), exit / return / exec,
# set -- / shift / unset (they move "$@"), source / eval, function definitions named like a command (PATH / IFS)
INERT_HEADS = ('echo', 'printf', ':')
INERT_DECL = ('export', 'local', 'readonly')


def _inert_value(v: str) -> bool:
    return '$(' not in v and '`' not in v and '<(' not in v


def cargo_key(name: str) -> str:
    """the cargo config key an environment variable sets, in the dotted form `--config` takes (one parser for both):
    CARGO_PROFILE_RELEASE_LTO is profile.release.lto, CARGO_TARGET_DIR is build.target-dir, RUSTFLAGS is
    build.rustflags; any other name maps to a key outside the allowed side"""
    if name == 'CARGO_TARGET_DIR':
        return 'build.target-dir'
    if name.startswith('CARGO_PROFILE_'):
        return 'profile.' + name[len('CARGO_PROFILE_'):].lower().replace('_', '.')
    return {'RUSTFLAGS': 'build.rustflags', 'RUSTDOCFLAGS': 'build.rustdocflags'}.get(name, 'env.' + name.lower())


def cargo_key_allowed(key: str) -> bool:
    """a setting that changes where or how the build is made (the target directory, a profile setting such as LTO or
    codegen units), not which cfg arms compile"""
    return key == 'build.target-dir' or key.startswith('profile.')


class _Allowed:
    @staticmethod
    def match(name: str) -> bool:
        return cargo_key_allowed(cargo_key(name))


BUILD_PREFIX_ALLOWED = _Allowed()


def cargo_args_reason(args: list[str]) -> str | None:
    """why cargo's own arguments keep the checker from knowing what it builds: `--config` / `--config=` set any cargo
    setting, so only an inline `key=value` whose key is on the allowed side passes (a config file path refuses), and
    `-Z` with a config option refuses"""
    k = 0
    while k < len(args):
        a = args[k]
        value = None
        if a == '--config':
            value = args[k + 1] if k + 1 < len(args) else ''
            k += 1
        elif a.startswith('--config='):
            value = a[len('--config='):]
        elif a == '-Z' or a.startswith('-Z'):
            z = a[2:] or (args[k + 1] if k + 1 < len(args) else '')
            if 'config' in z:
                return f'passes -Z {z}, which changes cargo settings the checker cannot read'
        if value is not None:
            key = value.split('=', 1)[0].strip().strip('"\'') if '=' in value else None
            if key is None or not cargo_key_allowed(key):
                return f'passes --config {value}, which changes what cargo builds'
        k += 1
    return None


# repository scripts that run the command after their `--` and change nothing about it (they measure or count the
# run): followed as wrappers, by path only, and only when the file is in the repository being checked
REPO_WRAPPERS = {'scripts/peak_rss.py': ('python3', 'python'), 'scripts/run_tests.sh': ('bash', 'sh')}


def _repo_wrapper(front: list[str], k: int, root: Path | None) -> tuple[str, int] | None:
    """(path, index after the path) when front[k:] starts a listed repository wrapper (`python3 scripts/peak_rss.py`,
    `scripts/run_tests.sh`, `bash scripts/run_tests.sh`)"""
    for path, interpreters in REPO_WRAPPERS.items():
        if k < len(front) and front[k] in (path, './' + path):
            return path, k + 1
        if k + 1 < len(front) and front[k] in interpreters and front[k + 1] in (path, './' + path):
            return path, k + 2
    return None


def front_reason(front: list[str], root: Path | None = None) -> str | None:
    """why the words in front of `cargo test` keep the checker from knowing what it builds (None: they cannot change
    it). Assignments go through the build-env list; a wrapper is resolved, not skipped: `env` with its VAR= words
    (any option, such as -i / -u / -S, refuses: it clears, unsets or re-splits the environment), `time` (-p only) and
    `nice` (-n N only) which only time or reprioritise the run, `command` without options (it only skips a shell
    function of that name), and a listed repository wrapper (REPO_WRAPPERS) whose command after `--` is resolved by
    the same rule. Every other wrapper (exec, timeout, xargs, sudo, stdbuf, an unlisted script ...) refuses by name.
    The same rule reads a script line and a workflow run: line"""
    k = 0
    while k < len(front):
        t = front[k]
        if re.match(r'^[A-Za-z_]\w*=', t):
            bad = build_prefix([t])
            if bad:
                return f'runs with {bad} set in front, which changes what cargo builds'
            k += 1
            continue
        if t == 'env':
            k += 1
            if k < len(front) and front[k].startswith('-'):
                return f'runs behind env {front[k]}, which changes the environment the checker cannot read'
            continue
        if t == 'time':
            k += 1 + (k + 1 < len(front) and front[k + 1] == '-p')
            if k < len(front) and front[k].startswith('-'):
                return f'runs behind time {front[k]}, an option the checker does not read'
            continue
        if t == 'nice':
            if k + 2 < len(front) and front[k + 1] == '-n' and re.fullmatch(r'-?\d+', front[k + 2]):
                k += 3
            else:
                k += 1
            if k < len(front) and front[k].startswith('-'):
                return f'runs behind nice {front[k]}, an option the checker does not read'
            continue
        if t == 'command':
            k += 1
            if k < len(front) and front[k].startswith('-'):
                return f'runs behind command {front[k]}, which may pick another cargo'
            continue
        wrapper = _repo_wrapper(front, k, root)
        if wrapper:
            path, after = wrapper
            if root is None or not (root / path).is_file():
                return f'runs behind {path}, a listed wrapper this repository does not have'
            if '--' not in front[after:]:
                return f'runs behind {path} without `--` before the command'
            return front_reason(front[front.index('--', after) + 1:], root)
        return f'runs behind {t}, a command the checker does not read'
    return None


def build_prefix(toks: list[str]) -> str | None:
    """the first VAR=value in front of the command that changes what cargo builds (None: none)"""
    for t in toks:
        if not re.match(r'^[A-Za-z_]\w*=', t):
            break
        name = t.split('=', 1)[0]
        if BUILD_ENV.match(name) and not BUILD_PREFIX_ALLOWED.match(name):
            return name
    return None


BUILD_ENV = re.compile(r'^(?:PATH|IFS|RUSTFLAGS|RUSTDOCFLAGS|CARGO_\w*|RUSTC\w*)$')   # who runs, or with which flags


def _inert_assignment(t: str) -> bool:
    name, eq, value = t.partition('=')
    return bool(eq) and re.fullmatch(r'[A-Za-z_]\w*', name) is not None and not BUILD_ENV.match(name) \
        and _inert_value(value)


def _write_target_ok(a: str, assigned) -> bool:
    """a file a command writes (a > redirect, tee's file): /dev/null, or a variable assigned on the path from a
    literal or mktemp (optionally with a suffix), never a literal path (it could rewrite a source or a manifest)"""
    if a == '/dev/null':
        return True
    m = re.fullmatch(r'\$\{?([A-Za-z_]\w*)\}?([./][^$`]*)?', a)
    return m is not None and m.group(1) in assigned


def _split_redirects(toks: list[str], assigned=frozenset()):
    """(the words without their redirections, every redirection that writes a file writes an allowed one): `>&2` /
    `2>&1` copy a descriptor and write no file, input redirections write nothing"""
    out, ok, k = [], True, 0
    while k < len(toks):
        t = toks[k]
        if REDIRECT.match(t):
            target = toks[k + 1] if k + 1 < len(toks) else ''
            k += 2
            op = t.lstrip('0123456789')
            dup = op in ('>&', '<&') and re.fullmatch(r'\d+-?|-', target) is not None
            if '>' in op and not dup and not _write_target_ok(target, assigned):
                ok = False
            continue
        out.append(t)
        k += 1
    return out, ok


MKTEMP = re.compile(r'^[A-Za-z_]\w*=\$\(mktemp(?:\s+[-\w./${}:]+)*\)$')


LITERAL_VALUE = re.compile(r'^(?:[^$`]|\$\{[A-Za-z_]\w*:-[^$`{}]*\})*$')   # a literal, or an env default ${X:-lit}


def _rm_path_ok(a: str, assigned: set[str]) -> bool:
    """rm's path: a literal that is not / or under the home directory, or a variable assigned on the path from a
    literal or mktemp (optionally with a /suffix)"""
    m = re.fullmatch(r'\$\{?([A-Za-z_]\w*)\}?(/[^$`]*)?', a)
    if m:
        return m.group(1) in assigned
    return '$' not in a and a not in ('/', '/*') and not a.startswith(('~', '/home', '/Users', '/root'))


def _fail_only(toks: list[str], assigned: set[str] = frozenset()) -> bool:
    """a command whose only effect on the path is that it can fail: under set -e a failure ends the step red (it
    cannot make the cargo test silently not run, or run with other arguments or elsewhere), so it is admitted after
    set -e only"""
    if len(toks) == 1 and MKTEMP.match(toks[0]):
        return True
    if not toks or any(not _inert_value(t) for t in toks):
        return False
    head, args = toks[0], toks[1:]
    if head == 'mkdir':
        return bool(args) and all(a == '-p' or not a.startswith('-') for a in args)
    if head == 'rm':
        paths = [a for a in args if not re.fullmatch(r'-[rRf]+', a)]
        return bool(paths) and all(not a.startswith('-') and _rm_path_ok(a, assigned) for a in paths)
    if head == 'tee':
        return all(a in ('-a', '--append') or (not a.startswith('-') and _write_target_ok(a, assigned)) for a in args)
    if head == 'trap':
        return len(args) == 2 and args[1] == 'EXIT'
    return False


def _inert(toks: list[str], set_e: bool = False, assigned: set[str] = frozenset()) -> bool:
    """the command leaves the path to a later cargo test unchanged: it cannot exit, move the directory, the
    positional arguments or which cargo runs (failure under set -e fails the step, which is red, not a false run)"""
    toks, writes_ok = _split_redirects(toks, assigned)
    if not writes_ok:
        return False
    if not set_e and any(re.search(r'\$\{[A-Za-z_]\w*:?\?', t) for t in toks):
        return False       # ${X:?} ends the script when X is unset: a failure, admitted under set -e only
    if set_e and _fail_only(toks, assigned):
        return True
    k = 0
    while k < len(toks) and '=' in toks[k] and re.match(r'^[A-Za-z_]\w*=', toks[k]):
        if not _inert_assignment(toks[k]):
            return False
        k += 1
    rest = toks[k:]
    if not rest:
        return True
    if any(not _inert_value(t) for t in rest):
        return False
    head, args = rest[0], rest[1:]
    if set_e and _fail_only(rest, assigned):
        return True
    if head == 'printf' and any(a.startswith('-v') for a in args):
        return False       # printf -v sets any variable (IFS, PATH ...)
    if head in INERT_HEADS:
        return True
    if head in INERT_DECL:
        return all(_inert_assignment(a) if '=' in a
                   else re.fullmatch(r'-?[A-Za-z_]\w*', a) is not None and not BUILD_ENV.match(a.lstrip('-'))
                   for a in args)
    if head == 'set':
        return bool(args) and all(SET_FLAGS.match(a) or a == 'pipefail' for a in args)
    return False


class _ScriptReader:
    """reads one called script as bash would run it, as far as it can tell statically: a cargo test counts only where
    it runs on every pass (the script's top level, or the condition of an if / while / until, which runs once); one
    inside an if / case / loop body, in a heredoc, after a cd, after an earlier command joined by && or ||, or after a
    top-level exit is refused (script_unreadable), and so is one in a function no reached call runs"""

    def __init__(self, root, rel, where, package, require_gpu, seen, argv, out):
        self.root, self.rel, self.package, self.require_gpu = root, rel, package, require_gpu
        self.seen, self.out = seen | {rel}, out
        self.here = f'{where} -> {rel}'
        self.arrays: dict[str, list[str] | None] = {}
        self.funcs: dict[str, list[tuple[int, str]]] = {}
        self.called: set[str] = set()
        self.taint: tuple[int, str] | None = None   # the first command on the path not known to leave it unchanged
        self.set_e = False                           # set -e in force on the path (reached, before any taint)
        self.assigned: set[str] = set()              # variables assigned on the path from a literal or mktemp
        lines, bodies = _logical_lines((root / rel).read_text(encoding='utf-8').split('\n'))
        for n, text in bodies:
            if CARGO_TEST.search(text) and not re.search(r'(^|\s)--no-run(\s|$)', text):
                self.refuse(n, 'is in a heredoc body (data, not a command this script runs)')
        top = self.split_functions(lines)
        self.run(top, None if argv is None else list(argv), None, frozenset())
        for name, body in self.funcs.items():
            if name not in self.called and any(CARGO_TEST.search(t) and not re.search(r'(^|\s)--no-run(\s|$)', t)
                                               for _, t in body):
                self.refuse(body[0][0] if body else 0, f'is in function {name}, which no call the checker reaches runs')

    def refuse(self, n, why):
        SCRIPT_FINDINGS.append(f'script_unreadable: {self.rel}:{n}: `cargo test` {why}: '
                               f'the checker cannot tell that this invocation runs')

    def split_functions(self, lines):
        top: list[tuple[int, str]] = []
        k = 0
        while k < len(lines):
            n, text = lines[k]
            m = FUNC_DEF.match(text)
            opens = m and ('(' in text or text.lstrip().startswith('function ')) and (
                text.rstrip().endswith('{') or (k + 1 < len(lines) and lines[k + 1][1].strip() == '{'))
            if not opens:
                top.append((n, text))
                k += 1
                continue
            indent, name = m.group(1), m.group(2)
            k += 1 if text.rstrip().endswith('{') else 2
            body = []
            while k < len(lines) and not re.match(rf'^{re.escape(indent)}\}}\s*$', lines[k][1]):
                body.append(lines[k])
                k += 1
            if k == len(lines):
                SCRIPT_FINDINGS.append(f'script_unreadable: {self.rel}:{n}: function {name} has no closing brace '
                                       f'at its own indent: the checker cannot tell where it ends')
                return top
            self.funcs[name] = body
            k += 1
        return top

    def run(self, lines, argv, reason, active):
        stack: list[str] = []
        for n, text in lines:
            m = ARRAY.match(text)
            if m:
                if not _inert_value(m.group(2)):
                    self.taint = self.taint or (n, m.group(1) + '=(...)')
                try:
                    self.arrays[m.group(1)] = shlex.split(m.group(2))
                except ValueError:
                    self.arrays[m.group(1)] = None
                continue
            if not text.strip():
                continue
            try:
                segs = _segments(text)
            except ValueError:
                if CARGO_TEST.search(text):
                    self.refuse(n, 'is on a line the checker cannot split into shell words')
                continue
            for sep, toks in segs:
                while toks and (toks[0] in ('then', 'else', 'do', '{', '!', '(', ')')
                                or (stack and stack[-1] == 'case' and toks[0].endswith(')'))):
                    toks = toks[1:]
                if not toks:
                    continue
                kw = toks[0]
                body = any(k != 'brace' for k in stack)
                why = reason or ('is inside an if / case / loop body' if body else None) \
                    or ('follows an earlier command joined by && or ||' if sep in ('&&', '||') else None)
                if kw in ('if', 'while', 'until'):
                    self.command(n, toks[1:], argv, why, active)
                    stack.append('if' if kw == 'if' else 'loop')
                elif kw == 'elif':
                    self.command(n, toks[1:], argv, reason or 'is inside an if / case / loop body', active)
                elif kw in ('for', 'select'):
                    stack.append('loop')
                elif kw == 'case':
                    stack.append('case')
                elif kw in ('fi', 'done', 'esac', '}'):
                    if stack:
                        stack.pop()
                else:
                    self.command(n, toks, argv, why, active)
            if text.rstrip().endswith('{') and not FUNC_DEF.match(text):
                stack.append('brace')

    def command(self, n, toks, argv, why, active):
        whole = toks
        while toks and re.match(r'^[A-Za-z_]\w*=', toks[0]):
            name = toks[0].split('=', 1)[0]
            if toks[1:] and build_prefix([toks[0]]):
                why = why or f'runs with {name} set in front, which changes what cargo builds'
            toks = toks[1:]
        at0 = next((i for i in range(len(toks) - 1) if toks[i] == 'cargo' and toks[i + 1] == 'test'), None)
        is_cargo_test = at0 is not None and front_reason(toks[:at0], self.root) is None
        if not is_cargo_test and not _inert(whole, self.set_e, self.assigned):
            # recorded before it runs: a cargo test after it (here or in a later line) is refused
            mark = (n, ' '.join(whole[:3]))
        else:
            mark = None
        if not toks:
            self.taint = self.taint or mark
            if why is None and not self.taint:
                for t in whole:
                    name, _, value = t.partition('=')
                    if LITERAL_VALUE.match(value) or MKTEMP.match(t):
                        self.assigned.add(name)
            return
        if why is None and self.taint and not (toks[0] in self.funcs):
            why = f'follows `{self.taint[1]}` (line {self.taint[0]}), which is not a command known to leave the path unchanged'
        head = toks[0]
        if head in self.funcs:
            if head in active:
                return
            if why is None and not self.taint:
                self.called.add(head)
            self.run(self.funcs[head], self.expand(n, toks[1:], argv, strict=False),
                     why or (f'follows `{self.taint[1]}` (line {self.taint[0]}), which is not a command known to '
                             f'leave the path unchanged' if self.taint else None), active | {head})
            return
        self.taint = self.taint or mark
        if toks[0] == 'set' and why is None and not self.taint and any(
                re.fullmatch(r'-[a-z]*e[a-z]*', a) for a in toks[1:]):
            self.set_e = True
        sub = called_script(toks, self.root)
        if sub and sub[0] not in self.seen:
            _ScriptReader(self.root, sub[0], self.here, self.package, self.require_gpu, self.seen,
                          self.expand(n, sub[1], argv, strict=False), self.out).reread(why)
        at = next((i for i in range(len(toks) - 1) if toks[i] == 'cargo' and toks[i + 1] == 'test'), None)
        if at is None:
            return
        front = front_reason(toks[:at], self.root)
        if front:
            # the command in front decides whether and how the cargo test runs: resolved, refused when unknown
            self.refuse(n, front)
            return
        rest = toks[at + 2:]
        head_args = rest[:rest.index('--')] if '--' in rest else rest
        head_args, _ = _split_redirects(head_args)
        why = why or cargo_args_reason(head_args)
        if '--no-run' in head_args:
            if why is None:
                self.out.append(Invocation(f'{self.here}:{n}', [], no_run=True))
            return
        if why:
            self.refuse(n, why)
            return
        args = self.expand(n, head_args, argv)
        if args is not None:
            self.out.append(parse_invocation(f'{self.here}:{n}', args, self.package, self.require_gpu))

    def reread(self, why):
        # a nested script called from a refused position: its cargo tests inherit the refusal
        if why is None:
            return
        for k in range(len(self.out) - 1, -1, -1):
            if self.out[k].where.startswith(self.here + ':'):
                SCRIPT_FINDINGS.append(f'script_unreadable: {self.out[k].where}: `cargo test` is in a script '
                                       f'called where it {why}')
                del self.out[k]

    def expand(self, n, toks, argv, strict=True):
        """the words after expansion; argv None = the arguments of a call the checker could not read. A call's
        arguments are expanded lazily (strict=False gives None, no finding): only a cargo test that uses them needs them"""
        out: list[str] = []
        for t in toks:
            if t in ('$@', '${@}'):
                if argv is None:
                    if strict:
                        SCRIPT_FINDINGS.append(f'script_unreadable: {self.rel}:{n}: `cargo test` の引数の {t} は、'
                                               f'読めない引数で呼ばれた呼び出しのもの: この呼び出しが走らせる file と '
                                               f'feature を数えられない')
                    return None
                out += argv
                continue
            m = re.fullmatch(r'\$\{([A-Za-z_]\w*)\[@\]\}', t)
            if m and self.arrays.get(m.group(1)) is not None:
                out += self.arrays[m.group(1)]
                continue
            if '$' in t:
                if not strict:
                    return None
                SCRIPT_FINDINGS.append(f'script_unreadable: {self.rel}:{n}: `cargo test` の引数の {t} を読めない '
                                       f'(1 行の配列 name=(...) の "${{name[@]}}" と "$@" 以外の展開): '
                                       f'この呼び出しが走らせる file と feature を数えられない')
                return None
            out.append(t)
        return out


def script_invocations(root: Path, rel: str, where: str, package: Package, require_gpu: bool,
                       seen: frozenset = frozenset(), argv: list[str] | None = None) -> list[Invocation]:
    """the cargo test invocations a run of a repo script reaches (see _ScriptReader)"""
    out: list[Invocation] = []
    _ScriptReader(root, rel, where, package, require_gpu, seen, [] if argv is None else argv, out)
    return out


def _collect_runs(step: list[str], key_indent: int, wd, where: str, package: Package, invs: list,
                  require_gpu: bool = False, root: Path | None = None) -> None:
    i = 0
    while i < len(step):
        ln = step[i]
        m = re.match(r'^(\s*)run:\s*(.*)$', ln)
        if not m or _indent(ln) != key_indent:
            i += 1
            continue
        script, i = _scalar(step, i, key_indent, m.group(2))
        if not _is_root(wd):
            continue
        for toks in _run_commands(script):
            sub = called_script(toks, root)
            if sub:
                if any('$' in a for a in sub[1]):
                    SCRIPT_FINDINGS.append(f'script_unreadable: {where}: {sub[0]} に渡す引数の $ を読めない')
                    continue
                invs += script_invocations(root, sub[0], where, package, require_gpu, argv=sub[1])
                # a wrapper (`scripts/run_tests.sh N -- cargo test ...`) gets the cargo test as its arguments:
                # the command's own cargo test is still read below
            for t in range(len(toks) - 1):
                if toks[t] == 'cargo' and toks[t + 1] == 'test':
                    rest = toks[t + 2:]
                    bad = front_reason(toks[:t], root) or cargo_args_reason(rest[:rest.index('--')] if '--' in rest else rest)
                    if bad:
                        # the same rule as in front of a command in a script
                        SCRIPT_FINDINGS.append(f'script_unreadable: {where}: `cargo test` {bad}: the checker cannot '
                                               f'tell which arms this invocation compiles')
                        break
                    # a VAR=value prefix on the command sets the env for this command only
                    prefix = {a.split('=', 1)[0]: a.split('=', 1)[1] for a in toks[:t] if re.match(r'^[A-Za-z_]\w*=', a)}
                    req = require_gpu or any(prefix.get(v) == '1' for v in REQUIRE_VARS)
                    invs.append(parse_invocation(where, _split_redirects(toks[t + 2:])[0], package, req))
                    break


# ---------------------------------------------------------------- 突合


GPU_RECEIPT_RULE = 'scripts/gpu-receipt-suites.txt'


def gpu_receipt_suites(root: Path) -> tuple[dict[str, int], list[str]]:
    """({suite: min}, problems) from the repository's GPU receipt rule (absent: no suites, no problems).

    A suite listed there runs on a real GPU machine and is held at landing by the GPU receipt rule of the CI evidence
    receipt (the landing tool's GPU receipt rule, which reads the same file): the landing of a change under the
    file's paths needs a receipt for the landing tree with every listed suite at its min. A listed suite therefore
    counts here as run with every feature of the crate and the device required. The file must be one that rule can
    apply: at least one path line and one suite line, each min a positive integer; otherwise it is a finding."""
    f = root / GPU_RECEIPT_RULE
    if not f.is_file():
        return {}, []
    paths, suites, problems = 0, {}, []
    for n, raw in enumerate(f.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == 'path' and len(parts) == 2:
            paths += 1
        elif parts[0] == 'suite' and len(parts) == 3 and re.fullmatch(r'[1-9][0-9]*', parts[2]) and parts[1] not in suites:
            suites[parts[1]] = int(parts[2])
        else:
            problems.append(f'gpu_receipt_rule: {GPU_RECEIPT_RULE}:{n}: not a `path <glob>` or `suite <name> <min>` line '
                            f'with a positive min and a suite listed once: {raw.strip()!r}')
    if not paths:
        problems.append(f'gpu_receipt_rule: {GPU_RECEIPT_RULE}: no path line (the receipt rule would hold no change)')
    if not suites:
        problems.append(f'gpu_receipt_rule: {GPU_RECEIPT_RULE}: no suite line')
    for name in suites:
        if not (root / 'tests' / f'{name}.rs').is_file():
            problems.append(f'gpu_receipt_rule: {GPU_RECEIPT_RULE}: suite {name} has no tests/{name}.rs')
    return ({} if problems else suites), problems


def check(root: Path) -> tuple[list[str], dict]:
    package = load_package(root / 'Cargo.toml')
    files = [scan_test_file(p) for p in sorted((root / 'tests').glob('*.rs'))]
    invs: list[Invocation] = []
    SCRIPT_FINDINGS.clear()
    wf_dir = root / '.github' / 'workflows'
    for wf in sorted(list(wf_dir.glob('*.yml')) + list(wf_dir.glob('*.yaml'))):
        invs += scan_workflow(wf, package)

    stats = {'files': len(files), 'invocations': len(invs),
             'cfgs': sum(len(f.file_cfgs) + len(f.item_cfgs) for f in files)}
    violations: list[str] = []
    stats['script_runs'] = sum(1 for i in invs if ' -> ' in i.where)
    if not files:
        violations.append('empty_scan: tests/*.rs が 0 件 (tests/ が無いか、検査器が何も見ていない)')
    if not invs:
        violations.append('empty_scan: push / pull_request で走る `cargo test` が workflow に 0 件')
    if violations:
        return violations, stats
    # a script line the checker cannot read is a finding of its own, and the comparison still runs without it
    violations += SCRIPT_FINDINGS
    receipt_suites, rule_problems = gpu_receipt_suites(root)
    violations += rule_problems
    receipt = Invocation(where=f'the GPU receipt ({GPU_RECEIPT_RULE})', args=[], all_features=True, require_gpu=True)
    stats['receipt_suites'] = len(receipt_suites)

    gpu_runs = gpu_files = 0
    for tf in files:
        rel = tf.path.relative_to(root).as_posix()
        stem = tf.path.stem
        runners = [(inv, enabled_features(inv, package)) for inv in invs if runs_file(inv, stem)]
        if stem in receipt_suites:
            runners.append((receipt, enabled_features(receipt, package)))
        # a file with gpu tests (or gpu arms) must run at least once with the gpu feature where its device must be
        # present: a test that skips without an adapter reports ok, so only a run with a REQUIRE_VARS variable set
        # turns a missing device into a failure (skip-tolerant runs on device-less runners do not count)
        if any(mentions_gpu(t) for _, _, t in tf.file_cfgs + tf.item_cfgs):
            gpu_files += 1
            runs = [inv for inv, feats in runners if 'gpu' in feats and not inv.no_run]
            gpu_runs += len(runs)
            if runs and not any(inv.require_gpu for inv in runs):
                violations.append(
                    f'gpu_unrequired: {rel}: every run with the gpu feature ({", ".join(i.where for i in runs)}) '
                    f'lacks {REQUIRE_GPU}=1 (or ALICE_SDF_REQUIRE_METAL=1): a test that skips without a device would pass')

        def satisfied(feats, extra=None):
            trees = [t for _, _, t in tf.file_cfgs] + ([extra] if extra else [])
            return eval_cfg(('all', trees), feats) is not False

        if not any(satisfied(feats) for _, feats in runners):
            need = ' かつ '.join(f'cfg({e})' for _, e, _ in tf.file_cfgs) or '(cfg なし)'
            violations.append(
                f'unrun: {rel}: {need} を満たす feature で {stem} を走らせる `cargo test` が CI に無い '
                f'(この file の test は CI で 0 本実行になる)')
            continue
        for line, expr, tree in tf.item_cfgs:
            if not any(satisfied(feats, tree) for _, feats in runners):
                violations.append(
                    f'unrun_item: {rel}:{line}: cfg({expr}) を満たす feature で {stem} を走らせる '
                    f'`cargo test` が CI に無い (この arm は CI で compile されない)')
    stats['gpu_runs'] = gpu_runs
    # gpu files that no step runs with the gpu feature are already unrun findings; with none of those, 0 gpu runs
    # means the check itself read nothing
    if gpu_files and gpu_runs == 0 and not any(v.startswith('unrun') for v in violations):
        violations.append('empty_scan: gpu test files exist and no CI step runs one with the gpu feature (the device check read nothing)')
    return violations, stats


def main() -> int:
    # Windows の stdout は locale 既定 (cp1252) で、日本語の集計行を print すると
    # UnicodeEncodeError で落ちる (2026-10-04 windows-latest で実測)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    args = ap.parse_args()
    root = Path(args.root).resolve()
    violations, stats = check(root)
    for v in violations:
        print(v, file=sys.stderr)
    print(f"ci-test-coverage: test file {stats['files']} / feature cfg {stats['cfgs']} / "
          f"cargo test {stats['invocations']} を突合、{len(violations)} violation(s)")
    return 1 if violations else 0


if __name__ == '__main__':
    sys.exit(main())
