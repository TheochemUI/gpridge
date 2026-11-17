#!/usr/bin/env python3
"""Fail when a documented gprn or gprd command uses a flag the driver lacks.

The script reads every shell block of the documentation:

* "#+begin_src bash" and "#+begin_src sh" blocks in README.org and in every
  .org file under docs/orgmode/, whether or not the block is executed;
* fenced bash and sh blocks in the Markdown pages that Sphinx includes or
  ships for contributors and agents (README.md, CONTRIBUTING.md, AGENTS.md
  and docs/*.md).

In each block it finds the commands that run gprn or gprd, also behind an
environment assignment, mpirun, srun, time, env or bash -c, and takes every
token that starts with two dashes after the executable. Each flag must be a
flag in the generated reference of that driver, docs/cli_reference.md for
gprn and docs/cli_reference_gprd.md for gprd. A flag that exists only in the
other driver is reported as such.

    python scripts/check_doc_cli_flags.py              # check the documentation
    python scripts/check_doc_cli_flags.py --self-test  # test the parser

The script needs only the standard library. It exits 1 and prints
file:line for every flag that the reference does not list.
"""

from __future__ import annotations

import argparse
import difflib
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = {
    "gprn": ROOT / "docs" / "cli_reference.md",
    "gprd": ROOT / "docs" / "cli_reference_gprd.md",
}
ORG_BLOCK = re.compile(
    r"^[ \t]*#\+begin_src[ \t]+(?:bash|sh)\b[^\n]*\n(.*?)^[ \t]*#\+end_src",
    re.S | re.M | re.I,
)
MD_BLOCK = re.compile(
    r"^[ \t]*(`{3,})[ \t]*(?:bash|sh)\b[^\n]*\n(.*?)^[ \t]*\1[ \t]*$",
    re.S | re.M | re.I,
)
FLAG = re.compile(r"--[A-Za-z0-9][\w-]*")
DRIVERS = ("gprn", "gprd")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1")


@dataclass
class Use:
    path: Path
    line: int
    driver: str
    flag: str


def reference_flags(path: Path) -> set[str]:
    """Flags in the first cell of every table row of a generated reference page."""
    flags: set[str] = set()
    for line in path.read_text().splitlines():
        if not line.startswith("| `--"):
            continue
        first = re.split(r"(?<!\\)\|", line)[1]
        flags.update(FLAG.findall(first))
    return flags


def logical_lines(block: str, first_line: int):
    """Yield (line number, text) with backslash continuations joined and here-document bodies removed."""
    lines = block.splitlines()
    i = 0
    while i < len(lines):
        start = i
        text = lines[i]
        while text.rstrip().endswith("\\") and i + 1 < len(lines):
            i += 1
            text = text.rstrip()[:-1] + " " + lines[i].strip()
        i += 1
        yield first_line + start, text
        heredoc = HEREDOC.search(text)
        if heredoc:
            delimiter = heredoc.group(2)
            while i < len(lines) and lines[i].strip() != delimiter:
                i += 1
            i += 1


def tokens_of(text: str) -> list[str]:
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return text.split()


def is_driver(token: str) -> str | None:
    core = token.strip("`\"'(){}$ ")
    name = core.rsplit("/", 1)[-1]
    return name if name in DRIVERS else None


def statements(tokens: list[str]) -> list[list[str]]:
    """Split a token list at the control operators of the shell."""
    out: list[list[str]] = [[]]
    for token in tokens:
        if (
            token
            and set(token) <= set(";&|()<>")
            and token not in ("<", ">", ">>", "<<", ">&", "<&")
        ):
            out.append([])
        else:
            out[-1].append(token)
    return [s for s in out if s]


WRAPPERS = {
    "mpirun",
    "mpiexec",
    "srun",
    "time",
    "env",
    "nice",
    "timeout",
    "taskset",
    "numactl",
    "setarch",
    "sudo",
    "nohup",
    "exec",
    "command",
    "valgrind",
    "perf",
    "strace",
    "stdbuf",
    "xargs",
    "gdb",
    "pixi",
    "mamba",
    "micromamba",
    "conda",
    "uv",
}
SHELLS = {"bash", "sh", "zsh"}
KEYWORDS = {"do", "then", "else", "elif", "if", "while", "until", "!", "{", "time"}
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def command_word(statement: list[str]) -> int | None:
    """Index of the command word after assignments and shell keywords."""
    for index, token in enumerate(statement):
        if ASSIGNMENT.match(token) or token in KEYWORDS - {"time"}:
            continue
        return index
    return None


def flags_after(statement: list[str], index: int):
    for arg in statement[index + 1 :]:
        if arg == "--":
            break
        if arg.startswith("--") and FLAG.match(arg):
            yield FLAG.match(arg).group(0)


def driver_flags(tokens: list[str]):
    """Yield (driver, flag) for each driver invocation in one logical line.

    The driver must be the command word or follow a wrapper such as mpirun,
    so that a value like --gprn build/gprn passed to another script is not
    taken for an invocation.
    """
    for statement in statements(tokens):
        start = command_word(statement)
        if start is None:
            continue
        word = statement[start].strip("`\"'(){}$ ").rsplit("/", 1)[-1]
        if word in SHELLS and "-c" in statement[start + 1 :]:
            position = statement.index("-c", start + 1)
            if position + 1 < len(statement):
                yield from driver_flags(tokens_of(statement[position + 1]))
            continue
        if is_driver(statement[start]):
            for flag in flags_after(statement, start):
                yield is_driver(statement[start]), flag
        elif word in WRAPPERS:
            for index in range(start + 1, len(statement)):
                driver = is_driver(statement[index])
                if driver:
                    for flag in flags_after(statement, index):
                        yield driver, flag
                    break


def uses_in_text(path: Path, text: str, pattern: re.Pattern, group: int) -> list[Use]:
    uses: list[Use] = []
    for m in pattern.finditer(text):
        body = m.group(group)
        first = text.count("\n", 0, m.start(group)) + 1
        for number, line in logical_lines(body, first):
            for driver, flag in driver_flags(tokens_of(line)):
                uses.append(Use(path, number, driver, flag))
    return uses


def documents() -> list[tuple[Path, re.Pattern, int]]:
    found: list[tuple[Path, re.Pattern, int]] = []
    readme = ROOT / "README.org"
    if readme.exists():
        found.append((readme, ORG_BLOCK, 1))
    for path in sorted((ROOT / "docs" / "orgmode").rglob("*.org")):
        found.append((path, ORG_BLOCK, 1))
    for path in [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "AGENTS.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]:
        if path.exists():
            found.append((path, MD_BLOCK, 2))
    return found


def check() -> int:
    known = {driver: reference_flags(path) for driver, path in REFERENCES.items()}
    for driver, flags in known.items():
        if not flags:
            print(
                f"{REFERENCES[driver]}: no flags found; run scripts/gen_cli_reference.py --write",
                file=sys.stderr,
            )
            return 1
    errors: list[str] = []
    n_files = n_uses = 0
    for path, pattern, group in documents():
        uses = uses_in_text(path, path.read_text(), pattern, group)
        n_files += bool(uses)
        n_uses += len(uses)
        for use in uses:
            if use.flag in known[use.driver]:
                continue
            other = "gprd" if use.driver == "gprn" else "gprn"
            where = f"{use.path.relative_to(ROOT)}:{use.line}"
            if use.flag in known[other]:
                errors.append(
                    f"{where}: {use.flag} is not a {use.driver} flag; "
                    f"it is a {other} flag ({REFERENCES[use.driver].name} does not list it)"
                )
                continue
            near = difflib.get_close_matches(use.flag, sorted(known[use.driver]), n=1)
            hint = f"; closest is {near[0]}" if near else ""
            errors.append(
                f"{where}: {use.flag} is not in {REFERENCES[use.driver].name}{hint}"
            )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(
            f"{len(errors)} unknown flag(s) in documented gprn/gprd commands",
            file=sys.stderr,
        )
        return 1
    print(
        f"documented gprn/gprd flags match the CLI reference ({n_uses} flags in {n_files} files)"
    )
    return 0


SELF_TESTS = [
    (
        "gprn --reactant a.con --product b.con --nimages 8",
        [("gprn", "--reactant"), ("gprn", "--product"), ("gprn", "--nimages")],
    ),
    (
        "mpirun -n 4 ./builddir/gprd --pos x.con --bogus",
        [("gprd", "--pos"), ("gprd", "--bogus")],
    ),
    (
        "OMP_NUM_THREADS=1 gprn --potential=lj --seed 1",
        [("gprn", "--potential"), ("gprn", "--seed")],
    ),
    ("gprn --help | grep -- --bogus", [("gprn", "--help")]),
    ("test -x builddir/gprn && echo ok", []),
    ("gprn --a 1 && gprd --b 2", [("gprn", "--a"), ("gprd", "--b")]),
    ('bash -c "gprn --inner 1"', [("gprn", "--inner")]),
    ("gprn --a 1 # gprn --commented", [("gprn", "--a")]),
    ("echo --not-a-driver-flag", []),
    ("$(builddir/gprn --list-potentials)", [("gprn", "--list-potentials")]),
    ("python scripts/validate_saddle.py --oracle-stencil m.json", []),
    ("python3 bench/run.py --gprn build-uma/gprn --out r1", []),
    ("for r in 1 2; do gprn --loop 1; done", [("gprn", "--loop")]),
    ("taskset -c 1 setarch -R ./build/gprd --pos p.con", [("gprd", "--pos")]),
]


def self_test() -> int:
    failures = 0
    for text, expected in SELF_TESTS:
        got = list(driver_flags(tokens_of(text)))
        if got != expected:
            failures += 1
            print(f"FAIL {text!r}: expected {expected}, got {got}", file=sys.stderr)
    block = "gprn --a \\\n  --b 1\ncat > run.toml <<'EOF'\ngprn --not-checked\nEOF\ngprd --c\n"
    got = [
        (n, d, f)
        for n, line in logical_lines(block, 10)
        for d, f in driver_flags(tokens_of(line))
    ]
    want = [(10, "gprn", "--a"), (10, "gprn", "--b"), (15, "gprd", "--c")]
    if got != want:
        failures += 1
        print(
            f"FAIL continuation and here-document: expected {want}, got {got}",
            file=sys.stderr,
        )
    sample = "#+begin_src bash :eval no :why x\ngprn --z\n#+end_src\n"
    uses = uses_in_text(Path("x.org"), sample, ORG_BLOCK, 1)
    if [(u.line, u.flag) for u in uses] != [(2, "--z")]:
        failures += 1
        print(
            f"FAIL org block extraction: {[(u.line, u.flag) for u in uses]}",
            file=sys.stderr,
        )
    fenced = "text\n```bash\ngprd --pos p.con\n```\n"
    uses = uses_in_text(Path("x.md"), fenced, MD_BLOCK, 2)
    if [(u.line, u.flag) for u in uses] != [(3, "--pos")]:
        failures += 1
        print(
            f"FAIL markdown block extraction: {[(u.line, u.flag) for u in uses]}",
            file=sys.stderr,
        )
    if failures:
        return 1
    print(f"check_doc_cli_flags self-test passed ({len(SELF_TESTS) + 3} cases)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--self-test", action="store_true", help="run the parser tests and exit"
    )
    args = ap.parse_args()
    return self_test() if args.self_test else check()


if __name__ == "__main__":
    sys.exit(main())
