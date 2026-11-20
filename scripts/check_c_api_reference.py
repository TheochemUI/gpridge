#!/usr/bin/env python3
"""Fail when a function of the C API is not documented.

abi/gpr_optim_c.symbols lists every exported function and is checked
against the header by scripts/check_c_abi.py. A function reaches a release
only when all three of these hold:

1. docs/orgmode/reference/bindings/c.org names it.
2. docs/orgmode/reference/bindings/c_functions.org has one row for it with
   five filled cells: purpose, units and extents, ownership and failure.
3. gpr/capi/gpr_optim_c.h gives its declaration a documentation comment.

The check also reports a row for a name that the symbol list does not hold,
and a row whose first cell names a function in any other form than
=gpr_name=, since such a row would escape the one-row count. It reads text
files and needs only the standard library.

    check_c_api_reference.py              check the repository
    check_c_api_reference.py --self-test  run the checks on built-in samples
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ROOT / "abi" / "gpr_optim_c.symbols"
HEADER = ROOT / "gpr" / "capi" / "gpr_optim_c.h"
BINDINGS = ROOT / "docs" / "orgmode" / "reference" / "bindings"
PAGE = BINDINGS / "c.org"
TABLES = BINDINGS / "c_functions.org"

COLUMNS = ("Function", "Purpose", "Units and extents", "Ownership", "Failure")


def symbols(text: str) -> list[str]:
    names = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("abi "):
            continue
        names.append(line)
    return names


def undocumented_in_page(names: list[str], page: str) -> list[str]:
    return [
        name
        for name in names
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", page)
    ]


FUNCTION_CELL = re.compile(r"=(gpr_[A-Za-z0-9_]+)=")


def table_lines(text: str) -> list[list[str]]:
    """Cells of every table line."""
    return [
        [c.strip() for c in line.strip().strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|")
    ]


def table_rows(text: str) -> dict[str, list[list[str]]]:
    """Rows of the function tables, keyed by the function name."""
    rows: dict[str, list[list[str]]] = {}
    for cells in table_lines(text):
        match = FUNCTION_CELL.fullmatch(cells[0])
        if match:
            rows.setdefault(match.group(1), []).append(cells)
    return rows


def table_problems(names: list[str], text: str) -> list[str]:
    rows = table_rows(text)
    problems = []
    for name in names:
        found = rows.get(name, [])
        if not found:
            problems.append(f"{name}: no row in c_functions.org")
        elif len(found) > 1:
            problems.append(f"{name}: {len(found)} rows in c_functions.org")
        else:
            cells = found[0]
            if len(cells) != len(COLUMNS):
                problems.append(f"{name}: {len(cells)} cells, expected {len(COLUMNS)}")
            else:
                for title, cell in zip(COLUMNS, cells):
                    if not cell:
                        problems.append(f"{name}: empty {title} cell")
    known = set(names)
    for name in rows:
        if name not in known:
            problems.append(f"{name}: row for a function that the symbol list lacks")
    for cells in table_lines(text):
        if "gpr_" in cells[0] and not FUNCTION_CELL.fullmatch(cells[0]):
            problems.append(f"{cells[0]}: first cell is not one =function= name")
    return problems


def blank_comments(text: str) -> str:
    """Text with comments and preprocessor lines replaced by spaces, so that
    offsets and line breaks stay those of the original."""

    def blank(match: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    text = re.sub(r"/\*.*?\*/", blank, text, flags=re.S)
    text = re.sub(r"//[^\n]*", blank, text)
    return re.sub(r"(?m)^[ \t]*#[^\n]*(?:\\\n[^\n]*)*", blank, text)


def header_problems(names: list[str], header: str) -> list[str]:
    """Functions whose declaration has no /** */ comment before it."""
    blanked = blank_comments(header)
    problems = []
    for name in names:
        match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(", blanked)
        if match is None:
            problems.append(f"{name}: no declaration in the header")
            continue
        start = max(
            blanked.rfind(";", 0, match.start()),
            blanked.rfind("}", 0, match.start()),
            blanked.rfind("{", 0, match.start()),
        )
        begin = start + 1
        while begin < match.start() and blanked[begin].isspace():
            begin += 1
        before = header[:begin].rstrip()
        if not before.endswith("*/"):
            problems.append(f"{name}: no documentation comment in the header")
            continue
        comment_start = before.rfind("/*")
        if not before[comment_start:].startswith("/**"):
            problems.append(f"{name}: the comment before it is not a /** */ comment")
    return problems


def check(
    symbol_text: str, page: str, table_text: str, header: str
) -> dict[str, list[str]]:
    names = symbols(symbol_text)
    duplicates = [n for n, c in Counter(names).items() if c > 1]
    return {
        "symbol list": [f"{n}: listed twice" for n in duplicates],
        "c.org": [f"{n}: not named" for n in undocumented_in_page(names, page)],
        "c_functions.org": table_problems(names, table_text),
        "gpr_optim_c.h": header_problems(names, header),
    }


def report(problems: dict[str, list[str]], count: int) -> int:
    failed = 0
    for where, items in problems.items():
        if items:
            failed += len(items)
            print(f"{where}: {len(items)} problem(s)")
            for item in items:
                print(f"  {item}")
    if failed:
        return 1
    print(f"C reference documents all {count} functions of {SYMBOLS.name}")
    return 0


SAMPLE_HEADER = """\
#ifdef __cplusplus
extern "C" {
#endif
/** @brief Documented. */
int gpr_ok(int x);
/* A plain comment is not a documentation comment. */
int gpr_plain(int x);
int gpr_bare(int x);

/**
 * @brief Documented over a line break.
 */
GPR_API int
gpr_wrapped(int x);
#ifdef __cplusplus
}
#endif
"""

SAMPLE_TABLE = """\
| Function | Purpose | Units and extents | Ownership | Failure |
|----------+---------+-------------------+-----------+---------|
| =gpr_ok= | a | b | c | d |
| =gpr_plain= | a | b | c | d |
| =gpr_plain= | a | b | c | d |
| =gpr_bare= | a | | c | d |
| =gpr_ok= (ABI 1.0) | a | b | c | d |
| =gpr_stale= | a | b | c | d |
"""


def self_test() -> int:
    names = ["gpr_ok", "gpr_plain", "gpr_bare", "gpr_wrapped"]
    got = header_problems(names, SAMPLE_HEADER)
    want = [
        "gpr_plain: the comment before it is not a /** */ comment",
        "gpr_bare: no documentation comment in the header",
    ]
    if got != want:
        print(f"header check: got {got}, want {want}")
        return 1
    got = table_problems(names, SAMPLE_TABLE)
    want = [
        "gpr_plain: 2 rows in c_functions.org",
        "gpr_bare: empty Units and extents cell",
        "gpr_wrapped: no row in c_functions.org",
        "gpr_stale: row for a function that the symbol list lacks",
        "=gpr_ok= (ABI 1.0): first cell is not one =function= name",
    ]
    if got != want:
        print(f"table check: got {got}, want {want}")
        return 1
    if undocumented_in_page(names, "gpr_ok gpr_okay") != [
        "gpr_plain",
        "gpr_bare",
        "gpr_wrapped",
    ]:
        print("page check: a prefix of a longer name must not count")
        return 1
    print("check_c_api_reference self-test passed")
    return 0


def main(argv: list[str]) -> int:
    if argv[1:] == ["--self-test"]:
        return self_test()
    symbol_text = SYMBOLS.read_text(encoding="utf-8")
    problems = check(
        symbol_text,
        PAGE.read_text(encoding="utf-8"),
        TABLES.read_text(encoding="utf-8"),
        HEADER.read_text(encoding="utf-8"),
    )
    return report(problems, len(symbols(symbol_text)))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
