"""Library sources that call <cstdlib> include that header themselves.

A transitive include is not enough: the translation unit or installed
header that names abort, getenv, the strto* converters, the allocation
functions, exit, or EXIT_* has to include <cstdlib> directly.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS = (
    "abort",
    "getenv",
    "malloc",
    "calloc",
    "realloc",
    "free",
    "exit",
    "strtod",
    "strtof",
    "strtol",
    "strtold",
    "strtoll",
    "strtoul",
    "strtoull",
)
MACROS = ("EXIT_SUCCESS", "EXIT_FAILURE")
STD_CALL = re.compile(r"\bstd::(?:" + "|".join(FUNCTIONS) + r")\b")
MACRO = re.compile(r"\b(?:" + "|".join(MACROS) + r")\b")
BARE_CALL = re.compile(r"(?<![:\w.])(?:" + "|".join(FUNCTIONS) + r")\s*\(")
INCLUDE = re.compile(r"^\s*#\s*include\s*<cstdlib>\s*$", re.M)
STD_HEADER = re.compile(r"^\s*#\s*include\s*<([a-z_][a-z0-9_]*)>\s*$", re.M)
SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx"}


def _strip(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*?$", "", text, flags=re.M)
    text = re.sub(r'"(?:\\.|[^"\\])*"', '""', text)
    text = re.sub(r"'(?:\\.|[^'\\])*'", "''", text)
    return text


def _uses_cstdlib(text: str) -> bool:
    stripped = _strip(text)
    return bool(
        STD_CALL.search(stripped)
        or MACRO.search(stripped)
        or BARE_CALL.search(stripped)
    )


def _installed_gpr_headers() -> list[Path]:
    meson = (ROOT / "meson.build").read_text(encoding="utf-8")
    marker = "_impl_headers = {"
    start = meson.index(marker) + len("_impl_headers = ")
    depth = 0
    end = start
    for end in range(start, len(meson)):
        if meson[end] == "{":
            depth += 1
        elif meson[end] == "}":
            depth -= 1
            if depth == 0:
                break
    block = meson[start : end + 1]
    headers: list[Path] = []
    parts = re.split(r"\n\s*'([^']+)':\s*\[", block)
    pairs = zip(parts[1::2], parts[2::2])
    for subdir, body in pairs:
        if not subdir.startswith("gpr/"):
            continue
        array = body.split("]", 1)[0]
        for name in re.findall(r"'([^']+)'", array):
            headers.append(ROOT / subdir / name)
    if not headers:
        raise AssertionError("installed gpr headers were not found")
    return headers


def _library_sources() -> list[Path]:
    units = [
        path
        for path in (ROOT / "gpr").rglob("*")
        if path.suffix in SOURCE_SUFFIXES and path.is_file()
    ]
    return sorted(set(units) | set(_installed_gpr_headers()))


def test_cstdlib_users_include_cstdlib_directly() -> None:
    missing = []
    for path in _library_sources():
        text = path.read_text(encoding="utf-8")
        if _uses_cstdlib(text) and not INCLUDE.search(text):
            missing.append(path.relative_to(ROOT).as_posix())
    assert missing == []


def _first_standard_header_group(text: str) -> list[str]:
    """The opening run of C++ standard headers, in source order.

    Later includes, including ones guarded by a backend macro, stay where
    they are. This checks only the group the direct <cstdlib> line joins.
    """
    headers: list[str] = []
    started = False
    for line in text.splitlines():
        match = STD_HEADER.match(line)
        if match:
            headers.append(match.group(1))
            started = True
            continue
        if started and line.strip() != "":
            break
    return headers


@pytest.mark.parametrize(
    "relative",
    [
        "gpr/capi/gpr_optim_c.cpp",
        "gpr/ml/GaussianProcessRegression.inl",
    ],
)
def test_cstdlib_include_is_sorted_with_standard_headers(relative: str) -> None:
    text = (ROOT / relative).read_text(encoding="utf-8")
    headers = _first_standard_header_group(text)
    assert "cstdlib" in headers
    assert headers == sorted(headers)
