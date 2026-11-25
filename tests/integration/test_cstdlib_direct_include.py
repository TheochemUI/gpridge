"""First-party sources that use <cstdlib> include that header themselves.

A transitive include is not enough: the translation unit or header that
names a <cstdlib> function, type or macro has to include <cstdlib>
directly (<stdlib.h> for C sources and for headers shared with C).

Vendored code (subprojects/, thirdparty/) and generated code
(gpr/derivatives/generated/) are not scanned: fixes there belong
upstream or in the generator.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]

FIRST_PARTY_DIRS = (
    "backend",
    "bench",
    "benchmarks",
    "data_types",
    "examples",
    "gpr",
    "include",
    "managers",
    "packaging",
    "proofs",
    "python",
    "r",
    "scripts",
    "structures",
    "tests",
)
FIRST_PARTY_FILES = ("Enums.h", "main.cpp", "main_neb.cpp")
GENERATED_DIRS = ("gpr/derivatives/generated",)
# Textual fragments that their includers splice into a namespace (and that
# scripts/scheme_i_product.cu compiles as device code against its own
# malloc/free declarations). A standard header cannot be included there, so
# every first-party file that includes the fragment carries the direct
# include in its place.
NAMESPACE_FRAGMENTS = ("gpr/linalg/SchemeIProduct.inl",)
C_SUFFIXES = {".c"}
CXX_SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx"}
HEADER_SUFFIXES = {".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".tpp"}

# abs is left out: <cmath> declares the floating-point std::abs overloads,
# so a use of abs does not say which header it needs.
FUNCTIONS = (
    "_Exit",
    "abort",
    "aligned_alloc",
    "at_quick_exit",
    "atexit",
    "atof",
    "atoi",
    "atol",
    "atoll",
    "bsearch",
    "calloc",
    "div",
    "exit",
    "free",
    "getenv",
    "labs",
    "ldiv",
    "llabs",
    "lldiv",
    "malloc",
    "qsort",
    "quick_exit",
    "rand",
    "realloc",
    "setenv",
    "srand",
    "strtod",
    "strtof",
    "strtol",
    "strtold",
    "strtoll",
    "strtoul",
    "strtoull",
    "system",
    "unsetenv",
)
TYPES = ("div_t", "ldiv_t", "lldiv_t")
MACROS = ("EXIT_FAILURE", "EXIT_SUCCESS", "RAND_MAX")

# Words that can sit right before a call without making it a declaration.
CALL_PREFIX_KEYWORDS = {
    "and",
    "case",
    "co_await",
    "co_return",
    "co_yield",
    "do",
    "else",
    "not",
    "or",
    "return",
    "throw",
}

_NAMES = "|".join(FUNCTIONS + TYPES)
QUALIFIED = re.compile(r"(?<![\w:>)\]])(?:std\s*)?::\s*(" + _NAMES + r")\b")
BARE_CALL = re.compile(r"(?<![\w:$~])(" + "|".join(FUNCTIONS) + r")\s*\(")
MACRO = re.compile(r"\b(" + "|".join(MACROS) + r")\b")
INCLUDE_CXX = re.compile(r"^[ \t]*#[ \t]*include[ \t]*<cstdlib>", re.M)
INCLUDE_C = re.compile(r"^[ \t]*#[ \t]*include[ \t]*<stdlib\.h>", re.M)
DEFINE = re.compile(r"^[ \t]*#[ \t]*define\b")
TRAILING_WORD = re.compile(r"(\w+)$")
STD_HEADER = re.compile(r"^\s*#\s*include\s*<([a-z_][a-z0-9_]*)>\s*$")

# Comments and literals, matched left to right so that a quote inside a
# comment or a comment marker inside a string is not taken at face value.
_LEXEME = re.compile(
    r"""
      //[^\n]*
    | /\*.*?\*/
    | (?<![\w])(?:u8|u|U|L)?R"(?P<delim>[^()\\\s"]{0,16})\(.*?\)(?P=delim)"
    | "(?:\\.|[^"\\\n])*"
    | (?<![\w'])(?:u8|u|U|L)?'(?:\\.[^'\\\n]{0,9}|[^'\\\n])'
    """,
    re.S | re.X,
)


def _blank(match: re.Match[str]) -> str:
    text = match.group(0)
    if text.startswith(("//", "/*")):
        return " " + "\n" * text.count("\n")
    return '""' + "\n" * text.count("\n")


def strip_comments_and_literals(text: str) -> str:
    return _LEXEME.sub(_blank, text)


def _is_member_or_declaration(stripped: str, start: int) -> bool:
    line_start = stripped.rfind("\n", 0, start) + 1
    if DEFINE.match(stripped, line_start):
        before = stripped[line_start:start]
        if re.fullmatch(r"[ \t]*#[ \t]*define[ \t]+\w+[ \t]*", before):
            return False
    before = stripped[:start].rstrip()
    if not before:
        return False
    if before.endswith((".", "->", "::")):
        return True
    word = TRAILING_WORD.search(before)
    if word is None:
        return False
    return word.group(1) not in CALL_PREFIX_KEYWORDS


def cstdlib_uses(text: str) -> list[tuple[int, str]]:
    """(line, name) for each <cstdlib> function, type or macro used."""
    stripped = strip_comments_and_literals(text)
    found: list[tuple[int, str]] = []

    def line_of(pos: int) -> int:
        return stripped.count("\n", 0, pos) + 1

    for match in QUALIFIED.finditer(stripped):
        found.append((line_of(match.start(1)), match.group(1)))
    for match in BARE_CALL.finditer(stripped):
        if not _is_member_or_declaration(stripped, match.start(1)):
            found.append((line_of(match.start(1)), match.group(1)))
    for match in MACRO.finditer(stripped):
        found.append((line_of(match.start(1)), match.group(1)))
    return sorted(set(found))


def _is_c_compatible(path: Path, text: str) -> bool:
    if path.suffix in C_SUFFIXES:
        return True
    return path.suffix == ".h" and "__cplusplus" in text


def has_direct_include(path: Path, text: str) -> bool:
    stripped = strip_comments_and_literals(text)
    if _is_c_compatible(path, text):
        return bool(INCLUDE_C.search(stripped))
    return bool(INCLUDE_CXX.search(stripped))


def first_party_sources() -> list[Path]:
    suffixes = C_SUFFIXES | CXX_SOURCE_SUFFIXES | HEADER_SUFFIXES
    generated = [ROOT / name for name in GENERATED_DIRS]
    paths = [ROOT / name for name in FIRST_PARTY_FILES]
    for name in FIRST_PARTY_DIRS:
        for path in (ROOT / name).rglob("*"):
            if path.suffix not in suffixes or not path.is_file():
                continue
            if any(path.is_relative_to(gen) for gen in generated):
                continue
            paths.append(path)
    return sorted(paths)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="surrogateescape")


def fragment_includers(fragment: str) -> list[Path]:
    name = re.escape(Path(fragment).name)
    directive = re.compile(
        r'^[ \t]*#[ \t]*include[ \t]*"(?:[^"]*/)?' + name + '"', re.M
    )
    return [path for path in first_party_sources() if directive.search(_read(path))]


def missing_direct_includes() -> dict[str, list[tuple[int, str]]]:
    missing: dict[str, list[tuple[int, str]]] = {}
    fragments = {ROOT / name for name in NAMESPACE_FRAGMENTS}
    for path in first_party_sources():
        text = _read(path)
        uses = cstdlib_uses(text)
        if not uses:
            continue
        if path in fragments:
            relative = path.relative_to(ROOT).as_posix()
            for includer in fragment_includers(relative):
                if not has_direct_include(includer, _read(includer)):
                    name = includer.relative_to(ROOT).as_posix()
                    missing[f"{name} (via {relative})"] = uses
        elif not has_direct_include(path, text):
            missing[path.relative_to(ROOT).as_posix()] = uses
    return missing


def test_cstdlib_users_include_cstdlib_directly() -> None:
    missing = missing_direct_includes()
    report = [
        f"{name}: " + ", ".join(f"{sym}@{line}" for line, sym in uses)
        for name, uses in missing.items()
    ]
    assert report == []


def test_scan_covers_known_first_party_users() -> None:
    sources = {p.relative_to(ROOT).as_posix() for p in first_party_sources()}
    assert "managers/io/FileManager.inl" in sources
    assert "gpr/capi/gpr_optim_c.cpp" in sources
    assert "examples/capi_neb_muller_brown.c" in sources
    vendored = ("subprojects/", "thirdparty/")
    assert not any(name.startswith(vendored) for name in sources)
    assert not any(name.startswith(GENERATED_DIRS) for name in sources)


@pytest.mark.parametrize("fragment", NAMESPACE_FRAGMENTS)
def test_namespace_fragments_are_fragments(fragment: str) -> None:
    text = strip_comments_and_literals(_read(ROOT / fragment))
    assert re.search(r"^[ \t]*#[ \t]*include\b", text, re.M) is None
    assert cstdlib_uses(text) != []
    assert fragment_includers(fragment) != []


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ("int n = atoi(s);", ["atoi"]),
        ("double x = std::atof(s);", ["atof"]),
        ("long v = ::atol(s);", ["atol"]),
        ("void* p = std::aligned_alloc(64, n);", ["aligned_alloc"]),
        ("return EXIT_FAILURE;", ["EXIT_FAILURE"]),
        ("if (bad) exit(1);", ["exit"]),
        ("std::unique_ptr<char, decltype(&std::free)> p;", ["free"]),
        ("std::div_t q = std::div(7, 2);", ["div", "div_t"]),
        ("#define CLEANUP(p) free(p)", ["free"]),
        ("throw abort();", ["abort"]),
        ("return getenv(name);", ["getenv"]),
        ("int r = rand() % RAND_MAX;", ["RAND_MAX", "rand"]),
    ],
)
def test_detects_cstdlib_uses(snippet: str, expected: list[str]) -> None:
    assert sorted({sym for _, sym in cstdlib_uses(snippet)}) == expected


@pytest.mark.parametrize(
    "snippet",
    [
        "// call atoi(s) here",
        "/* exit(1); */",
        'const char* m = "abort() then exit(1)";',
        'auto raw = R"(free(p); EXIT_FAILURE)";',
        "pool.free(p);",
        "pool->free(p);",
        "Pool::free(p);",
        "Pool<T>::free(p);",
        "my_exit(1);",
        "exit_code(1);",
        "void free(void* p);",
        "Status exit(int code) const;",
        "~free();",
        "auto system = make_system(); use(system);",
        "int n = std::abs(-3);",
        "int n = abs(-3);",
        "char c = '\"'; int k = 1'000'000; next(c);",
        "char q = '\\''; const char* s = \"exit(1)\"; next(q);",
    ],
)
def test_ignores_non_cstdlib_uses(snippet: str) -> None:
    assert cstdlib_uses(snippet) == []


def test_c_files_need_stdlib_h() -> None:
    use = "int main(void) { return EXIT_SUCCESS; }\n"
    c_file = Path("x.c")
    assert not has_direct_include(c_file, "#include <cstdlib>\n" + use)
    assert has_direct_include(c_file, "#include <stdlib.h>\n" + use)
    shared = "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
    assert has_direct_include(Path("x.h"), "#include <stdlib.h>\n" + shared)
    assert not has_direct_include(Path("x.hpp"), "#include <stdlib.h>\n" + use)
    assert not has_direct_include(Path("x.cpp"), "// #include <cstdlib>\n" + use)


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
