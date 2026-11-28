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
# Device translation unit. It declares __device__ malloc/free and compiles
# SchemeIProduct.inl as device code, so those names are not host <cstdlib>
# uses and the file cannot include a host header. Host includers of the
# fragment still have to include <cstdlib> themselves. This file only.
SCHEME_I_DEVICE_TU = "scripts/scheme_i_product.cu"
C_SUFFIXES = {".c"}
CXX_SOURCE_SUFFIXES = {".cpp", ".cc", ".cxx", ".cu"}
HEADER_SUFFIXES = {".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".tpp", ".cuh"}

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


def _closes_decltype_type(before: str) -> bool:
    """True when `before` ends at the ')' of a decltype(...) type."""
    if not before.endswith(")"):
        return False
    depth = 0
    for index in range(len(before) - 1, -1, -1):
        char = before[index]
        if char == ")":
            depth += 1
        elif char == "(":
            depth -= 1
            if depth == 0:
                return before[:index].rstrip().endswith("decltype")
    return False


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
    # `decltype(release) free(p, n)` declares a callable. A ')' that only
    # closes an if/while condition does not: `if (p) free(p)` is still a
    # call. Calls on a decltype-declared name are dropped by the shadow list.
    if _closes_decltype_type(before):
        return True
    word = TRAILING_WORD.search(before)
    if word is None:
        return False
    return word.group(1) not in CALL_PREFIX_KEYWORDS


def _matching_paren(text: str, open_at: int) -> int | None:
    depth = 0
    for index in range(open_at, len(text)):
        char = text[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return None


def _scope_end(text: str, pos: int) -> int:
    """Index of the '}' that closes the brace scope containing `pos`."""
    depth = 0
    for char in text[:pos]:
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
    if depth == 0:
        return len(text)
    target = depth - 1
    current = depth
    for index in range(pos, len(text)):
        char = text[index]
        if char == "{":
            current += 1
        elif char == "}":
            current -= 1
            if current == target:
                return index
    return len(text)


_DECLTYPE_DECLARATOR = re.compile(
    r"\s*(?:[&*]+\s*)*(?:const\s+)?(" + "|".join(FUNCTIONS) + r")\b"
)


def _decltype_shadows(stripped: str) -> list[tuple[str, int, int]]:
    """(name, decl_pos, scope_end) for cstdlib names declared via decltype.

    `decltype(release) free;` introduces a callable named free. A later
    `free(...)` in that brace scope is a call to the callable, not to
    std::free. A declaration outside any brace covers the rest of the file.
    """
    shadows: list[tuple[str, int, int]] = []
    for match in re.finditer(r"\bdecltype\s*\(", stripped):
        close = _matching_paren(stripped, match.end() - 1)
        if close is None:
            continue
        declarator = _DECLTYPE_DECLARATOR.match(stripped, close + 1)
        if declarator is None:
            continue
        name_at = declarator.start(1)
        shadows.append((declarator.group(1), name_at, _scope_end(stripped, name_at)))
    return shadows


def _shadowed_by_decltype(
    shadows: list[tuple[str, int, int]], name: str, pos: int
) -> bool:
    return any(
        declared == name and start <= pos < end for declared, start, end in shadows
    )


def cstdlib_uses(text: str) -> list[tuple[int, str]]:
    """(line, name) for each <cstdlib> function, type or macro used."""
    stripped = strip_comments_and_literals(text)
    found: list[tuple[int, str]] = []
    shadows = _decltype_shadows(stripped)

    def line_of(pos: int) -> int:
        return stripped.count("\n", 0, pos) + 1

    for match in QUALIFIED.finditer(stripped):
        found.append((line_of(match.start(1)), match.group(1)))
    for match in BARE_CALL.finditer(stripped):
        name_at = match.start(1)
        if _shadowed_by_decltype(shadows, match.group(1), name_at):
            continue
        if not _is_member_or_declaration(stripped, name_at):
            found.append((line_of(name_at), match.group(1)))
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


def _scheme_i_device_runtime_declaration(text: str, line: int, name: str) -> bool:
    """The __device__ malloc/free prototypes at the top of scheme_i_product.cu."""
    if name not in {"malloc", "free"}:
        return False
    source = text.splitlines()[line - 1]
    return "__device__" in source and re.search(rf"\b{name}\s*\(", source) is not None


def missing_direct_includes() -> dict[str, list[tuple[int, str]]]:
    missing: dict[str, list[tuple[int, str]]] = {}
    fragments = {ROOT / name for name in NAMESPACE_FRAGMENTS}
    for path in first_party_sources():
        text = _read(path)
        uses = cstdlib_uses(text)
        relative = path.relative_to(ROOT).as_posix()
        if relative == SCHEME_I_DEVICE_TU:
            uses = [
                (line, name)
                for line, name in uses
                if not _scheme_i_device_runtime_declaration(text, line, name)
            ]
        if not uses:
            continue
        if path in fragments:
            for includer in fragment_includers(relative):
                includer_name = includer.relative_to(ROOT).as_posix()
                if includer_name == SCHEME_I_DEVICE_TU:
                    continue
                if not has_direct_include(includer, _read(includer)):
                    missing[f"{includer_name} (via {relative})"] = uses
        elif not has_direct_include(path, text):
            missing[relative] = uses
    return missing


def test_cstdlib_users_include_cstdlib_directly() -> None:
    missing = missing_direct_includes()
    report = [
        f"{name}: " + ", ".join(f"{sym}@{line}" for line, sym in uses)
        for name, uses in missing.items()
    ]
    assert report == []


def test_free_energy_train_guarantee_includes_cstdlib() -> None:
    """The malloc interposer names malloc, so that TU includes cstdlib."""
    relative = "tests/gpr/bo/FreeEnergyTrainGuaranteeTest.cpp"
    assert relative not in missing_direct_includes()


def test_scan_covers_known_first_party_users() -> None:
    sources = {p.relative_to(ROOT).as_posix() for p in first_party_sources()}
    assert "managers/io/FileManager.inl" in sources
    assert "gpr/capi/gpr_optim_c.cpp" in sources
    assert "examples/capi_neb_muller_brown.c" in sources
    assert "gpr/linalg/schemeii/CudaEngine.cu" in sources
    assert "scripts/scheme_i_product.cu" in sources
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


def test_decltype_declared_callable_is_not_a_cstdlib_call() -> None:
    """A callable introduced by decltype is not std::free.

    `decltype(release) free;` then `free(p, n)` or `if (p) free(p)` names
    that callable. The `)` before `free(` closes the `if` condition; it does
    not make the call `std::free`. An unqualified call in a scope that did
    not declare the name is still <cstdlib>, as is `std::atoi`.
    """
    text = (
        "struct Frames {\n"
        "    decltype(release) free;\n"
        "    ~Frames() {\n"
        "        free(p, n);\n"
        "        if (p) free(p);\n"
        "    }\n"
        "};\n"
        "void release_block(void* p) { free(p); }\n"
    )
    assert cstdlib_uses(text) == [(8, "free")]
    assert cstdlib_uses("decltype(release) free(p, n);") == []
    assert cstdlib_uses("int n = std::atoi(text);") == [(1, "atoi")]


def test_scheme_i_device_malloc_is_exempt() -> None:
    """Device malloc in scripts/scheme_i_product.cu is not a host cstdlib use."""
    relative = SCHEME_I_DEVICE_TU
    text = _read(ROOT / relative)
    assert (2, "malloc") in cstdlib_uses(text)
    assert any(
        path.relative_to(ROOT).as_posix() == relative
        for path in fragment_includers("gpr/linalg/SchemeIProduct.inl")
    )
    missing = missing_direct_includes()
    assert relative not in missing
    assert all(not key.startswith(relative) for key in missing)
