#!/usr/bin/env python3
"""Run the code blocks of the documentation pages, in order, as written.

Each page is one session in a scratch directory. The pages are every org
file under docs/orgmode, the org files outside it that carry code
(README.org, CONTRIBUTING.org, python/README.org, schema/readme.org and
docs/verification/*.org) and the Markdown pages of docs/, UPSTREAM.md and
README.md. A Markdown fence takes the same header arguments as an org block,
written after the language: ``bash :eval no :why REASON``. Blocks run in
document order:

* ``python`` blocks share one interpreter namespace.
* ``bash`` and ``sh`` blocks share one shell (working directory and
  variables persist) started with ``set -euo pipefail``.
* ``c``, ``cpp`` and ``fortran`` blocks are complete programs. Each is
  compiled against the build tree's ``libgpr_optim`` and executed, or, with
  ``--prefix``, against the installed headers, ``gpr_optim.pc`` and library
  of that prefix.
* ``r``, ``julia`` and ``rust`` blocks run with ``Rscript``, ``julia`` and
  ``cargo`` where the host has them (``:needs-bin``).

Header arguments on ``#+begin_src`` lines:

``:eval no :why REASON``
    Do not run the block. The reason is required for the languages above
    and is checked by ``--lint``. Use it for fragments, output listings,
    and steps that need hardware or downloads the test host lacks.
``:needs-env NAME``
    Run only when the environment variable NAME is set and non-empty.
``:requires mod1,mod2``
    Run only when these Python modules import.
``:needs-option NAME``
    Run only when the meson build tree has the option NAME on (``use_capnp``,
    ``use_openmp``): a boolean that is true or a feature that is enabled.
``:needs-hdf5``
    Run only when the meson build has ``use_hdf5`` on. The gate that leaves
    HDF5 off skips the block.
``:needs-bin NAME``
    Run only when the executable NAME is found (``gprn`` and ``gprd``
    resolve to the build tree).
``:needs-build``
    Run only when a build tree was passed. Without one the block is
    skipped, including under ``--strict``. Use it for a page whose
    later blocks read files or libraries that only a build produces.
``:needs-install``
    Run only when an installed prefix was passed (``--prefix``). Without
    one the block is skipped, including under ``--strict``. Use it for the
    R and Julia packages, which find the library through ``gpr_optim.pc``.
    With a prefix, ``R_LIBS_USER`` names an R library in the scratch
    directory, so a package installed by one block loads in the next.
``:file NAME``
    Write the block to NAME in the scratch directory instead of running it,
    so that a later block can read it. Used for TOML and other data files.
``:expect REGEX``
    The block's standard output must match the regular expression
    (``re.search`` with ``re.M``). Quote the value if it holds spaces.

Output listings: ``#+DOC_OUTPUT:`` placed directly before a
``#+begin_example`` block (in Markdown, before a fence tagged ``text``)
states what the nearest preceding runnable block prints. Every line of the
listing must appear, in order, in that output; ``...`` alone on a line stands
for any run of lines, and ANSI colour codes are ignored. A number must agree
to the precision it prints: exactly for an integer, within one unit of its
last printed decimal otherwise. A value that depends on the machine or the
build is written as a placeholder: ``<s>`` or ``<p>`` (a real number),
``<n>`` (an integer), ``<positive integer>``, ``<version>``, ``<reason>``
and ``X.Y.Z``. ``#+DOC_OUTPUT: since-last`` checks against the output of all
blocks since the previous listing.

``--lint`` fails when an executable block is neither run nor justified.
``--inventory`` counts every block by source and class; ``--coverage`` fails
when a tracked documentation file with code is neither a source above nor
listed in ``EXCLUDED`` with its reason.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "orgmode"

LANGS = {
    "python": "python",
    "bash": "shell",
    "sh": "shell",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "fortran": "fortran",
    "f90": "fortran",
    "r": "r",
    "julia": "julia",
    "rust": "rust",
}
# Languages whose blocks are data. They run only through ``:file``, which
# writes them for a later block to read.
DATA_LANGS = {"toml", "json", "yaml", "text", "conf", "cmake", "meson"}
ORG_BLOCK = re.compile(
    r"^[ \t]*#\+begin_src[ \t]+(?P<lang>[\w+]+)(?P<hdr>[^\n]*)\n"
    r"(?P<body>.*?)^[ \t]*#\+end_src",
    re.S | re.M | re.I,
)
MD_BLOCK = re.compile(
    r"^(?P<indent>[ \t]*)(?P<fence>`{3,})[ \t]*(?P<lang>[\w+.-]*)(?P<hdr>[^\n]*)\n"
    r"(?P<body>.*?)^(?P=indent)(?P=fence)[ \t]*$",
    re.S | re.M,
)
BLOCK = ORG_BLOCK

# Org files outside docs/orgmode and Markdown pages that carry code.
ORG_SOURCES = [
    "README.org",
    "CONTRIBUTING.org",
    "python/README.org",
    "schema/readme.org",
    "docs/verification/*.org",
]
MD_SOURCES = [
    "README.md",
    "AGENTS.md",
    "docs/*.md",
    "docs/design/*.md",
    "docs/dev/*.md",
    "docs/maintainer/*.md",
    "docs/irc-protocol/*.md",
]
# Pages that show a command from the repository root: the scratch directory
# gets the repository's examples and input directories and the build tree
# under their repository names.
REPO_LAYOUT_PAGES = {
    "README.org",
    "README.md",
    "docs/configuration.md",
    "python/README.org",
}
# Files that hold code or command lines and are not run, with the reason.
# --coverage fails on a tracked org or Markdown file with fenced code that is
# neither a source above nor named here.
EXCLUDED = {
    "bench/": "benchmark campaign records and cluster run books; they need the "
    "HPC allocations and datasets they describe",
    "eessi/": "EESSI cluster run records",
    "assets/branding/": "HTML snippets for the branding assets, not GPRidge code",
    "benchmarks/README.md": "commands that build and run the timing benchmarks, "
    "which use the benchmark workflow",
    "CHANGELOG.md": "release notes generated by towncrier",
    "docs/newsfragments/": "release-note fragments",
    "docs/theory/": "supplementary-information TeX and its README",
    "paper/": "paper sources",
    "UPSTREAM.md": "drafts of reports to toml++, vesin, rgpot and GCC; the examples "
    "exercise those projects, and nothing in the note has been filed",
    "CONTRIBUTING.md": "generated from CONTRIBUTING.org, which is a source",
    "julia/GPRidge.jl/README.md": "package note on where the library is found; "
    "the snippet is not a worked example",
}
SENTINEL = "__GPR_DOC_BLOCK_DONE__"


def shown(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


@dataclass
class Block:
    page: Path
    line: int
    lang: str
    kind: str
    header: str
    body: str
    args: dict = field(default_factory=dict)

    @property
    def where(self) -> str:
        return f"{shown(self.page)}:{self.line}"


def parse_header(header: str) -> dict:
    args: dict = {}
    try:
        tokens = shlex.split(header)
    except ValueError:
        tokens = header.split()
    key = None
    for token in tokens:
        if token.startswith(":") and len(token) > 1:
            key = token[1:]
            args[key] = ""
        elif key is not None:
            args[key] = (args[key] + " " + token).strip()
    return args


def blocks_of(page: Path) -> list[Block]:
    text = page.read_text()
    markdown = page.suffix == ".md"
    out = []
    for m in (MD_BLOCK if markdown else ORG_BLOCK).finditer(text):
        lang = m.group("lang").lower()
        hdr = m.group("hdr")
        args = parse_header(hdr)
        if "file" in args:
            kind = "file"
        else:
            kind = LANGS.get(lang)
        if kind is None:
            continue
        line = text.count("\n", 0, m.start()) + 1
        if markdown:
            indent = m.group("indent")
            body = "".join(
                row[len(indent) :] if row.startswith(indent) else row
                for row in m.group("body").splitlines(keepends=True)
            )
        else:
            body = textwrap.dedent(m.group("body"))
        out.append(Block(page, line, lang, kind, hdr, body, args))
    return out


def fenced_blocks(page: Path) -> list[tuple[int, str, str]]:
    """Every fenced code block of the page as (line, language, header),
    whether or not the runner handles its language."""
    text = page.read_text()
    pattern = MD_BLOCK if page.suffix == ".md" else ORG_BLOCK
    return [
        (text.count("\n", 0, m.start()) + 1, m.group("lang").lower(), m.group("hdr"))
        for m in pattern.finditer(text)
    ]


FOREIGN_TOOL = {"r": "Rscript", "julia": "julia", "rust": "cargo"}


def build_option_on(build: Path | None, name: str) -> bool:
    if build is None:
        return False
    try:
        options = json.loads(
            (build / "meson-info" / "intro-buildoptions.json").read_text()
        )
    except (OSError, ValueError):
        return False
    return any(o["name"] == name and o["value"] in (True, "enabled") for o in options)


_HOST_ARCH = platform.machine() or "x86_64"
SANITIZER_RUNTIME_NAMES = {
    "clang": {
        "address": f"libclang_rt.asan-{_HOST_ARCH}.so",
        "undefined": f"libclang_rt.ubsan_standalone-{_HOST_ARCH}.so",
    },
    "gcc": {"address": "libasan.so", "undefined": "libubsan.so"},
}


def build_sanitizer_runtimes(build: Path | None) -> list[str]:
    """The ASan and UBSan runtimes of a sanitized build tree, else nothing.

    C, C++ and Rust examples are linked with the build compiler's sanitizer
    flags. The preload still covers a program whose link line this runner
    does not own. The runtimes are the ones of the compiler that built the
    tree, found as meson.build finds them. A runtime the compiler does not
    have is an error: the example would run unsanitized, or not load at all.
    """
    if build is None:
        return []
    try:
        info = build / "meson-info"
        options = json.loads((info / "intro-buildoptions.json").read_text())
        cpp = json.loads((info / "intro-compilers.json").read_text())["host"]["cpp"]
    except (OSError, ValueError, KeyError):
        return []
    sanitize = next((o["value"] for o in options if o["name"] == "b_sanitize"), "none")
    wanted = [k for k in ("address", "undefined") if k in sanitize]
    if not wanted:
        return []
    names = SANITIZER_RUNTIME_NAMES.get(cpp["id"])
    if names is None:
        raise RuntimeError(f"no sanitizer runtime known for the {cpp['id']} compiler")
    runtimes = []
    for kind in wanted:
        found = subprocess.run(
            [*cpp["exelist"], f"-print-file-name={names[kind]}"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if not Path(found).is_file():
            raise RuntimeError(
                f"{cpp['exelist'][0]} has no {names[kind]} (-print-file-name gave {found!r})"
            )
        runtimes.append(found)
    return runtimes


def sanitizer_link_flags(build: Path | None) -> list[str]:
    """``-fsanitize=`` for the build's ``b_sanitize``, or nothing when it is off."""
    if build is None:
        return []
    try:
        options = json.loads(
            (build / "meson-info" / "intro-buildoptions.json").read_text()
        )
    except (OSError, ValueError):
        return []
    value = next((o["value"] for o in options if o["name"] == "b_sanitize"), "none")
    if isinstance(value, str):
        kinds = [part.strip() for part in value.split(",")]
    elif isinstance(value, list):
        kinds = [str(part).strip() for part in value]
    else:
        return []
    kinds = [kind for kind in kinds if kind and kind != "none"]
    if not kinds:
        return []
    return [f"-fsanitize={','.join(kinds)}"]


def clang_cxx_runtime_link_flags(compiler: list[str] | None) -> list[str]:
    """Close ``__ubsan_vptr_type_cache`` from a clang C or Rust link.

    The flag is a clang driver option. GCC rejects it, and ``libubsan.so``
    already defines the symbol. The C++ runtime is what pulls the handler in
    when the link driver is not ``clang++``.
    """
    if not compiler:
        return []
    if Path(compiler[0]).name.startswith("clang"):
        return ["-fsanitize-link-c++-runtime", "-lstdc++"]
    return []


def sanitizer_shared_link_flags(build: Path | None) -> list[str]:
    """``-fsanitize=`` plus the shared runtime, for programs this runner preloads.

    Clang links the static runtime by default. Preloading the shared runtime
    on top of that static copy aborts as incompatible ASan runtimes. GCC
    links the shared ASan runtime unless ``-static-libasan`` is set, and it
    rejects ``-shared-libasan``.

    Cargo and compiled C examples link with the C driver. On clang that driver
    does not define ``__ubsan_vptr_type_cache``, so the same C++ runtime flags
    the shell drivers add are included here. GCC does not get them.
    """
    flags = sanitizer_link_flags(build)
    if not flags:
        return []
    compiler = host_compiler(build, "c") or host_compiler(build, "cpp") or []
    name = Path(compiler[0]).name if compiler else ""
    if name.startswith("clang"):
        return [*flags, "-shared-libsan", *clang_cxx_runtime_link_flags(compiler)]
    return flags


def host_compiler(build: Path | None, language: str) -> list[str] | None:
    """The build's host compiler exelist for ``language``, if meson recorded it."""
    if build is None:
        return None
    try:
        compilers = json.loads(
            (build / "meson-info" / "intro-compilers.json").read_text()
        )
        exelist = compilers["host"][language]["exelist"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not exelist:
        return None
    return [str(part) for part in exelist]


def runtimes_missing_from(exe: Path, env: dict[str, str], cwd: Path) -> list[str]:
    """The GPR_SANITIZER_PRELOAD runtimes that ``exe`` would not load.

    The dynamic loader lists what it maps, preloads included, when
    LD_TRACE_LOADED_OBJECTS is set, without running the program.
    """
    preload = [p for p in env.get("GPR_SANITIZER_PRELOAD", "").split(os.pathsep) if p]
    if not preload:
        return []
    probe = dict(env, LD_TRACE_LOADED_OBJECTS="1")
    probe.pop("LD_PRELOAD", None)
    existing = env.get("LD_PRELOAD", "").strip()
    probe["LD_PRELOAD"] = os.pathsep.join(preload + ([existing] if existing else []))
    listing = subprocess.run(
        [str(exe)], cwd=cwd, env=probe, capture_output=True, text=True, timeout=60
    ).stdout
    return [p for p in preload if Path(p).name not in listing]


def skip_reason(
    block: Block, bindirs: list[Path], build: Path | None = None
) -> str | None:
    a = block.args
    option = a.get("needs-option")
    if option and not build_option_on(build, option):
        return f"needs build option {option}"
    if "needs-hdf5" in a and not build_option_on(build, "use_hdf5"):
        return "needs hdf5"
    if a.get("eval", "").lower() in ("no", "never"):
        return f"eval no ({a.get('why', 'no reason')})"
    env_name = a.get("needs-env")
    if env_name and not os.environ.get(env_name):
        return f"needs env {env_name}"
    mods = a.get("requires")
    if mods and any(
        importlib.util.find_spec(m) is None for m in mods.replace(",", " ").split()
    ):
        return f"needs module {mods}"
    binary = a.get("needs-bin") or FOREIGN_TOOL.get(block.kind)
    if binary and find_binary(binary, bindirs) is None:
        return f"needs binary {binary}"
    if "needs-build" in a and build is None:
        return "no build tree"
    return None


def is_python_package_shell(block: Block) -> bool:
    """Whether a shell block invokes the installed ``gpr_optim`` package."""
    return (
        block.kind == "shell"
        and re.search(
            r"(?m)^[ \t]*python(?:3(?:\.\d+)?)?[ \t]+-m[ \t]+gpr_optim(?:[.\s]|$)",
            block.body,
        )
        is not None
    )


def needs_python(block: Block) -> bool:
    """Whether a block needs the Python part of the GPRidge build."""
    return block.kind == "python" or is_python_package_shell(block)


# A conda or pixi toolchain names its compilers by triplet and exports them
# in these variables; the plain name is then absent or a different compiler.
COMPILER_ENV = {"gcc": "CC", "cc": "CC", "g++": "CXX", "c++": "CXX", "gfortran": "FC"}


def find_binary(name: str, bindirs: list[Path]) -> Path | None:
    for d in bindirs:
        p = d / name
        if p.is_file() and os.access(p, os.X_OK):
            return p
    var = COMPILER_ENV.get(name)
    if var and os.environ.get(var):
        found = shutil.which(os.environ[var])
        if found:
            return Path(found)
    found = shutil.which(name)
    return Path(found) if found else None


def build_cxx_flags(build: Path) -> list[str]:
    """Include paths and macros that the build gives the library sources,
    read from compile_commands.json. The public headers include subproject
    headers (minimage, rgpot, readcon), and a block that includes them needs
    the same paths. The -march flag is part of the layout: Eigen aligns
    heap blocks by the instruction set, so a block that allocates a matrix
    that the library frees must be compiled for the same one."""
    try:
        entries = json.loads((build / "compile_commands.json").read_text())
    except (OSError, ValueError):
        return []
    entry = next((e for e in entries if e["file"].endswith("gpr/neb/GPNEB.cpp")), None)
    if entry is None:
        return []
    args = (
        shlex.split(entry.get("command", ""))
        if "command" in entry
        else list(entry["arguments"])
    )
    base = Path(entry["directory"])
    flags, i = [], 1
    while i < len(args):
        a = args[i]
        if a in ("-isystem", "-I") and i + 1 < len(args):
            flags += [
                "-isystem" if a == "-isystem" else "-I",
                str((base / args[i + 1]).resolve()),
            ]
            i += 2
            continue
        if a.startswith("-I") and len(a) > 2:
            flags += ["-I", str((base / a[2:]).resolve())]
        elif a.startswith("-D") or a.startswith("-march="):
            flags.append(a)
        i += 1
    return flags


def build_dependency_libs(build: Path, name: str) -> list[str]:
    """Link arguments of one dependency as meson resolved it for the build."""
    try:
        deps = json.loads(
            (build / "meson-info" / "intro-dependencies.json").read_text()
        )
    except (OSError, ValueError):
        return []
    return next((list(d["link_args"]) for d in deps if d["name"] == name), [])


def compiler(name: str, fallback: str) -> str:
    found = find_binary(name, [])
    return str(found) if found else fallback


def lint(pages: list[Path]) -> int:
    errors = []
    for page in pages:
        for b in blocks_of(page):
            a = b.args
            if a.get("eval", "").lower() in ("no", "never"):
                if not a.get("why", "").strip():
                    errors.append(
                        f"{b.where}: ':eval no' on a {b.lang} block needs ':why REASON'"
                    )
            if "expect" in a and not a["expect"]:
                errors.append(f"{b.where}: empty ':expect'")
            if b.kind == "file" and not a["file"]:
                errors.append(f"{b.where}: empty ':file'")
        if page.suffix == ".org":
            text = page.read_text()
            keywords = len(re.findall(r"^[ \t]*#\+DOC_OUTPUT:", text, re.M | re.I))
            if keywords != len(listings_of(page)):
                errors.append(
                    f"{shown(page)}: #+DOC_OUTPUT: must be followed directly "
                    "by #+begin_example"
                )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"doc example lint: {len(pages)} pages, every executable block is run or justified"
    )
    return 0


PY_SERVER = r"""
import io, json, sys, traceback
ns = {"__name__": "__doc_example__"}
inp = sys.stdin.buffer
out = sys.stdout
while True:
    head = inp.readline()
    if not head:
        break
    n = int(head)
    src = inp.read(n).decode()
    status = "ok"
    try:
        exec(compile(src, "<block>", "exec"), ns)
    except BaseException:
        traceback.print_exc()
        status = "error"
    out.flush(); sys.stderr.flush()
    out.write("\n" + "__GPR_DOC_BLOCK_DONE__" + status + "\n"); out.flush()
"""


def installed_pc_dir(prefix: Path) -> Path:
    """The directory that holds gpr_optim.pc under an install root."""
    found = sorted(Path(prefix).rglob("gpr_optim.pc"))
    if not found:
        raise FileNotFoundError(f"no gpr_optim.pc under {prefix}")
    return found[0].parent


def engine_library(build: Path | None) -> Path | None:
    """libgpr_engine.so of the build tree or of the editable Python build."""
    candidates = []
    if build is not None:
        candidates.append(build / "libgpr_engine.so")
    candidates += sorted((ROOT / "build").glob("cp*/libgpr_engine.so"))
    return next((c for c in candidates if c.is_file()), None)


class Session:
    def __init__(
        self,
        page: Path,
        workdir: Path,
        bindir: Path,
        build: Path | None,
        python: str,
        verbose: bool,
        prefix: Path | None = None,
    ):
        self.page, self.workdir, self.bindir, self.build = page, workdir, bindir, build
        self.pc_dir = installed_pc_dir(prefix) if prefix is not None else None
        executable = shutil.which(python)
        if executable is None:
            raise FileNotFoundError(f"Python interpreter not found: {python}")
        self.python, self.verbose = os.path.abspath(executable), verbose
        for name in ("python", "python3"):
            launcher = bindir / name
            launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(self.python)} "$@"\n')
            launcher.chmod(0o755)
        self.env = dict(os.environ)
        self.env["PATH"] = f"{bindir}{os.pathsep}{self.env.get('PATH', '')}"
        self.env["GPRIDGE_ROOT"] = str(ROOT)
        self.env["PYTHONUNBUFFERED"] = "1"
        if build is not None:
            self.env["LD_LIBRARY_PATH"] = (
                f"{build}{os.pathsep}{self.env.get('LD_LIBRARY_PATH', '')}"
            )
            self.env["GPRIDGE_BUILD_DIR"] = str(build)
        if not self.env.get("GPR_SANITIZER_PRELOAD"):
            runtimes = build_sanitizer_runtimes(build)
            if runtimes:
                self.env["GPR_SANITIZER_PRELOAD"] = os.pathsep.join(runtimes)
        self.sanitizer_link_flags = sanitizer_link_flags(build)
        self.sanitizer_shared_link_flags = sanitizer_shared_link_flags(build)
        self._install_sanitizer_drivers()
        engine = engine_library(build)
        if engine is not None and not self.env.get("GPR_ENGINE_LIBRARY"):
            self.env["GPR_ENGINE_LIBRARY"] = str(engine)
        if self.pc_dir is not None:
            r_library = workdir / "R-library"
            r_library.mkdir()
            self.env["R_LIBS_USER"] = str(r_library)
            self.env["PKG_CONFIG_PATH"] = (
                f"{self.pc_dir}{os.pathsep}{self.env.get('PKG_CONFIG_PATH', '')}"
            )
            self.env["LD_LIBRARY_PATH"] = (
                f"{self.pkg_config('--variable=libdir').strip()}"
                f"{os.pathsep}{self.env.get('LD_LIBRARY_PATH', '')}"
            )
        self.py = None
        self.py_out = None
        self.sh = None

    def close(self):
        for p in (self.py, self.sh):
            if p is None:
                continue
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            if p.poll() is None:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            if p is self.py and self.py_out is not None:
                self.py_out.close()
            else:
                p.stdout.close()

    def _read_until_done(self, reader) -> tuple[str, str]:
        buf = []
        while True:
            line = reader.readline()
            if not line:
                return "".join(buf), "died"
            if SENTINEL in line:
                status = line.split(SENTINEL, 1)[1].strip()
                return "".join(buf), status
            buf.append(line)

    def _write_driver(
        self,
        path: Path,
        compiler_cmd: list[str],
        flags: list[str],
        *,
        skip_build_scripts: bool,
    ) -> None:
        resolved = compiler_cmd
        found = shutil.which(compiler_cmd[0])
        if found is not None:
            resolved = [found, *compiler_cmd[1:]]
        argv = " ".join(shlex.quote(part) for part in [*resolved, *flags])
        plain = " ".join(shlex.quote(part) for part in resolved)
        if skip_build_scripts:
            body = (
                "#!/bin/sh\n"
                "skip=0\n"
                'for arg in "$@"; do\n'
                '    case "$arg" in\n'
                "        *build_script_build*|*build-script-build*) skip=1 ;;\n"
                "    esac\n"
                "done\n"
                f'if [ "$skip" = 1 ]; then\n    exec {plain} "$@"\nfi\n'
                f'exec {argv} "$@"\n'
            )
        else:
            body = f'#!/bin/sh\nexec {argv} "$@"\n'
        path.write_text(body)
        path.chmod(0o755)

    def _install_sanitizer_drivers(self) -> None:
        """Point cc, c++ and cargo at the build compiler plus ``-fsanitize=``.

        Shell blocks call ``cc`` and are not preloaded, so they take the
        static runtime. Cargo is preloaded, so its final link uses the shared
        runtime and build scripts stay unsanitized. A clang-sanitized
        libgpr_optim leaves the runtime undefined; gcc and gfortran cannot
        supply it. Fortran stays on gfortran.
        """
        flags = self.sanitizer_link_flags
        if not flags:
            return
        names = {"c": ("cc", "CC"), "cpp": ("c++", "CXX")}
        for language, (program, variable) in names.items():
            compiler_cmd = host_compiler(self.build, language)
            if not compiler_cmd:
                continue
            # The C driver does not link the C++ UBSan vptr handlers that a
            # clang-sanitized libgpr_optim references. Shell blocks are not
            # preloaded, so the link has to close those symbols itself.
            # GCC rejects the clang flag; its libubsan already defines them.
            shell_flags = [*flags, *clang_cxx_runtime_link_flags(compiler_cmd)]
            script = self.bindir / program
            self._write_driver(
                script, compiler_cmd, shell_flags, skip_build_scripts=False
            )
            self.env[variable] = str(script)
        c_compiler = host_compiler(self.build, "c")
        if not c_compiler:
            return
        stem = Path(c_compiler[0]).name
        # rustc treats a linker named clang or gcc as a compiler driver.
        linker_name = "clang" if stem.startswith("clang") else "gcc"
        linker = self.bindir / linker_name
        self._write_driver(
            linker,
            c_compiler,
            self.sanitizer_shared_link_flags,
            skip_build_scripts=True,
        )
        link = f"-C linker={linker}"
        previous = self.env.get("RUSTFLAGS", "")
        if link not in previous:
            self.env["RUSTFLAGS"] = f"{previous} {link}".strip()

    def run_python(self, b: Block) -> tuple[bool, str]:
        if self.py is None:
            self.py = subprocess.Popen(
                [self.python, "-u", "-c", PY_SERVER],
                cwd=self.workdir,
                env=self.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.py_out = io.TextIOWrapper(
                self.py.stdout, encoding="utf-8", errors="replace"
            )
        data = b.body.encode()
        self.py.stdin.write(f"{len(data)}\n".encode() + data)
        self.py.stdin.flush()
        out, status = self._read_until_done(self.py_out)
        return status == "ok", out

    def run_shell(self, b: Block) -> tuple[bool, str]:
        if self.sh is None:
            self.sh = subprocess.Popen(
                ["bash", "--noprofile", "--norc"],
                cwd=self.workdir,
                env=self.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.sh.stdin.write("set -euo pipefail\n")
        script = "{\n" + b.body + f"\n}} < /dev/null\necho; echo {SENTINEL}ok\n"
        try:
            self.sh.stdin.write(script)
            self.sh.stdin.flush()
        except BrokenPipeError:
            return False, "shell exited before the block"
        out, status = self._read_until_done(self.sh.stdout)
        if status == "died":
            self.sh.wait()
            return False, out + f"\nshell exited with status {self.sh.returncode}"
        return True, out

    def pkg_config(self, *flags: str) -> str:
        r = subprocess.run(
            ["pkg-config", "--define-prefix", *flags, "gpr_optim"],
            env=self.env,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"pkg-config gpr_optim failed: {r.stderr}")
        return r.stdout

    @staticmethod
    def with_sanitizer_preload(env: dict[str, str]) -> dict[str, str]:
        run_env = dict(env)
        sanitizer_preload = run_env.get("GPR_SANITIZER_PRELOAD", "").strip()
        if sanitizer_preload:
            existing = run_env.get("LD_PRELOAD", "").strip()
            run_env["LD_PRELOAD"] = (
                f"{sanitizer_preload}{os.pathsep}{existing}"
                if existing
                else sanitizer_preload
            )
        return run_env

    def run_file(self, b: Block) -> tuple[bool, str]:
        target = (self.workdir / b.args["file"]).resolve()
        if self.workdir.resolve() not in target.parents:
            return False, f"':file {b.args['file']}' leaves the scratch directory"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(b.body)
        return True, ""

    def run_foreign(self, b: Block, index: int) -> tuple[bool, str]:
        """R, Julia and Rust blocks, with the toolchain of the host."""
        base_env = dict(self.env)
        run_env = self.with_sanitizer_preload(base_env)
        if b.kind == "r":
            src = self.workdir / f"doc_block_{index}.R"
            src.write_text(b.body)
            cmd = ["Rscript", str(src)]
        elif b.kind == "julia":
            src = self.workdir / f"doc_block_{index}.jl"
            src.write_text(b.body)
            cmd = ["julia", f"--project={ROOT / 'julia' / 'GPRidge.jl'}", str(src)]
        else:
            crate = self.workdir / f"rust_block_{index}"
            (crate / "src").mkdir(parents=True)
            (crate / "src" / "main.rs").write_text(b.body)
            manifest = self.workdir / "Cargo.toml"
            deps = manifest.read_text() if manifest.exists() else ""
            deps = deps.replace("/path/to/gpridge", str(ROOT))
            (crate / "Cargo.toml").write_text(
                f'[package]\nname = "doc_block_{index}"\nversion = "0.0.0"\n'
                f'edition = "2021"\n\n[workspace]\n\n{deps}'
            )
            env = dict(base_env)
            if self.pc_dir is None and self.build is not None:
                env["GPR_OPTIM_LIBDIR"] = str(self.build)
                env["GPR_OPTIM_INCLUDE"] = str(ROOT)
            cmd = ["cargo", "build", "--quiet", "--manifest-path", str(crate / "Cargo.toml")]
            r = subprocess.run(
                cmd,
                cwd=self.workdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=900,
            )
            if r.returncode != 0:
                return False, r.stdout + r.stderr
            exe = crate / "target" / "debug" / f"doc_block_{index}"
            run_env = self.with_sanitizer_preload(env)
            missing = runtimes_missing_from(exe, run_env, self.workdir)
            if missing:
                return False, f"the example would run without {', '.join(missing)}"
            r = subprocess.run(
                [str(exe)],
                cwd=self.workdir,
                env=run_env,
                capture_output=True,
                text=True,
                timeout=900,
            )
            return r.returncode == 0, r.stdout + r.stderr
        r = subprocess.run(
            cmd, cwd=self.workdir, env=run_env, capture_output=True, text=True,
            timeout=900,
        )
        return r.returncode == 0, r.stdout + r.stderr

    def run_compiled(self, b: Block, index: int) -> tuple[bool, str]:
        if self.build is None and self.pc_dir is None:
            return False, "no build tree: pass --build-dir or --prefix"
        suffix = {"c": ".c", "cpp": ".cpp", "fortran": ".f90"}[b.kind]
        src = self.workdir / f"doc_block_{index}{suffix}"
        src.write_text(b.body)
        exe = self.workdir / f"doc_block_{index}.out"
        if b.kind == "c":
            cc = [compiler("gcc", "cc"), "-std=c11"]
        elif b.kind == "cpp":
            cc = [compiler("g++", "c++"), "-std=c++20"]
        else:
            cc = [compiler("gfortran", "gfortran")]
        flags: list[str] = []
        # An installed prefix carries minimage (headers and -lminimage, or
        # Requires: minimage). C++ blocks use that prefix when one was given.
        installed = self.pc_dir is not None
        if installed:
            libdir = self.pc_dir.parent
            link = shlex.split(self.pkg_config("--libs")) + [
                f"-Wl,-rpath,{libdir}",
                "-Wl,--allow-shlib-undefined",
                "-lstdc++",
                "-lm",
            ]
            if b.kind == "fortran":
                flags = [
                    "-J",
                    str(self.workdir),
                    str(ROOT / "fortran" / "gpr_optim.f90"),
                ]
            else:
                flags = shlex.split(self.pkg_config("--cflags"))
        else:
            libdir = self.build
            link = [
                f"-L{libdir}",
                "-lgpr_optim",
                f"-Wl,-rpath,{libdir}",
                "-Wl,--allow-shlib-undefined",
                "-lm",
            ]
            # The public headers instantiate the stdpar backend in a TBB build.
            if "-DGPR_USE_STDPAR" in build_cxx_flags(libdir):
                link.append("-ltbb")
            if b.kind == "c":
                flags = ["-I", str(ROOT), "-I", str(ROOT / "gpr" / "capi")]
            elif b.kind == "cpp":
                flags = [
                    "-I",
                    str(ROOT),
                    "-I",
                    str(ROOT / "include"),
                    "-I",
                    str(libdir),
                ]
                flags += build_cxx_flags(libdir)
                # Under GPR_USE_STDPAR the library headers instantiate the
                # parallel algorithms of libstdc++, which run on oneTBB.
                if "-DGPR_USE_STDPAR" in flags:
                    link += build_dependency_libs(libdir, "tbb")
            else:
                flags = ["-I", str(ROOT / "fortran"), "-J", str(self.workdir)]
                fsrc = ROOT / "fortran" / "gpr_optim.f90"
                if fsrc.exists():
                    flags = flags + [str(fsrc)]
        if b.kind == "cpp":
            candidates = [
                os.environ.get("EIGEN_INCLUDE"),
                os.path.join(os.environ.get("CONDA_PREFIX", ""), "include", "eigen3"),
                "/usr/include/eigen3",
            ]
            eigen = next((Path(c) for c in candidates if c and Path(c).is_dir()), None)
            if eigen is not None:
                flags += ["-I", str(eigen)]
        if b.kind in ("c", "cpp") and self.sanitizer_shared_link_flags:
            driver = host_compiler(self.build, "c" if b.kind == "c" else "cpp")
            if driver:
                standard = "-std=c11" if b.kind == "c" else "-std=c++20"
                cc = [*driver, standard]
            link = [*self.sanitizer_shared_link_flags, *link]
        cmd = cc + flags + [str(src), "-o", str(exe)] + link
        r = subprocess.run(
            cmd, cwd=self.workdir, env=self.env, capture_output=True, text=True
        )
        if r.returncode != 0:
            return False, "compile failed:\n" + " ".join(
                cmd
            ) + "\n" + r.stdout + r.stderr
        # C and C++ examples are linked with the sanitizer flags above, and
        # Rust examples go through the cargo linker wrapper, which carries
        # the same flags. The preload covers a program whose link line this
        # runner does not own, such as Fortran. Shell blocks that run
        # sanitized gprn/gprd keep their own launcher environment.
        run_env = self.with_sanitizer_preload(self.env)
        missing = runtimes_missing_from(exe, run_env, self.workdir)
        if missing:
            return False, f"the example would run without {', '.join(missing)}"
        r = subprocess.run(
            [str(exe)],
            cwd=self.workdir,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        return r.returncode == 0, r.stdout + r.stderr


def report_failure_logs(workdir: Path) -> None:
    """Print bounded log tails before a failed example's directory is removed."""
    printed = 0
    for path in sorted(workdir.rglob("*.log")):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell() - 4000))
                tail = stream.read(4000).decode("utf-8", errors="replace")
        except OSError as error:
            tail = f"could not read log: {error}"
        print(f"    log {path.relative_to(workdir)}:")
        print(textwrap.indent(tail.rstrip(), "    > "))
        printed += 1
        if printed == 5:
            break


@dataclass
class Listing:
    """An output listing that the page asserts against what ran before it."""

    page: Path
    line: int
    body: str
    since_last: bool = False

    @property
    def where(self) -> str:
        return f"{shown(self.page)}:{self.line}"


ORG_LISTING = re.compile(
    r"^[ \t]*#\+DOC_OUTPUT:(?P<mode>[^\n]*)\n[ \t]*#\+begin_example[^\n]*\n"
    r"(?P<body>.*?)^[ \t]*#\+end_example",
    re.S | re.M | re.I,
)
# A listing writes the part of a line that depends on the machine or the
# build as one of these placeholders. A token that holds one is matched as a
# regular expression, with the literal text around it escaped.
REAL = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
PLACEHOLDERS = {
    "<s>": REAL,
    "<p>": REAL,
    "<n>": r"[+-]?\d+",
    "<positive-integer>": r"[1-9]\d*",
    "<version>": r"\d+\.\d+\.\d+[\w.+-]*",
    "<reason>": r"[\w-]+",
    "X.Y.Z": r"\d+\.\d+\.\d+[\w.+-]*",
}
PLACEHOLDER_SPLIT = re.compile("(" + "|".join(map(re.escape, PLACEHOLDERS)) + ")")
ROUNDING_EPSILONS = 16
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def listings_of(page: Path) -> list[Listing]:
    text = page.read_text()
    out = []
    if page.suffix == ".md":
        for m in MD_BLOCK.finditer(text):
            if ":output" in m.group("hdr"):
                out.append(
                    Listing(
                        page,
                        text.count("\n", 0, m.start()) + 1,
                        m.group("body"),
                        "since-last" in m.group("hdr"),
                    )
                )
        return out
    for m in ORG_LISTING.finditer(text):
        out.append(
            Listing(
                page,
                text.count("\n", 0, m.start()) + 1,
                textwrap.dedent(m.group("body")),
                "since-last" in m.group("mode"),
            )
        )
    return out


def decimals(token: str) -> int:
    mantissa = re.split(r"[eE]", token)[0]
    return len(mantissa.split(".")[1]) if "." in mantissa else 0


def token_matches(shown_token: str, got: str) -> bool:
    """One whitespace-separated token of a listing against the output.

    A number must agree to the precision the listing prints: exactly for an
    integer, and within one unit of its last printed decimal otherwise. The
    shown digits are rounded from the true value, so a value that the
    machine moves across a rounding boundary still agrees to one unit.
    """
    if shown_token == got:
        return True
    if PLACEHOLDER_SPLIT.search(shown_token):
        pattern = "".join(
            PLACEHOLDERS[part] if part in PLACEHOLDERS else re.escape(part)
            for part in PLACEHOLDER_SPLIT.split(shown_token)
        )
        return re.fullmatch(pattern, got) is not None
    shown_token, got = shown_token.strip("[](),;"), got.strip("[](),;")
    if shown_token == got:
        return True
    if NUMBER.match(shown_token) and NUMBER.match(got):
        lower = shown_token.lower()
        if "." not in lower and "e" not in lower:
            return float(shown_token) == float(got) and "." not in got
        exponent = int(lower.split("e")[1]) if "e" in lower else 0
        units = abs(float(shown_token) - float(got)) * 10.0 ** (
            decimals(shown_token) - exponent
        )
        # The units are a ratio of two doubles: allow the rounding of that
        # division, a few epsilons, when two values differ by exactly one.
        return units <= 1.0 + ROUNDING_EPSILONS * sys.float_info.epsilon
    return False


def line_matches(shown_line: str, got_line: str) -> bool:
    want = shown_line.replace("<positive integer>", "<positive-integer>").split()
    have = got_line.split()
    return len(want) == len(have) and all(map(token_matches, want, have))


ANSI_SEQUENCE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def check_listing(listing: Listing, output: str) -> str | None:
    """None when every line of the listing appears, in order, in the output.
    A line that is only ``...`` stands for any run of lines."""
    have = [ln for ln in ANSI_SEQUENCE.sub("", output).splitlines() if ln.strip()]
    cursor = 0
    for raw in listing.body.splitlines():
        want = raw.strip()
        if not want or want == "...":
            continue
        for i in range(cursor, len(have)):
            if line_matches(want, have[i]):
                cursor = i + 1
                break
        else:
            return f"line not in the output: {want!r}"
    return None


def stage_repo_layout(workdir: Path, build: Path | None) -> None:
    """Give a page that runs commands from the repository root the paths
    those commands use."""
    for name in ("examples", "input"):
        (workdir / name).symlink_to(ROOT / name, target_is_directory=True)
    if build is not None:
        (workdir / "builddir").symlink_to(build, target_is_directory=True)


def run_page(
    page: Path,
    build: Path | None,
    python: str,
    keep: bool,
    verbose: bool,
    strict: bool,
    no_python: bool = False,
    prefix: Path | None = None,
) -> tuple[int, int, int]:
    blocks = blocks_of(page)
    listings = {li.line: li for li in listings_of(page)}
    bindirs = []
    if build is not None:
        bindirs.append(build)
    workdir = Path(tempfile.mkdtemp(prefix="doc-example-"))
    bindir = workdir / ".bin"
    bindir.mkdir()
    for name in ("gprn", "gprd"):
        exe = find_binary(name, bindirs)
        if exe is not None:
            (bindir / name).symlink_to(exe.resolve())
    if shown(page) in REPO_LAYOUT_PAGES:
        stage_repo_layout(workdir, build)
    session = Session(page, workdir, bindir, build, python, verbose, prefix)
    ran = skipped = failed = 0
    python_pending = False
    native_pending = False
    span_output: list[str] = []
    span_complete = True
    last_output: str | None = None
    items: list[tuple[int, object]] = [(b.line, b) for b in blocks]
    items += [(li.line, li) for li in listings.values()]
    items.sort(key=lambda item: item[0])
    try:
        for i, (_, item) in enumerate(items):
            if isinstance(item, Listing):
                source = "".join(span_output) if item.since_last else last_output
                complete = span_complete if item.since_last else last_output is not None
                if complete and source:
                    problem = check_listing(item, source)
                    if problem:
                        failed += 1
                        print(f"FAIL {item.where} [output]\n    {problem}")
                        print(textwrap.indent(source.rstrip()[-4000:], "    > "))
                        break
                    ran += 1
                    if verbose:
                        print(f"ok   {item.where} [output]")
                else:
                    skipped += 1
                    if verbose:
                        print(f"skip {item.where} [output]: its blocks did not all run")
                span_output, span_complete, last_output = [], True, None
                continue
            b = item
            reason = skip_reason(b, [bindir], build)
            if reason is None and no_python and is_python_package_shell(b):
                reason = "installed Python module runs under pytest"
            elif reason is None and no_python and b.kind == "python":
                reason = "python blocks run under pytest"
                python_pending = True
            elif reason is None and python_pending:
                reason = "follows a python block; pytest runs the page end to end"
            elif reason is None and "needs-install" in b.args and prefix is None:
                reason = "needs an installed prefix"
            elif reason is None and native_pending:
                reason = "follows a native block; run the page with a build tree"
            uses_driver = b.kind == "shell" and re.search(r"\bgpr[nd]\b", b.body)
            if (
                reason is None
                and b.kind == "shell"
                and uses_driver
                and not (
                    bindir / ("gprd" if re.search(r"\bgprd\b", b.body) else "gprn")
                ).exists()
            ):
                reason = "driver binary not built" if not strict else None
                if strict:
                    print(f"FAIL {b.where}: driver binary missing (pass --build-dir)")
                    failed += 1
                    break
            if (
                reason is None
                and b.kind in ("c", "cpp", "fortran", "rust")
                and build is None
                and prefix is None
            ):
                reason = "no build tree" if not strict else None
            if reason:
                if reason in ("driver binary not built", "no build tree"):
                    native_pending = True
                skipped += 1
                if b.kind != "file" and not reason.startswith("eval no"):
                    span_complete = False
                    last_output = None
                if verbose:
                    print(f"skip {b.where} [{b.lang}]: {reason}")
                continue
            if b.kind == "python":
                ok, out = session.run_python(b)
            elif b.kind == "shell":
                ok, out = session.run_shell(b)
            elif b.kind == "file":
                ok, out = session.run_file(b)
            elif b.kind in ("r", "julia", "rust"):
                ok, out = session.run_foreign(b, i)
            else:
                ok, out = session.run_compiled(b, i)
            if ok and "expect" in b.args:
                if not re.search(b.args["expect"], out, re.M):
                    ok = False
                    out += f"\n(output did not match :expect {b.args['expect']!r})"
            if ok:
                ran += 1
                if b.kind != "file":
                    span_output.append(out)
                    last_output = out
                if verbose:
                    print(f"ok   {b.where} [{b.lang}]")
            else:
                failed += 1
                print(
                    f"FAIL {b.where} [{b.lang}]\n{textwrap.indent(b.body.rstrip(), '    | ')}"
                )
                print(textwrap.indent(out.rstrip()[-4000:], "    > "))
                report_failure_logs(workdir)
                break
    finally:
        session.close()
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            print(f"kept {workdir}")
    return ran, skipped, failed


def runnable_blocks(page: Path, no_python: bool) -> list[Block]:
    """Blocks of the page that run in this mode.

    Blocks of a page share one session, so once a python block is left to
    pytest, the blocks after it are left to pytest too: they may read files
    that the python block wrote.
    """
    out = []
    for b in blocks_of(page):
        if b.args.get("eval", "").lower() in ("no", "never"):
            continue
        if no_python and is_python_package_shell(b):
            continue
        if no_python and b.kind == "python":
            break
        out.append(b)
    return out


def source_pages() -> list[Path]:
    """Every page the runner reads: org pages, other org files with code and
    the Markdown pages."""
    pages = set(DOCS.rglob("*.org"))
    for pattern in ORG_SOURCES + MD_SOURCES:
        pages.update(ROOT.glob(pattern))
    return sorted(p for p in pages if p.is_file())


def all_pages() -> list[Path]:
    return source_pages()


def tracked_documents() -> list[str]:
    """Documents under version control; in an unpacked release archive,
    which has no repository, every document of the tree."""
    listed = subprocess.run(
        ["git", "ls-files", "*.org", "*.md"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode == 0 and (ROOT / ".git").exists():
        return listed.stdout.split()
    skipped = {".git", "subprojects", "build", "builddir", ".pixi", "node_modules"}
    found = []
    for suffix in ("*.org", "*.md"):
        for page in ROOT.rglob(suffix):
            relative = page.relative_to(ROOT)
            if skipped.isdisjoint(relative.parts[:-1]):
                found.append(relative.as_posix())
    return sorted(found)


def excluded_reason(path: str) -> str | None:
    for prefix, reason in EXCLUDED.items():
        if path == prefix or (prefix.endswith("/") and path.startswith(prefix)):
            return reason
    return None


def coverage() -> int:
    """Fail on a tracked document with fenced code that the runner does not
    read and that EXCLUDED does not explain."""
    read = {shown(p) for p in source_pages()}
    missing, stale = [], []
    for path in tracked_documents():
        if path in read:
            continue
        page = ROOT / path
        if not page.is_file():
            continue
        reason = excluded_reason(path)
        has_code = any(
            lang in LANGS or "file" in parse_header(hdr)
            for _, lang, hdr in fenced_blocks(page)
        )
        if has_code and reason is None:
            missing.append(path)
    for prefix in EXCLUDED:
        if not any(
            p == prefix or (prefix.endswith("/") and p.startswith(prefix))
            for p in tracked_documents()
        ):
            stale.append(prefix)
    for path in missing:
        print(
            f"{path}: has executable code blocks, is not a runner source and is "
            "not listed in EXCLUDED",
            file=sys.stderr,
        )
    for prefix in stale:
        print(f"EXCLUDED names no tracked file: {prefix}", file=sys.stderr)
    if missing or stale:
        return 1
    print(f"doc example coverage: {len(read)} sources, every other file explained")
    return 0


def classify(block: Block) -> str:
    a = block.args
    if a.get("eval", "").lower() in ("no", "never"):
        return "illustrative"
    if block.kind == "file":
        return "data"
    if (
        "needs-env" in a
        or "needs-option" in a
        or "needs-hdf5" in a
        or "needs-bin" in a
        or "needs-build" in a
        or "needs-install" in a
        or "requires" in a
        or block.kind in FOREIGN_TOOL
    ):
        return "conditional"
    return "runnable"


def inventory(pages: list[Path], as_json: bool) -> int:
    rows: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {}
    for page in pages:
        group = (
            "docs/orgmode"
            if DOCS in page.parents
            else "other org"
            if page.suffix == ".org"
            else "markdown"
        )
        row = rows.setdefault(group, {})
        for b in blocks_of(page):
            key = f"{classify(b)}:{b.kind}"
            row[key] = row.get(key, 0) + 1
            totals[key] = totals.get(key, 0) + 1
        for line, lang, hdr in fenced_blocks(page):
            if lang in LANGS or "file" in parse_header(hdr):
                continue
            key = "listing:" + (lang or "plain")
            row[key] = row.get(key, 0) + 1
            totals[key] = totals.get(key, 0) + 1
        asserted = len(listings_of(page))
        if asserted:
            row["asserted-output"] = row.get("asserted-output", 0) + asserted
            totals["asserted-output"] = totals.get("asserted-output", 0) + asserted
    if as_json:
        print(json.dumps({"groups": rows, "totals": totals}, indent=2, sort_keys=True))
        return 0
    classes: dict[str, int] = {}
    for key, n in totals.items():
        cls = key.split(":")[0]
        classes[cls] = classes.get(cls, 0) + n
    for group, row in sorted(rows.items()):
        print(f"{group}:")
        for key, n in sorted(row.items()):
            print(f"  {key:28s} {n:4d}")
    print("by class:")
    for cls, n in sorted(classes.items()):
        print(f"  {cls:28s} {n:4d}")
    print(f"  {'pages':28s} {len(pages):4d}")
    return 0


def default_build() -> Path | None:
    env = os.environ.get("GPRIDGE_BUILD_DIR")
    for cand in (env, ROOT / "builddir"):
        if cand and (Path(cand) / "gprn").exists():
            return Path(cand).resolve()
    return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("pages", nargs="*", type=Path, help="pages (default: all)")
    ap.add_argument(
        "--build-dir",
        type=Path,
        help="meson build tree with gprn, gprd and libgpr_optim",
    )
    ap.add_argument(
        "--python", default=sys.executable, help="interpreter for python blocks"
    )
    ap.add_argument("--lint", action="store_true", help="check block annotations only")
    ap.add_argument(
        "--list", action="store_true", help="list pages that have runnable blocks"
    )
    ap.add_argument(
        "--kinds",
        default="",
        help="with --list, only pages with a runnable block of one of these "
        "comma-separated kinds (c, cpp, fortran, rust, shell, python, r, julia)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="fail instead of skip when a driver binary or build tree is missing",
    )
    ap.add_argument(
        "--no-python",
        action="store_true",
        help="skip python blocks and the blocks after the first one "
        "(the pytest suite runs those pages end to end)",
    )
    ap.add_argument(
        "--prefix",
        type=Path,
        help="install root (a DESTDIR or prefix with lib/pkgconfig/gpr_optim.pc): "
        "C, C++, Fortran and Rust blocks compile and link against the installed library",
    )
    ap.add_argument(
        "--inventory",
        action="store_true",
        help="count the blocks of every source by class",
    )
    ap.add_argument("--json", action="store_true", help="--inventory as JSON")
    ap.add_argument(
        "--coverage",
        action="store_true",
        help="fail on a documentation file with code that is neither a source "
        "nor explained in EXCLUDED",
    )
    ap.add_argument("--keep", action="store_true", help="keep scratch directories")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    pages = [p.resolve() for p in args.pages] or all_pages()
    if args.coverage:
        return coverage()
    if args.inventory:
        return inventory(pages, args.json)
    if args.lint:
        return lint(pages)
    if args.list:
        kinds = {k for k in args.kinds.split(",") if k}
        for p in pages:
            blocks = runnable_blocks(p, args.no_python)
            if kinds:
                blocks = [b for b in blocks if b.kind in kinds]
            if blocks:
                print(shown(p))
        return 0

    build = args.build_dir.resolve() if args.build_dir else default_build()
    total_failed = 0
    for page in pages:
        if not blocks_of(page):
            continue
        ran, skipped, failed = run_page(
            page,
            build,
            args.python,
            args.keep,
            args.verbose,
            args.strict,
            args.no_python,
            args.prefix.resolve() if args.prefix else None,
        )
        status = "FAIL" if failed else "ok"
        print(f"{status:4s} {shown(page)}: {ran} run, {skipped} skipped")
        total_failed += failed
    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
