#!/usr/bin/env python3
"""Run the code blocks of the org documentation pages, in order, as written.

Each page under docs/orgmode is one session in a scratch directory. Blocks
run in document order:

* ``python`` blocks share one interpreter namespace.
* ``bash`` and ``sh`` blocks share one shell (working directory and
  variables persist) started with ``set -euo pipefail``.
* ``c``, ``cpp`` and ``fortran`` blocks are complete programs. Each is
  compiled against the build tree's ``libgpr_optim`` and executed.

Header arguments on ``#+begin_src`` lines:

``:eval no :why REASON``
    Do not run the block. The reason is required for the languages above
    and is checked by ``--lint``. Use it for fragments, output listings,
    and steps that need hardware or downloads the test host lacks.
``:needs-env NAME``
    Run only when the environment variable NAME is set and non-empty.
``:requires mod1,mod2``
    Run only when these Python modules import.
``:needs-bin NAME``
    Run only when the executable NAME is found (``gprn`` and ``gprd``
    resolve to the build tree).
``:expect REGEX``
    The block's standard output must match the regular expression
    (``re.search`` with ``re.M``). Quote the value if it holds spaces.

``--lint`` fails when an executable block is neither run nor justified.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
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
}
BLOCK = re.compile(
    r"^[ \t]*#\+begin_src[ \t]+(?P<lang>[\w+]+)(?P<hdr>[^\n]*)\n"
    r"(?P<body>.*?)^[ \t]*#\+end_src",
    re.S | re.M | re.I,
)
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
    out = []
    for m in BLOCK.finditer(text):
        kind = LANGS.get(m.group("lang").lower())
        if kind is None:
            continue
        line = text.count("\n", 0, m.start()) + 1
        body = textwrap.dedent(m.group("body"))
        out.append(
            Block(
                page,
                line,
                m.group("lang").lower(),
                kind,
                m.group("hdr"),
                body,
                parse_header(m.group("hdr")),
            )
        )
    return out


def skip_reason(block: Block, bindirs: list[Path]) -> str | None:
    a = block.args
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
    binary = a.get("needs-bin")
    if binary and find_binary(binary, bindirs) is None:
        return f"needs binary {binary}"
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
    the same paths."""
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
        elif a.startswith("-D"):
            flags.append(a)
        i += 1
    return flags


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


class Session:
    def __init__(
        self,
        page: Path,
        workdir: Path,
        bindir: Path,
        build: Path | None,
        python: str,
        verbose: bool,
    ):
        self.page, self.workdir, self.bindir, self.build = page, workdir, bindir, build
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

    def run_compiled(self, b: Block, index: int) -> tuple[bool, str]:
        if self.build is None:
            return False, "no build tree: pass --build-dir"
        suffix = {"c": ".c", "cpp": ".cpp", "fortran": ".f90"}[b.kind]
        src = self.workdir / f"doc_block_{index}{suffix}"
        src.write_text(b.body)
        exe = self.workdir / f"doc_block_{index}.out"
        libdir = self.build
        flags = []
        if b.kind == "c":
            cc = [compiler("gcc", "cc"), "-std=c11"]
            flags = ["-I", str(ROOT), "-I", str(ROOT / "gpr" / "capi")]
        elif b.kind == "cpp":
            cc = [compiler("g++", "c++"), "-std=c++20"]
            flags = ["-I", str(ROOT), "-I", str(ROOT / "include"), "-I", str(libdir)]
            flags += build_cxx_flags(libdir)
            candidates = [
                os.environ.get("EIGEN_INCLUDE"),
                os.path.join(os.environ.get("CONDA_PREFIX", ""), "include", "eigen3"),
                "/usr/include/eigen3",
            ]
            eigen = next((Path(c) for c in candidates if c and Path(c).is_dir()), None)
            if eigen is not None:
                flags += ["-I", str(eigen)]
        else:
            cc = [compiler("gfortran", "gfortran")]
            flags = ["-I", str(ROOT / "fortran"), "-J", str(self.workdir)]
            fsrc = ROOT / "fortran" / "gpr_optim.f90"
            if fsrc.exists():
                flags = flags + [str(fsrc)]
        cmd = (
            cc
            + flags
            + [
                str(src),
                "-o",
                str(exe),
                f"-L{libdir}",
                "-lgpr_optim",
                f"-Wl,-rpath,{libdir}",
                "-Wl,--allow-shlib-undefined",
                "-lm",
            ]
        )
        r = subprocess.run(
            cmd, cwd=self.workdir, env=self.env, capture_output=True, text=True
        )
        if r.returncode != 0:
            return False, "compile failed:\n" + " ".join(
                cmd
            ) + "\n" + r.stdout + r.stderr
        r = subprocess.run(
            [str(exe)],
            cwd=self.workdir,
            env=self.env,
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


def run_page(
    page: Path,
    build: Path | None,
    python: str,
    keep: bool,
    verbose: bool,
    strict: bool,
    no_python: bool = False,
) -> tuple[int, int, int]:
    blocks = blocks_of(page)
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
    session = Session(page, workdir, bindir, build, python, verbose)
    ran = skipped = failed = 0
    python_pending = False
    try:
        for i, b in enumerate(blocks):
            reason = skip_reason(b, [bindir])
            if reason is None and no_python and is_python_package_shell(b):
                reason = "installed Python module runs under pytest"
            elif reason is None and no_python and b.kind == "python":
                reason = "python blocks run under pytest"
                python_pending = True
            elif reason is None and python_pending:
                reason = "follows a python block; pytest runs the page end to end"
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
            if reason is None and b.kind in ("c", "cpp", "fortran") and build is None:
                reason = "no build tree" if not strict else None
            if reason:
                skipped += 1
                if verbose:
                    print(f"skip {b.where} [{b.lang}]: {reason}")
                continue
            if b.kind == "python":
                ok, out = session.run_python(b)
            elif b.kind == "shell":
                ok, out = session.run_shell(b)
            else:
                ok, out = session.run_compiled(b, i)
            if ok and "expect" in b.args:
                if not re.search(b.args["expect"], out, re.M):
                    ok = False
                    out += f"\n(output did not match :expect {b.args['expect']!r})"
            if ok:
                ran += 1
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


def all_pages() -> list[Path]:
    return sorted(DOCS.rglob("*.org"))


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
    ap.add_argument("pages", nargs="*", type=Path, help="org pages (default: all)")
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
    ap.add_argument("--keep", action="store_true", help="keep scratch directories")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    pages = [p.resolve() for p in args.pages] or all_pages()
    if args.lint:
        return lint(pages)
    if args.list:
        for p in pages:
            if runnable_blocks(p, args.no_python):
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
        )
        status = "FAIL" if failed else "ok"
        print(f"{status:4s} {shown(page)}: {ran} run, {skipped} skipped")
        total_failed += failed
    return 1 if total_failed else 0


if __name__ == "__main__":
    sys.exit(main())
