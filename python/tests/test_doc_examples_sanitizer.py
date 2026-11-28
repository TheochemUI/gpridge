# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Preload covers programs whose link line this runner does not own.

C, C++ and Rust examples are compiled and linked with the build's sanitizer
flags. The preload still covers a program this runner does not link that
way, such as a Fortran example. These tests exercise that decision without a
sanitized build: a build tree is described by the meson-info files the
runner reads.
"""

import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "run_doc_examples_sanitizer", ROOT / "scripts" / "run_doc_examples.py"
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)

clang = shutil.which("clang")
clangxx = shutil.which("clang++")
c_compiler = clang or shutil.which("cc")


def _clang_sanitizer_missing_reason() -> str | None:
    if not sys.platform.startswith("linux"):
        return f"clang sanitizer runtime preload requires Linux (host is {sys.platform})"
    if clang is None:
        return "clang not installed"
    if clangxx is None:
        return "clang++ not installed"
    arch = platform.machine()
    checks = [
        (clang, f"libclang_rt.asan-{arch}.a"),
        (clang, f"libclang_rt.ubsan_standalone-{arch}.a"),
        (clangxx, runner.SANITIZER_RUNTIME_NAMES["clang"]["address"]),
        (clangxx, runner.SANITIZER_RUNTIME_NAMES["clang"]["undefined"]),
    ]
    for compiler, runtime_name in checks:
        result = subprocess.run(
            [compiler, f"-print-file-name={runtime_name}"],
            capture_output=True,
            text=True,
            check=False,
        )
        found = result.stdout.strip()
        if result.returncode != 0 or not found or not Path(found).is_file():
            return (
                f"missing clang sanitizer runtime {runtime_name} "
                f"({compiler} -print-file-name={runtime_name} returned {found!r})"
            )
    return None


_MISSING_CLANG_RUNTIME = _clang_sanitizer_missing_reason()
needs_clang_runtimes = pytest.mark.skipif(
    _MISSING_CLANG_RUNTIME is not None,
    reason=_MISSING_CLANG_RUNTIME or "",
)
needs_c_compiler = pytest.mark.skipif(
    c_compiler is None,
    reason="clang/cc C compiler not installed",
)


@pytest.fixture(autouse=True)
def _no_inherited_preload(monkeypatch):
    # Under scripts/run_sanitized_pytest.sh the interpreter has the runtimes
    # preloaded, and the compilers started here would inherit them.
    monkeypatch.delenv("LD_PRELOAD", raising=False)


def _build_tree(tmp_path, sanitize, compiler_id="clang", exelist=None):
    info = tmp_path / "meson-info"
    info.mkdir()
    (info / "intro-buildoptions.json").write_text(
        json.dumps([{"name": "b_sanitize", "value": sanitize}])
    )
    (info / "intro-compilers.json").write_text(
        json.dumps(
            {
                "host": {
                    "cpp": {
                        "id": compiler_id,
                        "exelist": exelist or [clangxx or "clang++"],
                    }
                }
            }
        )
    )
    return tmp_path


@needs_clang_runtimes
def test_a_sanitized_tree_names_the_address_and_undefined_runtimes(tmp_path):
    build = _build_tree(tmp_path, ["address", "undefined"])
    runtimes = runner.build_sanitizer_runtimes(build)
    assert [Path(r).name for r in runtimes] == [
        runner.SANITIZER_RUNTIME_NAMES["clang"]["address"],
        runner.SANITIZER_RUNTIME_NAMES["clang"]["undefined"],
    ]
    assert all(Path(r).is_file() for r in runtimes)


def test_a_plain_tree_preloads_nothing(tmp_path):
    assert runner.build_sanitizer_runtimes(_build_tree(tmp_path, [])) == []
    assert runner.build_sanitizer_runtimes(None) == []


def test_sanitizer_link_flags_follow_b_sanitize(tmp_path):
    build = _build_tree(tmp_path, ["address", "undefined"])
    assert runner.sanitizer_link_flags(build) == ["-fsanitize=address,undefined"]
    assert runner.sanitizer_shared_link_flags(build) == [
        "-fsanitize=address,undefined",
        "-shared-libsan",
        "-fsanitize-link-c++-runtime",
        "-lstdc++",
    ]
    plain = tmp_path / "plain"
    plain.mkdir()
    plain_build = _build_tree(plain, "none")
    assert runner.sanitizer_link_flags(plain_build) == []
    assert runner.sanitizer_shared_link_flags(plain_build) == []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert runner.sanitizer_link_flags(_build_tree(empty, [])) == []
    assert runner.sanitizer_link_flags(None) == []
    assert runner.sanitizer_shared_link_flags(None) == []


def test_gcc_does_not_get_clang_sanitizer_link_flags(tmp_path):
    # g++ 13 rejects -shared-libasan and -fsanitize-link-c++-runtime.
    # GCC links libasan shared unless -static-libasan is set, and libubsan
    # already defines __ubsan_vptr_type_cache.
    address = _build_tree(
        tmp_path,
        ["address", "undefined"],
        compiler_id="gcc",
        exelist=["g++"],
    )
    assert runner.sanitizer_shared_link_flags(address) == [
        "-fsanitize=address,undefined"
    ]
    assert runner.clang_cxx_runtime_link_flags(["g++"]) == []
    assert runner.clang_cxx_runtime_link_flags(["clang"]) == [
        "-fsanitize-link-c++-runtime",
        "-lstdc++",
    ]
    undefined = tmp_path / "ubsan"
    undefined.mkdir()
    undefined_build = _build_tree(
        undefined, ["undefined"], compiler_id="gcc", exelist=["/usr/bin/gcc"]
    )
    assert runner.sanitizer_shared_link_flags(undefined_build) == [
        "-fsanitize=undefined"
    ]


def test_a_compiler_without_the_runtime_is_an_error(tmp_path):
    missing = tmp_path / "no-runtime-compiler"
    missing.write_text('#!/bin/sh\necho "$1" | sed "s/^-print-file-name=//"\n')
    missing.chmod(0o755)
    build = _build_tree(tmp_path, ["address"], exelist=[str(missing)])
    expected = runner.SANITIZER_RUNTIME_NAMES["clang"]["address"]
    with pytest.raises(RuntimeError, match=expected):
        runner.build_sanitizer_runtimes(build)


@needs_clang_runtimes
@needs_c_compiler
def test_a_program_is_checked_for_the_preloaded_runtimes(tmp_path):
    runtimes = runner.build_sanitizer_runtimes(
        _build_tree(tmp_path, ["address", "undefined"])
    )
    source = tmp_path / "hello.c"
    source.write_text("int main(void) { return 0; }\n")
    exe = tmp_path / "hello"
    subprocess.run([c_compiler, str(source), "-o", str(exe)], check=True)
    env = {"GPR_SANITIZER_PRELOAD": ":".join(runtimes)}

    assert runner.runtimes_missing_from(exe, env, tmp_path) == []

    absent = str(tmp_path / "libclang_rt.asan-absent.so")
    env = {"GPR_SANITIZER_PRELOAD": absent}
    assert runner.runtimes_missing_from(exe, env, tmp_path) == [absent]
    assert runner.runtimes_missing_from(exe, {}, tmp_path) == []
