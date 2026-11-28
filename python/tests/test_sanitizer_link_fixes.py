# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Checks for the sanitizer link and rgpot engine-link fixes.

These import the generators and apply the rgpot wrap patch. They do not need
a configured build. Point GPR_SOURCE_ROOT at another tree to run the same
assertions against that tree's sources.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GPR_SOURCE_ROOT", Path(__file__).resolve().parents[2]))
PATCH = (
    ROOT
    / "subprojects"
    / "packagefiles"
    / "rgpot"
    / "classical-engine-link-rgpot.patch"
)
FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "rgpot_4a5a732_engines.meson"
)
UPSTREAM_FIRST_LINE = 480

# Archives composite_engine and skala_engine used to link_whole, and that
# librgpot already link_wholes through rgpotentials.
_COMPOSITE_ARCHIVES = ("lennard_jones", "morse", "zbl", "cpmdpot", "d4pot")
_SKALA_ARCHIVES = ("nwchempot", "skala")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _apply_engine_patch(tmp_path: Path) -> str:
    """Apply the wrap patch to the pinned rgpot engine section."""
    body = []
    for line in FIXTURE.read_text().splitlines(True):
        if line.startswith("#"):
            continue
        body.append(line)
    padded = ["\n"] * (UPSTREAM_FIRST_LINE - 1) + body
    destination = tmp_path / "CppCore"
    destination.mkdir()
    meson_build = destination / "meson.build"
    meson_build.write_text("".join(padded))
    result = subprocess.run(
        ["patch", "-p1", "--forward", "--input", str(PATCH)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return meson_build.read_text()


def _shared_library(text: str, name: str) -> str:
    marker = f"{name} = shared_library("
    start = text.find(marker)
    assert start >= 0, f"{name} is missing after the patch"
    depth = 0
    for index, char in enumerate(text[start:], start):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    raise AssertionError(f"{name} call is not closed")


def test_composite_and_skala_do_not_relink_librgpot_archives(tmp_path):
    text = _apply_engine_patch(tmp_path)
    assert "_linkto += rgpotentials" in text
    assert "link_whole: [rgpot_core] + _linkto + _rpc_whole" in text
    for archive in (*_COMPOSITE_ARCHIVES, *_SKALA_ARCHIVES):
        in_list = (
            f"rgpotentials += [{archive}]" in text
            or f"rgpotentials = [{archive}" in text
        )
        assert in_list, f"{archive} is not in the umbrella"

    composite = _shared_library(text, "composite_engine")
    skala = _shared_library(text, "skala_engine")
    for block, archives in (
        (composite, _COMPOSITE_ARCHIVES),
        (skala, _SKALA_ARCHIVES),
    ):
        assert "link_with: [rgpot]" in block
        assert "link_whole" not in block
        for archive in archives:
            assert re.search(rf"\b{archive}\b", block) is None

    # The earlier engines stay on the same rule.
    for name in ("classical_engine", "mopac_engine", "nwchem_engine", "cpmd_engine"):
        block = _shared_library(text, name)
        assert "link_whole" not in block
        assert "link_with: [rgpot]" in block


def test_smoke_rust_link_is_clang_only_and_splits_cxx():
    script = ROOT / "tests" / "cinstall" / "smoke.sh"
    libs = "-L/opt/lib -lgpr_optim -fsanitize=address,undefined"

    def printed(*cxx: str) -> list[str]:
        result = subprocess.run(
            [
                "sh",
                str(script),
                "--print-clang-sanitize-rust-flags",
                libs,
                *cxx,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.split()

    assert printed("ccache", "clang++", "-m64") == [
        "-C",
        "linker=clang++",
        "-C",
        "link-arg=-m64",
        "-C",
        "link-arg=-fsanitize-link-c++-runtime",
        "-C",
        "link-arg=-lstdc++",
    ]
    assert printed("clang++") == [
        "-C",
        "linker=clang++",
        "-C",
        "link-arg=-fsanitize-link-c++-runtime",
        "-C",
        "link-arg=-lstdc++",
    ]
    assert printed("g++") == []
    assert printed("ccache", "g++", "-m64") == []

    plain = subprocess.run(
        [
            "sh",
            str(script),
            "--print-clang-sanitize-rust-flags",
            "-L/opt/lib -lgpr_optim",
            "clang++",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert plain.stdout.strip() == ""

    def preloaded(libs: str, *cxx: str) -> str:
        result = subprocess.run(
            [
                "sh",
                str(script),
                "--print-gcc-rust-sanitizer-preload",
                libs,
                *cxx,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    gcc_preload = preloaded(libs, "g++")
    asan_path, ubsan_path = gcc_preload.split(":")
    assert asan_path.endswith("libasan.so")
    assert ubsan_path.endswith("libubsan.so")
    assert preloaded(libs, "ccache", "clang++", "-m64") == ""
    assert preloaded("-L/opt/lib -lgpr_optim", "g++") == ""
    address_only = preloaded("-L/opt/lib -lgpr_optim -fsanitize=address", "g++")
    assert address_only.endswith("libasan.so")
    assert "libubsan.so" not in address_only

    # The CMake consumer takes the flag from the generated package, not from
    # a hand-added linker flag in this script. GCC does not forward
    # -fsanitize= to rustc; that would statically link a second runtime.
    source = script.read_text()
    assert "CMAKE_EXE_LINKER_FLAGS" not in source
    assert "clang_sanitize_rust_flags" in source
    assert "gcc_rust_sanitizer_preload" in source
    assert "case ${compiler##*/} in" in source


def test_cmake_config_carries_clang_only_ubsan_runtime():
    cmake = _load(
        "gpr_optim_cmake_link", ROOT / "scripts" / "gpr_optim_cmake.py"
    )

    def rendered(cxx_id: str, sanitize: str = "address,undefined") -> str:
        return cmake.render_config(
            "/usr/local",
            "lib",
            "include",
            "0.0.0",
            "1",
            "10",
            sanitize,
            "stdc++",
            cxx_id=cxx_id,
        )

    clang = rendered("clang")
    assert (
        'INTERFACE_LINK_OPTIONS "-fsanitize=address,undefined" '
        '"-fsanitize-link-c++-runtime"'
    ) in clang
    assert 'INTERFACE_LINK_LIBRARIES "stdc++"' in clang
    gcc = rendered("gcc")
    assert "-fsanitize-link-c++-runtime" not in gcc
    assert 'INTERFACE_LINK_OPTIONS "-fsanitize=address,undefined"' in gcc
    assert 'INTERFACE_LINK_LIBRARIES "stdc++"' in gcc
    assert "-fsanitize" not in rendered("clang", "none")
    meson = (ROOT / "meson.build").read_text()
    assert "'--cxx-id'" in meson


def _runner():
    return _load("run_doc_examples_link", ROOT / "scripts" / "run_doc_examples.py")


def _flag_tree(tmp_path: Path, sanitize, exelist, compiler_id) -> Path:
    info = tmp_path / "meson-info"
    info.mkdir(parents=True)
    (info / "intro-buildoptions.json").write_text(
        json.dumps([{"name": "b_sanitize", "value": sanitize}])
    )
    compiler = {"id": compiler_id, "exelist": exelist}
    (info / "intro-compilers.json").write_text(
        json.dumps({"host": {"c": compiler, "cpp": compiler}})
    )
    return tmp_path


def test_shared_link_flags_follow_the_compiler(tmp_path):
    runner = _runner()
    clang = _flag_tree(
        tmp_path / "clang",
        ["address", "undefined"],
        ["clang++"],
        "clang",
    )
    assert runner.sanitizer_shared_link_flags(clang) == [
        "-fsanitize=address,undefined",
        "-shared-libsan",
        "-fsanitize-link-c++-runtime",
        "-lstdc++",
    ]
    gcc = _flag_tree(
        tmp_path / "gcc",
        ["address", "undefined"],
        ["g++"],
        "gcc",
    )
    assert runner.sanitizer_shared_link_flags(gcc) == ["-fsanitize=address,undefined"]
    assert "-shared-libasan" not in runner.sanitizer_shared_link_flags(gcc)
    assert runner.clang_cxx_runtime_link_flags(["clang"]) == [
        "-fsanitize-link-c++-runtime",
        "-lstdc++",
    ]
    assert runner.clang_cxx_runtime_link_flags(["g++"]) == []
    # Cargo and the compiled C/C++ examples consume this list.
    source = (ROOT / "scripts" / "run_doc_examples.py").read_text()
    assert "self.sanitizer_shared_link_flags," in source
    assert "[*self.sanitizer_shared_link_flags, *link]" in source


def test_compiled_examples_are_described_as_sanitized():
    docstring = (ROOT / "python" / "tests" / "test_doc_examples_sanitizer.py").read_text()
    runner = (ROOT / "scripts" / "run_doc_examples.py").read_text()
    assert "without being built with sanitizer flags" not in docstring
    assert "not built with sanitizer flags" not in runner
    assert "C, C++ and Rust examples are compiled and linked" in docstring
    assert "C and C++ examples are linked with the sanitizer flags" in runner


def _pair_local_source() -> str:
    return (
        ROOT / "tests" / "gpr" / "ml" / "GaussianProcessRegressionTest.cpp"
    ).read_text()


def _pair_local_function(source: str) -> str:
    match = re.search(
        r"gpr::Observation pairLocalObservation\(.*?^\}",
        source,
        re.S | re.M,
    )
    assert match, "pairLocalObservation is missing"
    return match.group(0)


def _effective_drawn(function: str, n_conf: int, drawn: int | None) -> int:
    default = int(re.search(r"Eigen::Index drawn = (\d+)", function).group(1))
    if drawn is None:
        drawn = default
    if re.search(r"if \(drawn < n_conf\) \{\s*drawn = n_conf;\s*\}", function):
        drawn = max(drawn, n_conf)
    return drawn


def _max_gradient_index(drawn: int, n_conf: int) -> int:
    # set.y(set.n_conf + dim * set.n_conf + i) at dim = 8, i = n_conf - 1.
    return drawn + 8 * drawn + (n_conf - 1)


def test_pair_local_observation_indexes_stay_inside_y():
    source = _pair_local_source()
    function = _pair_local_function(source)
    assert "set.y(set.n_conf + dim * set.n_conf + i)" in function
    calls = re.findall(
        r"pairLocalObservation\(\s*cfg\s*,\s*(\d+)(?:\s*,\s*(\d+))?\s*\)",
        source,
    )
    assert calls, "no pairLocalObservation calls"
    checked = {(int(n), int(d) if d else None) for n, d in calls}
    # The default draw of 4 is what a future call with only n_conf uses.
    checked.update({(n, None) for n in (3, 4, 5, 8)})
    for n_conf, drawn in sorted(checked, key=lambda item: (item[0], item[1] or 0)):
        used = _effective_drawn(function, n_conf, drawn)
        last = _max_gradient_index(used, n_conf)
        size = 10 * used
        assert last < size, (
            f"pairLocalObservation(cfg, {n_conf}"
            + ("" if drawn is None else f", {drawn}")
            + f") reads index {last} of {size}"
        )
    # The restored-SCG calls pass (8, 8) and read the last in-range entry.
    assert (8, 8) in checked
    assert _max_gradient_index(8, 8) == 79
    assert 10 * 8 == 80


def test_gcc_rejects_the_clang_flags_and_links_libasan_shared(tmp_path):
    source = tmp_path / "main.c"
    source.write_text("int main(void) { return 0; }\n")
    rejected = subprocess.run(
        ["g++", "-shared-libasan", "-x", "c++", "-c", "-o", "/dev/null", str(source)],
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0
    assert "unrecognized command-line option" in rejected.stderr
    rejected = subprocess.run(
        [
            "g++",
            "-fsanitize-link-c++-runtime",
            "-x",
            "c++",
            "-c",
            "-o",
            "/dev/null",
            str(source),
        ],
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0
    assert "unrecognized command-line option" in rejected.stderr

    exe = tmp_path / "asan"
    subprocess.run(
        ["gcc", "-fsanitize=address", str(source), "-o", str(exe)],
        check=True,
    )
    ldd = subprocess.run(
        ["ldd", str(exe)], check=True, capture_output=True, text=True
    )
    assert "libasan.so" in ldd.stdout
    static = tmp_path / "asan-static"
    subprocess.run(
        [
            "gcc",
            "-fsanitize=address",
            "-static-libasan",
            str(source),
            "-o",
            str(static),
        ],
        check=True,
    )
    ldd_static = subprocess.run(
        ["ldd", str(static)], check=True, capture_output=True, text=True
    )
    assert "libasan.so" not in ldd_static.stdout

    clang = shutil.which("clang")
    assert clang, "clang is required to check -fsanitize-link-c++-runtime"
    accepted = subprocess.run(
        [
            clang,
            "-fsanitize=undefined",
            "-fsanitize-link-c++-runtime",
            "-lstdc++",
            str(source),
            "-o",
            str(tmp_path / "clang-ub"),
        ],
        capture_output=True,
        text=True,
    )
    assert accepted.returncode == 0, accepted.stderr


def test_pkg_config_keeps_a_compiler_neutral_sanitize_flag():
    # -fsanitize= is valid for gcc and clang. The clang-only driver flag
    # stays out of the .pc file; the CMake package and the smoke-test rustc
    # link carry it.
    pc = _load("gpr_optim_pc_link", ROOT / "scripts" / "gpr_optim_pc.py")
    rendered = pc.render("/usr/local", "lib", "include", "0.0.0", [], "address,undefined")
    assert "-fsanitize=address,undefined" in rendered
    assert "-fsanitize-link-c++-runtime" not in rendered
    assert "-shared-libasan" not in rendered


def test_clang_capnp_word_copy_uses_memcpy():
    # Clang deletes capnp::word's copy constructor, so a vector range
    # constructor does not compile. The wrap copies the words with memcpy.
    patch = (
        ROOT
        / "subprojects"
        / "packagefiles"
        / "rgpot"
        / "clang-capnp-word-copy.patch"
    )
    text = patch.read_text()
    assert "std::memcpy" in text
    assert "std::vector<capnp::word>(words.begin(), words.end())" in text
    wrap = (ROOT / "subprojects" / "rgpot.wrap").read_text()
    assert "rgpot/clang-capnp-word-copy.patch" in wrap
    factory = ROOT / "subprojects" / "rgpot" / "CppCore" / "rgpot" / "PotentialFactory.cc"
    if factory.is_file():
        source = factory.read_text()
        assert "std::vector<capnp::word>(words.begin(), words.end())" not in source
        assert "std::memcpy" in source
