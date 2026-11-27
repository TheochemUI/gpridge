"""The rgmin-disabled compile check fails closed.

Two includers of one guarded header can share a dependency count and a
source path (a PIC object and a non-PIC object). Sorting those rows must
not compare the compile_commands dict. A guarded file no translation unit
reached is a failed check, not a note on a successful exit.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_rgmin_disabled_build.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_rgmin_disabled_build", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compile_commands(root: Path, outputs: list[str]) -> None:
    (root / "tu.cpp").write_text("int tu;\n")
    entries = []
    for output in outputs:
        entries.append(
            {
                "directory": str(root),
                "file": "tu.cpp",
                "arguments": [
                    "c++",
                    "-DUSE_RGMIN",
                    "-c",
                    "tu.cpp",
                    "-o",
                    output,
                ],
            }
        )
    (root / "compile_commands.json").write_text(json.dumps(entries))


def run_check(checker, monkeypatch, root: Path, build: Path, guarded, deps):
    monkeypatch.setattr(checker, "guarded_files", lambda _root: set(guarded))
    monkeypatch.setattr(checker, "ninja_deps", lambda _ninja, _builddir: deps)

    def succeed(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(checker.subprocess, "run", succeed)
    monkeypatch.setattr(
        sys, "argv", ["check_rgmin_disabled_build.py", str(root), str(build)]
    )
    return checker.main()


def test_tied_includers_sort_without_comparing_compile_entries(tmp_path, monkeypatch):
    root = tmp_path / "src"
    build = tmp_path / "build"
    root.mkdir()
    build.mkdir()
    header = root / "used.hpp"
    header.write_text("#ifdef USE_RGMIN\n#endif\n")
    compile_commands(root, ["a.o", "a.pic.o"])
    # The command json lives next to the build the checker reads.
    (build / "compile_commands.json").write_text(
        (root / "compile_commands.json").read_text()
    )
    reached = header.resolve()
    code = run_check(
        load_checker(),
        monkeypatch,
        root,
        build,
        {reached},
        {"a.o": [reached], "a.pic.o": [reached]},
    )
    assert code == 0


def test_unreached_guarded_file_fails_the_check(tmp_path, monkeypatch):
    root = tmp_path / "src"
    build = tmp_path / "build"
    root.mkdir()
    build.mkdir()
    header = root / "used.hpp"
    header.write_text("#ifdef USE_RGMIN\n#endif\n")
    orphan = root / "orphan.hpp"
    orphan.write_text("#ifdef USE_ANNEAL\n#endif\n")
    compile_commands(root, ["tu.o"])
    (build / "compile_commands.json").write_text(
        (root / "compile_commands.json").read_text()
    )
    used = header.resolve()
    code = run_check(
        load_checker(),
        monkeypatch,
        root,
        build,
        {used, orphan.resolve()},
        {"tu.o": [used]},
    )
    assert code == 1


def test_unconfigured_source_is_not_a_hole(tmp_path, monkeypatch):
    root = tmp_path / "src"
    build = tmp_path / "build"
    root.mkdir()
    build.mkdir()
    header = root / "used.hpp"
    header.write_text("#ifdef USE_RGMIN\n#endif\n")
    pentamer = root / "DimerPentamerCallsTest.cpp"
    pentamer.write_text("#ifdef USE_RGMIN\n#endif\n")
    compile_commands(root, ["tu.o"])
    (build / "compile_commands.json").write_text(
        (root / "compile_commands.json").read_text()
    )
    used = header.resolve()
    code = run_check(
        load_checker(),
        monkeypatch,
        root,
        build,
        {used, pentamer.resolve()},
        {"tu.o": [used]},
    )
    assert code == 0


def test_unbuilt_object_is_built_then_checked(tmp_path, monkeypatch):
    root = tmp_path / "src"
    build = tmp_path / "build"
    root.mkdir()
    build.mkdir()
    header = root / "used.hpp"
    header.write_text("#ifdef USE_RGMIN\n#endif\n")
    compile_commands(root, ["missing.o"])
    (build / "compile_commands.json").write_text(
        (root / "compile_commands.json").read_text()
    )
    reached = header.resolve()
    calls = {"deps": 0, "built": []}

    def deps(_ninja, _builddir):
        calls["deps"] += 1
        if calls["deps"] == 1:
            return {}
        return {"missing.o": [reached]}

    def run(command, **kwargs):
        if "-C" in command and "-t" not in command:
            calls["built"].append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    checker = load_checker()
    monkeypatch.setattr(checker, "guarded_files", lambda _root: {reached})
    monkeypatch.setattr(checker, "ninja_deps", deps)
    monkeypatch.setattr(checker.subprocess, "run", run)
    monkeypatch.setattr(
        sys, "argv", ["check_rgmin_disabled_build.py", str(root), str(build)]
    )
    assert checker.main() == 0
    assert calls["deps"] == 2
    assert calls["built"] and calls["built"][0][-1] == "missing.o"


def test_built_object_without_a_dep_record_fails(tmp_path, monkeypatch):
    root = tmp_path / "src"
    build = tmp_path / "build"
    root.mkdir()
    build.mkdir()
    (build / "present.o").write_bytes(b"")
    header = root / "used.hpp"
    header.write_text("#ifdef USE_RGMIN\n#endif\n")
    compile_commands(root, ["present.o"])
    (build / "compile_commands.json").write_text(
        (root / "compile_commands.json").read_text()
    )
    built = []

    def run(command, **kwargs):
        if "-C" in command and "-t" not in command:
            built.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    checker = load_checker()
    monkeypatch.setattr(checker, "guarded_files", lambda _root: {header.resolve()})
    monkeypatch.setattr(checker, "ninja_deps", lambda _ninja, _builddir: {})
    monkeypatch.setattr(checker.subprocess, "run", run)
    monkeypatch.setattr(
        sys, "argv", ["check_rgmin_disabled_build.py", str(root), str(build)]
    )
    assert checker.main() == 1
    assert built == []


def _graph_run(listing: str):
    def run(command, **kwargs):
        if "-t" in command and "targets" in command:
            return subprocess.CompletedProcess(command, 0, listing, "")
        return subprocess.CompletedProcess(command, 0, "", "")

    return run


def test_unrecorded_object_fails_while_rgmin_is_in_the_graph(tmp_path, monkeypatch):
    root = tmp_path / "src"
    build = tmp_path / "build"
    root.mkdir()
    build.mkdir()
    compile_commands(root, ["missing.o"])
    (build / "compile_commands.json").write_text(
        (root / "compile_commands.json").read_text()
    )
    checker = load_checker()
    monkeypatch.setattr(checker, "guarded_files", lambda _root: set())
    monkeypatch.setattr(checker, "ninja_deps", lambda _ninja, _builddir: {})
    monkeypatch.setattr(
        checker.subprocess,
        "run",
        _graph_run("subprojects/rgmin/librgmin.a: CUSTOM_COMMAND\n"),
    )
    monkeypatch.setattr(
        sys, "argv", ["check_rgmin_disabled_build.py", str(root), str(build)]
    )
    assert checker.main() == 1


def test_unrecorded_object_passes_when_the_graph_has_no_rgmin(tmp_path, monkeypatch):
    root = tmp_path / "src"
    build = tmp_path / "build"
    root.mkdir()
    build.mkdir()
    compile_commands(root, ["missing.o"])
    (build / "compile_commands.json").write_text(
        (root / "compile_commands.json").read_text()
    )
    checker = load_checker()
    monkeypatch.setattr(checker, "guarded_files", lambda _root: set())
    monkeypatch.setattr(checker, "ninja_deps", lambda _ninja, _builddir: {})
    monkeypatch.setattr(
        checker.subprocess,
        "run",
        _graph_run("tests/test_gpr: cpp_LINKER\n"),
    )
    monkeypatch.setattr(
        sys, "argv", ["check_rgmin_disabled_build.py", str(root), str(build)]
    )
    assert checker.main() == 0
