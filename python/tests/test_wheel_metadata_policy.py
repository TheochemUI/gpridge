# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Fast policy checks for the isolated wheel metadata test."""

from __future__ import annotations

import importlib.util
import os
import shlex
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

import pytest
import test_wheel_metadata as wheel_metadata
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from test_wheel_metadata import (
    WHEEL_ENV,
    _locate_root,
    _module_path_is_permitted,
    _resolve_wheel,
    _same_path,
    _select_wheel,
    _sys_path_contains,
)

ROOT = Path(__file__).resolve().parents[2]
WHEEL_TEST = "python/tests/test_wheel_metadata.py"


def test_root_conftest_identifies_the_source_package():
    spec = importlib.util.spec_from_file_location(
        "root_conftest_policy", ROOT / "conftest.py"
    )
    assert spec is not None
    assert spec.loader is not None
    root_conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root_conftest)
    assert root_conftest._entry_is_source_tree(str(ROOT / "python"))
    assert not root_conftest._entry_is_source_tree(str(ROOT / "subprojects"))


@pytest.mark.parametrize("environment", (".pixi/envs/x", ".venv"))
def test_wheel_build_prerequisites_allow_interpreter_prefixes_only(environment):
    prefix = ROOT / environment
    module_path = prefix / "lib" / "python3.12" / "site-packages" / "build.py"
    assert _module_path_is_permitted(module_path, (prefix,))
    assert not _module_path_is_permitted(ROOT / "python" / "build.py", (prefix,))


def _must_not_build():
    raise AssertionError("a supplied wheel must not trigger a wheel build")


def test_a_supplied_wheel_is_used_without_building(tmp_path):
    wheel = tmp_path / "gpr_optim-1-py3-none-any.whl"
    wheel.write_bytes(b"")
    assert _resolve_wheel({WHEEL_ENV: str(tmp_path)}, _must_not_build) == wheel
    assert _resolve_wheel({WHEEL_ENV: str(wheel)}, _must_not_build) == wheel


def test_a_bad_supplied_wheel_is_an_error_not_a_build(tmp_path):
    with pytest.raises(ValueError) as raised:
        _resolve_wheel({WHEEL_ENV: str(tmp_path)}, _must_not_build)
    assert str(raised.value) == (
        f"{WHEEL_ENV}={tmp_path} must name a directory holding exactly one "
        "wheel, found 0"
    )


def test_without_a_supplied_wheel_exactly_one_is_built(tmp_path):
    built = []

    def build():
        built.append(tmp_path / "built.whl")
        return built[-1]

    assert _resolve_wheel({}, build) == tmp_path / "built.whl"
    assert built == [tmp_path / "built.whl"]


def _declared_requires_dist():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    lines = list(project["dependencies"])
    for extra, dependencies in project["optional-dependencies"].items():
        lines += [f'{dependency}; extra == "{extra}"' for dependency in dependencies]
    return lines


def _synthetic_wheel(path, extra_members=(), requires_dist=None):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    if requires_dist is None:
        requires_dist = _declared_requires_dist()
    lines = [
        "Metadata-Version: 2.1",
        "Name: gpr_optim",
        "Version: 0.7.0",
        f"Summary: {project['description']}",
        f"Requires-Python: {project['requires-python']}",
        *(f"Requires-Dist: {requirement}" for requirement in requires_dist),
    ]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("gpr_optim-0.7.0.dist-info/METADATA", "\n".join(lines))
        for member in extra_members:
            archive.writestr(member, "Name: gpr_optim\n")
    return path


def test_the_metadata_check_accepts_a_single_matching_record(tmp_path):
    wheel = _synthetic_wheel(tmp_path / "gpr_optim-0.7.0-py3-none-any.whl")
    wheel_metadata.test_wheel_metadata_is_a_single_meson_python_record(wheel)


def test_the_metadata_check_rejects_a_second_record(tmp_path):
    wheel = _synthetic_wheel(
        tmp_path / "gpr_optim-0.7.0-py3-none-any.whl",
        extra_members=("gpr_optim/METADATA",),
    )
    with pytest.raises(AssertionError):
        wheel_metadata.test_wheel_metadata_is_a_single_meson_python_record(wheel)


def _replaced(lines, old, new):
    assert lines.count(old) == 1, old
    return [new if line == old else line for line in lines]


def _removed(lines, old):
    assert lines.count(old) == 1, old
    return [line for line in lines if line != old]


_REQUIRES_DIST_MISMATCHES = {
    "duplicate": lambda lines: [*lines, lines[0]],
    "extras": lambda lines: _replaced(lines, "numpy", "numpy[dev]"),
    "direct reference": lambda lines: _replaced(
        lines, "numpy", "numpy @ https://example.invalid/numpy-2.0-py3-none-any.whl"
    ),
    "always-true marker": lambda lines: _replaced(
        lines, "numpy", 'numpy; python_version >= "3"'
    ),
    "foreign-platform requirement": lambda lines: [
        *lines,
        'pywin32; sys_platform == "win32"',
    ],
    "specifier": lambda lines: _replaced(lines, "scipy>=1.10", "scipy>=1.11"),
    "moved to another extra": lambda lines: _replaced(
        lines, 'pytest>=7; extra == "test"', 'pytest>=7; extra == "ase"'
    ),
    "missing optional requirement": lambda lines: _removed(
        lines, 'pytest>=7; extra == "test"'
    ),
}


@pytest.mark.parametrize("mismatch", sorted(_REQUIRES_DIST_MISMATCHES))
def test_the_metadata_check_rejects_requirements_that_differ(tmp_path, mismatch):
    requires_dist = _REQUIRES_DIST_MISMATCHES[mismatch](_declared_requires_dist())
    wheel = _synthetic_wheel(
        tmp_path / "gpr_optim-0.7.0-py3-none-any.whl", requires_dist=requires_dist
    )
    with pytest.raises(AssertionError):
        wheel_metadata.test_wheel_metadata_is_a_single_meson_python_record(wheel)


def _project_path(argument):
    return PurePosixPath(argument.removeprefix("{project}/").rstrip("/"))


def _pytest_runs(command):
    """(targets, ignored paths) of each pytest invocation in a shell command."""
    tokens = shlex.split(command)
    commands, current = [], []
    for token in tokens:
        if token in ("&&", "||", ";"):
            commands.append(current)
            current = []
        else:
            current.append(token)
    commands.append(current)
    runs = []
    for words in commands:
        if not words or words[0] != "pytest":
            continue
        targets = [_project_path(w) for w in words[1:] if not w.startswith("-")]
        ignored = [
            _project_path(w.removeprefix("--ignore="))
            for w in words[1:]
            if w.startswith("--ignore=")
        ]
        runs.append((targets, ignored))
    return runs


def _runs_collecting(runs, path):
    return [
        ignored
        for targets, ignored in runs
        if any(target == path or target in path.parents for target in targets)
    ]


def test_pytest_runs_parse_targets_and_ignores_per_command():
    command = (
        "export X=1 && pytest {project}/python/tests/a.py -q && "
        "pytest {project}/python/tests -q --ignore={project}/python/tests/b.py"
    )
    assert _pytest_runs(command) == [
        ([PurePosixPath("python/tests/a.py")], []),
        ([PurePosixPath("python/tests")], [PurePosixPath("python/tests/b.py")]),
    ]


def test_existing_wheel_jobs_do_not_rebuild_the_wheel():
    wheel_test = PurePosixPath(WHEEL_TEST)
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    coverage = pixi["feature"]["python"]["tasks"]["test-coverage"]["cmd"]
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    cibuildwheel = pyproject["tool"]["cibuildwheel"]["test-command"]
    for command in (coverage, cibuildwheel):
        collecting = _runs_collecting(_pytest_runs(command), wheel_test)
        assert collecting, f"no pytest run collects {WHEEL_TEST}: {command}"
        for ignored in collecting:
            assert wheel_test in ignored, command


def test_wheel_build_prerequisites_are_test_dependencies():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    requirements = [
        Requirement(text)
        for text in pyproject["project"]["optional-dependencies"]["test"]
    ]
    installed_with_test = {
        canonicalize_name(requirement.name)
        for requirement in requirements
        if requirement.marker is None or requirement.marker.evaluate({"extra": "test"})
    }
    for dependency in ("build", "meson", "meson-python", "nanobind", "ninja"):
        assert canonicalize_name(dependency) in installed_with_test


def test_locate_root_rejects_a_missing_module_file():
    with pytest.raises(RuntimeError) as raised:
        _locate_root(None)
    assert str(raised.value) == (
        "cannot locate the checkout root because __file__ is None for "
        "test_wheel_metadata.py"
    )


def test_locate_root_follows_a_symlinked_module_file(tmp_path):
    checkout = tmp_path / "checkout"
    tests = checkout / "python" / "tests"
    tests.mkdir(parents=True)
    module = tests / "test_wheel_metadata.py"
    module.write_text("")
    link = tmp_path / "linked_test.py"
    link.symlink_to(module)
    assert _locate_root(str(link)) == checkout.resolve()


def test_same_path_resolves_symlinks_and_dot_segments(tmp_path):
    real = tmp_path / "real"
    (real / "child").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    assert _same_path(link, real)
    assert _same_path(real / "child" / "..", real)
    assert not _same_path(real / "child", real)


def test_sys_path_contains_matches_the_checkout_by_resolved_path(tmp_path):
    checkout = tmp_path / "checkout"
    other = tmp_path / "other"
    checkout.mkdir()
    other.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(checkout, target_is_directory=True)
    assert _sys_path_contains([str(other), str(alias)], checkout, other)
    assert _sys_path_contains([str(checkout) + os.sep], checkout, other)
    assert _sys_path_contains(["../alias"], checkout, other)
    assert _sys_path_contains([""], checkout, checkout)
    assert not _sys_path_contains(["", str(other)], checkout, other)
    assert not _sys_path_contains([str(checkout / "python")], checkout, other)


def test_select_wheel_accepts_one_wheel_or_a_directory_holding_one(tmp_path):
    wheel = tmp_path / "gpridge-1-py3-none-any.whl"
    wheel.write_bytes(b"")
    (tmp_path / "notes.txt").write_text("")
    assert _select_wheel(str(wheel)) == wheel
    assert _select_wheel(str(tmp_path)) == wheel


def test_select_wheel_rejects_anything_else(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    crowded = tmp_path / "crowded"
    crowded.mkdir()
    (crowded / "a-1-py3-none-any.whl").write_bytes(b"")
    (crowded / "b-1-py3-none-any.whl").write_bytes(b"")
    not_a_wheel = tmp_path / "gpridge.tar.gz"
    not_a_wheel.write_bytes(b"")
    missing = tmp_path / "missing"
    cases = {
        empty: (
            f"{WHEEL_ENV}={empty} must name a directory holding exactly one "
            "wheel, found 0"
        ),
        crowded: (
            f"{WHEEL_ENV}={crowded} must name a directory holding exactly one "
            "wheel, found 2"
        ),
        not_a_wheel: f"{WHEEL_ENV}={not_a_wheel} is neither a wheel nor a directory",
        missing: f"{WHEEL_ENV}={missing} is neither a wheel nor a directory",
    }
    for supplied, message in cases.items():
        with pytest.raises(ValueError) as raised:
            _select_wheel(str(supplied))
        assert str(raised.value) == message
