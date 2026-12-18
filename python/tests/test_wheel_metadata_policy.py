# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Fast policy checks for the isolated wheel metadata test."""

from __future__ import annotations

import importlib.util
import os
import shlex
import sys
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

import pytest
import test_wheel_metadata as wheel_metadata
import yaml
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
sys.path.insert(0, str(ROOT / "scripts"))
from project_version import project_version  # noqa: E402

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
    wheel = tmp_path / "gpridge-1-py3-none-any.whl"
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
    version = project_version()
    lines = [
        "Metadata-Version: 2.1",
        "Name: gpridge",
        f"Version: {version}",
        f"Summary: {project['description']}",
        f"Requires-Python: {project['requires-python']}",
        *(f"Requires-Dist: {requirement}" for requirement in requires_dist),
    ]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"gpridge-{version}.dist-info/METADATA", "\n".join(lines))
        for member in extra_members:
            archive.writestr(member, "Name: gpridge\n")
    return path


def test_the_metadata_check_accepts_a_single_matching_record(tmp_path):
    wheel = _synthetic_wheel(tmp_path / f"gpridge-{project_version()}-py3-none-any.whl")
    wheel_metadata.test_wheel_metadata_is_a_single_meson_python_record(wheel)


def test_the_metadata_check_rejects_a_second_record(tmp_path):
    wheel = _synthetic_wheel(
        tmp_path / f"gpridge-{project_version()}-py3-none-any.whl",
        extra_members=("gpridge/METADATA",),
    )
    with pytest.raises(AssertionError):
        wheel_metadata.test_wheel_metadata_is_a_single_meson_python_record(wheel)


def _replaced(lines, old, new):
    assert lines.count(old) == 1, old
    return [new if line == old else line for line in lines]


def _removed(lines, old):
    assert lines.count(old) == 1, old
    return [line for line in lines if line != old]


def _find_declared(lines, name, extra=None):
    matches = []
    for line in lines:
        req = Requirement(line)
        if canonicalize_name(req.name) != canonicalize_name(name):
            continue
        marker = str(req.marker) if req.marker is not None else None
        expected_marker = f'extra == "{extra}"' if extra is not None else None
        if marker == expected_marker:
            matches.append(line)
    assert len(matches) == 1, (name, extra, matches)
    return matches[0]


_REQUIRES_DIST_MISMATCHES = {
    "duplicate": lambda lines: [*lines, lines[0]],
    "extras": lambda lines: _replaced(
        lines, _find_declared(lines, "numpy"), "numpy[dev]"
    ),
    "direct reference": lambda lines: _replaced(
        lines,
        _find_declared(lines, "numpy"),
        "numpy @ https://example.invalid/numpy-2.0-py3-none-any.whl",
    ),
    "always-true marker": lambda lines: _replaced(
        lines,
        _find_declared(lines, "numpy"),
        f'{_find_declared(lines, "numpy")}; python_version >= "3"',
    ),
    "foreign-platform requirement": lambda lines: [
        *lines,
        'pywin32; sys_platform == "win32"',
    ],
    "specifier": lambda lines: _replaced(
        lines, _find_declared(lines, "scipy"), "scipy>=1.11"
    ),
    "moved to another extra": lambda lines: _replaced(
        lines,
        _find_declared(lines, "pytest", extra="test"),
        _find_declared(lines, "pytest", extra="test").replace(
            'extra == "test"', 'extra == "ase"'
        ),
    ),
    "missing optional requirement": lambda lines: _removed(
        lines, _find_declared(lines, "pytest", extra="test")
    ),
}


@pytest.mark.parametrize("mismatch", sorted(_REQUIRES_DIST_MISMATCHES))
def test_the_metadata_check_rejects_requirements_that_differ(tmp_path, mismatch):
    requires_dist = _REQUIRES_DIST_MISMATCHES[mismatch](_declared_requires_dist())
    wheel = _synthetic_wheel(
        tmp_path / f"gpridge-{project_version()}-py3-none-any.whl",
        requires_dist=requires_dist,
    )
    with pytest.raises(AssertionError):
        wheel_metadata.test_wheel_metadata_is_a_single_meson_python_record(wheel)


def _project_path(argument):
    return PurePosixPath(argument.removeprefix("{project}/").rstrip("/"))


def _commands(script):
    """Words of each simple command in a shell script."""
    commands = []
    for line in script.replace("\\\n", " ").splitlines():
        current = []
        for token in shlex.split(line, comments=True):
            if token in ("&&", "||", ";"):
                commands.append(current)
                current = []
            else:
                current.append(token)
        commands.append(current)
    return [words for words in commands if words]


def _pixi_run(words):
    """The words ``pixi run [options]`` runs, or None for any other command."""
    if words[:2] != ["pixi", "run"]:
        return None
    rest = words[2:]
    while rest and rest[0].startswith("-"):
        if rest.pop(0) in ("-e", "--environment", "--manifest-path"):
            rest.pop(0)
    return rest


def _unwrapped(words):
    run = _pixi_run(words)
    return words if run is None else run


def _pytest_run(words):
    """(targets, ignored paths) if a simple command runs pytest, else None."""
    words = _unwrapped(words)
    if words[:1] == ["pytest"]:
        arguments = words[1:]
    elif words[:3] == ["python", "-m", "pytest"]:
        arguments = words[3:]
    else:
        return None
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    testpaths = pyproject["tool"]["pytest"]["ini_options"]["testpaths"]
    targets = [_project_path(w) for w in arguments if not w.startswith("-")]
    ignored = [
        _project_path(w.removeprefix("--ignore="))
        for w in arguments
        if w.startswith("--ignore=")
    ]
    return targets or [PurePosixPath(p) for p in testpaths], ignored


def _pytest_runs(command):
    """(targets, ignored paths) of each pytest invocation in a shell command."""
    runs = map(_pytest_run, _commands(command))
    return [run for run in runs if run is not None]


def _wheel_outdir(words):
    """Output directory if a simple command is ``python -m build --wheel``."""
    words = _unwrapped(words)
    if words[:3] != ["python", "-m", "build"] or "--wheel" not in words:
        return None
    outdir = "dist"
    for option, value in zip(words, words[1:]):
        if option in ("--outdir", "-o"):
            outdir = value
    for word in words:
        if word.startswith("--outdir="):
            outdir = word.removeprefix("--outdir=")
    return outdir


def _pixi_tasks():
    """Task name -> every definition of it in pixi.toml."""
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    tables = [pixi.get("tasks", {})]
    tables += [feature.get("tasks", {}) for feature in pixi["feature"].values()]
    tasks = {}
    for table in tables:
        for name, task in table.items():
            definition = {"cmd": task} if isinstance(task, str) else task
            tasks.setdefault(name, []).append(definition)
    return tasks


def _expanded(command, tasks, seen=frozenset()):
    """Each simple command ``command`` runs, pixi tasks expanded, in order."""
    expanded = []
    for words in _commands(command):
        run = _pixi_run(words)
        if run and run[0] in tasks and run[0] not in seen:
            expanded += _task_commands(run[0], tasks, seen | {run[0]})
        else:
            expanded.append(words)
    return expanded


def _task_commands(name, tasks, seen):
    commands = []
    for task in tasks[name]:
        for dependency in task.get("depends-on", []):
            if not isinstance(dependency, str):
                dependency = dependency["task"]
            if dependency not in seen:
                commands += _task_commands(dependency, tasks, seen | {dependency})
        if "cmd" in task:
            commands += _expanded(task["cmd"], tasks, seen)
    return commands


def _wheel_test_steps(workflows, tasks):
    """(steps that collect the metadata test, those not given a built wheel)."""
    wheel_test = PurePosixPath(WHEEL_TEST)
    workspace = PurePosixPath("${{ github.workspace }}")
    collecting, unsupplied = [], []
    for file_name, workflow in workflows.items():
        for job_id, job in workflow["jobs"].items():
            built = set()
            for index, step in enumerate(job.get("steps", [])):
                env = {**workflow.get("env", {}), **job.get("env", {})}
                env.update(step.get("env", {}))
                supplied = env.get(WHEEL_ENV)
                collects = unbuilt = False
                for words in _expanded(step.get("run", ""), tasks):
                    run = _pytest_run(words)
                    if run is not None and any(
                        wheel_test not in ignored
                        for ignored in _runs_collecting([run], wheel_test)
                    ):
                        collects = True
                        unbuilt |= supplied is None or (
                            PurePosixPath(supplied) not in built
                        )
                    outdir = _wheel_outdir(words)
                    if outdir is not None:
                        built.add(workspace / outdir)
                if not collects:
                    continue
                where = f"{file_name}: {job_id}: {step.get('name', index)}"
                collecting.append(where)
                if unbuilt:
                    unsupplied.append(where)
    return collecting, unsupplied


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


def test_ci_supplies_the_built_wheel_to_every_wheel_metadata_run():
    workflows = {
        path.name: yaml.safe_load(path.read_text())
        for path in sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
    }
    collecting, unsupplied = _wheel_test_steps(workflows, _pixi_tasks())
    assert collecting, f"no CI workflow step runs {WHEEL_TEST}"
    assert unsupplied == [], f"{WHEEL_ENV} must name the wheel the job built"


def test_wheel_test_steps_flag_runs_without_the_built_wheel():
    build = "python -m build --wheel --no-isolation --outdir wheelhouse"
    supplied = {WHEEL_ENV: "${{ github.workspace }}/wheelhouse"}
    elsewhere = {WHEEL_ENV: "${{ github.workspace }}/dist"}
    tasks = {
        "build": [{"cmd": "pip install -e ."}],
        "test": [{"cmd": "pytest python/tests/ -v", "depends-on": ["build"]}],
        "coverage": [
            {"cmd": f"pytest python/tests/ --ignore={WHEEL_TEST}", "depends-on": []}
        ],
    }

    def job(*steps):
        return {"steps": [{"name": str(i), **step} for i, step in enumerate(steps)]}

    workflow = {
        "env": {"UNRELATED": "1"},
        "jobs": {
            "supplied": job(
                {"run": build}, {"run": f"pytest {WHEEL_TEST}", "env": supplied}
            ),
            "job-env": job({"run": f"{build}\npixi run -e python pytest {WHEEL_TEST}"})
            | {"env": supplied},
            "unset": job({"run": f"{build}\npytest {WHEEL_TEST} -q"}),
            "elsewhere": job(
                {"run": f"{build}\npytest {WHEEL_TEST}", "env": elsewhere}
            ),
            "never-built": job({"run": f"pytest {WHEEL_TEST}", "env": supplied}),
            "task": job({"run": "pixi run -e python test"}),
            "bare": job({"run": "python -m pytest -q"}),
            "ignored": job({"run": "pixi run coverage\npytest python/tests/a.py"}),
        },
    }
    collecting, unsupplied = _wheel_test_steps({"ci.yml": workflow}, tasks)
    assert collecting == [
        "ci.yml: supplied: 1",
        "ci.yml: job-env: 0",
        "ci.yml: unset: 0",
        "ci.yml: elsewhere: 0",
        "ci.yml: never-built: 0",
        "ci.yml: task: 0",
        "ci.yml: bare: 0",
    ]
    assert unsupplied == [
        "ci.yml: unset: 0",
        "ci.yml: elsewhere: 0",
        "ci.yml: never-built: 0",
        "ci.yml: task: 0",
        "ci.yml: bare: 0",
    ]


def test_wheel_test_steps_check_the_supplied_wheel_before_later_builds():
    build = "python -m build --wheel --no-isolation --outdir wheelhouse"
    supplied = {WHEEL_ENV: "${{ github.workspace }}/wheelhouse"}
    tasks = {
        "wheel": [{"cmd": build}],
        "check": [{"cmd": f"pytest {WHEEL_TEST}", "depends-on": ["wheel"]}],
        "late": [{"cmd": f"pytest {WHEEL_TEST} && {build}"}],
    }
    workflow = {
        "jobs": {
            "built-first": {"steps": [{"run": f"{build}\npytest {WHEEL_TEST}"}]},
            "built-after": {"steps": [{"run": f"pytest {WHEEL_TEST}\n{build}"}]},
            "same-line": {"steps": [{"run": f"pytest {WHEEL_TEST} && {build}"}]},
            "dependency": {"steps": [{"run": "pixi run check"}]},
            "late-task": {"steps": [{"run": "pixi run late"}]},
            "next-step": {"steps": [{"run": f"pytest {WHEEL_TEST}"}, {"run": build}]},
        },
        "env": supplied,
    }
    collecting, unsupplied = _wheel_test_steps({"ci.yml": workflow}, tasks)
    assert collecting == [
        "ci.yml: built-first: 0",
        "ci.yml: built-after: 0",
        "ci.yml: same-line: 0",
        "ci.yml: dependency: 0",
        "ci.yml: late-task: 0",
        "ci.yml: next-step: 0",
    ]
    assert unsupplied == [
        "ci.yml: built-after: 0",
        "ci.yml: same-line: 0",
        "ci.yml: late-task: 0",
        "ci.yml: next-step: 0",
    ]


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
