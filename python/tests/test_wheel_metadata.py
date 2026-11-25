# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The wheel carries the meson-python METADATA record and no second copy."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from collections import Counter
from email.parser import Parser
from pathlib import Path, PurePosixPath

import pytest
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

WHEEL_ENV = "GPRIDGE_TEST_WHEEL"


def _locate_root(module_file):
    if module_file is None:
        raise RuntimeError(
            "cannot locate the checkout root because __file__ is None for "
            "test_wheel_metadata.py"
        )
    return Path(module_file).resolve().parents[2]


ROOT = _locate_root(__file__)


def _same_path(left, right):
    return os.path.realpath(left) == os.path.realpath(right)


def _sys_path_contains(sys_path, directory, cwd):
    return any(_same_path(os.path.join(cwd, entry), directory) for entry in sys_path)


def _module_path_is_permitted(module_path, interpreter_prefixes):
    resolved_module_path = Path(module_path).resolve()
    resolved_prefixes = [Path(prefix).resolve() for prefix in interpreter_prefixes]
    if any(resolved_module_path.is_relative_to(prefix) for prefix in resolved_prefixes):
        return True
    return not resolved_module_path.is_relative_to(ROOT)


def _clean_build_environment():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["OPENBLAS_CORETYPE"] = "Haswell"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _check_build_prerequisites(work, env):
    if (
        sys.platform.startswith("linux")
        and shutil.which("patchelf", path=env.get("PATH")) is None
    ):
        pytest.fail(
            "Linux wheel metadata builds require patchelf so meson-python can "
            "inspect and rewrite wheel RPATHs"
        )
    if shutil.which("ninja", path=env.get("PATH")) is None:
        pytest.fail(
            "Wheel metadata builds require the ninja executable so meson can "
            "build the wheel"
        )
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import build, json, mesonbuild as meson, mesonpy, nanobind, "
                "sys;"
                "print(json.dumps({"
                "'build': build.__file__,"
                "'meson': meson.__file__,"
                "'mesonpy': mesonpy.__file__,"
                "'nanobind': nanobind.__file__,"
                "'sys_path': sys.path"
                "}))"
            ),
        ],
        check=False,
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, (
        "declared wheel build prerequisites are unavailable outside the "
        f"checkout:\n{probe.stdout}{probe.stderr}"
    )
    resolved = json.loads(probe.stdout.splitlines()[-1])
    assert not _sys_path_contains(resolved["sys_path"], ROOT, work)
    interpreter_prefixes = (sys.prefix, sys.exec_prefix, sys.base_prefix)
    for name in ("build", "meson", "mesonpy", "nanobind"):
        assert _module_path_is_permitted(resolved[name], interpreter_prefixes), (
            f"{name} resolved inside the checkout: {resolved[name]}"
        )


def _select_wheel(supplied):
    path = Path(supplied)
    if path.is_dir():
        wheels = sorted(path.glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError(
                f"{WHEEL_ENV}={supplied} must name a directory holding exactly "
                f"one wheel, found {len(wheels)}"
            )
        return wheels[0]
    if path.is_file() and path.suffix == ".whl":
        return path
    raise ValueError(f"{WHEEL_ENV}={supplied} is neither a wheel nor a directory")


def _build_wheel(work, out):
    env = _clean_build_environment()
    _check_build_prerequisites(work, env)
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(out),
            str(ROOT),
        ],
        check=False,
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    return _select_wheel(out)


def _requirement_key(requirement):
    return (
        canonicalize_name(requirement.name),
        frozenset(canonicalize_name(extra) for extra in requirement.extras),
        requirement.specifier,
        requirement.url,
        None if requirement.marker is None else str(requirement.marker),
    )


def _requirements(texts):
    """Multiset of the parsed requirements in ``texts``."""
    return Counter(_requirement_key(Requirement(text)) for text in texts)


def _declared_requirements(project):
    """Multiset of the Requires-Dist entries ``project`` declares."""
    texts = list(project.get("dependencies", []))
    for extra, dependencies in project.get("optional-dependencies", {}).items():
        for text in dependencies:
            requirement = Requirement(text)
            marker = f"extra == {canonicalize_name(extra)!r}"
            if requirement.marker is not None:
                marker = f"({requirement.marker}) and {marker}"
            requirement.marker = Marker(marker)
            texts.append(str(requirement))
    return _requirements(texts)


def _resolve_wheel(environ, build):
    """The wheel named by ``WHEEL_ENV`` in ``environ``, else ``build()``."""
    supplied = environ.get(WHEEL_ENV)
    if supplied is None:
        return build()
    return _select_wheel(supplied)


@pytest.fixture(scope="module")
def wheel_path(tmp_path_factory):
    def build():
        return _build_wheel(
            tmp_path_factory.mktemp("wheel-build"), tmp_path_factory.mktemp("dist")
        )

    try:
        return _resolve_wheel(os.environ, build)
    except ValueError as error:
        pytest.fail(str(error))


def test_wheel_metadata_is_a_single_meson_python_record(wheel_path):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    with zipfile.ZipFile(wheel_path) as archive:
        names = [
            name
            for name in archive.namelist()
            if PurePosixPath(name).name == "METADATA"
        ]
        assert len(names) == 1
        text = archive.read(names[0]).decode("utf-8")
    message = Parser().parsestr(text)
    assert canonicalize_name(message["Name"]) == canonicalize_name(project["name"])
    dist_name = message["Name"].replace("-", "_")
    assert PurePosixPath(names[0]).parts == (
        f"{dist_name}-{message['Version']}.dist-info",
        "METADATA",
    )
    assert message["Summary"] == project["description"]
    assert message["Requires-Python"] == project["requires-python"]
    assert _requirements(message.get_all("Requires-Dist") or []) == (
        _declared_requirements(project)
    )
