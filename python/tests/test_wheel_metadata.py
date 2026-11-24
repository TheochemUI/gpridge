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
from email.parser import Parser
from pathlib import Path, PurePosixPath

import pytest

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
    if any(
        resolved_module_path.is_relative_to(prefix) for prefix in resolved_prefixes
    ):
        return True
    return not resolved_module_path.is_relative_to(ROOT)


def _clean_build_environment():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["OPENBLAS_CORETYPE"] = "Haswell"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _check_build_prerequisites(work, env):
    if sys.platform.startswith("linux") and shutil.which(
        "patchelf", path=env.get("PATH")
    ) is None:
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
        assert _module_path_is_permitted(
            resolved[name], interpreter_prefixes
        ), (
            f"{name} resolved inside the checkout: {resolved[name]}"
        )


def test_wheel_metadata_is_a_single_meson_python_record(tmp_path):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    work = tmp_path / "wheel-build"
    work.mkdir()
    out = tmp_path / "dist"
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
    wheels = sorted(out.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as archive:
        names = [
            name
            for name in archive.namelist()
            if PurePosixPath(name).name == "METADATA"
        ]
        assert len(names) == 1
        assert PurePosixPath(names[0]).parts[-2].endswith(".dist-info")
        text = archive.read(names[0]).decode("utf-8")
    message = Parser().parsestr(text)
    assert message["Summary"] == project["description"]
    assert message["Requires-Python"] == project["requires-python"]
    assert "numpy" in (message.get_all("Requires-Dist") or [])
