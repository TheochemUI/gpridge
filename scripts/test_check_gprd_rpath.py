#!/usr/bin/env python3
"""Unit checks for check_gprd_rpath.py without compiling a probe."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import check_gprd_rpath as check


def test_non_conda_prefix_without_openblas() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        libraries = {
            "libmpi.so.40": "/opt/slate/lib/libmpi.so.40",
            "libslate.so.2025": "/opt/slate/lib/libslate.so.2025",
        }
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(check, "_rpath_entries", return_value=["/opt/slate/lib"]),
            patch.object(check, "_ldd_report", return_value=(libraries, [])),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 0


def test_pixi_host_lib64_subdir_rejects_foreign_libmpi() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        libraries = {
            "libmpi.so.40": "/usr/lib64/glibc-hwcaps/x86-64-v3/libmpi.so.40",
        }
        with (
            patch.dict(os.environ, {"CONDA_PREFIX": "/opt/pixi"}, clear=True),
            patch.object(
                check,
                "_rpath_entries",
                return_value=["/usr/lib64/glibc-hwcaps/x86-64-v3"],
            ),
            patch.object(check, "_ldd_report", return_value=(libraries, [])),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 1


def test_eessi_ebroot_lib_and_lib64() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        root = "/cvmfs/software.eessi.io/versions/2026.06/software/OpenMPI/5.0.8"
        libraries = {
            "libmpi.so.40": root + "/lib/libmpi.so.40",
            "libopenblas.so.0": root + "/../OpenBLAS/0.3.29/lib64/libopenblas.so.0",
        }
        with (
            patch.dict(
                os.environ,
                {
                    "EBROOTOPENMPI": root,
                    "EBROOTOPENBLAS": root + "/../OpenBLAS/0.3.29",
                },
                clear=True,
            ),
            patch.object(
                check,
                "_rpath_entries",
                return_value=["/usr/lib64", root + "/lib"],
            ),
            patch.object(check, "_ldd_report", return_value=(libraries, [])),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 0


def test_eessi_rejects_distro_libmpi() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        libraries = {"libmpi.so.40": "/usr/lib64/libmpi.so.40"}
        with (
            patch.dict(
                os.environ,
                {"EBROOTOPENMPI": "/cvmfs/software.eessi.io/OpenMPI/5.0.8"},
                clear=True,
            ),
            patch.object(check, "_rpath_entries", return_value=["/usr/lib64"]),
            patch.object(check, "_ldd_report", return_value=(libraries, [])),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 1


def test_spack_view_accepts_libmpi() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        libraries = {"libmpi.so.40": "/opt/view/lib/libmpi.so.40"}
        with (
            patch.dict(os.environ, {"SPACK_ENV_VIEW": "/opt/view"}, clear=True),
            patch.object(check, "_rpath_entries", return_value=["/opt/view/lib"]),
            patch.object(check, "_ldd_report", return_value=(libraries, [])),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 0


def test_ldd_report_env_handling() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ebroot = Path(tmp) / "OpenMPI"
        (ebroot / "lib").mkdir(parents=True)
        binary = Path(tmp) / "gprd"
        binary.write_bytes(b"")
        seen_envs: list[dict[str, str]] = []

        class _FakeProc:
            stdout = ""

        def fake_run(cmd, *, check=False, capture_output=False, text=False, env=None):
            seen_envs.append(dict(env or {}))
            return _FakeProc()

        with (
            patch.dict(
                os.environ,
                {
                    "CONDA_PREFIX": "/opt/pixi",
                    "LD_LIBRARY_PATH": "/some/dir",
                    "LD_PRELOAD": "/some/preload.so",
                },
                clear=True,
            ),
            patch.object(check.subprocess, "run", side_effect=fake_run),
        ):
            check._ldd_report(binary)
        assert "LD_LIBRARY_PATH" not in seen_envs[-1]
        assert "LD_PRELOAD" not in seen_envs[-1]

        with (
            patch.dict(
                os.environ,
                {
                    "EBROOTOPENMPI": str(ebroot),
                    "LD_LIBRARY_PATH": "/existing/lib",
                    "LD_PRELOAD": "/some/preload.so",
                },
                clear=True,
            ),
            patch.object(check.subprocess, "run", side_effect=fake_run),
        ):
            check._ldd_report(binary)
        assert "LD_PRELOAD" not in seen_envs[-1]
        assert seen_envs[-1]["LD_LIBRARY_PATH"] == f"/existing/lib:{ebroot / 'lib'}"


def test_linked_openblas_must_resolve() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        libraries = {"libmpi.so.40": "/opt/slate/lib/libmpi.so.40"}
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(check, "_rpath_entries", return_value=["/opt/slate/lib"]),
            patch.object(
                check,
                "_ldd_report",
                return_value=(libraries, ["libopenblas.so.0"]),
            ),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 1


def main() -> int:
    test_non_conda_prefix_without_openblas()
    test_pixi_host_lib64_subdir_rejects_foreign_libmpi()
    test_eessi_ebroot_lib_and_lib64()
    test_eessi_rejects_distro_libmpi()
    test_spack_view_accepts_libmpi()
    test_ldd_report_env_handling()
    test_linked_openblas_must_resolve()
    print("test_check_gprd_rpath: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
