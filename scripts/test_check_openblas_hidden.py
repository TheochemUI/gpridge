#!/usr/bin/env python3
"""Unit checks for check_openblas_hidden.py (no compile).

nm / readelf failures must fail the gate. A missing nm used to
return a clean dynsym and meson test openblas_cblas_hidden exited 0.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_openblas_hidden.py"


def _run(
    argv: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _write_exec(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_missing_file() -> None:
    proc = _run([sys.executable, str(SCRIPT), "/tmp/gpridge_no_such_binary"])
    assert proc.returncode == 1, proc
    assert "not a file" in proc.stderr


def test_nm_failure_is_not_clean() -> None:
    with tempfile.TemporaryDirectory() as raw:
        bindir = Path(raw)
        _write_exec(
            bindir / "nm",
            "#!/bin/sh\necho 'nm stub fail' >&2\nexit 1\n",
        )
        env = os.environ.copy()
        env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
        probe = Path(sys.executable)
        proc = _run([sys.executable, str(SCRIPT), str(probe)], env=env)
        assert proc.returncode == 1, proc
        assert "nm -D failed" in proc.stderr, proc.stderr


def test_usage() -> None:
    proc = _run([sys.executable, str(SCRIPT)])
    assert proc.returncode == 2, proc


def test_ldd_parses_absolute_needed() -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    import check_openblas_hidden as chk

    abs_path = Path("/build/subprojects/ira_stripped/libira.so")
    ldd = f"\tlinux-vdso.so.1 (0x0000)\n{abs_path} (0x00007fbe5deb1000)\n"
    assert chk.mapped_ira_from_ldd(ldd) == abs_path
    arrow = (
        "\tlibira.so => /opt/ira/lib/libira.so.0 (0x00007f00)\n"
        "\tlibopenblas.so.0 => /opt/lib/libopenblas.so.0 (0x1)\n"
    )
    assert chk.mapped_ira_from_ldd(arrow) == Path("/opt/ira/lib/libira.so.0")
    assert chk.mapped_ira_from_ldd("\tlibfoo.so => /opt/libfoo.so\n") is None
    assert chk._ira_from_needed([str(abs_path), "libc.so.6"]) == abs_path
    assert chk._ira_from_needed(["libira.so", "libc.so.6"]) is None
    sc_ldd = (
        "\tlibscalapack.so => /env/lib/libscalapack.so (0x1)\n"
        "\tlibblas.so.3 => /env/lib/libopenblasp-r0.3.33.so (0x2)\n"
    )
    assert chk.mapped_scalapack_from_ldd(sc_ldd) == Path("/env/lib/libscalapack.so")
    assert chk.mapped_openblas_from_ldd(sc_ldd) == [
        "libblas.so.3 => /env/lib/libopenblasp-r0.3.33.so"
    ]
    assert (
        chk.mapped_openblas_from_ldd("\tlibm.so.6 => /usr/lib/libm.so.6 (0x1)\n") == []
    )


def test_archive_exports() -> None:
    import check_openblas_hidden as chk

    private = {"sgemm_", "dgemm_", "ddot_", "dgesvd_"}
    dyn = """00001 T sgemm_
00002 T gpridge_blas_dgemm_
00003 W ddot_@@LAPACK
00004 t dgemm_
      U dgesvd_
"""
    assert chk._exports(dyn, private) == {"sgemm_", "ddot_"}
    assert chk.dynamic_symbols(dyn) == (
        {"dgesvd_"},
        {"sgemm_", "gpridge_blas_dgemm_", "ddot_"},
    )


def main() -> int:
    test_usage()
    test_missing_file()
    test_nm_failure_is_not_clean()
    test_ldd_parses_absolute_needed()
    test_archive_exports()
    print("test_check_openblas_hidden: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
