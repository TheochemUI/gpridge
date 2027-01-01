"""Compile the rgmin ABI guard against boundary-version mock headers."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cxx_compiler import cxx_command  # noqa: E402


def mock_header(tmp_path: Path, minor: int, highs_status: int = 0) -> Path:
    mock_include = tmp_path / f"rgmin-{minor}"
    mock_include.mkdir()
    (mock_include / "rgmin.h").write_text(
        f"""
#pragma once
#include <stddef.h>
#include <stdint.h>
#define RGMIN_ABI_VERSION_MAJOR 1
#define RGMIN_ABI_VERSION_MINOR {minor}
#define RGMIN_ABI_LAYOUT_REVISION 1
typedef struct {{
    uint16_t abi_major;
    uint16_t abi_minor;
    uint16_t layout_revision;
}} rgmin_abi_stamp_t;
static inline rgmin_abi_stamp_t rgmin_abi_stamp(void)
{{
    return (rgmin_abi_stamp_t){{1, {minor}, 1}};
}}
static inline int rgmin_abi_compatible(const rgmin_abi_stamp_t *) {{ return 1; }}
typedef struct {{ int unused; }} rgmin_control_t;
typedef struct {{ int unused; }} rgmin_solver_t;
typedef enum {{ RGMIN_LBFGS = 3 }} rgmin_method_t;
static inline rgmin_control_t rgmin_control_default(void) {{ return {{0}}; }}
static inline rgmin_solver_t *rgmin_solver_create(rgmin_method_t,
                                                  const rgmin_control_t *, size_t)
{{
    static rgmin_solver_t solver;
    return &solver;
}}
static inline int32_t rgmin_solver_set_highs(rgmin_solver_t *, int32_t)
{{
    return {highs_status};
}}
static inline void rgmin_solver_free(rgmin_solver_t *) {{}}
""",
        encoding="ascii",
    )
    return mock_include


def compile_with_rgmin_minor(tmp_path: Path, minor: int) -> subprocess.CompletedProcess:
    mock_include = mock_header(tmp_path, minor)
    probe = tmp_path / f"probe-{minor}.cpp"
    probe.write_text('#include "gpr/ml/RgminAbi.h"\n', encoding="ascii")
    compiler = cxx_command()
    return subprocess.run(
        compiler
        + [
            "-std=c++17",
            "-fsyntax-only",
            f"-I{mock_include}",
            f"-I{PROJECT_ROOT}",
            str(probe),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_rgmin_abi_floor_rejects_older_header(tmp_path: Path) -> None:
    for minor in (67, 68, 76, 77, 83, 84, 85):
        older = compile_with_rgmin_minor(tmp_path, minor)
        assert older.returncode != 0, (
            f"rgmin ABI 1.{minor} unexpectedly passed the guard"
        )
        assert "static assertion failed" in older.stderr


def test_rgmin_abi_floor_accepts_boundary_header(tmp_path: Path) -> None:
    boundary = compile_with_rgmin_minor(tmp_path, 86)
    assert boundary.returncode == 0, boundary.stderr


def test_rgmin_without_highs_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "check.cpp"
    source.write_text(
        """
#include <cstdio>
#include "gpr/ml/RgminAbi.h"
int main()
{
    try {
        gpr::rgmin_abi::requireCompatibleLibrary();
    } catch (const std::exception& error) {
        std::puts(error.what());
    }
}
""",
        encoding="ascii",
    )
    said = {}
    for status in (0, 1):
        work = tmp_path / f"status-{status}"
        work.mkdir()
        mock_include = mock_header(work, 86, highs_status=status)
        program = work / "check"
        subprocess.run(
            cxx_command()
            + ["-std=c++17", f"-I{mock_include}", f"-I{PROJECT_ROOT}"]
            + [str(source), "-o", str(program), "-pthread"],
            check=True,
        )
        said[status] = subprocess.run(
            [str(program)], check=True, capture_output=True, text=True
        ).stdout
    assert said[0] == ""
    assert "built without HiGHS" in said[1]
