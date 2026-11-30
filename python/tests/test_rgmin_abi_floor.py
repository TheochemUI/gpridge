"""Compile the rgmin ABI guard against boundary-version mock headers."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from cxx_compiler import cxx_command  # noqa: E402

import re  # noqa: E402

FLOOR = int(
    re.search(
        r"#define GPR_RGMIN_ABI_MIN_MINOR (\d+)",
        (PROJECT_ROOT / "gpr" / "ml" / "RgminAbi.h").read_text(encoding="utf-8"),
    ).group(1)
)


def compile_with_rgmin_minor(tmp_path: Path, minor: int) -> subprocess.CompletedProcess:
    mock_include = tmp_path / f"rgmin-{minor}"
    mock_include.mkdir()
    (mock_include / "rgmin.h").write_text(
        f"""
#pragma once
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
""",
        encoding="ascii",
    )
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
    older = compile_with_rgmin_minor(tmp_path, FLOOR - 1)
    assert older.returncode != 0, f"rgmin ABI 1.{FLOOR - 1} unexpectedly passed the guard"
    assert "static assertion failed" in older.stderr


def test_rgmin_abi_floor_accepts_boundary_header(tmp_path: Path) -> None:
    boundary = compile_with_rgmin_minor(tmp_path, FLOOR)
    assert boundary.returncode == 0, boundary.stderr
