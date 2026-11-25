# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""A rejected Eigen version script is a configure error."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_rejected_eigen_version_script_is_an_error():
    text = (ROOT / "meson.build").read_text(encoding="utf-8")
    assert "if not cpp_compiler.has_link_argument(gpr_eigen_hide_arg)" in text
    assert (
        "error('The linker rejected --version-script for "
        "scripts/hide-eigen-instantiations.map. Eigen instantiations would "
        "stay interposable.')"
        in text
    )
    # The probe used to add the map only when has_link_argument succeeded.
    assert (
        "if cpp_compiler.has_link_argument('-Wl,--version-script=' + gpr_optim_eigen_map)"
        not in text
    )
