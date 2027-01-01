#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "rgpot-aoti @ git+https://github.com/OmniPotentRPC/rgpot.git@46dc0112061cfe9ac0b6767f6897f58b38c86557#subdirectory=tools/aoti",
# ]
# ///
"""Prepare working copies of UMA packages with rgpot's AOTInductor tools.

Run with uv from a source checkout, or with Python after Meson setup.
The command updates each named file in place.
"""

import sys
from pathlib import Path

# Configured trees include the helper, including on offline compute nodes.
source = (
    Path(__file__).resolve().parents[1]
    / "subprojects"
    / "rgpot"
    / "tools"
    / "aoti"
    / "src"
)
if source.is_dir():
    sys.path.insert(0, str(source))

from rgpot_aoti import (  # noqa: E402
    clear_elf_gnu_stack,
    clear_pt2_execstack,
    elf_needs_gnu_stack_clear,
    main,
)

__all__ = [
    "clear_elf_gnu_stack",
    "clear_pt2_execstack",
    "elf_needs_gnu_stack_clear",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
