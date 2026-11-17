#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Composite docs/source/_static/og-image.png (1200x630) from assets/branding/gpridge-saddle-logo.svg.

Places the existing canonical saddle mark + wordmark SVG centered onto a solid
off-white 1200x630 canvas (#F8FAFC) with no added artwork or text.
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SVG = ROOT / "assets" / "branding" / "gpridge-saddle-logo.svg"
TARGET_PNG = ROOT / "docs" / "source" / "_static" / "og-image.png"
WIDTH = 1200
HEIGHT = 630
LOGO_WIDTH = 880
BG_RGB = (248, 250, 252)  # #F8FAFC


def render_card() -> bytes:
    from PIL import Image

    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        raise SystemExit("rsvg-convert is required on PATH (use pixi -e docs)")
    if not SOURCE_SVG.is_file():
        raise SystemExit(f"missing source SVG: {SOURCE_SVG}")

    raw_png = subprocess.run(
        [rsvg, "-w", str(LOGO_WIDTH), str(SOURCE_SVG)],
        check=True,
        capture_output=True,
    ).stdout

    logo = Image.open(io.BytesIO(raw_png)).convert("RGBA")
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (*BG_RGB, 255))
    x = (WIDTH - logo.width) // 2
    y = (HEIGHT - logo.height) // 2
    canvas.alpha_composite(logo, (x, y))

    out = io.BytesIO()
    canvas.convert("RGB").save(out, format="PNG", optimize=True)
    return out.getvalue()


def check_card(path: Path = TARGET_PNG) -> list[str]:
    from PIL import Image

    errors: list[str] = []
    if not SOURCE_SVG.is_file():
        errors.append(f"missing source asset {SOURCE_SVG}")
    if not path.is_file():
        return [*errors, f"missing social card {path}"]
    with Image.open(path) as img:
        if img.format != "PNG":
            errors.append(f"{path}: expected PNG, got {img.format}")
        if img.size != (WIDTH, HEIGHT):
            errors.append(
                f"{path}: expected {WIDTH}x{HEIGHT}, got {img.size[0]}x{img.size[1]}"
            )
        if img.mode != "RGB":
            errors.append(f"{path}: expected opaque RGB image, got {img.mode}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="render og-image.png")
    group.add_argument("--check", action="store_true", help="verify og-image.png")
    args = parser.parse_args()

    if args.write:
        TARGET_PNG.write_bytes(render_card())
        print(
            f"wrote {TARGET_PNG.relative_to(ROOT)} ({WIDTH}x{HEIGHT}) from {SOURCE_SVG.relative_to(ROOT)}"
        )
        return 0

    errors = check_card()
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print(f"{TARGET_PNG.relative_to(ROOT)}: {WIDTH}x{HEIGHT} RGB PNG ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
