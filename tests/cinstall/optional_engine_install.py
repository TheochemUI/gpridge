#!/usr/bin/env python3
"""Fail if meson install requires an engine this build did not produce.

``use_lammps=auto`` (and ``disabled``) must not put ``liblammps_engine.so``
on the install plan when the shared library is absent. The same holds for
every product under ``engines/<name>/``: a missing build output is not an
install input. On a tree that still installs those missing files, this
exits 1 before ``meson install``.
"""

from __future__ import annotations

import json
import os
import sys

GPRIDGE_ENGINES = (
    "liblammps_engine.so",
    "libcpmd_engine.so",
    "libcp2k_engine.so",
)


def option(options: list[dict], name: str) -> str:
    for item in options:
        if item.get("name") == name:
            return str(item.get("value"))
    return ""


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: optional_engine_install.py BUILDDIR", file=sys.stderr)
        return 2
    build = sys.argv[1]
    info = os.path.join(build, "meson-info")
    with open(
        os.path.join(info, "intro-buildoptions.json"), encoding="utf-8"
    ) as handle:
        options = json.load(handle)
    with open(
        os.path.join(info, "intro-install_plan.json"), encoding="utf-8"
    ) as handle:
        plan = json.load(handle)
    use_lammps = option(options, "use_lammps")
    missing: list[str] = []
    seen: set[str] = set()
    for src in plan.get("targets", {}):
        base = os.path.basename(src)
        under_engines = f"{os.sep}engines{os.sep}" in src
        if base not in GPRIDGE_ENGINES and not under_engines:
            continue
        if os.path.isfile(src) or src in seen:
            continue
        seen.add(src)
        missing.append(src)
    if use_lammps != "enabled":
        lammps = os.path.join(build, "liblammps_engine.so")
        listed = any(
            os.path.basename(src) == "liblammps_engine.so"
            for src in plan.get("targets", {})
        )
        if listed and not os.path.isfile(lammps) and lammps not in seen:
            missing.append(lammps)
    if missing:
        print("meson install requires engines that were not built:", file=sys.stderr)
        for path in missing:
            print(path, file=sys.stderr)
        return 1
    if use_lammps == "disabled" and os.path.isfile(
        os.path.join(build, "liblammps_engine.so")
    ):
        print("use_lammps=disabled still produced liblammps_engine.so", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
