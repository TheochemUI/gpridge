#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Derive a position-independent variant of a Kokkos easyconfig.

The Kokkos and Kokkos-Kernels easyconfigs of the foss/2026.1 generation
install static archives compiled without -fPIC. A shared library cannot link
them, and libgpr_optim.so is one. This script reads such an easyconfig and
writes the same recipe with ``'pic': True`` in its toolchain options and the
version suffix ``-pic``, so both installations can exist side by side.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SUFFIX = "-pic"
_VERSION = re.compile(r"^version = (?P<q>['\"])[^'\"]+(?P=q)[ \t]*$", re.M)
_VERSIONSUFFIX = re.compile(
    r"^versionsuffix = (?P<q>['\"])(?P<value>[^'\"]*)(?P=q)[ \t]*$", re.M
)
_TOOLCHAIN = re.compile(r"^toolchain = \{[^{}\n]*\}[ \t]*$", re.M)
_TOOLCHAINOPTS = re.compile(r"^toolchainopts = \{(?P<body>[^{}\n]*)\}[ \t]*$", re.M)
_SUFFIXED_DEP = re.compile(
    r"\((?P<q>['\"])(?P<name>[^'\"]+)(?P=q), (?P<version>[^,()]+), versionsuffix\)"
)
_PLAIN_KOKKOS_DEP = re.compile(r"\((?P<q>['\"])Kokkos(?P=q), version\)")


def _one(pattern: re.Pattern, text: str, what: str) -> re.Match:
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {what}, found {len(matches)}")
    return matches[0]


def pic_variant(text: str) -> str:
    """Return the easyconfig text of the position-independent variant."""
    _one(_VERSION, text, "version line")
    _one(_TOOLCHAIN, text, "toolchain line")
    suffixes = list(_VERSIONSUFFIX.finditer(text))
    if len(suffixes) > 1:
        raise ValueError("expected at most one versionsuffix line")
    original = suffixes[0]["value"] if suffixes else ""
    if original.endswith(SUFFIX):
        raise ValueError("the easyconfig already is a -pic variant")

    # Other packages keep the suffix they were installed with; only the
    # Kokkos dependency follows this recipe to its -pic installation.
    def keep(match: re.Match) -> str:
        if match["name"] == "Kokkos":
            return match[0]
        return f"('{match['name']}', {match['version']}, {original!r})"

    text = _SUFFIXED_DEP.sub(keep, text)
    text = _PLAIN_KOKKOS_DEP.sub("('Kokkos', version, versionsuffix)", text)

    if suffixes:
        text = _VERSIONSUFFIX.sub(
            "versionsuffix = " + repr(original + SUFFIX), text, count=1
        )
    else:
        text = _VERSION.sub(
            lambda m: m[0] + "\nversionsuffix = " + repr(SUFFIX), text, count=1
        )

    options = list(_TOOLCHAINOPTS.finditer(text))
    if len(options) > 1:
        raise ValueError("expected at most one toolchainopts line")
    if options:
        body = options[0]["body"].strip()
        if re.search(r"['\"]pic['\"]", body):
            raise ValueError("the easyconfig already sets the pic option")
        merged = (body + ", " if body else "") + "'pic': True"
        text = _TOOLCHAINOPTS.sub("toolchainopts = {" + merged + "}", text, count=1)
    else:
        text = _TOOLCHAIN.sub(
            lambda m: m[0] + "\ntoolchainopts = {'pic': True}", text, count=1
        )
    return text


def pic_name(name: str) -> str:
    if not name.endswith(".eb"):
        raise ValueError("an easyconfig file name ends in .eb")
    return name[: -len(".eb")] + SUFFIX + ".eb"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("easyconfig", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in args.easyconfig:
        target = args.output_dir / pic_name(source.name)
        target.write_text(pic_variant(source.read_text()))
        print(target)


if __name__ == "__main__":
    main()
