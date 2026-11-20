#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Derive a position-independent variant of a Kokkos easyconfig.

The Kokkos and Kokkos-Kernels easyconfigs of the foss/2026.1 generation
install static archives compiled without -fPIC. A shared library cannot link
them, and libgpr_optim.so is one. This script reads such an easyconfig and
writes the same recipe with ``'pic': True`` in its toolchain options and the
version suffix ``-pic``, so both installations can exist side by side.

A CUDA easyconfig of Kokkos itself also needs its device backend named.
The Kokkos easyblock enables CUDA only when CUDA is a runtime dependency,
and EESSI's hooks demote it to a build dependency, so on EESSI the stock
``-CUDA-`` recipe installs an OpenMP library. ``--cuda-arch`` names the
Kokkos architecture of the GPU, such as ``AMPERE80`` or ``HOPPER90``, and
the variant passes the backend to CMake itself.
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
_NAME = re.compile(r"^name = (?P<q>['\"])(?P<value>[^'\"]+)(?P=q)[ \t]*$", re.M)
_CONFIGOPTS = re.compile(r"^configopts\b", re.M)
_CUDA_ARCH = re.compile(r"[A-Z][A-Z0-9_]*\Z")


def _one(pattern: re.Pattern, text: str, what: str) -> re.Match:
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {what}, found {len(matches)}")
    return matches[0]


def pic_variant(text: str, cuda_arch: str | None = None) -> str:
    """Return the easyconfig text of the position-independent variant."""
    name = _one(_NAME, text, "name line")["value"]
    _one(_VERSION, text, "version line")
    _one(_TOOLCHAIN, text, "toolchain line")
    suffixes = list(_VERSIONSUFFIX.finditer(text))
    if len(suffixes) > 1:
        raise ValueError("expected at most one versionsuffix line")
    original = suffixes[0]["value"] if suffixes else ""
    if original.endswith(SUFFIX):
        raise ValueError("the easyconfig already is a -pic variant")
    device_core = name == "Kokkos" and "CUDA" in original
    if device_core and cuda_arch is None:
        raise ValueError("a CUDA easyconfig of Kokkos needs --cuda-arch")
    if cuda_arch is not None:
        if not device_core:
            raise ValueError("--cuda-arch applies to a CUDA easyconfig of Kokkos")
        if not _CUDA_ARCH.match(cuda_arch):
            raise ValueError("a Kokkos architecture is written in capitals")
        if _CONFIGOPTS.search(text):
            raise ValueError("the easyconfig already sets configopts")
        if re.search(r"^postinstallcmds\b", text, re.M):
            raise ValueError("the easyconfig already sets postinstallcmds")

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
    if name == "Kokkos-Kernels" and "CUDA" in original:
        # GPRidge routes its device products through cuBLAS, which the stock
        # easyconfig does not enable among the Kokkos Kernels libraries.
        text = text.rstrip("\n") + (
            "\n\n# Dense device products of a consumer go through cuBLAS.\n"
            "configopts += ' -DKokkosKernels_ENABLE_TPL_CUBLAS=ON'\n"
        )
    if cuda_arch is not None:
        text = text.rstrip("\n") + (
            "\n\n# EESSI demotes CUDA to a build dependency, and the easyblock enables\n"
            "# the CUDA backend only for a runtime one, so the backend is named here.\n"
            "configopts = ' '.join([\n"
            "    '-DKokkos_ENABLE_CUDA=ON',\n"
            f"    '-DKokkos_ARCH_{cuda_arch}=ON',\n"
            "    '-DKokkos_CUDA_DIR=$EBROOTCUDA',\n"
            "])\n"
            "\n# A CUDA build records its C++ compiler for the builds of its\n"
            "# consumers. Under EasyBuild that is an RPATH wrapper in the\n"
            "# temporary directory of this build, which a later build does not\n"
            "# have; the compiler on PATH of that build is its own wrapper.\n"
            "postinstallcmds = [\n"
            "    \"sed -i 's#/[^ ;]*/rpath_wrappers/gxx_wrapper/g++#g++#g' \"\n"
            "    \"%(installdir)s/lib*/cmake/Kokkos/KokkosConfigCommon.cmake \"\n"
            "    \"%(installdir)s/bin/kokkos_launch_compiler\",\n"
            "]\n"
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
    parser.add_argument(
        "--cuda-arch",
        help="Kokkos architecture of the GPU, for the CUDA easyconfig of Kokkos",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in args.easyconfig:
        target = args.output_dir / pic_name(source.name)
        text = source.read_text()
        device_core = (
            _one(_NAME, text, "name line")["value"] == "Kokkos"
            and "CUDA" in source.name
        )
        target.write_text(
            pic_variant(text, args.cuda_arch if device_core else None)
        )
        print(target)


if __name__ == "__main__":
    main()
