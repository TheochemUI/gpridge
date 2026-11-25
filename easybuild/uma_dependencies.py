#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Easyconfigs for what the UMA oracle needs beyond the foss toolchain.

The UMA oracle is an engine plugin that links libtorch and reads its
configuration as a Cap'n Proto message. The foss/2026.1 generation of EESSI
has neither, and its Python (3.14) is newer than the torch wheels the oracle
is built against, so a Python torch package is not an option there.

``libtorch`` is the C++ distribution of PyTorch as the PyTorch project
publishes it: prebuilt libraries with their bundled dependencies, installed
by unpacking. It is a binary install under the system toolchain; nothing in
it is compiled here. The CPU variant serves a host oracle; a CUDA variant
(``cu128``, ...) carries its own CUDA runtime libraries and serves an oracle
on a GPU. ``RGPOT_TORCH_ROOT`` in the module is what the rgpot build reads.

``CapnProto`` is built from source with the compiler of the toolchain.

    uma_dependencies.py libtorch --variant cpu --sha256 SUM -o DIR
    uma_dependencies.py capnproto -o DIR
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

LIBTORCH_VERSION = "2.8.0"
# The archive of each variant as download.pytorch.org names it.
LIBTORCH_VARIANT = re.compile(r"cpu|cu[0-9]{3}")
# sha256 of the archives this file has been used with.
LIBTORCH_SHA256 = {
    "cpu": "8dea5bcfed4b53ca0f6852517bea4b4d1f3ff1cc0c21da662e834d34af1ec824",
    "cu128": "a7ae18620b36fa91a4cc83dad0d69287804ba3e5b9f26e5db5cab10c27e84e17",
}
# A stack that ships a PyTorch module (some sites add one on top of EESSI for
# their GPU nodes) provides torch through it; the oracle then links the torch
# of that module and no libtorch install is needed.
PYTORCH_MODULE_VERSION = "2.10.0"
CAPNPROTO_VERSION = "1.4.0"
CAPNPROTO_SHA256 = "fa02378ad522b318916b9ad928d1372fc9abd43dd1f4f0392e50450f5c87828f"
GCCCORE = "15.2.0"
CMAKE = "4.2.1"


def libtorch_suffix(variant: str) -> str:
    return "-" + variant


def libtorch_recipe(variant: str, sha256: str | None = None) -> str:
    if not LIBTORCH_VARIANT.fullmatch(variant):
        raise ValueError("variant is cpu or a CUDA tag such as cu128")
    sha256 = sha256 or LIBTORCH_SHA256.get(variant)
    if sha256 is None or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError(f"a sha256 of the {variant} archive is required")
    remote = f"libtorch-shared-with-deps-{LIBTORCH_VERSION}%2B{variant}.zip"
    local = f"libtorch-shared-with-deps-{LIBTORCH_VERSION}-{variant}.zip"
    return f"""# Copyright (c) gpridge developers
# Written by easybuild/uma_dependencies.py. A binary install.
easyblock = 'Tarball'

name = 'libtorch'
version = {LIBTORCH_VERSION!r}
versionsuffix = {libtorch_suffix(variant)!r}

homepage = 'https://pytorch.org'
description = ('The C++ distribution of PyTorch as published by the PyTorch '
               'project: prebuilt libraries with their bundled dependencies.')

toolchain = SYSTEM

source_urls = ['https://download.pytorch.org/libtorch/{variant}']
sources = [{{'download_filename': {remote!r}, 'filename': {local!r}}}]
checksums = [{sha256!r}]

# The libraries are prebuilt: they locate their bundled dependencies through
# their own $ORIGIN run paths and carry none of the toolchain's.
check_readelf_rpath = False

sanity_check_paths = {{
    'files': ['build-version', 'lib/libtorch.so', 'lib/libtorch_cpu.so',
              'include/torch/csrc/api/include/torch/torch.h'],
    'dirs': ['include', 'lib'],
}}

# The rgpot build takes torch from this tree.
modextravars = {{'RGPOT_TORCH_ROOT': '%(installdir)s'}}

moduleclass = 'lib'
"""


def capnproto_recipe() -> str:
    return f"""# Copyright (c) gpridge developers
# Written by easybuild/uma_dependencies.py.
easyblock = 'CMakeMake'

name = 'CapnProto'
version = {CAPNPROTO_VERSION!r}

homepage = 'https://capnproto.org'
description = "Cap'n Proto: a data interchange format and capability-based RPC system."

toolchain = {{'name': 'GCCcore', 'version': {GCCCORE!r}}}
toolchainopts = {{'pic': True}}

source_urls = ['https://capnproto.org/']
sources = ['capnproto-c++-%(version)s.tar.gz']
checksums = [{CAPNPROTO_SHA256!r}]

builddependencies = [('CMake', {CMAKE!r})]

configopts = '-DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=ON'

sanity_check_paths = {{
    'files': ['bin/capnp', 'bin/capnpc-c++', 'include/capnp/message.h',
              'lib/libcapnp.%s' % SHLIB_EXT, 'lib/libkj.%s' % SHLIB_EXT],
    'dirs': ['lib/cmake/CapnProto'],
}}
sanity_check_commands = ['capnp --version']

moduleclass = 'lib'
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="what", required=True)
    torch = sub.add_parser("libtorch")
    torch.add_argument("--variant", default="cpu")
    torch.add_argument("--sha256")
    torch.add_argument("-o", "--output", type=Path, required=True)
    capnp = sub.add_parser("capnproto")
    capnp.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.what == "libtorch":
        name = f"libtorch-{LIBTORCH_VERSION}{libtorch_suffix(args.variant)}.eb"
        text = libtorch_recipe(args.variant, args.sha256)
    else:
        name = f"CapnProto-{CAPNPROTO_VERSION}-GCCcore-{GCCCORE}.eb"
        text = capnproto_recipe()
    (args.output / name).write_text(text)
    print(args.output / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
