# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.generic import Package

from spack.package import *


class RgsaddleHeaders(Package):
    """C ABI headers for rgsaddle band and index-1 sessions.

    This recipe builds OmniPotentRPC/rgsaddle
    31f48d2cb0f196bd28b2ac9774fecdaad8571688 (crate 0.3.2). The gpridge wrap
    pins a different revision, e75745f73d75297dcf7ec96d1aacaac17ed294d2, and
    overlays a headers-only Meson project that installs
    include/rgsaddle.h and provides the rgsaddle-headers dependency.
    gpridge builds that overlay and does not depend on this package.
    """

    homepage = "https://github.com/OmniPotentRPC/rgsaddle"
    git = "https://github.com/OmniPotentRPC/rgsaddle.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.3.2",
        sha256="0969e0f29d785cff633214e4cb58ef13984e4ba745f42c7c069d5d8b1459be5f",
        url=(
            "https://github.com/OmniPotentRPC/rgsaddle/archive/"
            "31f48d2cb0f196bd28b2ac9774fecdaad8571688.tar.gz"
        ),
    )

    def install(self, spec, prefix):
        install_tree("include", prefix.include)
        mkdirp(prefix.lib.pkgconfig)
        pc_path = join_path(prefix.lib.pkgconfig, "rgsaddle-headers.pc")
        lines = [
            "prefix={0}".format(prefix),
            "includedir=${prefix}/include",
            "Name: rgsaddle-headers",
            "Description: C ABI headers for rgsaddle band searches",
            "Version: {0}".format(spec.version),
            "Cflags: -I${includedir}",
            "",
        ]
        with open(pc_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
