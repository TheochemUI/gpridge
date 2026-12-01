# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import os

from spack_repo.builtin.build_systems.generic import Package

from spack.package import (
    InstallError,
    depends_on,
    install,
    install_tree,
    join_path,
    maintainers,
    make_jobs,
    mkdirp,
    version,
    which,
)


class RgsaddleHeaders(Package):
    """C ABI library for rgsaddle band, path and index-1 sessions.

    This recipe builds OmniPotentRPC/rgsaddle
    dc4de8fb2eea96232cf65a5be541297298587756 (crate 0.8.0). The gpridge wrap
    pins the same revision. That checkout's meson project installs
    include/rgsaddle.h and provides the rgsaddle-headers dependency.
    GPRidge builds the pin with
    ``--features capi`` and links the shared library. This recipe builds
    the same pin for a standalone prefix. gpridge does not depend on this
    package.
    """

    homepage = "https://github.com/OmniPotentRPC/rgsaddle"
    git = "https://github.com/OmniPotentRPC/rgsaddle.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.8.0",
        sha256="8df0815197814e02d99f8c25c315dcf53020a7eea8b1de0507e9d62f3a634a2a",
        url=(
            "https://github.com/OmniPotentRPC/rgsaddle/archive/"
            "dc4de8fb2eea96232cf65a5be541297298587756.tar.gz"
        ),
    )

    depends_on("rust@1.88:", type="build")

    def setup_build_environment(self, env):
        env.set("CARGO_HOME", join_path(self.stage.path, "cargo-home"))
        env.set("CARGO_BUILD_JOBS", str(make_jobs))
        ca = "/etc/ssl/certs/ca-certificates.crt"
        if os.path.isfile(ca):
            env.set("CARGO_HTTP_CAINFO", ca)

    def install(self, spec, prefix):
        cargo = which("cargo")
        cargo("build", "--release", "--locked", "--features", "capi")
        mkdirp(prefix.lib)
        shared = None
        for name in ("librgsaddle.so", "librgsaddle.dylib"):
            path = join_path("target", "release", name)
            if os.path.exists(path):
                shared = path
                break
        if shared is None:
            raise InstallError("cargo did not produce librgsaddle")
        install(shared, prefix.lib)
        install_tree("include", prefix.include)
