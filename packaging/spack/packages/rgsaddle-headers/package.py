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
    e75745f73d75297dcf7ec96d1aacaac17ed294d2 (crate 0.6.0). The gpridge wrap
    pins the same revision. That checkout's meson project installs
    include/rgsaddle.h and provides the rgsaddle-headers dependency, and
    the wrap applies irc-controls.patch. gpridge cargo-builds the pin with
    ``--features capi`` and links the shared library. This recipe builds
    the same pin for a standalone prefix. gpridge does not depend on this
    package.
    """

    homepage = "https://github.com/OmniPotentRPC/rgsaddle"
    git = "https://github.com/OmniPotentRPC/rgsaddle.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.6.0",
        sha256="f84b8a508e6cd1d9db3298042f6f82a0bc24d3e031372127f2d503bfdadc2e5a",
        url=(
            "https://github.com/OmniPotentRPC/rgsaddle/archive/"
            "e75745f73d75297dcf7ec96d1aacaac17ed294d2.tar.gz"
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
