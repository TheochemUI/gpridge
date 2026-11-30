# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import os

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import (
    depends_on,
    join_path,
    maintainers,
    make_jobs,
    version,
)


class Anneal(MesonPackage):
    """Simulated annealing over the gpridge hyperparameter box.

    This is the anneal revision pinned by the gpridge Meson wrap
    (HaoZeke/anneal ace7218b814953965e311371d32afe4011691aa9). The crate
    version and the Meson project() version at that commit are both
    0.12.0. gpridge builds the wrap (with_tests, with_examples and with_cpp
    off) and does not depend on this package.
    """

    homepage = "https://github.com/HaoZeke/anneal"
    git = "https://github.com/HaoZeke/anneal.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.12.0",
        sha256="e0709b4a6214cb25018633cf0cb00c102085ee63b0ddaa281744c66df9d643b7",
        url=(
            "https://github.com/HaoZeke/anneal/archive/"
            "ace7218b814953965e311371d32afe4011691aa9.tar.gz"
        ),
    )

    depends_on("c", type="build")
    depends_on("rust@1.88:", type="build")
    depends_on("meson@1.8:", type="build")
    depends_on("gmake@4.4:", type="build")
    depends_on("binutils", type="build")
    depends_on("cbindgen@0.29:", type="build")
    depends_on("python@3.9:", type="build")

    def setup_build_environment(self, env):
        env.set("CARGO_HOME", join_path(self.stage.path, "cargo-home"))
        env.set("CARGO_NET_GIT_FETCH_WITH_CLI", "true")
        env.set("CARGO_BUILD_JOBS", str(make_jobs))
        env.set("CMAKE_GENERATOR", "Ninja")
        ca = "/etc/ssl/certs/ca-certificates.crt"
        if os.path.isfile(ca):
            env.set("CARGO_HTTP_CAINFO", ca)

    def meson_args(self):
        return [
            "-Dwrap_mode=default",
            "-Dwith_tests=false",
            "-Dwith_examples=false",
            "-Dwith_cpp=false",
        ]
