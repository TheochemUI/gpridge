# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import os

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import *


class Linkcell(MesonPackage):
    """Cell lists and neighbour search with a C ABI.

    This is the linkcell revision pinned by the gpridge Meson wrap
    (d-SEAMS/linkcell f930eca29981b5c59f41e29b453b548587dad17a, crate 0.4.0).
    gpridge builds that wrap during configure and does not depend on this
    package, because an installed copy would skip the wrap pin.
    """

    homepage = "https://github.com/d-SEAMS/linkcell"
    git = "https://github.com/d-SEAMS/linkcell.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.4.0",
        sha256="2b247ec3f0b0c0d1c1be4f15ad97b9203de0555e4199ca6d97c4fbb4bddeacb3",
        url=(
            "https://github.com/d-SEAMS/linkcell/archive/"
            "f930eca29981b5c59f41e29b453b548587dad17a.tar.gz"
        ),
    )

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("meson@1.2:", type="build")
    depends_on("gmake@4.4:", type="build")
    depends_on("rust@1.70:", type="build")
    depends_on("python@3.9:", type="build")

    def setup_build_environment(self, env):
        env.set("CARGO_HOME", join_path(self.stage.path, "cargo-home"))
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
            "-Dwith_gpulite=disabled",
        ]
