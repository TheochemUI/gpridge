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


class Linkcell(MesonPackage):
    """Cell lists and neighbour search with a C ABI.

    This recipe builds d-SEAMS/linkcell
    f345776edab1259a6cd6401da4ed1ca5d75ccb03
    (crate 0.4.3). The gpridge Meson wrap pins a different revision,
    36ae8eb7ec071bcbaa2f70990c9ebe418169a5a1, with its own patch. gpridge
    builds that wrap during configure and does not depend on this package,
    because an installed copy would skip the wrap pin.
    """

    homepage = "https://github.com/d-SEAMS/linkcell"
    git = "https://github.com/d-SEAMS/linkcell.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.4.3",
        sha256="a2d37327a6921c74edd7770b457ca63677304c9e05f6e4fbf9f22e9d181e46fe",
        url=(
            "https://github.com/d-SEAMS/linkcell/archive/"
            "f345776edab1259a6cd6401da4ed1ca5d75ccb03.tar.gz"
        ),
    )

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("meson@1.2:", type="build")
    depends_on("gmake@4.4:", type="build")
    depends_on("rust@1.80:", type="build")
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
