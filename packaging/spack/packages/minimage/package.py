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


class Minimage(MesonPackage):
    """Minimum-image distances with a C ABI.

    This recipe builds lode-org/minimage
    e2f7742117aafef0488ddb1c60c3fb1f9aceaa6a
    (release 0.3.0). The gpridge Meson wrap pins a different revision,
    3c451b170e8e916a5986337cf81d0dd479a012bd, with its own patch. gpridge
    builds that wrap during configure and does not depend on this package,
    because an installed copy would skip the wrap pin.
    """

    homepage = "https://github.com/lode-org/minimage"
    git = "https://github.com/lode-org/minimage.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.3.0",
        sha256="4ee99749fb55294100c677a848baee37a5d2137589e41309481bd425d028223a",
        url=(
            "https://github.com/lode-org/minimage/archive/"
            "e2f7742117aafef0488ddb1c60c3fb1f9aceaa6a.tar.gz"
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
        ]
