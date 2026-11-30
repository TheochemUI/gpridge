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
    78246fa3e9bdd1c392560674125189de790eaa1a
    (crate 0.2.0). The gpridge Meson wrap pins a different revision,
    af5ae544a5016a5fe14f5fb09fa8d3de8a81b6fb, with its own patch. gpridge
    builds that wrap during configure and does not depend on this package,
    because an installed copy would skip the wrap pin.
    """

    homepage = "https://github.com/lode-org/minimage"
    git = "https://github.com/lode-org/minimage.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.2.0",
        sha256="df80fb9b02d51dc8b7b60b6095ae6432aaa3dbdf7fc9ebfc1354fed30246a584",
        url=(
            "https://github.com/lode-org/minimage/archive/"
            "78246fa3e9bdd1c392560674125189de790eaa1a.tar.gz"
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
