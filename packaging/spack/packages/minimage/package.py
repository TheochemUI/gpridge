# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import *


class Minimage(MesonPackage):
    """Minimum-image distances with a C ABI.

    This is the minimage revision pinned by the gpridge Meson wrap
    (lode-org/minimage 78246fa3e9bdd1c392560674125189de790eaa1a, crate 0.2.0).
    gpridge builds that wrap during configure and does not depend on this
    package, because an installed copy would skip the wrap pin.
    """

    homepage = "https://github.com/lode-org/minimage"
    git = "https://github.com/lode-org/minimage.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version("0.2.0", commit="78246fa3e9bdd1c392560674125189de790eaa1a")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("rust@1.70:", type="build")
    depends_on("python@3.9:", type="build")

    def meson_args(self):
        return [
            "-Dwrap_mode=default",
            "-Dwith_tests=false",
            "-Dwith_examples=false",
        ]
