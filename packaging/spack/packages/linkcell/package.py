# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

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

    version("0.4.0", commit="f930eca29981b5c59f41e29b453b548587dad17a")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("rust@1.70:", type="build")
    depends_on("python@3.9:", type="build")

    def meson_args(self):
        return [
            "-Dwrap_mode=default",
            "-Dwith_tests=false",
            "-Dwith_examples=false",
            "-Dwith_gpulite=disabled",
        ]
