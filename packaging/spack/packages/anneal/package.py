# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import *


class Anneal(MesonPackage):
    """Simulated annealing over the gpridge hyperparameter box.

    This is the anneal revision pinned by the gpridge Meson wrap
    (HaoZeke/anneal 071a501b62988256b8960722010c15ae96886f08). The crate
    version is 0.12.0. The Meson project() version at that commit is
    0.5.0. gpridge builds the wrap (with_tests, with_examples and with_cpp
    off) and does not depend on this package.
    """

    homepage = "https://github.com/HaoZeke/anneal"
    git = "https://github.com/HaoZeke/anneal.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version("0.12.0", commit="071a501b62988256b8960722010c15ae96886f08")

    depends_on("c", type="build")
    depends_on("rust@1.88:", type="build")
    depends_on("meson@1.8:", type="build")
    # The Meson project asks for cbindgen >= 0.29.0. The Spack recipe's
    # newest version is 0.29.0, which satisfies that constraint.
    depends_on("cbindgen@0.29:", type="build")
    depends_on("python@3.9:", type="build")

    def meson_args(self):
        return [
            "-Dwrap_mode=default",
            "-Dwith_tests=false",
            "-Dwith_examples=false",
            "-Dwith_cpp=false",
        ]
