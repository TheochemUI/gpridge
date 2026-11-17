# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import *


class Rgpot(MesonPackage):
    """Potential-energy backends used by the gprd and gprn drivers.

    This is the rgpot revision pinned by the gpridge Meson wrap
    (OmniPotentRPC/rgpot eb3576308e9d31df8ebfc573c206ebe3da69805d, Meson
    project 3.7.0). The patches are the wrap's diff_files, in that order.
    gpridge calls subproject() unconditionally, so an installed rgpot is
    not used. This recipe records the pin.
    """

    homepage = "https://github.com/OmniPotentRPC/rgpot"
    git = "https://github.com/OmniPotentRPC/rgpot.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version("3.7.0", commit="eb3576308e9d31df8ebfc573c206ebe3da69805d")

    patch("uma-batched-caps.patch")
    patch("meson-eigen-fallback.patch")
    patch("in-tree-prefix-include.patch")
    patch("fortran-kinds-order.patch")
    patch("aoti-deterministic-export.patch")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("fortran", type="build")
    depends_on("cmake@3.22:", type="build")
    depends_on("python@3.9:", type="build")
    depends_on("eigen@3.4")

    def meson_args(self):
        return [
            "-Dwrap_mode=default",
            "-Dpure_lib=true",
            "-Dwith_eigen=true",
            "-Dwith_tests=false",
            "-Dwith_examples=false",
            "-Dwith_fast_nlist=disabled",
            "-Dwith_fortran_pots=disabled",
        ]
