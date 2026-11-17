# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import *


class Rgmin(MesonPackage):
    """Local optimization used by the gpridge GP fit and dimer step.

    This is the rgmin revision pinned by the gpridge Meson wrap
    (OmniPotentRPC/rgmin 4ee5151f437380ae0f47ea18d289e9e9d0117157, crate
    0.6.0). The patch is the wrap's scale-cap comparison, which avoids an
    LLVM 21 crash in the per-atom displacement bound. gpridge builds that
    wrap during configure and does not depend on this package: a
    pkg-config hit would skip the patch and the pinned revision.
    """

    homepage = "https://github.com/OmniPotentRPC/rgmin"
    git = "https://github.com/OmniPotentRPC/rgmin.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version("0.6.0", commit="4ee5151f437380ae0f47ea18d289e9e9d0117157")

    patch("scale-cap-comparison.patch")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("rust@1.88:", type="build")
    depends_on("python@3.9:", type="build")

    def meson_args(self):
        return ["-Dwrap_mode=default"]
