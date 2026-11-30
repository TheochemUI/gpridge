# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import depends_on, maintainers, version


class Ira(MesonPackage):
    """Iterative Rotations and Assignments (IRA) and SOFI shape matching.

    This is the IRA revision pinned by the gpridge Meson wrap
    (HaoZeke/IterativeRotationsAssignments
    4bfee92d9cb3e5fced982549646cd2d2a04dac97, Meson project 2.2.0).
    """

    homepage = "https://github.com/mammasmias/IterativeRotationsAssignments"
    git = "https://github.com/HaoZeke/IterativeRotationsAssignments.git"

    maintainers("HaoZeke")
    license("Apache-2.0 OR GPL-3.0-or-later", checked_by="HaoZeke")

    version(
        "2.2.0",
        sha256="fd5e2391013967c875c2e098af8d4bb228bad15df931b381aca70568dff5e0ab",
        url=(
            "https://github.com/HaoZeke/IterativeRotationsAssignments/archive/"
            "4bfee92d9cb3e5fced982549646cd2d2a04dac97.tar.gz"
        ),
    )

    depends_on("c", type="build")
    depends_on("fortran", type="build")
    depends_on("meson@0.60:", type="build")
    depends_on("lapack")
