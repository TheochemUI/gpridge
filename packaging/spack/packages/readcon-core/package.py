# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import *


class ReadconCore(MesonPackage):
    """Reader for the .con geometry format.

    This is the readcon-core revision pinned by the gpridge wrap-file
    (lode-org/readcon-core 524d878f93539f19e442490c934b53e2d96758db, crate
    0.23.2). The sha256 is the wrap's source_hash. The patches are the
    wrap's diff_files. gpridge calls subproject() when use_readcon is set
    and does not depend on this package.
    """

    homepage = "https://github.com/lode-org/readcon-core"
    url = (
        "https://github.com/lode-org/readcon-core/archive/"
        "524d878f93539f19e442490c934b53e2d96758db.tar.gz"
    )

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.23.2",
        sha256="feaeb33df49e58bea962f3639d0c3593adcec3156bd2a0b140d6327b849f8d3d",
    )

    patch("frame-energy.patch")
    patch("local-dynamic-staticlib.patch")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("rust@1.88:", type="build")
    depends_on("meson@1.8:", type="build")
    depends_on("python@3.9:", type="build")

    def meson_args(self):
        return [
            "-Dwrap_mode=default",
            "-Dwith_tests=false",
            "-Dwith_examples=false",
        ]
