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
    patch,
    version,
)


class ReadconDb(MesonPackage):
    """Observation archive used by gprn's default GP archive.

    This is the readcon-db revision pinned by the gpridge wrap-file
    (lode-org/readcon-db 8c09078ef55210d5272bb0ca812c3d2ad25be2c8, crate
    0.2.1). The sha256 is the wrap's source_hash. The patch is the wrap's
    diff_file. gpridge resolves the dependency with allow_fallback and does
    not depend on this package, so the patched wrap is the one that is built.
    """

    homepage = "https://github.com/lode-org/readcon-db"
    git = "https://github.com/lode-org/readcon-db.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.2.1",
        sha256="4985e7c77b00a8579632e5fb9673f08ed7cb7e6be311c727fafa6981f28cce0f",
        url=(
            "https://github.com/lode-org/readcon-db/archive/"
            "8c09078ef55210d5272bb0ca812c3d2ad25be2c8.tar.gz"
        ),
    )

    patch("local-dynamic-staticlib.patch")

    depends_on("c", type="build")
    depends_on("cmake@3.22:", type="build")
    depends_on("gmake@4.4:", type="build")
    depends_on("rust@1.88:", type="build")
    depends_on("meson@1.8:", type="build")
    depends_on("python@3.9:", type="build")

    def setup_build_environment(self, env):
        env.set("CARGO_HOME", join_path(self.stage.path, "cargo-home"))
        env.set("CARGO_BUILD_JOBS", str(make_jobs))
        env.set("CMAKE_GENERATOR", "Ninja")
        ca = "/etc/ssl/certs/ca-certificates.crt"
        if os.path.isfile(ca):
            env.set("CARGO_HTTP_CAINFO", ca)

    def meson_args(self):
        return ["-Dwrap_mode=default"]
