# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import os

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import (
    InstallError,
    depends_on,
    join_path,
    maintainers,
    make_jobs,
    variant,
    version,
    which,
)


class Rgmin(MesonPackage):
    """Local optimization used by the gpridge GP fit and dimer step.

    This is the rgmin revision pinned by the gpridge Meson wrap
    (OmniPotentRPC/rgmin 41ab9232e4dd7a78c60b914b9d49c2962bd00e16, crate
    0.10.0). gpridge builds that wrap during configure and does not depend
    on this package, because an installed copy would skip the wrap pin.
    """

    homepage = "https://github.com/OmniPotentRPC/rgmin"
    git = "https://github.com/OmniPotentRPC/rgmin.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "0.10.0",
        sha256="a677301e2a83cd7fc3d332256a0ed442896b1e597cd1ba799251c95295fa4f5c",
        url=(
            "https://github.com/OmniPotentRPC/rgmin/archive/"
            "41ab9232e4dd7a78c60b914b9d49c2962bd00e16.tar.gz"
        ),
    )

    variant(
        "highs",
        default=True,
        description="Build with HiGHS box and trust solver support",
    )

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("cmake@3.22:", type="build")
    depends_on("gmake@4.4:", type="build")
    depends_on("meson@1.3:", type="build")
    depends_on("rust@1.88:", type="build")
    depends_on("llvm+clang", when="+highs", type="build")
    depends_on("python@3.9:", type="build")

    def setup_build_environment(self, env):
        env.set("CARGO_HOME", join_path(self.stage.path, "cargo-home"))
        env.set("CARGO_BUILD_JOBS", str(make_jobs))
        env.set("CMAKE_GENERATOR", "Ninja")
        ca = "/etc/ssl/certs/ca-certificates.crt"
        if os.path.isfile(ca):
            env.set("CARGO_HTTP_CAINFO", ca)
        if self.spec.satisfies("+highs"):
            libclang = self._libclang_dir()
            if libclang is None:
                raise InstallError(
                    "rgmin bindgen needs libclang. Set LIBCLANG_PATH to the "
                    "directory that contains libclang.so."
                )
            env.set("LIBCLANG_PATH", libclang)

    def _libclang_dir(self):
        env_dir = os.environ.get("LIBCLANG_PATH")
        if env_dir and os.path.isdir(env_dir):
            return env_dir
        candidates = [
            str(self.spec["llvm"].prefix.lib),
            str(self.spec["llvm"].prefix.lib64),
        ]
        for tool in ("llvm-config", "llvm-config-18", "llvm-config-17"):
            exe = which(tool)
            if not exe:
                continue
            libdir = exe("--libdir", output=str, error=str).strip()
            if libdir:
                candidates.append(libdir)
        candidates.extend(
            [
                "/usr/lib/llvm-18/lib",
                "/usr/lib/llvm-17/lib",
                "/usr/lib/x86_64-linux-gnu",
                "/usr/lib64",
            ]
        )
        for cand in candidates:
            for name in ("libclang.so", "libclang.so.1"):
                if os.path.exists(join_path(cand, name)):
                    return cand
        return None

    def meson_args(self):
        features = "capi,highs" if self.spec.satisfies("+highs") else "capi"
        return [
            "-Dwrap_mode=default",
            "-Drgmin_features={0}".format(features),
        ]
