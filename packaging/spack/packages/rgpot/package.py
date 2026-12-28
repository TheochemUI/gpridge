# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.meson import MesonPackage

from spack.package import (
    depends_on,
    join_path,
    maintainers,
    patch,
    variant,
    version,
)


class Rgpot(MesonPackage):
    """Potential-energy backends used by the gprd and gprn drivers.

    This recipe builds OmniPotentRPC/rgpot
    eafe6c7ad4f24bda096486625962ba43d73ab701 (Meson project 3.7.0) with five
    patches of its own. The gpridge Meson wrap pins a different revision,
    e8abb31c0b3a690fb63d345a684f9db2cc309fb1, and applies only
    engine-abi-header.patch and detail-exp-tab.patch. gpridge calls subproject()
    unconditionally, so an installed rgpot is not used.
    """

    homepage = "https://github.com/OmniPotentRPC/rgpot"
    git = "https://github.com/OmniPotentRPC/rgpot.git"

    maintainers("HaoZeke")
    license("MIT", checked_by="HaoZeke")

    version(
        "3.7.0",
        sha256="14aeb73cceb62eed5e9f68fe033a4756faf8d9c281e22fca81bd182ba144feb9",
        url=(
            "https://github.com/OmniPotentRPC/rgpot/archive/"
            "eafe6c7ad4f24bda096486625962ba43d73ab701.tar.gz"
        ),
    )

    patch("uma-batched-caps.patch")
    patch("meson-eigen-fallback.patch")
    patch("in-tree-prefix-include.patch")
    patch("fortran-kinds-order.patch")
    patch("aoti-deterministic-export.patch")

    variant("rpc", default=False, description="Build Cap'n Proto RPC schema and server")
    variant("xtb", default=False, description="Enable xTB/GFN potential backend")
    variant("metatomic", default=False, description="Enable metatomic/UMA backend")
    variant("mpi", default=False, description="Build calculator-group MPI library")
    variant("highway", default=False, description="Enable Google Highway SIMD kernels")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("fortran", type="build")
    depends_on("cmake@3.22:", type="build")
    depends_on("meson@1.8:", type="build")
    depends_on("python@3.9:", type="build")
    depends_on("eigen@3.4")
    depends_on("capnproto@1.3:1", when="+rpc")
    depends_on("xtb@6.6:", when="+xtb")
    depends_on("mpi", when="+mpi")
    depends_on("highway@1.2:", when="+highway")
    depends_on("py-torch@2.3:", when="+metatomic")
    depends_on("py-metatensor-torch@0.8:", when="+metatomic")
    depends_on("py-metatomic-torch@0.1:", when="+metatomic")

    def setup_build_environment(self, env):
        if self.spec.satisfies("+metatomic"):
            torch_root = join_path(
                self.spec["py-torch"].prefix,
                self.spec["python"].package.platlib,
                "torch",
            )
            env.set("RGPOT_TORCH_ROOT", torch_root)

    def meson_args(self):
        spec = self.spec
        m_on = "true" if spec.satisfies("+metatomic") else "false"
        mpi_on = "enabled" if spec.satisfies("+mpi") else "disabled"
        hwy_on = "enabled" if spec.satisfies("+highway") else "disabled"
        return [
            "-Dwrap_mode=default",
            "-Dpure_lib=true",
            "-Dwith_eigen=true",
            "-Dwith_tests=false",
            "-Dwith_examples=false",
            "-Dwith_fast_nlist=disabled",
            "-Dwith_fortran_pots=disabled",
            "-Dwith_rpc={0}".format("true" if spec.satisfies("+rpc") else "false"),
            "-Dwith_xtb={0}".format("true" if spec.satisfies("+xtb") else "false"),
            "-Dwith_metatomic={0}".format(m_on),
            "-Dwith_mpi={0}".format(mpi_on),
            "-Dwith_highway={0}".format(hwy_on),
        ]
