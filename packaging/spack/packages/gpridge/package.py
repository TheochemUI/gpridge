# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import os
import shlex

from spack_repo.builtin.build_systems.cuda import CudaPackage
from spack_repo.builtin.build_systems.meson import MesonPackage
from spack_repo.builtin.build_systems.rocm import ROCmPackage

from spack.package import *


class Gpridge(MesonPackage, CudaPackage, ROCmPackage):
    """Gaussian-process band and dimer searches on potential energy surfaces.

    GPRidge (Git repository gpridge, C++ library libgpr_optim, Python import
    gpr_optim) accelerates minimum-energy path and first-order saddle searches
    with one shared archive of energy and gradient observations. The software
    paper for this line of work is arXiv:2611.20591
    (https://arxiv.org/abs/2611.20591).

    Documentation: https://theochemui.github.io/gpridge/
    Source: https://github.com/TheochemUI/gpridge

    The develop version follows the integration branch. A stable release
    version is registered with its verified source archive checksum.
    """

    homepage = "https://theochemui.github.io/gpridge/"
    git = "https://github.com/TheochemUI/gpridge.git"

    maintainers("HaoZeke")

    license("MIT", checked_by="HaoZeke")

    version("develop", branch="develop")

    variant(
        "mpi",
        default=False,
        description="Distributed build. Selects ScaLAPACK unless linalg=slate",
    )
    variant(
        "linalg",
        default="eigen",
        values=(
            "eigen",
            "cholmod",
            "cusolver",
            "kokkos",
            "stdpar",
            "scalapack",
            "slate",
        ),
        multi=False,
        description="Linear algebra backend (meson linalg_backend)",
    )
    variant(
        "blas",
        default="openblas",
        values=("openblas", "flexiblas", "netlib"),
        multi=False,
        description="BLAS/LAPACK provider for the blas and lapack virtuals",
    )
    variant(
        "hdf5",
        default=True,
        description="Log with HDF5 (H5Fis_accessible requires 1.12)",
    )
    variant(
        "drivers",
        default=True,
        description="Build and install the gprd and gprn drivers",
    )
    variant("python", default=False, description="Build the nanobind Python bindings")
    variant(
        "rgmin",
        default=True,
        description="Fit GP parameters and dimer steps with rgmin",
    )
    variant(
        "anneal",
        default=True,
        when="+rgmin",
        description="Anneal the hyperparameter box before the local GP fit",
    )
    variant("readcon", default=True, description="Read .con files with readcon-core")
    variant(
        "ira",
        default=True,
        when="+drivers",
        description="Build vendored IRA for gprn endpoint assignment",
    )
    variant(
        "highway", default=False, description="Google Highway SIMD distance kernels"
    )
    variant(
        "openmp", default=False, description="OpenMP in distance and covariance loops"
    )

    # use_mpi=true is rejected unless the backend is scalapack or slate.
    # `gpridge +mpi` keeps the default linalg=eigen variant and the build
    # selects ScaLAPACK. An explicit non-distributed backend cannot combine
    # with MPI. Distributed backends cannot be built without MPI.
    conflicts(
        "+mpi",
        when="linalg=cholmod",
        msg="MPI requires linalg=scalapack or linalg=slate",
    )
    conflicts(
        "+mpi",
        when="linalg=cusolver",
        msg="MPI requires linalg=scalapack or linalg=slate",
    )
    conflicts(
        "+mpi",
        when="linalg=kokkos",
        msg="MPI requires linalg=scalapack or linalg=slate",
    )
    conflicts(
        "+mpi",
        when="linalg=stdpar",
        msg="MPI requires linalg=scalapack or linalg=slate",
    )
    conflicts("~mpi", when="linalg=scalapack", msg="ScaLAPACK requires +mpi")
    conflicts("~mpi", when="linalg=slate", msg="SLATE requires +mpi")
    conflicts("+cuda", when="+rocm", msg="Select one GPU execution space")
    for backend in ("eigen", "cholmod", "stdpar", "scalapack", "slate"):
        conflicts(
            "+cuda", when="linalg=" + backend, msg="CUDA requires linalg=kokkos or cusolver"
        )
    for backend in ("eigen", "cholmod", "cusolver", "stdpar", "scalapack", "slate"):
        conflicts("+rocm", when="linalg=" + backend, msg="ROCm requires linalg=kokkos")
    conflicts(
        "linalg=stdpar",
        when="blas=flexiblas",
        msg="stdpar needs OpenBLAS CBLAS and LAPACKE",
    )
    conflicts(
        "linalg=stdpar",
        when="blas=netlib",
        msg="stdpar needs OpenBLAS CBLAS and LAPACKE",
    )

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("fortran", type="build")

    depends_on("cmake@3.22:", type="build")
    depends_on("meson@1.10:", type="build")
    # Cargo 1.91 hands C build scripts a fifo jobserver. GNU make 4.3
    # rejects `--jobserver-auth=fifo:` and aborts those scripts.
    depends_on("gmake@4.4:", type="build")
    depends_on("git", type="build")
    depends_on("python@3.9:", type="build")
    depends_on("python@3.11:", when="+python", type=("build", "link", "run"))
    depends_on("py-nanobind@2.10:", when="+python", type=("build", "link"))
    depends_on("py-numpy@2:", when="+python", type=("build", "run"))

    depends_on("eigen@3.4")
    depends_on("hdf5@1.12: ~mpi+shared", when="+hdf5")

    depends_on("blas")
    depends_on("lapack")
    requires("^[virtuals=blas,lapack] openblas", when="blas=openblas")
    requires("^[virtuals=blas,lapack] flexiblas", when="blas=flexiblas")
    requires("^[virtuals=blas,lapack] netlib-lapack ~external-blas", when="blas=netlib")

    depends_on("mpi", when="+mpi")
    depends_on("mpi", when="linalg=scalapack")
    depends_on("mpi", when="linalg=slate")
    depends_on("scalapack", when="+mpi")
    depends_on("scalapack", when="linalg=scalapack")
    depends_on("scalapack", when="linalg=slate")
    depends_on("slate", when="linalg=slate")
    depends_on("suite-sparse", when="linalg=cholmod")
    depends_on("kokkos@4.7: cxxstd=20", when="linalg=kokkos")
    depends_on("kokkos-kernels@4.7: layouts=left scalars=double", when="linalg=kokkos")
    depends_on("kokkos~cuda~rocm", when="linalg=kokkos~cuda~rocm")
    depends_on("kokkos-kernels~cuda~cublas~rocblas", when="linalg=kokkos~cuda~rocm")
    depends_on("kokkos+cuda+wrapper", when="linalg=kokkos+cuda")
    depends_on("kokkos-kernels+cuda+cublas", when="linalg=kokkos+cuda")
    depends_on("kokkos+rocm~cuda", when="linalg=kokkos+rocm")
    depends_on("kokkos-kernels+rocblas~cuda", when="linalg=kokkos+rocm")
    depends_on("rocsolver", when="linalg=kokkos+rocm")
    for arch in CudaPackage.cuda_arch_values:
        depends_on(
            "kokkos cuda_arch=" + arch,
            when="linalg=kokkos+cuda cuda_arch=" + arch,
        )
    for arch in ROCmPackage.amdgpu_targets:
        depends_on(
            "kokkos amdgpu_target=" + arch,
            when="linalg=kokkos+rocm amdgpu_target=" + arch,
        )
    depends_on("intel-tbb", when="linalg=stdpar")

    depends_on("highway", when="+highway")

    # rgmin and anneal are Rust 1.88 / edition 2024. cbindgen 0.29.4 is
    # installed in the build stage; the Spack cbindgen recipe stops at 0.29.0.
    depends_on("rust@1.88:", when="+rgmin", type="build")
    depends_on("rust@1.88:", when="+readcon", type="build")
    depends_on("llvm+clang", when="+rgmin", type="build")

    # linkcell, minimage, rgmin, anneal, rgpot, readcon-core, readcon-db and
    # rgsaddle-headers are pinned Meson wraps. rgpot and readcon-core are
    # unconditional subproject() calls, and several wraps carry local patches.
    # Companion recipes live next to this file. This package builds the pins
    # (wrap_mode=default overrides MesonPackage's nodownload) instead of
    # depends_on(), so the patched revisions are the ones that get linked.

    def setup_build_environment(self, env):
        env.set("CARGO_HOME", join_path(self.stage.path, "cargo-home"))
        env.set("CARGO_NET_GIT_FETCH_WITH_CLI", "true")
        env.set("CARGO_BUILD_JOBS", str(make_jobs))
        # Nested C builds (zlib-ng inside the readcon wraps, IRA) go through
        # cmake. Ninja is already on PATH and does not parse MAKEFLAGS.
        env.set("CMAKE_GENERATOR", "Ninja")
        env.set("CARGO_MAKEFLAGS", "-j{0}".format(make_jobs))
        if self.spec.satisfies("linalg=kokkos+cuda"):
            launcher = join_path(self.spec["kokkos"].prefix.bin, "kokkos_launch_compiler")
            wrapper = self.spec["kokkos"].package.kokkos_cxx
            env.set("NVCC_WRAPPER_DEFAULT_COMPILER", spack_cxx)
            env.set("CXX", shlex.join([launcher, wrapper, spack_cxx, spack_cxx]))
            env.set("HOST_CXX", spack_cxx)
            env.set("TARGET_CXX", spack_cxx)
        elif self.spec.satisfies("linalg=kokkos+rocm"):
            env.set("CXX", self.spec["hip"].hipcc)
        self._prefer_openblas_names(env)
        ca = "/etc/ssl/certs/ca-certificates.crt"
        if os.path.isfile(ca):
            env.set("CARGO_HTTP_CAINFO", ca)
        cbindgen_root = join_path(self.stage.path, "cbindgen-root")
        env.prepend_path("PATH", join_path(cbindgen_root, "bin"))
        if self.spec.satisfies("+rgmin"):
            libclang = self._libclang_dir()
            if libclang is None:
                raise InstallError(
                    "rgmin bindgen needs libclang. Set LIBCLANG_PATH to the "
                    "directory that contains libclang.so."
                )
            env.set("LIBCLANG_PATH", libclang)

    @run_before("meson")
    def write_kokkos_cuda_native_file(self):
        """Use the host compiler for CMake dependency discovery."""
        if not self.spec.satisfies("linalg=kokkos+cuda"):
            return
        path = join_path(self.stage.path, "kokkos-cuda-native.ini")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(
                "[cmake]\n"
                "CMAKE_CXX_COMPILER = {0!r}\n"
                "CMAKE_CXX_COMPILER_ARG1 = ''\n"
                "CMAKE_CXX_COMPILER_LAUNCHER = []\n".format(spack_cxx)
            )

    @run_before("meson")
    def publish_openblas_names(self):
        """Recreate the OpenBLAS pkg-config names just before configure."""
        self._prefer_openblas_names(None)

    def _prefer_openblas_names(self, env):
        """Publish OpenBLAS under the lapack, blas and lapacke names.

        The Spack OpenBLAS install is one shared library. IRA asks
        pkg-config for lapack, and the optional lapacke probe links
        ``-llapacke``. A distro lapack.pc that points at a pthread
        OpenBLAS then fails to link against this threads=none build.
        """
        if not self.spec.satisfies("^[virtuals=lapack] openblas"):
            return
        libdir = self.spec["openblas"].prefix.lib
        target = join_path(libdir, "libopenblas.so")
        # Aliases live in the stage, not in the OpenBLAS prefix. The
        # optional lapacke probe links -llapacke, and a distro liblapacke.so
        # would otherwise win.
        alias = join_path(self.stage.path, "lapack-lib")
        mkdirp(alias)
        if os.path.exists(target):
            for name in ("libblas.so", "liblapack.so", "liblapacke.so"):
                dest = join_path(alias, name)
                if not os.path.lexists(dest):
                    os.symlink(target, dest)
        pcdir = join_path(self.stage.path, "lapack-pc")
        mkdirp(pcdir)
        includedir = self.spec["openblas"].prefix.include
        version = str(self.spec["openblas"].version)
        libs = "-L{0} -lopenblas".format(libdir)
        for name, desc in (
            ("lapack", "LAPACK from OpenBLAS"),
            ("blas", "BLAS from OpenBLAS"),
            ("lapacke", "LAPACKE from OpenBLAS"),
        ):
            body = "\n".join(
                [
                    "libdir={0}".format(libdir),
                    "includedir={0}".format(includedir),
                    "Name: {0}".format(name),
                    "Description: {0}".format(desc),
                    "Version: {0}".format(version),
                    "Libs: {0}".format(libs),
                    "Cflags: -I${includedir}",
                    "",
                ]
            )
            with open(join_path(pcdir, name + ".pc"), "w", encoding="utf-8") as handle:
                handle.write(body)
        if env is not None:
            env.prepend_path("PKG_CONFIG_PATH", pcdir)
            env.prepend_path("LIBRARY_PATH", alias)
            env.append_flags("LDFLAGS", "-L{0} -Wl,-rpath,{1}".format(alias, libdir))

    def _libclang_dir(self):
        env_dir = os.environ.get("LIBCLANG_PATH")
        if env_dir and os.path.isdir(env_dir):
            return env_dir
        candidates = []
        if self.spec.satisfies("+rgmin"):
            candidates.extend(
                [str(self.spec["llvm"].prefix.lib), str(self.spec["llvm"].prefix.lib64)]
            )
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

    @run_before("meson")
    def ensure_cbindgen(self):
        """Install cbindgen 0.29.4 for the anneal wrap."""
        if not self.spec.satisfies("+anneal"):
            return
        root = join_path(self.stage.path, "cbindgen-root")
        cargo = which("cargo", required=True)
        cargo(
            "install",
            "--locked",
            "--version",
            "0.29.4",
            "--root",
            root,
            "--force",
            "cbindgen",
        )

    def _backend(self):
        backend = str(self.spec.variants["linalg"].value)
        # +mpi on the default eigen backend is the distributed ScaLAPACK build.
        if self.spec.satisfies("+mpi") and backend not in ("scalapack", "slate"):
            return "scalapack"
        return backend

    def meson_args(self):
        spec = self.spec
        backend = self._backend()
        use_mpi = backend in ("scalapack", "slate")
        use_openblas = spec.satisfies("blas=openblas") or spec.satisfies(
            "linalg=stdpar"
        )
        args = [
            # MesonPackage passes wrap_mode=nodownload. gpridge fetches the
            # pinned wraps (and their patches) during configure.
            "-Dwrap_mode=default",
            "-Ddo_install=true",
            "-Dwith_tests=false",
            "-Dwith_fuzzers=false",
            "-Duse_mkl=false",
            "-Duse_capnp=false",
            "-Duse_highs=false",
            "-Duse_ceres=false",
            "-Duse_chemfiles=false",
            "-Duse_cutlass=false",
            "-Dscheme2_cuda=false",
            "-Duse_rgpot_xtb=false",
            "-Duse_rgpot_metatomic=false",
            "-Duse_rgpot_uma=false",
            "-Duse_rgpot_mopac=false",
            "-Duse_rgpot_nwchem=false",
            "-Duse_rgpot_skala=false",
            "-Duse_lammps=disabled",
            "-Duse_cp2k=disabled",
            "-Duse_featomic=disabled",
            "-Duse_stdpar=disabled",
            "-Duse_stdpar_gpu=disabled",
            "-Dlinalg_backend={0}".format(backend),
            "-Duse_mpi={0}".format("true" if use_mpi else "false"),
            "-Duse_openblas={0}".format("true" if use_openblas else "false"),
            "-Duse_hdf5={0}".format("true" if spec.satisfies("+hdf5") else "false"),
            "-Duse_readcon={0}".format(
                "true" if spec.satisfies("+readcon") else "false"
            ),
            "-Duse_openmp={0}".format("true" if spec.satisfies("+openmp") else "false"),
            "-Duse_highway={0}".format(
                "enabled" if spec.satisfies("+highway") else "disabled"
            ),
            "-Duse_rgmin={0}".format(
                "enabled" if spec.satisfies("+rgmin") else "disabled"
            ),
            "-Dwith_python={0}".format(
                "true" if spec.satisfies("+python") else "false"
            ),
        ]
        if spec.satisfies("linalg=kokkos+cuda"):
            args.extend(
                ["--native-file", join_path(self.stage.path, "kokkos-cuda-native.ini")]
            )
        if spec.satisfies("~readcon"):
            args.append("-Duse_readcon_db=disabled")
        if spec.satisfies("+drivers"):
            args.append("-Dwith_drivers=enabled")
            args.append(
                "-Dwith_ira={0}".format("true" if spec.satisfies("+ira") else "false")
            )
        else:
            args.append("-Dwith_drivers=disabled")
            args.append("-Dwith_ira=false")
        if spec.satisfies("+anneal"):
            args.append("-Duse_anneal=enabled")
        else:
            args.append("-Duse_anneal=disabled")
        return args

    def test_driver_help(self):
        """gprd and gprn print their help text."""
        if self.spec.satisfies("~drivers"):
            raise SkipTest("Package must be installed with +drivers")
        for name in ("gprd", "gprn"):
            exe = which(join_path(self.prefix.bin, name), required=True)
            out = exe("--help", output=str, error=str)
            check_outputs(["--potential"], out)

    def test_lj_pentamer(self):
        """Run gprn on the built-in Lennard-Jones pentamer band."""
        if self.spec.satisfies("~drivers") or self.spec.satisfies("~readcon"):
            raise SkipTest("LJ pentamer needs +drivers +readcon")
        r_ax = 0.912939
        r_eq = 0.648996
        c = r_eq / 2.0
        s = r_eq * (3.0**0.5) / 2.0
        reactant = [
            (0.0, 0.0, r_ax),
            (0.0, 0.0, -r_ax),
            (r_eq, 0.0, 0.0),
            (-c, s, 0.0),
            (-c, -s, 0.0),
        ]
        product = [
            (-c, 0.0, s),
            (-c, 0.0, -s),
            (r_eq, 0.0, 0.0),
            (0.0, r_ax, 0.0),
            (0.0, -r_ax, 0.0),
        ]
        self._write_con("reactant.con", reactant)
        self._write_con("product.con", product)
        args = [
            "--reactant",
            "reactant.con",
            "--product",
            "product.con",
            "--potential",
            "lj",
            "--nimages",
            "7",
            "--gp-model-profile",
            "gprd_zbl",
            "--write-con",
            "band.con",
        ]
        if self.spec.satisfies("+hdf5"):
            args.extend(["--output", "neb.h5"])
        gprn = which(join_path(self.prefix.bin, "gprn"), required=True)
        out = gprn(
            *args,
            output=str,
            error=str,
            timeout=900,
            extra_env={
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "HDF5_DISABLE_VERSION_CHECK": "1",
            },
        )
        check_outputs(["Converged: yes", "Barrier energy"], out)

    def _write_con(self, path, atoms):
        lines = [
            "LJ5",
            "Berry pseudorotation endpoint",
            "30.0 30.0 30.0",
            "90.0 90.0 90.0",
            "0 0",
            "0 0 0",
            "1",
            str(len(atoms)),
            "20.180",
            "Ne",
            "Coordinates of Component 1",
        ]
        for index, (x, y, z) in enumerate(atoms):
            lines.append(
                "{0:.6f} {1:.6f} {2:.6f} 0 {3}".format(
                    15.0 + x, 15.0 + y, 15.0 + z, index
                )
            )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
