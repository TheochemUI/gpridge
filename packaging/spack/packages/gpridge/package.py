# Copyright Spack Project Developers. See COPYRIGHT file for details.
#
# SPDX-License-Identifier: (Apache-2.0 OR MIT)

import os
import shutil

from spack_repo.builtin.build_systems.cuda import CudaPackage
from spack_repo.builtin.build_systems.meson import MesonPackage
from spack_repo.builtin.build_systems.rocm import ROCmPackage

from spack.package import (
    Executable,
    InstallError,
    SkipTest,
    cache_extra_test_sources,
    check_outputs,
    conflicts,
    depends_on,
    extends,
    find_headers,
    find_libraries,
    install,
    join_path,
    maintainers,
    mkdirp,
    requires,
    run_after,
    run_before,
    variant,
    version,
    which,
)


class Gpridge(MesonPackage, CudaPackage, ROCmPackage):
    """Gaussian-process band and dimer searches on potential energy surfaces.

    GPRidge (Git repository gpridge, C++ library libgpridge, Fortran 2018
    module gpridge, Python package gpridge) accelerates minimum-energy path
    and first-order saddle searches with one shared archive of energy and
    gradient observations. The software paper for this line of work is
    arXiv:2611.20591 (https://arxiv.org/abs/2611.20591).

    Documentation: https://gpridge.rgoswami.me/
    Source: https://github.com/TheochemUI/gpridge
    """

    homepage = "https://gpridge.rgoswami.me/"
    url = "https://github.com/TheochemUI/gpridge/archive/refs/tags/v{version}.tar.gz"
    git = "https://github.com/TheochemUI/gpridge.git"

    maintainers("HaoZeke")

    license("MIT", checked_by="HaoZeke")

    test_requires_compiler = True

    version("develop", branch="develop")
    version(
        "1.3.0",
        sha256="7491df960f33d470305ff7181e3c9d5b89f32aedbd138f955ad108e65903f002",
    )
    version(
        "0.7.0",
        sha256="85a1297ca63599a768b3ecab7aff46471ef4c8ae26c4ef2ff99847e9b1b63c36",
    )

    variant(
        "mpi",
        default=False,
        description="Distributed build; selects ScaLAPACK unless linalg=slate",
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
        "fortran",
        default=True,
        description="Build and install the Fortran 2018 module over the C API",
    )
    variant(
        "rgmin",
        default=True,
        description="Required. Fit GP parameters and dimer steps with rgmin",
    )
    variant(
        "anneal",
        default=True,
        when="+rgmin",
        description="Anneal the hyperparameter box before the local GP fit",
    )
    variant("readcon", default=True, description="Read .con files with readcon-core")
    variant(
        "readcon_db",
        default=True,
        when="+readcon",
        description="Persist oracle frames in a readcon-db observation archive",
    )
    variant(
        "ira",
        default=True,
        when="+drivers",
        description="Build vendored IRA for gprn endpoint assignment",
    )
    variant("highway", default=False, description="Google Highway SIMD kernels")
    variant("openmp", default=False, description="OpenMP distance/covariance loops")
    variant(
        "stdpar",
        default=False,
        description="Bounded parallel-STL kernel blocks through TBB",
    )
    variant(
        "capnp",
        default=False,
        description="Enable Cap'n Proto configuration schemas and engine plugins",
    )
    variant(
        "uma",
        default=False,
        description="Enable rgpot UmaPot for AOTInductor .pt2 models",
    )
    variant(
        "metatomic",
        default=False,
        description="Enable rgpot MetatomicPot for TorchScript .pt models",
    )
    variant("xtb", default=False, description="Enable rgpot xTB/GFN potential support")
    variant(
        "mopac",
        default=False,
        description="Enable rgpot MOPACPot (runtime dlopen of libmopacc)",
    )
    variant(
        "nwchem",
        default=False,
        description="Enable rgpot NWChemPot (runtime dlopen of libnwchemc)",
    )
    variant(
        "skala",
        default=False,
        description="Enable rgpot SkalaPot via NWChem DFT",
    )
    variant(
        "lammps",
        default=False,
        description="Build the LAMMPS generic engine plugin",
    )
    variant("chemfiles", default=False, description="chemfiles molecular file I/O")
    variant(
        "ceres",
        default=False,
        description="Enable Ceres Solver hyperparameter optimization",
    )
    variant(
        "simd",
        default="default",
        values=("default", "x86-64-v3", "x86-64-v2", "native", "none"),
        multi=False,
        description="Instruction-set baseline passed as -Dsimd_baseline",
    )

    extends("python", when="+python")
    conflicts("~rgmin", msg="rgmin is a required dependency of gpridge")
    # meson.build rejects both of these at configure time.
    conflicts(
        "+chemfiles",
        msg="use_chemfiles=true was removed; readcon-core reads non-CON formats",
    )
    conflicts(
        "~readcon",
        msg="readcon-core is required; -Duse_readcon=false is a configure error",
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
    for _backend_name in ("eigen", "cholmod", "stdpar", "scalapack", "slate"):
        conflicts(
            "+cuda",
            when="linalg=" + _backend_name,
            msg="CUDA requires linalg=kokkos or cusolver",
        )
    for _backend_name in (
        "eigen",
        "cholmod",
        "cusolver",
        "stdpar",
        "scalapack",
        "slate",
    ):
        conflicts(
            "+rocm",
            when="linalg=" + _backend_name,
            msg="ROCm requires linalg=kokkos",
        )
    conflicts(
        "+openmp",
        when="+mpi",
        msg="Project-level OpenMP is incompatible with MPI backends",
    )
    conflicts(
        "+openmp",
        when="linalg=scalapack",
        msg="Project-level OpenMP is incompatible with ScaLAPACK",
    )
    conflicts(
        "+openmp",
        when="linalg=slate",
        msg="Project-level OpenMP is incompatible with SLATE",
    )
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
    conflicts(
        "default_library=static",
        when="+python",
        msg="Installed Python bindings require shared libraries",
    )
    conflicts(
        "blas=openblas",
        when="+uma",
        msg="Use blas=flexiblas or blas=netlib with +uma in Spack",
    )
    conflicts(
        "blas=openblas",
        when="+metatomic",
        msg="Use blas=flexiblas or blas=netlib with +metatomic in Spack",
    )

    requires("+capnp", when="+uma")
    requires("+capnp", when="+nwchem")
    requires("+capnp", when="+skala")
    requires("+capnp", when="+lammps")
    requires("+nwchem", when="+skala")

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("fortran", type="build")

    depends_on("cmake@3.22:", type=("build", "test"))
    depends_on("meson@1.8:", type="build")
    # Cargo 1.91 hands C build scripts a fifo jobserver. GNU make 4.3
    # rejects `--jobserver-auth=fifo:` and aborts those scripts.
    depends_on("gmake@4.4:", type=("build", "test"))
    depends_on("pkgconfig", type=("build", "test"))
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
    depends_on("kokkos~cuda~rocm", when="linalg=kokkos ~cuda ~rocm")
    depends_on("kokkos-kernels~cuda~cublas~rocblas", when="linalg=kokkos ~cuda ~rocm")
    depends_on("kokkos+cuda+wrapper", when="linalg=kokkos +cuda")
    depends_on("kokkos-kernels+cuda+cublas", when="linalg=kokkos +cuda")
    depends_on("kokkos+rocm~cuda", when="linalg=kokkos +rocm")
    depends_on("kokkos-kernels+rocblas~cuda", when="linalg=kokkos +rocm")
    depends_on("rocsolver", when="linalg=kokkos +rocm")
    for arch in CudaPackage.cuda_arch_values:
        depends_on(
            "kokkos cuda_arch=" + arch,
            when="linalg=kokkos +cuda cuda_arch=" + arch,
        )
    for arch in ROCmPackage.amdgpu_targets:
        depends_on(
            "kokkos amdgpu_target=" + arch,
            when="linalg=kokkos +rocm amdgpu_target=" + arch,
        )
    depends_on("tbb", when="linalg=stdpar")
    depends_on("tbb", when="+stdpar")

    depends_on("highway@1.2:", when="+highway")
    # rgdesc builds rgconf with feature capnp-wire, so its build script runs
    # capnp even when gpridge use_capnp is off.
    depends_on("capnproto@1.3:1", type="build")
    depends_on("capnproto@1.3:1", when="+capnp")
    depends_on("xtb@6.6:", when="+xtb")
    depends_on("chemfiles@0.10:", when="+chemfiles")
    depends_on("ceres-solver", when="+ceres")

    depends_on("py-torch@2.3:", when="+metatomic")
    depends_on("py-torch@2.3:", when="+uma")
    depends_on("py-metatensor-torch@0.8:", when="+metatomic")
    depends_on("py-metatensor-torch@0.8:", when="+uma")
    depends_on("py-metatomic-torch@0.1:", when="+metatomic")
    depends_on("py-metatomic-torch@0.1:", when="+uma")
    depends_on("patchelf", when="+uma", type="build")
    depends_on("patchelf", when="+metatomic", type="build")
    depends_on("binutils", when="+uma", type="build")
    depends_on("binutils", when="+metatomic", type="build")

    # minimage and linkcell invoke cargo unconditionally, and rgsafemath and
    # rgsaddle require rust-version 1.89+.
    depends_on("rust@1.89:", type="build")
    depends_on("cbindgen@0.29:", when="+anneal", type="build")
    # readcon-db and anneal each link zstd. The development package is
    # required: the runtime libzstd.so.1 does not satisfy the link.
    depends_on("zstd", when="+readcon_db")
    depends_on("zstd", when="+anneal")
    depends_on("llvm+clang", type="build")

    # linkcell, minimage, rgmin, anneal, rgpot, readcon-core, readcon-db and
    # rgsaddle are pinned Meson wraps. rgsaddle is required and linked.
    # rgpot and readcon-core are
    # unconditional subproject() calls, and several wraps carry local patches.
    # Companion recipes live next to this file. This package builds the pins
    # (wrap_mode=default overrides MesonPackage's nodownload) instead of
    # depends_on(), so the patched revisions are the ones that get linked.

    @property
    def libs(self):
        shared = self.spec.satisfies("default_library=shared")
        return find_libraries(
            "libgpridge*",
            self.prefix,
            shared=shared,
            recursive=True,
        )

    @property
    def headers(self):
        return find_headers("gpr/capi/gpridge_c", self.prefix.include, recursive=True)

    def setup_build_environment(self, env):
        env.set("CARGO_HOME", join_path(self.stage.path, "cargo-home"))
        env.set("CARGO_NET_GIT_FETCH_WITH_CLI", "true")
        env.set("CARGO_BUILD_JOBS", str(make_jobs))  # noqa: F821
        # Nested C builds (zlib-ng inside the readcon wraps, IRA) go through
        # cmake. Ninja is already on PATH and does not parse MAKEFLAGS.
        env.set("CMAKE_GENERATOR", "Ninja")
        env.set("CARGO_MAKEFLAGS", "-j{0}".format(make_jobs))  # noqa: F821
        if self.spec.satisfies("linalg=kokkos+rocm"):
            env.set("CXX", self.spec["hip"].hipcc)
        self._prefer_openblas_names(env)
        env.append_flags("LDFLAGS", "-Wl,-rpath,{0}".format(self.prefix.lib))
        ca = "/etc/ssl/certs/ca-certificates.crt"
        if os.path.isfile(ca):
            env.set("CARGO_HTTP_CAINFO", ca)
        libclang = self._libclang_dir()
        if libclang is None:
            raise InstallError(
                "rgmin bindgen needs libclang. Set LIBCLANG_PATH to the "
                "directory that contains libclang.so."
            )
        env.set("LIBCLANG_PATH", libclang)
        if self.spec.satisfies("+uma") or self.spec.satisfies("+metatomic"):
            torch_root = join_path(
                self.spec["py-torch"].prefix,
                self.spec["python"].package.platlib,
                "torch",
            )
            if os.path.isdir(torch_root):
                env.set("RGPOT_TORCH_ROOT", torch_root)

    def setup_run_environment(self, env):
        if self.spec.satisfies("+python"):
            py_pkg = self.spec["python"].package
            for rel in {py_pkg.platlib, py_pkg.purelib}:
                site_dir = join_path(self.prefix, rel)
                if os.path.isdir(site_dir):
                    env.prepend_path("PYTHONPATH", site_dir)
            py_ver = str(self.spec["python"].version.up_to(2))
            std_site = join_path(self.prefix.lib, "python" + py_ver, "site-packages")
            if os.path.isdir(std_site):
                env.prepend_path("PYTHONPATH", std_site)
            env.set(
                "GPR_ENGINE_LIBRARY",
                join_path(
                    self.prefix.lib,
                    "libgpr_engine." + dso_suffix,  # noqa: F821
                ),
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
        ob_blas = spec.satisfies("blas=openblas")
        use_openblas = ob_blas or spec.satisfies("linalg=stdpar")
        use_stdpar = spec.satisfies("+stdpar") or spec.satisfies("linalg=stdpar")

        def _tf(name):
            return "true" if spec.satisfies(name) else "false"

        def _ed(name):
            return "enabled" if spec.satisfies(name) else "disabled"

        args = [
            # MesonPackage passes wrap_mode=nodownload. gpridge fetches the
            # pinned wraps (and their patches) during configure.
            "-Dwrap_mode=default",
            "-Ddo_install=true",
            "-Dwith_tests=false",
            "-Dwith_fuzzers=false",
            "-Duse_mkl=false",
            "-Duse_highs=false",
            "-Duse_cutlass=false",
            "-Dscheme2_cuda=false",
            "-Duse_cp2k=disabled",
            "-Duse_featomic=disabled",
            "-Duse_stdpar_gpu=disabled",
            "-Dlinalg_backend={0}".format(backend),
            "-Duse_mpi={0}".format("true" if use_mpi else "false"),
            "-Duse_openblas={0}".format("true" if use_openblas else "false"),
            "-Duse_hdf5={0}".format(_tf("+hdf5")),
            "-Duse_capnp={0}".format(_tf("+capnp")),
            "-Duse_ceres={0}".format(_tf("+ceres")),
            # use_chemfiles=true and use_readcon=false are configure errors.
            "-Duse_chemfiles=false",
            "-Duse_readcon=true",
            "-Duse_openmp={0}".format(_tf("+openmp")),
            "-Duse_stdpar={0}".format("enabled" if use_stdpar else "disabled"),
            "-Duse_highway={0}".format(_ed("+highway")),
            "-Duse_rgmin=enabled",
            "-Duse_rgsafemath=enabled",
            "-Dwith_python={0}".format(_tf("+python")),
            "-Duse_rgpot_xtb={0}".format(_tf("+xtb")),
            "-Duse_rgpot_metatomic={0}".format(_tf("+metatomic")),
            "-Duse_rgpot_uma={0}".format(_tf("+uma")),
            "-Duse_rgpot_mopac={0}".format(_tf("+mopac")),
            "-Duse_rgpot_nwchem={0}".format(_tf("+nwchem")),
            "-Duse_rgpot_skala={0}".format(_tf("+skala")),
            "-Duse_lammps={0}".format(
                "auto" if spec.satisfies("+lammps") else "disabled",
            ),
        ]
        if spec.satisfies("linalg=kokkos+cuda"):
            native_file = join_path(self.stage.path, "kokkos-cuda.ini")
            nvcc = join_path(spec["cuda"].prefix.bin, "nvcc")
            quoted = []
            for arg in (nvcc, "-ccbin", spack_cxx):  # noqa: F821
                esc = str(arg).replace("\\", "\\\\").replace("'", "\\'")
                quoted.append("'" + esc + "'")
            with open(native_file, "w", encoding="utf-8") as handle:
                handle.write("[binaries]\ncuda = [" + ", ".join(quoted) + "]\n")
            args.append("--native-file=" + native_file)
        simd = str(spec.variants["simd"].value)
        if simd != "default":
            args.append("-Dsimd_baseline={0}".format("" if simd == "none" else simd))
        if spec.satisfies("+python"):
            py_pkg = spec["python"].package
            plat = join_path(self.prefix, py_pkg.platlib)
            pure = join_path(self.prefix, py_pkg.purelib)
            args.extend(
                [
                    "-Dpython.platlibdir={0}".format(plat),
                    "-Dpython.purelibdir={0}".format(pure),
                ]
            )
        if spec.satisfies("+readcon_db"):
            args.append("-Duse_readcon_db=enabled")
        else:
            args.append("-Duse_readcon_db=disabled")
        if spec.satisfies("+drivers"):
            args.append("-Dwith_drivers=enabled")
            args.append("-Dwith_ira={0}".format(_tf("+ira")))
        else:
            args.append("-Dwith_drivers=disabled")
            args.append("-Dwith_ira=false")
        if spec.satisfies("+anneal"):
            args.append("-Duse_anneal=enabled")
        else:
            args.append("-Duse_anneal=disabled")
        return args

    @run_after("install")
    def install_fortran_module(self):
        """Compile and install the Fortran 2018 module and wrapper archive."""
        if self.spec.satisfies("~fortran"):
            return
        fsrc = join_path(self.stage.source_path, "fortran", "gpridge.f90")
        if not os.path.isfile(fsrc):
            return
        fc = which(spack_fc, required=True)  # noqa: F821
        ar = which("ar", required=True)
        ranlib = which("ranlib", required=True)
        fdir = join_path(self.build_directory, "spack-fortran")
        mkdirp(fdir)
        obj = join_path(fdir, "gpridge.o")
        archive = join_path(self.prefix.lib, "libgpridge_fortran.a")
        fflags = [self.compiler.fc_pic_flag, "-O2"]
        if self.spec.satisfies("%fortran=gcc"):
            fflags.append("-std=f2018")
        fc(*(fflags + ["-c", fsrc, "-J", fdir, "-o", obj]))
        ar("rcs", archive, obj)
        ranlib(archive)
        mkdirp(self.prefix.include)
        install(join_path(fdir, "gpridge.mod"), self.prefix.include)
        fshare = join_path(self.prefix.share, "gpridge", "fortran")
        mkdirp(fshare)
        install(fsrc, fshare)

    @run_after("install")
    def install_rgpot_plugins(self):
        """Install UMA/metatomic engine plugins built inside the rgpot subproject."""
        if self.spec.satisfies("~uma") and self.spec.satisfies("~metatomic"):
            return
        rgpot_dir = join_path(self.build_directory, "subprojects", "rgpot", "CppCore")
        for subdir, libname in (
            ("UmaPot", "libuma_engine." + dso_suffix),  # noqa: F821
            ("MetatomicPot", "libmetatomic_engine." + dso_suffix),  # noqa: F821
        ):
            src = join_path(rgpot_dir, "rgpot", subdir, libname)
            if os.path.isfile(src):
                install(src, self.prefix.lib)

    @run_after("install")
    def cache_test_sources(self):
        """Save examples, Fortran bindings, and ABI consumers for tests."""
        cache_extra_test_sources(
            self,
            [
                "examples",
                "fortran",
                "packaging/conda/smoke.c",
                "packaging/native/cmake",
            ],
        )

    def _pkg_config_env(self):
        pc_dir = join_path(self.prefix.lib, "pkgconfig")
        pkg_path = "{0}:{1}".format(pc_dir, os.environ.get("PKG_CONFIG_PATH", ""))
        ld_cur = os.environ.get("LD_LIBRARY_PATH", "")
        ld_path = "{0}:{1}".format(self.prefix.lib, ld_cur)
        return {
            "PKG_CONFIG_PATH": pkg_path,
            "LD_LIBRARY_PATH": ld_path,
            # Required here. A Spack HDF5 module and the headers a
            # dependency was built against can disagree, and
            # H5check_version then aborts the smoke test.
            "HDF5_DISABLE_VERSION_CHECK": "1",
        }

    def test_capi_smoke(self):
        """Compile and run the C API ABI smoke test via pkg-config."""
        cache_dir = self.test_suite.current_test_cache_dir
        smoke_c = join_path(cache_dir, "packaging", "conda", "smoke.c")
        if not os.path.isfile(smoke_c):
            raise SkipTest("smoke.c not present in cached test sources")
        pkg_config = which("pkg-config", required=True)
        env = self._pkg_config_env()
        cflags = pkg_config("--cflags", "gpridge", output=str, extra_env=env).split()
        libs = pkg_config("--libs", "gpridge", output=str, extra_env=env).split()
        cc_bin = os.environ.get("CC") or self.compiler.cc
        cc = which(cc_bin, required=True)
        rpath = "-Wl,-rpath," + self.prefix.lib
        cc(*(cflags + [smoke_c, "-lm", rpath] + libs + ["-o", "smoke"]))
        out = Executable("./smoke")(output=str, error=str, extra_env=env)
        check_outputs(["gpridge "], out)

    def test_capi_consumer(self):
        """Compile and run the C99 Muller-Brown NEB example via pkg-config."""
        cache_dir = self.test_suite.current_test_cache_dir
        src = join_path(cache_dir, "examples", "capi_neb_muller_brown.c")
        if not os.path.isfile(src):
            raise SkipTest("capi_neb_muller_brown.c not present in cached test sources")
        pkg_config = which("pkg-config", required=True)
        env = self._pkg_config_env()
        cflags = pkg_config("--cflags", "gpridge", output=str, extra_env=env).split()
        libs = pkg_config("--libs", "gpridge", output=str, extra_env=env).split()
        cxx_bin = os.environ.get("CXX") or self.compiler.cxx
        cxx = which(cxx_bin, required=True)
        rpath = "-Wl,-rpath," + self.prefix.lib
        c99_flags = ["-x", "c", "-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
        cxx(*(c99_flags + cflags + [src] + libs + ["-lm", rpath, "-o", "capi_mb"]))
        out = Executable("./capi_mb")(output=str, error=str, extra_env=env)
        check_outputs(["gpridge ", "converged 1 "], out)

    def test_cmake_consumer(self):
        """Configure, build, and run the CMake install-consumer ABI check."""
        cache_dir = self.test_suite.current_test_cache_dir
        cmake_src = join_path(cache_dir, "packaging", "native", "cmake")
        if not os.path.isdir(cmake_src):
            raise SkipTest("packaging/native/cmake not present in cached test sources")
        cmake_dir = join_path(self.prefix.lib, "cmake", "gpridge")
        cmake = which("cmake", required=True)
        build_dir = "cmake-consumer-build"
        if os.path.exists(build_dir):
            shutil.rmtree(build_dir)
        cc_bin = os.environ.get("CC") or self.compiler.cc
        cmake(
            "-S",
            cmake_src,
            "-B",
            build_dir,
            "-Dgpridge_DIR={0}".format(cmake_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_C_COMPILER={0}".format(cc_bin),
        )
        cmake("--build", build_dir)
        out = Executable(join_path(build_dir, "gpridge_abi_check"))(
            output=str, error=str, extra_env=self._pkg_config_env()
        )
        check_outputs(["gpridge ", "C ABI "], out)

    def test_fortran_consumer(self):
        """Compile and run the Fortran NEB example against the installed module."""
        if self.spec.satisfies("~fortran"):
            raise SkipTest("Package must be installed with +fortran")
        cache_dir = self.test_suite.current_test_cache_dir
        src = join_path(cache_dir, "examples", "fortran_neb_muller_brown.f90")
        if not os.path.isfile(src):
            raise SkipTest("fortran_neb_muller_brown.f90 not in cached test sources")
        pkg_config = which("pkg-config", required=True)
        env = self._pkg_config_env()
        libs = pkg_config("--libs", "gpridge", output=str, extra_env=env).split()
        fc_bin = os.environ.get("FC") or self.compiler.fc
        fc = which(fc_bin, required=True)
        archive = join_path(self.prefix.lib, "libgpridge_fortran.a")
        rpath = "-Wl,-rpath," + self.prefix.lib
        fc_args = ["-I", self.prefix.include, src, archive] + libs
        fc_args += ["-lstdc++", rpath, "-o", "f_mb"]
        fc(*fc_args)
        out = Executable("./f_mb")(output=str, error=str, extra_env=env)
        check_outputs(["gpridge ", "converged T"], out)

    def test_python_smoke(self):
        """Import gpridge and run the Muller-Brown GP-dimer smoke test."""
        if self.spec.satisfies("~python"):
            raise SkipTest("Package must be installed with +python")
        py = self.spec["python"].command
        ld_cur = os.environ.get("LD_LIBRARY_PATH", "")
        ld_path = "{0}:{1}".format(self.prefix.lib, ld_cur)
        engine_lib = join_path(
            self.prefix.lib,
            "libgpr_engine." + dso_suffix,  # noqa: F821
        )
        py_pkg = self.spec["python"].package
        rels = {py_pkg.platlib, py_pkg.purelib}
        py_paths = [join_path(self.prefix, rel) for rel in rels]
        if os.environ.get("PYTHONPATH"):
            py_paths.append(os.environ["PYTHONPATH"])
        env = {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "LD_LIBRARY_PATH": ld_path,
            "PYTHONPATH": ":".join(p for p in py_paths if p),
            "GPR_ENGINE_LIBRARY": engine_lib,
        }
        abi_out = py(
            "-c",
            "import gpridge; gpridge.check_abi(); print(gpridge.__version__)",
            output=str,
            error=str,
            extra_env=env,
        )
        assert abi_out.strip(), "expected non-empty gpridge version"
        smoke_out = py(
            "-m",
            "gpridge.wheel_smoke",
            output=str,
            error=str,
            extra_env=env,
        )
        check_outputs(["Muller-Brown GP-dimer calls=", "energy="], smoke_out)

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
                # Required here. See _pkg_config_env: the module and the
                # headers can disagree, and H5check_version aborts.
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
            row = "{0:.6f} {1:.6f} {2:.6f} 0 {3}".format(
                15.0 + x,
                15.0 + y,
                15.0 + z,
                index,
            )
            lines.append(row)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
