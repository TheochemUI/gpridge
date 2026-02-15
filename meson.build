project(
    'gprd',
    'cpp',
    version: '0.1.0',
    default_options: ['warning_level=3', 'cpp_std=c++17'],
)

cmake = import('cmake')

gprd_deps = []
gprd_args = []
gprd_incdirs = [include_directories('.')]

# Handle Eigen dependencies gracefully
eigen = dependency(
    'Eigen3',
    method: 'cmake',
    modules: ['Eigen3::Eigen'],
    required: false,
)
if eigen.found()
    eigen_dep = eigen
else
    eigen_proj = subproject('eigen')
    eigen_dep = eigen_proj.get_variable('eigen_dep')
endif

gprd_deps += eigen_dep

if get_option('use_openblas')
    openblas_dep = dependency('openblas', required: true)
    gprd_deps += openblas_dep
    add_project_arguments(
        '-DEIGEN_USE_BLAS',
        '-DEIGEN_USE_LAPACKE',
        language: 'cpp',
    )
endif

linalg_backend = get_option('linalg_backend')
if linalg_backend == 'cusolver'
    gprd_args += ['-DGPR_LINALG_CUSOLVER']
    cc = meson.get_compiler('cpp')
    gprd_deps += cc.find_library('cusolver', required: true)
    gprd_deps += cc.find_library('cublas', required: true)
    gprd_deps += cc.find_library('cudart', required: true)
elif linalg_backend == 'kokkos'
    gprd_args += ['-DGPR_LINALG_KOKKOS']
    gprd_deps += dependency('Kokkos', method: 'cmake', required: true)
    gprd_deps += dependency('KokkosKernels', method: 'cmake', required: true)
elif linalg_backend == 'stdpar'
    gprd_args += ['-DGPR_LINALG_STDPAR']
    # stdpar backend requires CBLAS + LAPACKE (e.g. from OpenBLAS) and TBB
    # for std::execution::par_unseq (GCC libstdc++ parallel STL).
    if not get_option('use_openblas')
        cc = meson.get_compiler('cpp')
        gprd_deps += cc.find_library('lapacke', required: true)
        gprd_deps += cc.find_library('cblas', required: true)
    endif
    gprd_deps += dependency('tbb', required: true)
endif

gprd_sources = files(
    'backend/DistributionFunctions.cpp',
    'gpr/AtomicDimer.cpp',
    'gpr/AtomicDimerInit.cpp',
    'gpr/auxiliary/Distance.cpp',
    'gpr/auxiliary/Gradient.cpp',
    'gpr/auxiliary/ProblemSetUp.cpp',
    'gpr/covariance_functions/ConstantCF.cpp',
    'gpr/covariance_functions/SexpatCF.cpp',
    'gpr/dimer/Dimer.cpp',
    'gpr/ml/ADAM.cpp',
    'gpr/ml/GaussianProcessRegression.cpp',
    'gpr/ml/SCG.cpp',
    'gpr/observation_models/LikGaussian.cpp',
    'gpr/optimization/LBFGS.cpp',
    'gpr/potentials/EAMPotential.cpp',
    'gpr/prior/PriorGaussian.cpp',
    'gpr/prior/PriorLogUnif.cpp',
    'gpr/prior/PriorSqrtt.cpp',
    'gpr/prior/PriorT.cpp',
    'gpr/prior/PriorUnif.cpp',
    'managers/io/FileManager.cpp',
)

if get_option('use_highs')
    gprd_args += ['-DUSE_HIGHS=TRUE']
    highs_proj = subproject('highs')
    gprd_deps += highs_proj.get_variable('highs_dep')
    gprd_incdirs += highs_proj.get_variable('_incdirs')
endif

if get_option('use_ceres')
    gprd_args += ['-DUSE_CERES=TRUE']
    ceres_dep = dependency(
        'Ceres',
        required: false,
        not_found_message: 'falling back to subproject',
    )
    if not ceres_dep.found()
        ceres_opts = cmake.subproject_options()
        ceres_opts.add_cmake_defines(
            {
                'BUILD_BENCHMARKS': false,
                'BUILD_EXAMPLES': false,
                'BUILD_TESTING': false,
                'MINIGLOG': true,
                'USE_CUDA': false,
                'GFLAGS': false,
            },
        )
        ceres_opts.set_install(false)
        ceres = cmake.subproject('ceres-solver', options: ceres_opts)
        ceres_dep = ceres.dependency('ceres')
    endif
    gprd_deps += ceres_dep
    gprd_sources += files('gpr/ml/Ceres.cpp')
endif

if get_option('use_hdf5')
    gprd_args += ['-DWITH_HDF5']
    gprd_deps += dependency(
        'HighFive',
        method: 'cmake',
        modules: ['HighFive::HighFive'],
        required: true,
    )
endif


if get_option('use_mkl')
    message('Be warned, MKL has not been tested extensively!')
    mkldep = dependency('mkl-dynamic-ilp64-iomp', required: true)
    add_project_arguments('-DEIGEN_USE_MKL_ALL', language: 'cpp')
    add_project_link_arguments(
        '-lmkl_intel_lp64',
        '-lmkl_core',
        '-lmkl_sequential',
        language: 'cpp',
    )
endif

if get_option('use_chemfiles')
    gprd_args += ['-DUSE_CHEMFILES=TRUE']

    # Try finding system-installed chemfiles first
    chemfiles_dep = dependency('chemfiles', method: 'cmake', required: false)

    if not chemfiles_dep.found()
        # Fallback: build chemfiles from subproject source using cmake directly
        # (meson's cmake module can't handle per-file compile flags in molfile plugins)
        chemfiles_src = meson.project_source_root() / 'subprojects' / 'chemfiles'
        chemfiles_build = meson.project_build_root() / 'subprojects' / '_chemfiles_cmake_build'
        chemfiles_prefix = meson.project_build_root() / 'subprojects' / '_chemfiles_cmake_install'

        run_command(
            'cmake',
            '-S',
            chemfiles_src,
            '-B',
            chemfiles_build,
            '-DCMAKE_BUILD_TYPE=Release',
            '-DBUILD_SHARED_LIBS=OFF',
            '-DCHFL_BUILD_TESTS=OFF',
            '-DCHFL_BUILD_DOCUMENTATION=OFF',
            '-DCMAKE_INSTALL_PREFIX=' + chemfiles_prefix,
            '-DCMAKE_POSITION_INDEPENDENT_CODE=ON',
            check: true,
        )

        run_command(
            'cmake',
            '--build',
            chemfiles_build,
            '--parallel',
            check: true,
        )

        run_command('cmake', '--install', chemfiles_build, check: true)

        # Find the installed library and headers
        chemfiles_lib = meson.get_compiler('cpp').find_library(
            'chemfiles',
            dirs: [chemfiles_prefix / 'lib'],
        )
        chemfiles_dep = declare_dependency(
            dependencies: chemfiles_lib,
            compile_args: ['-isystem', chemfiles_prefix / 'include'],
        )
    endif
endif

if get_option('use_rgpot')
    rgpot_proj = subproject(
        'rgpot',
        default_options: [
            'pure_lib=true',
            'with_eigen=true',
            'with_tests=false',
            'with_examples=false',
        ],
    )
    rgpot_dep = rgpot_proj.get_variable('rgpot_dep')
    gprd_deps += rgpot_dep
    gprd_args += ['-DUSE_RGPOT=TRUE']
endif

libgprd = library(
    'gprdimer',
    gprd_sources,
    dependencies: gprd_deps,
    cpp_args: gprd_args,
    install: get_option('do_install'),
)

libgprd_dep = declare_dependency(
    link_with: libgprd,
    include_directories: gprd_incdirs,
)

if get_option('with_python')
    subdir('python')
endif

if get_option('use_chemfiles')
    # Use partial_dependency to get only compile args/includes from chemfiles,
    # avoiding cmake OBJECT library objects leaking into this static library.
    # The actual chemfiles link objects are provided by executables via chemfiles_dep.
    chemfiles_compile_dep = chemfiles_dep.partial_dependency(
        compile_args: true,
        includes: true,
    )
    chemfiles_io = library(
        'chemfiles_io',
        'managers/io/ChemfilesManager.cpp',
        dependencies: [gprd_deps, chemfiles_compile_dep, libgprd_dep],
        cpp_args: gprd_args,
        install: get_option('do_install'),
    )
endif

if get_option('use_capnp')
    gprd_args += ['-DUSE_CAPNP=TRUE']
    subdir('schema')
    capnp_fileloader = library(
        'capnp_fileloader',
        'managers/io/CapnProtoManager.cpp',
        dependencies: [gprd_deps, capnp_rpc_dep, libgprd_dep],
        cpp_args: gprd_args,
        link_with: param_capnp,
        install: get_option('do_install'),
    )
endif

if (not meson.is_subproject()) or get_option('with_tests')
    subdir('tests')

    add_languages('fortran', required: true)
    fc = meson.get_compiler('fortran')

    if get_option('use_capnp')
        executable(
            'gprd',
            'main.cpp',
            dependencies: [test_deps, gprd_deps, libgprd_dep, capnp_rpc_dep],
            link_with: capnp_fileloader,
            cpp_args: gprd_args,
            install: true,
        )
    else
        executable(
            'gprd',
            'main.cpp',
            dependencies: [test_deps, gprd_deps, libgprd_dep],
            cpp_args: gprd_args,
            install: true,
        )
    endif

    # For the tests
    executable(
        'mEAMCUH2',
        'gpr/eam_potential_fortran/main.f90',
        'gpr/eam_potential_fortran/eamroutines.f90',
    )
    # Needed to run the executable
    configure_file(input: 'pot.par', output: 'pot.par', copy: true)
    configure_file(input: 'tmp.con', output: 'tmp.con', copy: true)
    run_command(
        'bash',
        '-c',
        'cp -r $MESON_SOURCE_ROOT/input $MESON_BUILD_ROOT/input',
    )

endif  # if subproject
