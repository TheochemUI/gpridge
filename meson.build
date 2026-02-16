project(
    'gpr_optim',
    'cpp',
    version: '0.1.0',
    default_options: ['warning_level=3', 'cpp_std=c++17'],
)

cmake = import('cmake')

gpr_optim_deps = []
gpr_optim_args = []
gpr_optim_incdirs = [include_directories('.')]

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

gpr_optim_deps += eigen_dep

if get_option('use_openblas')
    openblas_dep = dependency('openblas', required: true)
    gpr_optim_deps += openblas_dep
    add_project_arguments(
        '-DEIGEN_USE_BLAS',
        '-DEIGEN_USE_LAPACKE',
        language: 'cpp',
    )
endif

linalg_backend = get_option('linalg_backend')
if linalg_backend == 'cusolver'
    gpr_optim_args += ['-DGPR_LINALG_CUSOLVER']
    cc = meson.get_compiler('cpp')
    gpr_optim_deps += cc.find_library('cusolver', required: true)
    gpr_optim_deps += cc.find_library('cublas', required: true)
    gpr_optim_deps += cc.find_library('cudart', required: true)
elif linalg_backend == 'kokkos'
    gpr_optim_args += ['-DGPR_LINALG_KOKKOS']
    gpr_optim_deps += dependency('Kokkos', method: 'cmake', required: true)
    gpr_optim_deps += dependency(
        'KokkosKernels',
        method: 'cmake',
        required: true,
    )
elif linalg_backend == 'stdpar'
    gpr_optim_args += ['-DGPR_LINALG_STDPAR']
    # stdpar backend requires CBLAS + LAPACKE (e.g. from OpenBLAS) and TBB
    # for std::execution::par_unseq (GCC libstdc++ parallel STL).
    if not get_option('use_openblas')
        cc = meson.get_compiler('cpp')
        gpr_optim_deps += cc.find_library('lapacke', required: true)
        gpr_optim_deps += cc.find_library('cblas', required: true)
    endif
    gpr_optim_deps += dependency('tbb', required: true)
endif

gpr_optim_sources = files(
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
    'gpr/prior/PriorLogNormal.cpp',
    'gpr/prior/PriorLogUnif.cpp',
    'gpr/prior/PriorSqrtt.cpp',
    'gpr/prior/PriorT.cpp',
    'gpr/prior/PriorUnif.cpp',
    'managers/io/FileManager.cpp',
)

if get_option('use_highs')
    gpr_optim_args += ['-DUSE_HIGHS=TRUE']
    highs_proj = subproject('highs')
    gpr_optim_deps += highs_proj.get_variable('highs_dep')
    gpr_optim_incdirs += highs_proj.get_variable('_incdirs')
endif

if get_option('use_ceres')
    gpr_optim_args += ['-DUSE_CERES=TRUE']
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
    gpr_optim_deps += ceres_dep
    gpr_optim_sources += files('gpr/ml/Ceres.cpp')
endif

if get_option('use_hdf5')
    gpr_optim_args += ['-DWITH_HDF5']
    gpr_optim_deps += dependency(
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
    gpr_optim_args += ['-DUSE_CHEMFILES=TRUE']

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
    gpr_optim_deps += rgpot_dep
    gpr_optim_args += ['-DUSE_RGPOT=TRUE']
endif

libgpr_optim = library(
    'gpr_optim',
    gpr_optim_sources,
    dependencies: gpr_optim_deps,
    cpp_args: gpr_optim_args,
    install: get_option('do_install'),
)

gpr_optim_dep = declare_dependency(
    link_with: libgpr_optim,
    include_directories: gpr_optim_incdirs,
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
        dependencies: [gpr_optim_deps, chemfiles_compile_dep, gpr_optim_dep],
        cpp_args: gpr_optim_args,
        install: get_option('do_install'),
    )
endif

if get_option('use_capnp')
    gpr_optim_args += ['-DUSE_CAPNP=TRUE']
    subdir('schema')
    capnp_fileloader = library(
        'capnp_fileloader',
        'managers/io/CapnProtoManager.cpp',
        dependencies: [gpr_optim_deps, capnp_rpc_dep, gpr_optim_dep],
        cpp_args: gpr_optim_args,
        link_with: param_capnp,
        install: get_option('do_install'),
    )
endif

if get_option('with_tests')
    subdir('tests')

    add_languages('fortran', required: true)
    fc = meson.get_compiler('fortran')

    if get_option('use_capnp')
        executable(
            'gprd',
            'main.cpp',
            dependencies: [
                test_deps,
                gpr_optim_deps,
                gpr_optim_dep,
                capnp_rpc_dep,
            ],
            link_with: capnp_fileloader,
            cpp_args: gpr_optim_args,
            install: true,
        )
    else
        executable(
            'gprd',
            'main.cpp',
            dependencies: [test_deps, gpr_optim_deps, gpr_optim_dep],
            cpp_args: gpr_optim_args,
            install: true,
        )
    endif

    # For the tests
    eam_exe = executable(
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
    # Symlink mEAMCUH2 into the source root so tests (workdir=source root) find
    # it via the hardcoded ./mEAMCUH2 path in EAMPotential.cpp.
    run_command(
        'ln',
        '-sf',
        meson.project_build_root() / 'mEAMCUH2',
        meson.project_source_root() / 'mEAMCUH2',
    )

endif  # if subproject

# Backward-compat aliases for eOn subproject consumption
libgprd_dep = gpr_optim_dep
gprd_deps = gpr_optim_deps

if get_option('do_install')
    install_headers(
        'backend/Macros.h',
        'backend/MatrixProperties.h',
        'backend/DistibutionFunctions.h',
        subdir: 'gproptim/backend',
    )
    install_headers(
        'data_types/Coord.h',
        'data_types/Field.h',
        'data_types/Vector3_reg.h',
        'data_types/EigenHelpers.h',
        subdir: 'gproptim/data_types',
    )
    install_headers(
        'structures/Structures.h',
        subdir: 'gproptim/structures',
    )
    install_headers(
        'gpr/AtomicDimer.h',
        'gpr/AtomicDimer.inl',
        'gpr/Enums.h',
        subdir: 'gproptim/gpr',
    )
    install_headers(
        'gpr/auxiliary/AdditionalFunctionality.h',
        'gpr/auxiliary/AdditionalFunctionality.inl',
        'gpr/auxiliary/Distance.h',
        'gpr/auxiliary/Gradient.h',
        'gpr/auxiliary/ProblemSetUp.h',
        'gpr/auxiliary/ProblemSetUp.inl',
        subdir: 'gproptim/gpr/auxiliary',
    )
    install_headers(
        'gpr/covariance_functions/ConstantCF.h',
        'gpr/covariance_functions/ConstantCF.inl',
        'gpr/covariance_functions/SexpatCF.h',
        'gpr/covariance_functions/SexpatCF.inl',
        subdir: 'gproptim/gpr/covariance_functions',
    )
    install_headers(
        'gpr/dimer/Dimer.h',
        subdir: 'gproptim/gpr/dimer',
    )
    install_headers(
        'gpr/linalg/Backend.h',
        'gpr/linalg/EigenBackend.h',
        'gpr/linalg/StdParBackend.h',
        'gpr/linalg/KokkosBackend.h',
        'gpr/linalg/CusolverBackend.h',
        subdir: 'gproptim/gpr/linalg',
    )
    install_headers(
        'gpr/ml/ADAM.h',
        'gpr/ml/ADAM.inl',
        'gpr/ml/Ceres.h',
        'gpr/ml/Ceres.inl',
        'gpr/ml/GaussianProcessRegression.h',
        'gpr/ml/GaussianProcessRegression.inl',
        'gpr/ml/ParamOpt.h',
        'gpr/ml/SCG.h',
        'gpr/ml/SCG.inl',
        subdir: 'gproptim/gpr/ml',
    )
    install_headers(
        'gpr/observation_models/LikGaussian.h',
        'gpr/observation_models/LikGaussian.inl',
        subdir: 'gproptim/gpr/observation_models',
    )
    install_headers(
        'gpr/optimization/LBFGS.h',
        subdir: 'gproptim/gpr/optimization',
    )
    install_headers(
        'gpr/potentials/EAMPotential.h',
        'gpr/potentials/PotentialWrapper.h',
        subdir: 'gproptim/gpr/potentials',
    )
    install_headers(
        'gpr/prior/PriorBase.h',
        'gpr/prior/PriorGaussian.h',
        'gpr/prior/PriorLogNormal.h',
        'gpr/prior/PriorLogUnif.h',
        'gpr/prior/PriorSqrtt.h',
        'gpr/prior/PriorT.h',
        'gpr/prior/PriorUnif.h',
        subdir: 'gproptim/gpr/prior',
    )
    install_headers(
        'managers/io/ErrorManager.h',
        'managers/io/FileManager.h',
        'managers/io/FileManager.inl',
        'managers/io/LogManager.h',
        subdir: 'gproptim/managers/io',
    )
endif
