test_args = gpridge_args
test_deps = gpridge_deps

# Pins that record one Eigen rounding: an oracle count, a bit pattern, or
# a digest. With eigen_use_blas the same binary follows the linked BLAS,
# the count and the bits move, and the test prints one line and exits 77.
# Meson records that exit as a skip. The binary is still built. The
# default build, which is the reference, runs the test.
eigen_blas_rounding_pins = [
    'test_endpoint_connectivity',
    'test_capi_bq',
    'test_capi_lifecycle',
    'test_ocineb_curvature',
    'test_gpneb',
    'test_bayesian_quadrature_bounds',
    'test_free_energy_rate',
    'test_predict_product',
    'test_atomic_dimer',
    'test_linop_krylov',
    'test_team_kernel_threads',
    'test_rigid_null_deflation',
    'test_objective_backend',
    'test_scg',
    'test_gpr',
    'test_fortran_bayesian_quadrature',
    'test_capi_gp_neb',
    'test_fortran_gp_neb',
    'test_gp_neb_invariance',
    'test_fixed_order_coretype',
    'test_gprn_lennard_jones',
]
eigen_blas_pin_skip_args = [
    '-c',
    'print("eigen_use_blas moves this pin with BLAS rounding"); raise SystemExit(77)',
]

# Same include paths and architecture flags as the library, and none of its
# -D configuration macros. Eigen alignment follows -march; the public class
# layout must not follow GPR_LINALG_KOKKOS / USE_RGMIN / the other macros.
public_layout_args = [
    '-include',
    meson.current_source_dir() / 'gpr/public_layout_strip.h',
]
foreach _layout_arg : gpridge_args
    if _layout_arg.startswith('-march=') or _layout_arg.startswith('-m')
        public_layout_args += _layout_arg
    endif
endforeach
public_layout_consumer = executable(
    'test_public_layout_consumer',
    'gpr/PublicLayoutConsumerTest.cpp',
    include_directories: gpridge_incdirs,
    cpp_args: public_layout_args,
    link_with: libgpridge,
    dependencies: gpridge_deps,
    link_language: 'cpp',
)

# Set up test environment so transitive shared library deps (e.g. HDF5 from
# conda/pixi) are found at runtime. RUNPATH on the test executable does not
# propagate to libraries it loads, so we need LD_LIBRARY_PATH.
#
# Every test process starts with one BLAS and OpenMP thread, the policy
# gprn and gprd set for themselves in main. Without it OpenBLAS and OpenMP
# size their pools to every core of the machine in each MPI rank, and their
# workers spin while waiting: four ranks of four concurrent tests on 32
# cores ran test_dimer_recovery_np4 in about 100 s against 13 s alone, and
# in under 3 s either way with one thread. Tests that measure threading
# configure the count themselves.
test_thread_env = {
    'OPENBLAS_NUM_THREADS': '1',
    'OMP_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
}
test_env = environment(test_thread_env)
# The certificate envelope tests evaluate kernel spectra with mpmath.
# GPRIDGE_REQUIRE_MPMATH makes a missing module a failure of those tests.
# Without the variable they skip and the process exits 77.
# GPR_TEST_PYTHON and GPR_MPMATH_PYTHON are that module's interpreter.
mpmath_python = import('python').find_installation(
    'python3',
    modules: ['mpmath'],
    required: false,
)
if mpmath_python.found()
    test_env.set('GPR_TEST_PYTHON', mpmath_python.full_path())
    test_env.set('GPR_MPMATH_PYTHON', mpmath_python.full_path())
endif
test_env.set('GPRIDGE_REQUIRE_MPMATH', '1')
test_env.set('GPR_TEST_SOURCE_ROOT', meson.project_source_root())
rgmin_abi_floor_pytest_probe = run_command(
    find_program('python3'),
    '-c',
    'import pytest',
    check: false,
)
if rgmin_abi_floor_pytest_probe.returncode() == 0
    # CXX belongs to this test alone. Setting it on test_env would hand the
    # project's compiler command to every test that shares that object.
    rgmin_abi_floor_env = environment(test_thread_env)
    rgmin_abi_floor_env.set('CXX', ' '.join(cpp_compiler.cmd_array()))
    test(
        'test_rgmin_abi_floor',
        find_program('python3'),
        args: [
            '-m',
            'pytest',
            '--noconftest',
            meson.project_source_root() / 'python/tests/test_rgmin_abi_floor.py',
        ],
        workdir: meson.project_source_root(),
        env: rgmin_abi_floor_env,
        timeout: 60,
    )
    test(
        'test_meson_test_env_isolation',
        find_program('python3'),
        args: [
            meson.project_source_root() / 'tests' / 'mesonenv' / 'check_test_env_isolation.py',
            meson.project_build_root(),
        ],
        timeout: 60,
    )
endif
stable_basis_nd_env = environment(test_thread_env)
if mpmath_python.found()
    stable_basis_nd_env.set('GPR_TEST_PYTHON', mpmath_python.full_path())
    stable_basis_nd_env.set('GPR_MPMATH_PYTHON', mpmath_python.full_path())
endif
stable_basis_nd_env.set('GPRIDGE_REQUIRE_MPMATH', '1')
# Only the pentamer pins evaluate ASE's LennardJones. They are registered
# when this interpreter has numpy and ase, so every other test configures
# and runs without ASE.
ase_python = import('python').find_installation(
    'python3',
    modules: ['numpy', 'ase'],
    required: false,
)
if ase_python.found()
    test_env.set('GPR_ASE_PYTHON', ase_python.full_path())
else
    message('ASE not found: test_dimer_pentamer_calls is not registered')
endif
conda_prefix = run_command('printenv', 'CONDA_PREFIX', check: false).stdout().strip()
compiler_runtime = run_command(
    cpp_compiler,
    '-print-file-name=libstdc++.so.6',
    check: false,
)
compiler_runtime_dir = ''
if compiler_runtime.returncode() == 0 and fs.is_file(
    compiler_runtime.stdout().strip(),
)
    compiler_runtime_dir = fs.parent(compiler_runtime.stdout().strip())
endif
if conda_prefix != ''
    test_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
endif
if compiler_runtime_dir != ''
    test_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
    stable_basis_nd_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
endif
if conda_prefix != ''
    stable_basis_nd_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
endif
# Pixi publishes libraries only in $CONDA_PREFIX/lib. EasyBuild/EESSI and
# Spack use prefix/lib or prefix/lib64 (GCCcore is lib64) and do not set
# CONDA_PREFIX. Prepend those after the conda entry so a toolchain prefix
# is searched first when both are set (EESSI gap env). Do not prepend
# g++ -print-file-name here: on EESSI that directory is the compat prefix.
toolchain_libdirs = []
foreach _toolchain_var : [
    'EBROOTOPENMPI',
    'EBROOTOPENBLAS',
    'EBROOTFLEXIBLAS',
    'EBROOTSCALAPACK',
    'EBROOTHDF5',
    'EBROOTFFTW',
    'EBROOTCAPNPROTO',
    'EBROOTGOOGLETEST',
    'EBROOTGOOGLEBENCHMARK',
    'EBROOTLLVM',
    'EBROOTGCCCORE',
    'EBROOTGCC',
    'EBROOTFOSS',
    'SPACK_ENV_VIEW',
    'SPACK_VIEW',
]
    _toolchain_root = run_command(
        'printenv',
        _toolchain_var,
        check: false,
    ).stdout().strip()
    if _toolchain_root != ''
        foreach _toolchain_lib : ['lib', 'lib64']
            if fs.is_dir(_toolchain_root / _toolchain_lib)
                toolchain_libdirs += [_toolchain_root / _toolchain_lib]
            endif
        endforeach
    endif
endforeach
foreach _toolchain_libdir : toolchain_libdirs
    test_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
    stable_basis_nd_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
endforeach

# A -O0 build, such as the coverage job's, runs Eigen unoptimized: the tests
# dominated by its products and eigensolves take minutes there, not seconds.
unoptimized_build = get_option('optimization') in ['0', 'plain']
# Tests that bound the seconds of a header-only routine. Such a bound is a
# statement about optimized code, so every build optimizes these executables.
optimized_tests = unoptimized_build ? ['test_endpoint_connectivity'] : []

test(
    'test_public_layout_consumer',
    public_layout_consumer,
    suite: 'gp',
    env: test_env,
    timeout: 60,
)
pair_directional_test = executable(
    'test_pair_local_directional',
    'gpr/covariance_functions/PairLocalDirectionalTest.cpp',
    dependencies: gpridge_dep,
    include_directories: gpridge_incdirs,
    cpp_args: test_args,
)
test(
    'test_pair_local_directional',
    pair_directional_test,
    suite: 'gp',
    env: test_env,
    timeout: 120,
)
pair_directional_assembly_test = executable(
    'test_pair_local_directional_assembly',
    'gpr/covariance_functions/PairLocalDirectionalAssemblyTest.cpp',
    dependencies: gpridge_dep,
    include_directories: gpridge_incdirs,
    cpp_args: test_args,
)
test(
    'test_pair_local_directional_assembly',
    pair_directional_assembly_test,
    suite: 'gp',
    env: test_env,
    timeout: 120,
)
dense_directional_test = executable(
    'test_dense_directional_curvature',
    'gpr/covariance_functions/DenseDirectionalCurvatureTest.cpp',
    dependencies: gpridge_dep,
    include_directories: gpridge_incdirs,
    cpp_args: test_args,
)
test(
    'test_dense_directional_curvature',
    dense_directional_test,
    suite: 'gp',
    env: test_env,
    timeout: 3600,
)
# Manual probe. Not a meson test: one channel-block evaluation at D=762
# is the production cost this change removes.
directional_curvature_bench = executable(
    'bench_directional_curvature',
    '../bench/gp/bench_directional_curvature.cpp',
    dependencies: gpridge_dep,
    include_directories: gpridge_incdirs,
    cpp_args: test_args,
)

hyperparameter_iteration_limit_test = executable(
    'test_hyperparameter_iteration_limit',
    'gpr/ml/HyperparameterIterationLimitTest.cpp',
    dependencies: gpridge_dep,
    include_directories: gpridge_incdirs,
    cpp_args: test_args,
)
test(
    'test_hyperparameter_iteration_limit',
    hyperparameter_iteration_limit_test,
    suite: 'gp',
    env: test_env,
    timeout: 120,
)

active_posterior_iteration_limit_test = executable(
    'test_active_posterior_iteration_limit',
    'gpr/ml/ActivePosteriorIterationLimitTest.cpp',
    dependencies: gpridge_dep,
    include_directories: gpridge_incdirs,
    cpp_args: test_args,
)
test(
    'test_active_posterior_iteration_limit',
    active_posterior_iteration_limit_test,
    suite: 'gp',
    env: test_env,
    timeout: 120,
)

if host_machine.system() == 'linux'
    readcon_native = readcon_proj.get_variable('readcon_cargo')
    readcon_round_trip_test = executable(
        'test_readcon_repeated_round_trip',
        '../bench/quantum/ReadconRepeatedRoundTripTest.cpp',
        dependencies: [gpridge_dep, readcon_dep],
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
    )
    test(
        'test_readcon_repeated_round_trip',
        find_program('sh'),
        args: [
            files('../bench/quantum/run_readcon_round_trips.sh'),
            readcon_round_trip_test,
            readcon_native[0],
        ],
        depends: readcon_native,
        suite: 'quantum',
        env: test_env,
        timeout: 120,
    )
endif

quantum_standalone = [
    ['segments', 'GaussianSegmentsTest.cpp'],
    ['molecular_ring_rate', 'MolecularRingRateTest.cpp'],
    ['reflected_potential_path', 'ReflectedPotentialPathTest.cpp'],
    ['reflected_path_assessment', 'ReflectedPotentialPathAssessmentTest.cpp'],
    ['surrogate_path_trust', 'SurrogatePathTrustTest.cpp'],
    ['periodic_hessian_residual', 'PeriodicHessianResidualTest.cpp'],
    ['native_gp_path', 'NativeGPPathTest.cpp'],
    ['native_gp_taylor_surrogate', 'NativeGPTaylorSurrogateTest.cpp'],
    ['jctc_map_turning_event', 'JctcMAPTurningEventTest.cpp'],
    ['native_gp_path_history', 'NativeGPPathHistoryTest.cpp'],
    ['native_gp_reference', 'NativeGPReferenceTest.cpp'],
    ['derivative_observation_kernel', 'DerivativeObservationKernelTest.cpp'],
    ['nwchem_native_cache', 'NwchemNativeCacheTest.cpp'],
    ['nwchem_mixed_batch', 'NwchemMixedBatchTest.cpp'],
    ['nwchem_orbital_seed', 'NwchemOrbitalSeedTest.cpp'],
    ['native_newton_krylov', 'NativeNewtonKrylovTest.cpp'],
    ['reflected_search_cache', 'ReflectedSearchCacheTest.cpp'],
    ['reflected_search_probe', 'ReflectedSearchProbeTest.cpp'],
    ['reflected_sparse_search_factor', 'ReflectedSparseSearchFactorTest.cpp'],
    ['arc_tail_force_gradient', 'ArcTailForceGradientTest.cpp'],
    ['reflected_native_descent', 'ReflectedNativeDescentTest.cpp'],
    ['arc_tail_action', 'ArcTailActionTest.cpp'],
    ['jacobi_action', 'JacobiActionTest.cpp'],
    ['line_integral_neb', 'LineIntegralNEBTest.cpp'],
    ['line_integral_benchmark', 'LineIntegralBenchmarkTest.cpp'],
    ['line_integral_feasibility', 'LineIntegralFeasibilityTest.cpp'],
    ['line_integral_metric', 'LineIntegralMetricTest.cpp'],
    ['line_integral_action', 'LineIntegralActionTest.cpp'],
    [
        'line_integral_turning_orientation',
        'LineIntegralTurningOrientationTest.cpp',
    ],
    ['gp_line_integral_neb', 'GPLineIntegralNEBTest.cpp'],
    ['gp_line_integral_learning', 'GPLineIntegralLearningTest.cpp'],
    [
        'gp_line_integral_variance_lifecycle',
        'GPLineIntegralVarianceLifecycleTest.cpp',
    ],
    ['gp_band_functional_variance', 'GPBandFunctionalVarianceTest.cpp'],
    ['gp_band_information', 'GPBandInformationTest.cpp'],
    ['gp_sequential_band', 'GPSequentialBandTest.cpp'],
    ['gp_observation_identity', 'GPObservationIdentityTest.cpp'],
    ['gp_training_query_covariance', 'GPTrainingQueryCovarianceTest.cpp'],
    ['harmonic_bath_response', 'HarmonicBathResponseTest.cpp'],
    ['centroid_response_fit', 'CentroidResponseFitTest.cpp'],
    ['quadratic_mean_gp_model', 'QuadraticMeanGPModelTest.cpp'],
    ['gp_line_integral_acceptance', 'GPLineIntegralAcceptanceTest.cpp'],
    [
        'gp_line_integral_turning_acceptance',
        'GPLineIntegralTurningAcceptanceTest.cpp',
    ],
    ['gp_line_integral_periodicity', 'GPLineIntegralPeriodicityTest.cpp'],
    ['gp_observation_index', 'GPObservationIndexTest.cpp'],
    ['gp_observation_membership', 'GPObservationMembershipTest.cpp'],
    ['gp_observation_preload', 'GPObservationPreloadTest.cpp'],
    ['gp_returned_batch', 'GPReturnedBatchTest.cpp'],
    ['gp_training_window', 'GPTrainingWindowTest.cpp'],
    ['gp_conditioned_path', 'GPConditionedPathTest.cpp'],
    ['gp_mean_hessian', 'GPMeanHessianTest.cpp'],
    ['line_integral_guards', 'LineIntegralGuardsTest.cpp'],
    ['jacobi_turning_point', 'JacobiTurningPointTest.cpp'],
    ['zero_energy_geodesic', 'ZeroEnergyGeodesicTest.cpp'],
    ['graded_geodesic', 'GradedGeodesicTest.cpp'],
    ['geodesic_mesh_projection', 'GeodesicMeshProjectionTest.cpp'],
    ['geodesic_mesh_oracle', 'GeodesicMeshOracleTest.cpp'],
    ['geodesic_damped_proposal', 'GeodesicDampedProposalTest.cpp'],
    ['sphere_energy_projection', 'SphereEnergyProjectionTest.cpp'],
    ['harmonic_path_correction', 'HarmonicPathCorrectionTest.cpp'],
    ['harmonic_saddle_section', 'HarmonicSaddleSectionTest.cpp'],
    ['zero_energy_regrid', 'ZeroEnergyRegridTest.cpp'],
    ['well_jet_correction', 'WellJetCorrectionTest.cpp'],
    ['reference_force_gradient', 'ReferenceForceGradientTest.cpp'],
    ['reference_force_gradient_gle', 'ReferenceForceGradientGLETest.cpp'],
    ['reduced_gaussian_gle', 'ReducedGaussianGLETest.cpp'],
    ['zero_energy_proposal', 'ZeroEnergyProposalTest.cpp'],
    ['zero_energy_residual_metric', 'ZeroEnergyResidualMetricTest.cpp'],
    ['arc_tail_newton', 'ArcTailNewtonTest.cpp'],
    ['fixed_time_arc_newton', 'FixedTimeArcNewtonTest.cpp'],
    ['index_targeted_arc', 'IndexTargetedArcTest.cpp'],
    ['gp_index_targeted_arc', 'GPIndexTargetedArcTest.cpp'],
    ['gp_arc_frozen_prediction', 'GPArcFrozenPredictionTest.cpp'],
    ['gp_band_learning', 'GPBandLearningTest.cpp'],
    ['gp_rejected_band_conditioning', 'GPRejectedBandConditioningTest.cpp'],
    ['gp_initial_native_conditioning', 'GPInitialNativeConditioningTest.cpp'],
    ['gp_resumed_native_trial', 'GPResumedNativeTrialTest.cpp'],
    ['gp_resumed_native_reflection', 'GPResumedNativeReflectionTest.cpp'],
    ['reflection_even_band', 'ReflectionEvenBandTest.cpp'],
    ['reflection_projection', 'ReflectionProjectionTest.cpp'],
    ['positive_arc_action', 'PositiveArcActionTest.cpp'],
    ['reference_calibrated_covariance', 'ReferenceCalibratedCovarianceTest.cpp'],
    ['affine_gaussian_jet', 'AffineGaussianJetTest.cpp'],
    ['affine_gaussian_arc_model', 'AffineGaussianArcModelTest.cpp'],
    ['affine_gaussian_band_coverage', 'AffineGaussianBandCoverageTest.cpp'],
    ['fixed_time_arc_trust_region', 'FixedTimeArcTrustRegionTest.cpp'],
    ['gp_fixed_time_trust_region', 'GPFixedTimeTrustRegionTest.cpp'],
    ['fixed_time_arc_bounce', 'FixedTimeArcBounceTest.cpp'],
    [
        'fixed_time_arc_force_gradient_bounce',
        'FixedTimeArcForceGradientBounceTest.cpp',
    ],
    ['arc_tail_optimizer', 'ArcTailOptimizerTest.cpp'],
    ['gp_arc_tail_optimizer', 'GPArcTailOptimizerTest.cpp'],
    ['gp_arc_tail_curvature_ownership', 'GPArcTailCurvatureOwnershipTest.cpp'],
    ['thermal_jacobi_period', 'ThermalJacobiPeriodTest.cpp'],
    ['thermal_geodesic_seed', 'ThermalGeodesicSeedTest.cpp'],
    ['geodesic_cut_retraction', 'GeodesicCutRetractionTest.cpp'],
    ['geodesic_cut_restoration', 'GeodesicCutRestorationTest.cpp'],
    [
        'geodesic_cut_initial_feasibility',
        'GeodesicCutInitialFeasibilityTest.cpp',
    ],
    ['geodesic_proposal_trust', 'GeodesicProposalTrustTest.cpp'],
    ['geodesic_proposal_learning', 'GeodesicProposalLearningTest.cpp'],
    ['twisted_trace', 'GaussianTwistedTraceTest.cpp'],
    ['twisted_restriction', 'GaussianTwistedRestrictionTest.cpp'],
    ['twisted_covariance', 'GaussianTwistedMultiTest.cpp'],
    ['curvature_rate_influence', 'CurvatureRateInfluenceTest.cpp'],
    [
        'restricted_inverse_diagonal_blocks',
        'RestrictedInverseDiagonalBlocksTest.cpp',
    ],
    ['twisted_constraints', 'TwistedConstraintNewtonTest.cpp'],
    ['midpoint_action', 'MidpointTaylorActionTest.cpp'],
]
nlohmann_json_dep = dependency(
    'nlohmann_json',
    method: 'cmake',
    modules: ['nlohmann_json::nlohmann_json'],
    required: true,
)
foreach quantum_case : quantum_standalone
    quantum_case_deps = [gpridge_dep]
    if quantum_case[0] in [
        'nwchem_native_cache',
        'nwchem_mixed_batch',
        'reference_force_gradient',
        'reference_force_gradient_gle',
    ]
        quantum_case_deps += [nlohmann_json_dep]
    endif
    quantum_executable = executable(
        'test_quantum_' + quantum_case[0],
        'gpr/quantum/' + quantum_case[1],
        dependencies: quantum_case_deps,
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
    )
    test(
        'test_quantum_' + quantum_case[0],
        quantum_executable,
        suite: 'quantum',
        env: test_env,
        timeout: 120,
    )
endforeach

exact_sum_pedantic = executable(
    'test_exact_sum_pedantic',
    'gpr/linalg/ExactSumPedanticTest.cpp',
    include_directories: gpridge_incdirs,
    cpp_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'],
)
test('test_exact_sum_pedantic', exact_sum_pedantic, timeout: 30)

public_dependency_consumer = executable(
    'test_public_dependency_consumer',
    'gpr/linalg/PublicDependencyConsumer.cpp',
    dependencies: gpridge_dep,
)
test(
    'test_public_dependency_consumer',
    public_dependency_consumer,
    env: test_env,
)

add_languages('fortran', required: true)
fortran_ownership_test = executable(
    'test_fortran_ownership',
    files('../fortran/gpridge.f90', 'fortran/HandleOwnershipTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test('test_fortran_ownership', fortran_ownership_test, env: test_env)

fortran_posterior_test = executable(
    'test_fortran_posterior_accessors',
    files('../fortran/gpridge.f90', 'fortran/PosteriorAccessorTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test('test_fortran_posterior_accessors', fortran_posterior_test, env: test_env)

fortran_extent_test = executable(
    'test_fortran_extent_checks',
    files('../fortran/gpridge.f90', 'fortran/ExtentCheckTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test('test_fortran_extent_checks', fortran_extent_test, env: test_env)

fortran_prefactor_test = executable(
    'test_fortran_prefactor',
    files('../fortran/gpridge.f90', 'fortran/PrefactorTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test('test_fortran_prefactor', fortran_prefactor_test, env: test_env)

fortran_search_test = executable(
    'test_fortran_search',
    files('../fortran/gpridge.f90', 'fortran/SearchTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test('test_fortran_search', fortran_search_test, env: test_env, timeout: 300)
fortran_capi_parity_test = executable(
    'test_fortran_capi_parity',
    files('../fortran/gpridge.f90', 'fortran/CapiParityTest.f90'),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    dependencies: test_deps,
    link_with: libgpridge,
)
test(
    'test_fortran_capi_parity',
    fortran_capi_parity_test,
    env: test_env,
    timeout: 300,
)

fortran_bq_test = executable(
    'test_fortran_bayesian_quadrature',
    files('../fortran/gpridge.f90', 'fortran/BayesianQuadratureTest.f90'),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    dependencies: test_deps,
    link_with: libgpridge,
)
_bq_cmd = fortran_bq_test
_bq_args = []
if (
    get_option('eigen_use_blas')
    and eigen_blas_rounding_pins.contains('test_fortran_bayesian_quadrature')
)
    _bq_cmd = find_program('python3')
    _bq_args = eigen_blas_pin_skip_args
endif
test(
    'test_fortran_bayesian_quadrature',
    _bq_cmd,
    args: _bq_args,
    env: test_env,
    timeout: 300,
)

fortran_bq_coverage_test = executable(
    'test_fortran_bayesian_quadrature_coverage',
    files(
        '../fortran/gpridge.f90',
        'fortran/BayesianQuadratureCoverageTest.f90',
    ),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    dependencies: test_deps,
    link_with: libgpridge,
)
test(
    'test_fortran_bayesian_quadrature_coverage',
    fortran_bq_coverage_test,
    env: test_env,
    timeout: 300,
)

fortran_fes_test = executable(
    'test_fortran_free_energy_surrogate',
    files('../fortran/gpridge.f90', 'fortran/FreeEnergySurrogateTest.f90'),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    dependencies: test_deps,
    link_with: libgpridge,
)
test(
    'test_fortran_free_energy_surrogate',
    fortran_fes_test,
    env: test_env,
    timeout: 300,
)

fortran_hgp_test = executable(
    'test_fortran_hessian_surrogate',
    files('../fortran/gpridge.f90', 'fortran/HessianSurrogateTest.f90'),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    dependencies: test_deps,
    link_with: libgpridge,
)
test('test_fortran_hessian_surrogate', fortran_hgp_test, env: test_env)

# The C API from strict C99: the header must compile as C without warnings,
# and a real search runs through C callbacks.
add_languages('c', required: true)
capi_c99_test = executable(
    'test_capi_c99',
    files('capi/CapiC99Test.c'),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    c_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'],
    override_options: ['c_std=c99'],
    link_language: 'cpp',
    build_rpath: env_libdir,
)
test('test_capi_c99', capi_c99_test, env: test_env, timeout: 300)

capi_c99_bq_test = executable(
    'test_capi_c99_bq',
    files('capi/CapiC99BqTest.c'),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    c_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'],
    override_options: ['c_std=c99'],
    link_language: 'cpp',
    build_rpath: env_libdir,
)
test('test_capi_c99_bq', capi_c99_bq_test, env: test_env, timeout: 300)

# Oracle calls of the GP-OIE and OCINEB bands of the adatom hop that
# CapiGpNebTest.c and GpNebTest.f90 run: band and dimer bursts together, over
# every MPI rank. The counts are exact.
# They do not move with simd_baseline, use_highway, the BLAS or LAPACK build,
# the OpenBLAS kernel set, the thread count or the rank count, and
# test_gp_neb_invariance below runs those variants. eigen_use_blas routes
# the same kernels through BLAS. The counts then move with that rounding,
# and the meson tests named in eigen_blas_rounding_pins exit 77. The
# default leaves the option false, and these pins are that reference
# build. The invariance test compares the path and oracle sequence across
# rank and thread layouts within each backend.
# The signal-variance floor replaces a sub-noise robust spread, including
# the few-ulp split of symmetry-equivalent endpoints, with the plain
# variance. The training energy scale is the second moment about the mean.
# Eigen, Kokkos, cuSOLVER and ScaLAPACK all measure GP-OIE 13 and
# OCINEB 18: the band takes 15 oracle calls, and the one dimer burst stops
# after 3, because the true force rose at its point, and hands the image
# back (status -1). The band finishes from there at the same barrier
# (1.3389, the plain CI-NEB value). Scalar Eigen's summation order
# replaces packet order inside the band; test_gp_neb_invariance checks the
# count at every simd_baseline.
# -Dscalar_eigen=false is the vectorized opt-in and is not this contract.
gp_neb_pin = {'gp_oie': 13, 'ocineb': 18}

# The rest of the C surface, and the GP-accelerated NEB entry points.
foreach _capi_c : [
    ['test_capi_surface', 'capi/CapiSurfaceTest.c', []],
    [
        'test_capi_gp_neb',
        'capi/CapiGpNebTest.c',
        [
            '-DGPR_TEST_GP_OIE_CALLS=@0@'.format(gp_neb_pin['gp_oie']),
            '-DGPR_TEST_OCINEB_CALLS=@0@'.format(gp_neb_pin['ocineb']),
        ],
    ],
    ['test_capi_neb_sidpp', 'capi/CapiNebSidppTest.c', []],
    ['test_capi_neb_abi_1_14_caller', 'capi/CapiNebAbi114CallerTest.c', []],
    ['test_capi_hssvd_diagnostic', 'capi/CapiHssvdDiagnosticTest.c', []],
]
    _capi_c_exe = executable(
        _capi_c[0],
        files(_capi_c[1]),
        dependencies: gpridge_dep.partial_dependency(
            includes: true,
            links: true,
            link_args: true,
        ),
        c_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'] + _capi_c[2],
        override_options: ['c_std=c99'],
        link_language: 'cpp',
        build_rpath: env_libdir,
    )
    _capi_cmd = _capi_c_exe
    _capi_args = []
    if (
        get_option('eigen_use_blas')
        and eigen_blas_rounding_pins.contains(_capi_c[0])
    )
        _capi_cmd = find_program('python3')
        _capi_args = eigen_blas_pin_skip_args
    endif
    test(
        _capi_c[0],
        _capi_cmd,
        args: _capi_args,
        env: test_env,
        timeout: 600,
    )
    if _capi_c[0] == 'test_capi_gp_neb'
        capi_gp_neb_exe = _capi_c_exe
    endif
endforeach

# The Fortran bind(C) types against the C structs, as the C compiler lays
# them out, and the configuration constructors against the library.
fortran_layout_test = executable(
    'test_fortran_layout',
    files(
        '../fortran/gpridge.f90',
        'fortran/LayoutTest.f90',
        'fortran/layout_sizes.c',
    ),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test('test_fortran_layout', fortran_layout_test, env: test_env)

# The generated module carries the linear-algebra backend this build
# selected and the exact counts checked by GpNebTest.f90.
gp_neb_call_contract = configure_file(
    input: 'fortran/GpNebCallContract.f90.in',
    output: 'gp_neb_call_contract.f90',
    configuration: {
        'BACKEND_NAME': linalg_backend,
        'GP_OIE_CALLS': gp_neb_pin['gp_oie'],
        'OCINEB_CALLS': gp_neb_pin['ocineb'],
    },
)

fortran_gp_neb_test = executable(
    'test_fortran_gp_neb',
    files('../fortran/gpridge.f90', 'fortran/GpNebTest.f90') + [
        gp_neb_call_contract,
    ],
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
_fortran_gp_neb_cmd = fortran_gp_neb_test
_fortran_gp_neb_args = []
if (
    get_option('eigen_use_blas')
    and eigen_blas_rounding_pins.contains('test_fortran_gp_neb')
)
    _fortran_gp_neb_cmd = find_program('python3')
    _fortran_gp_neb_args = eigen_blas_pin_skip_args
endif
test(
    'test_fortran_gp_neb',
    _fortran_gp_neb_cmd,
    args: _fortran_gp_neb_args,
    env: test_env,
    timeout: 600,
)

# The pins only mean something if they hold in every variant: both GP-NEB
# tests run at 1, 2, 4 and 8 threads, under the OpenBLAS kernel sets of
# four x86-64 generations (Haswell needs AVX2, as the default x86-64-v3
# build does), and under a distributed backend at 1, 2 and 4 ranks. Every
# run must report the pinned counts, and the C test the same digests.
gp_neb_variants = ['--threads=1', '--threads=2', '--threads=4', '--threads=8']
if host_machine.cpu_family() == 'x86_64'
    foreach coretype : [
        'default',
        'Prescott',
        'Nehalem',
        'Sandybridge',
        'Haswell',
    ]
        gp_neb_variants += '--coretype=' + coretype
    endforeach
endif
if linalg_backend in ['scalapack', 'slate']
    gp_neb_variants += [
        '--mpiexec=' + find_program('mpiexec', 'mpirun').full_path(),
        '--ranks=1',
        '--ranks=2',
        '--ranks=4',
    ]
endif
_gp_neb_invariance_args = [
    meson.project_source_root() / 'scripts' / 'check_gp_neb_invariance.py',
    '--expect=GP-OIE NEB=@0@'.format(gp_neb_pin['gp_oie']),
    '--expect=GP-OIE NEB (potential)=@0@'.format(gp_neb_pin['gp_oie']),
    '--expect=OCINEB=@0@'.format(gp_neb_pin['ocineb']),
] + gp_neb_variants + [capi_gp_neb_exe, fortran_gp_neb_test]
if (
    get_option('eigen_use_blas')
    and eigen_blas_rounding_pins.contains('test_gp_neb_invariance')
)
    _gp_neb_invariance_args = eigen_blas_pin_skip_args
endif
test(
    'test_gp_neb_invariance',
    find_program('python3'),
    args: _gp_neb_invariance_args,
    env: test_env,
    timeout: 1200,
    is_parallel: false,
)

fortran_invalid_band_inputs_test = executable(
    'test_fortran_invalid_band_inputs',
    files('../fortran/gpridge.f90', 'fortran/InvalidBandInputsTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test(
    'test_fortran_invalid_band_inputs',
    fortran_invalid_band_inputs_test,
    env: test_env,
)

fortran_neb_sidpp_test = executable(
    'test_fortran_neb_sidpp',
    files('../fortran/gpridge.f90', 'fortran/NebSidppTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test(
    'test_fortran_neb_sidpp',
    fortran_neb_sidpp_test,
    env: test_env,
)

fortran_neb_abi_1_14_caller_test = executable(
    'test_fortran_neb_abi_1_14_caller',
    files('fortran/NebAbi114CallerTest.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test(
    'test_fortran_neb_abi_1_14_caller',
    fortran_neb_abi_1_14_caller_test,
    env: test_env,
)

# Consumers of the installed library: the C examples, a C++ translation
# unit and the Fortran example built against the staged gpridge.pc, plus
# the same C examples through the staged CMake package. A build that
# installs nothing has no consumer to build.
if get_option('do_install')
    cinstall_env = environment(test_thread_env)
    if conda_prefix != ''
        cinstall_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
        # The test environment does not inherit the configure-time prefix.
        # Eigen for the C++ consumer lives under it.
        cinstall_env.set('CONDA_PREFIX', conda_prefix)
    endif
    # Same toolchain lib dirs as test_env. Not compiler_runtime_dir: that
    # path is the EESSI compat prefix and breaks host /usr/bin/env.
    foreach _toolchain_libdir : toolchain_libdirs
        cinstall_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
    endforeach
    # Not LD_LIBRARY_PATH. On EESSI the compiler runtime directory is the
    # compat prefix, so a host /usr/bin/env started by smoke.sh loads that
    # libc and fails on GLIBC_PRIVATE __tunable_is_initialized. smoke.sh
    # applies the directory to a built example only, and only when the
    # example's RPATH does not already locate this libstdc++.
    if compiler_runtime_dir != ''
        cinstall_env.set('GPR_COMPILER_RUNTIME_DIR', compiler_runtime_dir)
    endif
    cinstall_env.set('CC', ' '.join(meson.get_compiler('c').cmd_array()))
    cinstall_env.set('CXX', ' '.join(cpp_compiler.cmd_array()))
    cinstall_env.set('FC', ' '.join(meson.get_compiler('fortran').cmd_array()))
    test(
        'test_install_consumer',
        find_program('sh'),
        args: [
            meson.project_source_root() / 'tests' / 'cinstall' / 'smoke.sh',
            find_program('meson').full_path(),
            meson.project_build_root(),
            meson.project_source_root(),
        ],
        env: cinstall_env,
        depends: [gpridge_pc, gpridge_cmake] + cinstall_targets,
        suite: 'install',
        timeout: 900,
        is_parallel: false,
    )
    # A build with the LAMMPS engine off (use_lammps=auto and the library
    # not built, or use_lammps=disabled) must not require that library, or
    # any engines/<name>/ product that was not built, at install time.
    # This exits 1 on a tree that still lists the missing file.
    test(
        'test_optional_engine_install',
        find_program('python3'),
        args: [
            meson.project_source_root() / 'tests' / 'cinstall' / 'optional_engine_install.py',
            meson.project_build_root(),
        ],
        suite: 'install',
        timeout: 60,
    )
    # Multiarch libdir. A second build when this one was not configured
    # with lib/x86_64-linux-gnu, so the default `lib` suite still covers it.
    test(
        'test_installed_runpath',
        find_program('python3'),
        args: [
            meson.project_source_root() / 'tests' / 'cinstall' / 'installed_runpath.py',
            find_program('meson').full_path(),
            meson.project_source_root(),
            meson.project_build_root(),
        ],
        suite: 'install',
        timeout: 0,
        is_parallel: false,
    )
    # Prefix-installed gpridge/_core. Skips unless this build has
    # with_python; the wheel rpath is a different install.
    test(
        'test_installed_python_runpath',
        find_program('python3'),
        args: [
            meson.project_source_root() / 'tests' / 'cinstall' / 'installed_python_runpath.py',
            find_program('meson').full_path(),
            meson.project_source_root(),
            meson.project_build_root(),
        ],
        suite: 'install',
        timeout: 0,
        is_parallel: false,
    )
    # Bench resolver: build/librgsaddle.so and the destdir libdir copy,
    # with LD_LIBRARY_PATH unset. A cwd librgsaddle.so stays closed.
    test(
        'test_resolve_rgsaddle_library',
        find_program('python3'),
        args: [
            meson.project_source_root() / 'tests' / 'cinstall' / 'resolve_rgsaddle_library.py',
            find_program('meson').full_path(),
            meson.project_source_root(),
            meson.project_build_root(),
        ],
        suite: 'install',
        timeout: 900,
        is_parallel: false,
    )
endif

# The examples the binding pages include run as written.
example_capi_neb = executable(
    'example_capi_neb_muller_brown',
    files('../examples/capi_neb_muller_brown.c'),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    c_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'],
    override_options: ['c_std=c99'],
    link_language: 'cpp',
    build_rpath: env_libdir,
)
test(
    'example_capi_neb_muller_brown',
    example_capi_neb,
    env: test_env,
    timeout: 300,
)
example_fortran_neb = executable(
    'example_fortran_neb_muller_brown',
    files('../fortran/gpridge.f90', '../examples/fortran_neb_muller_brown.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test(
    'example_fortran_neb_muller_brown',
    example_fortran_neb,
    env: test_env,
    timeout: 300,
)
example_capi_local = executable(
    'example_capi_local_band',
    files('../examples/capi_local_band.c'),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    c_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'],
    override_options: ['c_std=c99'],
    link_language: 'cpp',
    build_rpath: env_libdir,
)
test('example_capi_local_band', example_capi_local, env: test_env, timeout: 120)
example_fortran_local = executable(
    'example_fortran_local_band',
    files('../fortran/gpridge.f90', '../examples/fortran_local_band.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test(
    'example_fortran_local_band',
    example_fortran_local,
    env: test_env,
    timeout: 120,
)
example_capi_periodic = executable(
    'example_capi_periodic_band',
    files('../examples/capi_periodic_band.c'),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    c_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'],
    override_options: ['c_std=c99'],
    link_language: 'cpp',
    build_rpath: env_libdir,
)
test(
    'example_capi_periodic_band',
    example_capi_periodic,
    env: test_env,
    timeout: 180,
)
example_fortran_periodic = executable(
    'example_fortran_periodic_band',
    files('../fortran/gpridge.f90', '../examples/fortran_periodic_band.f90'),
    dependencies: gpridge_dep.partial_dependency(links: true, link_args: true),
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test(
    'example_fortran_periodic_band',
    example_fortran_periodic,
    env: test_env,
    timeout: 180,
)
periodic_band_c = executable(
    'test_capi_periodic_band',
    files('capi/CapiPeriodicBandTest.c', 'capi/periodic_case.c'),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    c_args: ['-Wall', '-Wextra', '-Wpedantic', '-Werror'],
    override_options: ['c_std=c99'],
    link_language: 'cpp',
    build_rpath: env_libdir,
)
test(
    'test_capi_periodic_band',
    periodic_band_c,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 600,
)
periodic_band_f = executable(
    'test_fortran_periodic_band',
    files(
        '../fortran/gpridge.f90',
        'fortran/PeriodicBandTest.f90',
        'capi/periodic_case.c',
    ),
    dependencies: gpridge_dep.partial_dependency(
        includes: true,
        links: true,
        link_args: true,
    ),
    fortran_args: ['-std=f2018'],
    link_language: 'fortran',
    build_rpath: env_libdir,
)
test(
    'test_fortran_periodic_band',
    periodic_band_f,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 600,
)

# Cap'n Proto schema evolution: no field renumbered, retyped or removed.
foreach _schema : ['params', 'gprd_params']
    test(
        'test_capnp_evolution_' + _schema,
        find_program('python3'),
        args: [
            meson.project_source_root() / 'scripts' / 'check_capnp_evolution.py',
            meson.project_source_root() / 'schema' / (_schema + '.capnp'),
            meson.project_source_root() / 'schema' / (
                _schema + '.capnp.ordinals'
            ),
        ],
    )
endforeach

# abidiff compares two built libraries. With no arguments the script
# exits 2; that is the check that the usage gate is present.
test(
    'test_abidiff_capi_usage',
    find_program('sh'),
    args: [
        '-c',
        'sh ' + meson.project_source_root() / 'scripts' / 'abidiff_capi.sh' + '; test $? -eq 2',
    ],
)

# The header, the recorded symbol list and the built library agree.
test(
    'test_capi_abi_symbols',
    find_program('python3'),
    args: [
        meson.project_source_root() / 'scripts' / 'check_c_abi.py',
        meson.project_source_root() / 'gpr' / 'capi' / 'gpridge_c.h',
        meson.project_source_root() / 'abi' / 'gpridge_c.symbols',
        libgpridge,
        find_program('nm').full_path(),
    ],
)

# Every Kokkos copy in the library goes through audited_deep_copy, so the
# transfer pins cannot read zero for a copy that bypassed the audit. The
# second test feeds the checker raw copies and requires it to refuse them.
test(
    'test_kokkos_deep_copy_audited',
    find_program('python3'),
    args: [
        meson.project_source_root() / 'scripts' / 'check_kokkos_deep_copy.py',
        meson.project_source_root(),
    ],
)
test(
    'test_kokkos_deep_copy_bypass_caught',
    find_program('python3'),
    args: [
        meson.project_source_root() / 'scripts' / 'check_kokkos_deep_copy.py',
        meson.project_source_root(),
        '--expect',
        '3',
        'tests/data/kokkos_deep_copy_bypass/bypass.cpp',
    ],
)

# New virtuals inserted before covarianceBlock reinterpret every later vtable
# slot for callers compiled against the public 1.17 header.
test(
    'test_kernel_operator_vtable_layout',
    find_program('python3'),
    args: [
        meson.project_source_root() / 'scripts' / 'check_kernel_operator_vtable.py',
        meson.project_source_root() / 'gpr' / 'covariance_functions' / 'KernelOperator.h',
    ],
)

# The declarative catalogue is the cross-surface contract for every TOML
# option.  Keep it in sync with the canonical Cap'n Proto schema and CLI
# reference before a binding adds another projection.
# Source check only: it reads schema/params.capnp and does not run capnp,
# so it stays registered when -Duse_capnp=false. foss/2026.1 has no Python;
# /usr/bin/python3 on the build image is often older than 3.11. Prefer the
# EasyBuild Python module (EBROOTPYTHON) when that module is loaded.
_schema_python = find_program('python3', required: false)
_eb_python_root = run_command('printenv', 'EBROOTPYTHON', check: false).stdout().strip()
if _eb_python_root != ''
    _eb_python = find_program(
        _eb_python_root / 'bin' / 'python3',
        required: false,
    )
    if not _eb_python.found()
        _eb_python = find_program(
            _eb_python_root / 'bin' / 'python',
            required: false,
        )
    endif
    if _eb_python.found()
        _schema_python = _eb_python
    endif
endif
if _schema_python.found()
    _schema_tomllib = run_command(
        _schema_python,
        '-c',
        'import tomllib',
        check: false,
    )
    if _schema_tomllib.returncode() == 0
        test(
            'test_option_schema',
            _schema_python,
            args: [
                meson.project_source_root() / 'scripts' / 'check_option_schema.py',
            ],
            workdir: meson.project_source_root(),
        )
    else
        warning(
            'test_option_schema needs Python >= 3.11 (tomllib); skipping ' + _schema_python.full_path(),
        )
    endif
else
    warning('test_option_schema: python3 was not found')
endif

# Handle GTest dependencies gracefully
gtest = dependency('gtest_main', required: false)
if gtest.found()
    test_deps += gtest
else
    gtest_proj = subproject('gtest')
    test_deps += gtest_proj.get_variable('gtest_dep')
    test_deps += gtest_proj.get_variable('gmock_dep')
    test_deps += gtest_proj.get_variable('gtest_main_dep')
endif

foreach quantum_case : [
    ['potential_path', 'PotentialPathTest.cpp'],
    ['polynomial', 'GaussianPolynomialTest.cpp'],
    ['harmonic_reference', 'HarmonicReferenceTest.cpp'],
    ['amplitude_continuation', 'AmplitudeContinuationTest.cpp'],
    ['saddle_family_rate', 'SaddleFamilyRateTest.cpp'],
    ['constrained_family_rate', 'ConstrainedFamilyRateTest.cpp'],
    ['constrained_quantum_profile', 'ConstrainedQuantumProfileTest.cpp'],
    ['gaussian_influence_functional', 'GaussianInfluenceFunctionalTest.cpp'],
    ['quantum_bridge_residual', 'QuantumBridgeResidualTest.cpp'],
    [
        'quantum_bridge_connected_moments',
        'QuantumBridgeConnectedMomentsTest.cpp',
    ],
    ['gaussian_functional_design', 'GaussianFunctionalDesignTest.cpp'],
    ['gaussian_functional_noiseless', 'GaussianFunctionalNoiselessTest.cpp'],
    ['phase_plane_amplitude', 'PhasePlaneAmplitudeTest.cpp'],
    ['cyclic_soft_mode', 'CyclicSoftModeTest.cpp'],
    ['bounded_stationary_bath', 'BoundedStationaryBathTest.cpp'],
    ['central_hessian_columns', 'CentralHessianColumnsTest.cpp'],
    ['frequency_fitted_kinetic', 'FrequencyFittedKineticTest.cpp'],
    ['instanton_rate_posterior', 'InstantonRatePosteriorTest.cpp'],
    ['ring_centroid_spread', 'RingCentroidSpreadTest.cpp'],
    ['harmonic_bead_correction', 'HarmonicBeadCorrectionTest.cpp'],
    ['ring_bath_kernel', 'RingBathKernelTest.cpp'],
    ['element_fluctuation', 'ElementFluctuationTest.cpp'],
    ['spectral_determinant', 'SpectralDeterminantTest.cpp'],
]
    quantum_executable = executable(
        'test_quantum_' + quantum_case[0],
        'gpr/quantum/' + quantum_case[1],
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
    )
    test(
        'test_quantum_' + quantum_case[0],
        quantum_executable,
        suite: 'quantum',
        env: test_env,
        timeout: 120,
    )
endforeach
tile_gtest = gtest
if not tile_gtest.found()
    tile_gtest = gtest_proj.get_variable('gtest_main_dep')
endif
tile_product_test = executable(
    'test_tile_product',
    'gpr/linalg/TileProductTest.cpp',
    dependencies: [eigen_dep, tile_gtest],
    include_directories: gpridge_incdirs,
    cpp_args: canonical_tile_args + ['-UNDEBUG'],
    link_with: libgpr_canonical_tiles,
)
test('test_tile_product', tile_product_test, env: test_env)

# One source, built with and without gpr/linalg/ScalarGebpKernel.h; the test
# runs the reference build and compares the bits of every result.
scalar_gebp_reference = executable(
    'scalar_gebp_reference',
    'gpr/linalg/ScalarGebpKernelTest.cpp',
    dependencies: eigen_dep,
    cpp_args: scalar_eigen_args,
)
test(
    'test_scalar_gebp_kernel',
    executable(
        'test_scalar_gebp_kernel',
        'gpr/linalg/ScalarGebpKernelTest.cpp',
        dependencies: eigen_dep,
        cpp_args: scalar_eigen_args + scalar_gebp_args,
    ),
    args: [scalar_gebp_reference],
    env: test_env,
    timeout: unoptimized_build ? 600 : 60,
)

if host_machine.system() == 'linux'
    likelihood_storage_test = executable(
        'test_likelihood_storage',
        'gpr/observation_models/LikelihoodStorageTest.cpp',
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
    )
    test('test_likelihood_storage', likelihood_storage_test, env: test_env)
    # Interposes the glibc malloc, so it is linked alone and skipped under
    # sanitizer runtimes whose own allocators interpose malloc.
    _sanitize_opt = get_option('b_sanitize')
    if (
        not _sanitize_opt.contains('address')
        and not _sanitize_opt.contains('thread')
        and not _sanitize_opt.contains('memory')
    )
        free_energy_train_guarantee_test = executable(
            'test_free_energy_train_guarantee',
            'gpr/bo/FreeEnergyTrainGuaranteeTest.cpp',
            dependencies: test_deps,
            include_directories: gpridge_incdirs,
            link_with: libgpridge,
            cpp_args: test_args,
            export_dynamic: true,
        )
        test(
            'test_free_energy_train_guarantee',
            free_energy_train_guarantee_test,
            env: test_env,
            timeout: 300,
        )
    endif
    environment_runtime_fixture = shared_library(
        'environment_runtime_fixture',
        'gpr/linalg/EnvironmentRuntimeFixture.cpp',
        include_directories: gpridge_incdirs,
        link_args: environment_runtime_link_args,
        install: false,
    )
    environment_runtime_test = executable(
        'test_environment_gpu_executor',
        'gpr/linalg/EnvironmentGpuExecutorTest.cpp',
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        export_dynamic: true,
    )
    environment_runtime_env = environment(test_thread_env)
    environment_runtime_env.set(
        'GPR_TEST_ENVIRONMENT_LIBRARY',
        environment_runtime_fixture.full_path(),
    )
    if conda_prefix != ''
        environment_runtime_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
    endif
    if compiler_runtime_dir != ''
        environment_runtime_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
    endif
    foreach _toolchain_libdir : toolchain_libdirs
        environment_runtime_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
    endforeach
    test(
        'test_environment_gpu_executor',
        environment_runtime_test,
        env: environment_runtime_env,
        depends: environment_runtime_fixture,
    )
endif

test_array = [  #
    ['test_optim_abi', files('gpr/OptimAbiTest.cpp')],
    [
        'test_conditioned_kernel_projection',
        files('gpr/covariance_functions/ConditionedKernelProjectionTest.cpp'),
    ],
    ['test_field', files('data_types/FieldTest.cpp')],
    ['test_observation', files('data_types/ObservationTest.cpp')],
    [
        'test_derivative_provider',
        files('gpr/derivatives/DerivativeProviderTest.cpp'),
    ],
    [
        'test_radial_mean_derivatives',
        files(
            'gpr/derivatives/RadialMeanDerivativesTest.cpp',
            'gpr/derivatives/RadialMeanProductionParityTest.cpp',
        ),
    ],
    ['test_seed_kernel_domain', files('managers/io/SeedKernelDomainTest.cpp')],
    ['test_gp_state', files('managers/io/GpStateTest.cpp')],
    ['test_log_manager', files('managers/io/LogManagerTest.cpp')],
    ['test_distance', files('gpr/auxiliary/DistanceTest.cpp')],
    ['test_far_field_kernel', files('gpr/auxiliary/FarFieldKernelTest.cpp')],
    [
        'test_far_field_descriptor',
        files('gpr/auxiliary/FarFieldDescriptorTest.cpp'),
    ],
    ['test_distance_classes', files('gpr/auxiliary/DistanceClassesTest.cpp')],
    ['test_mlflow_store', files('gpr/auxiliary/MlflowFileStoreTest.cpp')],
    ['test_pair_cutoff', files('gpr/auxiliary/PairCutoffTest.cpp')],
    [
        'test_pair_box_periodicity',
        files('gpr/auxiliary/PairBoxPeriodicityTest.cpp'),
    ],
    ['test_gradient', files('gpr/auxiliary/GradientTest.cpp')],
    ['test_scoped_heap', files('gpr/memory/ScopedHeapTest.cpp')],
    [
        'test_internal_coordinates',
        files('gpr/auxiliary/InternalCoordinateTest.cpp'),
    ],
    [
        'test_reactive_atom_types',
        files('gpr/auxiliary/ReactiveAtomTypesTest.cpp'),
    ],
    ['test_problemsetup', 'gpr/auxiliary/ProblemSetUpTest.cpp'],
    [
        'test_potential_collective_failure',
        'gpr/auxiliary/PotentialCollectiveFailureTest.cpp',
    ],
    [
        'test_gpneb_oie_consensus',
        files('gpr/neb/OieOracleConsensusTest.cpp'),
    ],
    ['test_oracle_batch', 'gpr/potentials/OracleBatchTest.cpp'],
    ['test_force_norm', 'gpr/auxiliary/ForceNormTest.cpp'],
    [
        'test_vibrational_index_gate',
        files('gpr/neb/VibrationalIndexGateTest.cpp'),
    ],
    [
        'test_vibrational_index_path',
        files('gpr/neb/VibrationalIndexPathTest.cpp'),
    ],
    [
        'test_vibrational_stencil_count',
        files('gpr/neb/VibrationalStencilCountTest.cpp'),
    ],
    [
        'test_stencil_index',
        files(
            'gpr/optimization/StencilIndexTest.cpp',
            'gpr/optimization/OracleStencilSeedTest.cpp',
        ),
    ],
    [
        'test_endpoint_connectivity',
        files('gpr/optimization/EndpointConnectivityTest.cpp'),
    ],
    [
        'test_measured_curvature',
        files('gpr/optimization/MeasuredCurvatureSpectrumTest.cpp'),
    ],
    [
        'test_measured_index_zero_metric',
        files('gpr/optimization/MeasuredIndexZeroMetricTest.cpp'),
    ],
    [
        'test_measured_cubic',
        files('gpr/optimization/MeasuredCubicStencilTest.cpp'),
    ],
    ['test_sexpatcf', files('gpr/covariance_functions/SexpatCFTest.cpp')],
    ['test_atomic_inducing', files('gpr/ml/AtomicInducingPosteriorTest.cpp')],
    [
        'test_atomic_environment_model',
        files('gpr/ml/AtomicEnvironmentModelTest.cpp'),
    ],
    [
        'test_constrained_chart_covariance',
        files('gpr/covariance_functions/ConstrainedChartCovarianceTest.cpp'),
    ],
    [
        'test_kernel_operator',
        files('gpr/covariance_functions/KernelOperatorTest.cpp'),
    ],
    [
        'test_additive_pair_kernel',
        files('gpr/covariance_functions/AdditivePairKernelTest.cpp'),
    ],
    [
        'test_manifold_energy_force_kernel',
        files('gpr/covariance_functions/ManifoldEnergyForceKernelTest.cpp'),
    ],
    ['test_matern52', files('gpr/covariance_functions/Matern52Test.cpp')],
    [
        'test_spectral_matern_pullback_kernel',
        files('gpr/covariance_functions/SpectralMaternPullbackKernelTest.cpp'),
    ],
    ['test_safe_math', files('gpr/linalg/SafeMathTest.cpp')],
    [
        'test_kernel_block_audit',
        files('gpr/covariance_functions/KernelBlockAuditTest.cpp'),
    ],
    [
        'test_kernel_properties',
        files('gpr/covariance_functions/KernelPropertyTest.cpp'),
    ],
    [
        'test_stationary_chart_kernel',
        files('gpr/covariance_functions/StationaryChartKernelTest.cpp'),
    ],
    [
        'test_geodesic_heat_energy_force_kernel',
        files('gpr/covariance_functions/GeodesicHeatEnergyForceKernelTest.cpp'),
    ],
    ['test_constantcf', files('gpr/covariance_functions/ConstantCFTest.cpp')],
    ['test_runtime_manifest', files('gpr/RuntimeManifestTest.cpp')],
    ['test_dimer', files('gpr/dimer/DimerTest.cpp')],
    ['test_neb', files('gpr/neb/NEBPathTest.cpp')],
    ['test_local_gp', files('gpr/neb/LocalGPTest.cpp')],
    ['test_pair_spline', files('gpr/neb/PairSplineModelTest.cpp')],
    [
        'test_neb_acquisition_strategy',
        files('gpr/neb/AcquisitionStrategyTest.cpp'),
    ],
    ['test_neb_acquisition_policy', files('gpr/neb/AcquisitionPolicyTest.cpp')],
    ['test_neb_ps_bax_acquisition', files('gpr/neb/PsBaxAcquisitionTest.cpp')],
    ['test_scalefree_trust', files('gpr/neb/ScaleFreeTrustRegionTest.cpp')],
    ['test_neb_idpp', files('gpr/neb/IDPPTest.cpp')],
    [
        'test_band_relaxation_engine',
        files('gpr/neb/BandRelaxationEngineTest.cpp'),
    ],
    [
        'test_gpr_mean_potential',
        files('gpr/potentials/GprMeanPotentialTest.cpp'),
    ],
    [
        'test_gpneb',
        files(
            'gpr/neb/GPNEBAcquisitionTest.cpp',
            'gpr/neb/GPNEBConfigTest.cpp',
            'gpr/neb/GPNEBCoreTest.cpp',
            'gpr/neb/GPNEBDiagnosticsTest.cpp',
            'gpr/neb/GPNEBIntegrationTest.cpp',
            'gpr/neb/GPNEBOieTest.cpp',
            'gpr/neb/GPNEBSessionTest.cpp',
            'gpr/neb/DecisionBandTest.cpp',
            'gpr/neb/OCINEBControllerTest.cpp',
            'gpr/neb/ParameterDefaultsTest.cpp',
        ),
    ],
    [
        'test_outer_iter_composition_trace',
        files('gpr/neb/OuterIterCompositionTraceTest.cpp'),
    ],
    ['test_gpneb_trust_guard', files('gpr/neb/TrustGuardTest.cpp')],
    ['test_endpoint_symmetry', files('gpr/neb/EndpointSymmetryTest.cpp')],
    ['test_dimerrotrem', files('gpr/dimer/DimerRotRemTest.cpp')],
    # test_gpr and test_scg registered separately below with extended timeout
    ['test_precision_matrix', files('gpr/ml/PrecisionMatrixTest.cpp')],
    ['test_tp', files('gpr/ml/StudentTProcessRegressionTest.cpp')],
    ['test_factorized', files('gpr/ml/FactorizedLikelihoodTest.cpp')],
    ['test_bma', files('gpr/ml/BayesianModelAveragingTest.cpp')],
    [
        'test_bma_dispatch',
        files('gpr/ml/BayesianModelAveragingDispatchTest.cpp'),
    ],
    ['test_laplace_inla', files('gpr/ml/LaplaceINLATest.cpp')],
    ['test_tcov_second_order', files('gpr/ml/laplace/TCovSecondOrderTest.cpp')],
    ['test_stein_variational', files('gpr/ml/laplace/SteinVariationalTest.cpp')],
    ['test_slice_sampler', files('gpr/ml/laplace/SliceSamplerTest.cpp')],
    ['test_psis_laplace', files('gpr/ml/laplace/PsisLaplaceTest.cpp')],
    ['test_capi_uq_dispatch', files('gpr/capi/CapiUqDispatchTest.cpp')],
    ['test_capi_bq', files('gpr/capi/CapiBqTest.cpp')],
    ['test_capi_bq_coverage', files('gpr/capi/CapiBqCoverageTest.cpp')],
    ['test_capi_bq_wrapper', files('gpr/capi/CapiBqWrapperTest.cpp')],
    ['test_capi_fes', files('gpr/capi/CapiFesTest.cpp')],
    [
        'test_capi_scalar_surrogate',
        files('gpr/capi/CapiScalarSurrogateTest.cpp'),
    ],
    [
        'test_capi_hessian_surrogate',
        files('gpr/capi/CapiHessianSurrogateTest.cpp'),
    ],
    ['test_cli_reference', files('gpr/CliReferenceTest.cpp')],
    ['test_capi_lifecycle', files('gpr/capi/CapiLifecycleTest.cpp')],
    ['test_capi_fit_rows', files('gpr/capi/CapiFitRowsTest.cpp')],
    [
        'test_capi_collapsed_scale_signal',
        files('gpr/capi/CapiCollapsedScaleSignalTest.cpp'),
    ],
    ['test_capi_hssvd_neb', files('gpr/capi/CapiHssvdNebTest.cpp')],
    ['test_ocineb_curvature', files('gpr/capi/OcinebCurvatureTest.cpp')],
    [
        'test_capi_posterior_derivatives',
        files('gpr/capi/CapiPosteriorDerivativesTest.cpp'),
    ],
    [
        'test_capi_harmonic_prefactor',
        files('gpr/capi/CapiHarmonicPrefactorTest.cpp'),
    ],
    [
        'test_capi_fuzz_regression',
        files('gpr/capi/CapiFuzzRegressionTest.cpp'),
    ],
    ['test_capi_potential', files('gpr/capi/CapiPotentialTest.cpp')],
    ['test_capi_search', files('gpr/capi/CapiSearchTest.cpp')],
    ['test_capi_audit', files('gpr/capi/CapiAuditTest.cpp')],
    ['test_capi_neb_request', files('gpr/capi/CapiNebRequestTest.cpp')],
    [
        'test_capi_minimize_request',
        files('gpr/capi/CapiMinimizeRequestTest.cpp'),
    ],
    ['test_capi_cpp_wrapper', files('gpr/capi/CapiCppWrapperTest.cpp')],
    [
        'test_cache_free_fit_cost',
        files('gpr/ml/laplace/CacheFreeFitCostTest.cpp'),
    ],
    ['test_observation_lik', files('gpr/ml/ObservationLikelihoodTest.cpp')],
    ['test_parallel', files('gpr/ml/ParallelCorrectnessTest.cpp')],
    ['test_rff', files('gpr/ml/RandomFourierFeaturesTest.cpp')],
    ['test_rff_model', files('gpr/ml/RFFModelTest.cpp')],
    [
        'test_rff_feature_selection',
        files('gpr/ml/RFFFeatureSelectionTest.cpp'),
    ],
    ['test_far_field_rff', files('gpr/ml/FarFieldRFFModelTest.cpp')],
    ['test_trust', files('gpr/ml/TrustRadiusTest.cpp')],
    ['test_principled_nugget', files('gpr/ml/PrincipledNuggetTest.cpp')],
    ['test_block_ownership', files('gpr/ml/BlockOwnershipTest.cpp')],
    ['test_map_objective', files('gpr/ml/MapObjectiveTest.cpp')],
    [
        'test_log_coordinate_prior_gradient',
        files('gpr/ml/LogCoordinatePriorGradientTest.cpp'),
    ],
    ['test_rgmin_lbfgs', files('gpr/ml/RgminLbfgsTest.cpp')],
    ['test_rgmin_objective', files('gpr/ml/RgminObjectiveTest.cpp')],
    ['test_rg_lbfgs_engine', files('gpr/neb/RgLbfgsEngineTest.cpp')],
    ['test_rg_dimer_rotation', files('gpr/dimer/RgDimerRotationTest.cpp')],
    ['test_rgmin_step', files('gpr/optimization/RgminStepTest.cpp')],
    [
        'test_trust_region_segment',
        files('gpr/optimization/TrustRegionSegmentTest.cpp'),
    ],
    ['test_rg_fire_engine', files('gpr/neb/RgFireEngineTest.cpp')],
    ['test_rgsaddle_client', files('gpr/neb/RgsaddleClientTest.cpp')],
    ['test_eon_relax_client', files('gpr/neb/EonRelaxClientTest.cpp')],
    [
        'test_dimer_moving_species',
        files('gpr/DimerMovingSpeciesTest.cpp'),
    ],
    ['test_rg_eon_neb_engine', files('gpr/neb/RgEonNebEngineTest.cpp')],
    ['test_active_gp', files('gpr/potentials/ActiveGPTest.cpp')],
    [
        'test_active_gp_potential',
        files('gpr/potentials/ActiveGPPotentialTest.cpp'),
    ],
    [
        'test_gpr_engine_loader_contract',
        files('gpr/potentials/GprEngineLoaderContractTest.cpp'),
    ],
    ['test_derivative_ski', files('gpr/ml/gp/DerivativeSKITest.cpp')],
    ['test_itergp', files('gpr/ml/gp/IterGPTest.cpp')],
    ['test_ua_saddle', files('gpr/ml/UncertaintyAwareSaddleTest.cpp')],
    ['test_derivative_vecchia', files('gpr/ml/gp/DerivativeVecchiaTest.cpp')],
    ['test_dimer_ua', files('gpr/dimer/DimerUncertaintyAwareTest.cpp')],
    # test_gpminimizer registered separately below with extended timeout
    ['test_likgauss', files('gpr/observation_models/LikGaussianTest.cpp')],
    [
        'test_virtual_observation_noise',
        files('gpr/observation_models/VirtualObservationNoiseTest.cpp'),
    ],
    [
        'test_analytical_potentials',
        files('gpr/potentials/AnalyticalPotentialsTest.cpp'),
    ],
    ['test_tersoff_potential', files('gpr/potentials/TersoffPotentialTest.cpp')],
    ['test_parameter_search', files('gpr/bo/ParameterSearchTest.cpp')],
    ['test_scalar_surrogate', files('gpr/bo/ScalarSurrogateTest.cpp')],
    ['test_hessian_surrogate', files('gpr/ml/HessianSurrogateTest.cpp')],
    [
        'test_continuum_kernels_spectral',
        files('gpr/bo/ContinuumKernelsSpectralTest.cpp'),
    ],
    [
        'test_tensor_train_sparse',
        files('gpr/bo/TensorTrainSparseTest.cpp'),
    ],
    [
        'test_bayesian_quadrature_kernel',
        files('gpr/bo/BayesianQuadratureKernelTest.cpp'),
    ],
    [
        'test_bayesian_quadrature_convergence',
        files('gpr/bo/BayesianQuadratureConvergenceTest.cpp'),
    ],
    [
        'test_bayesian_quadrature_calibration',
        files('gpr/bo/BayesianQuadratureCalibrationTest.cpp'),
    ],
    [
        'test_bayesian_quadrature_bounds',
        files('gpr/bo/BayesianQuadratureBoundsTest.cpp'),
    ],
    [
        'test_bayesian_quadrature_measures',
        files('gpr/bo/BayesianQuadratureMeasuresTest.cpp'),
    ],
    [
        'test_bayesian_quadrature_basis',
        files('gpr/bo/BayesianQuadratureBasisTest.cpp'),
    ],
    [
        'test_bayesian_quadrature_hyper_state',
        files('gpr/bo/BayesianQuadratureHyperStateTest.cpp'),
    ],
    [
        'test_free_energy_surrogate',
        files('gpr/bo/FreeEnergySurrogateTest.cpp'),
    ],
    ['test_free_energy_rate', files('gpr/bo/FreeEnergyRateTest.cpp')],
    ['test_radial_derivative', files('gpr/bo/RadialDerivativeTest.cpp')],
    ['test_radial_expression', files('gpr/bo/RadialExpressionTest.cpp')],
    ['test_cuh2pot', files('gpr/potentials/CuH2PotTest.cpp')],
    ['test_potentialwrapper', files('gpr/potentials/PotentialWrapperTest.cpp')],
    ['test_rgpot_factory', files('gpr/potentials/RgpotFactoryTest.cpp')],
    ['test_prior_gauss', files('gpr/prior/PriorGaussianTest.cpp')],
    ['test_prior_covalent', files('gpr/prior/PriorCovalentBondTest.cpp')],
    ['test_prior_zbl_mean', files('gpr/prior/ZBLPriorMeanTest.cpp')],
    ['test_prior_morse_mean', files('gpr/prior/MorsePriorMeanTest.cpp')],
    ['test_prior_teng_baker', files('gpr/prior/TengPriorMeanBakerTest.cpp')],
    ['test_prior_lognormal', files('gpr/prior/PriorLogNormalTest.cpp')],
    ['test_prior_logunif', files('gpr/prior/PriorLogUnifTest.cpp')],
    ['test_prior_sqrtt', files('gpr/prior/PriorSqrttTest.cpp')],
    ['test_prior_scale', files('gpr/prior/PriorScaleRejectTest.cpp')],
    ['test_prior_tt', files('gpr/prior/PriorTTest.cpp')],
    ['test_prior_unif', files('gpr/prior/PriorUnifTest.cpp')],
    ['test_atomic_dimer', files('gpr/AtomicDimerTest.cpp')],
    ['test_ase_oracle_pipe', files('gpr/AseOraclePipeTest.cpp')],
    # test_dimer_integration registered separately below with extended timeout
    ['test_distfuncs', files('backend/DistributionFunctionsTest.cpp')],
    ['test_managers_io', files('managers/io/FileManagerTest.cpp')],
    ['test_readcon_loader', files('managers/io/ReadConLoaderTest.cpp')],
    ['test_eigenbackend', files('gpr/linalg/EigenBackendTest.cpp')],
    ['test_prior_free_inverse', files('gpr/ml/gp/PriorFreeInverseTest.cpp')],
    ['test_team_kernel_threads', files('gpr/linalg/TeamKernelThreadsTest.cpp')],
    ['test_phase_timers', files('gpr/ml/PhaseTimersTest.cpp')],
    [
        'test_covariance_equilibration',
        files('gpr/linalg/CovarianceEquilibrationTest.cpp'),
    ],
    [
        'test_symmetric_covariance_cholesky',
        files('gpr/ml/gp/SymmetricCovarianceCholeskyTest.cpp'),
    ],
    ['test_cutlass_gemm', files('gpr/linalg/CutlassGemmTest.cpp')],
    ['test_iterative_solver', files('gpr/linalg/IterativeSolverTest.cpp')],
    ['test_ozaki_scheme', files('gpr/linalg/OzakiSchemeTest.cpp')],
    ['test_ozaki_scheme_ii', files('gpr/linalg/OzakiSchemeIITest.cpp')],
    ['test_predict_product', files('gpr/linalg/PredictProductTest.cpp')],
    [
        'test_device_product_failure',
        files('gpr/linalg/DeviceProductFailureTest.cpp'),
    ],
    ['test_training_product', files('gpr/linalg/TrainingProductTest.cpp')],
    [
        'test_scheme_ii',
        files(
            'gpr/linalg/SchemeIITest.cpp',
            '../gpr/linalg/schemeii/TrainingProductAbi.cpp',
        ),
    ],
    ['test_rayleigh_ritz', files('gpr/linalg/RayleighRitzTest.cpp')],
    ['test_tile_cholesky', files('gpr/linalg/TileCholeskyTest.cpp')],
    ['test_lp64_limits', files('gpr/linalg/Lp64LimitsTest.cpp')],
    ['test_memory_budget', files('gpr/linalg/MemoryBudgetTest.cpp')],
    ['test_aoti_package_isa', files('gpr/potentials/AotiPackageIsaTest.cpp')],
    ['test_permutation_utils', files('gpr/PermutationUtilsTest.cpp')],
    ['test_probe_executor', files('gpr/linalg/ProbeExecutorTest.cpp')],
    ['test_mpi_communicator', files('gpr/linalg/MpiCommunicatorTest.cpp')],
    ['test_local_executor', files('gpr/linalg/LocalExecutorTest.cpp')],
    ['test_linop_krylov', files('gpr/linalg/linop/KrylovTest.cpp')],
    [
        'test_linop_structured_operators',
        files('gpr/linalg/linop/StructuredOperatorsTest.cpp'),
    ],
    [
        'test_cholesky_schur_tolerance',
        files('gpr/linalg/CholeskySchurToleranceTest.cpp'),
    ],
    [
        'test_stable_variance_review',
        files('gpr/linalg/StableVarianceReviewTest.cpp'),
    ],
    [
        'test_environment_kernel_work',
        files('gpr/covariance_functions/EnvironmentKernelWorkTest.cpp'),
    ],
    ['test_cusolver_eigh', files('gpr/linalg/CusolverEighTest.cpp')],
    ['test_two_stage_eigen', files('gpr/linalg/TwoStageEigenTest.cpp')],
    ['test_lapack_saddle_count', files('gpr/linalg/LapackSaddleCountTest.cpp')],
    ['test_arrowhead_eigen', files('gpr/linalg/ArrowheadEigenTest.cpp')],
    ['test_irc_driver', files('gpr/irc/IRCDriverTest.cpp')],
    [
        'test_hssvd_cholesky_agreement',
        files('gpr/ml/gp/HssvdCholeskyAgreementTest.cpp'),
    ],
    [
        'test_predictive_factor_hyperparameters',
        files('gpr/ml/gp/PredictiveFactorHyperparametersTest.cpp'),
    ],
    [
        'test_rigid_null_deflation',
        files('gpr/ml/gp/RigidNullDeflationTest.cpp'),
    ],
    [
        'test_loo_objective_backend',
        files('gpr/ml/gp/LooObjectiveBackendTest.cpp'),
    ],
    ['test_objective_backend', files('gpr/ml/gp/ObjectiveBackendTest.cpp')],
    ['test_nonfinite_jitter', files('gpr/ml/gp/NonFiniteJitterTest.cpp')],
    [
        'test_hssvd_training_row_nan',
        files('gpr/ml/gp/HssvdTrainingRowNanTest.cpp'),
    ],
    [
        'test_band_variance_resolved',
        files('gpr/neb/BandVarianceResolvedTest.cpp'),
    ],
    ['test_fp_contraction', files('gpr/FpContractionTest.cpp')],
    [
        'test_engine_potential',
        files('gpr/potentials/EnginePotentialTest.cpp'),
    ],
    [
        'test_engine_loader_abi',
        files('gpr/potentials/EngineLoaderAbiTest.cpp'),
    ],
]
if linalg_backend in ['eigen', 'cholmod', 'cusolver', 'stdpar']
    test_array += [
        [
            'test_dense_factor_operations',
            files('gpr/linalg/DenseFactorOperationsTest.cpp'),
        ],
    ]
endif
if linalg_backend == 'kokkos'
    test_array += [
        ['test_kokkos_backend', files('gpr/linalg/KokkosBackendTest.cpp')],
        ['test_kokkos_resident', files('gpr/linalg/KokkosResidentTest.cpp')],
        [
            'test_environment_kokkos_assembly',
            files('gpr/covariance_functions/EnvironmentKokkosAssemblyTest.cpp'),
        ],
        [
            'test_kokkos_host_factor',
            files('gpr/ml/gp/KokkosHostFactorTest.cpp'),
        ],
    ]
    kokkos_lifetime_source = files('gpr/linalg/KokkosLifetimeProbe.cpp')
    kokkos_lifetime_deps = [gpridge_dep]
    # nvcc does not pass -fPIE to the host compiler, and the linker makes a
    # position-independent executable: without it the device test objects
    # fail to link (R_X86_64_32S against .rodata).
    kokkos_test_cuda_args = gpridge_cuda_args + ['-Xcompiler=-fPIE']
    if kokkos_cuda
        kokkos_lifetime_source = files('gpr/linalg/KokkosLifetimeProbe.cu')
        kokkos_lifetime_deps = [
            gpridge_dep.partial_dependency(
                includes: true,
                link_args: true,
                links: true,
            ),
            eigen_dep,
        ] + kokkos_full_deps
    endif
    kokkos_lifetime_probe = executable(
        'test_kokkos_lifetime',
        kokkos_lifetime_source,
        dependencies: kokkos_lifetime_deps,
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
        cuda_args: kokkos_test_cuda_args,
        link_language: 'cpp',
    )
    test(
        'test_kokkos_lifetime',
        kokkos_lifetime_probe,
        env: test_env,
        timeout: 60,
    )
    kokkos_resident_lifetime_source = files(
        'gpr/linalg/KokkosResidentLifetimeProbe.cpp',
    )
    if kokkos_cuda
        kokkos_resident_lifetime_source = files(
            'gpr/linalg/KokkosResidentLifetimeProbe.cu',
        )
    endif
    kokkos_resident_lifetime_probe = executable(
        'test_kokkos_resident_lifetime',
        kokkos_resident_lifetime_source,
        dependencies: kokkos_lifetime_deps,
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
        cuda_args: kokkos_test_cuda_args,
        link_language: 'cpp',
    )
    test(
        'test_kokkos_resident_lifetime',
        kokkos_resident_lifetime_probe,
        env: test_env,
        timeout: 60,
    )
    kokkos_posterior_source = files(
        'gpr/linalg/KokkosPosteriorTest.cpp',
        'gpr/linalg/KokkosPow2ScaleTest.cpp',
        'gpr/linalg/KokkosJointKernelTest.cpp',
        'gpr/linalg/KokkosMolecularPosteriorTest.cpp',
    )
    if kokkos_cuda
        kokkos_posterior_source = files(
            'gpr/linalg/KokkosPosteriorTest.cu',
            'gpr/linalg/KokkosPow2ScaleTest.cu',
            'gpr/linalg/KokkosJointKernelTest.cu',
            'gpr/linalg/KokkosMolecularPosteriorTest.cu',
        )
    endif
    kokkos_posterior_test = executable(
        'test_kokkos_posterior',
        kokkos_posterior_source,
        dependencies: kokkos_lifetime_deps + [tile_gtest],
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
        cuda_args: kokkos_test_cuda_args,
        link_language: 'cpp',
    )
    test(
        'test_kokkos_posterior',
        kokkos_posterior_test,
        env: test_env,
        timeout: 120,
    )
    # glibc fills recycled allocations with this byte, so a refreshed
    # target view that was freed cannot reproduce the host objective.
    malloc_perturb_env = environment(test_thread_env)
    malloc_perturb_env.set('MALLOC_PERTURB_', '165')
    if conda_prefix != ''
        malloc_perturb_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
    endif
    if compiler_runtime_dir != ''
        malloc_perturb_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
    endif
    foreach _toolchain_libdir : toolchain_libdirs
        malloc_perturb_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
    endforeach
    test(
        'test_kokkos_posterior_malloc_perturb',
        kokkos_posterior_test,
        args: [
            '--gtest_filter=KokkosMolecularPosterior.RefreshedTargetsSurviveTheNextCondition',
        ],
        env: malloc_perturb_env,
        timeout: 60,
    )
    kokkos_resident_operation_source = files(
        'gpr/linalg/KokkosResidentOperationTest.cpp',
    )
    if kokkos_cuda
        kokkos_resident_operation_source = files(
            'gpr/linalg/KokkosResidentOperationTest.cu',
        )
    endif
    kokkos_resident_operation = executable(
        'test_kokkos_resident_operation',
        kokkos_resident_operation_source,
        dependencies: kokkos_lifetime_deps + [tile_gtest],
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
        cuda_args: kokkos_test_cuda_args + ['-DGPR_LINALG_KOKKOS'],
        link_language: 'cpp',
    )
    test(
        'test_kokkos_resident_operation',
        kokkos_resident_operation,
        env: test_env,
        timeout: 300,
    )
endif

if rgpot_rpc_enabled
    test_array += [
        [
            'test_gpr_params_oracle',
            files('gpr/potentials/GprParamsOracleTest.cpp'),
        ],
        [
            'test_engine_registry',
            files('gpr/potentials/EngineRegistryTest.cpp'),
        ],
        [
            'test_engine_parity',
            files('gpr/potentials/EngineParityTest.cpp'),
        ],
    ]
endif

# KernelInverseTest.cpp under a distributed backend gates four tests on
# GPR_LINALG_SCALAPACK and routes through distributed factor / solve /
# ordered_sum_bcast collectives. Those calls need an MPI launch
# (MPI_Init via DistributedState::initialize works at np=1 without
# mpiexec on most impls but the pattern across the rest of this file is
# explicit launch via mpiexec, and integration with the upstream multi-
# rank tests requires the same launcher). Under distributed backends the
# test is registered as an MPI-launched executable below; under every
# other backend it stays in the regular test_array.
if linalg_backend not in ['scalapack', 'slate']
    test_array += [
        ['test_kernel_inverse', files('gpr/linalg/KernelInverseTest.cpp')],
    ]
    fixed_order_coretype_exe = executable(
        'test_fixed_order_coretype',
        sources: files('gpr/linalg/FixedOrderCoretypeTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    _coretype_cmd = fixed_order_coretype_exe
    _coretype_args = []
    if (
        get_option('eigen_use_blas')
        and eigen_blas_rounding_pins.contains('test_fixed_order_coretype')
    )
        _coretype_cmd = find_program('python3')
        _coretype_args = eigen_blas_pin_skip_args
    endif
    test(
        'test_fixed_order_coretype',
        _coretype_cmd,
        args: _coretype_args,
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 300,
    )
endif

serial_eigen_guard_at_exit_exe = executable(
    'test_serial_eigen_guard_at_exit',
    sources: files('gpr/linalg/SerialEigenGuardAtExitTest.cpp'),
    dependencies: test_deps,
    include_directories: gpridge_incdirs,
    link_with: libgpridge,
    cpp_args: test_args,
    link_language: 'cpp',
)
test(
    'test_serial_eigen_guard_at_exit',
    serial_eigen_guard_at_exit_exe,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 60,
)

deterministic_ranks_threads_exe = executable(
    'test_deterministic_ranks_threads',
    sources: files('gpr/linalg/DeterministicRanksThreadsTest.cpp'),
    dependencies: test_deps,
    include_directories: gpridge_incdirs,
    link_with: libgpridge,
    cpp_args: test_args,
    link_language: 'cpp',
)
test(
    'test_deterministic_ranks_threads',
    deterministic_ranks_threads_exe,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 300,
    is_parallel: false,
)

if distributed_linalg_backend or get_option('use_mpi')
    wall_clock_mpiexec = find_program('mpiexec', 'mpirun', required: true)
    atomic_inducing_mpi_lock_scope = executable(
        'test_atomic_inducing_mpi_lock_scope',
        'gpr/ml/AtomicInducingPosteriorMpiLockScopeTest.cpp',
        dependencies: gpridge_dep,
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
    )
    test(
        'test_atomic_inducing_mpi_lock_scope_np2',
        wall_clock_mpiexec,
        args: [
            '-np',
            '2',
            '--oversubscribe',
            atomic_inducing_mpi_lock_scope,
        ],
        env: test_env,
        timeout: 90,
        is_parallel: false,
    )
    wall_clock_mpi_probe = executable(
        'test_wall_clock_mpi_probe',
        'gpr/neb/WallClockMpiProbe.cpp',
        dependencies: gpridge_dep,
        include_directories: gpridge_incdirs,
        cpp_args: test_args,
    )
    foreach wall_clock_case : ['early', 'skew']
        test(
            'test_wall_clock_' + wall_clock_case + '_np2',
            wall_clock_mpiexec,
            args: [
                '-np',
                '2',
                '--oversubscribe',
                wall_clock_mpi_probe,
                wall_clock_case,
            ],
            env: test_env,
            timeout: 60,
            is_parallel: false,
        )
    endforeach
endif

if linalg_backend in ['scalapack', 'slate']
    mpiexec = find_program('mpiexec', 'mpirun', required: true)
    mpi_thread_support_test = executable(
        'test_mpi_thread_support',
        'gpr/linalg/MpiThreadSupportTest.cpp',
        dependencies: gpridge_dep,
    )
    foreach mode : [
        'native',
        'distributed',
        'borrowed-native',
        'borrowed-distributed',
    ]
        foreach ranks : ['1', '4']
            test(
                'test_mpi_thread_support_' + mode + '_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    mpi_thread_support_test,
                    mode,
                ],
                env: test_env,
                timeout: 60,
            )
        endforeach
    endforeach
    canonical_triangular_test_exe = executable(
        'test_canonical_triangular',
        sources: files('gpr/linalg/CanonicalTriangularTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        # The serial reference uses the canonical Eigen operations. Its
        # templates stay private from application BLAS instantiations.
        cpp_args: canonical_tile_args + ['-fvisibility-inlines-hidden'],
        gnu_symbol_visibility: 'hidden',
        link_language: 'cpp',
    )
    foreach ranks : ['1', '2', '4']
        test(
            'test_canonical_triangular_np' + ranks,
            mpiexec,
            args: [
                '-np',
                ranks,
                '--oversubscribe',
                canonical_triangular_test_exe,
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 600,
        )
    endforeach
    # The exact kernels: Scheme II trailing and substitution products with
    # fixed-order panels, outer blocks of two or three tiles.
    exact_engines = {
        'fp64': 'scheme2:fp64',
        'int8': 'scheme2:int8:provider=builtin',
    }
    if get_option('scheme2_cuda')
        exact_engines += {
            'cuda': 'scheme2:int8:provider=cuda:device_min=0:library=' + scheme2_cuda_lib.full_path(),
        }
    endif
    foreach engine, spec : exact_engines
        foreach ranks : ['1', '2', '4']
            exact_env = environment(test_thread_env)
            if conda_prefix != ''
                exact_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
            endif
            if compiler_runtime_dir != ''
                exact_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
            endif
            foreach _toolchain_libdir : toolchain_libdirs
                exact_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
            endforeach
            exact_env.set('GPR_TRAINING_PRODUCT_LIB', spec)
            exact_env.set('GPR_SCHEME2_OUTER_WIDTH', '32')
            test(
                'test_canonical_triangular_scheme2_' + engine + '_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    canonical_triangular_test_exe,
                ],
                workdir: meson.project_source_root(),
                env: exact_env,
                depends: scheme2_cuda_lib,
                timeout: 600,
            )
        endforeach
    endforeach
    linalg_threads_test_exe = executable(
        'test_linalg_threads',
        sources: files('gpr/linalg/LinalgThreadsTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    test(
        'test_linalg_threads',
        linalg_threads_test_exe,
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 300,
    )
    foreach ranks : ['2', '4']
        test(
            'test_deterministic_ranks_threads_np' + ranks,
            mpiexec,
            args: [
                '-np',
                ranks,
                '--oversubscribe',
                deterministic_ranks_threads_exe,
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 1200,
            is_parallel: false,
        )
    endforeach
    test(
        'test_band_cmp_ranks_grids_threads',
        find_program('python3'),
        args: [
            files('gpr/linalg/test_band_cmp_ranks_grids_threads.py'),
            '--mpiexec',
            mpiexec.full_path(),
            '--test-bin',
            deterministic_ranks_threads_exe.full_path(),
            '--workdir',
            meson.project_source_root(),
        ],
        workdir: meson.project_source_root(),
        env: test_env,
        depends: deterministic_ranks_threads_exe,
        timeout: 2400,
        is_parallel: false,
    )
    scalapack_test_exe = executable(
        'test_scalapackbackend',
        sources: files('gpr/linalg/ScalapackBackendTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    test(
        'test_scalapackbackend',
        mpiexec,
        args: ['-np', '1', '--oversubscribe', scalapack_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )
    test(
        'test_scalapackbackend_np4',
        mpiexec,
        args: ['-np', '4', '--oversubscribe', scalapack_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 300,
        is_parallel: false,
    )
    test(
        'test_scalapackbackend_np6',
        mpiexec,
        args: ['-np', '6', '--oversubscribe', scalapack_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 300,
        is_parallel: false,
    )

    mpi_consistency_exe = executable(
        'test_scalapack_mpi_consistency',
        sources: files('gpr/ScalapackMPIConsistencyTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    test(
        'test_mpi_consistency_np1',
        mpiexec,
        args: ['-np', '1', '--oversubscribe', mpi_consistency_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )
    test(
        'test_mpi_consistency_np4',
        mpiexec,
        args: ['-np', '4', '--oversubscribe', mpi_consistency_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )
    test(
        'test_distributed_objective_np8',
        mpiexec,
        args: [
            '-np',
            '8',
            '--oversubscribe',
            mpi_consistency_exe,
            '--gtest_filter=DistributedObjectiveTest.*',
        ],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )

    scaling_test_exe = executable(
        'test_scalapack_scaling',
        sources: files('gpr/ScalapackScalingTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    test(
        'test_scaling_np1',
        mpiexec,
        args: ['-np', '1', '--oversubscribe', scaling_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 120,
    )
    test(
        'test_scaling_np4',
        mpiexec,
        args: ['-np', '4', '--oversubscribe', scaling_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 120,
    )

    # KernelInverseTest.cpp distributed tests for ScalapackPDPotrfInverse.
    # The tests gated on GPR_LINALG_SCALAPACK call pdpotrf / pdtrsm /
    # ordered_sum_bcast under the BLACS grid. The same executable is launched
    # twice:
    #   - np=1 pins the routing layer against DenseLLT to 1e-10 rel error
    #     on the kFixtureN = 200 PSD fixture (BLACS grid is 1x1, so pdpotrf
    #     and pdtrsm degenerate to serial LAPACK calls).
    #   - np=4 pins the genuine 2x2 BLACS grid path on the kFixtureNp4 = 256
    #     tile-aligned PSD fixture; cross-rank pdpotrf Schur updates and
    #     pdtrsm row/col propagation execute non-trivially. The
    #     MultiOperatorInterleavedNp4 case is the regression lock for owned
    #     distributed factors under real distribution.
    kernel_inverse_test_exe = executable(
        'test_scalapack_kernel_inverse',
        sources: files('gpr/linalg/KernelInverseTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    test(
        'test_scalapack_kernel_inverse',
        mpiexec,
        args: ['-np', '1', '--oversubscribe', kernel_inverse_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )
    test(
        'test_scalapack_kernel_inverse_np4',
        mpiexec,
        args: ['-np', '4', '--oversubscribe', kernel_inverse_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )

    # ProbeExecutor np=4 launch. Same source as the sequential
    # test_probe_executor in test_array, but launched under mpiexec so the
    # round-robin partition / Allreduce-SUM / OR-flag failure path can
    # actually exercise multi-rank dispatch. Tests 1 and 5 (local context)
    # also run on every rank harmlessly via MpiContext::local().
    probe_executor_test_exe = executable(
        'test_probe_executor_mpi',
        sources: files('gpr/linalg/ProbeExecutorTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    test(
        'test_probe_executor_mpi',
        mpiexec,
        args: ['-np', '4', '--oversubscribe', probe_executor_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )

    mpi_communicator_test_exe = executable(
        'test_mpi_communicator_np4',
        sources: files('gpr/linalg/MpiCommunicatorTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    test(
        'test_mpi_communicator_np4',
        mpiexec,
        args: ['-np', '4', '--oversubscribe', mpi_communicator_test_exe],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )

    distributed_index_test_exe = executable(
        'test_distributed_index_certificate',
        sources: files('gpr/neb/DistributedIndexCertificateTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    foreach ranks : ['1', '2', '4', '8']
        test(
            'test_distributed_index_certificate_np' + ranks,
            mpiexec,
            args: ['-np', ranks, '--oversubscribe', distributed_index_test_exe],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 180,
            is_parallel: false,
        )
    endforeach

    policy_mpi_test_exe = executable(
        'test_training_policy_mpi',
        sources: files('gpr/policy/PolicyMpiTest.cpp'),
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    foreach ranks : ['1', '2', '4']
        test(
            'test_training_policy_mpi_np' + ranks,
            mpiexec,
            args: ['-np', ranks, '--oversubscribe', policy_mpi_test_exe],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 180,
        )
    endforeach
    policy_mpi_py = find_program('python3', required: false)
    if policy_mpi_py.found()
        test(
            'test_training_policy_mpi_cross_ranks',
            policy_mpi_py,
            args: [
                meson.project_source_root() / 'scripts/verify_mpi_policy_bit_identity.py',
                mpiexec.full_path(),
                policy_mpi_test_exe.full_path(),
            ],
            depends: [policy_mpi_test_exe],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 240,
            is_parallel: false,
        )
    endif
endif

mpfr_dep = dependency('mpfr', required: false)
predict_residual_cpp_args = test_args
predict_residual_deps = []
if mpfr_dep.found()
    predict_residual_cpp_args += ['-DGPR_HAS_MPFR=1']
    predict_residual_deps += mpfr_dep
endif

predict_residual_gate = executable(
    'test_predict_residual_gate',
    'gpr/linalg/PredictProductResidualGate.cpp',
    include_directories: gpridge_incdirs,
    dependencies: predict_residual_deps + [gpridge_dep],
    cpp_args: predict_residual_cpp_args,
    link_language: 'cpp',
)
test(
    'test_predict_residual_gate',
    predict_residual_gate,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 60,
)

mpmath_probe = run_command(
    find_program('python3'),
    '-c',
    'import mpmath',
    check: false,
)
if mpmath_probe.returncode() == 0
    test(
        'test_predict_residual_mpmath',
        find_program('python3'),
        args: [
            files('gpr/linalg/predict_residual_mpmath.py'),
            predict_residual_gate,
        ],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 120,
    )
endif

# The SymPy derivation of the exact NLML Hessian-vector product runs under
# pytest. An interpreter without pytest or sympy leaves it out.
sympy_pytest_probe = run_command(
    find_program('python3'),
    '-c',
    'import pytest, sympy',
    check: false,
)
if sympy_pytest_probe.returncode() == 0
    test(
        'test_sympy_nlml_hvp',
        find_program('python3'),
        args: [
            '-m',
            'pytest',
            '--noconftest',
            meson.project_source_root() / 'python/tests/test_sympy_nlml_hvp.py',
        ],
        workdir: meson.project_source_root(),
        timeout: 60,
    )
endif

rgpot_engine_headers = rgpot_dep.partial_dependency(includes: true)
fake_engine = shared_library(
    'fake_engine',
    'gpr/potentials/FakeEngine.cpp',
    include_directories: gpridge_incdirs,
    # dlsym lives in libdl before glibc 2.34; --no-undefined needs it named.
    dependencies: [rgpot_engine_headers, dependency('dl', required: false)],
    install: false,
)
test_env.set('GPR_FAKE_ENGINE_LIBRARY', fake_engine.full_path())
test_env.set('GPR_ENGINE_LIBRARY', libgpr_engine.full_path())
product_probe = shared_library(
    'device_product_probe',
    'gpr/linalg/DeviceProductProbe.cpp',
    install: false,
)
test_env.set('GPR_TEST_PRODUCT_PROBE', product_probe.full_path())
engine_abi_probe = shared_library(
    'engine_abi_probe',
    'gpr/potentials/EngineAbiProbe.cpp',
    include_directories: gpridge_incdirs,
    dependencies: rgpot_engine_headers,
    install: false,
)
engine_abi_legacy = shared_library(
    'engine_abi_legacy',
    'gpr/potentials/EngineAbiLegacy.cpp',
    include_directories: gpridge_incdirs,
    dependencies: rgpot_engine_headers,
    install: false,
)
test_env.set('GPR_ENGINE_PROBE_LIBRARY', engine_abi_probe.full_path())
test_env.set('GPR_ENGINE_LEGACY_LIBRARY', engine_abi_legacy.full_path())
engine_abi_stamp_test = executable(
    'test_engine_abi_stamp',
    'gpr/potentials/EngineAbiStampTest.cpp',
    dependencies: [
        rgpot_dep,
        cpp_compiler.find_library('dl', required: false),
    ],
    cpp_args: test_args,
)
engine_abi_stamp_paths = []
foreach engine : engine_abi_stamp_libraries
    engine_abi_stamp_paths += engine.full_path()
endforeach
test(
    'test_engine_abi_stamp',
    engine_abi_stamp_test,
    args: engine_abi_stamp_paths,
    depends: engine_abi_stamp_libraries,
    env: test_env,
)
test(
    'test_all_engine_abi_stamps',
    find_program('python3'),
    args: [
        files('gpr/potentials/check_engine_abi_stamps.py'),
        '--checker',
        engine_abi_stamp_test.full_path(),
        meson.project_build_root(),
        find_program('nm').full_path(),
        rgpot_engine_abi_header,
    ],
    depends: [engine_abi_stamp_test] + engine_abi_stamp_libraries,
    env: test_env,
    timeout: 120,
)
if not is_disabler(cpmd_engine_lib)
    rgpot_host_loader_manifest = wrap_sources['rgpot'] / 'rgpot-core/Cargo.toml'
    rgpot_host_loader_test = 'configured_external_engine_passes_the_abi_check'
    rgpot_host_loader_env = environment(test_thread_env)
    # Only the test executable gets these directories. cargo compiles C++ first,
    # and a system clang++ that finds the LLVM library of conda does not start.
    rgpot_host_loader_libdirs = toolchain_libdirs
    if conda_prefix != ''
        rgpot_host_loader_libdirs += [conda_prefix / 'lib']
    endif
    if rgpot_host_loader_libdirs.length() > 0
        rgpot_host_loader_env.set(
            'GPR_TEST_LIBRARY_PATH',
            ':'.join(rgpot_host_loader_libdirs),
        )
    endif
    rgpot_host_loader_env.set(
        'CARGO_TARGET_DIR',
        meson.project_build_root() / 'rgpot-host-loader-target',
    )
    rgpot_host_loader_env.set(
        'RGPOT_TEST_ENGINE',
        cpmd_engine_lib.full_path(),
    )
    if sanitizer_runtime_preload.length() > 0
        rgpot_host_loader_env.set(
            'GPR_SANITIZER_PRELOAD',
            ':'.join(sanitizer_runtime_preload),
        )
    endif
    # rgpot marks the test #[ignore], so only --ignored runs it.
    test(
        'test_cpmd_rgpot_host_loader',
        find_program('python3'),
        args: [
            files('gpr/potentials/run_one_cargo_test.py'),
            rgpot_host_loader_test,
            find_program('cargo').full_path(),
            'test',
            '--locked',
            '--manifest-path',
            rgpot_host_loader_manifest,
            '--features',
            'engine',
            '--test',
            'engine',
            rgpot_host_loader_test,
            '--',
            '--exact',
            '--ignored',
        ],
        depends: cpmd_engine_lib,
        env: rgpot_host_loader_env,
        timeout: 300,
    )
endif
foreach test : test_array
    runtime_dependencies = []
    # Built with the executable. A named meson compile of that target,
    # followed by meson test --no-rebuild, still has the libraries.
    exe_depends = []
    if test.get(0) in [
        'test_gpr_params_oracle',
        'test_gpr_engine_loader_contract',
    ]
        runtime_dependencies += libgpr_engine
    elif test.get(0) in ['test_engine_potential', 'test_engine_registry']
        runtime_dependencies += fake_engine
    elif test.get(0) == 'test_device_product_failure'
        runtime_dependencies += product_probe
    elif test.get(0) == 'test_engine_loader_abi'
        runtime_dependencies += [engine_abi_probe, engine_abi_legacy]
    endif
    if test.get(0) == 'test_rgpot_factory'
        # Morse loads liblinkcell from the directory of librgpot.
        exe_depends += rgpot_neighbour_link_depends
    endif
    build_options = test.get(0) in optimized_tests ? ['optimization=2'] : []
    test_executable = executable(
        test.get(0),
        sources: [test.get(1)],
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_args: test.get(0) in quadmath_link_targets ? ['-lquadmath'] : [],
        link_language: 'cpp',
        link_depends: exe_depends,
        override_options: build_options,
    )
    # Suites that run whole searches take 11 to 14 s alone and exceed meson's
    # 30 s default when other tests share the machine.
    # The engine tests also run the MKL and oneDNN INT8 providers when the
    # build names them.
    if test.get(0) == 'test_scheme_ii' and (
        get_option('mkl_libdir') != ''
        or get_option('onednn_library') != ''
    )
        provider_env = environment(test_thread_env)
        if conda_prefix != ''
            provider_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
        endif
        if compiler_runtime_dir != ''
            provider_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
        endif
        foreach _toolchain_libdir : toolchain_libdirs
            provider_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
        endforeach
        provider_depends = []
        if get_option('mkl_libdir') != ''
            provider_env.set('GPR_SCHEME2_MKL', scheme2_mkl_shim.full_path())
            provider_depends += scheme2_mkl_shim
        endif
        if get_option('onednn_library') != ''
            provider_env.set('GPR_SCHEME2_ONEDNN', get_option('onednn_library'))
        endif
        test(
            'test_scheme_ii_providers',
            test_executable,
            workdir: meson.project_source_root(),
            env: provider_env,
            depends: provider_depends,
            timeout: 120,
        )
    endif
    # The engine tests on the GPU: every engine check, CRT included, with
    # the CUDA provider next to the CPU engines it must match bit for bit.
    if test.get(0) == 'test_scheme_ii' and get_option('scheme2_cuda')
        cuda_env = environment(test_thread_env)
        if conda_prefix != ''
            cuda_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
        endif
        if compiler_runtime_dir != ''
            cuda_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
        endif
        foreach _toolchain_libdir : toolchain_libdirs
            cuda_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
        endforeach
        cuda_env.set('GPR_SCHEME2_CUDA', scheme2_cuda_lib.full_path())
        test(
            'test_scheme_ii_cuda',
            test_executable,
            workdir: meson.project_source_root(),
            env: cuda_env,
            depends: scheme2_cuda_lib,
            timeout: 300,
        )
    endif
    gtest_args = []
    test_case_env = test_env
    test_case_depends = runtime_dependencies
    _case_cmd = test_executable
    _case_args = gtest_args
    if (
        get_option('eigen_use_blas')
        and eigen_blas_rounding_pins.contains(test.get(0))
    )
        _case_cmd = find_program('python3')
        _case_args = eigen_blas_pin_skip_args
    endif
    if test.get(0) == 'test_capi_harmonic_prefactor'
        _case_timeout = 600
    elif test.get(0) == 'test_internal_coordinates'
        # Retractions of a thousand coordinates: 3 s optimized, 59 s under the
        # ASan and UBSan job, 409 to 883 s without optimization under gcov,
        # whose job multiplies this limit by 20.
        _case_timeout = unoptimized_build ? 150 : 60
    elif test.get(0) in [
        'test_gpneb',
        'test_capi_hssvd_neb',
        'test_atomic_dimer',
        'test_team_kernel_threads',
        'test_rff_feature_selection',
        'test_vibrational_index_path',
        'test_hssvd_cholesky_agreement',
        # 25 to 71 s each under the ASan and UBSan job.
        'test_free_energy_surrogate',
        'test_free_energy_rate',
        'test_capi_fes',
        'test_cholesky_schur_tolerance',
        # Multi-start marginal likelihood fits on a few hundred rows.
        'test_scalar_surrogate',
        # Batch proposals that refit the hyperparameters every round.
        'test_parameter_search',
        'test_capi_scalar_surrogate',
        # Small-matrix GP fits take 20 to 55 s under GPU contention.
        'test_capi_bq',
        'test_capi_bq_coverage',
        'test_capi_bq_wrapper',
        'test_bayesian_quadrature_kernel',
        'test_bayesian_quadrature_calibration',
        'test_bayesian_quadrature_bounds',
        'test_bayesian_quadrature_convergence',
        'test_bayesian_quadrature_measures',
        'test_bayesian_quadrature_hyper_state',
        'test_objective_backend',
    ]
        _case_timeout = 300
    else
        _case_timeout = 30
    endif
    test(
        test.get(0),
        _case_cmd,
        args: _case_args,
        workdir: meson.project_source_root(),
        env: test_case_env,
        depends: test_case_depends,
        timeout: _case_timeout,
    )
    if test.get(0) == 'test_atomic_inducing' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        foreach ranks : ['2', '4']
            test(
                'test_atomic_inducing_np' + ranks,
                mpiexec,
                args: ['-np', ranks, '--oversubscribe', test_executable],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 120,
            )
        endforeach
    endif
    # The training-product suite once per CPU Scheme II engine in process
    # and once through the v1 C ABI library.
    if test.get(0) == 'test_training_product'
        scheme2_product_runs = {
            'fp64': 'scheme2:fp64',
            'int8_builtin': 'scheme2:int8:provider=builtin',
            'abi': libgpr_scheme2_product.full_path(),
        }
        if get_option('scheme2_cuda')
            scheme2_product_runs += {
                'cuda': 'scheme2:int8:provider=cuda:device_min=0:library=' + scheme2_cuda_lib.full_path(),
            }
        endif
        foreach suffix, selection : scheme2_product_runs
            scheme2_env = environment(test_thread_env)
            if conda_prefix != ''
                scheme2_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
            endif
            if compiler_runtime_dir != ''
                scheme2_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
            endif
            foreach _toolchain_libdir : toolchain_libdirs
                scheme2_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
            endforeach
            scheme2_env.set('GPR_TRAINING_PRODUCT_LIB', selection)
            scheme2_env.set('GPR_SCHEME2', 'scheme2:int8:provider=builtin')
            test(
                'test_training_product_scheme2_' + suffix,
                test_executable,
                workdir: meson.project_source_root(),
                env: scheme2_env,
                depends: [libgpr_scheme2_product, scheme2_cuda_lib],
                timeout: 60,
            )
        endforeach
    endif
    if test.get(0) == 'test_gpneb' and linalg_backend in ['scalapack', 'slate']
        test(
            'test_gpneb_model_lease_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                test_executable,
                '--gtest_filter=GPNEBTest.AtomicGpOieUsesOneGlobalPosteriorWithoutLocalCharts:GPNEBTest.AtomicSelectionPreservesImageRowsAndInvalidatesTrustIdentity:GPNEBTest.AtomicLeaseRestoresParametersAndReconditionsTheRetainedRows:GPNEBTest.IntegratedLeaseConditionsCanonicalGlobalRows:GPNEBTest.ImageLeaseSharesHyperparameterWeightsAcrossDimerHandback:GPNEBTest.ModelLeaseRestoresPhysicalPosteriorAfterBurstRefit:GPNEBTest.ModelLeaseRebuildsHyperparameterPosteriorAfterBurstRefit:GPNEBTest.ModelLeaseRestoresActiveCorrectionAfterBurstRefit:GPNEBTest.ModelLeaseRestoresLengthScaleGroups:GPNEBTest.ImageLeaseInheritsLengthScalePolicyWithoutThetaChange:GPNEBTest.ImageLeaseInheritsPhysicalFrameWithoutThetaChange:GPNEBTest.HssvdImageLeaseRetainsActivePosteriorAcrossOwnerSwitches:GPNEBTest.ImageLeaseResynchronizesGlobalParametersChangedDuringBurst:OCINEBControllerTest.MmfHandbackReportsMaximumAtomicForce:OCINEBControllerTest.MmfHarvestIncludesReplacedSeedRows:OCINEBControllerTest.MmfHarvestIncludesCorrectedForceAtRetainedGeometry:OCINEBControllerTest.MmfHarvestPreservesAbsoluteEnergies:GPNEBTest.RepeatedImageMeasurementUpdatesEverySelectedPosterior:GPNEBTest.RepeatedGlobalMeasurementUpdatesSelectedImageTargets',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
            is_parallel: false,
        )
    endif
    if test.get(0) == 'test_potential_collective_failure' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        test(
            'test_potential_collective_failure_np4',
            mpiexec,
            args: ['-np', '4', '--oversubscribe', test_executable],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 30,
        )
    endif
    if test.get(0) == 'test_gpneb_oie_consensus' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        test(
            'test_gpneb_oie_consensus_np4',
            mpiexec,
            args: ['-np', '4', '--oversubscribe', test_executable],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
    endif
    if test.get(0) == 'test_oracle_batch' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        foreach ranks : ['2', '4']
            test(
                'test_oracle_batch_np' + ranks,
                mpiexec,
                args: ['-np', ranks, '--oversubscribe', test_executable],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 60,
            )
        endforeach
    endif
    if test.get(0) == 'test_hssvd_cholesky_agreement' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        test(
            'test_hssvd_posterior_np4',
            mpiexec,
            args: ['-np', '4', '--oversubscribe', test_executable],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
        foreach ranks : ['1', '2']
            test(
                'test_stable_laplace_variance_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    test_executable,
                    '--gtest_filter=*StableLaplaceVarianceRaisesOnEveryRank',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 60,
            )
        endforeach
    endif
    if test.get(0) == 'test_cholesky_schur_tolerance' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        foreach ranks : ['2', '3']
            test(
                'test_cholesky_schur_tolerance_np' + ranks,
                mpiexec,
                args: ['-np', ranks, '--oversubscribe', test_executable],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 120,
            )
        endforeach
    endif
    if test.get(0) == 'test_atomic_dimer' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        foreach ranks : ['2', '4']
            test(
                'test_dimer_escape_collectives_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    test_executable,
                    '--gtest_filter=AtomicDimerTest.MeasuredEscape*EveryRank',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 30,
            )
        endforeach
        foreach ranks : ['2', '4']
            test(
                'test_dimer_refit_decisions_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    test_executable,
                    '--gtest_filter=AtomicDimerTest.Refit*EveryRank',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 120,
            )
        endforeach
        test(
            'test_dimer_curvature_covariance_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                test_executable,
                '--gtest_filter=AtomicDimerTest.CurvatureUncertaintyUsesJointCovariance',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
            is_parallel: false,
        )
        test(
            'test_dimer_weak_continuation_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                test_executable,
                '--gtest_filter=AtomicDimerTest.WeakModeRestartMovesTheStartAlongTheMode:AtomicDimerTest.WeakNegativeRestartRequiresMeasuredIndexRecovery',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
        test(
            'test_dimer_recovery_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                test_executable,
                '--gtest_filter=AtomicDimerTest.AnalyticCholeskyRefinementOmitsContourVariance:AtomicDimerTest.AnalyticActiveRefinementOmitsContourVariance:AtomicDimerTest.AnalyticCholeskySpectrumSurvivesAlignedStencil:AtomicDimerTest.AnalyticActiveSpectrumSurvivesAlignedStencil:AtomicDimerTest.FlatResidualCurvatureContradictionRefitsTheFullModel:AtomicDimerTest.PhaseCurvatureContradictionRefitsTheFullModel:AtomicDimerTest.IdenticalSuppliedMidpointRetainsFittedModel:AtomicDimerTest.IdenticalOracleMidpointRetainsFittedModel:AtomicDimerTest.ObservationBroadcastRetainsFittedRows:AtomicDimerTest.HigherIndexCannotConvergeAfterOneRecoveryStep:AtomicDimerTest.ForceQuietStartCannotBypassHigherIndexRecovery:AtomicDimerTest.PositiveGpSecondModeDoesNotSkipMeasuredCurvature:AtomicDimerTest.PositiveRitzPairCannotHideNegativeComplement:AtomicDimerTest.ResolvedNegativeRitzPairEscapesAnUnresolvedFullStencil:AtomicDimerTest.UnresolvedComplementCannotRequestAnEscape:AtomicDimerTest.MeasuredIndexEscapeReanchorsItsTrustRegion:AtomicDimerTest.MeasuredNegativeModeEscapeUsesOracleAcceptance:AtomicDimerTest.WeakNegativeModelComplement*:AtomicDimerTest.TransportedRitzPairKeepsItsComponentwiseError:AtomicDimerTest.CenteredIndexSpectrumResolvesCubicAxisCoupling:AtomicDimerTest.HigherIndexEscapeBacktracksUntilMeasuredEnergyDecreases:AtomicDimerTest.MeasuredNegativeSubspaceStopsComplementAcquisition:AtomicDimerTest.MeasuredPositiveSubspaceStillAcquiresWholeComplement:AtomicDimerTest.MeasuredRitzResidualFindsCoupledNegativeComplement:AtomicDimerTest.RefinedPositiveComplementResolvesAnisotropicError:AtomicDimerTest.FiniteForceIndexUsesTheInputMassMetric:AtomicDimerTest.UnstableDirectionsAreRemeasuredBeforeRepeatingAnEscape:AtomicDimerTest.TransportedDirectionsCannotCertifyTheUnmeasuredComplement:AtomicDimerTest.FullStencilPrecheck*:AtomicDimerTest.SoftSecondModeRefinement*',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
            is_parallel: false,
        )
    endif
    if test.get(0) == 'test_conditioned_kernel_projection' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        test(
            'test_conditioned_kernel_projection_np4',
            mpiexec,
            args: ['-np', '4', '--oversubscribe', test_executable],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
    endif
    if test.get(0) == 'test_far_field_kernel' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        test(
            'test_far_field_kernel_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                test_executable,
                '--gtest_filter=FarFieldKernel.StreamedTrainingGeometryMatchesTheObservationKernel:FarFieldKernel.FitGeometryTracksTheRadiusAndExpansionReference:FarFieldKernel.ChangedRadiusOrReferenceRebuildsTheTrainingFactor:FarFieldKernel.DistributedSubsetDistancesUseTheExpansionFeatures',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
    endif
    if test.get(0) == 'test_geodesic_heat_energy_force_kernel' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        foreach ranks : ['1', '4']
            test(
                'test_composed_kernel_np' + ranks,
                mpiexec,
                args: ['-np', ranks, '--oversubscribe', test_executable],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 60,
                is_parallel: false,
            )
        endforeach
    endif
endforeach

# A real CP2K single point through the cp2k engine arm. The shim and CP2K's
# data directory come from the caller's environment (CP2KC_LIBRARY or
# RGPOT_CP2K_ENGINE, and CP2K_DATA_DIR).
if get_option('use_cp2k').enabled()
    test(
        'test_cp2k_engine',
        executable(
            'test_cp2k_engine',
            sources: files('gpr/potentials/Cp2kEngineTest.cpp'),
            dependencies: test_deps,
            include_directories: gpridge_incdirs,
            link_with: libgpridge,
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: {'GPR_CP2K_ENGINE': cp2k_engine_lib.full_path()},
        depends: cp2k_engine_lib,
        timeout: 1800,
        suite: 'cp2k',
    )
endif

training_policy_test = executable(
    'test_training_policy',
    files(
        'gpr/policy/TrainingPolicyTest.cpp',
        'gpr/policy/PolicyCacheTest.cpp',
    ),
    dependencies: test_deps,
    include_directories: gpridge_incdirs,
    link_with: libgpridge,
    cpp_args: test_args,
    link_language: 'cpp',
)
training_policy_args = []
test(
    'test_training_policy',
    training_policy_test,
    args: training_policy_args,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 180,
)

py_meson_runner = meson.project_source_root() / 'scripts/run_python_with_build_package.py'
if get_option('with_python')
    test(
        'test_training_policy_python',
        py,
        args: [
            py_meson_runner,
            '--build-dir',
            meson.project_build_root(),
            '--source-dir',
            meson.project_source_root(),
            '--require-extension',
            '--',
            '@PYTHON@',
            '-m',
            'pytest',
            meson.project_source_root() / 'python/tests/test_training_policy.py',
        ],
        depends: [libgpridge, gpr_py_core],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 180,
    )
    test(
        'test_seed_refusal_python',
        py,
        args: [
            py_meson_runner,
            '--build-dir',
            meson.project_build_root(),
            '--source-dir',
            meson.project_source_root(),
            '--require-extension',
            '--',
            '@PYTHON@',
            '-m',
            'pytest',
            meson.project_source_root() / 'python/tests/test_seed_refusal.py',
        ],
        depends: [libgpridge, gpr_py_core],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 180,
    )
    test(
        'test_pack_band_seed_kernel_python',
        py,
        args: [
            py_meson_runner,
            '--build-dir',
            meson.project_build_root(),
            '--source-dir',
            meson.project_source_root(),
            '--require-extension',
            '--',
            '@PYTHON@',
            '-m',
            'pytest',
            meson.project_source_root() / 'python/tests/test_pack_band_seed_kernel.py',
        ],
        depends: [libgpridge, gpr_py_core],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 60,
    )
else
    py3_prog = find_program('python3', required: false)
    if py3_prog.found()
        test(
            'test_training_policy_python',
            py3_prog,
            args: [
                py_meson_runner,
                '--build-dir',
                meson.project_build_root(),
                '--source-dir',
                meson.project_source_root(),
                '--',
                '@PYTHON@',
                '-m',
                'pytest',
                meson.project_source_root() / 'python/tests/test_training_policy.py',
            ],
            depends: [libgpridge],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 180,
        )
    endif
endif

nlml_hvp_test = executable(
    'test_nlml_hessian_vector',
    files('gpr/ml/NlmlHessianVectorTest.cpp'),
    dependencies: test_deps,
    include_directories: gpridge_incdirs,
    link_with: libgpridge,
    cpp_args: test_args,
    link_language: 'cpp',
)
test(
    'test_nlml_hessian_vector',
    nlml_hvp_test,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 180,
)

incremental_append_test = executable(
    'test_incremental_append',
    files('gpr/ml/IncrementalAppendProbeTest.cpp'),
    dependencies: test_deps,
    include_directories: gpridge_incdirs,
    link_with: libgpridge,
    cpp_args: test_args,
    link_language: 'cpp',
)
test(
    'test_incremental_append',
    incremental_append_test,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 60,
)

output_offset_test = executable(
    'test_output_offset_invariance',
    files('gpr/ml/OutputOffsetInvarianceTest.cpp'),
    dependencies: test_deps,
    include_directories: gpridge_incdirs,
    link_with: libgpridge,
    cpp_args: test_args,
    link_language: 'cpp',
)
test(
    'test_output_offset_invariance',
    output_offset_test,
    workdir: meson.project_source_root(),
    env: test_env,
    timeout: 60,
)

# Tests that run full GP/TP optimization (slow in debug, need extended timeout)
ase_slow_tests = []
if ase_python.found()
    ase_slow_tests += [
        ['test_dimer_pentamer_calls', files('gpr/DimerPentamerCallsTest.cpp')],
    ]
endif
foreach slow_test : [
    [
        'test_gpr',
        files(
            'gpr/ml/GaussianProcessRegressionTest.cpp',
            'gpr/numerics/PortableMathTest.cpp',
            'gpr/ml/QuadraticEvidenceTest.cpp',
        ),
    ],
    ['test_scg', files('gpr/ml/SCGTest.cpp')],
    ['test_dimer_integration', files('gpr/DimerIntegrationTest.cpp')],
    ['test_solid_state_search', files('gpr/neb/SolidStateSearchTest.cpp')],
    [
        'test_ci_index_certificate',
        files('gpr/neb/ClimbingImageIndexCertificateTest.cpp'),
    ],
    ['test_gpminimizer', files('gpr/optimization/GPMinimizerTest.cpp')],
    ['test_thread_scaling', files('gpr/ml/ThreadScalingIntegrationTest.cpp')],
] + ase_slow_tests
    slow_executable = executable(
        slow_test.get(0),
        sources: [slow_test.get(1)],
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    )
    slow_test_args = []
    _slow_cmd = slow_executable
    _slow_args = slow_test_args
    if (
        get_option('eigen_use_blas')
        and eigen_blas_rounding_pins.contains(slow_test.get(0))
    )
        _slow_cmd = find_program('python3')
        _slow_args = eigen_blas_pin_skip_args
    endif
    test(
        slow_test.get(0),
        _slow_cmd,
        args: _slow_args,
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 600,
    )
    # The index escape certifies at two BLAS threads as well as one, so
    # the same binary runs again with that pool.
    if slow_test.get(0) == 'test_ci_index_certificate'
        ci_two_threads = environment(test_thread_env)
        ci_two_threads.set('OPENBLAS_NUM_THREADS', '2')
        ci_two_threads.set('OMP_NUM_THREADS', '2')
        if conda_prefix != ''
            ci_two_threads.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
        endif
        if compiler_runtime_dir != ''
            ci_two_threads.prepend(
                'LD_LIBRARY_PATH',
                compiler_runtime_dir,
            )
        endif
        foreach _toolchain_libdir : toolchain_libdirs
            ci_two_threads.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
        endforeach
        test(
            'test_ci_index_certificate_2threads',
            slow_executable,
            workdir: meson.project_source_root(),
            env: ci_two_threads,
            timeout: 600,
        )
    endif
    if slow_test.get(0) == 'test_gpr' and linalg_backend in [
        'scalapack',
        'slate',
    ]
        test(
            'test_profile_split_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                slow_executable,
                '--gtest_filter=GaussianProcessRegressionTest.ProfileSplitIncludesInverseWithoutChangingObjective',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
        test(
            'test_objective_validity_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                slow_executable,
                '--gtest_filter=GaussianProcessRegressionTest.GeometryObjectiveRejectsRankLocalNonFiniteEnergyCollectively',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
        test(
            'test_directional_geometry_np4',
            mpiexec,
            args: [
                '-np',
                '4',
                '--oversubscribe',
                slow_executable,
                '--gtest_filter=GaussianProcessRegressionTest.StreamedDirectionalGeometryBuildsOnlyOwnedBlocks:GaussianProcessRegressionTest.DirectionalGeometryFailureIsCollectiveAndRecoverable',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
        foreach ranks : ['2', '4']
            test(
                'test_band_influence_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    slow_executable,
                    '--gtest_filter=GaussianProcessRegressionTest.StreamedBandInfluenceMatchesIndependentObservationRemoval:GaussianProcessRegressionTest.CollectiveBandInfluenceMatchesRankLocalValues',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 120,
            )
        endforeach
        foreach ranks : ['1', '2', '4', '8']
            test(
                'test_active_posterior_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    slow_executable,
                    '--gtest_filter=ActivePosteriorTest.*',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 60,
                is_parallel: false,
            )
            test(
                'test_training_quadratic_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    slow_executable,
                    '--gtest_filter=SexpatTrainingQuadraticTest.*:GaussianProcessRegressionTest.TrainingGradientAlphaK*',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 60,
            )
            test(
                'test_gp_covariance_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    slow_executable,
                    '--gtest_filter=GaussianProcessRegressionTest.ConfiguredNugget*:GaussianProcessRegressionTest.DirectionalCurvature*',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 60,
            )
            test(
                'test_subset_covariance_np' + ranks,
                mpiexec,
                args: [
                    '-np',
                    ranks,
                    '--oversubscribe',
                    slow_executable,
                    '--gtest_filter=GaussianProcessRegressionTest.SubsetVarianceBoundsTheFullPosterior:GaussianProcessRegressionTest.SubsetFactorsMatchFreshModelsAndPreserveTheBackground:GaussianProcessRegressionTest.SubsetVarianceUsesTheRegularizedPrincipalCovariance:GaussianProcessRegressionTest.SubsetCovariancePreservesComposedKernelsAcrossBackendTiles:GaussianProcessRegressionTest.FunctionalVarianceUsesTheConfiguredObservationSubset',
                ],
                workdir: meson.project_source_root(),
                env: test_env,
                timeout: 60,
                is_parallel: false,
            )
        endforeach
    endif

endforeach

if get_option('use_highway').allowed() and hwy_dep.found()
    foreach hwy_test : [
        ['test_gradient_hwy', files('gpr/auxiliary/GradientHwyTest.cpp')],
        ['test_distance_hwy', files('gpr/auxiliary/DistanceHwyTest.cpp')],
    ]
        test(
            hwy_test.get(0),
            executable(
                hwy_test.get(0),
                sources: [hwy_test.get(1)],
                dependencies: test_deps,
                include_directories: gpridge_incdirs,
                link_with: libgpridge,
                cpp_args: test_args,
                link_language: 'cpp',
            ),
            workdir: meson.project_source_root(),
            env: test_env,
        )
    endforeach
endif

# gprn endpoint pre-assignment helper. Compiles the IRAAlign sources
# directly; when with_ira=false the helper compiles without WITH_IRA
# and the tests skip themselves at runtime.
test(
    'test_ira_align',
    executable(
        'test_ira_align',
        sources: [files('gpr/auxiliary/IRAAlignTest.cpp')] + ira_align_sources,
        dependencies: [test_deps] + ira_align_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args + ira_align_args,
        link_language: 'cpp',
        build_rpath: ira_libdir_used,
    ),
    workdir: meson.project_source_root(),
    env: test_env,
)

test(
    'test_rgpot_wrapper',
    executable(
        'test_rgpot_wrapper',
        sources: [files('gpr/potentials/RgpotWrapperTest.cpp')],
        dependencies: test_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    ),
    workdir: meson.project_source_root(),
    env: test_env,
)

# HS-SVD 1D core gate (#84): carries its OWN main() (return 0/1), so it uses
# gpridge_deps -- NOT test_deps -- to avoid linking a second gtest_main.
test(
    'test_stable_basis',
    executable(
        'test_stable_basis',
        sources: [files('gpr/ml/gp/StableBasisTest.cpp')],
        dependencies: gpridge_deps,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
        cpp_args: test_args,
        link_language: 'cpp',
    ),
    workdir: meson.project_source_root(),
    env: test_env,
)

# HS-SVD ND gates (#87/#88): Catch2 (Catch2WithMain provides main); pins the
# production-regime kernel match (eps = 1/l + descriptor standardization), the
# randomized range finder reproducing the dense SVD factor, and the stable
# posterior variance oracles.
catch2_dep = dependency(
    'Catch2',
    method: 'cmake',
    modules: ['Catch2::Catch2WithMain'],
    required: false,
)
if catch2_dep.found()
    # mpmath belongs to test_stable_basis_nd. test_lowrank_solve does not
    # use it. Without the module, configure still registers the test and
    # says so; the test then runs and fails because GPR_MPMATH_PYTHON is
    # unset. It is not skipped. The interpreter path is set above, from
    # mpmath_python.full_path(), for both GPR_MPMATH_PYTHON and
    # GPR_TEST_PYTHON.
    if not mpmath_python.found()
        warning(
            'test_stable_basis_nd needs a Python 3 with the mpmath module. ' + 'None was found, so GPR_MPMATH_PYTHON is unset and that test will fail.',
        )
    endif
    test(
        'test_stable_basis_nd',
        executable(
            'test_stable_basis_nd',
            sources: [files('gpr/ml/gp/StableBasisNDTest.cpp')],
            dependencies: [gpridge_deps, catch2_dep],
            include_directories: gpridge_incdirs,
            link_with: libgpridge,
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: stable_basis_nd_env,
        timeout: unoptimized_build ? 600 : 300,
    )
    test(
        'test_lowrank_solve',
        executable(
            'test_lowrank_solve',
            sources: [files('gpr/ml/gp/LowRankSolveTest.cpp')],
            dependencies: [gpridge_deps, catch2_dep],
            include_directories: gpridge_incdirs,
            link_with: libgpridge,
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: test_env,
    )
endif

if get_option('use_hdf5')
    test(
        'test_h5_dump',
        executable(
            'test_h5_dump',
            files('managers/io/H5DumpTest.cpp'),
            dependencies: test_deps,
            include_directories: gpridge_incdirs,
            link_with: libgpridge,
            cpp_args: test_args,
        ),
        workdir: meson.project_source_root(),
        env: test_env,
    )
endif

if get_option('use_capnp')
    test(
        'test_older_unified_params_fixture',
        find_program('bash'),
        args: [
            files('data/check_older_unified_params_fixture.sh'),
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_capnp_params',
        executable(
            'test_capnp_params',
            # Both generated headers are includes of this TU. Listing them
            # makes a parallel build wait until capnpc has written them.
            # param_capnp supplies the schema blob for Prior accessors. A
            # shared capnp_fileloader does not re-export it.
            sources: [
                files('managers/io/CapnpParamsTest.cpp'),
                gen_capnp[1],
                gen_capnp_unified[1],
            ],
            dependencies: [test_deps, capnp_rpc_dep],
            include_directories: gpridge_incdirs,
            link_with: [libgpridge, capnp_fileloader, param_capnp],
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: test_env,
    )
    test(
        'test_capnp_neb_loader',
        executable(
            'test_capnp_neb_loader',
            # gen_capnp_unified[1] = params.capnp.h: a source-list entry so meson
            # generates the unified-schema header before this TU (which includes
            # it) compiles. Only the header is listed; the .c++ is compiled once
            # in param_capnp (linked transitively via capnp_fileloader).
            sources: [
                files('managers/io/CapnpNebLoaderTest.cpp'),
                files('managers/io/TomlConfigLoaderTest.cpp'),
                gen_capnp_unified[1],
            ],
            dependencies: [test_deps, capnp_rpc_dep],
            include_directories: gpridge_incdirs,
            link_with: [libgpridge, capnp_fileloader, param_capnp],
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: test_env,
    )
    # The published Pt potential.toml. Without PotentialConfig.morse the load
    # aborts in the Cap'n Proto field lookup, before the force call.
    test(
        'test_pt_morse_toml',
        executable(
            'test_pt_morse_toml',
            sources: [
                files('gpr/potentials/PtMorseTomlTest.cpp'),
                gen_capnp_unified[1],
            ],
            dependencies: [test_deps, capnp_rpc_dep],
            include_directories: gpridge_incdirs,
            # The test calls InputParameters accessors, whose schema blob
            # lives in param_capnp. A shared capnp_fileloader does not
            # re-export it to this executable.
            link_with: [libgpridge, capnp_fileloader, param_capnp],
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: test_env,
    )
    # Morse, xtb, tblite, uma and lj through the TOML loader. rgpot names
    # the arm it receives. A raw discriminant fails that check.
    test(
        'test_potential_config_ordinal',
        executable(
            'test_potential_config_ordinal',
            sources: [
                files('gpr/potentials/PotentialConfigOrdinalTest.cpp'),
                gen_capnp_unified[1],
            ],
            dependencies: [test_deps, capnp_rpc_dep],
            include_directories: gpridge_incdirs,
            link_with: [libgpridge, capnp_fileloader, param_capnp],
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: test_env,
    )
    # An engine plugin selected by [oracle.plugin] alone: the in-tree
    # harmonic engine with a parameters file, and rgpot's classical engine
    # against the compiled Lennard-Jones when the subproject built it.
    # A disabler passed as an argument disables the whole call, so the
    # fallback is an empty list that adds nothing.
    _classical_engine = []
    _classical_engine += rgpot_proj.get_variable('classical_engine', [])
    _oracle_plugin_depends = [fake_engine]
    _oracle_plugin_env = environment(test_thread_env)
    if conda_prefix != ''
        _oracle_plugin_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
    endif
    if compiler_runtime_dir != ''
        _oracle_plugin_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
    endif
    foreach _toolchain_libdir : toolchain_libdirs
        _oracle_plugin_env.prepend('LD_LIBRARY_PATH', _toolchain_libdir)
    endforeach
    _oracle_plugin_env.set('GPR_FAKE_ENGINE_LIBRARY', fake_engine.full_path())
    if _classical_engine.length() == 1
        test_env.set(
            'GPR_CLASSICAL_ENGINE_LIBRARY',
            _classical_engine[0].full_path(),
        )
        _oracle_plugin_env.set(
            'GPR_CLASSICAL_ENGINE_LIBRARY',
            _classical_engine[0].full_path(),
        )
        _oracle_plugin_depends += _classical_engine
    endif
    if get_option('b_sanitize').contains('address')
        # libgpridge.so and the dlopen'd rgpot classical_engine plugin both link
        # rgpot's static library, registering duplicate LJPot RTTI globals under
        # Clang ASan. Disable only ODR detection for this plugin-dlopen test.
        _oracle_plugin_env.set(
            'ASAN_OPTIONS',
            'halt_on_error=1:detect_leaks=1:print_stacktrace=1:detect_odr_violation=0',
        )
    endif
    test(
        'test_oracle_plugin_config',
        executable(
            'test_oracle_plugin_config',
            sources: [
                files('gpr/potentials/OraclePluginConfigTest.cpp'),
                gen_capnp_unified[1],
            ],
            dependencies: [test_deps, capnp_rpc_dep],
            include_directories: gpridge_incdirs,
            link_with: [libgpridge, capnp_fileloader, param_capnp],
            cpp_args: test_args,
            link_language: 'cpp',
        ),
        workdir: meson.project_source_root(),
        env: _oracle_plugin_env,
        depends: _oracle_plugin_depends,
    )
    # Both run under pytest and import pycapnp. An interpreter without them
    # (the Python module of a toolchain stack, say) cannot run them, and they
    # are left out.
    _pytest_check = run_command(
        find_program('python3'),
        '-c',
        'import pytest, capnp',
        check: false,
    )
    if _pytest_check.returncode() == 0
        test(
            'test_gen_capnp_params',
            find_program('python3'),
            args: [
                '-m',
                'pytest',
                '--noconftest',
                meson.project_source_root() / 'python/tests/test_gen_capnp_params.py',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
        )
        test(
            'test_write_capnp_params_from_toml',
            find_program('python3'),
            args: [
                '-m',
                'pytest',
                '--noconftest',
                meson.project_source_root() / 'python/tests/test_prepare_petmad_assets.py::test_write_capnp_params_from_toml',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
        )
    endif
endif

if get_option('with_fuzzers')
    fuzzer_cpp_args = test_args + [
        '-fsanitize=fuzzer',
        '-fno-omit-frame-pointer',
    ]
    fuzzer_link_args = ['-fsanitize=fuzzer']
    # The TOML and binary configuration parsers are the targets added with
    # use_capnp. They stay behind that option so a fuzzer build can cover
    # the C API and the text inputs without Cap'n Proto.
    if get_option('use_capnp')
        foreach parser_fuzzer : [
            ['fuzz_toml_config', '-DGPR_FUZZ_TOML'],
            ['fuzz_binary_config', '-DGPR_FUZZ_BINARY'],
        ]
            executable(
                parser_fuzzer[0],
                # The fuzzer includes params.capnp.h, so it is listed to be
                # generated first, as for test_capnp_neb_loader.
                sources: [
                    files('fuzz/ConfigParserFuzz.cpp'),
                    gen_capnp_unified[1],
                ],
                dependencies: [gpridge_dep, capnp_rpc_dep],
                include_directories: gpridge_incdirs,
                link_with: capnp_fileloader,
                cpp_args: fuzzer_cpp_args + [parser_fuzzer[1]],
                link_args: fuzzer_link_args,
                link_language: 'cpp',
            )
        endforeach
    endif
    foreach surface_fuzzer : [
        ['fuzz_capi_calls', 'fuzz/CapiCallsFuzz.cpp'],
        ['fuzz_environment_types', 'fuzz/EnvironmentTypesFuzz.cpp'],
        ['fuzz_seed_kernel', 'fuzz/SeedKernelFuzz.cpp'],
    ]
        executable(
            surface_fuzzer[0],
            sources: files(surface_fuzzer[1]),
            dependencies: gpridge_dep,
            include_directories: gpridge_incdirs,
            cpp_args: fuzzer_cpp_args,
            link_args: fuzzer_link_args,
            link_language: 'cpp',
        )
    endforeach
    executable(
        'fuzz_readcon_frame',
        sources: files('fuzz/ReadConFrameFuzz.cpp'),
        dependencies: gpridge_dep,
        include_directories: gpridge_incdirs,
        cpp_args: fuzzer_cpp_args,
        link_args: fuzzer_link_args,
        link_language: 'cpp',
    )

    foreach checked_fuzzer : [
        ['fuzz_capi_train_checked', '0'],
        ['fuzz_capi_update_checked', '1'],
        ['fuzz_capi_predict_checked', '2'],
        ['fuzz_capi_predict_variance_checked', '3'],
        ['fuzz_capi_predict_full_checked', '4'],
        ['fuzz_capi_predict_batch_checked', '5'],
        ['fuzz_capi_predict_hessian_action_checked', '6'],
        ['fuzz_capi_prediction_supported_checked', '7'],
    ]
        executable(
            checked_fuzzer[0],
            sources: [files('fuzz/CapiCheckedFuzz.cpp')],
            dependencies: [gpridge_dep],
            include_directories: gpridge_incdirs,
            cpp_args: fuzzer_cpp_args + [
                '-DGPR_FUZZ_CAPI_TARGET=' + checked_fuzzer[1],
            ],
            link_args: fuzzer_link_args,
            link_language: 'cpp',
        )
    endforeach

    executable(
        'fuzz_structure_con',
        sources: [files('fuzz/StructureParserFuzz.cpp')],
        dependencies: [gpridge_dep],
        include_directories: gpridge_incdirs,
        cpp_args: fuzzer_cpp_args,
        link_args: fuzzer_link_args,
        link_language: 'cpp',
    )
endif

# The public forwarding headers under include/gpridge are never compiled by
# this build, so a header missing from meson.build's install list only shows up
# when a downstream consumer includes the installed package. Gate it here.
python_for_checks = import('python').find_installation(
    'python3',
    required: false,
)
if python_for_checks.found()
    test(
        'test_fortran_reference',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'gen_fortran_reference.py',
            '--check',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_install_closure',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'check_install_closure.py',
        ],
        workdir: meson.project_source_root(),
    )
    # Runs under pytest, which an interpreter without it cannot do.
    _install_closure_pytest = run_command(
        python_for_checks,
        '-c',
        'import pytest',
        check: false,
    )
    if _install_closure_pytest.returncode() == 0
        test(
            'test_install_closure_comments',
            python_for_checks,
            args: [
                '-m',
                'pytest',
                '-q',
                meson.project_source_root() / 'scripts' / 'test_check_install_closure.py',
            ],
            workdir: meson.project_source_root(),
        )
        test(
            'test_check_bindings_parity_julia_structs',
            python_for_checks,
            args: [
                '-m',
                'pytest',
                '-q',
                '--import-mode=importlib',
                meson.project_source_root() / 'scripts' / 'test_check_bindings_parity.py',
            ],
            workdir: meson.project_source_root(),
        )
    endif
    # The generated header is reproducible only under the SymPy release
    # pinned in radial_kernel_jets.py (the one pixi.lock resolves). Exit 77
    # (skip) under any other version or without SymPy.
    test(
        'test_radial_kernel_jets_codegen',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'codegen' / 'radial_kernel_jets.py',
            '--check',
        ],
        workdir: meson.project_source_root(),
        timeout: 300,
    )
    # Needs no SymPy: proves the pinned version passes the gate and every
    # other version, or none, skips.
    test(
        'test_radial_kernel_jets_sympy_gate',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'codegen' / 'check_radial_kernel_jets_gate.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_single_source_tree',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'check_single_source_tree.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_copyright',
        python_for_checks,
        args: [
            meson.project_source_root() / 'tools' / 'check_copyright.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_check_copyright',
        python_for_checks,
        args: [
            meson.project_source_root() / 'tools' / 'test_check_copyright.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_check_openblas_hidden',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_check_openblas_hidden.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_check_gprd_rpath',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_check_gprd_rpath.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_build_slate_prefix',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_build_slate_prefix.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_strip_openblas_needed',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_strip_openblas_needed.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_install_built_engines',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_install_built_engines.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_clear_aoti_execstack',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_clear_aoti_execstack.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_gen_llms_txt',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_gen_llms_txt.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_vendor_sdist_deps',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'test_vendor_sdist_deps.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_sdist_wrap_overlays',
        python_for_checks,
        args: [
            meson.project_source_root() / 'python' / 'tests' / 'test_sdist_wrap_overlays.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_bindings_parity',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'check_bindings_parity.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_binding_abi_generation',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'sync_binding_abi.py',
        ],
        workdir: meson.project_source_root(),
    )
    test(
        'test_link_flags',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'check_link_flags.py',
            '--builddir',
            meson.global_build_root(),
            '--meson',
            find_program('meson', required: true).full_path(),
            '--openmp',
            get_option('use_openmp') ? 'true' : 'false',
            '--openmp-local-oracle',
            get_option('use_openmp_local_oracle') ? 'true' : 'false',
            '--kokkos-openmp',
            kokkos_links_openmp ? 'true' : 'false',
            '--source-root',
            meson.project_source_root(),
            '--quadmath-users',
            ','.join(quadmath_link_targets),
        ],
        workdir: meson.project_source_root(),
    )
    # The query is part of ninja. Another backend has no such tool.
    if rgpot_neighbour_link_depends.length() > 0 and get_option('backend') == 'ninja'
        test(
            'test_runtime_library_targets',
            python_for_checks,
            args: [
                meson.project_source_root() / 'scripts' / 'check_runtime_library_targets.py',
                '--ninja',
                find_program('ninja', 'ninja-build').full_path(),
                '--builddir',
                meson.global_build_root(),
                '--library',
                _rgpot_neighbour_libs[0].full_path(),
                '--library',
                _rgpot_neighbour_libs[1].full_path(),
                gprd.full_path(),
                gprn.full_path(),
            ],
            workdir: meson.project_source_root(),
        )
    endif
    test(
        'test_install_destinations',
        python_for_checks,
        args: [
            meson.project_source_root() / 'scripts' / 'check_install_destinations.py',
            '--builddir',
            meson.global_build_root(),
            '--meson',
            find_program('meson', required: true).full_path(),
        ],
        workdir: meson.project_source_root(),
    )
    if sbom_enabled
        test(
            'test_sbom_cargo_libraries',
            _sbom_python,
            args: [
                meson.project_source_root() / 'scripts' / 'check_sbom_cargo.py',
                gpr_sbom_gen[0],
            ] + _cargo_shared.keys(),
            depends: gpr_sbom_gen,
        )
    endif
    # pytest is probed on its own and is not one of these. The default
    # pixi environment does not install it: Meson's python3 is what a
    # subproject probes, and rgpot registers ipi_driver_ase when that
    # import works. ASE is not in the default environment, so the
    # registered test exits 5. The python, symbolic and petmad-assets
    # environments lock pytest and run the SBOM tests.
    _sbom_modules = [
        'jsonschema',
        'nanobind',
        'spdx_tools',
        'license_expression',
    ]
    _sbom_python_modules = run_command(
        python_for_checks,
        '-c',
        'import importlib.util, sys; sys.exit(not all(importlib.util.find_spec(name) for name in sys.argv[1:]))',
        _sbom_modules,
        check: false,
    )
    _sbom_pytest = run_command(
        python_for_checks,
        '-c',
        'import pytest',
        check: false,
    )
    if _sbom_python_modules.returncode() == 0 and _sbom_pytest.returncode() == 0
        test(
            'test_build_sbom',
            python_for_checks,
            args: [
                '-m',
                'pytest',
                meson.project_source_root() / 'tests' / 'integration' / 'test_build_sbom.py',
                '-q',
                '--tb=line',
                '-m',
                'not slow',
            ],
            workdir: meson.project_source_root(),
            timeout: 900,
        )
    elif _sbom_python_modules.returncode() != 0
        _sbom_missing = 'test_build_sbom requires ' + ', '.join(_sbom_modules)
        warning(_sbom_missing)
        # CI runs meson test in the pixi default environment, which locks
        # these modules, so a missing module fails there. pytest is not
        # one of them.
        test(
            'test_build_sbom',
            python_for_checks,
            args: [
                '-c',
                'import os, sys; sys.stderr.write(sys.argv[1] + "\\n"); sys.exit(1 if os.environ.get("CI") else 77)',
                _sbom_missing,
            ],
            workdir: meson.project_source_root(),
        )
    else
        message(
            'test_build_sbom is not registered: this interpreter has no pytest. The default environment omits it so a subproject probe does not register a pytest test.',
        )
    endif
else
    warning(
        'Python 3 was not found; skipping Python-based meson tests including test_build_sbom',
    )
endif

if featomic_dep.found()
    featomic_test = executable(
        'test_featomic_environment',
        'gpr/covariance_functions/FeatomicEnvironmentTest.cpp',
        dependencies: test_deps,
        cpp_args: test_args,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
    )
    test('test_featomic_environment', featomic_test, env: test_env)
endif

if rgdesc_dep.found()
    rgdesc_env_test = executable(
        'test_rgdesc_environment',
        'gpr/covariance_functions/RgdescEnvironmentTest.cpp',
        dependencies: test_deps,
        cpp_args: test_args,
        include_directories: gpridge_incdirs,
        link_with: libgpridge,
    )
    test('test_rgdesc_environment', rgdesc_env_test, env: test_env)
endif
