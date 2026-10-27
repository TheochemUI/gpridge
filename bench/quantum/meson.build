project(
    'gpridge-quantum-measurements',
    'cpp',
    default_options: [
        'cpp_std=c++20',
        'buildtype=release',
        'b_ndebug=if-release',
    ],
)
eigen = dependency('eigen3')
gtest = dependency('gtest_main')
mpi = dependency('mpi', language: 'cpp')
threads = dependency('threads')
nlohmann_json = dependency(
    'nlohmann_json',
    method: 'cmake',
    modules: ['nlohmann_json::nlohmann_json'],
    required: true,
)
add_project_arguments('-ffp-contract=off', language: 'cpp')
root = include_directories('../..', '../../include')
quantum = static_library(
    'gpridge_quantum',
    '../../gpr/quantum/GaussianSegments.cpp',
    '../../gpr/quantum/GaussianTwistedTrace.cpp',
    '../../gpr/quantum/GaussianTwistedRestriction.cpp',
    '../../gpr/quantum/TwistedConstraintNewton.cpp',
    '../../gpr/quantum/MidpointTaylorAction.cpp',
    '../../gpr/quantum/PotentialPath.cpp',
    '../../gpr/quantum/HarmonicReference.cpp',
    '../../gpr/quantum/AmplitudeContinuation.cpp',
    '../../gpr/quantum/SaddleFamilyRate.cpp',
    '../../gpr/quantum/ConstrainedFamilyRate.cpp',
    '../../gpr/quantum/CyclicSoftMode.cpp',
    '../../gpr/quantum/BoundedStationaryBath.cpp',
    '../../gpr/quantum/CentralHessianColumns.cpp',
    '../../gpr/quantum/FrequencyFittedKinetic.cpp',
    '../../gpr/quantum/GaussianPolynomial.cpp',
    dependencies: eigen,
    include_directories: root,
)
quantum_dep = declare_dependency(
    link_with: quantum,
    dependencies: eigen,
    include_directories: root,
)
foreach name : [
    'GaussianSegments',
    'GaussianTwistedTrace',
    'GaussianTwistedRestriction',
    'GaussianTwistedMulti',
    'TwistedConstraintNewton',
    'MidpointTaylorAction',
]
    program = executable(
        'test_' + name,
        '../../tests/gpr/quantum/' + name + 'Test.cpp',
        dependencies: quantum_dep,
    )
    test(name, program, timeout: 120)
endforeach
foreach name : [
    'PotentialPath',
    'GaussianPolynomial',
    'HarmonicReference',
    'AmplitudeContinuation',
    'SaddleFamilyRate',
    'ConstrainedFamilyRate',
    'PhasePlaneAmplitude',
    'CyclicSoftMode',
    'BoundedStationaryBath',
    'CentralHessianColumns',
    'FrequencyFittedKinetic',
]
    program = executable(
        'test_' + name,
        '../../tests/gpr/quantum/' + name + 'Test.cpp',
        dependencies: [quantum_dep, gtest],
    )
    test(name, program, timeout: 120)
endforeach
executable(
    'bench_quantum_paths',
    'bench_quantum_paths.cpp',
    dependencies: [quantum_dep, mpi, threads],
)
executable(
    'bench_cbe_direct_hessian_gp',
    'bench_cbe_direct_hessian_gp.cpp',
    dependencies: [quantum_dep, nlohmann_json],
)
derivative_gp_test = executable(
    'test_DerivativeObservationKernel',
    '../../tests/gpr/quantum/DerivativeObservationKernelTest.cpp',
    dependencies: eigen,
    include_directories: root,
)
test('DerivativeObservationKernel', derivative_gp_test, timeout: 120)
