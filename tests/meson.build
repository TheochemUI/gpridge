test_args = gprd_args
test_deps = gprd_deps
# Handle GTest dependencies gracefully
gtest = dependency('gtest_main', required: false)
if gtest.found()
    test_deps += gtest
else
    gtest_proj = subproject('gtest')
    test_deps += gtest_proj.get_variable('gtest_dep')
    test_deps += gtest_proj.get_variable('gmock_dep')
    test_deps += gtest_proj.get_variable('gtest_main')
endif

test_array = [  #
    ['test_field', files('data_types/FieldTest.cpp')],
    ['test_distance', files('gpr/auxiliary/DistanceTest.cpp')],
    ['test_gradient', files('gpr/auxiliary/GradientTest.cpp')],
    ['test_problemsetup', 'gpr/auxiliary/ProblemSetUpTest.cpp'],
    ['test_sexpatcf', files('gpr/covariance_functions/SexpatCFTest.cpp')],
]

foreach test : test_array
    test(
        test.get(0),
        executable(
            test.get(0),
            sources: [test.get(1)],
            dependencies: test_deps,
            include_directories: gprd_incdirs,
            link_with: libgprd,
            cpp_args: test_args,
        ),
        workdir: meson.project_source_root(),
    )
endforeach
