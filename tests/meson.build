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
    ['test_field', 'data_types/FieldTest.cpp'],
]
foreach test : test_array
    test(
        test.get(0),
        executable(
            test.get(0),
            sources: [test.get(1)],
            dependencies: test_deps,
            include_directories: gprd_incdirs,
            cpp_args: test_args,
        ),
        workdir: meson.source_root(),
    )
endforeach
