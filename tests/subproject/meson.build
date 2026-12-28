# A program that uses gpridge as a Meson subproject. run.sh puts the checkout
# into subprojects/gpridge.
project(
    'gpridge-parent',
    'c',
    'cpp',
    version: '0.1.0',
    default_options: ['cpp_std=c++20', 'buildtype=release'],
    meson_version: '>=1.8.0',
)
# A parent with Rust parts of its own looks its tools up before gpridge does.
find_program('cargo')
find_program('cbindgen')
# rgpot asks for the scalar headers of rgsafemath alone. The parent configures
# all of it first, because Meson configures a subproject only once.
subproject(
    'rgsafemath',
    default_options: [
        'build_tests=false',
        'build_fortran=false',
        'with_highway=disabled',
    ],
)
rgpot = subproject(
    'rgpot',
    default_options: ['use_openmp=false', 'with_rpc=true'],
)
foreach name : ['engine_abi_header', 'rgpot_dep_no_openmp']
    given = []
    given += rgpot.get_variable(name, [])
    if given.length() > 0
        error(
            'rgpot has ' + name + ', so this project does not test an rgpot without it',
        )
    endif
endforeach
gpridge = subproject(
    'gpridge',
    default_options: [
        'use_anneal=enabled',
        'use_capnp=true',
        'use_hdf5=false',
        'with_tests=false',
    ],
)
program = executable(
    'uses_gpridge',
    'main.cpp',
    dependencies: gpridge.get_variable('gpridge_dep'),
)
test('uses_gpridge', program)
# Its own copies of the libraries that rgpot loads. run.sh checks that gpridge
# leaves them alone.
foreach name : ['linkcell', 'minimage']
    shared_library(name, 'parent_library.c', install: true)
endforeach
