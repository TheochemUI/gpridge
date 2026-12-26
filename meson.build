project(
    'gpridge',
    'cpp',
    'c',
    # The version comes from this line, which must keep this form:
    # scripts/project_version.py parses it, and
    # scripts/check_version_sot.py --write copies it into the cog blocks.
    version: '1.6.0',
    license: 'MIT AND SunPro',
    license_files: ['LICENSE', 'THIRD_PARTY_NOTICES'],
    meson_version: '>=1.8.0',
    # buildtype: meson defaults to 'debug', i.e. -O0. The dense assembly
    # and solve are the whole cost of a run, so an unoptimised default
    # does not merely slow the benchmarks, it silently changes what they
    # measure: a benchmark build was found running -O0 against an -O3
    # reference. Release is the right default for a library whose
    # workload is linear algebra; -Dbuildtype=debug still selects -O0.
    #
    # b_ndebug=if-release: meson's 'release' sets -O3 but leaves NDEBUG
    # undefined, so eigen_assert (which forwards to assert) keeps a
    # bounds check on every coefficient access inside the innermost
    # kernels. if-release keeps assertions in debug builds, where they
    # are the point, and drops them where the kernels run hot.
    default_options: [
        'warning_level=3',
        'cpp_std=c++20',
        'buildtype=release',
        'b_ndebug=if-release',
    ],
)

cmake = import('cmake')

gpridge_deps = []
gpridge_args = []
# Shared objects are dlopened (the Python extension, after NumPy has
# already mapped OpenBLAS). initial-exec TLS in those objects is taken
# from glibc's static surplus and fails with "cannot allocate memory in
# static TLS block". global-dynamic allocates TLS at load instead.
gpridge_args += ['-ftls-model=global-dynamic']
# gpr_version() reports the project version, so the two cannot drift. A
# header rather than a compile argument: a version change rebuilds one file.
configure_file(
    output: 'gpridge_version.h',
    configuration: {'GPRIDGE_VERSION': '"' + meson.project_version() + '"'},
)

# Set before any target is declared, not beside the schema subdir further
# down: meson evaluates in order and libgpr_engine is declared in
# between, so defining it there left the engine compiled without the
# capnp config path while everything else had it. A GprParams message
# then came back rejected as an unknown config size.
if get_option('use_capnp')
    gpridge_args += ['-DUSE_CAPNP=TRUE']
endif
gpridge_extra_sources = []
gpridge_link_with = []
# Static libraries whose every object belongs to the shared library, also
# those no other object of it refers to.
gpridge_link_whole = []
gpridge_incdirs = [include_directories('include'), include_directories('.')]
cpp_compiler = meson.get_compiler('cpp')
fs = import('fs')

# Meson checks every wrap out below the top-level project, also the wraps of a
# subproject.
wrap_source_root = meson.global_source_root() / 'subprojects'
wrap_build_root = meson.global_build_root() / 'subprojects'
c_abi_header = meson.project_source_root() / 'gpr' / 'capi' / 'gpridge_c.h'
c_abi_major = ''
c_abi_minor = ''
foreach line : fs.read(c_abi_header).split('\n')
    if line.startswith('#define GPR_C_ABI_MAJOR ')
        c_abi_major = line.split(' ')[2].strip()
    elif line.startswith('#define GPR_C_ABI_MINOR ')
        c_abi_minor = line.split(' ')[2].strip()
    endif
endforeach
if c_abi_major == '' or c_abi_minor == ''
    error('cannot derive the C ABI version from ' + c_abi_header)
endif

if get_option('enzyme') == 'auto'
    enzyme_dep = dependency('enzyme', required: false)
    if enzyme_dep.found()
        gpridge_args += ['-DGPR_ENZYME_TOOLCHAIN_DETECTED']
    endif
endif

# The wheel sdist carries subprojects/cargo-home, which is gitignored.
# scripts/vendor_sdist_deps.py fills it; this copies it into the archive.
meson.add_dist_script('scripts/pack_cargo_home.py')
meson.add_dist_script('scripts/dist_sbom.py')

# git archive of a wrap-git pin omits diff_files and patch_directory.
# The overlays adjust the subprojects' build and install rules. The unpacked
# sdist already contains the subproject, so meson does not apply the wrap
# again. This puts the overlays back before the tarball is packed.
meson.add_dist_script('scripts/apply_wrap_overlays.py')

# libzstd.pc, probed before any zstd-sys crate is built. Found and
# linkable into a shared library: every OS points zstd-sys at that system
# library and the link below adds it once. Ubuntu and Debian put a non-PIC
# libzstd.a beside the shared library. zstd-sys 2.1.x (.statik(true)) may
# take the archive, which cannot be linked into a cdylib, so it is shown a
# directory that holds only the shared library. Missing, or a non-PIC
# libzstd.a alone: zstd-sys keeps its own PIC objects. Two such archives
# cannot be linked; configure errors in that case. One archive does not.
zstd_pc = dependency('libzstd', required: false)
zstd_use_pkg_config = false
zstd_static_non_pic = false
zstd_environment = ''
if zstd_pc.found()
    _zstd_libdir = zstd_pc.get_variable(pkgconfig: 'libdir', default_value: '')
    _zstd_static_a = _zstd_libdir != '' ? _zstd_libdir / 'libzstd.a' : ''
    if _zstd_static_a == '' or not fs.exists(_zstd_static_a)
        zstd_use_pkg_config = true
    else
        _zstd_probe_args = host_machine.system() == 'darwin' ? [
            '-shared',
            '-fPIC',
            '-Wl,-force_load,' + _zstd_static_a,
        ] : [
            '-shared',
            '-fPIC',
            '-Wl,--whole-archive',
            _zstd_static_a,
            '-Wl,--no-whole-archive',
        ]
        zstd_use_pkg_config = cpp_compiler.links(
            'extern "C" unsigned ZSTD_versionNumber(void); unsigned gpridge_zstd_pic_probe(void) { return ZSTD_versionNumber(); }',
            args: _zstd_probe_args,
            name: 'static libzstd.a is linkable into a shared library',
        )
        zstd_static_non_pic = not zstd_use_pkg_config
        _zstd_shared = _zstd_libdir / (
            host_machine.system() == 'darwin' ? 'libzstd.dylib' : 'libzstd.so'
        )
        if zstd_static_non_pic and fs.exists(_zstd_shared)
            _zstd_only_shared = meson.current_build_dir() / 'zstd-shared'
            run_command('mkdir', '-p', _zstd_only_shared, check: true)
            run_command(
                'ln',
                '-sf',
                _zstd_shared,
                _zstd_only_shared,
                check: true,
            )
            configure_file(
                input: 'scripts/libzstd.pc.in',
                output: 'libzstd.pc',
                configuration: {
                    'LIBDIR': _zstd_only_shared,
                    'INCLUDEDIR': zstd_pc.get_variable(pkgconfig: 'includedir'),
                    'VERSION': zstd_pc.version(),
                },
            )
            zstd_environment = 'export PKG_CONFIG_PATH=\'@0@\'"${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"\n'.format(
                meson.current_build_dir(),
            )
            zstd_use_pkg_config = true
            zstd_static_non_pic = false
        endif
    endif
endif
if zstd_use_pkg_config
    zstd_environment += 'export ZSTD_SYS_USE_PKG_CONFIG=1'
endif

# Every Cargo invocation stamps archive members from SOURCE_DATE_EPOCH.
# The same wrapper points a wheel sdist at subprojects/cargo-home. Meson
# refuses to override a program it has already found, so find_program('cargo')
# cannot name the cargo to wrap. The wrapper runs the cargo and rustc of the
# Rust toolchain Meson found ([binaries] rust, RUSTC, or PATH) and no others;
# a toolchain without them is an error. Rust is required: rgmin, minimage
# and linkcell call cargo.
if not add_languages('rust', native: false, required: false)
    error(
        'gpridge requires Rust 1.89 or newer, with rustc and cargo on PATH, to build rgmin',
    )
endif
if add_languages('rust', native: false, required: false)
    _rust_sysroot = run_command(
        meson.get_compiler('rust').cmd_array(),
        '--print',
        'sysroot',
        check: true,
    ).stdout().strip()
    _cargo_path = find_program(
        _rust_sysroot / 'bin' / 'cargo',
        required: true,
    ).full_path()
    _rustc_path = find_program(
        _rust_sysroot / 'bin' / 'rustc',
        required: true,
    ).full_path()
    _source_root = meson.current_source_dir()
    foreach _quoted : [_cargo_path, _rustc_path, _source_root]
        if _quoted.contains('\'')
            error(
                'cargo_with_cache.sh.in quotes paths with \': @0@'.format(
                    _quoted,
                ),
            )
        endif
    endforeach
    configure_file(
        input: 'scripts/cargo_zstd.sh.in',
        output: 'cargo_zstd.sh',
        configuration: {
            'ZSTD_ENVIRONMENT': zstd_environment,
        },
    )
    _cargo_with_cache = configure_file(
        input: 'scripts/cargo_with_cache.sh.in',
        output: 'cargo_with_cache.sh',
        configuration: {
            'CARGO': _cargo_path,
            'RUSTC': _rustc_path,
            'SOURCE_ROOT': _source_root,
        },
    )
    # Meson refuses to override a program that was already looked up, and a
    # parent project may have done that. It then keeps its own cargo.
    if not meson.is_subproject()
        meson.override_find_program('cargo', find_program(_cargo_with_cache))
    endif
endif

# The anneal pin's default header target writes include/anneal-core.h into
# the wrap checkout. The parent compiles the build-tree header. This
# wrapper keeps that one output out of the checkout; other cbindgen
# invocations are unchanged. It has to be installed before the subproject
# searches for cbindgen.
if not meson.is_subproject()
    meson.override_find_program(
        'cbindgen',
        find_program('scripts/cbindgen_outside_source.py'),
    )
endif

if get_option('with_fuzzers')
    if not get_option('with_tests')
        error('with_fuzzers=true requires with_tests=true')
    endif
    if cpp_compiler.get_id() != 'clang'
        error('with_fuzzers=true requires Clang, which provides libFuzzer')
    endif
endif

# A shared allocator gives the library and its consumers one heap registry.
# Its dependency propagates to executables before the compiler's libc links.
if get_option('allocator') == 'mimalloc'
    mimalloc_options = cmake.subproject_options()
    mimalloc_options.add_cmake_defines(
        {
            'MI_BUILD_SHARED': true,
            'MI_BUILD_STATIC': false,
            'MI_BUILD_OBJECT': false,
            'MI_BUILD_TESTS': false,
            'MI_OVERRIDE': true,
        },
    )
    mimalloc_project = cmake.subproject('mimalloc', options: mimalloc_options)
    gpridge_deps += mimalloc_project.dependency('mimalloc')
    gpridge_args += ['-DUSE_MIMALLOC']
endif

# Meson compiles gpr/<module> only. A second tree at the repo root with the
# same module name is an unbuilt leftover: quoted includes from files
# outside gpr/ resolve against -I. and silently pick the stale copy.
_single_tree = run_command(
    find_program('python3', required: true),
    meson.current_source_dir() / 'scripts' / 'check_single_source_tree.py',
    check: false,
)
if _single_tree.returncode() != 0
    error(_single_tree.stderr().strip())
endif

# rgsaddle is required. The wrap checks out the pinned revision; its meson
# file publishes the C header. The shared library is cargo-built below and
# linked. A missing toolchain or a failed wrap stops configure here.
rgsaddle_proj = subproject('rgsaddle', required: false)
if not rgsaddle_proj.found()
    error(
        'rgsaddle is required and its wrap did not configure. Meson needs git and network access to fetch the revision in subprojects/rgsaddle.wrap.',
    )
endif
_rgsaddle_inc = rgsaddle_proj.get_variable('rgsaddle_inc')
_rgsaddle_major = cpp_compiler.get_define(
    'RGSADDLE_ABI_MAJOR',
    prefix: '#include <rgsaddle.h>',
    include_directories: _rgsaddle_inc,
)
_rgsaddle_minor = cpp_compiler.get_define(
    'RGSADDLE_ABI_MINOR',
    prefix: '#include <rgsaddle.h>',
    include_directories: _rgsaddle_inc,
)
_rgsaddle_major = _rgsaddle_major.replace('u', '').replace('U', '').strip()
_rgsaddle_minor = _rgsaddle_minor.replace('u', '').replace('U', '').strip()
if _rgsaddle_major != '2' or _rgsaddle_minor == '' or _rgsaddle_minor.to_int() < 71
    error(
        'rgsaddle C ABI 2.71 or a newer minor of major 2 is required for the path seeds; the pin declares @0@.@1@'.format(
            _rgsaddle_major,
            _rgsaddle_minor,
        ),
    )
endif
gpridge_deps += rgsaddle_proj.get_variable('rgsaddle_dep')

# Project link arguments must precede every build target. The linked
# librgsaddle cdylib is built further down, so the run paths are set
# here, before the first target. The condition is gpr_wheel_libs, which
# is defined further down.
# Every target that links the cdylib has to find it. DT_RUNPATH does not
# inherit from the executable to a dependency, so the directory is on the
# link line of each target, not only on libgpridge. Meson drops a
# build_rpath at install and leaves a raw -Wl,-rpath in the installed
# DT_RUNPATH, so the build directory must not be one of these entries.
# With libdir lib/x86_64-linux-gnu, $ORIGIN/../lib is not that directory:
# gprn then exits 127 (libreadcon_core.so) and, if the libdir is appended
# later, loads librgsaddle.so from the leftover build tree. Installed
# libraries in libdir resolve siblings through $ORIGIN (@loader_path on
# macOS). Installed executables in bindir resolve libdir through the
# relative path between those two options. $ORIGIN/.. is the build root
# for a target in tests/, benchmarks/ or python/ and is not an absolute
# build path, so a prefix install does not search the build tree. A wheel
# packs the build-tree binary and keeps the previous link line, including
# the build directory; gpr_wheel_rpath / rgsaddle_install_rpath are unchanged.
_origin = host_machine.system() == 'darwin' ? '@loader_path' : '$ORIGIN'
gpr_wheel_libs = get_option('with_python') and not get_option('do_install')
# An installed static library would have to contain its Rust libraries, and
# Meson cannot merge those into it.
if get_option('do_install') and get_option('default_library') != 'shared'
    error(
        '-Ddefault_library=@0@ builds a static libgpridge, which cannot be installed because it does not contain the Rust libraries it needs. Use -Ddefault_library=shared, or -Ddo_install=false to link it from the build tree.'.format(
            get_option('default_library'),
        ),
    )
endif
macos_wheel = gpr_wheel_libs and host_machine.system() == 'darwin'
macos_wheel_rust_libraries = []
gpr_wheel_libdir = get_option('libdir')
if gpr_wheel_libs
    gpr_wheel_libdir = import('python').find_installation(pure: false).get_install_dir() / 'gpridge'
    add_project_link_arguments(
        '-Wl,-rpath,' + _origin,
        '-Wl,-rpath,' + _origin / '../lib',
        '-Wl,-rpath,' + meson.current_build_dir(),
        language: ['c', 'cpp'],
    )
else
    _from_bin = fs.relative_to(
        get_option('prefix') / get_option('libdir'),
        get_option('prefix') / get_option('bindir'),
    )
    _lib_from_bin = _from_bin == '.' ? _origin : _origin / _from_bin
    add_project_link_arguments(
        '-Wl,-rpath,' + _origin,
        '-Wl,-rpath,' + _lib_from_bin,
        '-Wl,-rpath,' + _origin / '..',
        language: ['c', 'cpp'],
    )
endif

# Pixi/conda gcc does not list /usr/lib as a system library dir, so meson
# embeds any later absolute /usr/lib/*.so (system HDF5 when pkg-config
# misses the env copy, or find_library('dl') hitting the host) in
# DT_RPATH/RUNPATH. That path is searched before $CONDA_PREFIX/lib, and
# libmpi.so.40 then resolves to the distro Open MPI (opal_memchecker
# abort). build_rpath is appended after those automatic dirs and cannot
# fix the order; a project -rpath is prepended on the link line so the
# env Open MPI wins without LD_PRELOAD.
conda_prefix = run_command('printenv', 'CONDA_PREFIX', check: false).stdout().strip()
env_libdir = ''
if conda_prefix != '' and fs.is_dir(conda_prefix / 'lib')
    env_libdir = conda_prefix + '/lib'
    add_project_link_arguments(
        '-Wl,-rpath,' + env_libdir,
        language: ['c', 'cpp'],
    )
endif

# A multiply and an add round twice as written. A compiler that may
# contract them into one fused multiply-add does so only on targets that
# have FMA, so the same source would round differently at different
# simd_baseline levels. The library is not built without this flag.
if not cpp_compiler.has_argument('-ffp-contract=off')
    error(
        'The C++ compiler rejects -ffp-contract=off, so products and sums would contract into fused multiply-adds on FMA targets and results would follow simd_baseline.',
    )
endif
gpridge_args += ['-ffp-contract=off']

# A coverage build counts the functions of this project only. Eigen's
# templates are compiled into the same objects. Their counters take most of
# the time of an unoptimized run, and the report drops those files anyway.
if get_option('b_coverage')
    add_project_arguments(
        cpp_compiler.get_supported_arguments(
            '-fprofile-filter-files=(^|/)(gpr|backend|managers|drivers)/;(^|/)main(_neb)?[.]cpp$',
        ),
        language: 'cpp',
    )
endif

# simd_baseline is the -march of every library translation unit. It sets
# the instructions the compiler may use. The default scalar_eigen build
# keeps Eigen unvectorized, so the level does not change results.
# -Dscalar_eigen=false lets Eigen's packet width follow the level.
# -ffp-contract=off is always on. A level the compiler rejects stops the
# configure step instead of building at another one.
simd_baseline = get_option('simd_baseline')
if simd_baseline == 'auto'
    simd_baseline = host_machine.cpu_family() == 'x86_64' ? 'x86-64-v3' : ''
endif
if simd_baseline != ''
    simd_arg = '-march=' + simd_baseline
    if not cpp_compiler.has_argument(simd_arg)
        error(
            'The C++ compiler rejects ' + simd_arg + '. Set simd_baseline to a level it accepts, or to the empty string for the compiler default.',
        )
    endif
    gpridge_args += [simd_arg]
endif
# Name-only host DSOs. find_library() against a pixi/conda gcc returns
# an absolute /usr/lib/libfoo.so because that compiler's default search
# path is the conda sysroot, not the host. Meson then records /usr/lib
# in DT_RPATH.
if cpp_compiler.has_link_argument('-ldl')
    gpridge_deps += declare_dependency(link_args: ['-ldl'])
endif

# rgpot ships its water and vesin potentials as Fortran static archives.
# Meson links the Fortran runtime automatically only for a target that has
# Fortran sources of its own, and every consumer here pins link_language to
# 'cpp', so an executable that instantiates one of those potentials fails on
# _gfortran_os_error_at and friends. Name the runtime rather than relax the
# link language, which would change how every other target is linked.
_gfortran_link = ['-lgfortran']
if env_libdir != ''
    _gfortran_link = ['-L' + env_libdir] + _gfortran_link
endif
if cpp_compiler.has_multi_link_arguments(_gfortran_link)
    gpridge_deps += declare_dependency(link_args: _gfortran_link)
endif

# Handle Eigen dependencies gracefully
eigen = dependency(
    'Eigen3',
    method: 'cmake',
    modules: ['Eigen3::Eigen'],
    required: false,
)
if eigen.found()
    eigen_dep = eigen
    # A system Eigen3 is already on the consumer's include path.
    eigen_consumer_cflags = ''
    eigen_consumer_include = ''
else
    eigen_proj = subproject('eigen')
    eigen_dep = eigen_proj.get_variable('eigen_dep')
    # The wrap installs headers under includedir/eigen3. Consumers of the
    # public C++ headers include <Eigen/Dense>, so the .pc file and the
    # CMake package have to name that directory. A system Eigen3 does not.
    eigen_consumer_cflags = '-I${includedir}/eigen3'
    eigen_consumer_include = 'eigen3'
endif

gpridge_deps += eigen_dep

# Eigen sizes its packets from the ISA level: 2 doubles with SSE2, 4 with
# AVX and 8 with AVX-512, and FMA targets fuse the multiply-add of every
# packet product. Sums, dot products, matrix-vector and matrix products,
# the Cholesky factor, the triangular solves and the symmetric eigensolver
# then add and round in an order that follows simd_baseline.
# The default build passes EIGEN_DONT_VECTORIZE and forces
# gpr/linalg/ScalarGebpKernel.h, as develop does, so every Eigen kernel
# runs on scalars in an order set by the matrix sizes alone. That policy
# would also drop Eigen's heap and fixed-size alignment to 0 and change
# the layout of every class with a fixed-size Eigen member, so it keeps
# both at what a vectorized build at this baseline uses.
# -Dscalar_eigen=false is the opt-in that leaves Eigen vectorized. The
# rgpot subproject compiles its potentials with its own arguments, which
# do not include simd_baseline.
_eigen_probe = '#include <Eigen/Core>'
_eigen_heap_align = cpp_compiler.get_define(
    'EIGEN_MAX_ALIGN_BYTES',
    prefix: _eigen_probe,
    args: gpridge_args,
    dependencies: eigen_dep,
)
_eigen_static_align = cpp_compiler.get_define(
    'EIGEN_MAX_STATIC_ALIGN_BYTES',
    prefix: _eigen_probe,
    args: gpridge_args,
    dependencies: eigen_dep,
)
foreach _align : [_eigen_heap_align, _eigen_static_align]
    if _align not in ['0', '16', '32', '64']
        error(
            'Eigen reports an alignment of "' + _align + '" bytes; the scalar Eigen policy pins EIGEN_MAX_ALIGN_BYTES and EIGEN_MAX_STATIC_ALIGN_BYTES to a byte count.',
        )
    endif
endforeach
eigen_policy_args = [
    '-DEIGEN_DONT_VECTORIZE',
    '-DEIGEN_MAX_ALIGN_BYTES=' + _eigen_heap_align,
    '-DEIGEN_MAX_STATIC_ALIGN_BYTES=' + _eigen_static_align,
]
if cpp_compiler.get_define(
    'EIGEN_VECTORIZE',
    prefix: _eigen_probe,
    args: gpridge_args + eigen_policy_args,
    dependencies: eigen_dep,
) != ''
    error('Eigen still vectorizes with EIGEN_DONT_VECTORIZE defined.')
endif
foreach _eigen_type : [
    'Eigen::Vector2d',
    'Eigen::Vector4d',
    'Eigen::Matrix4d',
    'Eigen::Matrix<double, 8, 1>',
    'Eigen::Matrix<double, 6, 6>',
]
    _vector_align = cpp_compiler.alignment(
        _eigen_type,
        prefix: _eigen_probe,
        args: gpridge_args,
        dependencies: eigen_dep,
    )
    _scalar_align = cpp_compiler.alignment(
        _eigen_type,
        prefix: _eigen_probe,
        args: gpridge_args + eigen_policy_args,
        dependencies: eigen_dep,
    )
    if _vector_align != _scalar_align
        error(
            'The scalar Eigen policy aligns ' + _eigen_type + ' to @0@ bytes where a vectorized build aligns it to @1@.'.format(
                _scalar_align,
                _vector_align,
            ),
        )
    endif
endforeach
# scalar_eigen_args is the library flags plus the scalar policy, without the
# gebp header. test_scalar_gebp_kernel builds one binary from them and one
# that also forces the header. The library applies that policy and the
# header by default, matching develop. -Dscalar_eigen=false leaves both off.
scalar_eigen_args = gpridge_args + eigen_policy_args
scalar_gebp_args = [
    '-include',
    meson.project_source_root() / 'gpr' / 'linalg' / 'ScalarGebpKernel.h',
]
if get_option('scalar_eigen')
    gpridge_args += eigen_policy_args + ['-DGPR_SCALAR_EIGEN']
    gpridge_args += scalar_gebp_args
endif

featomic_dep = dependency(
    'featomic',
    method: 'cmake',
    modules: ['featomic::shared'],
    version: ['>=0.6.5', '<0.7'],
    required: get_option('use_featomic'),
)
if featomic_dep.found()
    gpridge_deps += featomic_dep
    gpridge_args += ['-DGPR_USE_FEATOMIC']
endif

rgdesc_dep = dependency(
    'rgdesc',
    version: '>=0.1.0',
    fallback: ['rgdesc', 'rgdesc_dep'],
    required: get_option('use_rgdesc'),
)
if rgdesc_dep.found()
    if rgdesc_dep.type_name() == 'internal'
        # The cdylib keeps rgdesc's own minimage crate inside librgdesc so
        # static linking does not collide with libminimage.a's minimage_*
        # C ABI symbols (same isolation pattern as rgsaddle_cargo[0]).
        _rgdesc_sub = subproject('rgdesc')
        _rgdesc_cargo = _rgdesc_sub.get_variable('rgdesc_cargo')
        if host_machine.system() == 'darwin'
            _rgdesc_so_name = 'librgdesc.dylib'
        elif host_machine.system() == 'windows'
            _rgdesc_so_name = 'rgdesc.dll'
        else
            _rgdesc_so_name = 'librgdesc.so'
        endif
        rgdesc_shared_lib = custom_target(
            'rgdesc-shared-lib',
            input: _rgdesc_cargo[0],
            output: _rgdesc_so_name,
            command: [
                find_program('python3', required: true),
                '-c',
                'import shutil, sys; shutil.copy2(sys.argv[1], sys.argv[2])',
                '@INPUT@',
                '@OUTPUT@',
            ],
            build_by_default: true,
            install: get_option('do_install') or gpr_wheel_libs,
            install_dir: gpr_wheel_libs ? gpr_wheel_libdir : get_option('libdir'),
        )
        gpridge_deps += declare_dependency(
            include_directories: _rgdesc_sub.get_variable('rgdesc_inc'),
            link_with: rgdesc_shared_lib,
            version: rgdesc_dep.version(),
        )
    else
        gpridge_deps += rgdesc_dep
    endif
    gpridge_args += ['-DGPR_HAS_RGDESC']
endif

rgsafemath_dep = dependency(
    'rgsafemath',
    version: '>=0.10.0',
    fallback: ['rgsafemath', 'rgsafemath_dep'],
    default_options: [
        'build_tests=false',
        'build_fortran=false',
        'with_highway=disabled',
    ],
    required: get_option('use_rgsafemath'),
)
if rgsafemath_dep.found()
    gpridge_deps += rgsafemath_dep
    gpridge_args += ['-DGPR_HAS_RGSAFEMATH']
endif

# A parent project can bring a linkcell and a minimage of its own, as a wrap or
# as a directory. Meson then doesn't use the wraps of gpridge. When it does use
# them it writes a redirect to them below the parent, and leaves a hash file in
# the checkout.
parent_wraps = []
foreach name : ['linkcell', 'minimage']
    _wrap = wrap_source_root / name + '.wrap'
    _checkout = wrap_source_root / name
    _redirect = 'filename = @0@/subprojects/@1@.wrap'.format(
        fs.name(meson.project_source_root()),
        name,
    )
    if not meson.is_subproject()
        continue
    elif fs.exists(_wrap)
        _own = not fs.read(_wrap).contains(_redirect)
    else
        _own = fs.is_dir(_checkout) and not fs.exists(
            _checkout / '.meson-subproject-wrap-hash.txt',
        )
    endif
    if _own
        parent_wraps += name
    endif
endforeach
# liblinkcell and libminimage for librgpot, built and installed further down.
ship_rgpot_neighbours = (
    get_option('rgpot_neighbour_libs').disable_auto_if(parent_wraps.length() > 0).allowed()
)
if not ship_rgpot_neighbours
    message(
        'liblinkcell and libminimage, which librgpot loads from its own directory, are left to the parent project (rgpot_neighbour_libs)',
    )
endif

# LODE minimage mi_* C ABI. Sexpat pair vectors and InternalCoordinateSet
# bonds wrap through it when the 3x3 cell is nonzero. A zero cell never
# calls mi_* and stays on the Cartesian difference; a cell with zero rows
# is periodic along its other rows only (mi_pbc_cell, minimage main after
# 0.2.0).
minimage_dep = dependency(
    'minimage',
    version: '>=0.2.0',
    fallback: ['minimage', 'minimage_dep'],
    default_options: [
        'with_tests=false',
        'with_examples=false',
    ],
)
gpridge_deps += minimage_dep
# The public C++ headers include <minimage.h>. A system minimage is a
# pkg-config Requires. The wrap installs its own headers and library into
# this prefix (subprojects/packagefiles/minimage) and Libs names that
# library, so a relocated gpridge.pc does not depend on minimage.pc's
# prefix. The header is not copied into this tree.
minimage_pc_requires = ''
minimage_pc_libs = ''
if minimage_dep.type_name() == 'internal'
    minimage_pc_libs = '-lminimage'
else
    minimage_pc_requires = 'minimage'
endif
# The library that the subproject compiled, empty when a parent project brings
# a minimage of headers only and links the crate itself.
minimage_built = []
if minimage_dep.type_name() == 'internal'
    minimage_built += subproject('minimage').get_variable('minimage_cargo', [])
endif
linkcell_dep = dependency(
    'linkcell',
    version: '>=0.3.11',
    fallback: ['linkcell', 'linkcell_dep'],
    default_options: [
        'with_tests=false',
        'with_examples=false',
        'with_gpulite=disabled',
        # linkcell::Error is thrown and caught only inside CutoffNeighbors.cpp
        # (never across DSO boundaries). Linking linkcell_eh statically avoids
        # an uninstalled DT_NEEDED liblinkcell_eh.so in Python wheels and sdists.
        'eh_shared=false',
        # The fused k-nearest region links the compiler OpenMP runtime.
        # Pass this project's switch so a use_openmp=false build does not
        # inherit -fopenmp from libgomp. The oracle flag is a different
        # carve-out and does not turn this region on.
        'use_openmp=' + (get_option('use_openmp') ? 'true' : 'false'),
    ],
)
gpridge_deps += linkcell_dep

# Version-script path for UMA+OpenBLAS. Empty unless that pair is on.
# link_depends so a map edit relinks libgpridge / gprn / gprd.
openblas_uma_link_depends = []

# Torch runs in this process with UMA or metatomic. Shared libopenblas
# exports cblas_sgemm_batch. Torch AOTI aoti_torch_cpu_bmm_out ->
# mkl_gemm_batched binds that symbol and OpenBLAS
# inner_small_matrix_thread SIGSEGVs at 0x160 on the first UmaPot force.
# A DT_NEEDED libopenblas is enough, whichever option put it there: a
# conda or pixi liblapack.so is libopenblas under another name. Such a
# build static-includes the archive by path and hides cblas_* from
# .dynsym so libtorch_cpu keeps its own batch GEMM.
torch_in_process = get_option('use_rgpot_uma') or get_option(
    'use_rgpot_metatomic',
)
openblas_archive = ''
if torch_in_process
    _ob_search_dirs = []
    if env_libdir != ''
        # A conda/pixi prefix without libopenblas.a must not fall
        # through to a host archive (often non-PIC, or a different
        # OpenBLAS). That is the shared-DSO interpose path again.
        _ob_search_dirs += [env_libdir]
    else
        # An EasyBuild toolchain names its OpenBLAS installation; its static
        # archive is the one to take before any host copy.
        _eb_openblas = run_command(
            'printenv',
            'EBROOTOPENBLAS',
            check: false,
        ).stdout().strip()
        if _eb_openblas != ''
            _ob_search_dirs += [_eb_openblas / 'lib', _eb_openblas / 'lib64']
        endif
        _ob_search_dirs += [
            '/usr/lib',
            '/usr/lib64',
            '/usr/lib/x86_64-linux-gnu',
        ]
    endif
    foreach _dir : _ob_search_dirs
        if openblas_archive == '' and fs.is_file(_dir / 'libopenblas.a')
            openblas_archive = _dir / 'libopenblas.a'
        endif
    endforeach
    if openblas_archive == '' and env_libdir != ''
        _ob_glob = run_command(
            find_program('python3'),
            '-c',
            'import sys; from pathlib import Path; hits = sorted(Path(sys.argv[1]).glob("libopenblas*.a")); print(hits[0] if hits else "")',
            env_libdir,
            check: false,
        )
        if _ob_glob.returncode() == 0 and _ob_glob.stdout().strip() != ''
            openblas_archive = _ob_glob.stdout().strip()
        endif
    endif
endif
# liblapacke is shared. It loads libblas.so.3, and that soname brings
# libopenblas.so and cblas_sgemm_batch back in front of Torch. The load
# is present on a FlexiBLAS link and on the static libopenblas.a link.
# Refuse eigen_use_blas whenever Torch is in the process, and name the
# option that turned Torch on.
if get_option('eigen_use_blas') and torch_in_process
    _torch_opts = []
    if get_option('use_rgpot_uma')
        _torch_opts += ['use_rgpot_uma']
    endif
    if get_option('use_rgpot_metatomic')
        _torch_opts += ['use_rgpot_metatomic']
    endif
    error(
        'eigen_use_blas=true with ' + ' and '.join(_torch_opts) + ' links liblapacke. liblapacke loads libopenblas.so through libblas.so.3 and brings the shared cblas_sgemm_batch load back. Leave eigen_use_blas false on that build.',
    )
endif
# Do not pass --exclude-libs,libopenblas.a: that hides dgesvd_/dgemm_ as
# well, and those Fortran LAPACK symbols are referenced by
# libgpridge.so. Hide only the CBLAS entries torch AOTI binds.
openblas_static_dep = disabler()
if openblas_archive != ''
    openblas_uma_link_depends = files('scripts/hide-openblas-cblas.map')
    _openblas_static_link = [
        openblas_archive,
        '-Wl,--version-script=' + meson.current_source_dir() / 'scripts' / 'hide-openblas-cblas.map',
    ]
    _openblas_static_deps = []
    # OpenMP-built static OpenBLAS (e.g. EESSI foss/2026.1) references
    # GOMP_*/omp_* even when GPRidge itself builds with use_openmp=false
    # (distributed ScaLAPACK). Link the OpenMP runtime (link-only, no
    # -fopenmp compile flag) after the archive when those symbols appear.
    _ob_omp_check = run_command(
        find_program('python3'),
        '-c',
        'import subprocess, sys; out = subprocess.run(["nm", "-u", sys.argv[1]], capture_output=True, text=True, check=False).stdout; sys.exit(0 if any(tok in out for tok in ("GOMP_parallel", "omp_get_max_threads", "__kmpc_fork_call")) else 1)',
        openblas_archive,
        check: false,
    )
    if _ob_omp_check.returncode() == 0
        _omp_rt = cpp_compiler.find_library('gomp', required: false)
        if _omp_rt.found()
            _openblas_static_link += ['-lgomp']
            _openblas_static_deps += [_omp_rt]
        else
            _omp_rt = cpp_compiler.find_library('omp', required: false)
            if _omp_rt.found()
                _openblas_static_link += ['-lomp']
                _openblas_static_deps += [_omp_rt]
            endif
        endif
    endif
    openblas_static_dep = declare_dependency(
        link_args: _openblas_static_link,
        dependencies: _openblas_static_deps,
    )
endif

if get_option('use_openblas')
    gpridge_args += ['-DGPR_HAVE_OPENBLAS']
endif

# Opt-in. The default build leaves Eigen on its own kernels and is the
# reference trajectory. Routing the hyperparameter product and the
# rank-local inverse trace through a BLAS can move an optimiser
# trajectory at rounding level. The default build remains the reference
# for call counts.
# eigen_use_blas defines the two macros and links LAPACKE. With
# use_openblas=false the BLAS and LAPACK symbols come from FlexiBLAS when
# that library was found above.
if get_option('eigen_use_blas')
    gpridge_args += ['-DEIGEN_USE_BLAS', '-DEIGEN_USE_LAPACKE']
    _eigen_blas_dirs = []
    if get_option('eigen_blas_libdir') != ''
        _eigen_blas_dirs = [get_option('eigen_blas_libdir')]
    endif
    _eigen_lapacke = cpp_compiler.find_library(
        'lapacke',
        dirs: _eigen_blas_dirs,
        required: true,
    )
    gpridge_deps += _eigen_lapacke
endif

linalg_backend = get_option('linalg_backend')
gpridge_cuda_args = []
kokkos_links_openmp = false
distributed_linalg_backend = linalg_backend in ['scalapack', 'slate']
scalapack_stripped_dir = ''
scalapack_stripped_so = ''
openblas_undef_link_args = []
if openblas_archive != '' and get_option('with_ira')
    # Stripped libira.so drops DT_NEEDED libopenblas; export its two Fortran
    # LAPACK entry points from the static archive inside libgpridge.
    openblas_undef_link_args += ['-Wl,-u,dgeev_', '-Wl,-u,dgesvd_']
endif
if distributed_linalg_backend
    # MPI is found for C, so the deprecated C++ bindings mpi.h declares
    # would need a libmpi_cxx that is not linked.
    gpridge_args += ['-DOMPI_SKIP_MPICXX', '-DMPICH_SKIP_MPICXX']
endif
if linalg_backend == 'cusolver'
    gpridge_args += ['-DGPR_LINALG_CUSOLVER']
    # Runtime CUDA loading via gpulite: no link-time CUDA dependency.
    # libcudart, libcusolver, and libcublas are loaded via dlopen at runtime.
    gpulite_dep = subproject('gpulite').get_variable('gpulite_dep')
    gpridge_deps += gpulite_dep
elif linalg_backend == 'cholmod'
    gpridge_args += ['-DGPR_LINALG_CHOLMOD']
    cholmod_dep = dependency('CHOLMOD', method: 'pkg-config', required: false)
    if not cholmod_dep.found()
        cholmod_dep = dependency(
            'CHOLMOD',
            method: 'cmake',
            modules: ['SuiteSparse::CHOLMOD'],
            required: true,
        )
    endif
    gpridge_deps += cholmod_dep
elif linalg_backend == 'kokkos'
    gpridge_args += [
        '-DGPR_LINALG_KOKKOS',
        '-DEIGEN_NO_CUDA',
        '-DEIGEN_NO_HIP',
    ]
    kokkos_dep = dependency(
        'Kokkos',
        version: '>=4.7',
        method: 'cmake',
        modules: ['Kokkos::kokkos'],
        required: true,
    )
    kokkos_kernels_dep = dependency(
        'KokkosKernels',
        version: '>=4.7',
        method: 'cmake',
        modules: ['Kokkos::kokkoskernels'],
        required: true,
    )
    kokkos_full_deps = [kokkos_dep, kokkos_kernels_dep]
    kokkos_deps = []
    foreach dep : kokkos_full_deps
        kokkos_deps += dep.partial_dependency(
            includes: true,
            link_args: true,
            links: true,
        )
    endforeach
    kokkos_devices = kokkos_dep.get_variable(cmake: 'Kokkos_DEVICES').split(';')
    # The execution and memory kinds the backend traits report. Kokkos picks
    # its default execution space in this order: a device space, then the host
    # thread spaces, then Serial.
    if 'OPENMPTARGET' in kokkos_devices or 'OPENACC' in kokkos_devices
        error('The Kokkos backend does not support OpenMPTarget or OpenACC')
    endif
    kokkos_execution = 'Serial'
    kokkos_memory = 'Host'
    if 'CUDA' in kokkos_devices
        kokkos_execution = 'Cuda'
        kokkos_memory = 'CudaDevice'
    elif 'HIP' in kokkos_devices
        kokkos_execution = 'Hip'
        kokkos_memory = 'HipDevice'
    elif 'SYCL' in kokkos_devices
        kokkos_execution = 'Sycl'
        kokkos_memory = 'SyclDevice'
    elif 'OPENMP' in kokkos_devices or 'THREADS' in kokkos_devices or 'HPX' in kokkos_devices
        kokkos_execution = 'HostThreads'
    endif
    gpridge_args += [
        '-DGPR_KOKKOS_EXECUTION_KIND=' + kokkos_execution,
        '-DGPR_KOKKOS_MEMORY_KIND=' + kokkos_memory,
    ]
    kokkos_tpls = kokkos_kernels_dep.get_variable(
        cmake: 'KokkosKernels_TPLS',
        default_value: '',
    ).split(';')
    # Kokkos Kernels 5.1 does not export KokkosKernels_TPLS. Its installed
    # configuration header names the same libraries, so a vendor BLAS that
    # the variable does not list is looked up there.
    foreach vendor_blas : ['CUBLAS', 'ROCBLAS']
        if vendor_blas not in kokkos_tpls and cpp_compiler.has_header_symbol(
            'KokkosKernels_config.h',
            'KOKKOSKERNELS_ENABLE_TPL_' + vendor_blas,
            dependencies: kokkos_kernels_dep.partial_dependency(includes: true),
        )
            kokkos_tpls += vendor_blas
        endif
    endforeach
    kokkos_cuda = 'CUDA' in kokkos_devices
    foreach device : ['CUDA', 'HIP', 'SYCL']
        if device in kokkos_devices
            if device == 'CUDA'
                add_languages('cuda', native: false, required: true)
                kokkos_cuda_arch = kokkos_dep.get_variable(
                    cmake: 'Kokkos_CUDA_ARCHITECTURES',
                    default_value: '',
                )
                if kokkos_cuda_arch == '' or kokkos_cuda_arch.contains(';')
                    error(
                        'The Kokkos CUDA installation must export one CUDA architecture',
                    )
                endif
                # Every device unit includes KokkosBackend.h, which takes the
                # execution and memory kinds from the build: the library, its
                # tests and the benchmarks alike.
                gpridge_cuda_args += [
                    '-std=c++20',
                    '-DGPR_LINALG_KOKKOS',
                    '-DGPR_KOKKOS_EXECUTION_KIND=' + kokkos_execution,
                    '-DGPR_KOKKOS_MEMORY_KIND=' + kokkos_memory,
                    '-DEIGEN_NO_CUDA',
                    '-DEIGEN_NO_HIP',
                    '--extended-lambda',
                    '--expt-relaxed-constexpr',
                    '-arch=sm_' + kokkos_cuda_arch,
                    '-Xcompiler=-ffp-contract=off',
                ]
                if get_option('scalar_eigen')
                    gpridge_cuda_args += eigen_policy_args + [
                        '-DGPR_SCALAR_EIGEN',
                    ]
                endif
                if simd_baseline != ''
                    gpridge_cuda_args += ['-Xcompiler=' + simd_arg]
                endif
                # A Kokkos installation with both OpenMP and CUDA refuses a
                # translation unit compiled without OpenMP. Its CMake target
                # carries the flag in a generator expression Meson does not
                # evaluate, so the device units name it and link the runtime.
                if 'OPENMP' in kokkos_devices
                    gpridge_cuda_args += ['-Xcompiler=-fopenmp']
                endif
                kokkos_deps += dependency(
                    'CUDAToolkit',
                    method: 'cmake',
                    modules: ['CUDA::cusolver'],
                    required: true,
                )
                # Driver stubs supply link symbols on CPU build nodes.
                # RUNPATH lets the GPU environment select the installed driver.
                if host_machine.system() == 'linux' and cpp_compiler.has_link_argument(
                    '-Wl,--enable-new-dtags',
                )
                    kokkos_deps += declare_dependency(
                        link_args: ['-Wl,--enable-new-dtags'],
                    )
                endif
                if 'CUBLAS' not in kokkos_tpls
                    error(
                        'The CUDA Kokkos backend requires KokkosKernels_ENABLE_TPL_CUBLAS=ON',
                    )
                endif
            elif device == 'HIP'
                kokkos_deps += dependency(
                    'rocsolver',
                    method: 'cmake',
                    modules: ['roc::rocsolver'],
                    required: true,
                )
                if 'ROCBLAS' not in kokkos_tpls
                    error(
                        'The HIP Kokkos backend requires KokkosKernels_ENABLE_TPL_ROCBLAS=ON',
                    )
                endif
            else
                error(
                    'The Kokkos GP factor supports CPU, CUDA and HIP execution; SYCL dense factorization is unavailable',
                )
            endif
        endif
    endforeach
    # Any Kokkos installation built with OpenMP enabled refuses host C++
    # translation units compiled without -fopenmp (Kokkos_OpenMP_Instance.hpp).
    # Kokkos exports the flag inside a CMake generator expression that Meson
    # does not evaluate, so add Meson's OpenMP dependency unconditionally
    # whenever OPENMP is among kokkos_devices (host-only or CUDA+OpenMP).
    if 'OPENMP' in kokkos_devices
        kokkos_deps += dependency('openmp', language: 'cpp')
        kokkos_links_openmp = true
    endif
    if kokkos_cuda
        # Device dependencies keep their compiler options on the CUDA target.
        # The GP callers use host Eigen buffers and ordinary C++ compilation.
        kokkos_backend = static_library(
            'gpr_kokkos_backend',
            [
                'gpr/linalg/KokkosBackend.cu',
                'gpr/linalg/KokkosMolecularPosterior.cu',
                'gpr/covariance_functions/EnvironmentKokkosAssembly.cu',
            ],
            dependencies: [eigen_dep] + kokkos_full_deps + kokkos_deps,
            include_directories: gpridge_incdirs,
            cuda_args: gpridge_cuda_args,
            pic: true,
            install: false,
        )
        # The environment assembly in this archive is called only by its
        # test, so a plain link would leave it out of the shared library.
        gpridge_link_whole += kokkos_backend
    else
        gpridge_extra_sources += files(
            'gpr/linalg/KokkosBackend.cpp',
            'gpr/linalg/KokkosMolecularPosterior.cpp',
            'gpr/covariance_functions/EnvironmentKokkosAssembly.cpp',
        )
        kokkos_deps = kokkos_full_deps + kokkos_deps
    endif
    gpridge_deps += kokkos_deps
elif linalg_backend == 'stdpar'
    gpridge_args += ['-DGPR_LINALG_STDPAR']
    # stdpar backend requires CBLAS + LAPACKE (e.g. from OpenBLAS) and TBB
    # for std::execution::par_unseq (GCC libstdc++ parallel STL).
    if not get_option('use_openblas')
        gpridge_deps += cpp_compiler.find_library('lapacke', required: true)
        gpridge_deps += cpp_compiler.find_library('cblas', required: true)
    endif
    gpridge_deps += dependency('tbb', required: true)
elif linalg_backend == 'scalapack'
    gpridge_args += ['-DGPR_LINALG_SCALAPACK']
    gpridge_deps += dependency('mpi', language: 'c', required: true)
    scalapack_dep = disabler()
    if openblas_archive != ''
        # When torch is in process with static libopenblas.a, CMake's
        # scalapack-targets.cmake injects INTERFACE_LINK_LIBRARIES "lapack;blas"
        # which resolves to conda's shared libopenblas.so.0 (SIGSEGV at 0x160
        # in inner_small_matrix_thread). Conda libscalapack.so itself also
        # DT_NEEDs libblas.so.3/liblapack.so.3 -> libopenblasp-*.so. Copy and
        # strip those OpenBLAS-backed NEEDED entries and export the referenced
        # Fortran BLAS/LAPACK symbols from static libopenblas.a in libgpridge.
        _sc_search_dirs = []
        if env_libdir != ''
            _sc_search_dirs += [env_libdir]
        else
            _eb_sc = run_command('printenv', 'EBROOTSCALAPACK', check: false).stdout().strip()
            if _eb_sc != ''
                _sc_search_dirs += [_eb_sc / 'lib', _eb_sc / 'lib64']
            endif
            _sc_search_dirs += [
                '/usr/lib',
                '/usr/lib64',
                '/usr/lib/x86_64-linux-gnu',
            ]
        endif
        _sc_so = ''
        foreach _dir : _sc_search_dirs
            if _sc_so == '' and fs.is_file(_dir / 'libscalapack.so')
                _sc_so = _dir / 'libscalapack.so'
            endif
        endforeach
        if _sc_so != ''
            _sc_patch_dir = meson.project_build_root() / 'subprojects' / 'scalapack_stripped'
            _sc_patch_so = _sc_patch_dir / 'libscalapack.so'
            _sc_undef_rsp = _sc_patch_dir / 'scalapack_openblas_undefs.rsp'
            _sc_strip = run_command(
                find_program('python3'),
                meson.project_source_root() / 'scripts' / 'strip_openblas_needed.py',
                '--archive',
                openblas_archive,
                '--write-undef-rsp',
                _sc_undef_rsp,
                _sc_so,
                _sc_patch_so,
                env_libdir,
                check: false,
            )
            if _sc_strip.returncode() != 0
                error(
                    'ScaLAPACK with UMA/metatomic and static libopenblas.a cannot strip OpenBLAS DT_NEEDED from ' + _sc_so + ': ' + _sc_strip.stderr().strip(),
                )
            endif
            scalapack_stripped_dir = _sc_patch_dir
            scalapack_stripped_so = _sc_patch_so
            if fs.is_file(_sc_undef_rsp) and fs.size(_sc_undef_rsp) > 0
                openblas_undef_link_args += ['-Wl,@' + _sc_undef_rsp]
            endif
            scalapack_dep = declare_dependency(
                link_args: ['-L' + scalapack_stripped_dir, '-lscalapack'],
            )
        else
            _scalapack_link = ['-lscalapack']
            if env_libdir != ''
                _scalapack_link = ['-L' + env_libdir] + _scalapack_link
            endif
            if not cpp_compiler.has_multi_link_arguments(_scalapack_link)
                error('scalapack library not found')
            endif
            scalapack_dep = declare_dependency(link_args: _scalapack_link)
        endif
    else
        scalapack_dep = dependency('scalapack', method: 'cmake', required: false)
        if not scalapack_dep.found()
            # -l only: an absolute /usr/lib/libscalapack.so becomes a host RPATH.
            _scalapack_link = ['-lscalapack']
            if env_libdir != ''
                _scalapack_link = ['-L' + env_libdir] + _scalapack_link
            endif
            if not cpp_compiler.has_multi_link_arguments(_scalapack_link)
                error('scalapack library not found')
            endif
            scalapack_dep = declare_dependency(link_args: _scalapack_link)
        endif
    endif
    gpridge_deps += scalapack_dep
elif linalg_backend == 'slate'
    gpridge_args += ['-DGPR_LINALG_SLATE', '-DGPR_LINALG_SCALAPACK']
    slate_kernel_deps = []
    mpi_dep = dependency('mpi', language: 'c', required: true)
    slate_dep = dependency('slate', method: 'cmake', required: true)
    gpridge_deps += [mpi_dep, slate_dep]
    slate_kernel_deps += [mpi_dep, slate_dep]
    scalapack_dep = disabler()
    if openblas_archive != ''
        _sc_search_dirs = []
        if env_libdir != ''
            _sc_search_dirs += [env_libdir]
        else
            _eb_sc = run_command('printenv', 'EBROOTSCALAPACK', check: false).stdout().strip()
            if _eb_sc != ''
                _sc_search_dirs += [_eb_sc / 'lib', _eb_sc / 'lib64']
            endif
            _sc_search_dirs += [
                '/usr/lib',
                '/usr/lib64',
                '/usr/lib/x86_64-linux-gnu',
            ]
        endif
        _sc_so = ''
        foreach _dir : _sc_search_dirs
            if _sc_so == '' and fs.is_file(_dir / 'libscalapack.so')
                _sc_so = _dir / 'libscalapack.so'
            endif
        endforeach
        if _sc_so != ''
            _sc_patch_dir = meson.project_build_root() / 'subprojects' / 'scalapack_stripped'
            _sc_patch_so = _sc_patch_dir / 'libscalapack.so'
            _sc_undef_rsp = _sc_patch_dir / 'scalapack_openblas_undefs.rsp'
            _sc_strip = run_command(
                find_program('python3'),
                meson.project_source_root() / 'scripts' / 'strip_openblas_needed.py',
                '--archive',
                openblas_archive,
                '--write-undef-rsp',
                _sc_undef_rsp,
                _sc_so,
                _sc_patch_so,
                env_libdir,
                check: false,
            )
            if _sc_strip.returncode() != 0
                error(
                    'SLATE/ScaLAPACK with UMA/metatomic and static libopenblas.a cannot strip OpenBLAS DT_NEEDED from ' + _sc_so + ': ' + _sc_strip.stderr().strip(),
                )
            endif
            scalapack_stripped_dir = _sc_patch_dir
            scalapack_stripped_so = _sc_patch_so
            if fs.is_file(_sc_undef_rsp) and fs.size(_sc_undef_rsp) > 0
                openblas_undef_link_args += ['-Wl,@' + _sc_undef_rsp]
            endif
            scalapack_dep = declare_dependency(
                link_args: ['-L' + scalapack_stripped_dir, '-lscalapack'],
            )
        else
            _scalapack_link = ['-lscalapack']
            if env_libdir != ''
                _scalapack_link = ['-L' + env_libdir] + _scalapack_link
            endif
            if not cpp_compiler.has_multi_link_arguments(_scalapack_link)
                error('scalapack library not found')
            endif
            scalapack_dep = declare_dependency(link_args: _scalapack_link)
        endif
    else
        scalapack_dep = dependency('scalapack', method: 'cmake', required: false)
        if not scalapack_dep.found()
            _scalapack_link = ['-lscalapack']
            if env_libdir != ''
                _scalapack_link = ['-L' + env_libdir] + _scalapack_link
            endif
            if not cpp_compiler.has_multi_link_arguments(_scalapack_link)
                error('scalapack library not found')
            endif
            scalapack_dep = declare_dependency(link_args: _scalapack_link)
        endif
    endif
    gpridge_deps += scalapack_dep
    slate_kernel_deps += [
        eigen_dep,
        scalapack_dep,
        dependency('openmp', language: 'cpp', required: true),
    ]
endif

# Link BLAS/LAPACK after linalg_backend so static archives such as
# libopenblas.a (used when torch is in process) satisfy Fortran BLAS
# references (dtrsm_, dgemm_) from static backend archives like
# libkokkoskernels.a instead of leaving them unresolved for libtorch_cpu.
if get_option('use_openblas')
    # OpenBLAS stays linked for ScaLAPACK and for the thread count.
    # EIGEN_USE_BLAS / EIGEN_USE_LAPACKE are not set. That is the
    # fix/build-determinism result (d10772a42; it is not in develop
    # 6df202d77): the macros route the hyperparameter product through
    # OpenBLAS, and the Newton step then changes the oracle count.
    # The GP factor, triangular solve and hyperparameter gradient use
    # Eigen's own blocked kernels. The stable-basis eigenpairs stay on
    # the LAPACK the build linked, not a dlopen of liblapack.so.
    # Threaded reductions stay off in configureLinalgThreads.
    if torch_in_process
        if openblas_archive == ''
            _ob_hint = '$CONDA_PREFIX/lib'
            if env_libdir != ''
                _ob_hint = env_libdir
            endif
            error(
                'use_openblas=true with use_rgpot_uma/use_rgpot_metatomic ' + 'needs static libopenblas.a so cblas_sgemm_batch is not ' + 'exported ahead of libtorch_cpu. Shared libopenblas ' + 'SIGSEGVs at 0x160 in inner_small_matrix_thread on the ' + 'first UmaPot force. Install libopenblas.a under ' + _ob_hint + ' or keep use_openblas=false.',
            )
        endif
        gpridge_deps += openblas_static_dep
    else
        openblas_dep = dependency('openblas', required: true)
        gpridge_deps += openblas_dep
        # Eigen's EIGEN_USE_LAPACKE calls the C wrappers. Some OpenBLAS
        # packages ship those in liblapacke rather than libopenblas.
        lapacke_dep = cpp_compiler.find_library('lapacke', required: false)
        if lapacke_dep.found()
            gpridge_deps += lapacke_dep
        endif
    endif
elif openblas_archive != ''
    # dsyevr_ and dsbevd_ are ordinary link references, not a dlopen of
    # whatever liblapack.so the loader finds. With torch in the process
    # they come from the static archive, so no BLAS DSO is a DT_NEEDED of
    # the library.
    gpridge_deps += openblas_static_dep
else
    # dsyevr_ and dsbevd_ are ordinary link references, not a dlopen of
    # whatever liblapack.so the loader finds. A loaded FlexiBLAS provider
    # supplies LAPACK without linking its implementation libraries directly.
    _flexiblas_dirs = []
    if get_option('eigen_blas_libdir') != ''
        _flexiblas_dirs = [get_option('eigen_blas_libdir')]
    endif
    _flexiblas = dependency('flexiblas', required: false)
    if not _flexiblas.found()
        _flexiblas = cpp_compiler.find_library(
            'flexiblas',
            dirs: _flexiblas_dirs,
            required: false,
        )
    endif
    if _flexiblas.found()
        gpridge_deps += _flexiblas
    else
        _ref_lapack = cpp_compiler.find_library('lapack', required: false)
        _ref_blas = cpp_compiler.find_library('blas', required: false)
        if not _ref_lapack.found()
            error(
                'use_openblas=false needs FlexiBLAS or reference LAPACK for dsyevr_ and dsbevd_.',
            )
        endif
        gpridge_deps += _ref_lapack
        if _ref_blas.found()
            gpridge_deps += _ref_blas
        endif
    endif
endif

if get_option('use_cutlass')
    add_languages('cuda', native: false, required: true)
    gpridge_args += ['-DGPR_HAVE_CUTLASS']
    cuda_dep = dependency('cuda', version: '>=10', required: true, static: false)
    gpulite_dep = subproject('gpulite').get_variable('gpulite_dep')
    gpridge_deps += gpulite_dep
    gpridge_extra_sources += files('gpr/linalg/CutlassGemm.cpp')
    add_project_arguments('-DGPR_HAVE_CUTLASS', language: 'cuda')
    add_project_arguments('-std=c++20', language: 'cuda')
    add_project_arguments('--expt-relaxed-constexpr', language: 'cuda')

    cutlass_include_dir = get_option('cutlass_include_dir')
    cutlass_header_args = []
    if cutlass_include_dir != ''
        cutlass_header_args += ['-I' + cutlass_include_dir]
        add_project_arguments('-I' + cutlass_include_dir, language: 'cuda')
    endif
    if not cpp_compiler.has_header(
        'cutlass/gemm/device/gemm.h',
        args: cutlass_header_args,
    )
        error(
            'use_cutlass=true requires CUTLASS headers. Pass ' + '-Dcutlass_include_dir=/path/to/cutlass/include or install ' + 'CUTLASS on the CUDA compiler include path.',
        )
    endif

    cutlass_cuda_arch = get_option('cutlass_cuda_arch')
    if cutlass_cuda_arch != ''
        add_project_arguments(
            '-arch=sm_' + cutlass_cuda_arch,
            language: 'cuda',
        )
        if cutlass_cuda_arch.startswith('90')
            add_project_arguments('-DGPR_CUTLASS_ARCH_SM90', language: 'cuda')
        elif cutlass_cuda_arch.startswith('89')
            add_project_arguments('-DGPR_CUTLASS_ARCH_SM89', language: 'cuda')
        elif cutlass_cuda_arch.startswith('86')
            add_project_arguments('-DGPR_CUTLASS_ARCH_SM86', language: 'cuda')
        elif cutlass_cuda_arch.startswith('80')
            add_project_arguments('-DGPR_CUTLASS_ARCH_SM80', language: 'cuda')
        elif cutlass_cuda_arch.startswith('75')
            add_project_arguments('-DGPR_CUTLASS_ARCH_SM75', language: 'cuda')
        endif
    endif

    shared_library(
        'gpr_cutlass_gemm',
        files('gpr/linalg/CutlassGemm.cu'),
        dependencies: [cuda_dep],
        link_language: 'cpp',
        install: get_option('do_install'),
    )
endif

# MPI link gate. Distributed backends pull MPI in above; use_mpi=true is
# accepted only with those backends so multi-rank RFF assembly can finish
# through the distributed KernelInverse path.
if get_option('use_mpi') and not distributed_linalg_backend
    error('use_mpi=true requires linalg_backend=scalapack or slate')
endif

if distributed_linalg_backend or get_option('use_mpi')
    gpridge_args += ['-DGPR_HAVE_MPI']
    if not distributed_linalg_backend
        gpridge_deps += dependency('mpi', language: 'c', required: true)
    endif
endif

if not get_option('deterministic_reductions')
    gpridge_args += ['-DGPR_NATIVE_REDUCTIONS']
endif

if get_option('gp_predict_via_pcg')
    gpridge_args += ['-DGPR_PREDICT_VIA_PCG']
endif

gpridge_sources = files(
    'gpr/bo/FreeEnergySurrogate.cpp',
    'gpr/bo/BayesianQuadrature.cpp',
    'gpr/bo/ScalarHyperparameterFit.cpp',
    'gpr/quantum/GaussianSegments.cpp',
    'gpr/quantum/ArcTailNewton.cpp',
    'gpr/quantum/ArcTailOptimizer.cpp',
    'gpr/quantum/ZeroEnergyGeodesic.cpp',
    'gpr/quantum/GaussianTwistedTrace.cpp',
    'gpr/quantum/GaussianTwistedRestriction.cpp',
    'gpr/quantum/TwistedConstraintNewton.cpp',
    'gpr/quantum/MidpointTaylorAction.cpp',
    'gpr/quantum/PotentialPath.cpp',
    'gpr/quantum/HarmonicReference.cpp',
    'gpr/quantum/AmplitudeContinuation.cpp',
    'gpr/quantum/SaddleFamilyRate.cpp',
    'gpr/quantum/ConstrainedFamilyRate.cpp',
    'gpr/quantum/CyclicSoftMode.cpp',
    'gpr/quantum/BoundedStationaryBath.cpp',
    'gpr/quantum/CentralHessianColumns.cpp',
    'gpr/quantum/FrequencyFittedKinetic.cpp',
    'gpr/quantum/GaussianPolynomial.cpp',
    'gpr/numerics/PortableMath.cpp',
    'backend/DistributionFunctions.cpp',
    'gpr/AtomicDimer.cpp',
    'gpr/OptimAbi.cpp',
    'gpr/AtomicDimerInit.cpp',
    'gpr/ParameterDefaults.cpp',
    'gpr/potentials/PotentialWrapper.cpp',
    'gpr/potentials/ActiveGP.cpp',
    'gpr/potentials/ActiveGPPotential.cpp',
    'gpr/potentials/EnginePotential.cpp',
    'gpr/potentials/OracleBatch.cpp',
    'gpr/potentials/AotiPackageIsa.cpp',
    'gpr/potentials/EngineRegistry.cpp',
    'gpr/potentials/RgpotFactory.cpp',
    'gpr/potentials/NestedEngineOracle.cpp',
    'gpr/potentials/GprMeanPotential.cpp',
    'gpr/RuntimeManifest.cpp',
    'gpr/auxiliary/Distance.cpp',
    'gpr/auxiliary/KabschAlign.cpp',
    'gpr/auxiliary/Sha256.cpp',
    'gpr/auxiliary/MlflowFileStore.cpp',
    'gpr/auxiliary/CutoffNeighbors.cpp',
    'gpr/auxiliary/PairCutoff.cpp',
    'gpr/auxiliary/Gradient.cpp',
    'gpr/auxiliary/InverseDistanceDescriptor.cpp',
    'gpr/auxiliary/InternalCoordinates.cpp',
    'gpr/auxiliary/ReactiveAtomTypes.cpp',
    'gpr/auxiliary/ProblemSetUp.cpp',
    'gpr/covariance_functions/ConstantCF.cpp',
    'gpr/covariance_functions/GeodesicHeatEnergyForceKernel.cpp',
    'gpr/covariance_functions/GeodesicCovarianceEvidence.cpp',
    'gpr/covariance_functions/ConstrainedChartCovariance.cpp',
    'gpr/covariance_functions/KernelOperator.cpp',
    'gpr/covariance_functions/ConditionedKernel.cpp',
    'gpr/covariance_functions/ManifoldEnergyForceKernel.cpp',
    'gpr/covariance_functions/Matern52.cpp',
    'gpr/covariance_functions/SpectralMaternPullbackKernel.cpp',
    'gpr/covariance_functions/SpeciesEnvironmentKernel.cpp',
    'gpr/covariance_functions/AdditivePairKernel.cpp',
    'gpr/covariance_functions/SexpatCF.cpp',
    'gpr/covariance_functions/SexpatOperator.cpp',
    'gpr/dimer/Dimer.cpp',
    'gpr/irc/IRCDriver.cpp',
    'gpr/linalg/DenseLLTInverse.cpp',
    'gpr/linalg/OzakiScheme.cpp',
    'gpr/linalg/PredictProduct.cpp',
    'gpr/linalg/TrainingProduct.cpp',
    'gpr/linalg/TrainingCholesky.cpp',
    'gpr/linalg/schemeii/SchemeII.cpp',
    'gpr/linalg/TwoStageEigen.cpp',
    'gpr/linalg/ArrowheadEigen.cpp',
    'gpr/linalg/CusolverInverse.cpp',
    'gpr/linalg/CusolverEigh.cpp',
    'gpr/linalg/ProbeExecutor.cpp',
    'gpr/linalg/MpiCommunicator.cpp',
    'gpr/linalg/BackendContext.cpp',
    'gpr/linalg/LocalExecutor.cpp',
    'gpr/linalg/LinalgThreads.cpp',
    'gpr/linalg/linop/CostModel.cpp',
    'gpr/linalg/linop/CovarianceSolver.cpp',
    'gpr/linalg/linop/Krylov.cpp',
    'gpr/linalg/linop/Operator.cpp',
    'gpr/linalg/linop/Preconditioner.cpp',
    'gpr/linalg/TeamFactor.cpp',
    'gpr/linalg/TeamEigen.cpp',
    'gpr/linalg/EnvironmentGpuExecutor.cpp',
    'gpr/capi/gpridge_c.cpp',
    'gpr/neb/AcquisitionStrategy.cpp',
    'gpr/neb/oie/AcquisitionPolicy.cpp',
    'gpr/neb/GPNEB.cpp',
    'gpr/neb/LocalGP.cpp',
    'gpr/neb/PairSplineModel.cpp',
    'gpr/neb/BandTrace.cpp',
    'gpr/neb/EonRelaxClient.cpp',
    'gpr/neb/RgsaddleClient.cpp',
    'gpr/neb/NEBPath.cpp',
    'gpr/neb/OCINEBController.cpp',
    'gpr/neb/OuterIterCompositionTrace.cpp',
    'gpr/neb/TrustGuard.cpp',
    'gpr/neb/SaddlePolish.cpp',
    'gpr/neb/VibrationalIndexGate.cpp',
    'gpr/ml/ARDGridSearch.cpp',
    'gpr/ml/FactorizedLikelihood.cpp',
    'gpr/ml/GaussianProcessRegression.cpp',
    'gpr/PublicLayout.cpp',
    'gpr/ml/ObservationAcquisition.cpp',
    'gpr/ml/RgminObjective.cpp',
    'gpr/ml/gp/BMA.cpp',
    'gpr/ml/gp/CovarianceAssembly.cpp',
    'gpr/ml/gp/Decompose.cpp',
    'gpr/ml/gp/RigidNullDeflation.cpp',
    'gpr/ml/gp/EnergyGradient.cpp',
    'gpr/ml/gp/DevicePosterior.cpp',
    'gpr/ml/gp/KrylovObjective.cpp',
    'gpr/ml/gp/Hessian.cpp',
    'gpr/ml/gp/INLA.cpp',
    'gpr/ml/gp/PairLocalKernel.cpp',
    'gpr/ml/gp/LaplacePosterior.cpp',
    'gpr/ml/gp/HyperparameterPosterior.cpp',
    'gpr/ml/gp/LaplaceSlice.cpp',
    'gpr/ml/gp/Optimize.cpp',
    'gpr/ml/gp/Predict.cpp',
    'gpr/ml/gp/ActivePosterior.cpp',
    'gpr/ml/gp/RobustRows.cpp',
    'gpr/ml/gp/RFF.cpp',
    'gpr/ml/gp/RFFSelection.cpp',
    'gpr/ml/gp/AtomicEnvironment.cpp',
    'gpr/ml/gp/StableBasis.cpp',
    'gpr/ml/gp/LowRankSolve.cpp',
    'gpr/ml/gp/DerivativeSKI.cpp',
    'gpr/ml/gp/IterGP.cpp',
    'gpr/ml/UncertaintyAwareSaddle.cpp',
    'gpr/ml/gp/DerivativeVecchia.cpp',
    'gpr/ml/gp/SVGD.cpp',
    'gpr/ml/gp/Variance.cpp',
    'gpr/ml/NoiseGridSearch.cpp',
    'gpr/ml/PosteriorDerivatives.cpp',
    'gpr/ml/BayesianModelAveraging.cpp',
    'gpr/ml/LaplaceINLA.cpp',
    'gpr/ml/laplace/TCovSecondOrder.cpp',
    'gpr/ml/laplace/SteinVariational.cpp',
    'gpr/ml/laplace/SliceSampler.cpp',
    'gpr/ml/laplace/PsisLaplace.cpp',
    'gpr/ml/ObservationLikelihood.cpp',
    'gpr/ml/RandomFourierFeatures.cpp',
    'gpr/ml/RFFModel.cpp',
    'gpr/ml/AtomicInducingPosterior.cpp',
    'gpr/ml/StudentTProcessRegression.cpp',
    'gpr/ml/ScaleFreeTrustRegion.cpp',
    'gpr/ml/TrustRadius.cpp',
    'gpr/observation_models/LikGaussian.cpp',
    'gpr/optimization/GPMinimizer.cpp',
    'gpr/optimization/SecantHessian.cpp',
    'gpr/optimization/HarmonicPrefactor.cpp',
    'gpr/optimization/LBFGS.cpp',
    'gpr/optimization/SketchedHessianH0.cpp',
    'gpr/prior/PriorGaussian.cpp',
    'gpr/prior/PriorLogNormal.cpp',
    'gpr/prior/PriorLogUnif.cpp',
    'gpr/prior/PriorSqrtt.cpp',
    'gpr/prior/PriorT.cpp',
    'gpr/prior/PriorUnif.cpp',
    'managers/io/FileManager.cpp',
    'managers/io/ReadConLoader.cpp',
    'managers/io/SeedKernel.cpp',
    'managers/io/GpState.cpp',
)
gpridge_sources += gpridge_extra_sources

if distributed_linalg_backend
    # ScalapackPDPotrfInverse routes KernelInverse ops through distributed
    # factor / solve kernels. The SLATE backend shares the BLACS buffer
    # ownership and swaps the factorization kernel under GPR_LINALG_SLATE.
    gpridge_sources += files(
        'gpr/linalg/ScalapackPDPotrfInverse.cpp',
    )
endif

if linalg_backend == 'slate'
    slate_kernels_lib = static_library(
        'gpr_slate_kernels',
        files('gpr/linalg/SlateKernels.cpp'),
        include_directories: gpridge_incdirs,
        dependencies: slate_kernel_deps,
        cpp_args: gpridge_args,
        install: false,
    )
    gpridge_link_with += slate_kernels_lib
endif

hwy_feature = get_option('use_highway')
hwy_dep = dependency('libhwy', method: 'pkg-config', required: hwy_feature)
if hwy_dep.found()
    gpridge_args += ['-DUSE_HIGHWAY']
    gpridge_deps += hwy_dep
    gpridge_sources += files(
        'gpr/auxiliary/DistanceHwy.cpp',
        'gpr/auxiliary/GradientHwy.cpp',
    )
endif

stdpar_feature = get_option('use_stdpar')
stdpar_dep = dependency('tbb', required: stdpar_feature)
stdpar_usable = false
if stdpar_dep.found()
    stdpar_usable = cpp_compiler.links(
        '''
#include <algorithm>
#include <execution>
#include <tbb/task_arena.h>
int main() {
    int values[] = {0, 0};
    tbb::task_arena arena(1);
    arena.execute([&] {
        std::for_each(std::execution::par, values, values + 2,
                      [](int& value) { ++value; });
    });
    return values[0] != 1;
}
''',
        name: 'TBB task arena and parallel STL',
        dependencies: stdpar_dep,
        required: stdpar_feature,
    )
endif
if stdpar_usable
    gpridge_args += ['-DGPR_USE_STDPAR']
    gpridge_deps += stdpar_dep
endif

# Optional runtime hooks stay null unless the device library defines them.
# Driver instrumentation shares the application's ordinary ELF namespace.
environment_runtime_link_args = [
    '-Wl,-z,nodynamic-undefined-weak',
    # The device runtime requires libc lifecycle, TLS and environment support.
    # Required imports stay strong; absent accelerator hooks bind to null.
    '-Wl,-u,__cxa_finalize',
    '-Wl,-u,__pthread_key_create',
    '-Wl,-u,_environ',
    # libasan intercepts the fixture's libc calls, so --as-needed drops
    # libc and crtbegin's __cxa_finalize is left undefined.
    '-Wl,--no-as-needed',
    '-lc',
    '-lpthread',
]
stdpar_gpu_compiler = find_program(
    'nvc++',
    required: get_option('use_stdpar_gpu'),
)
if stdpar_gpu_compiler.found()
    custom_target(
        'stdpar_environment_gpu',
        input: 'gpr/covariance_functions/EnvironmentStdparGpu.cpp',
        output: 'libgpr_stdpar_environment.so',
        depend_files: files(
            'gpr/covariance_functions/EnvironmentGpuApi.h',
            'gpr/covariance_functions/EnvironmentKernelWork.h',
            'gpr/covariance_functions/GaussianEnvironmentWeights.h',
            'scripts/stdpar-environment.map',
        ),
        command: [
            stdpar_gpu_compiler,
            '-std=c++20',
            '-stdpar=gpu',
            '-gpu=' + get_option('stdpar_gpu_arch') + ',managed,nofma',
            '-cudalib=cublas',
            '-O3',
            '-shared',
            '-fpic',
            '-static-nvidia',
            # Managed allocations beyond the runtime pool call weak hooks.
            # Require their archive members inside the isolated device library.
            '-Wl,-u,__pgi_uacc_cudaMemAllocManaged',
            '-Wl,-u,__pgi_uacc_cudaMemFree',
            '-Wl,--version-script=' + meson.project_source_root() / 'scripts/stdpar-environment.map',
            '@INPUT@',
            '-o',
            '@OUTPUT@',
        ] + environment_runtime_link_args,
        build_by_default: true,
        install: get_option('do_install'),
        install_dir: get_option('libdir'),
    )
endif

if (get_option('use_openmp') and not distributed_linalg_backend) or get_option(
    'use_openmp_local_oracle',
)
    omp_dep = dependency('openmp', language: 'cpp', required: false)
    if (
        not omp_dep.found()
        and host_machine.system() == 'darwin'
        and cpp_compiler.get_id() == 'clang'
    )
        # Meson's Apple Clang OpenMP lookup only probes Homebrew's libomp
        # prefix. Fall back to compiler header/library lookup so staged or
        # conda-forge libomp prefixes on CPPFLAGS/LDFLAGS work.
        _omp_lib = cpp_compiler.find_library('omp', required: false)
        if _omp_lib.found() and cpp_compiler.has_header(
            'omp.h',
            args: ['-Xpreprocessor', '-fopenmp'],
        )
            omp_dep = declare_dependency(
                compile_args: ['-Xpreprocessor', '-fopenmp'],
                dependencies: [_omp_lib],
            )
        endif
    endif
    if not omp_dep.found()
        error('Dependency "openmp" not found')
    endif
endif

if get_option('use_openmp')
    # Project-level OpenMP is incompatible with distributed linear algebra:
    # distributed tile assembly saturates cores via MPI ranks, and the
    # threaded BLAS used by factor / solve kernels contends with
    # `#pragma omp parallel for` regions in the gradient kernels. Empirically
    # this oversubscribes the host (np * OMP_NUM_THREADS easily exceeds the
    # core count) and regresses the cuh2 single-rank wall by ~2x even at
    # OMP_NUM_THREADS=1 because the per-region team setup dominates over the
    # tiny inner loops. Project-level OpenMP is intended for the eigen /
    # stdpar backends where MPI is not in play.
    #
    # For the per-rank local-oracle path (serial_per_rank=true: the SVGD
    # particle gradient on each rank, with no MPI collectives) use
    # use_openmp_local_oracle instead. That carve-out activates only inside
    # the local oracle regions, never inside any code that enters
    # distributed factor / solve kernels or MPI_Allreduce.
    if distributed_linalg_backend
        error(
            'use_openmp=true is incompatible with distributed linalg_backend. ' + 'Pick one: distributed factorisation parallelises the hot path via MPI ' + 'ranks (use bench-mpi-scaling), and OpenMP threading on top ' + 'oversubscribes the host. For OpenMP scaling benchmarks, build ' + 'with -Dlinalg_backend=eigen -Duse_openmp=true and use ' + 'bench-omp-scaling. For per-rank gradient threading on top of ' + 'distributed MPI use -Duse_openmp_local_oracle=true.',
        )
    endif
    gpridge_args += ['-DUSE_OPENMP']
    gpridge_deps += omp_dep
endif

if get_option('use_openmp_local_oracle')
    # Carve-out OpenMP for the local-oracle per-rank gradient path only.
    #
    # The serial_per_rank=true branches inside applyCovarianceFunction and
    # calculateGradientWithCovFunc run entirely on the rank-local heap;
    # they assemble K(theta_k) and the per-hyperparameter dK_k matrices
    # without entering any MPI / ScaLAPACK collective (no pdpotrf, no
    # pdtrsm, no MPI_Allreduce). An `#pragma omp parallel for` over the
    # per-pairtype outer loop in those branches therefore cannot contend
    # with the project-level MPI ranks: each MPI rank owns a different
    # SVGD particle, the gradient compute is fully local, and the OMP
    # team multiplies useful work per rank rather than adding contention.
    #
    # Enabling the carve-out without enabling project-level use_openmp
    # ensures that the standard MAP / SCG path (which DOES enter pdpotrf /
    # pdtrsm via the distributed assembly) keeps its single-threaded BLAS
    # behaviour. Only the local oracle regions, gated by both
    # GPR_OPENMP_LOCAL_ORACLE and _OPENMP, activate parallelism.
    gpridge_args += ['-DGPR_OPENMP_LOCAL_ORACLE']
    if not get_option('use_openmp')
        gpridge_deps += omp_dep
    endif
endif

if get_option('use_highs')
    gpridge_args += ['-DUSE_HIGHS=TRUE']
    highs_proj = subproject('highs')
    gpridge_deps += highs_proj.get_variable('highs_dep')
    gpridge_incdirs += highs_proj.get_variable('_incdirs')
endif

if get_option('use_ceres')
    gpridge_args += ['-DUSE_CERES=TRUE']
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
    gpridge_deps += ceres_dep
    gpridge_sources += files('gpr/ml/Ceres.cpp')
endif

if get_option('use_hdf5')
    gpridge_args += ['-DWITH_HDF5']
    # Direct HDF5 C API (via our thin managers/io/H5Dump wrapper). Replaces
    # HighFive: its CMake config hardcoded the HDF5::HDF5 target it was built
    # against, which SONAME-pinned the final binary to whatever HDF5 shipped
    # in that feedstock -- defeating EESSI-module HDF5 at link time.
    # Prefer $CONDA_PREFIX/lib over pkg-config. A system hdf5.pc (HDF5 2.x
    # on a rolling distribution) otherwise wins, meson RPATHs /usr/lib, and libmpi.so.40
    # resolves to the distro Open MPI. The generic detector probes h5cc
    # and system CMake configs, which can resolve to the distribution's
    # HDF5 while the compile includes come from the environment --
    # H5check_version then aborts at runtime on the version mismatch.
    # The floor is HDF5 1.12.0, the first release with H5Fis_accessible
    # (managers/io/H5Dump.cpp). The $CONDA_PREFIX library is not versioned.
    hdf5_dep = dependency(
        'hdf5',
        language: 'c',
        method: 'pkg-config',
        version: '>=1.12',
        required: false,
    )
    if env_libdir != ''
        hdf5_lib = cpp_compiler.find_library(
            'hdf5',
            dirs: [env_libdir],
            required: false,
        )
        if hdf5_lib.found()
            hdf5_hl_lib = cpp_compiler.find_library(
                'hdf5_hl',
                dirs: [env_libdir],
                required: false,
            )
            # A pixi env sits inside the source tree, where Meson refuses an
            # absolute include_directories, so pass the prefix as a flag.
            hdf5_cargs = []
            if fs.is_dir(conda_prefix / 'include')
                hdf5_cargs = ['-isystem', conda_prefix / 'include']
            endif
            hdf5_libs = [hdf5_lib]
            if hdf5_hl_lib.found()
                hdf5_libs += hdf5_hl_lib
            endif
            hdf5_dep = declare_dependency(
                dependencies: hdf5_libs,
                compile_args: hdf5_cargs,
            )
        endif
    endif
    if not hdf5_dep.found()
        hdf5_dep = dependency(
            'hdf5',
            language: 'c',
            version: '>=1.12',
            required: true,
        )
    endif
    gpridge_deps += hdf5_dep
    gpridge_sources += files('managers/io/H5Dump.cpp')
endif


if get_option('use_mkl')
    message('Be warned, MKL has not been tested extensively!')
    mkldep = dependency('mkl-dynamic-ilp64-iomp', required: true)
    gpridge_args += ['-DEIGEN_USE_MKL_ALL']
    add_project_link_arguments(
        '-lmkl_intel_lp64',
        '-lmkl_core',
        '-lmkl_sequential',
        language: 'cpp',
    )
endif

# readcon-core is the structure reader and writer. It reads the non-CON
# formats through rkr_read_chemfiles_first when it is built with its
# chemfiles cargo feature, which the subproject call below turns on.
if get_option('use_chemfiles')
    error(
        'use_chemfiles was removed: readcon-core reads the non-CON formats; build it with -Dreadcon-core:cargo_features=chemfiles',
    )
endif
if not get_option('use_readcon')
    error(
        'readcon-core is a required dependency of gpridge for structure I/O; -Duse_readcon=false is not a supported build',
    )
endif
gpridge_args += ['-DUSE_READCON']
readcon_proj = subproject(
    'readcon-core',
    default_options: [
        'with_tests=false',
        'with_examples=false',
        # The chemfiles feature reads the non-CON formats (XYZ, PDB, ...).
        'cargo_features=chemfiles',
    ],
)
readcon_dep = readcon_proj.get_variable('readcon_dep')
if macos_wheel
    readcon_shared = readcon_proj.get_variable('readcon_cargo')[0]
    macos_wheel_rust_libraries += readcon_shared
    readcon_dep = declare_dependency(
        dependencies: readcon_dep.partial_dependency(
            compile_args: true,
            includes: true,
        ),
        link_with: readcon_shared,
    )
endif
gpridge_deps += readcon_dep

readcon_db_opt = get_option('use_readcon_db')
use_readcon_db = false
readcon_db_built_here = false
if not readcon_db_opt.disabled()
    # auto resolves through the wrap as the option says: a dependency
    # that is not required does not fall back to a subproject unless
    # asked to, and a build without the archive leaves gprn refusing its
    # default --gp-observation-archive.
    readcon_db_dep = dependency(
        'readcon-db',
        version: '>=0.1.8',
        required: readcon_db_opt.enabled(),
        allow_fallback: true,
    )
    if readcon_db_dep.found()
        gpridge_args += ['-DUSE_READCON_DB']
        if readcon_db_dep.type_name() == 'internal'
            readcon_db_built_here = true
            if macos_wheel
                readcon_db_shared = subproject('readcon-db').get_variable(
                    'readcon_cargo',
                )[0]
                macos_wheel_rust_libraries += readcon_db_shared
                readcon_db_dep = declare_dependency(
                    dependencies: readcon_db_dep.partial_dependency(
                        compile_args: true,
                        includes: true,
                    ),
                    link_with: readcon_db_shared,
                )
            endif
        endif
        gpridge_deps += readcon_db_dep
        use_readcon_db = true
    endif
endif

rgmin_opt = get_option('use_rgmin')
if rgmin_opt.disabled()
    error(
        'rgmin is a required dependency of gpridge. -Duse_rgmin=disabled is not a supported build; leave use_rgmin enabled (the default).',
    )
endif
# required: false so a missing rgmin raises the message below. allow_fallback
# builds the wrap when no installed rgmin provides the dependency name.
rgmin_dep = dependency('rgmin', required: false, allow_fallback: true)
if not rgmin_dep.found()
    error(
        'rgmin could not be found or built. gpridge requires rgmin (the subprojects/rgmin.wrap pin, or an installed dependency named rgmin). Building the wrap needs Rust 1.89 or newer and libclang; set LIBCLANG_PATH to the directory that contains libclang.so.',
    )
endif
rgmin_link_dep = []
if rgmin_dep.found()
    # The C ABI gpridge calls: major 1, minor 68 or newer (66 adds
    # rgmin_minimize_hvp_precond, 68 the value noise of
    # rgmin_control_t). Keep in step with GPR_RGMIN_ABI_* in
    # gpr/ml/RgminAbi.h.
    # The header is read through the dependency: its own include
    # directories for the subproject, the dependency for an installed
    # rgmin. gpr/ml/RgminAbi.h repeats the test at compile time for any
    # other provider.
    rgmin_cpp = meson.get_compiler('cpp')
    rgmin_abi_prefix = '#include <rgmin.h>'
    rgmin_abi_major = ''
    rgmin_abi_minor = ''
    if rgmin_dep.type_name() == 'internal'
        rgmin_sub = subproject('rgmin', required: false)
        if rgmin_sub.found()
            # The rgmin of a parent project may not say, and it is not built
            # yet. The run-time check in gpr/ml/RgminAbi.h then finds it.
            if not rgmin_sub.get_variable('rgmin_has_highs', true)
                error(
                    'gpridge needs rgmin with HiGHS, which keeps the hyperparameters of an L-BFGS fit inside their bounds: without it every such fit fails. Leave -Drgmin:rgmin_features at capi,highs and set LIBCLANG_PATH to the directory that contains libclang.so.',
                )
            endif
            rgmin_incdir = rgmin_sub.get_variable('_incdir', [])
            rgmin_abi_major = rgmin_cpp.get_define(
                'RGMIN_ABI_VERSION_MAJOR',
                prefix: rgmin_abi_prefix,
                include_directories: rgmin_incdir,
            )
            rgmin_abi_minor = rgmin_cpp.get_define(
                'RGMIN_ABI_VERSION_MINOR',
                prefix: rgmin_abi_prefix,
                include_directories: rgmin_incdir,
            )
        else
            message(
                'rgmin is provided by a parent project; its ABI is checked by static_assert at compile time',
            )
            rgmin_abi_major = '1'
            rgmin_abi_minor = '68'
        endif
    else
        rgmin_abi_major = rgmin_cpp.get_define(
            'RGMIN_ABI_VERSION_MAJOR',
            prefix: rgmin_abi_prefix,
            dependencies: rgmin_dep,
        )
        rgmin_abi_minor = rgmin_cpp.get_define(
            'RGMIN_ABI_VERSION_MINOR',
            prefix: rgmin_abi_prefix,
            dependencies: rgmin_dep,
        )
        # Only the library itself knows. When the probe cannot build or
        # start, the run-time check in gpr/ml/RgminAbi.h is left.
        if meson.can_run_host_binaries()
            rgmin_probe_args = ['-I' + meson.project_source_root()]
            rgmin_libdir = rgmin_dep.get_variable(
                pkgconfig: 'libdir',
                default_value: '',
            )
            if rgmin_libdir != '' and host_machine.system() != 'windows'
                rgmin_probe_args += '-Wl,-rpath,' + rgmin_libdir
            endif
            rgmin_probe = rgmin_cpp.run(
                '''#include "gpr/ml/RgminAbi.h"
int main() { return gpr::rgmin_abi::missingHighs().empty() ? 0 : 3; }''',
                args: rgmin_probe_args,
                dependencies: rgmin_dep,
                name: 'installed rgmin has HiGHS',
            )
            if rgmin_probe.compiled() and rgmin_probe.returncode() == 3
                error(
                    'gpridge needs rgmin with HiGHS, which keeps the hyperparameters of an L-BFGS fit inside their bounds: without it every such fit fails. The installed rgmin has none. Install it again with --features capi,highs, or build the bundled one with --force-fallback-for=rgmin.',
                )
            endif
        endif
    endif
    if rgmin_abi_major != '1' or rgmin_abi_minor == '' or rgmin_abi_minor.to_int() < 68
        error(
            'rgmin C ABI 1.68 or a newer minor of major 1 is required; the rgmin found declares @0@.@1@ (or its rgmin.h was not found)'.format(
                rgmin_abi_major,
                rgmin_abi_minor,
            ),
        )
    endif
    gpridge_args += ['-DUSE_RGMIN']
    # Headers and -DUSE_RGMIN stay on every target. The static
    # archive is linked into libgpridge, which exports rgmin_*.
    if macos_wheel and rgmin_dep.type_name() == 'internal'
        rgmin_shared = rgmin_sub.get_variable('rgmin_cargo')[0]
        macos_wheel_rust_libraries += rgmin_shared
        rgmin_link_dep = [declare_dependency(link_with: rgmin_shared)]
    else
        rgmin_link_dep = [rgmin_dep]
    endif
    gpridge_deps += rgmin_dep.partial_dependency(
        includes: true,
        compile_args: true,
    )
    gpridge_deps += dependency('threads')
    # bfgs_hessian_update is not in the pinned C header. The guard
    # turns the call on only after a pin exports it. An internal
    # dependency cannot be passed to has_header_symbol.
    has_bfgs_export = false
    if rgmin_dep.type_name() == 'internal'
        if is_variable('rgmin_incdir')
            has_bfgs_export = cpp_compiler.has_header_symbol(
                'rgmin.h',
                'rgmin_bfgs_hessian_update',
                prefix: '#include <stdint.h>',
                include_directories: rgmin_incdir,
            )
        endif
    else
        has_bfgs_export = cpp_compiler.has_header_symbol(
            'rgmin.h',
            'rgmin_bfgs_hessian_update',
            prefix: '#include <stdint.h>',
            dependencies: rgmin_dep,
        )
    endif
    if has_bfgs_export
        gpridge_args += ['-DGPR_RGMIN_BFGS_HESSIAN']
    endif
    # sr1_hessian_update is pub(crate) on the pin. The same patch
    # exports it. The guard turns the call on only after the header
    # declares the symbol.
    has_sr1_export = false
    if rgmin_dep.type_name() == 'internal'
        if is_variable('rgmin_incdir')
            has_sr1_export = cpp_compiler.has_header_symbol(
                'rgmin.h',
                'rgmin_sr1_hessian_update',
                prefix: '#include <stdint.h>',
                include_directories: rgmin_incdir,
            )
        endif
    else
        has_sr1_export = cpp_compiler.has_header_symbol(
            'rgmin.h',
            'rgmin_sr1_hessian_update',
            prefix: '#include <stdint.h>',
            dependencies: rgmin_dep,
        )
    endif
    if has_sr1_export
        gpridge_args += ['-DGPR_RGMIN_SR1_HESSIAN']
    endif
endif

# Installed files no test links. The install consumer runs
# `meson install --no-rebuild`, so these have to be in its depends or
# install stops on the first one that was never built.
cinstall_targets = []

# The global stage before the local MAP fit: anneal's box ensemble over
# the hyperparameter box, driven through the rgmin callbacks.
# auto, the unset default, follows rgmin. An explicit enable with rgmin
# off is an error below; it is not turned off quietly. Promoting auto to
# enabled is what reaches the wrap: a dependency left at auto does not,
# and the stage would vanish with no error.
anneal_opt = get_option('use_anneal')
anneal_built_here = false
rgmin_found = false
if is_variable('rgmin_dep')
    rgmin_found = rgmin_dep.found()
endif
if anneal_opt.auto()
    anneal_opt = anneal_opt.enable_auto_if(rgmin_found)
    anneal_opt = anneal_opt.disable_auto_if(not rgmin_found)
endif
if anneal_opt.enabled() and rgmin_found
    anneal_dep = dependency(
        'anneal-core',
        required: true,
        allow_fallback: true,
        default_options: [
            'with_tests=false',
            'with_examples=false',
            'with_cpp=false',
        ],
    )
    if anneal_dep.found()
        gpridge_args += ['-DUSE_ANNEAL']
        anneal_project = subproject('anneal')
        # cbindgen writes this header into the build tree. The pin also has
        # a target that writes include/anneal-core.h into the git checkout.
        # Nothing in this build depends on that target: a test build must
        # leave the pin's tracked files untouched.
        anneal_header = anneal_project.get_variable('anneal_header_build')
        _anneal_raw = anneal_project.get_variable('anneal_cargo')
        if host_machine.system() == 'linux' and anneal_dep.type_name() == 'internal'
            # objcopy's default follows how binutils was built. -D makes the
            # ar header deterministic even when that default stores the wall
            # clock. The rewrite is a build output; the pin's script stays
            # the upstream file.
            anneal_archive = custom_target(
                'anneal-deterministic-archive',
                input: _anneal_raw,
                output: 'libanneal_core.a',
                command: [
                    find_program('objcopy'),
                    '--enable-deterministic-archives',
                    '@INPUT@',
                    '@OUTPUT@',
                ],
                build_by_default: true,
            )
        else
            anneal_archive = _anneal_raw
        endif
        cinstall_targets += anneal_header
        openblas_uma_link_depends += anneal_archive
        # includes keeps dlpack on the search path. sources stays off so
        # the checkout header target is not built. link_args stays off so
        # the link uses the sealed archive rather than the cargo output.
        gpridge_deps += anneal_dep.partial_dependency(
            compile_args: true,
            includes: true,
            link_args: false,
            links: false,
            sources: false,
        )
        # The partial above drops the archive path and, with it, the nested
        # Rust system libraries. Restore the ones the pin's dependency adds.
        if anneal_dep.type_name() == 'internal'
            anneal_built_here = true
            gpridge_deps += dependency('threads')
            if host_machine.system() == 'linux'
                gpridge_deps += [
                    cpp_compiler.find_library('dl', required: true),
                    cpp_compiler.find_library('m', required: true),
                ]
            elif host_machine.system() == 'windows'
                gpridge_deps += [
                    cpp_compiler.find_library('ws2_32', required: true),
                    cpp_compiler.find_library('userenv', required: true),
                    cpp_compiler.find_library('bcrypt', required: true),
                    cpp_compiler.find_library('ntdll', required: true),
                ]
            endif
        endif
        if macos_wheel
            # Anneal's archive embeds its own Rust dependencies. Expose only
            # the Anneal C ABI so consumers bind to their selected libraries.
            anneal_exports = [
                '_anneal_box_config_default',
                '_anneal_box_minimize',
                '_anneal_last_error',
            ]
            anneal_link_args = []
            foreach symbol : anneal_exports
                anneal_link_args += '-Wl,-u,' + symbol + ',-exported_symbol,' + symbol
            endforeach
            anneal_wheel_library = shared_library(
                'gpr_anneal',
                dependencies: [dependency('threads'), dependency('libzstd')],
                link_with: anneal_archive,
                link_args: anneal_link_args,
                link_language: 'cpp',
                install: true,
                install_dir: gpr_wheel_libdir,
            )
            gpridge_deps += declare_dependency(
                sources: anneal_header,
                link_with: anneal_wheel_library,
            )
        elif get_option('default_library') == 'static' and anneal_dep.type_name() == 'internal'
            # A static libgpridge is a thin archive, and ar refuses to
            # absorb the cargo-built archive handed over as a source. The
            # archive stays a link argument; link_depends orders it.
            gpridge_deps += declare_dependency(
                sources: anneal_header,
                link_args: [anneal_archive.full_path()],
            )
        else
            gpridge_deps += declare_dependency(
                sources: [anneal_header, anneal_archive],
                link_args: [anneal_archive.full_path()],
            )
        endif
        if get_option('with_tests')
            anneal_test_cargo = find_program('cargo', required: true)
            anneal_test_manifest = (
                fs.is_dir(wrap_source_root / 'anneal') ? wrap_source_root : meson.project_source_root() / 'subprojects'
            ) / 'anneal' / 'Cargo.toml'
            # One target directory for the harness build and the run. The
            # test profile keeps debug assertions and overflow checks, so it
            # is a separate graph from the release archive above. It leaves
            # the debug information out, which a panic does not need to name
            # its file and line: the compilers of the harnesses run beside the
            # C++ ones and share the memory with them.
            anneal_test_target_dir = meson.current_build_dir() / 'anneal-cargo-target'
            anneal_test_env = [
                'CARGO_PROFILE_TEST_DEBUG=0',
                'CARGO_PROFILE_TEST_OPT_LEVEL=3',
                'CARGO_PROFILE_TEST_DEBUG_ASSERTIONS=true',
                'CARGO_PROFILE_TEST_OVERFLOW_CHECKS=true',
            ]
            anneal_cargo_tests_py = files('scripts/anneal_cargo_tests.py')
            # Harnesses are built with the library. The timed test runs the
            # short binaries. Packaging, compile-fail probes, the replica
            # ladder, and the longer Lennard-Jones searches run in the
            # separate anneal-slow suite.
            anneal_test_build = custom_target(
                'anneal-cargo-test-build',
                output: 'anneal-cargo-tests.json',
                command: [
                    find_program('python3'),
                    anneal_cargo_tests_py,
                    'build',
                    '--cargo',
                    anneal_test_cargo.full_path(),
                    '--manifest',
                    anneal_test_manifest,
                    '--target-dir',
                    anneal_test_target_dir,
                    '--list',
                    '@OUTPUT@',
                ],
                env: anneal_test_env,
                build_always_stale: true,
                build_by_default: true,
                console: true,
            )
            anneal_test_run = [
                anneal_cargo_tests_py,
                'run',
                '--cargo',
                anneal_test_cargo.full_path(),
                '--manifest',
                anneal_test_manifest,
                '--target-dir',
                anneal_test_target_dir,
                '--list',
                anneal_test_build,
            ]
            test(
                'anneal-cargo-tests',
                find_program('python3'),
                args: anneal_test_run + ['--select', 'fast'],
                env: anneal_test_env,
                depends: [anneal_test_build],
                is_parallel: false,
                timeout: 60,
            )
            test(
                'anneal-cargo-slow',
                find_program('python3'),
                args: anneal_test_run + ['--select', 'slow'],
                env: anneal_test_env,
                depends: [anneal_test_build],
                is_parallel: false,
                suite: 'anneal-slow',
                timeout: 1200,
            )
        endif
    endif
elif anneal_opt.enabled()
    error(
        'use_anneal=enabled needs rgmin, which is a required dependency of gpridge',
    )
endif
# zstd follows the archives this build actually compiles. System libzstd
# is one link, on every OS, and only when pkg-config found it so the
# cargo wrapper did not vendor the objects. A missing development package
# is fine for a single archive. Two archives would each define the ZSTD
# symbols, so that configuration stops here with the package name.
zstd_archives = []
if readcon_db_built_here
    zstd_archives += ['readcon-db']
endif
if anneal_built_here
    zstd_archives += ['anneal']
endif
if zstd_archives.length() > 0
    if zstd_use_pkg_config
        gpridge_deps += zstd_pc
    elif zstd_archives.length() > 1
        if zstd_static_non_pic
            error(
                'libzstd.pc provides only a non-PIC static libzstd.a, which zstd-sys 2.1.x (.statik(true)) cannot link into a cdylib, and @0@ each link zstd-sys. Provide a PIC or shared libzstd beside libzstd.pc or disable one of the two archives (e.g. -Duse_readcon_db=disabled).'.format(
                    ' and '.join(zstd_archives),
                ),
            )
        else
            error(
                'libzstd.pc was not found. @0@ each link zstd-sys. Install the libzstd development files (pkg-config name libzstd) so both archives use one system library. Without that, each archive embeds its own ZSTD objects and the shared library link fails with duplicate symbols.'.format(
                    ' and '.join(zstd_archives),
                ),
            )
        endif
    else
        if zstd_static_non_pic
            message(
                'libzstd.pc provides a non-PIC static libzstd.a; skipping ZSTD_SYS_USE_PKG_CONFIG so @0@ vendors PIC zstd-sys objects inside its archive.'.format(
                    zstd_archives[0],
                ),
            )
        else
            message(
                'libzstd.pc was not found; @0@ keeps the zstd-sys objects inside its archive.'.format(
                    zstd_archives[0],
                ),
            )
        endif
    endif
endif
_rgpot_opts = [
    'pure_lib=true',
    'with_eigen=true',
    'with_tests=false',
    'with_examples=false',
]
if get_option('use_rgpot_xtb')
    _rgpot_opts += ['with_xtb=true']
endif
if get_option('use_rgpot_mopac')
    # Frontend is rgpot::MOPACPot (dlopen libmopacc.so). No in-tree engine.
    gpridge_args += ['-DGPRN_HAS_MOPAC']
endif
if get_option('use_rgpot_metatomic')
    # The metatomic engine needs torch and the metatensor and metatomic
    # packages of a Python environment; it brings the UMA engine with it.
    _rgpot_opts += ['with_metatomic=true']
elif get_option('use_rgpot_uma')
    # The UMA engine alone needs torch only, which may be a libtorch tree
    # named by RGPOT_TORCH_ROOT: a stack with no Python torch can build it.
    _rgpot_opts += ['with_uma=true']
endif
if get_option('use_rgpot_uma')
    # libuma_engine.so (generic engine ABI, capnp UmaParams config) needs
    # rgpot's schema TU. with_rpc_client_only would skip the main pot
    # library entirely, so the full rpc arm is the one that keeps UmaPot
    # linked while generating the schema.
    _rgpot_opts += ['with_rpc=true']
endif
if get_option('use_capnp') and not ('with_rpc=true' in _rgpot_opts)
    # Engine parameter messages require rgpot's generated RPC schema.
    _rgpot_opts += ['with_rpc=true']
endif
# NWChemPot lives behind rgpot's RPC schema stack (Cap'n Proto Potentials.capnp
# + NWChemPot frontend). with_rpc builds potserv as well; that is the supported
# public switch until rgpot exposes a lighter client-only recipe that still
# links the full potential library.
if get_option('use_rgpot_skala')
    _rgpot_opts += ['with_skala=true', 'with_rpc=true']
    if not get_option('use_capnp')
        warning(
            'use_rgpot_skala=true but use_capnp=false: SkalaPot needs Cap\'n Proto NWChemParams; enable -Duse_capnp=true',
        )
    endif
endif
if get_option('use_rgpot_nwchem')
    _rgpot_opts += ['with_rpc=true']
    if not get_option('use_capnp')
        warning(
            'use_rgpot_nwchem=true but use_capnp=false: gprd/gprn --potential nwchem needs Cap\'n Proto params; enable -Duse_capnp=true',
        )
    endif
endif
# rgpot's use_openmp is a boolean: off builds its cell walk serially and
# leaves no OpenMP flag or runtime on librgpot or its consumers.
_rgpot_opts += [
    'use_openmp=' + (
        (get_option('use_openmp')
        or get_option('use_openmp_local_oracle')) ? 'true' : 'false'
    ),
]
rgpot_engine_abi_stamp_source = files(
    'gpr/potentials/RgpotEngineAbiStamp.cc',
)
# 3.8.0 is the first release with rgpot/elements.hpp and has_uma. A parent
# project can bring its own rgpot, so the floor is checked here.
rgpot_proj = subproject(
    'rgpot',
    version: '>=3.8.0',
    default_options: _rgpot_opts,
)
rgpot_rpc_enabled = rgpot_proj.get_variable('rgpot_has_rpc')
# As a subproject, gpridge can have wraps that were checked out below itself
# before. Meson then uses these and makes no copy below the parent project.
wrap_sources = {}
wrap_builds = {}
foreach name : ['minimage', 'rgpot', 'rgsaddle']
    _wrap_below_parent = fs.is_dir(wrap_source_root / name)
    wrap_sources += {
        name: _wrap_below_parent ? wrap_source_root / name : meson.project_source_root() / 'subprojects' / name,
    }
    wrap_builds += {
        name: _wrap_below_parent ? wrap_build_root / name : meson.project_build_root() / 'subprojects' / name,
    }
endforeach
# engine-abi-header.patch adds this variable. The rgpot of a parent project
# does not have it, and Meson refuses files() on another project's tree.
_rgpot_names_engine_abi = rgpot_proj.get_variable('engine_abi_header', []).length() > 0
if _rgpot_names_engine_abi
    rgpot_engine_abi_header = rgpot_proj.get_variable('engine_abi_header')
else
    rgpot_engine_abi_header = custom_target(
        'rgpot_engine_abi_header',
        output: 'engine_c_abi.h',
        command: [
            find_program('python3'),
            '-c',
            'import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])',
            wrap_sources['rgpot'] / 'CppCore' / 'rgpot' / 'engine_c_abi.h',
            '@OUTPUT@',
        ],
        install: get_option('do_install'),
        install_dir: get_option('includedir') / 'rgpot',
    )
endif
# A call site for a PotentialConfig arm is compiled only when that arm's
# name is present in the pinned schema. The probe matches the name, so a
# renumbered arm does not silently bind a different backend.
_rgpot_schema = wrap_sources['rgpot'] / 'CppCore' / 'rgpot' / 'rpc' / 'Potentials.capnp'
_rgpot_schema_arms = run_command(
    find_program('python3'),
    '-c',
    '''
import pathlib, sys
text = pathlib.Path(sys.argv[1]).read_text()
def block(name):
    marker = "struct " + name + " {"
    start = text.find(marker)
    if start < 0:
        return ""
    end = text.find(chr(10) + "struct ", start + len(marker))
    return text[start:] if end < 0 else text[start:end]
def live(body, token):
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or stripped.startswith("//"):
            continue
        if token in stripped and "@" in stripped:
            return True
    return False
config = block("PotentialConfig")
spec = block("PotentialSpec")
flags = []
if live(config, "morse"):
    flags.append("MORSE")
if live(config, "xtb"):
    flags.append("XTB")
if live(config, "uma"):
    flags.append("UMA")
if "struct CP2KParams" in text and live(spec, "cp2k"):
    flags.append("CP2K")
print(" ".join(flags))
''',
    _rgpot_schema,
    check: true,
).stdout().strip().split()
foreach _arm : _rgpot_schema_arms
    if _arm != ''
        gpridge_args += ['-DGPR_SCHEMA_HAS_' + _arm + '_CONFIG']
    endif
endforeach
if get_option('use_capnp') and not rgpot_rpc_enabled
    error(
        'use_capnp=true requires rgpot RPC schemas; reconfigure with -Drgpot:with_rpc=true',
    )
endif
# rgpot builds potserv whenever its RPC arm is on; with metatomic or UMA the
# server compiles MetatomicPot.hpp and takes the torch headers through the
# wrap's potserv-metatomic-deps.patch. The test fails when it does not link.
_rgpot_builds_potserv = (
    rgpot_proj.get_variable('rpc_enabled')
    and not ('-DRGPOT_RPC_CLIENT_ONLY=TRUE' in rgpot_proj.get_variable('_args'))
)
if get_option('with_tests') and _rgpot_builds_potserv
    _rgpot_potserv = rgpot_proj.get_variable('server')
    test(
        'rgpot_potserv_builds',
        find_program('python3'),
        args: [
            '-c',
            'import os, sys; sys.exit(0 if os.access(sys.argv[1], os.X_OK) else 1)',
            _rgpot_potserv.full_path(),
        ],
        depends: _rgpot_potserv,
    )
endif
rgpot_dep = rgpot_proj.get_variable('rgpot_dep')
# rgpot_dep carries -fopenmp from the cell-walk OpenMP dependency. The
# umbrella library links that runtime itself. When this project is not using
# OpenMP, drop the compile flags and take rgpot_dep_no_openmp, which keeps
# every non-OpenMP link argument. An older rgpot of a parent project has no
# such variable; its rgpot_dep may then link the OpenMP runtime. Do not fall
# back to link_args: false, which would also drop the fast-list archive,
# -ldl, -pthread and the Fortran runtime, and do not keep link_args from the
# OpenMP-bearing dependency.
if not get_option('use_openmp') and not get_option('use_openmp_local_oracle')
    rgpot_dep = declare_dependency(
        dependencies: rgpot_proj.get_variable(
            'rgpot_dep_no_openmp',
            rgpot_dep,
        ).partial_dependency(
            compile_args: false,
            includes: true,
            link_args: true,
            links: true,
        ),
        compile_args: rgpot_proj.get_variable('_args'),
    )
endif
if get_option('do_install')
    # R and Julia preload this filename. It is the subproject SONAME on
    # Linux, not a suffix written into those packages.
    rgpot_soname = ''
    if host_machine.system() == 'darwin'
        rgpot_soname = 'librgpot.dylib'
    endif
    # rgpot-lj and the engines under engines/<name>/ are installed by
    # scripts/install_built_engines.py, and only when the build produced
    # them. They are not install targets here, and the consumer does not
    # depend on them: a link that produced nothing must not fail install.
    if host_machine.system() == 'linux'
        # The rgpot subproject installs nothing when it is one, but
        # libgpridge names librgpot in DT_NEEDED, so an installed prefix
        # without it cannot link or load. Ship it under its SONAME, with the
        # calculator-group MPI library librgpot opens from its own directory.
        # A disabler inside a list disables the whole list, so the MPI
        # library (a disabler in a build without MPI) joins only when built.
        # rgpot always assigns both names. A disabler passed as an argument
        # disables the call that receives it, so get_variable takes no
        # disabler default.
        _rgpot_soversion = rgpot_proj.get_variable('rgpot_cxx_soversion', '')
        if _rgpot_soversion != ''
            rgpot_soname = 'librgpot.so.' + _rgpot_soversion
        endif
        _rgpot_shipped = []
        foreach _candidate : [
            ['rgpot', rgpot_soname],
            ['rgpot_mpi_lib', 'librgpot_mpi.so.3'],
        ]
            _lib = rgpot_proj.get_variable(_candidate[0])
            if not is_disabler(_lib)
                _rgpot_shipped += [[_lib, _candidate[1]]]
            endif
        endforeach
        # The output is what the loader opens. The build root is on the
        # run path ahead of CppCore. A plain copy keeps CppCore's $ORIGIN,
        # which does not name the Cap'n Proto prefix from the build root.
        # The script resolves that entry for the build-tree copy only.
        # custom_target has no install_rpath, and installing this output
        # would ship the build host's absolute directory. A second target
        # writes the prefix bytes with an $ORIGIN-relative run path, and
        # meson installs that file, so uninstall removes it. The output
        # name is rgpot's kCxxSoversion. This pin is 11. The name is read
        # from the subproject, so it is not a literal.
        # patchelf rewrites both copies. Without it, both are a plain copy
        # and Linux do_install does not fail the configure.
        _rgpot_soname_copy = disabler()
        _rgpot_prefix_copies = []
        if rgpot_soname != '' and _rgpot_shipped.length() > 0
            patchelf = find_program('patchelf', required: false)
            if patchelf.found()
                _relocate_shipped = find_program(
                    'scripts/relocate_shipped_library.py',
                )
            else
                message(
                    'patchelf was not found; skipping librgpot RUNPATH relocation',
                )
            endif
            foreach _shipped : _rgpot_shipped
                if patchelf.found()
                    _copied = custom_target(
                        _shipped[1].underscorify(),
                        input: _shipped[0],
                        output: _shipped[1],
                        command: [_relocate_shipped, '@INPUT@', '@OUTPUT@'],
                        env: environment(
                            {'MESON_BUILD_ROOT': meson.project_build_root()},
                        ),
                        build_by_default: true,
                        install: false,
                    )
                    cinstall_targets += _copied
                    _rgpot_prefix_copies += [[_copied, _shipped[1]]]
                    if _shipped[1] == rgpot_soname
                        _rgpot_soname_copy = _copied
                    endif
                else
                    cinstall_targets += custom_target(
                        _shipped[1].underscorify(),
                        input: _shipped[0],
                        output: _shipped[1],
                        command: ['cp', '@INPUT@', '@OUTPUT@'],
                        build_by_default: true,
                        install: true,
                        install_dir: get_option('libdir'),
                    )
                endif
            endforeach
            if patchelf.found()
                subdir('rgpot-ship')
            endif
        endif
        if get_option('with_tests') and not is_disabler(_rgpot_soname_copy)
            test(
                'relocate_shipped_soversion',
                _relocate_shipped,
                args: ['--check-soversion', _rgpot_soname_copy.full_path()],
                depends: _rgpot_soname_copy,
            )
        endif
    endif
endif
# librgpot loads liblinkcell and libminimage from its own directory. The
# sanitizer job sets do_install off, and the Morse factory test still needs
# those libraries beside the build-tree librgpot. Install follows do_install.
# A parent project with its own linkcell or minimage installs them under the
# same names, so gpridge leaves them to it unless it asks for them.
# The script fetches linkcell with git, so a build that neither installs nor
# tests, such as the meson-python wheel, does not run it.
# gpridge's linkcell subproject is another revision. The minimage wrap of
# gpridge installs libminimage.so into libdir itself, so its library is reused
# when its headers equal rgpot's vendored copy.
# No link line names these two libraries. A program that evaluates a rgpot
# potential lists them in link_depends, so building it alone builds them too.
rgpot_neighbour_link_depends = []
if ship_rgpot_neighbours and host_machine.system() == 'linux' and (
    get_option('do_install')
    or get_option('with_tests')
)
    _ship_neighbour = find_program('scripts/ship_rgpot_neighbour_libs.py')
    _neighbour_inputs = files('scripts/ship_rgpot_neighbour_libs.py')
    _neighbour_minimage_args = []
    _neighbour_install_dir = [get_option('libdir'), get_option('libdir')]
    if minimage_built.length() > 0
        _neighbour_minimage = minimage_built[0][0]
        _neighbour_inputs += _neighbour_minimage
        _neighbour_minimage_args = [
            '--minimage-source',
            wrap_sources['minimage'],
            '--minimage-built',
            _neighbour_minimage.full_path(),
        ]
        if 'minimage' not in parent_wraps
            _neighbour_install_dir = [get_option('libdir'), false]
        endif
    endif
    _rgpot_neighbour_libs = custom_target(
        'rgpot_neighbour_libs',
        # The pin files live in the rgpot subproject. Meson refuses files()
        # on that tree, so the script reads them. A new librgpot rebuilds
        # this target.
        input: _neighbour_inputs,
        depends: rgpot_proj.get_variable('rgpot'),
        output: ['liblinkcell.so', 'libminimage.so'],
        command: [
            _ship_neighbour,
            '--rgpot',
            wrap_sources['rgpot'],
            '--work',
            meson.project_build_root() / 'rgpot-neighbour',
            '--beside',
            wrap_builds['rgpot'] / 'CppCore',
            '--cargo',
            find_program('cargo').full_path(),
            '--linkcell-out',
            '@OUTPUT0@',
            '--minimage-out',
            '@OUTPUT1@',
        ] + _neighbour_minimage_args,
        build_by_default: true,
        install: get_option('do_install'),
        install_dir: _neighbour_install_dir,
    )
    # Both outputs name one custom target, so either index builds it.
    rgpot_neighbour_link_depends = [
        _rgpot_neighbour_libs[0],
        _rgpot_neighbour_libs[1],
    ]
endif
# The rgpot-core C ABI gpridge is written against: major 1, minor 0 or a
# newer minor (the minor that introduced the stamp). Keep in step with
# GPR_RGPOT_ABI_* in gpr/potentials/RgpotAbi.h. Builds of rgpot without the
# Rust core ship no rgpot.h and no stamp.
rgpot_core_header = wrap_sources['rgpot'] / 'rgpot-core' / 'include' / 'rgpot.h'
if fs.is_file(rgpot_core_header)
    rgpot_abi_major = ''
    rgpot_abi_minor = ''
    foreach line : fs.read(rgpot_core_header).split('\n')
        if line.startswith('#define RGPOT_ABI_VERSION_MAJOR ')
            rgpot_abi_major = line.split(' ')[2].strip()
        elif line.startswith('#define RGPOT_ABI_VERSION_MINOR ')
            rgpot_abi_minor = line.split(' ')[2].strip()
        endif
    endforeach
    if rgpot_abi_major != '1' or rgpot_abi_minor == ''
        error(
            'rgpot-core C ABI 1.0 or a newer minor of major 1 is required; subprojects/rgpot declares @0@.@1@'.format(
                rgpot_abi_major,
                rgpot_abi_minor,
            ),
        )
    endif
else
    warning(
        'rgpot ABI unverified in this configuration: subprojects/rgpot ships no rgpot-core header, so the rgpot-core stamp is neither asserted nor compared at run time; the run-time report lists it as UNVERIFIED',
    )
endif
gpridge_deps += rgpot_dep
# The native constructor registry compiles the metatomic frontend into the
# library, so it takes the same headers and link dependencies as the drivers.
if rgpot_proj.get_variable('has_metatomic')
    gpridge_deps += [
        rgpot_proj.get_variable('torch_dep'),
        rgpot_proj.get_variable('mts_dep'),
        rgpot_proj.get_variable('mta_dep'),
    ]
elif rgpot_proj.get_variable('has_uma')
    # The UMA oracle alone: the registry still sets torch's thread counts, so
    # the library links torch itself, without the metatomic libraries.
    gpridge_deps += [rgpot_proj.get_variable('torch_dep')]
endif
# The CPMD oracle dlopens this plugin. It is the rgpot engine ABI in front of
# CPMDPot, which itself dlopens libcpmdc.so. A build without Cap'n Proto cannot
# serialise CPMDParams, so the plugin is absent there.
# Optional engine plugins are not install targets. meson install
# --no-rebuild errors when an install:true output is missing, which is
# the case for use_lammps=auto until liblammps_engine.so has been built,
# and for every engines/<name>/ product the link did not produce.
# scripts/install_built_engines.py copies a library only when the file
# is already in the build tree.
cpmd_engine_lib = disabler()
if get_option('use_capnp')
    # The plugins consume the generated schema and the Cap'n Proto headers.
    rgpot_rpc_headers = rgpot_proj.get_variable('ptlrpc_hdr_dep')
    # RgpotFactory.cpp, EngineRegistry.cpp and GprEngineAbi.cpp test for
    # Potentials.capnp.h with __has_include. The header is generated, and a
    # compile that runs before it exists drops the schema arms without
    # recording the header in its depfile, so ninja never rebuilds it.
    gpridge_deps += rgpot_rpc_headers
    cpmd_engine_lib = shared_library(
        'cpmd_engine',
        [
            'gpr/potentials/CpmdEngineAbi.cc',
            rgpot_engine_abi_stamp_source,
        ],
        dependencies: [rgpot_dep, rgpot_rpc_headers],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        install: false,
    )
endif
# The CP2K oracle dlopens this plugin. It is the rgpot engine ABI in front of
# CP2KPot, which itself dlopens libcp2kc_rgpot.so, the libcp2k shim. The
# gpridge build links neither libcp2k nor MPI.
if get_option('use_cp2k').enabled() and not get_option('use_capnp')
    error('use_cp2k=enabled requires -Duse_capnp=true')
endif
if get_option('use_cp2k').enabled() and not get_option('with_tests')
    error('use_cp2k=enabled requires -Dwith_tests=true')
endif
cp2k_engine_lib = disabler()
_cp2k_header = wrap_sources['rgpot'] / 'CppCore' / 'rgpot' / 'CP2KPot' / 'CP2KPot.hpp'
# The schema arm is present on the pinned rgpot even when libcp2k is
# absent. CP2KPot is compiled into librgpot only when has_cp2k is true.
_rgpot_has_cp2k = rgpot_proj.get_variable('has_cp2k', false)
if get_option('use_capnp') and 'CP2K' in _rgpot_schema_arms and fs.is_file(
    _cp2k_header,
) and _rgpot_has_cp2k
    cp2k_engine_lib = shared_library(
        'cp2k_engine',
        [
            'gpr/potentials/Cp2kEngineAbi.cc',
            rgpot_engine_abi_stamp_source,
        ],
        dependencies: [rgpot_dep, rgpot_rpc_headers],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        install: false,
    )
endif
# liblammps_engine.so is the rgpot engine table in front of lammpc. It
# dlopens liblammpc.so at create time, so the gpridge build does not need
# a LAMMPS toolchain. The saddle tests are registered only for
# use_lammps=enabled, after gprd and gprn exist.
use_lammps_opt = get_option('use_lammps')
build_lammps_engine = false
if use_lammps_opt.enabled() and not get_option('use_capnp')
    error('use_lammps=enabled requires -Duse_capnp=true')
endif
if use_lammps_opt.enabled() and not get_option('with_tests')
    error('use_lammps=enabled requires -Dwith_tests=true')
endif
if not use_lammps_opt.disabled() and get_option('use_capnp')
    build_lammps_engine = true
endif
lammps_engine_lib = disabler()
if build_lammps_engine
    lammps_engine_lib = shared_library(
        'lammps_engine',
        [
            'gpr/potentials/LammpsEngineAbi.cc',
            rgpot_engine_abi_stamp_source,
        ],
        dependencies: [
            rgpot_dep,
            rgpot_rpc_headers,
            declare_dependency(link_args: ['-ldl']),
        ],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        # enabled asks for the plugin, so the consumer builds it before
        # install. auto does not: a build that never produced the library
        # must still install.
        install: false,
    )
endif
if get_option('do_install')
    if not is_disabler(cpmd_engine_lib)
        cinstall_targets += cpmd_engine_lib
    endif
    if not is_disabler(cp2k_engine_lib)
        cinstall_targets += cp2k_engine_lib
    endif
    if use_lammps_opt.enabled() and not is_disabler(lammps_engine_lib)
        cinstall_targets += lammps_engine_lib
    endif
    meson.add_install_script(
        find_program('python3'),
        files('scripts/install_built_engines.py'),
        get_option('libdir'),
        get_option('bindir'),
    )
endif
# Static archives of rgpot call its vesin. From 3.10 on rgpot has none.
rgpot_vesin = []
rgpot_vesin += rgpot_proj.get_variable('vesin_dep', [])
gpridge_deps += rgpot_vesin

# Apply the selected architecture to the C math kernels as well as C++.
core_math_c_args = get_option('c_args')
if simd_baseline != ''
    core_math_cc = meson.get_compiler('c')
    core_math_arch = '-march=' + simd_baseline
    if not core_math_cc.has_argument(core_math_arch)
        error(
            'The C compiler rejects ' + core_math_arch + ', which the C++ compiler accepts. Use C and C++ compilers from one toolchain, or set simd_baseline to a level both accept.',
        )
    endif
    core_math_c_args += [core_math_arch]
endif
core_math_project = subproject(
    'core-math',
    default_options: {'c_args': core_math_c_args},
)

# A Python wheel (with_python, do_install=false) installs nothing into
# libdir, yet _core and the ctypes engine both need shared libraries at
# run time: libgpr_canonical_tiles (NEEDED by _core and the engine) and
# libgpr_engine (dlopened by gpridge.engine). Those two go into the
# package directory next to _core, found through an $ORIGIN RPATH.
# meson-python packs the build-tree binaries without applying
# install_rpath, so _core (built one directory below the libraries) also
# carries the origin as a build_rpath (python/meson.build).
gpr_wheel_origin = ''
gpr_wheel_rpath = ''
if gpr_wheel_libs
    gpr_wheel_origin = host_machine.system() == 'darwin' ? '@loader_path' : '$ORIGIN'
    gpr_wheel_rpath = gpr_wheel_origin
    if env_libdir != ''
        gpr_wheel_rpath += ':' + env_libdir
    endif
    # Several Rust staticlibs (rgmin, readcon, minimage, linkcell, anneal)
    # each carry a copy of the Rust allocator and, for two of them, mimalloc's
    # mi_version. A shared wheel library links those archives into one DSO.
    # They are built with one rustc, so the duplicates are the same runtime.
    if macos_wheel
        # Each Cargo cdylib owns its Rust runtime. The wheel installs its
        # dylibs beside the extension so their @rpath install names resolve
        # through @loader_path, including when subproject installs are skipped.
        foreach dylib : macos_wheel_rust_libraries
            custom_target(
                'wheel-' + dylib.full_path().split('/')[-1],
                input: dylib,
                output: '@PLAINNAME@',
                command: ['cp', '@INPUT@', '@OUTPUT@'],
                install: true,
                install_dir: gpr_wheel_libdir,
            )
        endforeach
    else
        gpridge_deps += declare_dependency(
            link_args: ['-Wl,--allow-multiple-definition'],
        )
    endif
endif

# librgsaddle.so is the linked C ABI (cargo --features capi), the same
# cargo rustc shape rgmin's meson uses. The checkout does not build this
# library itself. Configure fails when the Rust toolchain Meson will
# actually invoke is missing or older than 1.89; a cargo failure fails
# the build.
if not add_languages('rust', native: false, required: false)
    error(
        'rgsaddle is required but rustc was not found, so librgsaddle cannot be built',
    )
endif
_rgsaddle_rustc = meson.get_compiler('rust')
if _rgsaddle_rustc.version().version_compare('<1.89')
    error(
        'rgsaddle requires rustc 1.89 or newer; found @0@'.format(
            _rgsaddle_rustc.version(),
        ),
    )
endif
_rgsaddle_cargo = find_program('cargo', required: false)
if not _rgsaddle_cargo.found()
    error(
        'rgsaddle is required but cargo was not found, so librgsaddle cannot be built',
    )
endif
_rgsaddle_cc = meson.get_compiler('c')
# directory = rgsaddle in the wrap. The subproject object does not expose
# its source root; the checkout is this path once configure has fetched it.
_rgsaddle_src = wrap_sources['rgsaddle']
_rgsaddle_profile = get_option('buildtype') == 'debug' ? 'debug' : 'release'
_rgsaddle_so_name = host_machine.system() == 'darwin' ? 'librgsaddle.dylib' : 'librgsaddle.so'
_rgsaddle_rust_host = ''
foreach _line : run_command(_rgsaddle_rustc, '-vV', check: true).stdout().split(
    '\n',
)
    if _line.startswith('host: ')
        _rgsaddle_rust_host = _line.substring(6).strip()
    endif
endforeach
if _rgsaddle_rust_host == ''
    error('rustc did not report its host target, so librgsaddle cannot be built')
endif
_rgsaddle_linker_key = 'CARGO_TARGET_' + _rgsaddle_rust_host.to_upper().replace(
    '-',
    '_',
) + '_LINKER'
rgsaddle_cargo = custom_target(
    'rgsaddle-cargo',
    output: [_rgsaddle_so_name, 'librgsaddle.a'],
    command: [
        find_program('python3', required: true),
        files('scripts/meson_rgsaddle_cargo.py'),
        _rgsaddle_cargo.full_path(),
        _rgsaddle_src,
        meson.current_build_dir() / 'rgsaddle-cargo',
        _rgsaddle_profile,
        _rgsaddle_so_name,
        'librgsaddle.a',
        '@OUTPUT0@',
        '@OUTPUT1@',
        'capi',
    ],
    env: {
        'CC': ' '.join(_rgsaddle_cc.cmd_array()),
        'CXX': ' '.join(cpp_compiler.cmd_array()),
        _rgsaddle_linker_key: _rgsaddle_cc.cmd_array()[-1],
    },
    console: true,
    build_by_default: true,
    install: get_option('do_install') or gpr_wheel_libs,
    install_dir: [
        gpr_wheel_libs ? gpr_wheel_libdir : get_option('libdir'),
        false,
    ],
)
_rgsaddle_origin = host_machine.system() == 'darwin' ? '@loader_path' : '$ORIGIN'
rgsaddle_build_rpath = meson.current_build_dir()
if scalapack_stripped_dir != ''
    rgsaddle_build_rpath = scalapack_stripped_dir + ':' + rgsaddle_build_rpath
endif
if env_libdir != ''
    rgsaddle_build_rpath = rgsaddle_build_rpath + ':' + env_libdir
endif
rgsaddle_install_rpath = _rgsaddle_origin
if env_libdir != ''
    rgsaddle_install_rpath = rgsaddle_install_rpath + ':' + env_libdir
endif
if gpr_wheel_libs and gpr_wheel_rpath != ''
    rgsaddle_install_rpath = gpr_wheel_rpath
endif
# The cdylib keeps rgsaddle's own rgmin inside the shared object. Linking
# the static archive as well would merge a second copy into libgpridge.
gpridge_deps += declare_dependency(link_with: rgsaddle_cargo[0])

# Private Eigen instantiations keep canonical arithmetic independent of
# BLAS dispatch without changing the application's other decompositions.
canonical_tile_args = []
foreach arg : gpridge_args
    if arg not in [
        '-DEIGEN_USE_BLAS',
        '-DEIGEN_USE_LAPACKE',
        '-DEIGEN_USE_MKL_ALL',
        '-fopenmp',
    ]
        canonical_tile_args += arg
    endif
endforeach
libgpr_canonical_tiles = shared_library(
    'gpr_canonical_tiles',
    'gpr/linalg/CanonicalTileKernels.cpp',
    dependencies: eigen_dep,
    cpp_args: canonical_tile_args + [
        '-DEIGEN_DONT_PARALLELIZE',
        '-DGPR_CANONICAL_TILES_BUILD',
        '-fvisibility-inlines-hidden',
    ],
    gnu_symbol_visibility: 'hidden',
    install: get_option('do_install') or gpr_wheel_libs,
    install_dir: gpr_wheel_libdir,
    install_rpath: gpr_wheel_rpath,
)
gpridge_deps += declare_dependency(link_with: libgpr_canonical_tiles)

# Build provenance. The built-in generator always writes the primary build
# SBOM; eb-stack adds a recipe-level companion when it is available.
if get_option('with_python')
    py = import('python').find_installation(pure: false)
    # One nanobind: the package this interpreter imports. wrap_mode=forcefallback
    # would otherwise compile _core against the vendored 2.10.2 headers while the
    # GIL probe preprocesses a different import. A missing import is an error.
    nb_resolved = run_command(
        py,
        files('python' / 'resolve_nanobind.py'),
        check: true,
    ).stdout().strip().split('\n')
    if nb_resolved.length() != 7
        error(
            'nanobind resolution did not return version, includes, source, header hash, cmake dir, and source dir',
        )
    endif
    nb_version = nb_resolved[0]
    nb_include = nb_resolved[1]
    nb_robin = nb_resolved[2]
    nb_source = nb_resolved[3]
    nb_header_sha = nb_resolved[4]
    nb_cmake = nb_resolved[5]
    nb_srcdir = nb_resolved[6]
endif

sbom_mode = get_option('sbom')
sbom_enabled = sbom_mode != 'disabled'
if get_option('with_python')
    _sbom_python = py
    _sbom_python_version = py.language_version()
else
    _sbom_python = find_program('python3')
    _sbom_python_version = _sbom_python.version()
endif
if sbom_enabled
    # The generator reads the introspection files of the whole build, which
    # describe the parent when gpridge is a subproject. It needs Python 3.11
    # (requires-python), and checks every license expression against the SPDX
    # license list with the license-expression package.
    _sbom_unavailable = ''
    if meson.is_subproject()
        _sbom_unavailable = '-Dsbom=@0@ needs gpridge as the top-level project'.format(
            sbom_mode,
        )
    elif not _sbom_python_version.version_compare('>=3.11')
        _sbom_unavailable = '-Dsbom=@0@ needs Python 3.11 or newer; @1@ is @2@'.format(
            sbom_mode,
            _sbom_python.full_path(),
            _sbom_python_version,
        )
    else
        _sbom_licensing = run_command(
            _sbom_python,
            '-c',
            'import license_expression',
            check: false,
        )
        if _sbom_licensing.returncode() != 0
            _sbom_unavailable = '-Dsbom=@0@ needs the license-expression Python package in @1@: @2@'.format(
                sbom_mode,
                _sbom_python.full_path(),
                _sbom_licensing.stderr().strip(),
            )
        endif
    endif
    if _sbom_unavailable != ''
        if sbom_mode == 'enabled'
            error(_sbom_unavailable)
        endif
        message(_sbom_unavailable + '; building without the SBOM')
        sbom_mode = 'disabled'
        sbom_enabled = false
    endif
endif
configure_file(
    input: 'scripts/sbom-mode.txt.in',
    output: 'sbom-mode.txt',
    configuration: {'MODE': sbom_mode},
)
if sbom_enabled
    sbom_inputs = files(
        'scripts/gen_in_tree_sbom.py',
        'meson.build',
        'meson_options.txt',
        'pyproject.toml',
    )
    if get_option('with_python')
        sbom_inputs += files('python/resolve_nanobind.py')
    endif
    # libgpridge compiles the digest header this target writes, so the
    # generator would otherwise race the libraries it hashes. depends: is
    # the link_with / cargo target for each in-tree library. A missing
    # file is an error in the generator; it does not hash a system copy.
    # Each row is name@@subproject@@crate@@path. The generator reads every
    # version and license from that subproject's own metadata (Meson project,
    # wrap, Cargo manifest, or vendored source); none is written here.
    sbom_library_targets = []
    sbom_library_specs = []
    sbom_library_targets += libgpr_canonical_tiles
    sbom_library_specs += 'gpr_canonical_tiles@@@@@@' + libgpr_canonical_tiles.full_path()
    _core_math_lib = core_math_project.get_variable('core_math_lib')
    sbom_library_targets += _core_math_lib
    sbom_library_specs += 'core-math@@core-math@@@@' + _core_math_lib.full_path()
    if minimage_dep.type_name() == 'internal'
        _minimage_lib = subproject('minimage').get_variable('minimage_cargo')[1]
        sbom_library_targets += _minimage_lib
        sbom_library_specs += 'minimage@@minimage@@minimage@@' + _minimage_lib.full_path()
    endif
    if linkcell_dep.type_name() == 'internal'
        _linkcell_lib = subproject('linkcell').get_variable('linkcell_cargo')[1]
        sbom_library_targets += _linkcell_lib
        sbom_library_specs += 'linkcell@@linkcell@@linkcell@@' + _linkcell_lib.full_path()
    endif
    if rgdesc_dep.found() and rgdesc_dep.type_name() == 'internal'
        sbom_library_targets += rgdesc_shared_lib
        sbom_library_specs += 'rgdesc@@rgdesc@@rgdesc-capi@@' + rgdesc_shared_lib.full_path()
    endif
    if rgsafemath_dep.found() and rgsafemath_dep.type_name() == 'internal'
        _rgsafemath_lib = subproject('rgsafemath').get_variable('rgsafemath_lib')
        sbom_library_targets += _rgsafemath_lib
        sbom_library_specs += 'rgsafemath@@rgsafemath@@rgsafemath-capi@@' + _rgsafemath_lib.full_path()
    endif
    if is_variable('readcon_proj')
        _readcon_cargo = readcon_proj.get_variable('readcon_cargo')
        _readcon_lib = _readcon_cargo[0]
        if not macos_wheel and get_option('default_library') == 'static'
            _readcon_lib = _readcon_cargo[1]
        endif
        sbom_library_targets += _readcon_lib
        sbom_library_specs += 'readcon-core@@readcon-core@@readcon-core@@' + _readcon_lib.full_path()
    endif
    if use_readcon_db and readcon_db_dep.type_name() == 'internal'
        _readcon_db_cargo = subproject('readcon-db').get_variable(
            'readcon_cargo',
        )
        _readcon_db_lib = _readcon_db_cargo[0]
        if not macos_wheel and get_option('default_library') == 'static'
            _readcon_db_lib = _readcon_db_cargo[1]
        endif
        sbom_library_targets += _readcon_db_lib
        sbom_library_specs += 'readcon-db@@readcon-db@@readcon-db@@' + _readcon_db_lib.full_path()
    endif
    if is_variable('rgmin_dep') and rgmin_dep.found() and rgmin_dep.type_name() == 'internal'
        _rgmin_lib = subproject('rgmin').get_variable('rgmin_cargo')[macos_wheel ? 0 : 1]
        sbom_library_targets += _rgmin_lib
        sbom_library_specs += 'rgmin@@rgmin@@rgmin@@' + _rgmin_lib.full_path()
    endif
    if is_variable('anneal_project')
        _anneal_lib = macos_wheel ? anneal_wheel_library : anneal_archive
        sbom_library_targets += _anneal_lib
        sbom_library_specs += 'anneal-core@@anneal@@anneal-core@@' + _anneal_lib.full_path()
    endif
    # The linked cdylib. Named librgsaddle so it does not replace the
    # anneal-core static component, which is the crate rgsaddle 0.3.2.
    sbom_library_targets += rgsaddle_cargo[0]
    sbom_library_specs += 'librgsaddle@@rgsaddle@@rgsaddle@@' + rgsaddle_cargo[0].full_path()
    _rgpot_lib = rgpot_proj.get_variable('rgpot')
    sbom_library_targets += _rgpot_lib
    sbom_library_specs += 'rgpot@@rgpot@@@@' + _rgpot_lib.full_path()
    # Vendored vesin is an internal dependency. A system vesin has no
    # in-tree archive and is hashed only if Meson recorded it as external.
    # vesin_dep inherits rgpot's project version, so it is not vesin's.
    if rgpot_vesin.length() > 0 and rgpot_vesin[0].type_name() == 'internal'
        _vesin_lib = rgpot_proj.get_variable('vesin_int')
        sbom_library_targets += _vesin_lib
        sbom_library_specs += 'vesin@@rgpot@@@@' + _vesin_lib.full_path()
    endif
    sbom_in_tree_manifest = meson.project_build_root() / 'sbom-in-tree-libraries.json'
    # Rewritten only when its bytes change; the generator's depfile lists it.
    run_command(
        _sbom_python,
        files('scripts/sbom_manifest.py'),
        sbom_in_tree_manifest,
        sbom_library_specs,
        check: true,
    )
    sbom_python_manifest = meson.project_build_root() / 'sbom-python-components.json'
    sbom_extra_args = []
    if get_option('with_python')
        run_command(
            _sbom_python,
            files('scripts/sbom_manifest.py'),
            '--python',
            sbom_python_manifest,
            nb_version,
            nb_include,
            nb_robin,
            nb_source,
            nb_header_sha,
            check: true,
        )
        sbom_extra_args += ['--python-components', sbom_python_manifest]
    else
        run_command(
            _sbom_python,
            files('scripts/sbom_manifest.py'),
            '--remove',
            sbom_python_manifest,
            check: true,
        )
    endif
    gpr_sbom_gen = custom_target(
        'gpridge-sbom',
        input: sbom_inputs,
        output: [
            'gpridge.cdx.json',
            'gpridge.spdx.json',
            'gpridge.spdx3.json',
            'gpridge.sbom.sha256',
            'gpr_sbom_digest.h',
        ],
        depfile: 'gpridge-sbom.d',
        depends: sbom_library_targets,
        command: [
            _sbom_python,
            '@INPUT0@',
            '--source-root',
            meson.project_source_root(),
            '--meson-info',
            meson.project_build_root() / 'meson-info',
            '--name',
            'gpridge',
            '--version',
            meson.project_version(),
            '--cdx',
            '@OUTPUT0@',
            '--spdx',
            '@OUTPUT1@',
            '--spdx3',
            '@OUTPUT2@',
            '--sha',
            '@OUTPUT3@',
            '--header',
            '@OUTPUT4@',
            '--depfile',
            '@DEPFILE@',
            '--in-tree-manifest',
            sbom_in_tree_manifest,
        ] + sbom_extra_args,
        # A wheel (do_install=false) carries the copy in gpridge/sbom only.
        install: get_option('do_install'),
        install_dir: [
            get_option('datadir') / 'gpridge' / 'sbom',
            get_option('datadir') / 'gpridge' / 'sbom',
            get_option('datadir') / 'gpridge' / 'sbom',
            get_option('datadir') / 'gpridge' / 'sbom',
            false,
        ],
        build_by_default: true,
    )
    gpr_sbom_digest_h = gpr_sbom_gen[4]

    eb_stack = find_program('eb-stack', required: false)
    eb_stack_package_inspect = false
    if eb_stack.found()
        eb_stack_package_inspect = run_command(
            _sbom_python,
            files('scripts/gen_recipe_sbom.py'),
            '--eb-stack',
            eb_stack.full_path(),
            '--probe',
            check: false,
        ).returncode() == 0
    endif
    if eb_stack_package_inspect
        custom_target(
            'gpridge-recipe-sbom',
            input: files(
                'scripts/gen_recipe_sbom.py',
                'packaging/spack/packages/gpridge/package.py',
            ),
            output: ['gpridge.recipe.cdx.json', 'gpridge.recipe.sbom.sha256'],
            command: [
                _sbom_python,
                '@INPUT0@',
                '--eb-stack',
                eb_stack.full_path(),
                '--source',
                '@INPUT1@',
                '--output',
                '@OUTPUT0@',
                '--sha',
                '@OUTPUT1@',
            ],
            install: get_option('do_install'),
            install_dir: [
                get_option('datadir') / 'gpridge' / 'sbom',
                get_option('datadir') / 'gpridge' / 'sbom',
            ],
            build_by_default: true,
        )
    endif
else
    sbom_header = configuration_data()
    sbom_header.set_quoted('GPR_SBOM_SHA256', '')
    sbom_header.set_quoted('GPR_SOURCE_DATE_EPOCH', '')
    gpr_sbom_digest_h = configure_file(
        input: 'scripts/gpr_sbom_digest.h.in',
        output: 'gpr_sbom_digest.h',
        configuration: sbom_header,
    )
endif
gpridge_sources += gpr_sbom_digest_h

libgpridge_openblas_undefs = []
if openblas_undef_link_args.length() > 0
    libgpridge_openblas_undefs = [
        declare_dependency(link_args: openblas_undef_link_args),
    ]
endif

libgpridge = library(
    'gpridge',
    gpridge_sources,
    dependencies: libgpridge_openblas_undefs + gpridge_deps + rgmin_link_dep,
    cpp_args: gpridge_args,
    cuda_args: gpridge_cuda_args,
    link_with: gpridge_link_with,
    link_whole: [core_math_project.get_variable('core_math_lib')] + gpridge_link_whole,
    link_language: 'cpp',
    link_depends: openblas_uma_link_depends,
    build_rpath: rgsaddle_build_rpath,
    install_rpath: rgsaddle_install_rpath,
    install: get_option('do_install'),
)

# The v1 training-product C ABI over the CPU Scheme II engines, for programs
# that load a product library by path (--training-product-library PATH, with
# GPR_SCHEME2 selecting the engine). In-process runs pass a scheme2:...
# specification instead and do not load it.
libgpr_scheme2_product = shared_library(
    'gpr_scheme2_product',
    files(
        'gpr/linalg/schemeii/SchemeII.cpp',
        'gpr/linalg/schemeii/TrainingProductAbi.cpp',
    ),
    dependencies: gpridge_deps,
    cpp_args: gpridge_args,
    include_directories: gpridge_incdirs,
    link_language: 'cpp',
    link_depends: openblas_uma_link_depends,
    build_rpath: env_libdir,
    install_rpath: env_libdir,
    gnu_symbol_visibility: 'hidden',
    install: get_option('do_install'),
)

# MKL reaches the INT8 Scheme II engine only through this shim: its MKL
# dependencies stay in the shim's local symbol scope (see SchemeII.cpp).
scheme2_mkl_shim = []
if get_option('mkl_libdir') != ''
    _mkl_dir = get_option('mkl_libdir')
    scheme2_mkl_shim = shared_library(
        'gpr_scheme2_mkl',
        files('gpr/linalg/schemeii/MklShim.c'),
        link_args: [
            '-L' + _mkl_dir,
            '-Wl,--no-as-needed',
            '-lmkl_intel_lp64',
            '-lmkl_sequential',
            '-lmkl_core',
            '-Wl,--as-needed',
        ],
        build_rpath: _mkl_dir,
        install_rpath: _mkl_dir,
        install: get_option('do_install'),
    )
endif

# Device half of the INT8 Scheme II engine (gpr/linalg/schemeii/CudaEngine.h).
# -fmad=false keeps the reconstruction free of contracted multiply-adds, as
# -ffp-contract=off does on the host, so the device returns the host bits.
scheme2_cuda_lib = []
if get_option('scheme2_cuda')
    add_languages('cuda', native: false, required: true)
    scheme2_cuda_dep = dependency(
        'cuda',
        version: '>=11',
        modules: ['cudart', 'cublas'],
        required: true,
    )
    scheme2_cuda_args = ['-std=c++17', '-fmad=false', '-Xcompiler=-fPIC']
    _arches = get_option('scheme2_cuda_arch').split(',')
    foreach arch : _arches
        scheme2_cuda_args += [
            '-gencode=arch=compute_' + arch + ',code=sm_' + arch,
        ]
    endforeach
    scheme2_cuda_args += [
        '-gencode=arch=compute_' + _arches[-1] + ',code=compute_' + _arches[-1],
    ]
    scheme2_cuda_lib = shared_library(
        'gpr_scheme2_cuda',
        files('gpr/linalg/schemeii/CudaEngine.cu'),
        cuda_args: scheme2_cuda_args,
        dependencies: [scheme2_cuda_dep],
        link_language: 'cpp',
        gnu_symbol_visibility: 'hidden',
        build_rpath: env_libdir,
        install_rpath: env_libdir,
        install: get_option('do_install'),
    )
endif

gpridge_dep = declare_dependency(
    link_with: libgpridge,
    include_directories: gpridge_incdirs,
    # Public templates and Eigen objects share the library's configuration.
    compile_args: gpridge_args,
    dependencies: gpridge_deps,
)

# libgpr_engine.so: the learning GP behind the generic rgpot engine C
# ABI, so eOn (GenericEngineLoader) and ASE (rgpot bindings) can hold
# the surrogate as an ordinary potential.
# The engine's PotentialSpec schema is carried by rgpot's dependency.
gpr_engine_deps = gpridge_deps

libgpr_engine = shared_library(
    'gpr_engine',
    files('gpr/potentials/GprEngineAbi.cpp') + rgpot_engine_abi_stamp_source,
    dependencies: gpr_engine_deps,
    cpp_args: gpridge_args,
    build_rpath: env_libdir,
    install_rpath: gpr_wheel_libs ? gpr_wheel_rpath : env_libdir,
    link_with: [libgpridge] + gpridge_link_with,
    link_language: 'cpp',
    link_depends: openblas_uma_link_depends,
    gnu_symbol_visibility: 'hidden',
    install: get_option('do_install') or gpr_wheel_libs,
    install_dir: gpr_wheel_libdir,
)

engine_abi_stamp_libraries = [libgpr_engine]
foreach engine : [cpmd_engine_lib, cp2k_engine_lib, lammps_engine_lib]
    if not is_disabler(engine)
        engine_abi_stamp_libraries += engine
    endif
endforeach

if get_option('use_rgpot_uma') or get_option('use_rgpot_metatomic')
    _lib_hidden_cblas_args = [
        meson.current_source_dir() / 'scripts' / 'check_openblas_hidden.py',
        libgpridge,
    ]
    if scalapack_stripped_so != ''
        _lib_hidden_cblas_args += [scalapack_stripped_so]
    endif
    test(
        'openblas_cblas_hidden',
        find_program('python3'),
        args: _lib_hidden_cblas_args,
    )
endif

if get_option('with_python')
    subdir('python')
endif

if get_option('use_capnp')
    subdir('schema')
    # Always the wrap's toml++, never an installed one: no release has the
    # parser fixes that the wrap pins.
    tomlplusplus_dep = subproject('tomlplusplus').get_variable(
        'tomlplusplus_dep',
    )
    # rgconf v0.4.0 is the resolver. nlohmann_json_dep is the same wrap the tests use.
    rgconf_dep = dependency('rgconf', fallback: ['rgconf', 'rgconf_dep'])
    nlohmann_json_dep = dependency(
        'nlohmann_json',
        fallback: ['nlohmann_json', 'nlohmann_json_dep'],
    )
    rgconf_link_dep = rgconf_dep
    if rgconf_dep.type_name() == 'internal'
        # Copy the cargo cdylib into the build root so DT_NEEDED is the bare
        # filename (no subprojects/rgconf/ path that bypasses DT_RUNPATH when
        # tests run from source_root) and install it beside libcapnp_fileloader.
        _rgconf_sub = subproject('rgconf')
        _rgconf_cargo = _rgconf_sub.get_variable('rgconf_cargo')
        if host_machine.system() == 'darwin'
            _rgconf_so_name = 'librgconf_c_abi.dylib'
        elif host_machine.system() == 'windows'
            _rgconf_so_name = 'rgconf_c_abi.dll'
        else
            _rgconf_so_name = 'librgconf_c_abi.so'
        endif
        rgconf_shared_lib = custom_target(
            'rgconf-shared-lib',
            input: _rgconf_cargo[0],
            output: _rgconf_so_name,
            command: [
                find_program('python3', required: true),
                '-c',
                'import shutil, sys; shutil.copy2(sys.argv[1], sys.argv[2])',
                '@INPUT@',
                '@OUTPUT@',
            ],
            build_by_default: true,
            # rgconf's own meson.build already installs librgconf_c_abi into libdir
            # when do_install=true; only copy to the Python wheel dir here.
            install: gpr_wheel_libs,
            install_dir: gpr_wheel_libdir,
        )
        rgconf_link_dep = declare_dependency(
            dependencies: [rgconf_dep.partial_dependency(includes: true)],
            link_with: rgconf_shared_lib,
            version: rgconf_dep.version(),
        )
    endif
    capnp_fileloader = library(
        'capnp_fileloader',
        'managers/io/CapnProtoManager.cpp',
        'managers/io/CapnProtoNebLoader.cpp',
        'managers/io/TomlConfigLoader.cpp',
        'managers/io/UnifiedConfigMessage.cpp',
        dependencies: [
            gpridge_deps,
            capnp_rpc_dep,
            gpridge_dep,
            tomlplusplus_dep,
            rgconf_link_dep,
            nlohmann_json_dep,
        ],
        cpp_args: gpridge_args + ['-DGPRN_HAS_RGCONF'],
        link_with: param_capnp,
        link_language: 'cpp',
        install: get_option('do_install'),
    )
endif

# Command-line drivers. gprd (dimer) and gprn (NEB) are installed
# products: they link the library dependency set only, never gtest, and
# build for a top-level project with or without the test suite.
# with_drivers=disabled leaves them out of library-only builds (Python
# wheels); auto also leaves them out when gpridge is a subproject. The
# test suite runs both binaries, so with_tests=true builds them.
_with_drivers_opt = get_option('with_drivers')
if get_option('with_tests') and _with_drivers_opt.disabled()
    error('with_tests=true runs gprd and gprn; drop -Dwith_drivers=disabled')
endif
build_drivers = (
    get_option('with_tests')
    or _with_drivers_opt.enabled()
    or (_with_drivers_opt.auto()
    and not meson.is_subproject())
)
if build_drivers
    # IRA (Iterative Rotations and Assignments): Fortran library used by
    # gprn for endpoint pre-assignment (product permuted + rotated +
    # translated onto the reactant frame before interpolation). Native
    # subprojects expose their link target so runtime adaptation follows
    # the library build in the consumer's dependency graph.
    ira_enabled = false
    ira_libdir_used = ''
    ira_native_library = disabler()
    ira_generated_library = disabler()
    ira_needs_blas_isolation = false
    if get_option('with_ira')
        ira_includes = []
        # Whenever the library static-includes OpenBLAS for torch (either
        # setting of use_openblas), IRA must not bring the shared one back.
        ira_needs_blas_isolation = openblas_archive != ''
        ira_fallback_options = []
        if ira_needs_blas_isolation
            ira_fallback_options += ['default_library=shared']
        endif
        ira_libdir = get_option('ira_libdir')
        ira_incdir = get_option('ira_includedir')
        ira_dep = disabler()
        if ira_libdir == '' or ira_incdir == ''
            # IRA is built here with the Fortran compiler and inherits
            # b_sanitize, so libira.so links that compiler's sanitizer
            # runtime. A second runtime in one process aborts at start-up
            # ("linked against incompatible ASan runtimes"), and gprn
            # links libira.so. A prebuilt IRA (ira_libdir) is not built
            # here and is not checked.
            ira_runtime_sanitizers = []
            foreach sanitizer : ['address', 'thread', 'memory']
                if get_option('b_sanitize').contains(sanitizer)
                    ira_runtime_sanitizers += sanitizer
                endif
            endforeach
            if ira_runtime_sanitizers.length() > 0 and add_languages(
                'fortran',
                native: false,
                required: false,
            )
                ira_fortran_id = meson.get_compiler('fortran').get_id()
                if ira_fortran_id != cpp_compiler.get_id()
                    error(
                        'b_sanitize=' + get_option('b_sanitize') + ' with with_ira=true: IRA is built with the ' + ira_fortran_id + ' Fortran compiler, whose ' + ' and '.join(
                            ira_runtime_sanitizers,
                        ) + ' sanitizer runtime is not the ' + cpp_compiler.get_id() + ' runtime of the rest of the build. gprn links libira.so, so it would abort with "incompatible ASan runtimes". Pass -Dwith_ira=false for a sanitized build.',
                    )
                endif
            endif
            ira_dep = dependency(
                'ira',
                required: false,
                fallback: ['ira', 'ira_dep'],
                default_options: ira_fallback_options,
            )
            if ira_dep.found() and ira_dep.type_name() == 'internal'
                ira_native_project = subproject('ira')
                ira_native_library = ira_native_project.get_variable('ira_lib')
                if ira_needs_blas_isolation
                    ira_libdir_used = fs.parent(ira_native_library.full_path())
                endif
            endif
        endif
        if not ira_dep.found()
            if ira_libdir == '' or ira_incdir == ''
                ira_src = wrap_source_root / 'ira'
                if not fs.is_dir(ira_src / 'src')
                    # wrap-git checkout (subprojects/ira.wrap); meson only
                    # fetches wraps through subproject(), which the Fortran
                    # scanner workaround bypasses, so download explicitly.
                    run_command(
                        'meson',
                        'subprojects',
                        'download',
                        '--sourcedir',
                        meson.global_source_root(),
                        'ira',
                        check: true,
                    )
                endif
                ira_bld = meson.project_build_root() / 'subprojects' / '_ira_cmake_build'
                add_languages('fortran', required: true)
                ira_fortran = meson.get_compiler('fortran')
                ira_c = meson.get_compiler('c')
                ira_toolchain_key = run_command(
                    'python3',
                    '-c',
                    'import hashlib, sys; print(hashlib.sha256(sys.argv[1].encode()).hexdigest()[:16])',
                    ' '.join(ira_fortran.cmd_array()) + ':' + ira_fortran.version() + ':' + ' '.join(
                        ira_c.cmd_array(),
                    ) + ':' + ira_c.version(),
                    check: true,
                ).stdout().strip()
                ira_cmake_options = [
                    '-DCMAKE_Fortran_COMPILER=' + ira_fortran.cmd_array()[-1],
                    '-DCMAKE_C_COMPILER=' + ira_c.cmd_array()[-1],
                    '-DBUILD_SHARED_LIBS=ON',
                ]
                if get_option('use_rgpot_uma') or get_option(
                    'use_rgpot_metatomic',
                )
                    # Keep IRA's BLAS symbols private so Torch resolves its
                    # batched CBLAS calls against its own implementation.
                    ira_bld = meson.project_build_root() / 'subprojects' / '_ira_cmake_static_build'
                    ira_cmake_options += ['-DBLA_STATIC=ON']
                    if host_machine.system() == 'linux'
                        ira_cmake_options += [
                            '-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--exclude-libs,ALL',
                        ]
                    endif
                endif
                # CMake clears command-line cache options when a cached
                # compiler changes. Each toolchain owns its build cache.
                ira_bld += '_' + ira_toolchain_key
                message(
                    'IRA: building subproject via cmake (meson Fortran scanner workaround)',
                )
                run_command(
                    'cmake',
                    '-S',
                    ira_src,
                    '-B',
                    ira_bld,
                    '-DCMAKE_BUILD_TYPE=Release',
                    ira_cmake_options,
                    check: true,
                )
                run_command(
                    'cmake',
                    '--build',
                    ira_bld,
                    '--parallel',
                    '4',
                    check: true,
                )
                ira_includes = ['-I' + ira_src / 'interface']
                ira_candidates = [
                    ira_bld / 'lib',
                    ira_bld / 'src',
                    ira_src / 'lib',
                ]
                ira_lib = disabler()
                foreach candidate : ira_candidates
                    ira_lib = cpp_compiler.find_library(
                        'ira',
                        dirs: [candidate],
                        required: false,
                    )
                    if ira_lib.found()
                        ira_libdir_used = candidate
                        break
                    endif
                endforeach
                if not ira_lib.found()
                    error(
                        'with_ira=true but libira was not found in the built or vendored library directories',
                    )
                endif
            else
                ira_includes = ['-I' + ira_incdir]
                ira_lib = cpp_compiler.find_library(
                    'ira',
                    dirs: [ira_libdir],
                    required: false,
                )
                if not ira_lib.found()
                    error(
                        'with_ira=true but libira was not found in ira_libdir=' + ira_libdir,
                    )
                endif
                ira_libdir_used = ira_libdir
            endif
            ira_dep = declare_dependency(
                dependencies: ira_lib,
                compile_args: ira_includes,
            )
        endif
        ira_enabled = true
        # Campaign libira.so DT_NEEDs libopenblas.so.0. That maps
        # cblas_sgemm_batch into gprn after libgpridge static-includes
        # the archive, and torch AOTI SIGSEGVs at 0x160. Copy into the
        # build dir and drop that NEEDED; dgemm_ resolves from the
        # static-included archive in libgpridge (cblas_* stay hidden).
        if ira_needs_blas_isolation
            if not is_disabler(ira_native_library)
                if not ira_native_library.full_path().endswith('.so')
                    error(
                        'use_openblas=true with UMA/metatomic and IRA needs ' + 'a shared IRA fallback; set -Dira:default_library=shared.',
                    )
                endif
                if (
                    not find_program('patchelf', required: false).found()
                    or not find_program('readelf', required: false).found()
                )
                    error(
                        'use_openblas=true with UMA/IRA cannot drop libira ' + 'DT_NEEDED libopenblas without patchelf and readelf.',
                    )
                endif
                ira_generated_library = custom_target(
                    'ira-without-openblas-needed',
                    input: ira_native_library,
                    output: 'libira.so',
                    command: [
                        find_program('python3'),
                        files('scripts/strip_openblas_needed.py'),
                        '@INPUT@',
                        '@OUTPUT@',
                        env_libdir,
                    ],
                    build_by_default: true,
                )
                ira_dep = declare_dependency(
                    dependencies: ira_dep.partial_dependency(
                        includes: true,
                        compile_args: true,
                    ),
                    link_with: ira_generated_library,
                )
                ira_libdir_used = meson.current_build_dir()
            else
                _ira_so = ''
                if ira_libdir_used != '' and fs.is_file(
                    ira_libdir_used / 'libira.so',
                )
                    _ira_so = ira_libdir_used / 'libira.so'
                endif
                if _ira_so == ''
                    error(
                        'use_openblas=true with UMA/metatomic and IRA needs ' + 'libira.so so DT_NEEDED libopenblas can be dropped. ' + 'Pass -Dira_libdir=... or keep use_openblas=false.',
                    )
                endif
                _ira_patch_dir = meson.project_build_root() / 'subprojects' / 'ira_stripped'
                _ira_patch_so = _ira_patch_dir / 'libira.so'
                _ira_strip = run_command(
                    find_program('python3'),
                    meson.project_source_root() / 'scripts' / 'strip_openblas_needed.py',
                    _ira_so,
                    _ira_patch_so,
                    env_libdir,
                    check: false,
                )
                if _ira_strip.returncode() != 0
                    error(
                        'use_openblas=true with UMA/IRA cannot drop libira ' + 'DT_NEEDED libopenblas (shared OpenBLAS SIGSEGVs at ' + '0x160 in inner_small_matrix_thread). ' + _ira_strip.stderr().strip() + ' Keep use_openblas=false.',
                    )
                endif
                ira_libdir_used = _ira_patch_dir
                ira_lib = cpp_compiler.find_library(
                    'ira',
                    dirs: [_ira_patch_dir],
                    required: true,
                )
                ira_dep = declare_dependency(
                    dependencies: ira_lib,
                    compile_args: ira_includes,
                )
            endif
        endif
    endif

    # IRAAlign / ChainRealign compile in both configurations: without
    # WITH_IRA the helper returns available=false and gprn skips
    # endpoint assignment with a warning. The sources compile directly
    # into gprn, and test_gprn_cli reuses those objects (no intermediate
    # static library: readcon's cargo-built archive in gpridge_deps breaks
    # meson's thin-archive ar invocation for static_library targets).
    ira_align_sources = files(
        'gpr/auxiliary/ChainRealign.cpp',
        'gpr/auxiliary/IRAAlign.cpp',
    )
    ira_align_args = []
    ira_align_deps = []
    if ira_enabled
        ira_align_args += ['-DWITH_IRA']
        ira_align_deps += [ira_dep]
    endif

    gprd_extra_deps = []
    gprd_link_with = []
    if rgpot_proj.get_variable('has_metatomic')
        gprd_extra_deps += [
            rgpot_proj.get_variable('torch_dep'),
            rgpot_proj.get_variable('mts_dep'),
            rgpot_proj.get_variable('mta_dep'),
        ]
    elif rgpot_proj.get_variable('has_uma')
        gprd_extra_deps += [rgpot_proj.get_variable('torch_dep')]
    endif
    if get_option('use_capnp')
        gprd_extra_deps += [capnp_rpc_dep]
        gprd_link_with += [capnp_fileloader]
    endif
    gprd_extra_deps += [readcon_dep]
    _driver_origin_lib = get_option('libdir').startswith('/') ? get_option(
        'libdir',
    ) : (_rgsaddle_origin + '/../' + get_option('libdir'))
    gprd_build_rpath = scalapack_stripped_dir != '' ? scalapack_stripped_dir : ''
    if env_libdir != ''
        gprd_build_rpath = gprd_build_rpath != '' ? (
            gprd_build_rpath + ':' + env_libdir
        ) : env_libdir
    endif
    gprd_install_rpath = _driver_origin_lib
    if env_libdir != ''
        gprd_install_rpath = gprd_install_rpath + ':' + env_libdir
    endif
    # The driver is split over drivers/gprd so that no one translation unit
    # carries the whole option parser, problem setup and search. gprd
    # compiles the pieces; test_gprd_cli links the same objects instead of
    # compiling the driver a second time. (Not a static library, for the
    # reason given at ira_align_sources above.)
    gprd_driver_sources = files(
        'drivers/gprd/Cli.cpp',
        'drivers/gprd/Options.cpp',
        'drivers/gprd/Problem.cpp',
        'drivers/gprd/Report.cpp',
        'drivers/gprd/Run.cpp',
        'drivers/gprd/Search.cpp',
        'drivers/gprd/Stencil.cpp',
    )
    gprd = executable(
        'gprd',
        ['main.cpp'] + gprd_driver_sources,
        dependencies: [gpridge_deps, gpridge_dep] + gprd_extra_deps,
        link_with: gprd_link_with,
        cpp_args: gpridge_args,
        link_language: 'cpp',
        link_depends: openblas_uma_link_depends + rgpot_neighbour_link_depends,
        build_rpath: gprd_build_rpath,
        install_rpath: gprd_install_rpath,
        install: true,
    )

    # gprn :: GP-accelerated NEB chain driver. Same dependency tree as
    # gprd; the binary just dispatches to gpr::neb::gpNEB instead of
    # atmd::AtomicDimer::execute. See drivers/gprn. The IRAAlign helper
    # (endpoint pre-assignment) links in always; libira itself only when
    # with_ira built it, with an rpath onto the cmake-built libira.so.
    # ira_stripped and scalapack_stripped (when present) before env_libdir
    # so an unstripped /usr or conda libira/libscalapack cannot beat the
    # copy that dropped DT_NEEDED libopenblas. env_libdir still precedes
    # host /usr/lib for pixi OpenMPI.
    gprn_rpath_parts = []
    if ira_libdir_used != ''
        gprn_rpath_parts += [ira_libdir_used]
    endif
    if scalapack_stripped_dir != ''
        gprn_rpath_parts += [scalapack_stripped_dir]
    endif
    if env_libdir != ''
        gprn_rpath_parts += [env_libdir]
    endif
    gprn_rpath = ':'.join(gprn_rpath_parts)
    gprn_install_rpath_parts = [_driver_origin_lib]
    if ira_libdir_used != '' and not ira_needs_blas_isolation
        gprn_install_rpath_parts += [ira_libdir_used]
    endif
    if env_libdir != ''
        gprn_install_rpath_parts += [env_libdir]
    endif
    gprn_install_rpath = ':'.join(gprn_install_rpath_parts)
    # Split like gprd: gprn compiles drivers/gprn and the IRAAlign helper,
    # and test_gprn_cli links the same objects.
    gprn_driver_sources = files(
        'drivers/gprn/Cli.cpp',
        'drivers/gprn/ConfigFile.cpp',
        'drivers/gprn/NebConfig.cpp',
        'drivers/gprn/Output.cpp',
        'drivers/gprn/Run.cpp',
        'drivers/gprn/Setup.cpp',
    ) + ira_align_sources
    gprn = executable(
        'gprn',
        ['main_neb.cpp'] + gprn_driver_sources,
        dependencies: [gpridge_deps, gpridge_dep] + gprd_extra_deps + ira_align_deps,
        link_with: gprd_link_with,
        cpp_args: gpridge_args + ira_align_args,
        override_options: ['cpp_std=c++20'],
        link_language: 'cpp',
        link_depends: openblas_uma_link_depends + rgpot_neighbour_link_depends,
        build_rpath: gprn_rpath,
        install_rpath: gprn_install_rpath,
        install: true,
    )
endif

# C and Fortran consumers: cc app.c $(pkg-config --cflags --libs gpridge)
# with #include <gpr/capi/gpridge_c.h>. scripts/gpridge_pc.py writes
# the directories relative to the installed file, which keeps them right
# under pkg-config --define-prefix on a lib/<triplet> libdir as well.
# scripts/gpridge_cmake.py writes the matching CMake package config
# under libdir/cmake/gpridge, also relative to the installed file, so
# find_package(gpridge) follows a staged or relocated prefix.
gpridge_pc = disabler()
gpridge_cmake = disabler()
if get_option('do_install')
    gpridge_pc = custom_target(
        'gpridge-pc',
        output: 'gpridge.pc',
        command: [
            find_program('python3'),
            files('scripts/gpridge_pc.py'),
            '--prefix',
            get_option('prefix'),
            '--libdir',
            get_option('libdir'),
            '--includedir',
            get_option('includedir'),
            '--version',
            meson.project_version(),
            '--sanitize',
            get_option('b_sanitize'),
            '--requires=' + minimage_pc_requires,
            '--extra-libs=' + minimage_pc_libs,
            '--extra-cflags=' + eigen_consumer_cflags,
            '--variable',
            'c_abi_major=' + c_abi_major,
            '--variable',
            'c_abi_minor=' + c_abi_minor,
            '--variable',
            'homepage_url=https://gpridge.rgoswami.me/',
            '--variable',
            'documentation_url=https://gpridge.rgoswami.me/',
            '--variable',
            'repository_url=https://github.com/TheochemUI/gpridge',
            '--variable',
            'bugtracker_url=https://github.com/TheochemUI/gpridge/issues',
            '--variable',
            'changelog_url=https://github.com/TheochemUI/gpridge/blob/main/CHANGELOG.md',
            '--variable',
            'paper_url=https://arxiv.org/abs/2611.20591',
            '--variable',
            'rgpot_soname=' + rgpot_soname,
            '--output',
            '@OUTPUT@',
        ],
        install: true,
        install_dir: get_option('libdir') / 'pkgconfig',
        build_by_default: true,
    )
    gpridge_cmake = custom_target(
        'gpridge-cmake',
        output: ['gpridgeConfig.cmake', 'gpridgeConfigVersion.cmake'],
        command: [
            find_program('python3'),
            files('scripts/gpridge_cmake.py'),
            '--prefix',
            get_option('prefix'),
            '--libdir',
            get_option('libdir'),
            '--includedir',
            get_option('includedir'),
            '--version',
            meson.project_version(),
            '--abi-major',
            c_abi_major,
            '--abi-minor',
            c_abi_minor,
            '--sanitize',
            get_option('b_sanitize'),
            '--cxx-runtime',
            host_machine.system() == 'darwin' ? 'c++' : 'stdc++',
            '--eigen-include=' + eigen_consumer_include,
            '--config',
            '@OUTPUT0@',
            '--version-file',
            '@OUTPUT1@',
        ],
        install: true,
        install_dir: get_option('libdir') / 'cmake' / 'gpridge',
        build_by_default: true,
    )
endif

# libquadmath is linked only for targets that call it. __float128
# arithmetic is a compiler builtin and is not on this list. The
# introspection test reads the same names and rejects every other
# -lquadmath, including the old name-comparison hits.
quadmath_link_targets = []

if get_option('with_tests')
    sanitizer_runtime_preload = []
    if host_machine.system() == 'linux'
        sanitizer = get_option('b_sanitize')
        if sanitizer != 'none'
            clang_rt_arch = host_machine.cpu_family()
            if sanitizer.contains('address')
                asan_runtime = ''
                if cpp_compiler.get_id() == 'clang'
                    foreach _rt : [
                        'libclang_rt.asan-' + clang_rt_arch + '.so',
                        'libclang_rt.asan.so',
                    ]
                        if asan_runtime == ''
                            _cand = run_command(
                                cpp_compiler.cmd_array() + [
                                    '-print-file-name=' + _rt,
                                ],
                                check: false,
                            ).stdout().strip()
                            if fs.is_file(_cand)
                                asan_runtime = _cand
                            endif
                        endif
                    endforeach
                endif
                if asan_runtime == ''
                    asan_runtime = run_command(
                        cpp_compiler.cmd_array() + [
                            '-print-file-name=libasan.so',
                        ],
                        check: false,
                    ).stdout().strip()
                    if not fs.is_file(asan_runtime)
                        asan_runtime = ''
                    endif
                endif
                if asan_runtime != ''
                    sanitizer_runtime_preload += asan_runtime
                endif
            endif
            # Under Clang, libclang_rt.asan / tsan / msan already embed the
            # UBSan runtime. Preloading libclang_rt.ubsan_standalone alongside
            # another Clang sanitizer DSO initializes sanitizer_common twice
            # and deadlocks at startup.
            if sanitizer.contains('undefined') and not (
                cpp_compiler.get_id() == 'clang'
                and (
                    sanitizer.contains('address')
                    or sanitizer.contains('thread')
                    or sanitizer.contains('memory')
                )
            )
                ubsan_runtime = ''
                if cpp_compiler.get_id() == 'clang'
                    foreach _rt : [
                        'libclang_rt.ubsan_standalone-' + clang_rt_arch + '.so',
                        'libclang_rt.ubsan_standalone.so',
                    ]
                        if ubsan_runtime == ''
                            _cand = run_command(
                                cpp_compiler.cmd_array() + [
                                    '-print-file-name=' + _rt,
                                ],
                                check: false,
                            ).stdout().strip()
                            if fs.is_file(_cand)
                                ubsan_runtime = _cand
                            endif
                        endif
                    endforeach
                endif
                if ubsan_runtime == ''
                    ubsan_runtime = run_command(
                        cpp_compiler.cmd_array() + [
                            '-print-file-name=libubsan.so',
                        ],
                        check: false,
                    ).stdout().strip()
                    if not fs.is_file(ubsan_runtime)
                        ubsan_runtime = ''
                    endif
                endif
                if ubsan_runtime != ''
                    sanitizer_runtime_preload += ubsan_runtime
                endif
            endif
            if sanitizer.contains('thread')
                tsan_runtime = ''
                if cpp_compiler.get_id() == 'clang'
                    foreach _rt : [
                        'libclang_rt.tsan-' + clang_rt_arch + '.so',
                        'libclang_rt.tsan.so',
                    ]
                        if tsan_runtime == ''
                            _cand = run_command(
                                cpp_compiler.cmd_array() + [
                                    '-print-file-name=' + _rt,
                                ],
                                check: false,
                            ).stdout().strip()
                            if fs.is_file(_cand)
                                tsan_runtime = _cand
                            endif
                        endif
                    endforeach
                endif
                if tsan_runtime == ''
                    tsan_runtime = run_command(
                        cpp_compiler.cmd_array() + [
                            '-print-file-name=libtsan.so',
                        ],
                        check: false,
                    ).stdout().strip()
                    if not fs.is_file(tsan_runtime)
                        tsan_runtime = ''
                    endif
                endif
                if tsan_runtime != ''
                    sanitizer_runtime_preload += tsan_runtime
                endif
            endif
            if sanitizer.contains('memory')
                msan_runtime = ''
                if cpp_compiler.get_id() == 'clang'
                    foreach _rt : [
                        'libclang_rt.msan-' + clang_rt_arch + '.so',
                        'libclang_rt.msan.so',
                    ]
                        if msan_runtime == ''
                            _cand = run_command(
                                cpp_compiler.cmd_array() + [
                                    '-print-file-name=' + _rt,
                                ],
                                check: false,
                            ).stdout().strip()
                            if fs.is_file(_cand)
                                msan_runtime = _cand
                            endif
                        endif
                    endforeach
                endif
                if msan_runtime == ''
                    msan_runtime = run_command(
                        cpp_compiler.cmd_array() + [
                            '-print-file-name=libmsan.so',
                        ],
                        check: false,
                    ).stdout().strip()
                    if not fs.is_file(msan_runtime)
                        msan_runtime = ''
                    endif
                endif
                if msan_runtime != ''
                    sanitizer_runtime_preload += msan_runtime
                endif
            endif
        endif
    endif
    subdir('tests')
    if conda_prefix != ''
        test_env.set('CONDA_PREFIX', conda_prefix)
    endif

    test(
        'gprd_rpath_pixi_mpi',
        find_program('python3'),
        args: [
            meson.project_source_root() / 'scripts' / 'check_gprd_rpath.py',
            gprd,
        ],
        env: test_env,
    )

    gprd_cli_test = executable(
        'test_gprd_cli',
        files('tests/gpr/GprdCliTest.cpp'),
        objects: gprd.extract_objects(gprd_driver_sources),
        dependencies: [test_deps, gpridge_deps, gpridge_dep] + gprd_extra_deps,
        link_with: gprd_link_with,
        cpp_args: gpridge_args,
        override_options: ['cpp_std=c++20'],
        link_language: 'cpp',
    )
    test(
        'test_gprd_cli',
        gprd_cli_test,
        args: ['--gtest_death_test_style=threadsafe'],
        workdir: meson.project_source_root(),
        env: test_env,
        timeout: 120,
    )
    if linalg_backend in ['scalapack', 'slate'] and use_readcon_db
        test(
            'test_gprd_seed_archive_np4',
            find_program('mpiexec', 'mpirun'),
            args: [
                '-np',
                '4',
                '--oversubscribe',
                gprd_cli_test,
                '--gtest_filter=GprdCliTest.SeedArchiveUsesOneReaderForTheDimerProcessGroup',
            ],
            workdir: meson.project_source_root(),
            env: test_env,
            timeout: 60,
        )
    endif

    if get_option('use_lammps').enabled()
        test(
            'test_lammps_oracle',
            executable(
                'test_lammps_oracle',
                files('tests/gpr/potentials/LammpsOracleTest.cpp'),
                dependencies: [test_deps, gpridge_deps, gpridge_dep] + gprd_extra_deps,
                link_with: gprd_link_with,
                cpp_args: gpridge_args + [
                    '-DMESON_SOURCE_ROOT="' + meson.project_source_root() + '"',
                ],
                override_options: ['cpp_std=c++20'],
                link_language: 'cpp',
                link_depends: openblas_uma_link_depends,
                build_rpath: gprn_rpath,
            ),
            timeout: 900,
            workdir: meson.project_source_root(),
            env: environment(
                {
                    'GPR_LAMMPS_ENGINE': lammps_engine_lib.full_path(),
                    'GPRD_BIN': gprd.full_path(),
                    'GPRN_BIN': gprn.full_path(),
                },
            ),
            depends: [lammps_engine_lib, gprd, gprn],
        )
    endif
    if get_option('use_rgpot_uma')
        # Direct UMA and the engine plugin in one process, on stored
        # reference geometries (tests/data/engine_parity).
        executable(
            'engine_parity',
            files('tests/gpr/potentials/EngineParityTool.cpp'),
            dependencies: [test_deps, gpridge_deps, gpridge_dep] + gprd_extra_deps,
            link_with: gprd_link_with,
            include_directories: include_directories('tests/gpr/potentials'),
            cpp_args: gpridge_args,
            override_options: ['cpp_std=c++20'],
            link_language: 'cpp',
            link_depends: openblas_uma_link_depends,
            build_rpath: gprn_rpath,
            install_rpath: gprn_rpath,
            install: false,
        )
    endif
    if get_option('use_rgpot_uma') or get_option('use_rgpot_metatomic')
        _hidden_cblas_args = [
            meson.project_source_root() / 'scripts' / 'check_openblas_hidden.py',
            gprn,
            gprd,
            libgpridge,
        ]
        if not is_disabler(ira_generated_library)
            _hidden_cblas_args += [ira_generated_library]
        elif ira_libdir_used != '' and fs.is_file(ira_libdir_used / 'libira.so')
            _hidden_cblas_args += [ira_libdir_used / 'libira.so']
        endif
        if scalapack_stripped_so != ''
            _hidden_cblas_args += [scalapack_stripped_so]
        endif
        test(
            'gprn_openblas_cblas_hidden',
            find_program('python3'),
            args: _hidden_cblas_args,
        )
    endif

    gprn_cli_test = executable(
        'test_gprn_cli',
        files('tests/gpr/GprnCliTest.cpp'),
        objects: gprn.extract_objects(gprn_driver_sources),
        dependencies: [test_deps, gpridge_deps, gpridge_dep] + gprd_extra_deps + ira_align_deps,
        link_with: gprd_link_with,
        cpp_args: gpridge_args + ira_align_args,
        override_options: ['cpp_std=c++20'],
        link_language: 'cpp',
        build_rpath: gprn_rpath,
    )
    # AnnealStageIsCompiledByDefault asserts the anneal stage was compiled.
    # get_option('use_anneal').enabled() is false for auto as well as
    # disabled, and auto still compiles the stage when rgmin is present.
    # The suite follows -DUSE_ANNEAL, the define this binary is built with.
    # CanonicalArgvIsThePublicationBand applies the publication command,
    # which names --hyperparameter-mode rgmin:lbfgs. rgmin is required, and
    # -Duse_rgmin=disabled is a configure error, so that solver is in every
    # build that configures.
    gprn_cli_exclude = []
    if not gpridge_args.contains('-DUSE_ANNEAL')
        gprn_cli_exclude += ['GprnCliTest.AnnealStageIsCompiledByDefault']
    endif
    gprn_cli_args = []
    if gprn_cli_exclude.length() > 0
        gprn_cli_args = ['--gtest_filter=-' + ':'.join(gprn_cli_exclude)]
    endif
    test(
        'test_gprn_cli',
        gprn_cli_test,
        args: gprn_cli_args,
        workdir: meson.project_source_root(),
        env: test_env,
    )
    # The searches hand gprn .con endpoints, which it reads through readcon.
    gprn_lj_env = test_env
    gprn_lj_env.set('GPRN_BIN', gprn.full_path())
    gprn_lj_deps = [test_deps]
    if use_readcon_db
        gprn_lj_deps += [readcon_db_dep]
    endif
    gprn_lj_test = executable(
        'test_gprn_lennard_jones',
        files('tests/gpr/GprnLennardJonesTest.cpp'),
        cpp_args: gpridge_args,
        dependencies: gprn_lj_deps,
        override_options: ['cpp_std=c++20'],
        link_language: 'cpp',
    )
    gprn_lj_cmd = gprn_lj_test
    gprn_lj_args = []
    if (
        get_option('eigen_use_blas')
        and eigen_blas_rounding_pins.contains('test_gprn_lennard_jones')
    )
        gprn_lj_cmd = find_program('python3')
        gprn_lj_args = eigen_blas_pin_skip_args
    endif
    test(
        'test_gprn_lennard_jones',
        gprn_lj_cmd,
        args: gprn_lj_args,
        workdir: meson.project_source_root(),
        env: gprn_lj_env,
        depends: [gprn],
        timeout: 1800,
    )
    if host_machine.system() == 'linux'
        shutdown_probe = shared_library(
            'native_shutdown_probe',
            'tests/gpr/NativeShutdownProbe.cpp',
            install: false,
        )
        shutdown_args = [
            meson.project_source_root() / 'tests/gpr/native_shutdown.py',
            '--binary',
            gprn,
            '--probe',
            shutdown_probe,
        ]
        shutdown_env = environment(test_thread_env)
        if conda_prefix != ''
            shutdown_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
            shutdown_env.set('CONDA_PREFIX', conda_prefix)
        endif
        if compiler_runtime_dir != ''
            shutdown_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
        endif
        # LD_PRELOAD of the probe puts it ahead of libasan. Preload the
        # sanitizer runtimes first, and only for a sanitizer build.
        if sanitizer_runtime_preload.length() > 0 and cpp_compiler.get_id() != 'clang'
            shutdown_env.set(
                'GPR_SANITIZER_PRELOAD',
                ':'.join(sanitizer_runtime_preload),
            )
        endif

        doc_env = environment(test_thread_env)
        if conda_prefix != ''
            doc_env.prepend('LD_LIBRARY_PATH', conda_prefix / 'lib')
            doc_env.set('CONDA_PREFIX', conda_prefix)
        endif
        if compiler_runtime_dir != ''
            doc_env.prepend('LD_LIBRARY_PATH', compiler_runtime_dir)
        endif
        if sanitizer_runtime_preload.length() > 0
            doc_env.set(
                'GPR_SANITIZER_PRELOAD',
                ':'.join(sanitizer_runtime_preload),
            )
        endif
        test(
            'test_gprn_shutdown',
            find_program('python3'),
            args: shutdown_args,
            env: shutdown_env,
            timeout: 60,
        )
        if linalg_backend in ['scalapack', 'slate']
            test(
                'test_gprn_shutdown_np4',
                find_program('python3'),
                args: shutdown_args + [
                    '--launcher',
                    find_program('mpiexec', 'mpirun').full_path(),
                    '--ranks',
                    '4',
                ],
                env: shutdown_env,
                timeout: 60,
            )
        endif
        capi_shutdown_probe = shared_library(
            'capi_shutdown_probe',
            'tests/gpr/CapiShutdownProbe.cpp',
            install: false,
            dependencies: [gpridge_dep],
            link_with: [libgpridge],
            link_language: 'cpp',
        )
        # capi_shutdown.py launches uninstrumented `env true` with
        # LD_PRELOAD=libcapi_shutdown_probe.so, so unlike test_gprn_shutdown
        # (which runs an instrumented gprn executable), it needs
        # GPR_SANITIZER_PRELOAD even on Clang.
        test(
            'test_capi_shutdown',
            find_program('python3'),
            args: [
                meson.project_source_root() / 'tests/gpr/capi_shutdown.py',
                '--probe',
                capi_shutdown_probe,
            ],
            env: doc_env,
            timeout: 60,
        )
        # Every shell, C, C++, Fortran and Rust block of the documentation
        # (org pages, README, Markdown pages) runs as written against this
        # build, and every output listing is checked against what the block
        # printed. Python blocks run under pytest, see
        # python/tests/test_docs_examples.py. scripts/ci_docs_tests.sh also
        # runs the C, Fortran and Rust pages against the installed library. A block that cannot run on a
        # given build names its requirement in its header.
        doc_runner = meson.project_source_root() / 'scripts/run_doc_examples.py'
        doc_pages = run_command(
            find_program('python3'),
            doc_runner,
            '--list',
            '--no-python',
            check: true,
        ).stdout().strip().split('\n')
        foreach page : doc_pages
            _docs_args = [
                doc_runner,
                meson.project_source_root() / page,
                '--no-python',
                '--strict',
                '--build-dir',
                meson.project_build_root(),
            ]
            # gp_settings pins the reference build's 41-call trajectory.
            # The OCI-NEB page pins a burst status of -1.
            if (
                get_option('eigen_use_blas')
                and (
                    page.endswith('howto/gp_settings.org')
                    or page.endswith('tutorials/ocineb.org')
                )
            )
                _docs_args = eigen_blas_pin_skip_args
            endif
            test(
                'docs_example_' + page.underscorify(),
                find_program('python3'),
                args: _docs_args,
                env: doc_env,
                depends: [gprn, gprd, libgpridge],
                suite: 'docs',
                timeout: 900,
            )
        endforeach
        training_policy_doc = (
            meson.project_source_root() / 'docs/orgmode/howto/training_policy.org'
        )
        doc_py_runner = (
            meson.project_source_root() / 'scripts/run_python_with_build_package.py'
        )
        if get_option('with_python')
            test(
                'docs_example_docs_orgmode_howto_training_policy_org',
                py,
                args: [
                    doc_py_runner,
                    '--build-dir',
                    meson.project_build_root(),
                    '--source-dir',
                    meson.project_source_root(),
                    '--require-extension',
                    '--',
                    '@PYTHON@',
                    doc_runner,
                    training_policy_doc,
                    '--strict',
                    '--python',
                    '@PYTHON@',
                    '--build-dir',
                    meson.project_build_root(),
                ],
                env: test_env,
                depends: [gprn, gprd, libgpridge, gpr_py_core],
                suite: 'docs',
                timeout: 300,
            )
        else
            test(
                'docs_example_docs_orgmode_howto_training_policy_org',
                find_program('python3'),
                args: [
                    doc_py_runner,
                    '--build-dir',
                    meson.project_build_root(),
                    '--source-dir',
                    meson.project_source_root(),
                    '--',
                    '@PYTHON@',
                    doc_runner,
                    training_policy_doc,
                    '--strict',
                    '--python',
                    '@PYTHON@',
                    '--build-dir',
                    meson.project_build_root(),
                ],
                env: test_env,
                depends: [gprn, gprd, libgpridge],
                suite: 'docs',
                timeout: 300,
            )
        endif
        test(
            'docs_example_lint',
            find_program('python3'),
            args: [doc_runner, '--lint'],
            suite: 'docs',
        )
        test(
            'docs_example_coverage',
            find_program('python3'),
            args: [doc_runner, '--coverage'],
            suite: 'docs',
        )
        # Every C function has a row in the reference tables and a
        # documentation comment in the header.
        c_reference_check = meson.project_source_root() / 'scripts/check_c_api_reference.py'
        test(
            'docs_c_api_reference',
            find_program('python3'),
            args: [c_reference_check],
            suite: 'docs',
        )
        test(
            'docs_c_api_reference_self_test',
            find_program('python3'),
            args: [c_reference_check, '--self-test'],
            suite: 'docs',
        )
        # Every gpr_bq_* function is called by a test in C and in each
        # binding that wraps it.
        test(
            'bq_api_test_coverage',
            find_program('python3'),
            args: [
                meson.project_source_root() / 'scripts/check_bq_test_coverage.py',
            ],
            suite: 'docs',
        )
        test(
            'verify_goldens',
            find_program('python3'),
            args: [meson.project_source_root() / 'scripts/verify_goldens.py'],
            suite: 'docs',
        )
    endif

    run_command(
        'bash',
        '-c',
        'cp -r $MESON_SOURCE_ROOT/input $MESON_BUILD_ROOT/input',
    )

endif  # if subproject

# Benchmarks (always built when tests are enabled)
if get_option('with_tests')
    subdir('benchmarks')
endif

# Backward-compat aliases for eOn subproject consumption
libgprd_dep = gpridge_dep
gprd_deps = gpridge_deps

if get_option('do_install')
    # Public API: flat namespace via #include <gpridge/AtomicDimer.h>
    install_subdir('include/gpridge', install_dir: get_option('includedir'))
    if _rgpot_names_engine_abi
        install_data(
            rgpot_engine_abi_header,
            install_dir: get_option('includedir') / 'rgpot',
        )
    endif

    # Internal implementation headers needed by forwarding headers.
    # Installed under <prefix>/include/ mirroring the source layout so that
    # relative includes (../gpr/AtomicDimer.h) from forwarding headers resolve.
    # Every header reachable from include/gpridge/*.h, so an installed
    # <gpridge/X.h> resolves against the install tree. Regenerate with
    # scripts/check_install_closure.py, which the test suite also runs as a
    # gate -- the previous hand-maintained list was missing twenty headers.
    _impl_headers = {
        'gpr/quantum': [
            'GaussianSegments.h',
            'ArcTailAction.h',
            'JacobiAction.h',
            'LineIntegralNEB.h',
            'LineIntegralString.h',
            'GPLineIntegralNEB.h',
            'WellJetCorrection.h',
            'ReferenceForceGradient.h',
            'ReducedGaussianGLE.h',
            'JacobiTurningPoint.h',
            'ZeroEnergyGeodesic.h',
            'ArcTailNewton.h',
            'ArcTailOptimizer.h',
            'GaussianTwistedTrace.h',
            'GaussianTwistedRestriction.h',
            'TwistedConstraintNewton.h',
            'MidpointTaylorAction.h',
            'PotentialPath.h',
            'ConstrainedImaginaryTimePath.h',
            'HarmonicReference.h',
            'HarmonicPathCorrection.h',
            'FixedTimeArc.h',
            'IndexTargetedArc.h',
            'ReflectionEvenBand.h',
            'ArcTailForceGradient.h',
            'GPArcTailOptimizer.h',
            'GPBandNodeAcquisition.h',
            'PositiveArcAction.h',
            'AffineGaussianJet.h',
            'AffineGaussianArcModel.h',
            'AmplitudeContinuation.h',
            'SaddleFamilyRate.h',
            'ConstrainedFamilyRate.h',
            'ConstrainedQuantumProfile.h',
            'GaussianInfluenceFunctional.h',
            'GaussianFunctionalDesign.h',
            'QuantumBridgeQuadrature.h',
            'QuantumBridgeResidual.h',
            'QuantumBridgeSecondCumulant.h',
            'QuantumBridgeSecondCumulantIntegrand.h',
            'QuantumBridgeSimplexIntegral.h',
            'QuantumBridgeTriangleQuadrature.h',
            'CyclicSoftMode.h',
            'CentralHessianColumns.h',
            'FrequencyFittedKinetic.h',
            'GaussianPolynomial.h',
        ],
        'backend': [
            'DistributionFunctions.h',
            'Macros.h',
            'MatrixProperties.h',
        ],
        'data_types': [
            'Coord.h',
            'EigenHelpers.h',
            'Field.h',
            'Vector3_reg.h',
        ],
        'gpr': [
            'AtomicDimer.h',
            'AtomicDimer.inl',
            'Enums.h',
            'PublicLayout.h',
        ],
        'gpr/derivatives': [
            'DerivativeProvider.h',
        ],
        'gpr/auxiliary': [
            'AdditionalFunctionality.h',
            'PairDistanceDomain.h',
            'AdditionalFunctionality.inl',
            'CorderoRadii.h',
            'CutoffNeighbors.h',
            'Distance.h',
            'ElementPairContactFloor.h',
            'ForceNorm.h',
            'Gradient.h',
            'InternalCoordinates.h',
            'InverseDistanceDescriptor.h',
            'MatrixComparison.h',
            'MinImage.h',
            'PairCutoff.h',
            'ProblemSetUp.h',
            'ProblemSetUp.inl',
        ],
        'gpr/bo': [
            'BayesianQuadrature.h',
            'BayesianQuadratureMoments.h',
            'ComposableKernel.h',
            'ExpectedImprovement.h',
            'FreeEnergySurrogate.h',
            'MultiOutputPodGp.h',
            'ParameterSearch.h',
            'ScalarGaussianProcess.h',
            'ScalarHyperparameterFit.h',
            'ScalarSurrogate.h',
            'SparseApproximations.h',
            'SpectralApproximations.h',
            'StationaryKernel.h',
            'TensorTrain.h',
        ],
        'gpr/capi': [
            'gpridge.hpp',
            'gpridge_c.h',
        ],
        'gpr/covariance_functions': [
            'AdditivePairKernel.h',
            'ConstantCF.h',
            'ConstantCF.inl',
            'ConstrainedChartCovariance.h',
            'EnvironmentGpuApi.h',
            'EnvironmentKernelWork.h',
            'FeatomicEnvironmentDescriptor.h',
            'RgdescEnvironmentDescriptor.h',
            'RgdescPullbackChart.h',
            'GaussianEnvironmentWeights.h',
            'GeodesicHeatEnergyForceKernel.h',
            'KernelOperator.h',
            'ManifoldEnergyForceKernel.h',
            'Matern52.h',
            'SpectralMaternPullbackKernel.h',
            'SexpatCF.h',
            'SexpatCF.inl',
            'SpeciesEnvironmentKernel.h',
            'StationaryChartKernel.h',
        ],
        'gpr/dimer': [
            'Dimer.h',
        ],
        'gpr/linalg': [
            'Backend.h',
            'BackendContext.h',
            'BackendInterface.h',
            'CanonicalTriangular.h',
            'CanonicalTileKernels.h',
            'CholeskyPanels.h',
            'CholeskyUpdate.h',
            'CholmodBackend.h',
            'CompensatedSum.h',
            'OzakiScheme.h',
            'OzakiSchemeII.h',
            'OzakiSchemeII.inl',
            'CovarianceEquilibration.h',
            'CusolverBackend.h',
            'DenseFactorOperations.h',
            'DenseFactorTrace.h',
            'DenseLLTInverse.h',
            'DistributedState.h',
            'EigenBackend.h',
            'EnvironmentGpuExecutor.h',
            'ExactSchur.h',
            'ExactSum.h',
            'FixedOrderKernels.h',
            'TileProduct.h',
            'KernelInverse.h',
            'KokkosBackend.h',
            'KokkosFactor.h',
            'KokkosWorkspace.h',
            'LinalgThreads.h',
            'LocalExecutor.h',
            'Lp64Limits.h',
            'MemoryBudget.h',
            'MpiCollectives.h',
            'MpiCommunicator.h',
            'MpiContext.h',
            'MpiStart.h',
            'MpiThreading.h',
            'ProbeExecutor.h',
            'SafeMath.h',
            'ScalapackBackend.h',
            'ScalapackLib.h',
            'SlateBackend.h',
            'SlateKernels.h',
            'StdParBackend.h',
            'TeamFactor.h',
            'TileParallel.h',
            'TrainingCholesky.h',
            'TrainingProduct.h',
        ],
        'gpr/linalg/linop': [
            'CostModel.h',
            'CovarianceSolver.h',
            'Krylov.h',
            'Operator.h',
            'Preconditioner.h',
            'StructuredOperators.h',
        ],
        'gpr/linalg/schemeii': [
            'SchemeII.h',
        ],
        'gpr/ml': [
            'BayesianModelAveraging.h',
            'BlockOwnership.h',
            'Ceres.h',
            'Ceres.inl',
            'GaussianProcessRegression.h',
            'GaussianProcessRegression.inl',
            'MapObjective.h',
            'MapPriorBarrier.h',
            'ModeRefitPolicy.h',
            'NlmlCurvature.h',
            'ObservationAcquisition.h',
            'ParamOpt.h',
            'PermutationUtils.h',
            'PhaseTimers.h',
            'PosteriorDerivatives.h',
            'RFFFeatureSelection.h',
            'RFFModel.h',
            'RgminAbi.h',
            'RgminObjective.h',
            'RgminOpt.h',
            'RgminOpt.inl',
            'RgminScg.h',
            'RgminScg.inl',
            'ScaleFreeTrustRegion.h',
            'StudentTProcessRegression.h',
            'TrustRadius.h',
        ],
        'gpr/ml/gp': [
            'ExtendedReal.h',
            'PairLocalKernel.h',
            'RigidNullDeflation.h',
            'StableBasis.h',
        ],
        'gpr/ml/laplace': [
            'PsisLaplace.h',
            'SliceSampler.h',
            'SteinVariational.h',
        ],
        'gpr/neb': [
            'AcquisitionStrategy.h',
            'BandTrace.h',
            'EndpointSymmetry.h',
            'GPNEB.h',
            'RgsaddleClient.h',
            'RgSellaSaddle.h',
            'NEBPath.h',
            'ObservationArchive.h',
            'OieOracleConsensus.h',
            'OuterIterCompositionTrace.h',
            'rgsaddle_c_abi.h',
            'Session.h',
        ],
        'gpr/numerics': [
            'PortableMath.h',
        ],
        'gpr/observation_models': [
            'LikGaussian.h',
            'LikGaussian.inl',
        ],
        'gpr/optimization': [
            'CoordinateResolution.h',
            'GPMinimizer.h',
            'HarmonicPrefactor.h',
            'LBFGS.h',
            'RgminStep.h',
            'SecantCurvature.h',
            'SecantHessian.h',
            'SketchedHessianH0.h',
            'StencilIndex.h',
            'VibrationalStencil.h',
        ],
        'gpr/policy': [
            'TrainingPolicy.h',
        ],
        'gpr/potentials': [
            'ActiveGP.h',
            'ActiveGPPotential.h',
            'GprMeanPotential.h',
            'OracleBatch.h',
            'PotentialWrapper.h',
            'gpr_engine_curvature.h',
            'rgpot_engine_c_abi.h',
        ],
        'gpr/prior': [
            'CovalentBondPrior.h',
            'MorsePriorMean.h',
            'PopulationPrior.h',
            'PriorBase.h',
            'PriorGaussian.h',
            'PriorLogNormal.h',
            'PriorLogUnif.h',
            'PriorMeanHessian.h',
            'PriorPairFrame.h',
            'PriorSqrtt.h',
            'PriorT.h',
            'PriorUnif.h',
            'ZBLPriorMean.h',
        ],
        'managers/io': [
            'ErrorManager.h',
            'FileManager.h',
            'FileManager.inl',
            'LogManager.h',
            'ReadconDbAbi.h',
            'SeedKernel.h',
        ],
        'structures': [
            'Structures.h',
        ],
    }
    foreach subdir, hdrs : _impl_headers
        _paths = []
        foreach h : hdrs
            _paths += subdir / h
        endforeach
        install_headers(_paths, subdir: subdir)
    endforeach
    # EnvironmentKokkosAssembly.h errors without GPR_LINALG_KOKKOS, so only a
    # Kokkos build installs it. It sits outside _impl_headers because
    # scripts/check_install_closure.py reads that dict as a literal.
    if linalg_backend == 'kokkos'
        install_headers(
            'gpr/covariance_functions/EnvironmentKokkosAssembly.h',
            subdir: 'gpr/covariance_functions',
        )
    endif

endif
