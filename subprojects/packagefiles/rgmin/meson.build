project(
    'rgmin',
    'c',
    version: '0.2.0',
    meson_version: '>=1.3.0',
    default_options: ['buildtype=debugoptimized', 'warning_level=3'],
    license: 'MIT',
)

fs = import('fs')
_msproot = meson.project_source_root()
_incdir = include_directories('include', 'dlpack-include')
if not fs.is_file(_msproot / 'include' / 'xts.h')
    error('missing shipped header include/xts.h')
endif

cc = meson.get_compiler('c')
cargo_prog = find_program('cargo', required: true)
_py = find_program('python3', 'python')

_rust_sys_deps = [dependency('threads')]
if host_machine.system() == 'linux'
    _rust_sys_deps += [
        cc.find_library('dl', required: true),
        cc.find_library('m', required: true),
    ]
endif

_so = host_machine.system() == 'darwin' ? '.dylib' : '.so'
_cargo_shared = 'librgmin' + _so
_cargo_static = 'librgmin.a'
_profile = get_option('buildtype') == 'debug' ? 'debug' : 'release'

rgmin_cargo = custom_target(
    'rgmin-cargo',
    input: files('Cargo.toml', 'src/lib.rs'),
    depend_files: files(
        'Cargo.lock',
        'src/ffi.rs',
        'src/scg.rs',
        'src/session.rs',
        'src/lbfgs.rs',
        'src/accept.rs',
        'src/minimize.rs',
        'src/step.rs',
        'src/nlcg/mod.rs',
    ),
    output: [_cargo_shared, _cargo_static],
    command: [
        _py,
        files('scripts/meson_cargo_build.py'),
        cargo_prog.full_path(),
        _msproot,
        meson.current_build_dir() / 'cargo-target',
        _profile,
        _cargo_shared,
        _cargo_static,
        '@OUTPUT0@',
        '@OUTPUT1@',
        'capi',
    ],
    console: true,
)

rgmin_dep = declare_dependency(
    include_directories: _incdir,
    link_with: rgmin_cargo[1],
    dependencies: _rust_sys_deps,
    compile_args: ['-DUSE_RGMIN'],
)
meson.override_dependency('rgmin', rgmin_dep)
