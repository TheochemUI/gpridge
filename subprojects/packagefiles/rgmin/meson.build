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
        'src/accept.rs',
        'src/adam.rs',
        'src/bb.rs',
        'src/control.rs',
        'src/error.rs',
        'src/ffi.rs',
        'src/fire.rs',
        'src/hvp.rs',
        'src/lbfgs.rs',
        'src/lbfgs_qp.rs',
        'src/linesearch/conditions.rs',
        'src/linesearch/mod.rs',
        'src/linesearch/zoom.rs',
        'src/manifold/euclidean.rs',
        'src/manifold/mod.rs',
        'src/manifold/mw_rigid.rs',
        'src/manifold/rigid_quotient.rs',
        'src/manifold/se3.rs',
        'src/manifold/so3.rs',
        'src/manifold/sphere.rs',
        'src/manifold/stiefel.rs',
        'src/method.rs',
        'src/minimize.rs',
        'src/newton.rs',
        'src/nlcg/mod.rs',
        'src/oracle.rs',
        'src/pso.rs',
        'src/qn.rs',
        'src/qn_step.rs',
        'src/report.rs',
        'src/rigid.rs',
        'src/scg.rs',
        'src/session.rs',
        'src/step.rs',
        'src/trust.rs',
        'src/vecops.rs',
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
