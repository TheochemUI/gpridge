project(
    'readcon-db',
    'c',
    version: '0.1.5',
    meson_version: '>=1.3.0',
    default_options: ['buildtype=debugoptimized', 'warning_level=3'],
    license: 'MIT',
)

fs = import('fs')
_msproot = meson.project_source_root()
_incdir = include_directories('include')
if not fs.is_file(_msproot / 'include' / 'readcon-db.h')
    error('missing shipped header include/readcon-db.h')
endif

cc = meson.get_compiler('c')
cargo_prog = find_program('cargo', required: true)
_py = find_program('python3', 'python')

_rust_sys_deps = [dependency('threads')]
if host_machine.system() == 'linux'
    # Name-only: find_library('dl') against a pixi gcc is /usr/lib/libdl.so
    # and Meson records that host dir in the consumer's DT_RPATH.
    if cc.has_link_argument('-ldl')
        _rust_sys_deps += declare_dependency(link_args: ['-ldl'])
    else
        _rust_sys_deps += cc.find_library('dl', required: true)
    endif
    if cc.has_link_argument('-lm')
        _rust_sys_deps += declare_dependency(link_args: ['-lm'])
    else
        _rust_sys_deps += cc.find_library('m', required: true)
    endif
endif

_so = host_machine.system() == 'darwin' ? '.dylib' : '.so'
_cargo_shared = 'libreadcon_db' + _so
_cargo_static = 'libreadcon_db.a'
_profile = get_option('buildtype') == 'debug' ? 'debug' : 'release'

# Every dest src/**/*.rs the cargo target compiles. A hand list omitted
# lowest_mode.rs and the newer manifold factories, so a Dimer=14 change
# left libreadcon_db.so stale inside a gpr_optim meson tree.
_readcon_db_rs_raw = run_command(
    _py,
    '-c',
    'import pathlib, sys; r = pathlib.Path(sys.argv[1]); print("\\n".join(sorted(str(p.relative_to(r)) for p in r.glob("src/**/*.rs"))))',
    _msproot,
    check: true,
).stdout().strip()
if _readcon_db_rs_raw != ''
    _readcon_db_rs = _readcon_db_rs_raw.split('\n')
else
    _readcon_db_rs = []
endif

readcon_db_cargo = custom_target(
    'readcon-db-cargo',
    input: files('Cargo.toml', 'src/lib.rs'),
    depend_files: files('Cargo.lock') + files(_readcon_db_rs),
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
        get_option('readcon_db_features'),
    ],
    console: true,
)

readcon_db_dep = declare_dependency(
    include_directories: _incdir,
    link_with: readcon_db_cargo[1],
    dependencies: _rust_sys_deps,
    compile_args: ['-DUSE_RGMIN'],
)
meson.override_dependency('readcon-db', readcon_db_dep)
