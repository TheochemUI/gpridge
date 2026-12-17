capnp_rpc_dep = dependency('capnp-rpc')
_mbproot = meson.project_build_root()
capnpc_ = find_program('capnpc')
capnpc_cpp_ = find_program('capnpc-c++')
capnpc_cpp_out = '-o' + capnpc_cpp_.full_path() + ':' + (_mbproot / 'schema')
# params.capnp's $Cxx.namespace annotation imports the standard
# /capnp/c++.capnp, which lives at <capnp-prefix>/include/capnp/c++.capnp.
# Some capnpc installs (e.g. conda/pixi) do not carry that import root on the
# default path, so derive it from the capnpc binary location (<prefix>/bin)
# and pass it as an explicit import path.
_fs = import('fs')
_capnp_prefix = _fs.parent(_fs.parent(capnpc_.full_path()))
capnp_import_flag = '-I' + (_capnp_prefix / 'include')
gen_capnp = custom_target(
    'gen_capnp',
    input: ['gprd_params.capnp'],
    output: ['gprd_params.capnp.c++', 'gprd_params.capnp.h'],
    command: [
        capnpc_,
        capnpc_cpp_out,
        '@INPUT@',
        '--verbose',
        '--src-prefix=' + meson.current_source_dir(),
    ],
)
# Unified-schema (params.capnp) C++ binding. Emitted into the gpr::schema
# namespace (see the $Cxx.namespace annotation in params.capnp) so its
# InputParameters root does not collide with the legacy gprd_params.capnp one.
gen_capnp_unified = custom_target(
    'gen_capnp_unified',
    input: ['params.capnp'],
    output: ['params.capnp.c++', 'params.capnp.h'],
    command: [
        capnpc_,
        capnp_import_flag,
        '-I' + (meson.project_source_root() / 'subprojects/rgpot/CppCore'),
        # Potentials.capnp imports "common.capnp" from the rgpot rpc tree.
        # capnpc does not inherit that directory from the CppCore prefix.
        '-I' + (
            meson.project_source_root() / 'subprojects/rgpot/CppCore/rgpot/rpc'
        ),
        capnpc_cpp_out,
        '@INPUT@',
        '--verbose',
        '--src-prefix=' + meson.current_source_dir(),
    ],
)
param_capnp = library(
    'param_capnp',
    gen_capnp,
    gen_capnp_unified,
    dependencies: gpridge_deps + capnp_rpc_dep,
    cpp_args: gpridge_args,
    include_directories: gpridge_incdirs,
    install: true,
)
