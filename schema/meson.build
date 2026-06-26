capnp_rpc_dep = dependency('capnp-rpc')
_mbproot = meson.project_build_root()
capnpc_ = find_program('capnpc')
capnpc_cpp_ = find_program('capnpc-c++')
capnpc_cpp_out = '-o' + capnpc_cpp_.full_path() + ':' + (_mbproot / 'schema')
gen_capnp = custom_target(
    'gen_capnp',
    input: ['gprd_params.capnp'],
    output: ['gprd_params.capnp.c++', 'gprd_params.capnp.h'],
    command: [
        capnpc_,
        capnpc_cpp_out,
        '@INPUT@',
        '--verbose',
        '--src-prefix=../schema',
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
        capnpc_cpp_out,
        '@INPUT@',
        '--verbose',
        '--src-prefix=../schema',
    ],
)
param_capnp = library(
    'param_capnp',
    gen_capnp,
    gen_capnp_unified,
    dependencies: gpr_optim_deps + capnp_rpc_dep,
    cpp_args: gpr_optim_args,
    include_directories: gpr_optim_incdirs,
    install: true,
)
