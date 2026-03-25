gbench_dep = dependency('benchmark', required: true)

executable(
    'bench_distance',
    'bench_distance.cpp',
    dependencies: [gbench_dep, gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    install: false,
)

executable(
    'bench_sexpatcf',
    'bench_sexpatcf.cpp',
    dependencies: [gbench_dep, gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    install: false,
)

executable(
    'precision_sparsity',
    'precision_sparsity.cpp',
    dependencies: [gpr_optim_deps],
    include_directories: gpr_optim_incdirs,
    link_with: libgpr_optim,
    cpp_args: gpr_optim_args,
    install: false,
)

# DBCSR sparse benchmark (optional: requires MPI + DBCSR)
dbcsr_dep = dependency('DBCSR', method: 'cmake', modules: ['DBCSR::dbcsr_c'], required: false)
mpi_dep = dependency('mpi', language: 'c', required: false)
if dbcsr_dep.found() and mpi_dep.found()
    executable(
        'bench_dbcsr_sparse',
        'bench_dbcsr_sparse.cpp',
        dependencies: [gpr_optim_deps, dbcsr_dep, mpi_dep],
        include_directories: gpr_optim_incdirs,
        link_with: libgpr_optim,
        cpp_args: gpr_optim_args,
        install: false,
    )
endif
