gbench_dep = dependency('benchmark', required: true)

executable(
    'bench_training_product',
    'bench_training_product.cpp',
    dependencies: [gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_args: ['-lquadmath'],
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_distance',
    'bench_distance.cpp',
    dependencies: [gbench_dep, gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_sexpatcf',
    'bench_sexpatcf.cpp',
    dependencies: [gbench_dep, gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_scg_curvature',
    'bench_scg_curvature.cpp',
    dependencies: [gbench_dep, gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_laplace_vs_bma',
    'bench_laplace_vs_bma.cpp',
    dependencies: [gbench_dep, gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

# HS-SVD vs Cholesky GP-solve A/B (own main, no google-benchmark): deterministic
# under callgrind/cachegrind. argv: chol|hssvd reps [n].
executable(
    'bench_hssvd_solve',
    'bench_hssvd_solve.cpp',
    dependencies: [gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

# Matrix-RHS triangular solve ceiling for the serial GP variance path.  This
# target calls the linked Fortran DTRSM symbol directly because UMA builds
# hide CBLAS symbols from Torch while keeping the LAPACK/BLAS ABI available.
executable(
    'bench_triangular_rhs',
    'bench_triangular_rhs.cpp',
    dependencies: [gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

# Not a google-benchmark timing target: it reports the rank the D-SKIP product
# needs after each dimension, which is what decides whether the product form is
# cheaper than the exact matrix on this kernel.
executable(
    'bench_dskip_rank',
    'bench_dskip_rank.cpp',
    dependencies: [gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

# Reports how many neighbours the local conditioning needs before it tracks the
# global solve, and how large the local systems are at that point.
executable(
    'bench_vecchia_accuracy',
    'bench_vecchia_accuracy.cpp',
    dependencies: [gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

# Standalone: no google-benchmark harness, it prints one line per size and
# is meant to be read rather than tracked.
executable(
    'bench_arrowhead_append',
    'bench_arrowhead_append.cpp',
    dependencies: [gpr_optim_deps, gpr_optim_dep],
    cpp_args: gpr_optim_args,
    link_language: 'cpp',
    install: false,
)

# Along-path SPDE field against the dense derivative GP on one obs-archive.
if use_readcon_db
    executable(
        'bench_path_gmrf',
        'bench_path_gmrf.cpp',
        dependencies: [gpr_optim_deps, gpr_optim_dep],
        cpp_args: gpr_optim_args,
        link_language: 'cpp',
        install: false,
    )
endif

# Strong- and weak-scaling benchmark of the distributed factorization, solves,
# log-determinant and solve-based trace. Launched under mpiexec or srun by
# hand; it is not a test.
if linalg_backend in ['scalapack', 'slate']
    executable(
        'bench_distributed_gp',
        'bench_distributed_gp.cpp',
        dependencies: [gpr_optim_deps, gpr_optim_dep],
        cpp_args: gpr_optim_args,
        link_language: 'cpp',
        install: false,
    )
endif
