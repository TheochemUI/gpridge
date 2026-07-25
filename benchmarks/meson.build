gbench_dep = dependency('benchmark', required: true)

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
