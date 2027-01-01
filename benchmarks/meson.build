gbench_dep = dependency(
    'benchmark',
    required: true,
    default_options: ['tests=disabled'],
)

if linalg_backend not in ['scalapack', 'slate']
    executable(
        'bench_dense_backend',
        'bench_dense_backend.cpp',
        dependencies: [gpridge_deps, gpridge_dep],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        install: false,
    )
endif

executable(
    'bench_prediction_products',
    'bench_prediction_products.cpp',
    dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_local_gp',
    'bench_local_gp.cpp',
    dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

if featomic_dep.found()
    executable(
        'bench_featomic',
        'bench_rgdesc.cpp',
        dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
        cpp_args: gpridge_args + ['-DGPR_BENCH_FEATOMIC'],
        link_language: 'cpp',
        install: false,
    )
endif

if rgdesc_dep.found()
    executable(
        'bench_rgdesc',
        'bench_rgdesc.cpp',
        dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        install: false,
    )
endif

executable(
    'bench_certified_gram',
    'bench_certified_gram.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_training_product',
    'bench_training_product.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_args: 'bench_training_product' in quadmath_link_targets ? [
        '-lquadmath',
    ] : [],
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_distance',
    'bench_distance.cpp',
    dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_sexpatcf',
    'bench_sexpatcf.cpp',
    dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

# Own main so one run is deterministic under callgrind; see the file header.
executable(
    'bench_mean_hessian',
    'bench_mean_hessian.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_scg_curvature',
    'bench_scg_curvature.cpp',
    dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

executable(
    'bench_laplace_vs_bma',
    'bench_laplace_vs_bma.cpp',
    dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

# HS-SVD vs Cholesky GP-solve A/B (own main, no google-benchmark): deterministic
# under callgrind/cachegrind. argv: chol|hssvd reps [n].
executable(
    'bench_hssvd_solve',
    'bench_hssvd_solve.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

# Not a google-benchmark timing target: it reports the rank the D-SKIP product
# needs after each dimension, which is what decides whether the product form is
# cheaper than the exact matrix on this kernel.
executable(
    'bench_dskip_rank',
    'bench_dskip_rank.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

# Reports how many neighbours the local conditioning needs before it tracks the
# global solve, and how large the local systems are at that point.
executable(
    'bench_vecchia_accuracy',
    'bench_vecchia_accuracy.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

# Reports the oracle calls and the force errors of the learning potential when
# its gate reads the energy, the force components, or one after the other.
executable(
    'bench_active_gp_gate',
    'bench_active_gp_gate.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

# Standalone: no google-benchmark harness, it prints one line per size and
# is meant to be read rather than tracked.
executable(
    'bench_arrowhead_append',
    'bench_arrowhead_append.cpp',
    dependencies: [gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)

# Along-path SPDE field against the dense derivative GP on one obs-archive.
if use_readcon_db
    executable(
        'bench_path_gmrf',
        'bench_path_gmrf.cpp',
        dependencies: [gpridge_deps, gpridge_dep],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        install: false,
    )
endif

# Strong- and weak-scaling benchmark of the distributed factorization, solves,
# log-determinant and solve-based trace. Launched under mpiexec or srun by
# hand; it is not a test.
if linalg_backend in ['scalapack', 'slate']
    executable(
        'bench_exact_reduction',
        'bench_exact_reduction.cpp',
        dependencies: [gpridge_deps, gpridge_dep],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        install: false,
    )
    executable(
        'bench_distributed_gp',
        'bench_distributed_gp.cpp',
        dependencies: [gpridge_deps, gpridge_dep],
        cpp_args: gpridge_args,
        link_language: 'cpp',
        install: false,
    )
endif

if linalg_backend == 'kokkos'
    molecular_bench_source = files('bench_molecular_posterior.cpp')
    molecular_bench_deps = [gpridge_dep, eigen_dep] + kokkos_full_deps
    if kokkos_cuda
        molecular_bench_source = files('bench_molecular_posterior.cu')
        # The library dependency carries host compiler arguments such as
        # -march, which nvcc rejects; a device unit takes its include and
        # link parts, as the device tests do.
        molecular_bench_deps = [
            gpridge_dep.partial_dependency(
                includes: true,
                link_args: true,
                links: true,
            ),
            eigen_dep,
        ] + kokkos_full_deps
    endif
    executable(
        'bench_molecular_posterior',
        molecular_bench_source,
        dependencies: molecular_bench_deps,
        include_directories: gpridge_incdirs,
        cpp_args: gpridge_args,
        cuda_args: gpridge_cuda_args,
        link_language: 'cpp',
        install: false,
    )
endif

executable(
    'bench_radial_mean_derivatives',
    'bench_radial_mean_derivatives.cpp',
    dependencies: [gbench_dep, gpridge_deps, gpridge_dep],
    cpp_args: gpridge_args,
    link_language: 'cpp',
    install: false,
)
