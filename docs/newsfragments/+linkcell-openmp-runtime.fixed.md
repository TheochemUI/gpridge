The linkcell wrap is d-SEAMS/linkcell `v0.7.0`. `36ae8eb7`, the merge
of PR #39, and `f345776`, the merge of PR #38, are ancestors, so the
OpenMP runtime is linked only when `use_openmp` is on and a Clang build links one OpenMP runtime instead of two. Clang builds
need LLVM's `libomp` and `omp.h` at configure time. The Spack recipe
stays at `f345776`.
