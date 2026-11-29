The linkcell wrap is d-SEAMS/linkcell `36ae8eb7` (crate 0.4.3), the
merge of PR #39 on main. `f345776`, the merge of PR #38, is an ancestor,
and a Clang build links one OpenMP runtime instead of two. Clang builds
need LLVM's `libomp` and `omp.h` at configure time. The Spack recipe
stays at `f345776`.
