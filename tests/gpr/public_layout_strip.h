// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

// Forced in before the public headers so a dependency's -D flags cannot
// change the layout this consumer measures. The library is compiled with
// the real flags; the two must still agree.

#ifdef USE_RGMIN
#undef USE_RGMIN
#endif
#ifdef GPR_LINALG_KOKKOS
#undef GPR_LINALG_KOKKOS
#endif
#ifdef GPR_KOKKOS_EXECUTION_KIND
#undef GPR_KOKKOS_EXECUTION_KIND
#endif
#ifdef GPR_KOKKOS_MEMORY_KIND
#undef GPR_KOKKOS_MEMORY_KIND
#endif
#ifdef GPR_USE_STDPAR
#undef GPR_USE_STDPAR
#endif
#ifdef GPR_LINALG_SCALAPACK
#undef GPR_LINALG_SCALAPACK
#endif
#ifdef GPR_LINALG_SLATE
#undef GPR_LINALG_SLATE
#endif
#ifdef USE_READCON
#undef USE_READCON
#endif
#ifdef USE_READCON_DB
#undef USE_READCON_DB
#endif
#ifdef USE_CERES
#undef USE_CERES
#endif
#ifdef USE_ANNEAL
#undef USE_ANNEAL
#endif
#ifdef USE_OPENMP
#undef USE_OPENMP
#endif
#ifdef WITH_HDF5
#undef WITH_HDF5
#endif
#ifdef USE_HIGHWAY
#undef USE_HIGHWAY
#endif
#ifdef GPR_HAVE_OPENBLAS
#undef GPR_HAVE_OPENBLAS
#endif
#ifdef GPR_HAVE_MPI
#undef GPR_HAVE_MPI
#endif
