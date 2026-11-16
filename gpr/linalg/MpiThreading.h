// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
#include <mpi.h>

namespace gpr::linalg {

/// SLATE tasks can communicate concurrently from OpenMP worker threads.
inline constexpr int requiredMpiThreadSupport() noexcept
{
#ifdef GPR_LINALG_SLATE
    return MPI_THREAD_MULTIPLE;
#else
    return MPI_THREAD_FUNNELED;
#endif
}

inline constexpr const char* mpiThreadSupportError() noexcept
{
#ifdef GPR_LINALG_SLATE
    return "SLATE requires MPI_THREAD_MULTIPLE thread support";
#else
    return "distributed execution requires MPI_THREAD_FUNNELED thread support";
#endif
}

}  // namespace gpr::linalg
#endif
