// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>

#include "MpiCollectives.h"

namespace gpr::linalg {

/// Assemble disjoint entries, propagate failures within the owning group,
/// and replicate the tensors. The body joins its workers before returning;
/// only the calling thread enters MPI collectives.
template <class Matrices, class Body>
void assembleCollectively(const MpiContext& context, Matrices& result,
                          const Body& body)
{
    std::exception_ptr failure;
    try {
        body();
    } catch (...) {
        failure = std::current_exception();
    }
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (context.is_distributed()) {
        int failed = failure ? 1 : 0;
        if (MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error("could not share assembly status");
        if (failed && !failure)
            throw std::runtime_error("assembly failed on another rank");
    }
#endif
    if (failure) std::rethrow_exception(failure);
    if (!context.is_distributed()) return;
    constexpr Eigen::Index maximum = std::numeric_limits<int>::max();
    for (auto& matrix: result)
        for (Eigen::Index offset = 0; offset < matrix.size();) {
            const int entries =
                static_cast<int>(std::min(maximum, matrix.size() - offset));
            disjoint_sum_bcast(matrix.data() + offset, entries, context);
            offset += entries;
        }
}

}  // namespace gpr::linalg
