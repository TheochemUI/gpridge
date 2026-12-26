// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include "MpiCollectives.h"

namespace gpr::linalg {

/// @brief Propagate failures within one group before entering a data
/// collective. Idle ranks need the same argument error as a worker.
/// A concurrent execution failure takes precedence over a bad input.
inline void shareCollectiveFailure(const MpiContext& context,
                                   const std::exception_ptr& failure,
                                   const char* operation)
{
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    if (context.is_distributed()) {
        enum { success, invalid, failed };
        int local = success;
        if (failure) {
            try {
                std::rethrow_exception(failure);
            } catch (const std::invalid_argument&) {
                local = invalid;
            } catch (...) {
                local = failed;
            }
        }
        int status = local;
        if (MPI_Allreduce(MPI_IN_PLACE, &status, 1, MPI_INT, MPI_MAX,
                          context.comm) != MPI_SUCCESS)
            throw std::runtime_error(std::string("could not share ") +
                                     operation + " status");
        if (status != local) {
            const auto message =
                std::string(operation) + " failed on another rank";
            if (status == invalid) throw std::invalid_argument(message);
            throw std::runtime_error(message);
        }
    }
#else
    (void)context;
    (void)operation;
#endif
    if (failure) std::rethrow_exception(failure);
}

/// @brief Assemble disjoint entries, propagate failures within the owning group,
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
    shareCollectiveFailure(context, failure, "assembly");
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
