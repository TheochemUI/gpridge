// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>

#include "../../backend/Macros.h"
#ifdef GPR_LINALG_SCALAPACK
#include "DistributedState.h"
#endif

namespace gpr::linalg {

/// Factor L L^T + u u^T through orthogonal rotations of [L^T; u^T].
/// `lower` is column-major with the given leading dimension. The base
/// covariance and the update retain their separate rounding scales.
inline bool rank_one_update_lower(double* lower, Eigen::Index leading,
                                  double* update, Eigen::Index n)
{
    if (lower == nullptr || update == nullptr || n <= 0 || leading < n)
        return false;
    bool any = false;
    for (Eigen::Index row = 0; row < n; ++row) {
        if (!std::isfinite(update[row])) return false;
        if (update[row] != 0.0) any = true;
    }
    if (!any) return true;
    for (Eigen::Index j = 0; j < n; ++j) {
        double* column = lower + static_cast<std::ptrdiff_t>(j) *
                                     static_cast<std::ptrdiff_t>(leading);
        const double diagonal = column[j];
        const double radius = std::hypot(diagonal, update[j]);
        if (!(diagonal > 0.0) || !std::isfinite(radius)) return false;
        const double cosine = diagonal / radius;
        const double sine = update[j] / radius;
        column[j] = radius;
        for (Eigen::Index i = j + 1; i < n; ++i) {
            const double value = column[i];
            const double tail = update[i];
            column[i] = std::fma(sine, tail, cosine * value);
            update[i] = std::fma(-sine, value, cosine * tail);
        }
    }
    return true;
}

/// Factor L L^T + u u^T through orthogonal rotations of [L^T; u^T].
/// The base covariance and the update retain their separate rounding scales.
inline bool rank_one_update_lower(EigenMatrix& lower,
                                  const Eigen::VectorXd& vector)
{
    const Eigen::Index n = lower.rows();
    if (n <= 0 || lower.cols() != n || vector.size() != n ||
        !vector.allFinite())
        return false;
    if (vector.isZero(0.0)) return true;
    Eigen::VectorXd update = vector;
    return rank_one_update_lower(lower.data(), lower.outerStride(),
                                 update.data(), n);
}

/// Update the selected backend's live Cholesky factor in its existing layout.
inline bool cholesky_rank_update(
    EigenMatrix& lower, const Eigen::VectorXd& vector
#ifdef GPR_LINALG_SCALAPACK
    ,
    DistributedState& state = DistributedState::instance()
#endif
)
{
#ifdef GPR_LINALG_SCALAPACK
    if (lower.size() != 0) return rank_one_update_lower(lower, vector);
    const int n = state.cached_n();
    if (!state.has_cached_L() || n <= 0 || vector.size() != n ||
        !vector.allFinite())
        return false;
    if (vector.isZero(0.0)) return true;
    state.invalidate_derived_cholesky();
    const int block = state.block_size();
    const bool linear = state.cached_L_desc()[1] == state.lin_context();
    const int grid_rows = linear ? state.nprocs() : state.nprow();
    const int grid_cols = linear ? 1 : state.npcol();
    const int proc_row = linear ? state.lin_myrow() : state.myrow();
    const int proc_col = linear ? state.lin_mycol() : state.mycol();
    const int rows = linear ? state.lin_local_rows(n) : state.local_rows(n);
    std::vector<int> global_rows;
    global_rows.reserve(rows);
    for (int i = 0; i < n; ++i)
        if ((i / block) % grid_rows == proc_row) global_rows.push_back(i);
    Eigen::VectorXd update = vector;
    std::vector<double> row_update(static_cast<std::size_t>(rows));
    std::vector<double> rotations(
        1 + 2 * static_cast<std::size_t>(std::min(block, n)));
    // Rotations reuse the grid's communication contexts across fits; a
    // rank update changes the factor values and leaves its layout intact.
    const auto comms = state.tile_communicators(state.cached_L_desc()[1]);
    double* factor = state.cached_L_mut();
    bool valid = true;
    for (int first = 0; first < n;) {
        const int width = std::min(block, n - first);
        const int end = first + width;
        const int owner_row = (first / block) % grid_rows;
        const int owner_col = (first / block) % grid_cols;
        const int local_first_col =
            state.local_index_for_global(first, block, owner_col, grid_cols);
        rotations[0] = 1.0;
        // Every pivot in this block depends only on its lower triangle and
        // the update entries in these rows. One owner forms the rotations;
        // rows below the block consume them in the same increasing order.
        if (proc_row == owner_row && proc_col == owner_col) {
            const int local_first_row = state.local_index_for_global(
                first, block, owner_row, grid_rows);
            for (int offset = 0; offset < width; ++offset) {
                const int j = first + offset;
                double* column =
                    factor +
                    static_cast<std::size_t>(local_first_col + offset) * rows;
                const double diagonal = column[local_first_row + offset];
                const double radius = std::hypot(diagonal, update(j));
                if (!(diagonal > 0.0) || !std::isfinite(radius)) {
                    rotations[0] = 0.0;
                    break;
                }
                const double cosine = diagonal / radius;
                const double sine = update(j) / radius;
                rotations[1 + 2 * offset] = cosine;
                rotations[2 + 2 * offset] = sine;
                column[local_first_row + offset] = radius;
                for (int i = offset + 1; i < width; ++i) {
                    const double value = column[local_first_row + i];
                    const double tail = update(first + i);
                    column[local_first_row + i] =
                        std::fma(sine, tail, cosine * value);
                    update(first + i) = std::fma(-sine, value, cosine * tail);
                }
            }
        }
        MPI_Bcast(
            rotations.data(), 1 + 2 * width, MPI_DOUBLE,
            comms.rank_of[static_cast<std::size_t>(owner_row) * grid_cols +
                          owner_col],
            state.world_comm());
        if (rotations[0] == 0.0) {
            valid = false;
            break;
        }
        if (proc_col == owner_col && rows > 0) {
            for (int offset = 0; offset < width; ++offset) {
                const double cosine = rotations[1 + 2 * offset];
                const double sine = rotations[2 + 2 * offset];
                double* column =
                    factor +
                    static_cast<std::size_t>(local_first_col + offset) * rows;
                for (int local_row = 0; local_row < rows; ++local_row) {
                    const int i = global_rows[local_row];
                    if (i < end) continue;
                    const double value = column[local_row];
                    const double tail = update(i);
                    column[local_row] = std::fma(sine, tail, cosine * value);
                    update(i) = std::fma(-sine, value, cosine * tail);
                }
            }
            for (int local_row = 0; local_row < rows; ++local_row)
                row_update[local_row] = update(global_rows[local_row]);
        }
        // Replicate the completed row updates across process columns before
        // the next diagonal block selects its owner.
        MPI_Bcast(row_update.data(), rows, MPI_DOUBLE, owner_col, comms.row);
        for (int local_row = 0; local_row < rows; ++local_row)
            update(global_rows[local_row]) = row_update[local_row];
        first = end;
    }
    if (!valid) state.invalidate_L();
    return valid;
#else
    return rank_one_update_lower(lower, vector);
#endif
}

}  // namespace gpr::linalg
