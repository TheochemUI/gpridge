// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>

#include "../../backend/Macros.h"
#include "SafeMath.h"
#ifdef GPR_LINALG_SCALAPACK
#include "DistributedState.h"
#endif

namespace gpr::linalg {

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
    EigenMatrix updated = lower;
    Eigen::VectorXd update = vector;
    for (Eigen::Index j = 0; j < n; ++j) {
        const double diagonal = updated(j, j);
        if (!(diagonal > 0.0) || !std::isfinite(diagonal)) return false;
        const auto givens = gpr::safemath::safeGivens(diagonal, update(j));
        const double radius = givens.r;
        if (!(radius > 0.0) || !std::isfinite(radius)) return false;
        const double cosine = givens.c;
        const double sine = givens.s;
        updated(j, j) = radius;
        for (Eigen::Index i = j + 1; i < n; ++i) {
            const double value = updated(i, j);
            const double tail = update(i);
            const double next_value = std::fma(sine, tail, cosine * value);
            const double next_tail = std::fma(-sine, value, cosine * tail);
            if (!std::isfinite(next_value) || !std::isfinite(next_tail))
                return false;
            updated(i, j) = next_value;
            update(i) = next_tail;
        }
    }
    lower = updated;
    return true;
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
    int mode = 1;
    if (lower.size() == 0) {
        mode = 0;
        const int cached = state.cached_n();
        const int block_size = state.block_size();
        if (state.has_cached_L() && cached > 0 && block_size > 0 &&
            vector.size() == static_cast<Eigen::Index>(cached) &&
            vector.allFinite() &&
            std::min(block_size, cached) <=
                (std::numeric_limits<int>::max() - 1) / 2)
            mode = vector.isZero(0.0) ? 3 : 2;
    }
    if (state.nprocs() > 1)
        MPI_Allreduce(MPI_IN_PLACE, &mode, 1, MPI_INT, MPI_MIN,
                      state.world_comm());
    if (mode == 0) return false;
    if (mode == 3) return true;
    if (mode == 1) return rank_one_update_lower(lower, vector);

    const int n = state.cached_n();
    state.invalidate_derived_cholesky();
    const int block = state.block_size();
    const bool linear = state.cached_L_desc()[1] == state.lin_context();
    const int grid_rows = linear ? state.nprocs() : state.nprow();
    const int grid_cols = linear ? 1 : state.npcol();
    const int proc_row = linear ? state.lin_myrow() : state.myrow();
    const int proc_col = linear ? state.lin_mycol() : state.mycol();
    const int rows = linear ? state.lin_local_rows(n) : state.local_rows(n);
    std::vector<int> global_rows;
    global_rows.reserve(static_cast<std::size_t>(rows));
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
                    factor + (static_cast<std::size_t>(local_first_col) +
                              static_cast<std::size_t>(offset)) *
                                 static_cast<std::size_t>(rows);
                const double diagonal =
                    column[static_cast<std::size_t>(local_first_row) +
                           static_cast<std::size_t>(offset)];
                if (!(diagonal > 0.0) || !std::isfinite(diagonal)) {
                    rotations[0] = 0.0;
                    break;
                }
                const auto givens =
                    gpr::safemath::safeGivens(diagonal, update(j));
                const double radius = givens.r;
                if (!(radius > 0.0) || !std::isfinite(radius)) {
                    rotations[0] = 0.0;
                    break;
                }
                const double cosine = givens.c;
                const double sine = givens.s;
                rotations[1 + 2 * offset] = cosine;
                rotations[2 + 2 * offset] = sine;
                column[static_cast<std::size_t>(local_first_row) +
                       static_cast<std::size_t>(offset)] = radius;
                bool pivot_ok = true;
                for (int i = offset + 1; i < width; ++i) {
                    const double value =
                        column[static_cast<std::size_t>(local_first_row) +
                               static_cast<std::size_t>(i)];
                    const double tail = update(first + i);
                    const double next_value =
                        std::fma(sine, tail, cosine * value);
                    const double next_tail =
                        std::fma(-sine, value, cosine * tail);
                    if (!std::isfinite(next_value) ||
                        !std::isfinite(next_tail)) {
                        pivot_ok = false;
                        break;
                    }
                    column[static_cast<std::size_t>(local_first_row) +
                           static_cast<std::size_t>(i)] = next_value;
                    update(first + i) = next_tail;
                }
                if (!pivot_ok) {
                    rotations[0] = 0.0;
                    break;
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
        int entries_ok = 1;
        if (proc_col == owner_col && rows > 0) {
            for (int offset = 0; offset < width && entries_ok != 0; ++offset) {
                const double cosine = rotations[1 + 2 * offset];
                const double sine = rotations[2 + 2 * offset];
                double* column =
                    factor + (static_cast<std::size_t>(local_first_col) +
                              static_cast<std::size_t>(offset)) *
                                 static_cast<std::size_t>(rows);
                for (int local_row = 0; local_row < rows; ++local_row) {
                    const int i = global_rows[local_row];
                    if (i < end) continue;
                    const double value = column[local_row];
                    const double tail = update(i);
                    const double next_value =
                        std::fma(sine, tail, cosine * value);
                    const double next_tail =
                        std::fma(-sine, value, cosine * tail);
                    if (!std::isfinite(next_value) ||
                        !std::isfinite(next_tail)) {
                        entries_ok = 0;
                        break;
                    }
                    column[local_row] = next_value;
                    update(i) = next_tail;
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
        if (state.nprocs() > 1)
            MPI_Allreduce(MPI_IN_PLACE, &entries_ok, 1, MPI_INT, MPI_MIN,
                          state.world_comm());
        if (entries_ok == 0) {
            valid = false;
            break;
        }
        first = end;
    }
    if (!valid) state.invalidate_L();
    return valid;
#else
    return rank_one_update_lower(lower, vector);
#endif
}

}  // namespace gpr::linalg
