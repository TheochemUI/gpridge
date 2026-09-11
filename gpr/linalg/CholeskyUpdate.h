// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <cmath>

#include "../../backend/Macros.h"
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
    Eigen::VectorXd update = vector;
    for (Eigen::Index j = 0; j < n; ++j) {
        const double diagonal = lower(j, j);
        const double radius = std::hypot(diagonal, update(j));
        if (!(diagonal > 0.0) || !std::isfinite(radius)) return false;
        const double cosine = diagonal / radius;
        const double sine = update(j) / radius;
        lower(j, j) = radius;
        for (Eigen::Index i = j + 1; i < n; ++i) {
            const double value = lower(i, j);
            const double tail = update(i);
            lower(i, j) = std::fma(sine, tail, cosine * value);
            update(i) = std::fma(-sine, value, cosine * tail);
        }
    }
    return true;
}

/// Update the selected backend's live Cholesky factor in its existing layout.
inline bool cholesky_rank_update(EigenMatrix& lower,
                                 const Eigen::VectorXd& vector
#ifdef GPR_LINALG_SCALAPACK
                                 , DistributedState& state = DistributedState::instance()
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
    const int rows = state.local_rows(n);
    std::vector<int> global_rows;
    global_rows.reserve(rows);
    for (int i = 0; i < n; ++i)
        if ((i / block) % state.nprow() == state.myrow())
            global_rows.push_back(i);
    Eigen::VectorXd update = vector;
    std::vector<double> column(static_cast<std::size_t>(rows));
    MPI_Comm row_comm = MPI_COMM_NULL;
    MPI_Comm_split(state.world_comm(), state.myrow(), state.mycol(), &row_comm);
    double* factor = state.cached_L_mut();
    bool valid = true;
    for (int j = 0; j < n; ++j) {
        const int owner_row = (j / block) % state.nprow();
        const int owner_col = (j / block) % state.npcol();
        const int local_col =
            state.local_index_for_global(j, block, owner_col, state.npcol());
        double pivot[2] = {0.0, 0.0};
        if (state.owns_global_entry(j, j)) {
            const int local_row = state.local_index_for_global(
                j, block, owner_row, state.nprow());
            pivot[0] =
                factor[local_row + static_cast<std::size_t>(local_col) * rows];
            pivot[1] = update(j);
        }
        MPI_Bcast(pivot, 2, MPI_DOUBLE, owner_row * state.npcol() + owner_col,
                  state.world_comm());
        const double radius = std::hypot(pivot[0], pivot[1]);
        if (!(pivot[0] > 0.0) || !std::isfinite(radius)) {
            valid = false;
            break;
        }
        const double cosine = pivot[0] / radius;
        const double sine = pivot[1] / radius;
        if (state.mycol() == owner_col)
            for (int local_row = 0; local_row < rows; ++local_row)
                column[local_row] =
                    factor[local_row +
                           static_cast<std::size_t>(local_col) * rows];
        MPI_Bcast(column.data(), rows, MPI_DOUBLE, owner_col, row_comm);
        for (int local_row = 0; local_row < rows; ++local_row) {
            const int i = global_rows[local_row];
            if (i < j) continue;
            if (i == j) {
                if (state.mycol() == owner_col)
                    factor[local_row +
                           static_cast<std::size_t>(local_col) * rows] = radius;
                continue;
            }
            const double value = column[local_row];
            const double tail = update(i);
            if (state.mycol() == owner_col)
                factor[local_row + static_cast<std::size_t>(local_col) * rows] =
                    std::fma(sine, tail, cosine * value);
            update(i) = std::fma(-sine, value, cosine * tail);
        }
    }
    MPI_Comm_free(&row_comm);
    if (!valid) state.invalidate_L();
    return valid;
#else
    return rank_one_update_lower(lower, vector);
#endif
}

}  // namespace gpr::linalg
