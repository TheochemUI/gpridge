// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
#include "TrainingCholesky.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef GPR_LINALG_SCALAPACK
#include "DistributedState.h"
#endif

namespace gpr::linalg {
namespace {
constexpr int panel_width = 256;

bool factorPanel(ProductMatrix panel)
{
    const Eigen::Index width = panel.cols();
    Eigen::LLT<Eigen::MatrixXd> factor(panel.topRows(width));
    if (factor.info() != Eigen::Success) return false;
    panel.topRows(width) = factor.matrixL();
    if (panel.rows() > width) {
        Eigen::MatrixXd right =
            panel.bottomRows(panel.rows() - width).transpose();
        factor.matrixL().solveInPlace(right);
        panel.bottomRows(panel.rows() - width) = right.transpose();
    }
    return panel.allFinite();
}

void updateTrailing(ConstProductMatrix left, ConstProductMatrix right,
                    ProductMatrix trailing, bool partitioned = false)
{
    if (!tryTrainingProduct(left, right, trailing, false, true, -1.0, 1.0,
                            partitioned))
        trailing.noalias() -= left * right.transpose();
}
}  // namespace

bool trainingCholeskySelected(Eigen::Index order)
{
    return order >= 2 * panel_width && trainingProductConfigured();
}

bool trainingCholeskyLower(ProductMatrix lower)
{
    if (lower.rows() != lower.cols()) return false;
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    for (Eigen::Index first = 0; first < lower.rows(); first += panel_width) {
        const Eigen::Index rows = lower.rows() - first;
        const Eigen::Index width = std::min<Eigen::Index>(panel_width, rows);
        auto panel = lower.block(first, first, rows, width);
        if (!factorPanel(panel)) return false;
        const Eigen::Index remaining = rows - width;
        if (remaining > 0) {
            const auto border = panel.bottomRows(remaining);
            updateTrailing(border, border,
                           lower.bottomRightCorner(remaining, remaining));
        }
    }
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    return true;
}

#ifdef GPR_LINALG_SCALAPACK
bool trainingCholeskyDistributed(double* lower, const int* desc, int order,
                                 const DistributedState& state)
{
    if (!desc || order <= 0 || desc[1] != state.context() || desc[2] != order ||
        desc[3] != order || desc[4] <= 0 || desc[5] <= 0 || desc[6] < 0 ||
        desc[6] >= state.nprow() || desc[7] < 0 || desc[7] >= state.npcol())
        return false;
    const int nprow = state.nprow(), npcol = state.npcol();
    const int myrow = state.myrow(), mycol = state.mycol();
    const int rows = numroc_(&order, &desc[4], &myrow, &desc[6], &nprow);
    const int columns = numroc_(&order, &desc[5], &mycol, &desc[7], &npcol);
    if (desc[8] < std::max(1, rows)) return false;
    const int row_coordinate = (myrow - desc[6] + nprow) % nprow;
    const int column_coordinate = (mycol - desc[7] + npcol) % npcol;
    std::vector<int> global_rows(rows), global_columns(columns);
    for (int row = 0; row < rows; ++row)
        global_rows[row] =
            state.global_index_for_local(row, desc[4], row_coordinate, nprow);
    for (int column = 0; column < columns; ++column)
        global_columns[column] = state.global_index_for_local(
            column, desc[5], column_coordinate, npcol);
    double dummy = 0.0;
    double* values = rows && columns ? lower : &dummy;
    Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> local(
        values, rows, columns, Eigen::OuterStride<>(desc[8]));
    for (int column = 0; column < columns; ++column)
        for (int row = 0; row < rows; ++row)
            if (global_rows[row] < global_columns[column])
                local(row, column) = 0.0;

    for (int first = 0; first < order; first += panel_width) {
        const int panel_rows = order - first;
        const int width = std::min(panel_width, panel_rows);
        if (panel_rows > std::numeric_limits<int>::max() / width)
            throw std::length_error(
                "training Cholesky panel exceeds MPI count");
        Eigen::MatrixXd panel(panel_rows, width);
        int panel_desc[9], zero = 0, info = 0;
        const int context = state.context();
        descinit_(panel_desc, &panel_rows, &width, &panel_rows, &width, &zero,
                  &zero, &context, &panel_rows, &info);
        if (info != 0)
            throw std::runtime_error("invalid training panel descriptor");
        Cpdgemr2d(panel_rows, width, values, first + 1, first + 1, desc,
                  panel.data(), 1, 1, panel_desc, context);
        int valid = 1;
        if (state.is_root()) valid = factorPanel(panel);
        MPI_Bcast(&valid, 1, MPI_INT, 0, state.world_comm());
        if (!valid) return false;
        Cpdgemr2d(panel_rows, width, panel.data(), 1, 1, panel_desc, values,
                  first + 1, first + 1, desc, context);
        if (panel_rows == width) break;
        MPI_Bcast(panel.data(), panel_rows * width, MPI_DOUBLE, 0,
                  state.world_comm());
        const int row_start =
            std::lower_bound(global_rows.begin(), global_rows.end(),
                             first + width) -
            global_rows.begin();
        const int column_start =
            std::lower_bound(global_columns.begin(), global_columns.end(),
                             first + width) -
            global_columns.begin();
        int failed = 0;
        std::string failure;
        try {
            if (rows > row_start && columns > column_start) {
                Eigen::MatrixXd left(rows - row_start, width);
                Eigen::MatrixXd right(columns - column_start, width);
                for (int row = row_start; row < rows; ++row)
                    left.row(row - row_start) =
                        panel.row(global_rows[row] - first);
                for (int column = column_start; column < columns; ++column)
                    right.row(column - column_start) =
                        panel.row(global_columns[column] - first);
                if (panel_rows - width >= 128)
                    updateTrailing(
                        left, right,
                        local.bottomRightCorner(left.rows(), right.rows()),
                        true);
                else
                    local.bottomRightCorner(left.rows(), right.rows())
                        .noalias() -= left * right.transpose();
            }
        } catch (const std::exception& exception) {
            failed = 1;
            failure = exception.what();
        }
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                      state.world_comm());
        if (failed)
            throw std::runtime_error(
                failure.empty()
                    ? "training Cholesky update failed on another rank"
                    : failure);
    }
    return true;
}
#endif
}  // namespace gpr::linalg
