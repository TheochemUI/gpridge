// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "TrainingCholesky.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include "FixedOrderKernels.h"
#include "schemeii/SchemeII.h"

#ifdef GPR_LINALG_SCALAPACK
#include "DistributedState.h"
#endif

namespace gpr::linalg {
namespace {
constexpr int panel_width = 256;

// Fixed-order panel factor: the Cholesky factor of the leading block, then
// the rows below by X L^-T. The rounding depends on the panel values only.
bool factorPanel(ProductMatrix panel)
{
    const Eigen::Index width = panel.cols();
    if (!fixed::choleskyLower(panel.data(), panel.outerStride(), width))
        return false;
    if (panel.rows() > width)
        fixed::solveRightLowerTranspose(
            panel.data(), panel.outerStride(), width, panel.data() + width,
            panel.outerStride(), panel.rows() - width);
    return panel.allFinite();
}

// trailing -= left right^T on and below the diagonal of a square trailing
// block (left and right are the same border). The in-process Scheme II
// engine computes only the lower block columns from prepared residues.
void updateTrailingLower(ConstProductMatrix border, ProductMatrix trailing)
{
    const auto scheme = schemeIIContext();
    if (!scheme) {
        if (!tryTrainingProduct(border, border, trailing, false, true, -1.0,
                                1.0, true))
            trailing.noalias() -= border * border.transpose();
        return;
    }
    const Eigen::Index rows = border.rows(), width = border.cols();
    const schemeii::Plan plan = scheme->plan(width);
    const schemeii::Operand left = scheme->prepareRows(
        border.data(), border.outerStride(), false, rows, width, plan);
    const schemeii::Operand right = scheme->prepareColumns(
        border.data(), border.outerStride(), true, width, rows, plan);
    std::vector<schemeii::Task> tasks;
    for (Eigen::Index first = 0; first < rows; first += panel_width) {
        const Eigen::Index columns =
            std::min<Eigen::Index>(panel_width, rows - first);
        tasks.push_back(
            {&left, first, rows - first, &right, first, columns, -1.0, 1.0,
             trailing.data() + first + first * trailing.outerStride(),
             trailing.outerStride()});
    }
    scheme->run(tasks);
}

void updateTrailing(ConstProductMatrix left, ConstProductMatrix right,
                    ProductMatrix trailing)
{
    // Partitioned: the arithmetic of a local block cannot depend on its
    // size, which follows the process grid.
    if (!tryTrainingProduct(left, right, trailing, false, true, -1.0, 1.0,
                            true))
        trailing.noalias() -= left * right.transpose();
}
}  // namespace

bool trainingCholeskySelected(Eigen::Index order)
{
    return order >= 2 * panel_width && trainingProductConfigured();
}

bool trainingCholeskyDistributedSelected(Eigen::Index order)
{
    // The in-process Scheme II engine serves the reproducible tile
    // factorization instead, which keeps the block-cyclic layout and gathers
    // no panel on one rank.
    return order >= 2 * panel_width && trainingProductLibraryLoaded();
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
            updateTrailingLower(border,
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
        // The panel moves by a hand-packed gather and owner-side writes with
        // local offsets in std::size_t; Cpdgemr2d forms LP64 offsets and
        // cannot reach past 2^31 - 1 local entries.
        Eigen::MatrixXd panel =
            state.gather_block(values, desc, first, first, panel_rows, width,
                               /*broadcast_result=*/false);
        int valid = 1;
        if (state.is_root()) valid = factorPanel(panel);
        MPI_Bcast(&valid, 1, MPI_INT, 0, state.world_comm());
        if (!valid) return false;
        if (!state.is_root()) panel.resize(panel_rows, width);
        MPI_Bcast(panel.data(), panel_rows * width, MPI_DOUBLE, 0,
                  state.world_comm());
        {
            const auto row_first =
                static_cast<int>(std::lower_bound(global_rows.begin(),
                                                  global_rows.end(), first) -
                                 global_rows.begin());
            const auto column_first =
                static_cast<int>(std::lower_bound(global_columns.begin(),
                                                  global_columns.end(), first) -
                                 global_columns.begin());
            for (int column = column_first;
                 column < columns && global_columns[column] < first + width;
                 ++column)
                for (int row = row_first; row < rows; ++row)
                    local(row, column) = panel(global_rows[row] - first,
                                               global_columns[column] - first);
        }
        if (panel_rows == width) break;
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
                updateTrailing(
                    left, right,
                    local.bottomRightCorner(left.rows(), right.rows()));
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
