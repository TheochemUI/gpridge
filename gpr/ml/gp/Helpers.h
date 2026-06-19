// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

// TU-private leaf helpers shared across the GP module .cpp split.
// All functions are inline so the header can be included from multiple
// translation units without ODR violations. None of these helpers cache
// state or own resources; each takes its inputs as const references and
// returns by value.

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../../backend/Macros.h"
#include "../../../structures/Structures.h"
#include "../../prior/PriorBase.h"
#include "../GaussianProcessRegression.h"

#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#endif

namespace gpr::detail {

inline constexpr double kInlaMaxLogMagnSigma2 = 0.6931471805599453 - 1e-3;

inline ScgCurvatureMode parseScgCurvatureMode(const std::string& value)
{
    if (value == "exact") return ScgCurvatureMode::EXACT;
    if (value == "finite_difference")
        return ScgCurvatureMode::FINITE_DIFFERENCE;
    throw std::invalid_argument("Unknown SCG curvature_mode: " + value);
}

inline double localTraceProduct(const EigenMatrix& A, const EigenMatrix& B)
{
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double sum = 0.0;
    const Eigen::Index size = A.size();
    const double* a = A.data();
    const double* b = B.data();
    for (Eigen::Index i = 0; i < size; ++i) sum += a[i] * b[i];
    return sum;
}

inline Eigen::Index leadingDerivativeBlockSize(const Eigen::VectorXd& indices,
                                               const double block_value)
{
    Eigen::Index count = 0;
    while (count < indices.size() && indices(count) == block_value) ++count;
    return count;
}

inline void addConstantCovarianceBlock(ConstantCF* const_cov_fun,
                                       const Eigen::VectorXd& row_indices,
                                       const Eigen::VectorXd& col_indices,
                                       EigenMatrix& matrix)
{
    if (const_cov_fun == nullptr || matrix.size() == 0) return;
    const double const_sigma2 = const_cov_fun->getConstSigma2();
    if (const_sigma2 == 0.0) return;

    const Eigen::Index row_block =
        leadingDerivativeBlockSize(row_indices, 0.0);
    const Eigen::Index col_block =
        leadingDerivativeBlockSize(col_indices, 0.0);
    if (row_block <= 0 || col_block <= 0 || row_block > matrix.rows() ||
        col_block > matrix.cols()) {
        return;
    }
    matrix.topLeftCorner(row_block, col_block).array() += const_sigma2;
}

inline bool symmetrizeObservedInformation(Eigen::MatrixXd& H)
{
    if (H.rows() == 0 || H.rows() != H.cols() || !H.allFinite()) {
        return false;
    }
    H = 0.5 * (H + H.transpose());
    return H.allFinite();
}

inline Eigen::VectorXd inlaClipToLogBox(const Eigen::VectorXd& theta,
                                        const Eigen::VectorXd& lower,
                                        const Eigen::VectorXd& upper)
{
    Eigen::VectorXd clipped = theta;
    for (Eigen::Index i = 0; i < clipped.size(); ++i) {
        clipped(i) = std::min(upper(i), std::max(lower(i), clipped(i)));
    }
    return clipped;
}

inline void appendScalarColumn(FieldMatrixd& row, const double value)
{
    if (row.size() == 0) {
        row.resize(1, 1);
        row(0, 0) = value;
        return;
    }
    const Eigen::Index old_cols = row.cols();
    row.conservativeResize(1, old_cols + 1);
    row(0, old_cols) = value;
}

inline Eigen::Vector3d priorParametersVector(const PriorBase& prior)
{
    Eigen::Vector3d out;
    out << prior.getMu(), prior.getS2(), prior.getNu();
    return out;
}

inline void writePredictionVectorToObservation(const Observation& query,
                                               const Eigen::VectorXd& values,
                                               Observation& out)
{
    const Index_t n = query.R.rows();
    const Index_t D = query.R.cols();
    out = query;
    out.E.resize(1, n);
    out.E = Eigen::Map<const Eigen::RowVectorXd>(values.data(), n);
    out.G.resize(n, D);
    out.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::ColMajor>>(
        values.data() + n, n, D);
}

// In-place variant used by the BMA and PSIS predict paths: image1 is
// the destination for a flattened (N_im * (D + 1)) prediction vector.
// Differs from writePredictionVectorToObservation in that it does not
// reset image1 from a separate query (the caller already has the query
// shape on image1).
inline void writeBMAOutput(const Eigen::VectorXd& flat, Index_t N_im,
                           Index_t D, Observation& image1)
{
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(flat.data(), N_im);
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        flat.data() + N_im, N_im, D);
}

template <typename EigenObject>
inline bool reduce_laplace_factor_vectors_in_grid_order(
    std::vector<EigenObject>& factor_values)
{
    if (factor_values.empty()) return true;

    const Eigen::Index n_values = factor_values.front().size();
    for (const auto& values: factor_values) {
        if (values.size() != n_values) return false;
    }
    const Eigen::Index n_factors =
        static_cast<Eigen::Index>(factor_values.size());
    const Eigen::Index n_total = n_values * n_factors;
    if (n_total > std::numeric_limits<int>::max()) return false;

#ifdef GPR_LINALG_SCALAPACK
    if (gpr::linalg::DistributedState::instance().nprocs() > 1 &&
        n_total > 0) {
        std::vector<double> buffer(static_cast<std::size_t>(n_total), 0.0);
        for (Eigen::Index k = 0; k < n_factors; ++k) {
            std::copy_n(factor_values[static_cast<std::size_t>(k)].data(),
                        static_cast<std::size_t>(n_values),
                        buffer.data() +
                            static_cast<std::size_t>(k * n_values));
        }

        gpr::linalg::ordered_sum_bcast(buffer.data(),
                                       static_cast<int>(n_total));

        for (Eigen::Index k = 0; k < n_factors; ++k) {
            std::copy_n(buffer.data() + static_cast<std::size_t>(k * n_values),
                        static_cast<std::size_t>(n_values),
                        factor_values[static_cast<std::size_t>(k)].data());
        }
    }
#endif

    return true;
}

}  // namespace gpr::detail
