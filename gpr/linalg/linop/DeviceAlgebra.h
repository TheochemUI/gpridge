// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Kokkos execution of the symmetric algebra. The host-facing apply uploads
// its right-hand side, runs the kernels, and downloads the image. A whole
// conjugate-gradient solve and its log-determinant keep every intermediate
// in the execution space; the counters are the resident posterior's
// TransferCounters. Without the Kokkos backend the queries report that the
// device path is not selected. With it, an operator that has no device
// kernel throws rather than evaluating on the host.

#ifndef GPR_LINALG_LINOP_DEVICE_ALGEBRA_H_
#define GPR_LINALG_LINOP_DEVICE_ALGEBRA_H_

#include <Eigen/Core>
#include <cstddef>
#include <functional>

#include "Preconditioner.h"
#include "gpr/linalg/KokkosTransferCounters.h"

namespace gpr::linalg::linop {

class SymmetricOperator;
class StationaryGramOperator;

/// Device apply. Returns false when this build's backend is not Kokkos.
/// Throws std::logic_error when the backend is Kokkos and `op` has no
/// device kernel.
bool applyOnKokkosDevice(const SymmetricOperator& op, const Eigen::MatrixXd& X,
                         Eigen::MatrixXd& Y);

/// Fills one Gram tile on device and downloads it. Returns false when the
/// backend is not Kokkos.
bool kokkosFillStationaryTile(const StationaryGramOperator& op,
                              Eigen::Index row, Eigen::Index column,
                              Eigen::Index rows, Eigen::Index cols,
                              Eigen::MatrixXd& tile);

/// Panel update, factorization and triangular substitution on device.
/// Each returns false when the backend is not Kokkos. kokkosPanelFactor
/// also returns false when a pivot is not positive. `backward` selects
/// the upper substitution of the stored factor.
bool kokkosSchurUpdate(Eigen::MatrixXd& panel, const Eigen::MatrixXd& trail);
bool kokkosPanelFactor(Eigen::MatrixXd& panel, Eigen::Index columns,
                       double& logdet);
bool kokkosPanelSubstitute(Eigen::MatrixXd& y, const Eigen::MatrixXd& stored,
                           Eigen::Index start, bool backward);

/// Rank-k pivoted Cholesky on device. The pivot is a Kokkos argmax over the
/// residual diagonal; the factor is downloaded once, after the search.
/// Returns false when this build has no device kernel for `kernel`.
bool kokkosPartialPivotedCholesky(
    const SymmetricOperator& kernel,
    const std::function<bool(Eigen::Index, double, double)>& keep_going,
    PartialCholesky& result);

struct ResidentCgReport {
    Eigen::VectorXd solution;
    double nlml = 0.0;
    bool converged = false;
    gpr::linalg::detail::TransferCounters upload;
    gpr::linalg::detail::TransferCounters solve;
    gpr::linalg::detail::TransferCounters result;
};

/// One diagonal-preconditioned CG solve and a reorthogonalised Lanczos
/// log-determinant, then the negative log marginal likelihood. `solve`
/// counts copies during the iteration and the quadrature; a resident run
/// leaves it zero. The right-hand side and the operator data are `upload`.
/// The solution and the likelihood value are `result`.
ResidentCgReport residentConjugateGradientNlml(const SymmetricOperator& op,
                                               const Eigen::VectorXd& shift,
                                               const Eigen::VectorXd& rhs,
                                               double tolerance,
                                               int max_iterations);

/// One matrix-free pass. `fit`, `nlml`, `gradient`, `predict` and
/// `variance` count host transfers made while that phase runs. The
/// operator and the right-hand side are uploaded before them, and the
/// solution is read back after them.
struct MatrixFreePhaseReport {
    gpr::linalg::detail::TransferCounters fit;
    gpr::linalg::detail::TransferCounters nlml;
    gpr::linalg::detail::TransferCounters gradient;
    gpr::linalg::detail::TransferCounters predict;
    gpr::linalg::detail::TransferCounters variance;
    Eigen::VectorXd solution;
    double nlml_value = 0.0;
    double variance_value = 0.0;
    bool converged = false;
};

MatrixFreePhaseReport residentMatrixFreePhases(const SymmetricOperator& op,
                                               const Eigen::VectorXd& shift,
                                               const Eigen::VectorXd& rhs,
                                               double tolerance);

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_DEVICE_ALGEBRA_H_
