// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Cholesky decomposition entrypoints for the training covariance.
// decomposeCovarianceMatrixScalapack assembles the training kernel
// directly into the BLACS block-cyclic buffer consumed by pdpotrf.

#include <rgsafemath_exp.h>

#include <cstdio>

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/InverseDistanceDescriptor.h"
#include "../../auxiliary/MinImage.h"
#include "../../linalg/ExactSchur.h"
#include "../../linalg/SafeMath.h"
#include "../../prior/PotentialPriorMean.h"
#include "../GaussianProcessRegression.h"
#ifdef GPR_LINALG_KOKKOS
#include "../../linalg/KokkosMolecularPosterior.h"
#endif
#include "../PhaseTimers.h"
#include "Helpers.h"
#include "KernelGeometryIdentity.h"
#include "OptimizerState.h"
#include "ScalapackState.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/CanonicalTriangular.h"
#include "../../linalg/DistributedState.h"
#include "../../linalg/ExactSum.h"
#include "../../linalg/MpiCollectives.h"
#ifdef GPR_LINALG_SLATE
#include "../../linalg/SlateKernels.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/ScalapackLib.h"
#endif
#endif
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "../../linalg/CompensatedSum.h"
#include "../../linalg/LinalgThreads.h"
#include "../../linalg/LocalExecutor.h"
#include "../../linalg/TileParallel.h"

namespace gpr {

namespace {
using HessianAccumMatrix =
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
using HessianAccumRow = Eigen::Matrix<long double, 1, Eigen::Dynamic>;

// Express each appended energy as a difference from the first energy.
// The common prior cancels before it can round away the covariance.
// A derivative already has zero constant component.
double centeredEntry(double entry, const Eigen::VectorXd& reference,
                     Eigen::Index i, Eigen::Index j, bool energy_i,
                     bool energy_j)
{
    if (energy_i && energy_j) {
        const double terms[] = {entry, -reference(j), -reference(i),
                                reference(0)};
        return safemath::sum2(terms, 4);
    }
    if (energy_i) return entry - reference(j);
    if (energy_j) return entry - reference(i);
    return entry;
}

void fillConservativeVariance(Observation& image)
{
    const Eigen::Index n = image.R.rows();
    const Eigen::Index dof = image.R.cols();
    const double inf = std::numeric_limits<double>::infinity();
    image.E.resize(1, n);
    image.E.setConstant(inf);
    image.G.resize(n, dof);
    image.G.setConstant(inf);
}

// Projected self-quadratic diag(K*^T (K_r + eta2 I)^+ K*) of a joint query
// block whose first n_energy columns are the energy channels. The energy
// block is projected by a call of exactly the shape the energy-only gate
// (tryGateEnergyVariance) issues, and the gradient block by a second call.
// A GEMM's per-column rounding depends on the total column count (BLAS tail
// kernels and panel widths differ), and the posterior variance
// prior - projected cancels the prior down to O(1e-8) relative near the
// data, which amplifies a one-ulp difference in projected to 1e-8 relative.
// Equal operand shapes give both routes the same kernel sequence, so the
// gate and the joint energy channel agree bitwise on every BLAS.
Eigen::VectorXd rangeSelfQuadraticByChannelBlock(const StableBasisND& basis,
                                                 const Eigen::MatrixXd& Kstar,
                                                 Eigen::Index n_energy,
                                                 double total_sigma2)
{
    if (n_energy <= 0 || n_energy >= Kstar.cols())
        return basis.noisyRangeSelfQuadratic(Kstar, total_sigma2);
    const Eigen::MatrixXd energy_block = Kstar.leftCols(n_energy);
    const Eigen::MatrixXd gradient_block =
        Kstar.rightCols(Kstar.cols() - n_energy);
    const Eigen::VectorXd energy =
        basis.noisyRangeSelfQuadratic(energy_block, total_sigma2);
    const Eigen::VectorXd gradient =
        basis.noisyRangeSelfQuadratic(gradient_block, total_sigma2);
    if (energy.size() != n_energy || gradient.size() != Kstar.cols() - n_energy)
        return Eigen::VectorXd();
    Eigen::VectorXd projected(Kstar.cols());
    projected.head(n_energy) = energy;
    projected.tail(gradient.size()) = gradient;
    return projected;
}

// Same range quadratic as rangeSelfQuadraticByChannelBlock, reduced with
// ExactSum by StableBasisND::stableRangePosteriorDiagonal in the same
// channel blocks, so the joint energy channel and the energy-only gate
// contract operands of one shape. Every failure throws
// linalg::StableVarianceError.
void stableRangePosteriorDiagonal(const StableBasisND& basis,
                                  const Eigen::MatrixXd& Kstar,
                                  const Eigen::VectorXd& prior,
                                  const Eigen::VectorXd& signal,
                                  Eigen::Index n_energy, double total_sigma2,
                                  Eigen::VectorXd& variance)
{
    if (prior.size() != Kstar.cols() || signal.size() != prior.size())
        throw linalg::StableVarianceError(
            "stable range posterior variance: prior, signal and query "
            "columns disagree");
    if (n_energy <= 0 || n_energy >= Kstar.cols()) {
        variance = basis.stableRangePosteriorDiagonal(Kstar, prior, signal,
                                                      total_sigma2,
                                                      /*check_variance=*/false);
        return;
    }
    const Eigen::Index n_gradient = Kstar.cols() - n_energy;
    variance.resize(Kstar.cols());
    variance.head(n_energy) = basis.stableRangePosteriorDiagonal(
        Kstar.leftCols(n_energy), prior.head(n_energy), signal.head(n_energy),
        total_sigma2, /*check_variance=*/false);
    variance.tail(n_gradient) = basis.stableRangePosteriorDiagonal(
        Kstar.rightCols(n_gradient), prior.tail(n_gradient),
        signal.tail(n_gradient), total_sigma2, /*check_variance=*/false);
}

template <typename Emit>
bool assembleHssvdDualKernelEntries(const Eigen::MatrixXd& qtil,
                                    const std::vector<Eigen::MatrixXd>& jtil,
                                    const double magn,
                                    const double const_sigma2, Emit&& emit)
{
    const Eigen::Index ntrain = qtil.rows();
    const Eigen::Index dfeat = qtil.cols();
    const Eigen::Index dof = jtil.empty() ? 0 : jtil.front().cols();
    if (ntrain <= 0 || dfeat <= 0 || dof <= 0 ||
        static_cast<Eigen::Index>(jtil.size()) != ntrain)
        return false;
    for (const auto& J: jtil)
        if (J.rows() != dfeat || J.cols() != dof) return false;

    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const Eigen::MatrixXd& Ji = jtil[static_cast<std::size_t>(i)];
        for (Eigen::Index j = i; j < ntrain; ++j) {
            const Eigen::MatrixXd& Jj = jtil[static_cast<std::size_t>(j)];
            const Eigen::RowVectorXd r = qtil.row(i) - qtil.row(j);
            const double k = magn * rgsafemath_exp_scalar(-r.squaredNorm());
            const double kee = const_sigma2 + k;
            emit(i, j, kee);
            emit(j, i, kee);

            Eigen::VectorXd ri_dot(dof);
            Eigen::VectorXd rj_dot(dof);
            for (Eigen::Index c = 0; c < dof; ++c) {
                ri_dot(c) = r.dot(Ji.col(c));
                rj_dot(c) = r.dot(Jj.col(c));

                const Eigen::Index row_ic = ntrain + c * ntrain + i;
                const Eigen::Index row_jc = ntrain + c * ntrain + j;
                const double force_i_energy_j = -2.0 * k * ri_dot(c);
                const double energy_i_force_j = 2.0 * k * rj_dot(c);
                emit(row_ic, j, force_i_energy_j);
                emit(j, row_ic, force_i_energy_j);
                emit(i, row_jc, energy_i_force_j);
                emit(row_jc, i, energy_i_force_j);
            }

            for (Eigen::Index c = 0; c < dof; ++c) {
                const Eigen::Index row_ic = ntrain + c * ntrain + i;
                for (Eigen::Index d = 0; d < dof; ++d) {
                    const Eigen::Index row_jd = ntrain + d * ntrain + j;
                    const double force_force =
                        2.0 * k * Ji.col(c).dot(Jj.col(d)) -
                        4.0 * k * ri_dot(c) * rj_dot(d);
                    emit(row_ic, row_jd, force_force);
                    emit(row_jd, row_ic, force_force);
                }
            }
        }
    }
    return true;
}
}  // namespace

bool GaussianProcessRegression::hasTrainingCholeskyFactor(
    Eigen::Index expected_rows) const noexcept
{
    const Eigen::Index n = activeFactorOrder(expected_rows);
    if (n <= 0) return false;
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior() && resident_training_factor_ &&
        resident_training_factor_->order() == n)
        return true;
#endif
    if (L.rows() == n && L.cols() == n) return true;
#ifdef GPR_LINALG_SCALAPACK
    if (scalapack_state_->training_cholesky_is_distributed) {
        const auto& st = backend().distributed();
        if (n > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
            return false;
        return st.cached_L_owned_by(this) &&
               st.cached_n() == static_cast<int>(n);
    }
#endif
    return false;
}

void GaussianProcessRegression::releaseTrainingKokkosFactor()
{
#ifdef GPR_LINALG_KOKKOS
    resident_training_factor_.reset();
    device_posterior_.reset();
#endif
}

void GaussianProcessRegression::retainTrainingCholeskyFactor()
{
#ifdef GPR_LINALG_KOKKOS
    // Host execution memory already holds the factor in L. Copying it into
    // a KokkosFactor makes every later solve, whiten and log determinant
    // skip BackendContext's in-place Eigen kernels. One check here covers
    // every caller. Device memory keeps the copy. Either way a previous
    // device posterior is released, so a query never sees a posterior
    // whose resident factor is null.
    if (linalg::kokkosHostExecutionMemory()) {
        releaseTrainingKokkosFactor();
        return;
    }
    device_posterior_.reset();
    resident_training_factor_ = std::make_shared<linalg::KokkosFactor>(L);
#endif
}

void GaussianProcessRegression::clearTrainingCholeskyFactor()
{
    L.resize(0, 0);
    rigid_deflation_.reset();
#ifdef GPR_LINALG_KOKKOS
    resident_training_factor_.reset();
    device_posterior_.reset();
#endif
}

void GaussianProcessRegression::invalidateTrainingFactorCache()
{
    is_training_cov_matrix_evaluated = false;
    is_decomposed_succesfully = false;
    C.resize(0, 0);
    clearTrainingCholeskyFactor();
    training_inverse_diagonal_.resize(0);
    serial_reference_column_.resize(0);
    a.resize(0);
    b.resize(0);
    serial_factor_signature_.valid = false;
    // The dispatched variance cache is keyed by the fitted generation, which
    // this call does not advance. A solve stored for the factor just dropped
    // would be served after the mean has gone to NaN and the uncached
    // variance has fallen back to the prior.
    variance_solve_cache_.clear();
    serial_factor_signature_.predictive = false;
    solved_weights_signature_.predictive = false;
#ifdef GPR_LINALG_SCALAPACK
    auto& distributed_state = backend().distributed();
    if (distributed_state.cached_L_owned_by(this)) {
        distributed_state.invalidate_L();
    }
    distributed_state.invalidate_inv();
    scalapack_state_->training_cholesky_is_distributed = false;
    scalapack_state_->distributed_factor_signature.valid = false;
    scalapack_state_->parked_training_cholesky.clear();
#endif
}

Eigen::VectorXd
GaussianProcessRegression::solveTrainingCovarianceInFactorLayout(
    const Eigen::VectorXd& rhs) const
{
    if (!hasTrainingCholeskyFactor(rhs.size()))
        throw std::logic_error("training covariance factor is unavailable");
    if (rigid_deflation_.isActiveForFullOrder(rhs.size())) {
        const Eigen::VectorXd rhs_r = rigid_deflation_.projectVector(rhs);
        const Eigen::VectorXd solved_r = trainingSolver().solve(rhs_r);
        return rigid_deflation_.liftSolvedVector(rhs, solved_r);
    }
    return trainingSolver().solve(rhs);
}

bool GaussianProcessRegression::parkTrainingCholeskyFactor()
{
#ifdef GPR_LINALG_SCALAPACK
    if (!scalapack_state_->training_cholesky_is_distributed) return false;
    auto& state = backend().distributed();
    auto snapshot = state.take_cached_L(this);
    if (!snapshot.valid()) return false;
    scalapack_state_->parked_training_cholesky = std::move(snapshot);
    return true;
#else
    return false;
#endif
}

bool GaussianProcessRegression::hasMaterializedHssvdBackground() const noexcept
{
    return !atomic_environment_model_ && use_hssvd_backend_ &&
           hssvd_basis_valid_ && hssvd_basis_.rank() > 0 &&
           hssvd_basis_.numObs() == energy_and_gradient.size() &&
           hssvd_p_.size() == hssvd_basis_.rank() &&
           (!hssvd_dual_kernel_ ||
            hssvd_dual_predict_weights_.size() == hssvd_basis_.numObs());
}

bool GaussianProcessRegression::activateMaterializedPosterior()
{
    if (atomic_environment_model_) return atomicEnvironmentPosteriorBuilt();
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) return !device_targets_placeholder_;
#endif
    // The spectral background owns its factors even when an active correction
    // contributes to prediction. Background-only curvature shortcuts still
    // require hasReusableHssvdPosterior().
    if (hasMaterializedHssvdBackground() || rff_replaces_exact_) return true;
    if (!is_decomposed_succesfully || a.size() != R_matrix.rows()) {
        return false;
    }
    if (hasTrainingCholeskyFactor(R_matrix.rows())) {
        return true;
    }
#ifdef GPR_LINALG_SCALAPACK
    if (!scalapack_state_->training_cholesky_is_distributed ||
        scalapack_state_->parked_training_cholesky.order != R_matrix.rows()) {
        return false;
    }
    auto snapshot = std::move(scalapack_state_->parked_training_cholesky);
    auto& dist = backend().distributed();
    // Check before moving. A rejected snapshot still owns its buffer.
    if (!dist.can_restore_cached_L(snapshot)) {
        scalapack_state_->parked_training_cholesky = std::move(snapshot);
        return false;
    }
    if (!dist.restore_cached_L(std::move(snapshot), this)) {
        scalapack_state_->parked_training_cholesky.clear();
        return false;
    }
    scalapack_state_->parked_training_cholesky.clear();
    return true;
#else
    return false;
#endif
}

void GaussianProcessRegression::ensurePosteriorFactorForPrediction()
{
    if (atomic_environment_model_) {
        if (!atomicEnvironmentPosteriorBuilt())
            throw std::runtime_error(
                "atomic environment posterior is not fitted");
        return;
    }
    reconcilePredictiveFactorWithHyperparameters();
    if (!is_decomposed_succesfully || canUseHssvdVariance() ||
        activateMaterializedPosterior())
        return;
    if (!decomposeCovarianceMatrix(R_matrix, R_indices))
        throw std::runtime_error("cannot materialize the fitted posterior");
    refreshPosteriorWeights(energy_and_gradient);
    notePredictiveFactorSignature();
}

void GaussianProcessRegression::claimActiveTrainingCholeskyFactor()
{
#ifdef GPR_LINALG_SCALAPACK
    if (!scalapack_state_->training_cholesky_is_distributed) return;
    auto& state = backend().distributed();
    if (R_matrix.rows() >
        static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return;
    if (state.has_cached_L() &&
        state.cached_n() == static_cast<int>(R_matrix.rows()) &&
        state.cached_L_is_unowned()) {
        state.claim_cached_L(this);
    }
#endif
}

void GaussianProcessRegression::clearHssvdBasisState()
{
    hssvd_basis_valid_ = false;
    hssvd_dual_kernel_ = false;
    descriptor_predictor_ready_ = false;
    hssvd_variance_calibration_factor_ = 1.0;
    hssvd_mean_feat_.resize(0);
    hssvd_l_feat_.resize(0);
    hssvd_feature_basis_.resize(0, 0);
    hssvd_train_qtil_.resize(0, 0);
    hssvd_train_jtil_.clear();
    hssvd_dual_predict_weights_.resize(0);
    hssvd_dual_force_jacobian_weights_.resize(0, 0);
    hssvd_dual_alpha_k_prepared_ = SexpatCF::PreparedAlphaK{};
    hssvd_p_.resize(0);
    hssvd_objective_basis_valid_ = false;
    clearHssvdPendingCovariance();
    hssvd_objective_alpha_.resize(0);
    hssvd_objective_trace_basis_.resize(0, 0);
    hssvd_objective_trace_weighted_basis_.resize(0, 0);
    hssvd_objective_trace_inv_noise_ = 0.0;
    hssvd_objective_trace_direct_inverse_ = false;
    hssvd_trace_basis_ = nullptr;
    hssvd_trace_weighted_basis_ = nullptr;
    hssvd_trace_inv_noise_ = 0.0;
    hssvd_trace_direct_inverse_ = false;
}

/**
 * @brief Build the HS-SVD stable basis (#87) from the real training set.
 *
 * Maps the production SexpatCF gradient-enhanced kernel onto the StableBasisND
 * Mercer/eigen-form, proven equivalent in scripts/derive_hssvd_sexpat_equiv.py.
 *
 * The covariance input @p x is the repetitive-coordinate matrix produced by
 * AuxiliaryFunctionality::assembleMatrixOfRepetitiveCoordinates(R, x, ind) from
 * the training positions R (N_im configs x D_cart Cartesian DOF). Its layout is
 * BLOCK-major:
 *   - shape: (N_im * (D_cart + 1)) rows x (D_cart + 1) columns;
 *   - block b (rows b*N_im .. (b+1)*N_im-1) holds all N_im positions again;
 *     block 0 is the energy observations, blocks 1..D_cart the gradient
 *     components;
 *   - columns 0..D_cart-1 are the position; the LAST column (index D_cart) is
 *     the constant derivative index b, NOT a coordinate.
 * Hence the unique training configs are rows 0..N_im-1 (block 0), and a config
 * position is x.block(i, 0, 1, D_cart) -- the head, dropping the index column.
 *
 * For each config we form the inverse-distance descriptors q and Jacobian
 * dq/dx (InverseDistanceDescriptor::computeWithJacobian), map the per-pairtype
 * SexpatCF length scales to standardized unit-shape descriptors, and call the
 * affine-span stable-basis factorization with overall_scale = magnSigma2. Sets
 * hssvd_basis_valid_ on success; returns false (leaving it invalid, caller
 * falls back to Cholesky) on any shape or configuration mismatch.
 */
bool GaussianProcessRegression::buildDualDescriptors(
    const EigenMatrix& x, Eigen::VectorXd& l_feat,
    Eigen::RowVectorXd& mean_feat, Eigen::MatrixXd& Q,
    std::vector<Eigen::MatrixXd>& jac) const
{
    if (!sexpat_cov_func || sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        return false;
    const Eigen::Index D_cart = x.cols() - 1;
    if (D_cart <= 0) return false;
    const Eigen::Index repeat = D_cart + 1;
    if (x.rows() % repeat != 0) return false;
    const Eigen::Index N_im = x.rows() / repeat;
    if (N_im <= 0) return false;
    const std::vector<int> feat_pt =
        InverseDistanceDescriptor::featurePairtypes(
            sexpat_cov_func->getConfInfo(), sexpat_cov_func->farFieldRadius());
    const auto& ls = sexpat_cov_func->getLengthScaleRef();  // 1 x n_pt
    const Eigen::Index dfeat = static_cast<Eigen::Index>(feat_pt.size());
    if (dfeat <= 0) return false;
    l_feat.resize(dfeat);
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        const int pt = feat_pt[static_cast<std::size_t>(k)];
        if (pt < 0 || pt >= ls.size()) return false;
        const double l = *(ls.data() + pt);
        if (!(l > 0.0)) return false;
        l_feat(k) = l;
    }

    // Descriptors q and Jacobian dq/dx per config. Block 0 (rows 0..N_im-1)
    // holds the positions; the position is the first D_cart columns (the last
    // column is the derivative index, dropped via .head(D_cart)).
    Q.resize(N_im, dfeat);
    jac.assign(static_cast<std::size_t>(N_im), Eigen::MatrixXd());
    for (Eigen::Index i = 0; i < N_im; ++i) {
        Coord xr = x.block(i, 0, 1, D_cart);  // (1 x D_cart) position
        Eigen::VectorXd q;
        EigenMatrix J;
        InverseDistanceDescriptor::computeWithJacobian(
            xr, sexpat_cov_func->getConfInfo(), q, J,
            sexpat_cov_func->farFieldRadius());
        if (q.size() != dfeat || J.rows() != dfeat || J.cols() != D_cart ||
            !q.allFinite() || !J.allFinite())
            return false;
        Q.row(i) = q.transpose();
        jac[static_cast<std::size_t>(i)] = J;
    }

    // Input standardization for the Mercer expansion. The production SexpatCF
    // kernel (SexpatCF.cpp: dist_sq = sum_p two_inv_l2_p (dq_p)^2 with
    // two_inv_l2 = 2/l_p^2, then k = magn exp(-0.5 dist_sq)) is
    //   K = magn * prod_k exp(-(1/l_k^2) (q_k - q'_k)^2)
    //     = magn * prod_k exp(-eps_k^2 (q_k - q'_k)^2),  eps_k = 1/l_k.
    // (NOT 1/(sqrt(2) l_k): the 2/l^2 convention cancels the 0.5, so the shape
    // is 1/l, verified against the assembled C in StableBasisNDTest.) That
    // value is identical on standardized q~_k = (q_k - mean_k)/l_k with the
    // UNIT shape eps~ = 1 (the q-q' difference is mean-shift invariant and the
    // l_k scaling cancels eps_k). The Fasshauer-McCourt Hermite-Mercer basis is
    // centred at the origin with an O(1) Gaussian weight, so feeding raw offset
    // inverse-distance descriptors with a large eps under-resolves the kernel;
    // standardizing returns the data to the convergent regime WITHOUT changing
    // the represented kernel. The gradient feature uses the chain rule
    // dq~/dx = (1/l_k) dq/dx, so the Jacobian rows scale by 1/l_k.
    mean_feat = Q.colwise().mean();
    for (Eigen::Index i = 0; i < N_im; ++i) {
        Q.row(i) = (Q.row(i) - mean_feat).array() / l_feat.transpose().array();
        Eigen::MatrixXd& J = jac[static_cast<std::size_t>(i)];
        for (Eigen::Index k = 0; k < dfeat; ++k)
            J.row(k) /= l_feat(k);
    }
    return true;
}
bool GaussianProcessRegression::factorizeStableBasisFromTraining(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    hssvd_dual_predict_weights_.resize(0);
    hssvd_p_.resize(0);
    auto fail = [&]() {
        clearHssvdBasisState();
        return false;
    };
    if (sexpat_cov_func == nullptr) return fail();
    // x has D_cart+1 columns (position + derivative-index column); the last
    // column is the index, so the Cartesian DOF per config is one fewer.
    const Eigen::Index D_cart = x.cols() - 1;
    if (D_cart <= 0) return fail();
    const detail::ObservationChannelLayout channels(x_ind);
    const bool descriptor_layout = channels.completeCartesian(D_cart) &&
                                   channels.repeatsCoordinates(x, D_cart);
    const Eigen::Index N_im = channels.rowsPerChannel();
    if (!channels.valid() || x.rows() <= 0 || x_ind.size() != x.rows())
        return fail();

    // Per-feature length scale l_k = the pairtype length scale (= per-pairtype
    // descriptor std; setHyperparameters sets the SexpatCF length scale to the
    // training descriptor std -- the standard input normalization).
    Eigen::VectorXd l_feat;
    Eigen::RowVectorXd mean_feat;
    Eigen::MatrixXd Q;
    std::vector<Eigen::MatrixXd> jac;
    if (descriptor_layout) {
        ScopedPhaseTimer descriptor_timer(PhaseTimers::descriptor_seconds);
        if (!buildDualDescriptors(x, l_feat, mean_feat, Q, jac)) return fail();
    }
    const Eigen::Index dfeat = l_feat.size();
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: descriptors built configs=" << N_im
                << " cart_dim=" << D_cart << " features=" << dfeat << ".\n";
    }
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: descriptors standardized.\n";
    }

    const double magn = sexpat_cov_func->getMagnSigma2();
    constexpr double hssvd_kernel_target_rel_tol = 1.0e-6;
    const double total_sigma2 = totalPosteriorNoiseVariance();
    const double posterior_shrinkage_tol = hssvd_kernel_target_rel_tol;
    const double hssvd_sv_abs_tol =
        (total_sigma2 > 0.0 && posterior_shrinkage_tol > 0.0 &&
         posterior_shrinkage_tol < 1.0)
            ? std::sqrt(total_sigma2 * posterior_shrinkage_tol /
                        (1.0 - posterior_shrinkage_tol))
            : 0.0;

    if (use_rigid_null_deflation_) {
        detail::validateRigidNullDeflationConfiguration(true,
                                                        principled_nugget_);
    }
    const bool can_attempt_hssvd_deflation =
        use_rigid_null_deflation_ && supportsRigidNullDeflation() &&
        !principled_nugget_ && !sexpat_cov_func->usesManifoldChart() &&
        !sexpat_cov_func->usesGeodesicHeatKernel();
    EigenMatrix kernel;
    // Every rank that reaches a factorization collective has to take the
    // same branch. A local finite/shape check must not gate the next one.
    auto all_ranks_accept = [&](bool local_ok) {
#ifdef GPR_LINALG_SCALAPACK
        if (backend().distributed().nprocs() > 1) {
            return !linalg::any_rank(!local_ok, backend().mpi());
        }
#endif
        return local_ok;
    };
#ifdef GPR_LINALG_SCALAPACK
    bool assembled_distributed = false;
    auto& st = backend().distributed();
    const auto hssvd_channels = channels.channelCount();
    const int hssvd_channel_count = static_cast<int>(hssvd_channels);
    if (hssvd_channel_count <= 0 || static_cast<decltype(hssvd_channels)>(
                                        hssvd_channel_count) != hssvd_channels)
        return fail();
    st.initialize(hssvd_channel_count);
    if (st.nprocs() > 1) {
        // The HS-SVD rank cut is trajectory-sensitive, so production uses the
        // same covariance contract as the dense path while distributing the
        // block work through evaluateTrainingCovarianceMatrix.
        evaluateTrainingCovarianceMatrix(
            x, x_ind, kernel,
            /*serial_per_rank=*/false,
            /*include_constant=*/true,
            /*include_noise=*/!can_attempt_hssvd_deflation);
        assembled_distributed =
            all_ranks_accept(kernel.rows() == kernel.cols() &&
                             kernel.rows() == x.rows() && kernel.allFinite());
        if (assembled_distributed)
            ++distributed_hssvd_dual_kernel_assemblies_for_testing_;
    }
    if (!assembled_distributed) {
        evaluateTrainingCovarianceMatrix(
            x, x_ind, kernel,
            /*serial_per_rank=*/false,
            /*include_constant=*/true,
            /*include_noise=*/!can_attempt_hssvd_deflation);
    }
#else
    evaluateTrainingCovarianceMatrix(
        x, x_ind, kernel,
        /*serial_per_rank=*/false,
        /*include_constant=*/true,
        /*include_noise=*/!can_attempt_hssvd_deflation);
#endif
    if (!all_ranks_accept(kernel.rows() > 0 && kernel.rows() == kernel.cols() &&
                          kernel.allFinite()))
        return fail();
    clearHssvdBasisState();
    rigid_deflation_.reset();
    Eigen::Index full_rows_for_lift = 0;
    EigenMatrix kernel_deflated;
    const EigenMatrix* kernel_to_factor = &kernel;
    bool rigid_deflated_hssvd = false;
    bool covariance_ok = true;
    if (!can_attempt_hssvd_deflation) {
        const Eigen::VectorXd noise_diag =
            lik_gaussian != nullptr ? lik_gaussian->evaluateTrainingVariance(x)
                                    : Eigen::VectorXd::Zero(x.rows());
        const bool sigma_ok =
            lik_gaussian == nullptr || std::isfinite(lik_gaussian->getSigma2());
        covariance_ok =
            sigma_ok && noise_diag.size() == x.rows() && noise_diag.allFinite();
        if (covariance_ok && std::isfinite(jitter_sigma2)) {
            if (lik_gaussian != nullptr && kernel.rows() == kernel.cols())
                kernel.diagonal().array() -= lik_gaussian->getSigma2();
            Eigen::VectorXd unused_constant;
            (void)tryDeflateFactorSignalCovariance(
                x, x_ind, noise_diag, jitter_sigma2, kernel, Eigen::VectorXd(),
                unused_constant, /*factor_order=*/false);
        }
    } else {
        const Eigen::VectorXd noise_diag =
            lik_gaussian != nullptr ? lik_gaussian->evaluateTrainingVariance(x)
                                    : Eigen::VectorXd::Zero(x.rows());
        const double base_sigma2 =
            lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
        const bool sigma_ok = std::isfinite(base_sigma2) &&
                              noise_diag.size() == x.rows() &&
                              noise_diag.allFinite();
        covariance_ok = sigma_ok;
        const Eigen::VectorXd extra_var = noise_diag.array() - base_sigma2;
        // NaN compares false, so a non-finite extra variance used to miss
        // this branch and enter deflation. Require a finite vector first.
        const bool has_extra_noise = covariance_ok && extra_var.allFinite() &&
                                     extra_var.cwiseAbs().maxCoeff() > 0.0;
        if (has_extra_noise) {
            kernel.diagonal() += extra_var;
        } else if (covariance_ok && std::isfinite(jitter_sigma2)) {
            Eigen::VectorXd unused_constant;
            kernel_deflated = kernel;
            if (tryDeflateFactorSignalCovariance(
                    x, x_ind, noise_diag, jitter_sigma2, kernel_deflated,
                    Eigen::VectorXd(), unused_constant,
                    /*factor_order=*/false)) {
                full_rows_for_lift = kernel.rows();
                kernel_to_factor = &kernel_deflated;
                rigid_deflated_hssvd = true;
            }
        }
    }
    const bool factor_matrix_ok =
        kernel_to_factor->rows() > 0 &&
        kernel_to_factor->rows() == kernel_to_factor->cols() &&
        kernel_to_factor->allFinite();
    if (!all_ranks_accept(covariance_ok && std::isfinite(jitter_sigma2) &&
                          std::isfinite(total_sigma2) && factor_matrix_ok)) {
        rigid_deflation_.reset();
        return fail();
    }
    // Relative singular-value cutoff for the stable-basis truncation. The
    // legacy 1e-13 sat at the float64 noise floor: the marginal retained mode
    // was within BLAS-blocking precision (~1e-13) of the keep/drop threshold,
    // so the number of retained modes -- and hence the basis -- changed with
    // the BLAS thread count (the kernel gemm rounds differently when blocked),
    // tipping the saddle search into a different basin (system 16: barrier 0.99
    // at BLAS<=2 vs 0.166 at BLAS=4). sqrt(eps) places the cutoff far above
    // that noise floor so the rank decision is reduction-order invariant, and
    // it bounds the retained basis condition number at 1/sqrt(eps) = kappa_max
    // (the same principled machine-epsilon bound as the Marchildon-Zingg
    // nugget); modes below it are genuine sub-precision noise that 1/S would
    // otherwise amplify.
    const double hssvd_sv_rtol =
        std::sqrt(std::numeric_limits<double>::epsilon());
    hssvd_basis_.setChopNoiseVariance(total_sigma2);
    const char* hssvd_dual_driver = "eigen";
    bool hssvd_dual_factorized = false;
    if (hssvd_dual_randomized_sketch_ > 0) {
        ++hssvd_full_factorizations_for_testing_;
        hssvd_basis_.factorizeKernelRandomized(
            *kernel_to_factor, hssvd_dual_randomized_sketch_,
            /*n_power_iter=*/2,
            /*sv_rtol=*/hssvd_sv_rtol, hssvd_sv_abs_tol, hssvd_dual_chop_tol_);
        hssvd_dual_driver = "randomized";
        hssvd_dual_factorized = true;
    }
#ifdef GPR_LINALG_SCALAPACK
    else if (hssvd_basis_.factorizeKernelDistributed(
                 *kernel_to_factor, /*sv_rtol=*/hssvd_sv_rtol, hssvd_sv_abs_tol,
                 hssvd_dual_chop_tol_)) {
        ++hssvd_full_factorizations_for_testing_;
        ++distributed_hssvd_dual_kernel_factorizations_for_testing_;
        hssvd_dual_driver = hssvd_basis_.lastKernelFactorizeDriver();
        hssvd_dual_factorized = true;
    }
#endif
    else if (hssvd_dual_lapack_rrr_ &&
             hssvd_basis_.factorizeKernelLapackRrr(
                 *kernel_to_factor, /*sv_rtol=*/hssvd_sv_rtol, hssvd_sv_abs_tol,
                 hssvd_dual_chop_tol_)) {
        ++hssvd_full_factorizations_for_testing_;
        hssvd_dual_driver = hssvd_basis_.usedLapackRrrValueRange()
                                ? "lapack_rrr_range"
                                : "lapack_rrr";
        hssvd_dual_factorized = true;
    } else {
        ++hssvd_full_factorizations_for_testing_;
        hssvd_basis_.factorizeKernel(*kernel_to_factor,
                                     /*sv_rtol=*/hssvd_sv_rtol,
                                     hssvd_sv_abs_tol, hssvd_dual_chop_tol_);
        hssvd_dual_factorized = true;
    }
    if (rigid_deflated_hssvd) {
        if (hssvd_dual_factorized && hssvd_basis_.rank() > 0) {
            Eigen::MatrixXd lifted_psi = rigid_deflation_.liftRowsZeroRigid(
                hssvd_basis_.leftSingularVectors());
            hssvd_basis_.liftFromDeflatedSubspace(
                full_rows_for_lift, std::move(lifted_psi), rigid_deflation_,
                2.0 * rigid_deflation_diag_.kernel_null_norm);
        }
        // The HS-SVD basis is now in full N-row observation space; clear the
        // active dense-factor projector while retaining rigid_deflation_diag_.
        rigid_deflation_.reset();
    }
    const bool dual_basis_ok = hssvd_dual_factorized &&
                               hssvd_basis_.rank() > 0 &&
                               hssvd_basis_.leftSingularVectors().allFinite();
    if (all_ranks_accept(dual_basis_ok)) {
        hssvd_mean_feat_ = mean_feat;
        hssvd_l_feat_ = l_feat;
        hssvd_train_qtil_ = Q;
        hssvd_train_jtil_ = jac;
        hssvd_dual_kernel_ = true;
        hssvd_basis_valid_ = true;
        if (report_level >= 2) {
            // factorizeKernel clears the Mercer multi-index, so numBasis()
            // is 0 here and would be read as the retained rank. This path
            // has no Mercer basis; rank is the eigenbasis size.
            log_man << "HS-SVD stable basis: dual kernel factorize done rank="
                    << hssvd_basis_.rank() << " basis=none"
                    << " cond=" << hssvd_basis_.conditionNumber()
                    << " sv_abs_tol=" << hssvd_sv_abs_tol
                    << " sv_chop_tol=" << hssvd_dual_chop_tol_
                    << " dual_sketch=" << hssvd_dual_randomized_sketch_
                    << " dual_driver=" << hssvd_dual_driver << ".\n";
        }
        return true;
    }

    if (!all_ranks_accept(descriptor_layout)) {
        rigid_deflation_.reset();
        return fail();
    }
    const Eigen::MatrixXd feature_basis = StableBasisND::affineSpanBasis(Q);
    if (!all_ranks_accept(feature_basis.cols() > 0)) {
        if (feature_basis.cols() <= 0 && report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped because the standardized "
                       "descriptor affine span has zero numerical rank.\n";
        }
        rigid_deflation_.reset();
        return fail();
    }
    Eigen::MatrixXd U;
    Eigen::MatrixXd train_residuals;
    StableBasisND::projectToAffineSpan(Q, feature_basis, U, train_residuals);
    std::vector<Eigen::MatrixXd> jac_tangent(static_cast<std::size_t>(N_im));
    std::vector<Eigen::MatrixXd> jac_normal(static_cast<std::size_t>(N_im));
    for (Eigen::Index i = 0; i < N_im; ++i) {
        const Eigen::MatrixXd& J = jac[static_cast<std::size_t>(i)];
        jac_tangent[static_cast<std::size_t>(i)] =
            feature_basis.transpose() * J;
        jac_normal[static_cast<std::size_t>(i)] =
            J - feature_basis * jac_tangent[static_cast<std::size_t>(i)];
    }
    const Eigen::VectorXd eps =
        Eigen::VectorXd::Constant(feature_basis.cols(), 1.0);
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: affine span rank="
                << feature_basis.cols()
                << " residual_norm=" << train_residuals.norm() << ".\n";
    }

    // alpha (Gaussian-weight scale) and max_degree are O(1) Mercer-expansion
    // knobs (validated in StableBasisNDTest); graded truncation above the obs
    // count. overall_scale = magnSigma2. component_major matches the GP's
    // [E ; G column-major] target / a_unpermuted layout.
    // Adaptive Chebyshev chopping (doi:10.1145/2998442) selects the Mercer
    // total degree from E_D = prod_k sqrt(lambda_0k) *
    // (max_k sqrt(r_k))^D. The tensor set has C(r + D, D) graded modes; with
    // normal-derivative blocks the design has nobs * (dfeat + 1) rows, so
    // unrepresentable expansions are rejected before multi-index enumeration.
    constexpr int hssvd_degree_cap = 80;
    if (!all_ranks_accept(feature_basis.cols() <=
                          std::numeric_limits<int>::max())) {
        if (feature_basis.cols() > std::numeric_limits<int>::max() &&
            report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped affine_rank="
                    << feature_basis.cols()
                    << " because the span rank exceeds the matrix "
                       "index limit.\n";
        }
        rigid_deflation_.reset();
        return fail();
    }
    const int affine_rank_int = static_cast<int>(feature_basis.cols());
    const int requested_hssvd_max_degree = StableBasisND::autoMaxDegree(
        eps, /*alpha=*/1.0, affine_rank_int, hssvd_kernel_target_rel_tol,
        hssvd_degree_cap);
    const Eigen::Index nobs_hssvd = x.rows();
    const Eigen::Index matrix_entry_limit =
        nobs_hssvd > 0 ? std::numeric_limits<int>::max() / nobs_hssvd
                       : std::numeric_limits<int>::max();
    const Eigen::Index augmented_blocks = dfeat + 1;
    const Eigen::Index mode_entry_limit =
        augmented_blocks > 0 ? matrix_entry_limit / augmented_blocks : 0;
    const Eigen::Index mode_limit =
        std::max<Eigen::Index>(1, std::min(mode_entry_limit, nobs_hssvd));
    const int hssvd_max_degree = StableBasisND::capMaxDegreeByModeCount(
        affine_rank_int, requested_hssvd_max_degree, mode_limit);
    if (!all_ranks_accept(hssvd_max_degree > 0)) {
        if (hssvd_max_degree <= 0 && report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped features=" << dfeat
                    << " affine_rank=" << feature_basis.cols()
                    << " because the augmented affine design has no "
                       "representable Mercer modes under the column budget.\n";
        }
        rigid_deflation_.reset();
        return fail();
    }
    const bool mercer_modes_fit = !StableBasisND::gradedModeCountExceedsLimit(
        affine_rank_int, hssvd_max_degree, mode_entry_limit);
    if (!all_ranks_accept(mercer_modes_fit)) {
        if (!mercer_modes_fit && report_level >= 2) {
            log_man << "HS-SVD stable basis: skipped features=" << dfeat
                    << " affine_rank=" << feature_basis.cols()
                    << " max_degree=" << hssvd_max_degree
                    << " because the augmented affine design exceeds the "
                       "matrix index limit.\n";
        }
        rigid_deflation_.reset();
        return fail();
    }

    const int hssvd_initial_sketch =
        (nobs_hssvd > 1)
            ? static_cast<int>(std::min<Eigen::Index>(
                  (nobs_hssvd + 1) / 2, std::numeric_limits<int>::max()))
            : 0;

    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: factorize start magnSigma2=" << magn
                << " max_degree=" << hssvd_max_degree
                << " requested_degree=" << requested_hssvd_max_degree
                << " mode_limit=" << mode_limit
                << " sv_abs_tol=" << hssvd_sv_abs_tol
                << " sketch=" << hssvd_initial_sketch << ".\n";
    }
    ++hssvd_full_factorizations_for_testing_;
    hssvd_basis_.factorizeGPCartesianAffine(
        U, eps, /*alpha=*/1.0, magn, hssvd_max_degree, jac_tangent, jac_normal,
        /*component_major=*/true, /*sv_rtol=*/hssvd_sv_rtol,
        /*sketch_size=*/hssvd_initial_sketch, /*n_power_iter=*/2,
        /*mode_prune_rtol=*/1e-13, hssvd_sv_abs_tol);
    if (report_level >= 2) {
        log_man << "HS-SVD stable basis: factorize done rank="
                << hssvd_basis_.rank() << " basis=" << hssvd_basis_.numBasis()
                << ".\n";
    }
    // A signal below the dual-kernel cutoff leaves an empty weight vector.
    // The descriptor basis is still the factorization: numObs and A_train
    // stay, and the posterior is not marked current until weights exist.
    const bool mercer_basis_ok =
        hssvd_basis_.leftSingularVectors().allFinite() &&
        ((hssvd_basis_.rank() > 0) ||
         (hssvd_basis_.numObs() > 0 && hssvd_basis_.hasCrossCovariance()));
    if (!all_ranks_accept(mercer_basis_ok)) {
        rigid_deflation_.reset();
        return fail();
    }
    // Store the descriptor standardization for the cancellation-free predict.
    hssvd_mean_feat_ = mean_feat;
    hssvd_l_feat_ = l_feat;
    hssvd_feature_basis_ = feature_basis;
    hssvd_basis_valid_ = true;
    return true;
}

bool GaussianProcessRegression::assembleHssvdDualTrainingKernel(
    const Eigen::MatrixXd& qtil, const std::vector<Eigen::MatrixXd>& jtil,
    EigenMatrix& kernel) const
{
    kernel.resize(0, 0);
    if (sexpat_cov_func == nullptr || qtil.rows() <= 0 || qtil.cols() <= 0 ||
        static_cast<Eigen::Index>(jtil.size()) != qtil.rows())
        return false;

    const Eigen::Index ntrain = qtil.rows();
    const Eigen::Index dfeat = qtil.cols();
    const Eigen::Index dof = jtil.empty() ? 0 : jtil.front().cols();
    if (dof <= 0) return false;
    for (const auto& J: jtil)
        if (J.rows() != dfeat || J.cols() != dof) return false;

    if (dof >= std::numeric_limits<Eigen::Index>::max() ||
        ntrain > std::numeric_limits<Eigen::Index>::max() / (dof + 1))
        return false;
    const Eigen::Index repeat = dof + 1;
    const Eigen::Index nobs = ntrain * repeat;
    kernel = EigenMatrix::Zero(nobs, nobs);

    auto emit = [&](const Eigen::Index row, const Eigen::Index col,
                    const double value) { kernel(row, col) = value; };
    const bool ok = assembleHssvdDualKernelEntries(
        qtil, jtil, sexpat_cov_func->getMagnSigma2(),
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0, emit);
    return ok && kernel.allFinite();
}

#ifdef GPR_LINALG_SCALAPACK
bool GaussianProcessRegression::assembleHssvdDualTrainingKernelDistributed(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    std::vector<double>& kernel_dist, int desc[9], int& nobs)
{
    kernel_dist.clear();
    std::fill(desc, desc + 9, 0);
    nobs = 0;
    if (sexpat_cov_func == nullptr || x.rows() <= 0 || x.cols() <= 0 ||
        x_ind.size() != x.rows())
        return false;
    if (x.rows() > std::numeric_limits<int>::max()) return false;
    nobs = static_cast<int>(x.rows());
    if (nobs <= 0) return false;

    auto& st = backend().distributed();
    const auto channel_count = detail::storedObservationChannelCount(x_ind);
    const int tile_size = static_cast<int>(channel_count);
    if (tile_size <= 0 ||
        static_cast<decltype(channel_count)>(tile_size) != channel_count)
        return false;
    if (nobs % tile_size != 0) return false;
    st.initialize(tile_size);
    prepareTrainingPermutation(x_ind);

    // make_desc and the closing agreement run on every rank that initialized.
    // A rank that cannot permute or cannot size its buffer skips the fill
    // and still enters that one collective.
    st.make_desc(nobs, nobs, desc);
    const int leading = desc[8];
    const int local_cols = st.local_cols(nobs);
    const bool counts_ok =
        leading >= 0 && local_cols >= 0 &&
        (local_cols == 0 ||
         (leading > 0 && static_cast<std::size_t>(leading) <=
                             std::numeric_limits<std::size_t>::max() /
                                 static_cast<std::size_t>(local_cols)));
    if (counts_ok) {
        kernel_dist.assign(static_cast<std::size_t>(leading) *
                               static_cast<std::size_t>(local_cols),
                           0.0);
    }
    bool layout_ok = hasTrainingPermutation() && counts_ok;
    if (layout_ok) {
        const EigenMatrix x_tiled = permuteTrainingRows(x);
        const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
        const Eigen::VectorXd tile_ind = x_ind_tiled.head(tile_size);
        Eigen::VectorXd tile_uDdim;
        extractUniqueIndices(tile_ind, tile_uDdim);

        auto owns_any_entry = [&](const int row_start, const Index_t row_count,
                                  const int col_start,
                                  const Index_t col_count) {
            for (Index_t local_j = 0; local_j < col_count; ++local_j) {
                const int global_j = col_start + static_cast<int>(local_j);
                for (Index_t local_i = 0; local_i < row_count; ++local_i) {
                    const int global_i = row_start + static_cast<int>(local_i);
                    if (st.owns_global_entry(global_i, global_j)) return true;
                }
            }
            return false;
        };

        const Index_t n_tiles = static_cast<Index_t>(nobs / tile_size);
        EigenMatrix tile_cov;
        EigenMatrix tile_temp;
        pairlocal::TiledLayoutSource tiles;
        if (use_pair_local_tiles_ && !sexpat_cov_func->usesManifoldChart() &&
            !sexpat_cov_func->usesGeodesicHeatKernel())
            (void)tiles.prepare(sexpat_cov_func->getConfInfo(),
                                sexpat_cov_func->combineParameters(), x_tiled,
                                tile_size, tile_ind);
        for (Index_t obs_i = 0; obs_i < n_tiles; ++obs_i) {
            const long long row_begin = static_cast<long long>(obs_i) *
                                        static_cast<long long>(tile_size);
            if (row_begin < 0 ||
                row_begin > static_cast<long long>(nobs - tile_size)) {
                layout_ok = false;
                continue;
            }
            const int row_start = static_cast<int>(row_begin);
            const EigenMatrix x_tile_i =
                x_tiled.middleRows(row_start, tile_size);
            for (Index_t obs_j = 0; obs_j < n_tiles; ++obs_j) {
                const long long col_begin = static_cast<long long>(obs_j) *
                                            static_cast<long long>(tile_size);
                if (col_begin < 0 ||
                    col_begin > static_cast<long long>(nobs - tile_size)) {
                    layout_ok = false;
                    continue;
                }
                const int col_start = static_cast<int>(col_begin);
                if (st.block_size() == tile_size
                        ? !st.owns_global_entry(row_start, col_start)
                        : !owns_any_entry(row_start, tile_size, col_start,
                                          tile_size))
                    continue;

                const EigenMatrix x_tile_j =
                    x_tiled.middleRows(col_start, tile_size);
                tile_cov.resize(tile_size, tile_size);
                tile_cov.setZero();

                if (tiles.ready()) {
                    tiles.tile(obs_i, obs_j, tile_temp);
                } else {
                    applyCrossCovarianceFunction(
                        x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                        tile_uDdim, *sexpat_cov_func, tile_temp, false);
                }
                tile_cov.noalias() += tile_temp;
                if (const_cov_fun != nullptr) {
                    applyCrossCovarianceFunction(
                        x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                        tile_uDdim, *const_cov_fun, tile_temp, false);
                    tile_cov.noalias() += tile_temp;
                }

                if (st.block_size() == tile_size) {
                    // A tile is one block of the block-cyclic layout: one
                    // owner, contiguous local rows and columns.
                    const int dist_i = st.local_index_for_global(
                        row_start, st.block_size(), st.myrow(), st.nprow());
                    const int dist_j = st.local_index_for_global(
                        col_start, st.block_size(), st.mycol(), st.npcol());
                    const bool block_fits =
                        dist_i >= 0 && dist_j >= 0 && leading > 0 &&
                        tile_size <= leading && dist_i <= leading - tile_size &&
                        static_cast<long long>(dist_j) +
                                static_cast<long long>(tile_size) <=
                            static_cast<long long>(
                                kernel_dist.size() /
                                static_cast<std::size_t>(leading));
                    if (!block_fits) {
                        layout_ok = false;
                        continue;
                    }
                    Eigen::Map<EigenMatrix, 0, Eigen::OuterStride<>> target(
                        kernel_dist.data() + static_cast<std::size_t>(dist_i) +
                            static_cast<std::size_t>(dist_j) *
                                static_cast<std::size_t>(leading),
                        tile_size, tile_size, Eigen::OuterStride<>(leading));
                    target = tile_cov;
                    continue;
                }
                for (int local_j = 0; local_j < tile_size; ++local_j) {
                    const int global_j = col_start + local_j;
                    for (int local_i = 0; local_i < tile_size; ++local_i) {
                        const int global_i = row_start + local_i;
                        if (!st.owns_global_entry(global_i, global_j)) continue;
                        const int dist_i = st.local_index_for_global(
                            global_i, st.block_size(), st.myrow(), st.nprow());
                        const int dist_j = st.local_index_for_global(
                            global_j, st.block_size(), st.mycol(), st.npcol());
                        const bool elem_fits =
                            dist_i >= 0 && dist_j >= 0 && leading > 0 &&
                            static_cast<std::size_t>(dist_i) <
                                static_cast<std::size_t>(leading) &&
                            static_cast<std::size_t>(dist_j) <
                                kernel_dist.size() /
                                    static_cast<std::size_t>(leading);
                        if (!elem_fits) {
                            layout_ok = false;
                            continue;
                        }
                        kernel_dist[static_cast<std::size_t>(dist_i) +
                                    static_cast<std::size_t>(dist_j) *
                                        static_cast<std::size_t>(leading)] =
                            tile_cov(local_i, local_j);
                    }
                }
            }
        }
    }
    const bool finite =
        std::all_of(kernel_dist.begin(), kernel_dist.end(),
                    [](double value) { return std::isfinite(value); });
    // A process with no matrix entries still participates in the solve.
    // All ranks must agree on validity before entering its collectives.
    const bool invalid =
        !layout_ok || !finite || desc[2] != nobs || desc[3] != nobs;
    if (linalg::any_rank(invalid, backend().mpi())) return false;
    ++distributed_hssvd_dual_kernel_assemblies_for_testing_;
    return true;
}
#endif

bool GaussianProcessRegression::refreshFullDataPosteriorHssvd()
{
    if (!use_hssvd_backend_ || R_matrix.rows() <= 0 ||
        R_indices.rows() != R_matrix.rows() ||
        energy_and_gradient.size() != R_matrix.rows())
        return false;

    // The full-data posterior refresh is a clean boundary after the SCG
    // objective. Drop any Cholesky-trace objective state the objective left so
    // the prediction / Laplace paths rebuild their own factors instead of
    // reusing a stale SCG factor.
    hssvd_objective_trace_via_cholesky_ = false;

    prepareTrainingPermutation(R_indices);
    if (!factorizeStableBasisFromTraining(R_matrix, R_indices)) return false;
    if (!hssvd_dual_kernel_) return false;
    maybeDiagnoseHssvd();

#ifdef GPR_LINALG_SCALAPACK
    auto& st = backend().distributed();
    st.invalidate_L();
    st.invalidate_inv();
#endif
    C.resize(0, 0);
    clearTrainingCholeskyFactor();
    b.resize(0);
    // clearTrainingCholeskyFactor drops L only. The variance cache is keyed
    // by the factor this refresh just destroyed; serving it would publish a
    // solve from the discarded Cholesky.
    variance_solve_cache_.clear();
    serial_factor_signature_.valid = false;
    serial_factor_signature_.predictive = false;
    solved_weights_signature_.predictive = false;
#ifdef GPR_LINALG_SCALAPACK
    scalapack_state_->training_cholesky_is_distributed = false;
    scalapack_state_->distributed_factor_signature.valid = false;
    scalapack_state_->parked_training_cholesky.clear();
#endif
    is_training_cov_matrix_evaluated = false;

    refreshPosteriorWeights(energy_and_gradient);
    return hssvd_basis_valid_ && hssvd_basis_.rank() > 0 &&
           hssvd_p_.size() == hssvd_basis_.rank() && hssvd_p_.allFinite() &&
           hssvd_dual_predict_weights_.allFinite();
}

bool GaussianProcessRegression::hssvdEnergyDesign(const FieldMatrixd& query,
                                                  Eigen::VectorXd& design,
                                                  Eigen::VectorXd& coeff) const
{
    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || query.rows() != 1)
        return false;
    if (hssvd_dual_kernel_) {
        if (hssvd_dual_predict_weights_.size() == 0 || R_matrix.rows() == 0)
            return false;
        aux::AuxiliaryFunctionality aux;
        EigenMatrix query_rows;
        Eigen::VectorXd query_ind;
        aux.assembleMatrixOfRepetitiveCoordinates(query, query_rows, query_ind);
        EigenMatrix cross;
        const_cast<GaussianProcessRegression*>(this)->evaluateCovarianceMatrix(
            R_matrix, query_rows, R_indices, query_ind, cross,
            /*serial_per_rank=*/true);
        if (cross.rows() != hssvd_dual_predict_weights_.size() ||
            cross.cols() < 1)
            return false;
        design = cross.col(0);
        coeff = hssvd_dual_predict_weights_;
        return true;
    }
    if (hssvd_p_.size() == 0 || hssvd_l_feat_.size() == 0) return false;
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    Coord xr = query.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    InverseDistanceDescriptor::computeWithJacobian(
        xr, sexpat_cov_func->getConfInfo(), q, J);
    Eigen::MatrixXd Qtil(1, dfeat);
    for (Eigen::Index k = 0; k < dfeat; ++k)
        Qtil(0, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
    Eigen::MatrixXd Uq;
    Eigen::MatrixXd Rq;
    StableBasisND::projectToAffineSpan(Qtil, hssvd_feature_basis_, Uq, Rq);
    design = hssvd_basis_.energyAffineDesignRow(Uq, Rq);
    coeff = hssvd_p_;
    return design.size() == coeff.size() && design.size() > 0;
}

void GaussianProcessRegression::predictPotentialHssvd(Observation& image1)
{
    if (hssvd_dual_kernel_) {
        predictPotentialHssvdDual(image1);
        return;
    }

    // Cancellation-free HS-SVD prediction: energy mu_E(x*) = A_E(x*) c and the
    // Cartesian force d mu_E/dx via the chain rule, with c folded into the
    // reduced coeff hssvd_p_ (predictEnergy/predictGradient consume p, never
    // forming the large alpha). The query descriptor is standardized the SAME
    // way the basis was built (q~ = (q-mean)/l), and the descriptor Jacobian is
    // scaled by 1/l so dmu_E/dx = sum_j (dmu_E/dq~_j) (J(x*)_{j,:}/l_j).
    const auto fillUnavailableMean = [](Observation& obs) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        obs.E = FieldMatrixd::Constant(1, obs.R.rows(), nan);
        obs.G = Coord::Constant(obs.R.rows(), obs.R.cols(), nan);
    };
    const Eigen::Index N_im = image1.R.rows();
    const Eigen::Index D = image1.R.cols();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    if (dfeat <= 0 || dfeat > std::numeric_limits<int>::max() ||
        D > std::numeric_limits<int>::max() ||
        hssvd_mean_feat_.size() < dfeat || !hssvd_l_feat_.allFinite() ||
        !hssvd_mean_feat_.head(dfeat).allFinite() ||
        !(hssvd_l_feat_.array() > 0.0).all()) {
        fillUnavailableMean(image1);
        return;
    }
    image1.E.resize(1, N_im);
    image1.G.resize(N_im, D);

    Eigen::MatrixXd Qtil(N_im, dfeat);
    std::vector<Eigen::MatrixXd> Jtil(static_cast<std::size_t>(N_im));
    // One image is one test point. Its descriptor and Jacobian do not
    // read another image, so the team writes disjoint rows.
    std::vector<char> descriptor_bad(static_cast<std::size_t>(N_im), 0);
    const auto descriptor = [&](std::size_t index) {
        const auto i = static_cast<Eigen::Index>(index);
        const Coord xr = image1.R.row(i);
        Eigen::VectorXd q;
        auto& J = Jtil[index];
        InverseDistanceDescriptor::computeWithJacobian(
            xr, sexpat_cov_func->getConfInfo(), q, J,
            sexpat_cov_func->farFieldRadius());
        if (q.size() != dfeat || J.rows() != dfeat || J.cols() != D) {
            descriptor_bad[index] = 1;
            return;
        }
        for (Eigen::Index k = 0; k < dfeat; ++k) {
            Qtil(i, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
            J.row(k) /= hssvd_l_feat_(k);
        }
    };
    linalg::LocalExecutor().forEach(Jtil.size(), descriptor,
                                    linalg::LocalExecutor::Grain::Coarse);
    if (std::find(descriptor_bad.begin(), descriptor_bad.end(), 1) !=
        descriptor_bad.end()) {
        fillUnavailableMean(image1);
        return;
    }

    Eigen::MatrixXd Uq;
    Eigen::MatrixXd Rq;
    StableBasisND::projectToAffineSpan(Qtil, hssvd_feature_basis_, Uq, Rq);

    const Eigen::VectorXd muE = hssvd_basis_.predictEnergyAffine(
        Uq, Rq, hssvd_p_);  // N_im (standardized)
    const FieldMatrixd Gdesc = hssvd_basis_.predictGradientAffine(
        Uq, Rq, hssvd_feature_basis_, hssvd_p_);  // N_im x dfeat
    if (muE.size() != N_im || Gdesc.rows() != N_im || Gdesc.cols() != dfeat) {
        fillUnavailableMean(image1);
        return;
    }

    // The Cartesian chain rule is J^T times one descriptor-gradient row.
    // calculatePotentialDispatched restores the physical units once.
    image1.E = muE.transpose();
    const auto mode = linalg::productMode();
    for (Eigen::Index i = 0; i < N_im; ++i) {
        const auto& J = Jtil[static_cast<std::size_t>(i)];
        linalg::contractPredictionMatrix(
            J.data(), static_cast<int>(dfeat), static_cast<int>(D),
            Gdesc.row(i).data(), image1.G.row(i).data(), mode);
    }
    ++num_of_potential_calls;
}

void GaussianProcessRegression::predictPotentialHssvdDual(Observation& image1)
{
    const auto fillUnavailableMean = [](Observation& obs) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        obs.E = FieldMatrixd::Constant(1, obs.R.rows(), nan);
        obs.G = Coord::Constant(obs.R.rows(), obs.R.cols(), nan);
    };
    const Eigen::Index N_im = image1.R.rows();
    const Eigen::Index D = image1.R.cols();

    const double const_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    const bool sexpat_only_kernel =
        sexpat_cov_func != nullptr &&
        std::abs(const_sigma2) <= std::numeric_limits<double>::epsilon();
    const bool alpha_k_layout =
        full_cartesian_training_dimension_ == D && D >= 0 &&
        R_matrix.rows() > 0 &&
        R_matrix.rows() == hssvd_dual_predict_weights_.size() && (D + 1) > 0 &&
        R_matrix.rows() % (D + 1) == 0;
    if (use_alpha_k_predict_mean_ && sexpat_only_kernel && alpha_k_layout) {
        const Eigen::Index num_train_pts = R_matrix.rows() / (D + 1);
        Eigen::VectorXd mu_E_out = Eigen::VectorXd::Zero(N_im);
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
            mu_G_out = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                     Eigen::RowMajor>::Zero(N_im, D);
        if (hssvd_dual_alpha_k_prepared_.valid &&
            hssvd_dual_alpha_k_prepared_.num_train == num_train_pts &&
            hssvd_dual_alpha_k_prepared_.dof == D) {
            sexpat_cov_func->predictMeanAlphaKPrepared(
                hssvd_dual_alpha_k_prepared_, image1.R, mu_E_out, mu_G_out);
        } else {
            sexpat_cov_func->predictMeanAlphaK(
                R_matrix.topRows(num_train_pts), image1.R,
                hssvd_dual_predict_weights_.head(num_train_pts),
                hssvd_dual_predict_weights_, mu_E_out, mu_G_out);
        }

        // Standardized output; calculatePotentialDispatched un-normalizes once.
        if (mu_E_out.size() != N_im || mu_G_out.rows() != N_im ||
            mu_G_out.cols() != D) {
            fillUnavailableMean(image1);
            return;
        }
        image1.E.resize(1, N_im);
        image1.E = mu_E_out.transpose();
        image1.G.resize(N_im, D);
        image1.G = mu_G_out;
        ++num_of_potential_calls;
        return;
    }

    if (hssvd_dual_predict_weights_.size() != R_matrix.rows() ||
        !hssvd_dual_predict_weights_.allFinite()) {
        fillUnavailableMean(image1);
        return;
    }
    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    EigenMatrix Kstar;
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, Kstar,
                             /*serial_per_rank=*/true);
    if (Kstar.rows() != hssvd_dual_predict_weights_.size()) {
        fillUnavailableMean(image1);
        return;
    }
    const Eigen::VectorXd EG_R =
        Kstar.transpose() * hssvd_dual_predict_weights_;

    // Standardized output; calculatePotentialDispatched un-normalizes once.
    const Eigen::Index eg_count = EG_R.size();
    bool prediction_shape_ok = eg_count == Kstar.cols();
    if (D == 0) {
        prediction_shape_ok = prediction_shape_ok && eg_count == N_im;
    } else if (D > 0 && N_im >= 0 &&
               N_im <= (std::numeric_limits<Eigen::Index>::max() - N_im) / D) {
        prediction_shape_ok =
            prediction_shape_ok && eg_count == N_im + N_im * D;
    } else {
        prediction_shape_ok = false;
    }
    if (!prediction_shape_ok) {
        fillUnavailableMean(image1);
        return;
    }
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(EG_R.data(), N_im);
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        EG_R.data() + N_im, N_im, D);
    ++num_of_potential_calls;
}

GaussianProcessRegression::MeanHessianProductStatus
GaussianProcessRegression::meanHessianProductHssvd(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector) const
{
    // The spectral weights differentiate the MAP mean. A Laplace, SVGD, or
    // BMA mean is a factor mixture with its own derivative dispatch.
    const bool map_mean = uncertainty_mode_ == UncertaintyMode::MAP ||
                          uncertainty_mode_ == UncertaintyMode::EB ||
                          uncertainty_mode_ == UncertaintyMode::LAPLACE_SLICE;
    const bool feature_mean =
        rff_model_.isBuilt() &&
        (rff_replaces_exact_ ||
         (uncertainty_mode_ == UncertaintyMode::LAPLACE_SLICE &&
          rff_features_ > 0));
    if (!map_mean || active_posterior_ || feature_mean || !sexpat_cov_func ||
        sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        return MeanHessianProductStatus::Unavailable;
    ++hssvd_hessian_vector_calls_for_testing_;
    const auto add_physical_prior = [&]() {
        if (potentialPriorMeanActive())
            hessian_vector += priors::applyPriorHessianPairs(
                potential_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (ffPriorMeanActive())
            hessian_vector += priors::MorsePriorMean::applyHessianPairs(
                ff_prior_mean_->hessianPairs(R.row(0)), direction);
        else if (zblPriorMeanActive())
            hessian_vector += priors::ZBLPriorMean::applyHessianPairs(
                zbl_prior_mean_->hessianPairs(R.row(0)), direction);
        if (secantQuadraticPriorActive())
            hessian_vector += secantQuadraticHessian() * direction;
        return hessian_vector.allFinite();
    };
    if (hssvd_dual_kernel_ ||
        (!use_hssvd_backend_ && descriptor_predictor_ready_)) {
        // The prepared descriptor operator includes the physical prior and
        // secant quadratic Hessians.
        return calculateMeanHessianVectorHssvdDual(R, direction,
                                                   hessian_vector);
    }

    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || hssvd_p_.size() == 0 ||
        hssvd_mean_feat_.size() == 0 || R.rows() != 1 ||
        direction.size() != R.cols())
        return MeanHessianProductStatus::Unavailable;

    const Eigen::Index dfeat = hssvd_l_feat_.size();
    Coord xr = R.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    EigenMatrix HJ_direction;
    InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
        xr, sexpat_cov_func->getConfInfo(), direction, q, J, HJ_direction,
        sexpat_cov_func->farFieldRadius());
    if (dfeat <= 0 || hssvd_mean_feat_.size() < dfeat || q.size() != dfeat ||
        J.rows() != dfeat || J.cols() != R.cols() ||
        HJ_direction.rows() != dfeat || HJ_direction.cols() != R.cols() ||
        !hssvd_l_feat_.allFinite() || !(hssvd_l_feat_.array() > 0.0).all() ||
        !hssvd_mean_feat_.head(dfeat).allFinite() || !q.allFinite() ||
        !J.allFinite() || !HJ_direction.allFinite())
        return MeanHessianProductStatus::Unavailable;

    Eigen::MatrixXd Qtil(1, dfeat);
    Eigen::MatrixXd Dqtil(1, dfeat);
    Eigen::MatrixXd Jtil = J;
    Eigen::MatrixXd HJtil = HJ_direction;
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        Qtil(0, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        Jtil.row(k) /= hssvd_l_feat_(k);
        HJtil.row(k) /= hssvd_l_feat_(k);
        Dqtil(0, k) = Jtil.row(k).dot(direction);
    }

    Eigen::MatrixXd Uq;
    Eigen::MatrixXd Rq;
    StableBasisND::projectToAffineSpan(Qtil, hssvd_feature_basis_, Uq, Rq);
    const Eigen::MatrixXd tangent_direction = Dqtil * hssvd_feature_basis_;
    const Eigen::MatrixXd residual_direction =
        Dqtil - tangent_direction * hssvd_feature_basis_.transpose();

    const Eigen::MatrixXd Gdesc = hssvd_basis_.predictGradientAffine(
        Uq, Rq, hssvd_feature_basis_, hssvd_p_);
    const Eigen::MatrixXd Hdesc_direction =
        hssvd_basis_.predictGradientHessianVectorAffine(
            Uq, Rq, hssvd_feature_basis_, tangent_direction, residual_direction,
            hssvd_p_);
    if (Gdesc.rows() != 1 || Hdesc_direction.rows() != 1 ||
        Gdesc.cols() != dfeat || Hdesc_direction.cols() != dfeat ||
        !Gdesc.allFinite() || !Hdesc_direction.allFinite())
        return MeanHessianProductStatus::Unavailable;

    hessian_vector = Jtil.transpose() * Hdesc_direction.row(0).transpose() +
                     HJtil.transpose() * Gdesc.row(0).transpose();
    hessian_vector *= y_scale_;
    return add_physical_prior() ? MeanHessianProductStatus::Computed
                                : MeanHessianProductStatus::Unavailable;
}

bool GaussianProcessRegression::calculateMeanHessianVectorHssvd(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector) const
{
    return meanHessianProductHssvd(R, direction, hessian_vector) ==
           MeanHessianProductStatus::Computed;
}

std::vector<int> GaussianProcessRegression::selectHssvdLocalActiveSet(
    const Coord& R, const int active_set_size) const
{
    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = R.cols();
    if (active_set_size <= 0 || ntrain <= 0 || active_set_size >= ntrain ||
        R.rows() != 1 || dfeat <= 0 || hssvd_mean_feat_.size() != dfeat)
        return {};
    if (ntrain > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return {};

    Coord xr = R.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    InverseDistanceDescriptor::computeWithJacobian(
        xr, sexpat_cov_func->getConfInfo(), q, J,
        sexpat_cov_func->farFieldRadius());
    if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof ||
        !q.allFinite() || !J.allFinite())
        return {};

    Eigen::RowVectorXd qtil(dfeat);
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        if (!(hssvd_l_feat_(k) > 0.0)) return {};
        qtil(k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
    }

    std::vector<double> distances(static_cast<std::size_t>(ntrain),
                                  std::numeric_limits<double>::infinity());
    std::vector<int> order(static_cast<std::size_t>(ntrain));
    std::iota(order.begin(), order.end(), 0);
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const double dist = (hssvd_train_qtil_.row(i) - qtil).squaredNorm();
        distances[static_cast<std::size_t>(i)] =
            std::isfinite(dist) ? dist
                                : std::numeric_limits<double>::infinity();
    }

    const int cap = std::min<int>(active_set_size, static_cast<int>(ntrain));
    std::partial_sort(
        order.begin(), order.begin() + cap, order.end(), [&](int a, int b) {
            const double da = distances[static_cast<std::size_t>(a)];
            const double db = distances[static_cast<std::size_t>(b)];
            if (da == db) return a < b;
            return da < db;
        });
    order.resize(static_cast<std::size_t>(cap));
    std::sort(order.begin(), order.end());
    return order;
}

std::vector<int>
GaussianProcessRegression::selectHssvdLocalActiveSetForPositions(
    const EigenMatrix& positions, const int active_set_size) const
{
    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = positions.cols();
    if (active_set_size <= 0 || ntrain <= 0 || active_set_size >= ntrain ||
        positions.rows() <= 0 || dof <= 0 || dfeat <= 0 ||
        hssvd_mean_feat_.size() != dfeat)
        return {};
    if (ntrain > static_cast<Eigen::Index>(std::numeric_limits<int>::max()))
        return {};

    Eigen::MatrixXd query_qtil(positions.rows(), dfeat);
    for (Eigen::Index r = 0; r < positions.rows(); ++r) {
        Coord xr = positions.row(r);
        Eigen::VectorXd q;
        EigenMatrix J;
        InverseDistanceDescriptor::computeWithJacobian(
            xr, sexpat_cov_func->getConfInfo(), q, J,
            sexpat_cov_func->farFieldRadius());
        if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof ||
            !q.allFinite() || !J.allFinite())
            return {};
        for (Eigen::Index k = 0; k < dfeat; ++k) {
            if (!(hssvd_l_feat_(k) > 0.0)) return {};
            query_qtil(r, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        }
    }

    std::vector<double> distances(static_cast<std::size_t>(ntrain),
                                  std::numeric_limits<double>::infinity());
    std::vector<int> order(static_cast<std::size_t>(ntrain));
    std::iota(order.begin(), order.end(), 0);
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        double best = std::numeric_limits<double>::infinity();
        for (Eigen::Index r = 0; r < query_qtil.rows(); ++r) {
            const double dist =
                (hssvd_train_qtil_.row(i) - query_qtil.row(r)).squaredNorm();
            if (dist < best) best = dist;
        }
        distances[static_cast<std::size_t>(i)] = best;
    }

    const int cap = std::min<int>(active_set_size, static_cast<int>(ntrain));
    std::partial_sort(
        order.begin(), order.begin() + cap, order.end(), [&](int a, int b) {
            const double da = distances[static_cast<std::size_t>(a)];
            const double db = distances[static_cast<std::size_t>(b)];
            if (da == db) return a < b;
            return da < db;
        });
    order.resize(static_cast<std::size_t>(cap));
    std::sort(order.begin(), order.end());
    return order;
}

bool GaussianProcessRegression::buildHssvdDualLocalModelFromSelection(
    const std::vector<int>& selected, HssvdDualLocalModel& model) const
{
    model = HssvdDualLocalModel{};
    if (selected.empty()) return false;

    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = R_matrix.cols() - 1;
    if (dof <= 0 || dof >= std::numeric_limits<Eigen::Index>::max() ||
        selected.size() >
            static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()))
        return false;
    const Eigen::Index repeat = dof + 1;
    const Eigen::Index nlocal = static_cast<Eigen::Index>(selected.size());
    if (nlocal <= 0 || repeat <= 1 ||
        ntrain > std::numeric_limits<Eigen::Index>::max() / repeat ||
        nlocal > std::numeric_limits<Eigen::Index>::max() / repeat ||
        R_matrix.rows() != ntrain * repeat ||
        R_indices.size() != R_matrix.rows() ||
        energy_and_gradient.size() != R_matrix.rows() ||
        static_cast<Eigen::Index>(hssvd_train_jtil_.size()) != ntrain)
        return false;

    EigenMatrix local_x(nlocal * repeat, R_matrix.cols());
    Eigen::VectorXd local_ind(nlocal * repeat);
    Eigen::VectorXd local_y(nlocal * repeat);
    for (Eigen::Index block = 0; block < repeat; ++block) {
        for (Eigen::Index j = 0; j < nlocal; ++j) {
            const int selected_config = selected[static_cast<std::size_t>(j)];
            if (selected_config < 0 || selected_config >= ntrain) return false;
            const Eigen::Index src =
                block * ntrain + static_cast<Eigen::Index>(selected_config);
            const Eigen::Index dst = block * nlocal + j;
            local_x.row(dst) = R_matrix.row(src);
            local_ind(dst) = R_indices(src);
            local_y(dst) = energy_and_gradient(src);
        }
    }

    EigenMatrix local_kernel;
    auto* mutable_self = const_cast<GaussianProcessRegression*>(this);
    mutable_self->evaluateTrainingCovarianceMatrix(local_x, local_ind,
                                                   local_kernel,
                                                   /*serial_per_rank=*/true);
    if (lik_gaussian != nullptr && local_kernel.rows() == local_kernel.cols() &&
        std::isfinite(lik_gaussian->getSigma2())) {
        local_kernel.diagonal().array() -= lik_gaussian->getSigma2();
    }
    if (local_kernel.rows() <= 0 ||
        local_kernel.rows() != local_kernel.cols() ||
        !local_kernel.allFinite() ||
        (lik_gaussian != nullptr && !std::isfinite(lik_gaussian->getSigma2())))
        return false;

    // Local active-set Schur complements subtract full Kstar/Kqq blocks.
    // The active-set eigensystem therefore keeps every positive local
    // eigenmode; truncating only Ktrain makes the posterior covariance
    // algebra inconsistent. Psi remains orthonormal, so cond(Psi)=1.
    StableBasisND local_basis(backend_context_);
    bool factorized = false;
    if (hssvd_dual_lapack_rrr_) {
        factorized = local_basis.factorizeKernelLapackRrr(
            local_kernel, /*sv_rtol=*/0.0, /*sv_abs_tol=*/0.0,
            /*sv_chop_tol=*/0.0);
    }
    if (!factorized) {
        local_basis.factorizeKernel(local_kernel, /*sv_rtol=*/0.0,
                                    /*sv_abs_tol=*/0.0,
                                    /*sv_chop_tol=*/0.0);
        factorized = local_basis.rank() > 0;
    }
    if (!factorized || local_basis.rank() <= 0 ||
        local_basis.numObs() != local_y.size())
        return false;

    const double total_sigma2 = totalPosteriorNoiseVariance();
    const StableBasisPosteriorWeights weights =
        local_basis.noisyPosteriorWeights(local_y, total_sigma2);
    if (weights.alpha.size() != local_y.size()) return false;

    model.train_x = std::move(local_x);
    model.train_indices = std::move(local_ind);
    model.basis = std::move(local_basis);
    model.train_qtil.resize(nlocal, dfeat);
    model.train_jtil.clear();
    model.train_jtil.reserve(static_cast<std::size_t>(nlocal));
    for (Eigen::Index j = 0; j < nlocal; ++j) {
        const int src = selected[static_cast<std::size_t>(j)];
        model.train_qtil.row(j) = hssvd_train_qtil_.row(src);
        model.train_jtil.push_back(
            hssvd_train_jtil_[static_cast<std::size_t>(src)]);
    }
    model.predict_weights = weights.alpha;
    for (const auto& Ji: model.train_jtil)
        if (Ji.rows() != dfeat || Ji.cols() != dof) return false;
    SexpatCF::PreparedAlphaK alpha_k;
    if (!sexpat_cov_func->prepareAlphaK(model.train_x.topRows(nlocal),
                                        model.predict_weights.head(nlocal),
                                        model.predict_weights, alpha_k))
        return false;
    model.force_jacobian_weights = descriptorForceJacobianWeights(
        alpha_k, model.train_jtil, model.predict_weights);
    model.config_count = nlocal;
    model.observation_count = local_y.size();
    model.condition_number = model.basis.conditionNumber();
    return true;
}

bool GaussianProcessRegression::buildHssvdDualLocalModel(
    const Coord& R, HssvdDualLocalModel& model) const
{
    return buildHssvdDualLocalModelFromSelection(
        selectHssvdLocalActiveSet(R, hssvd_local_active_set_size_), model);
}

bool GaussianProcessRegression::prepareMeanHessianVectorHssvdDualFromWeights(
    const Coord& R, const Eigen::MatrixXd& train_qtil,
    const std::vector<Eigen::MatrixXd>& train_jtil,
    const Eigen::VectorXd& predict_weights,
    const Eigen::MatrixXd& force_jacobian_weights,
    PreparedHssvdHessianVector& prepared) const
{
    const Eigen::Index ntrain = train_qtil.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = R.cols();
    if (ntrain <= 0 || dfeat <= 0 ||
        predict_weights.size() != ntrain * (dof + 1) ||
        static_cast<Eigen::Index>(train_jtil.size()) != ntrain)
        return false;

    Coord xr = R.row(0);
    Eigen::VectorXd q;
    EigenMatrix J;
    InverseDistanceDescriptor::computeWithJacobian(
        xr, sexpat_cov_func->getConfInfo(), q, J,
        sexpat_cov_func->farFieldRadius());
    if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof) return false;

    Eigen::RowVectorXd qtil(dfeat);
    Eigen::MatrixXd Jtil = J;
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        if (!(hssvd_l_feat_(k) > 0.0)) return false;
        qtil(k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
        Jtil.row(k) /= hssvd_l_feat_(k);
    }

    const double magn = sexpat_cov_func->getMagnSigma2();
    const long double magn_ld = static_cast<long double>(magn);
    using MatLD = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
    using VecLD = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
    using RowLD = Eigen::Matrix<long double, 1, Eigen::Dynamic>;

    RowLD qtil_ld(dfeat);
    MatLD Jtil_ld(dfeat, dof);
    for (Eigen::Index k = 0; k < dfeat; ++k) {
        const long double inv_l =
            1.0L / static_cast<long double>(hssvd_l_feat_(k));
        qtil_ld(k) = (static_cast<long double>(q(k)) -
                      static_cast<long double>(hssvd_mean_feat_(k))) *
                     inv_l;
        Jtil_ld.row(k) = J.row(k).cast<long double>() * inv_l;
    }

    HessianAccumRow desc_grad = HessianAccumRow::Zero(dfeat);
    Eigen::MatrixXd residuals = Eigen::MatrixXd::Zero(ntrain, dfeat);
    Eigen::VectorXd energy_kernel_weights = Eigen::VectorXd::Zero(ntrain);
    Eigen::MatrixXd prepared_force_jacobian_weights =
        Eigen::MatrixXd::Zero(ntrain, dfeat);
    Eigen::VectorXd force_kernel_weights = Eigen::VectorXd::Zero(ntrain);
    Eigen::VectorXd force_residual_dots = Eigen::VectorXd::Zero(ntrain);
    MatLD residuals_ld = MatLD::Zero(ntrain, dfeat);
    VecLD energy_kernel_weights_ld = VecLD::Zero(ntrain);
    MatLD force_jacobian_weights_ld = MatLD::Zero(ntrain, dfeat);
    VecLD force_kernel_weights_ld = VecLD::Zero(ntrain);
    VecLD force_residual_dots_ld = VecLD::Zero(ntrain);
    long double energy_kernel_weight_sum = 0.0L;
    long double force_kernel_residual_dot_sum = 0.0L;
    long double energy_kernel_weight_abs_sum = 0.0L;
    long double force_kernel_residual_dot_abs_sum = 0.0L;
    long double max_force_weight_abs = 0.0L;
    // Descriptor-space gradient and Hessian of k(r)=magn*exp(-r^T r).
    // The prepared HVP applies H_desc (J v) in matrix-free form and adds
    // (D_v J)^T grad_desc; tests/symbolic/test_hssvd_dual_hvp.py proves the
    // contraction identities.
    const bool have_force_weight_cache =
        force_jacobian_weights.rows() == ntrain &&
        force_jacobian_weights.cols() == dfeat;
    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const RowLD r_row_ld = qtil_ld - train_qtil.row(i).cast<long double>();
        const VecLD r_ld = r_row_ld.transpose();
        const long double k_ld = magn_ld * std::exp(-r_ld.squaredNorm());
        const long double wE_ld = static_cast<long double>(predict_weights(i));
        const long double wE_k_ld = wE_ld * k_ld;
        residuals_ld.row(i) = r_row_ld;
        residuals.row(i) = r_row_ld.cast<double>();
        energy_kernel_weights_ld(i) = wE_k_ld;
        energy_kernel_weights(i) = static_cast<double>(wE_k_ld);
        energy_kernel_weight_sum += wE_k_ld;
        energy_kernel_weight_abs_sum += std::abs(wE_k_ld);
        desc_grad += (-2.0L * wE_k_ld) * r_row_ld;

        const Eigen::MatrixXd& Ji = train_jtil[static_cast<std::size_t>(i)];
        if (Ji.rows() != dfeat || Ji.cols() != dof) return false;
        VecLD gi_ld = VecLD::Zero(dfeat);
        if (have_force_weight_cache) {
            gi_ld =
                force_jacobian_weights.row(i).transpose().cast<long double>();
        } else {
            for (Eigen::Index c = 0; c < dof; ++c) {
                const long double wG_ld = static_cast<long double>(
                    predict_weights(ntrain + c * ntrain + i));
                gi_ld.noalias() += wG_ld * Ji.col(c).cast<long double>();
            }
        }
        const long double rg_ld = r_ld.dot(gi_ld);
        const long double k_rg_ld = k_ld * rg_ld;
        force_jacobian_weights_ld.row(i) = gi_ld.transpose();
        prepared_force_jacobian_weights.row(i) =
            gi_ld.transpose().cast<double>();
        force_kernel_weights_ld(i) = k_ld;
        force_kernel_weights(i) = static_cast<double>(k_ld);
        force_residual_dots_ld(i) = rg_ld;
        force_residual_dots(i) = static_cast<double>(rg_ld);
        force_kernel_residual_dot_sum += k_rg_ld;
        force_kernel_residual_dot_abs_sum += std::abs(k_rg_ld);
        max_force_weight_abs =
            std::max(max_force_weight_abs, gi_ld.cwiseAbs().maxCoeff());
        desc_grad +=
            (2.0L * gi_ld.transpose() - 4.0L * rg_ld * r_row_ld) * k_ld;
    }

    prepared.R = R;
    prepared.Jtil = std::move(Jtil);
    prepared.desc_grad = desc_grad.cast<double>();
    prepared.residuals = std::move(residuals);
    prepared.energy_kernel_weights = std::move(energy_kernel_weights);
    prepared.force_jacobian_weights =
        std::move(prepared_force_jacobian_weights);
    prepared.force_kernel_weights = std::move(force_kernel_weights);
    prepared.force_residual_dots = std::move(force_residual_dots);
    prepared.length_scales = hssvd_l_feat_;
    const bool needs_extended =
        (energy_kernel_weight_abs_sum >
         16.0L * std::max(std::abs(energy_kernel_weight_sum), 1.0e-30L)) ||
        (force_kernel_residual_dot_abs_sum >
         16.0L * std::max(std::abs(force_kernel_residual_dot_sum), 1.0e-30L)) ||
        (max_force_weight_abs > 1.0e3L);
    if (needs_extended) {
        prepared.extended.Jtil = std::move(Jtil_ld);
        prepared.extended.residuals = std::move(residuals_ld);
        prepared.extended.force_jacobian_weights =
            std::move(force_jacobian_weights_ld);
        prepared.extended.energy_kernel_weights =
            std::move(energy_kernel_weights_ld);
        prepared.extended.force_kernel_weights =
            std::move(force_kernel_weights_ld);
        prepared.extended.force_residual_dots =
            std::move(force_residual_dots_ld);
        prepared.extended.energy_kernel_weight_sum = energy_kernel_weight_sum;
        prepared.extended.force_kernel_residual_dot_sum =
            force_kernel_residual_dot_sum;
        prepared.extended.active = true;
    } else {
        prepared.extended = {};
    }
    const Eigen::VectorXd scaled_desc_grad =
        prepared.desc_grad.transpose().cwiseQuotient(hssvd_l_feat_);
    // A non-finite descriptor gradient is the inverse-distance pole. Pair
    // blocks are undefined there. The preparation stays in place so the
    // caller does not substitute another Hessian, and it is invalid so
    // apply refuses instead of publishing the remaining finite terms.
    if (!scaled_desc_grad.allFinite()) {
        prepared.descriptor_hessian_pairs.clear();
        prepared.valid = false;
        return true;
    }
    InverseDistanceDescriptor::computeWeightedHessianPairs(
        R.row(0), sexpat_cov_func->getConfInfo(), scaled_desc_grad,
        prepared.descriptor_hessian_pairs, sexpat_cov_func->farFieldRadius());
    prepared.energy_kernel_weight_sum =
        static_cast<double>(energy_kernel_weight_sum);
    prepared.force_kernel_residual_dot_sum =
        static_cast<double>(force_kernel_residual_dot_sum);
    prepared.y_scale = y_scale_;
    if (potentialPriorMeanActive())
        prepared.prior_hessian_pairs =
            potential_prior_mean_->hessianPairs(R.row(0));
    else if (ffPriorMeanActive())
        prepared.prior_hessian_pairs = ff_prior_mean_->hessianPairs(R.row(0));
    else if (zblPriorMeanActive())
        prepared.prior_hessian_pairs = zbl_prior_mean_->hessianPairs(R.row(0));
    if (secantQuadraticPriorActive())
        prepared.secant_quadratic_hessian = secantQuadraticHessian();
    prepared.valid = true;
    return true;
}

bool GaussianProcessRegression::prepareMeanHessianVectorHssvd(
    const Coord& R, PreparedHssvdHessianVector& prepared) const
{
    prepared = PreparedHssvdHessianVector{};
    if (atomic_environment_model_) return false;
    // These descriptor weights differentiate the MAP mean. Mixture and
    // feature-model means use their own derivative dispatch.
    const bool map_mean = uncertainty_mode_ == UncertaintyMode::MAP ||
                          uncertainty_mode_ == UncertaintyMode::EB ||
                          uncertainty_mode_ == UncertaintyMode::LAPLACE_SLICE;
    const bool feature_mean =
        rff_model_.isBuilt() &&
        (rff_replaces_exact_ ||
         (uncertainty_mode_ == UncertaintyMode::LAPLACE_SLICE &&
          rff_features_ > 0));
    if (!map_mean || feature_mean || active_posterior_ || !sexpat_cov_func ||
        sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel())
        return false;
    hssvd_last_local_active_set_config_count_for_testing_ = 0;
    hssvd_last_local_active_set_observation_count_for_testing_ = 0;
    hssvd_last_local_active_set_condition_for_testing_ = 0.0;
    const bool descriptor_mean_ready =
        use_hssvd_backend_ ? hssvd_basis_valid_ && hssvd_dual_kernel_
                           : descriptor_predictor_ready_;
    // The derivative follows the fitted mean representation. Cholesky and
    // spectral factorization supply weights to the same analytic descriptor
    // contraction, independently of how those weights are obtained.
    if (!descriptor_mean_ready || hssvd_dual_predict_weights_.size() == 0 ||
        hssvd_train_qtil_.rows() == 0 || R.rows() != 1 ||
        sexpat_cov_func == nullptr)
        return false;

    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dof = R.cols();
    if (full_cartesian_training_dimension_ != dof) return false;
    if (hssvd_dual_predict_weights_.size() != ntrain * (dof + 1)) return false;

    HssvdDualLocalModel local_model;
    if (use_hssvd_backend_ && buildHssvdDualLocalModel(R, local_model)) {
        const bool ok = prepareMeanHessianVectorHssvdDualFromWeights(
            R, local_model.train_qtil, local_model.train_jtil,
            local_model.predict_weights, local_model.force_jacobian_weights,
            prepared);
        if (ok) {
            hssvd_last_local_active_set_config_count_for_testing_ =
                local_model.config_count;
            hssvd_last_local_active_set_observation_count_for_testing_ =
                local_model.observation_count;
            hssvd_last_local_active_set_condition_for_testing_ =
                local_model.condition_number;
        }
        return ok;
    }

    hssvd_last_local_active_set_config_count_for_testing_ = ntrain;
    hssvd_last_local_active_set_observation_count_for_testing_ =
        hssvd_dual_predict_weights_.size();
    hssvd_last_local_active_set_condition_for_testing_ =
        hssvd_basis_.conditionNumber();
    return prepareMeanHessianVectorHssvdDualFromWeights(
        R, hssvd_train_qtil_, hssvd_train_jtil_, hssvd_dual_predict_weights_,
        hssvd_dual_force_jacobian_weights_, prepared);
}

bool GaussianProcessRegression::applyMeanHessianVectorHssvd(
    const PreparedHssvdHessianVector& prepared,
    const Eigen::VectorXd& direction, Eigen::VectorXd& hessian_vector) const
{
    ++hssvd_hessian_vector_calls_for_testing_;
    Eigen::MatrixXd directions(direction.size(), 1);
    directions.col(0) = direction;
    Eigen::MatrixXd hessian_block;
    if (!applyMeanHessianBlockHssvdImpl(prepared, directions, hessian_block)) {
        return false;
    }
    hessian_vector = hessian_block.col(0);
    return hessian_vector.allFinite();
}

namespace {

/// dest += left.transpose() * right.
/// The products stay in double. The running sum is extended precision: a
/// double GEMM of cancelling Hermite rows leaves an antisymmetric residual
/// larger than the symmetry of this linear action, and an extended sum of
/// those products does not.
void extendedTransposeAdd(Eigen::MatrixXd& dest, const Eigen::MatrixXd& left,
                          const Eigen::MatrixXd& right)
{
    const Eigen::Index n = left.rows();
    const Eigen::Index m = left.cols();
    const Eigen::Index k = right.cols();
    if (n == 0 || m == 0 || k == 0) return;
    const double term =
        left.cwiseAbs().maxCoeff() * right.cwiseAbs().maxCoeff();
    // A double sum of n products is off by at most n * eps * |term|.
    // The two cross terms of this action are required to agree to 1e-10,
    // the symmetry of the extended-precision accumulation. A GEMM whose
    // error bound is already inside that agreement is the fast path.
    const double roundoff =
        static_cast<double>(n) * std::numeric_limits<double>::epsilon() * term;
    if (!(roundoff > 1e-10)) {
        dest.noalias() += left.transpose() * right;
        return;
    }
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> sum(m, k);
    sum.setZero();
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index col = 0; col < k; ++col) {
            const long double coeff = static_cast<long double>(right(i, col));
            for (Eigen::Index row = 0; row < m; ++row)
                sum(row, col) += static_cast<long double>(left(i, row)) * coeff;
        }
    }
    dest += sum.cast<double>();
}

}  // namespace

Eigen::MatrixXd hssvdHermiteCartesianAction(
    const Eigen::MatrixXd& jacobian, const Eigen::MatrixXd& residuals,
    const Eigen::MatrixXd& force_weights,
    const Eigen::VectorXd& energy_kernel_weights,
    const Eigen::VectorXd& force_kernel_weights,
    const Eigen::VectorXd& force_residual_dots, double energy_kernel_weight_sum,
    double force_kernel_residual_dot_sum, const Eigen::MatrixXd& directions)
{
    const Eigen::MatrixXd vq = jacobian * directions;
    const Eigen::MatrixXd rv = residuals * vq;
    Eigen::MatrixXd desc_hv = -2.0 * energy_kernel_weight_sum * vq;
    const Eigen::VectorXd energy_coeff = 4.0 * energy_kernel_weights;
    const Eigen::MatrixXd weighted_rv =
        (rv.array().colwise() * energy_coeff.array()).matrix();
    extendedTransposeAdd(desc_hv, residuals, weighted_rv);

    const Eigen::MatrixXd gv = force_weights * vq;
    const Eigen::VectorXd force_g_scale = -4.0 * force_kernel_weights;
    const Eigen::VectorXd force_rv_scale =
        8.0 * force_kernel_weights.array() * force_residual_dots.array();
    const Eigen::MatrixXd force_g_coeff =
        (rv.array().colwise() * force_g_scale.array()).matrix();
    const Eigen::MatrixXd force_r_coeff =
        (gv.array().colwise() * force_g_scale.array() +
         rv.array().colwise() * force_rv_scale.array())
            .matrix();
    extendedTransposeAdd(desc_hv, force_weights, force_g_coeff);
    extendedTransposeAdd(desc_hv, residuals, force_r_coeff);
    desc_hv.noalias() += -4.0 * force_kernel_residual_dot_sum * vq;
    Eigen::MatrixXd cartesian = jacobian.transpose() * desc_hv;

    // When large opposite-sign dual weights cancel into a smaller descriptor
    // or Cartesian action, intermediate double rounding across the five
    // Hermite terms leaves an antisymmetric residual. Re-evaluate the full
    // symmetric contraction in extended precision only when cancellation
    // exceeds the double symmetry margin.
    const Eigen::Index n = residuals.rows();
    if (n > 0 && jacobian.rows() > 0 && directions.cols() > 0) {
        const double r_max = residuals.cwiseAbs().maxCoeff();
        const double g_max = force_weights.cwiseAbs().maxCoeff();
        const double vq_max = vq.cwiseAbs().maxCoeff();
        const double term_scale = std::max(
            {2.0 * std::abs(energy_kernel_weight_sum) * vq_max,
             4.0 * std::abs(force_kernel_residual_dot_sum) * vq_max,
             static_cast<double>(n) * r_max * weighted_rv.cwiseAbs().maxCoeff(),
             static_cast<double>(n) * g_max *
                 force_g_coeff.cwiseAbs().maxCoeff(),
             static_cast<double>(n) * r_max *
                 force_r_coeff.cwiseAbs().maxCoeff()});
        const double desc_scale = std::max(desc_hv.cwiseAbs().maxCoeff(),
                                           std::numeric_limits<double>::min());
        const double j_max = jacobian.cwiseAbs().maxCoeff();
        const double cart_bound =
            static_cast<double>(jacobian.rows()) * j_max * term_scale;
        const double cart_scale = std::max(cartesian.cwiseAbs().maxCoeff(),
                                           std::numeric_limits<double>::min());
        if (term_scale > 16.0 * desc_scale || cart_bound > 64.0 * cart_scale) {
            using MatLD =
                Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
            using VecLD = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
            const MatLD j_ld = jacobian.cast<long double>();
            const MatLD r_ld = residuals.cast<long double>();
            const MatLD g_ld = force_weights.cast<long double>();
            const VecLD ek_ld = energy_kernel_weights.cast<long double>();
            const VecLD fk_ld = force_kernel_weights.cast<long double>();
            const VecLD frd_ld = force_residual_dots.cast<long double>();
            const MatLD vq_ld = j_ld * directions.cast<long double>();
            const MatLD rv_ld = r_ld * vq_ld;
            const MatLD gv_ld = g_ld * vq_ld;
            const VecLD r_rv_scale =
                (4.0L * ek_ld.array() + 8.0L * fk_ld.array() * frd_ld.array())
                    .matrix();
            const VecLD fg_scale = -4.0L * fk_ld;
            const MatLD coeff_r =
                (rv_ld.array().colwise() * r_rv_scale.array() +
                 gv_ld.array().colwise() * fg_scale.array())
                    .matrix();
            const MatLD coeff_g =
                (rv_ld.array().colwise() * fg_scale.array()).matrix();
            const long double diag_scale =
                -2.0L * static_cast<long double>(energy_kernel_weight_sum) -
                4.0L * static_cast<long double>(force_kernel_residual_dot_sum);
            MatLD desc_ld = diag_scale * vq_ld;
            desc_ld.noalias() += r_ld.transpose() * coeff_r;
            desc_ld.noalias() += g_ld.transpose() * coeff_g;
            cartesian = (j_ld.transpose() * desc_ld).cast<double>();
        }
    }
    return cartesian;
}

bool GaussianProcessRegression::applyMeanHessianBlockHssvd(
    const PreparedHssvdHessianVector& prepared,
    const Eigen::MatrixXd& directions, Eigen::MatrixXd& hessian_block) const
{
    ++hssvd_hessian_vector_calls_for_testing_;
    if (optimizer_state_->mean_hessian.hssvd_block_apply_fails) return false;
    return applyMeanHessianBlockHssvdImpl(prepared, directions, hessian_block);
}

bool GaussianProcessRegression::applyMeanHessianBlockHssvdImpl(
    const PreparedHssvdHessianVector& prepared,
    const Eigen::MatrixXd& directions, Eigen::MatrixXd& hessian_block) const
{
    if (active_posterior_) return false;
    if (!prepared.valid || prepared.R.rows() != 1 ||
        directions.rows() != prepared.R.cols() || directions.cols() == 0 ||
        !directions.allFinite() || prepared.Jtil.cols() != directions.rows() ||
        prepared.desc_grad.size() != prepared.Jtil.rows() ||
        prepared.residuals.cols() != prepared.Jtil.rows() ||
        prepared.energy_kernel_weights.size() != prepared.residuals.rows() ||
        prepared.force_jacobian_weights.rows() != prepared.residuals.rows() ||
        prepared.force_jacobian_weights.cols() != prepared.Jtil.rows() ||
        prepared.force_kernel_weights.size() != prepared.residuals.rows() ||
        prepared.force_residual_dots.size() != prepared.residuals.rows() ||
        prepared.length_scales.size() != prepared.Jtil.rows())
        return false;

    // The products are double GEMMs. An extended-precision product of the
    // full Jacobian on every inner spectrum was the search host time. When
    // prepare detected cancelling dual weights, contract those extended
    // weights directly without intermediate double rounding.
    Eigen::MatrixXd cartesian;
    if (prepared.extended.active) {
        using MatLD =
            Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
        using VecLD = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
        const auto& ext = prepared.extended;
        const MatLD vq_ld = ext.Jtil * directions.cast<long double>();
        const MatLD rv_ld = ext.residuals * vq_ld;
        const MatLD gv_ld = ext.force_jacobian_weights * vq_ld;
        const VecLD r_rv_scale = (4.0L * ext.energy_kernel_weights.array() +
                                  8.0L * ext.force_kernel_weights.array() *
                                      ext.force_residual_dots.array())
                                     .matrix();
        const VecLD fg_scale = -4.0L * ext.force_kernel_weights;
        const MatLD coeff_r = (rv_ld.array().colwise() * r_rv_scale.array() +
                               gv_ld.array().colwise() * fg_scale.array())
                                  .matrix();
        const MatLD coeff_g =
            (rv_ld.array().colwise() * fg_scale.array()).matrix();
        const long double diag_scale = -2.0L * ext.energy_kernel_weight_sum -
                                       4.0L * ext.force_kernel_residual_dot_sum;
        MatLD desc_ld = diag_scale * vq_ld;
        desc_ld.noalias() += ext.residuals.transpose() * coeff_r;
        desc_ld.noalias() += ext.force_jacobian_weights.transpose() * coeff_g;
        cartesian = (ext.Jtil.transpose() * desc_ld).cast<double>();
    } else {
        cartesian = hssvdHermiteCartesianAction(
            prepared.Jtil, prepared.residuals, prepared.force_jacobian_weights,
            prepared.energy_kernel_weights, prepared.force_kernel_weights,
            prepared.force_residual_dots, prepared.energy_kernel_weight_sum,
            prepared.force_kernel_residual_dot_sum, directions);
    }
    // The stored pairs are the same curvature, kept so a non-finite
    // descriptor gradient can refuse the block. The search pins were
    // measured with this directional contraction, so folding the pairs
    // changes the sum those pins recorded.
    for (Eigen::Index column = 0; column < directions.cols(); ++column) {
        EigenMatrix HJ_direction;
        const Eigen::VectorXd direction = directions.col(column);
        InverseDistanceDescriptor::computeDirectionalHessian(
            prepared.R.row(0), sexpat_cov_func->getConfInfo(), direction,
            HJ_direction, sexpat_cov_func->farFieldRadius());
        if (HJ_direction.rows() != prepared.Jtil.rows() ||
            HJ_direction.cols() != directions.rows()) {
            return false;
        }
        for (Eigen::Index k = 0; k < HJ_direction.rows(); ++k)
            HJ_direction.row(k) /= prepared.length_scales(k);
        cartesian.col(column).noalias() +=
            HJ_direction.transpose() * prepared.desc_grad.transpose();
    }
    hessian_block = cartesian * prepared.y_scale;
    if (!prepared.prior_hessian_pairs.empty())
        hessian_block += priors::applyPriorHessianPairs(
            prepared.prior_hessian_pairs, directions);
    if (prepared.secant_quadratic_hessian.size() > 0) {
        if (prepared.secant_quadratic_hessian.rows() != directions.rows() ||
            prepared.secant_quadratic_hessian.cols() != directions.rows())
            return false;
        hessian_block += prepared.secant_quadratic_hessian * directions;
    }
    return hessian_block.allFinite();
}

GaussianProcessRegression::MeanHessianProductStatus
GaussianProcessRegression::calculateMeanHessianVectorHssvdDual(
    const Coord& R, const Eigen::VectorXd& direction,
    Eigen::VectorXd& hessian_vector) const
{
    if (R.rows() != 1 || R.cols() != direction.size() || !R.allFinite() ||
        !direction.allFinite())
        return MeanHessianProductStatus::Unavailable;

    PreparedHssvdHessianVector prepared;
    // Not prepared: another source may answer. Prepared and unable to apply:
    // this block owns the product, including a non-finite descriptor gradient.
    if (!prepareMeanHessianVectorHssvd(R, prepared))
        return MeanHessianProductStatus::Unavailable;
    Eigen::MatrixXd directions(direction.size(), 1);
    directions.col(0) = direction;
    Eigen::MatrixXd hessian_block;
    if (!applyMeanHessianBlockHssvdImpl(prepared, directions, hessian_block))
        return MeanHessianProductStatus::Refused;
    hessian_vector = hessian_block.col(0);
    return hessian_vector.allFinite() ? MeanHessianProductStatus::Computed
                                      : MeanHessianProductStatus::Refused;
}

bool GaussianProcessRegression::canUseHssvdVariance() const noexcept
{
    return !atomic_environment_model_ && use_hssvd_backend_ &&
           hssvd_basis_valid_ &&
           (hssvd_dual_kernel_ || hssvd_basis_.hasCrossCovariance()) &&
           hssvd_basis_.rank() > 0;
}

Eigen::VectorXi GaussianProcessRegression::hssvdTrainingChannelsForQueries(
    const EigenMatrix& query_positions) const
{
    if (query_positions.rows() <= 0 || query_positions.cols() <= 0 ||
        !hssvd_basis_valid_ || hssvd_basis_.numObs() <= 0) {
        return Eigen::VectorXi();
    }

    const Eigen::Index N_im = query_positions.rows();
    const Eigen::Index D = query_positions.cols();
    if (R_matrix.cols() < D || R_indices.size() != R_matrix.rows() ||
        hssvd_basis_.numObs() != R_matrix.rows())
        return Eigen::VectorXi();
    const geometry::PairBox box(atoms_config.cell);
    const auto same_position = [&](const Eigen::RowVectorXd& position,
                                   const Eigen::RowVectorXd& query) {
        // maxCoeff keeps its first value when a later entry is NaN, so a
        // trailing non-finite coordinate would compare as an exact match
        // and the latent formula would publish that row's finite variance.
        if (!position.allFinite() || !query.allFinite()) return false;
        const Eigen::VectorXd a = position.transpose();
        const Eigen::VectorXd b = query.transpose();
        Eigen::VectorXd delta = a - b;
        if (D % 3 == 0)
            delta = geometry::flatMinimumImageDisplacement(&box, a, b);
        const double scale =
            std::max({1.0, a.cwiseAbs().maxCoeff(), b.cwiseAbs().maxCoeff()});
        const double tolerance = std::max(
            1e-12, 128 * std::numeric_limits<double>::epsilon() * scale);
        return delta.cwiseAbs().maxCoeff() <= tolerance;
    };
    if (full_cartesian_training_dimension_ != D || R_matrix.cols() != D + 1) {
        Eigen::VectorXi training_channels =
            Eigen::VectorXi::Constant(N_im * (D + 1), -1);
        for (Eigen::Index row = 0; row < R_matrix.rows(); ++row) {
            const double raw_channel = R_indices(row);
            if (!detail::validObservationChannel(raw_channel) ||
                raw_channel > D)
                continue;
            const auto channel = static_cast<Eigen::Index>(raw_channel);
            for (Eigen::Index image = 0; image < N_im; ++image) {
                const Eigen::Index query_channel = channel * N_im + image;
                if (training_channels(query_channel) >= 0) continue;
                if (same_position(R_matrix.row(row).head(D),
                                  query_positions.row(image)))
                    training_channels(query_channel) = row;
            }
        }
        return training_channels;
    }
    if (full_cartesian_training_dimension_ != D || R_matrix.cols() != D + 1 ||
        R_matrix.rows() <= 0 || R_matrix.rows() % (D + 1) != 0) {
        return Eigen::VectorXi();
    }
    const Eigen::Index ntrain = R_matrix.rows() / (D + 1);
    if (ntrain <= 0 || hssvd_basis_.numObs() != ntrain * (D + 1)) {
        return Eigen::VectorXi();
    }

    Eigen::VectorXi training_channels =
        Eigen::VectorXi::Constant(N_im * (D + 1), -1);
    for (Eigen::Index m = 0; m < N_im; ++m) {
        const Eigen::RowVectorXd query = query_positions.row(m);
        Eigen::Index train_config = -1;
        for (Eigen::Index t = 0; t < ntrain; ++t) {
            if (same_position(R_matrix.row(t).head(D), query)) {
                train_config = t;
                break;
            }
        }
        if (train_config < 0) continue;

        training_channels(m) = train_config;
        for (Eigen::Index d = 0; d < D; ++d) {
            training_channels(N_im + d * N_im + m) =
                ntrain + d * ntrain + train_config;
        }
    }
    return training_channels;
}

bool GaussianProcessRegression::applyHssvdTrainingRowLatentVariance(
    const EigenMatrix& query_positions, Eigen::VectorXd& VarEG_R,
    double total_sigma2, const Eigen::VectorXd* observation_noise,
    std::vector<char>* replaced) const
{
    if (replaced) replaced->assign(static_cast<std::size_t>(VarEG_R.size()), 0);
    // Under the HS-SVD observation model K_r, latent training covariance is
    //   Sigma = eta2 I - eta2^2 (K_r + eta2 I)^{-1}
    // so every channel is in (0, eta2]. Dual variance uses the full dual
    // prior minus a rank-r projection and therefore leaves residual force
    // variance O(prior) even when the query is an exact training geometry.
    if (!(total_sigma2 > 0.0) || !std::isfinite(total_sigma2)) {
        return true;
    }

    const Eigen::VectorXi training_channels =
        hssvdTrainingChannelsForQueries(query_positions);
    if (training_channels.size() == 0 ||
        VarEG_R.size() != training_channels.size() ||
        (observation_noise && observation_noise->size() != VarEG_R.size())) {
        return true;
    }
    // The identity K - K (K + eta2 I)^-1 K = eta2 I - eta2^2 (K + eta2 I)^-1
    // holds only for the eta2 inside the inverse. The inverse diagonal is
    // formed with the condition-floored noise, so the identity uses it too;
    // the joint covariance applies the same noise to its mixed blocks.
    const double statistical_sigma2 =
        hssvd_basis_.conditionFlooredNoise(total_sigma2);
    if (!(statistical_sigma2 > 0.0) || !std::isfinite(statistical_sigma2)) {
        return true;
    }
    // Only the channels this query actually matched are read, so the
    // diagonal is formed for those rows rather than for every observation.
    // It carries the covariance complement weight, so the marginal equals
    // the diagonal of the joint training-row covariance.
    const Eigen::MatrixXd& psi = hssvd_basis_.leftSingularVectors();
    const Eigen::VectorXd& singular_values = hssvd_basis_.singularValues();
    if (psi.cols() != singular_values.size()) return true;
    const double complement_weight =
        hssvd_basis_.covarianceComplementWeight(statistical_sigma2);
    const Eigen::ArrayXd inverse_correction =
        (singular_values.array().square() + statistical_sigma2).inverse() -
        complement_weight;

    for (Eigen::Index query_channel = 0;
         query_channel < training_channels.size(); ++query_channel) {
        const Eigen::Index train_channel = training_channels(query_channel);
        if (train_channel < 0 || train_channel >= psi.rows()) continue;
        const bool stable = linalg::stablePosteriorVarianceEnabled();
        double q = 0.0;
        if (stable) {
            linalg::ExactSum accumulated;
            accumulated.add(complement_weight);
            const auto row = psi.row(train_channel);
            for (Eigen::Index mode = 0; mode < inverse_correction.size();
                 ++mode)
                accumulated.addTripleProduct(row(mode), row(mode),
                                             inverse_correction(mode));
            q = accumulated.value();
        } else {
            q = complement_weight +
                (psi.row(train_channel).array().square().transpose() *
                 inverse_correction)
                    .sum();
        }
        if (!std::isfinite(q)) {
            if (stable) return false;
            continue;
        }
        if (!(q > 0.0)) continue;
        double latent = 0.0;
        if (stable) {
            linalg::ExactSum accumulated;
            accumulated.add(statistical_sigma2);
            accumulated.addTripleProduct(-statistical_sigma2,
                                         statistical_sigma2, q);
            latent = accumulated.value();
            if (!linalg::acceptStablePosteriorVariance(latent,
                                                       statistical_sigma2))
                return false;
        } else {
            latent = statistical_sigma2 -
                     statistical_sigma2 * statistical_sigma2 * q;
            if (!std::isfinite(latent)) continue;
            if (latent < 0.0)
                latent = StableBasisND::floorLatentVariance(
                    latent,
                    hssvd_basis_.trainingRowLatentErrorBound(
                        train_channel, statistical_sigma2),
                    nullptr);
        }
        double written =
            latent +
            (observation_noise ? (*observation_noise)(query_channel) : 0.0);
        if (stable) {
            const double noise =
                observation_noise ? (*observation_noise)(query_channel) : 0.0;
            const double scale = statistical_sigma2 + std::max(0.0, noise);
            if (!linalg::acceptStablePosteriorVariance(written, scale))
                return false;
        }
        VarEG_R(query_channel) = written;
        if (replaced) (*replaced)[static_cast<std::size_t>(query_channel)] = 1;
    }
    return true;
}

void GaussianProcessRegression::applyHssvdTrainingRowLatentCovariance(
    const EigenMatrix& query_positions, EigenMatrix& covariance,
    double total_sigma2, std::vector<char>* replaced) const
{
    applyHssvdTrainingRowLatentCrossCovariance(
        query_positions, query_positions, covariance, total_sigma2, replaced);
}

void GaussianProcessRegression::applyHssvdTrainingRowLatentCrossCovariance(
    const EigenMatrix& left, const EigenMatrix& right, EigenMatrix& covariance,
    double total_sigma2, std::vector<char>* replaced_diagonal) const
{
    if (replaced_diagonal)
        replaced_diagonal->assign(static_cast<std::size_t>(std::min(
                                      covariance.rows(), covariance.cols())),
                                  0);
    if (!(total_sigma2 > 0.0) || !std::isfinite(total_sigma2)) {
        return;
    }
    const Eigen::VectorXi training_channels =
        hssvdTrainingChannelsForQueries(left);
    const Eigen::VectorXi right_channels =
        hssvdTrainingChannelsForQueries(right);
    if (training_channels.size() == 0 ||
        covariance.rows() != training_channels.size() ||
        covariance.cols() != right_channels.size()) {
        return;
    }

    const double factored_sigma2 =
        hssvd_basis_.conditionFlooredNoise(total_sigma2);
    const Eigen::MatrixXd& psi = hssvd_basis_.leftSingularVectors();
    const Eigen::VectorXd& singular_values = hssvd_basis_.singularValues();
    if (!(factored_sigma2 > 0.0) || !std::isfinite(factored_sigma2) ||
        psi.rows() != hssvd_basis_.numObs() ||
        psi.cols() != singular_values.size()) {
        return;
    }
    // The shifted spectrum comes from the latent singular values and the
    // floored nugget, as in noisyRangeSelfQuadratic, so the training blocks
    // and the query block subtract the same inverse.
    const Eigen::ArrayXd noisy_eigenvalues =
        singular_values.array().square() + factored_sigma2;
    if (noisy_eigenvalues.size() != psi.cols() ||
        !(noisy_eigenvalues > 0.0).all() ||
        !noisy_eigenvalues.isFinite().all()) {
        return;
    }
    const double complement_weight =
        hssvd_basis_.covarianceComplementWeight(factored_sigma2);
    const Eigen::ArrayXd inverse_correction =
        noisy_eigenvalues.inverse() - complement_weight;

    std::vector<Eigen::Index> matched_left, matched_right;
    for (Eigen::Index row = 0; row < training_channels.size(); ++row) {
        const Eigen::Index train_row = training_channels(row);
        if (train_row >= 0 && train_row < psi.rows())
            matched_left.push_back(row);
    }
    for (Eigen::Index col = 0; col < right_channels.size(); ++col) {
        const Eigen::Index train_col = right_channels(col);
        if (train_col >= 0 && train_col < psi.rows())
            matched_right.push_back(col);
    }
    if (matched_left.empty() && matched_right.empty()) return;

    // C(X,q | y) = eta^2 (K(X,X)+eta^2 I)^-1 K(X,q).
    // A training self block and its mixed blocks must use the same
    // statistical inverse; replacing only the self block can violate
    // the covariance Cauchy-Schwarz inequality. The query block subtracts
    // K(q,X) (K + f I)^-1 K(X,q) with the condition-floored noise f, and
    // K - K (K + f I)^-1 K = f I - f^2 (K + f I)^-1, so every training
    // block carries f as its prefactor. A raw eta^2 < f against the
    // floored inverse describes a different posterior, whose mixed blocks
    // exceed the Cauchy-Schwarz bound once a rank-deficient basis raises f.
    const double statistical_sigma2 = factored_sigma2;
    const auto inverse_cross = [&](const EigenMatrix& positions) {
        EigenMatrix cross;
        if (!assembleHssvdDualFullCrossCovariance(positions, cross, nullptr)) {
            EigenMatrix rows;
            Eigen::VectorXd indices;
            aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
                positions, rows, indices);
            evaluateCovarianceMatrix(R_matrix, rows, R_indices, indices, cross,
                                     true);
        }
        using WideMatrix =
            Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
        const WideMatrix basis = psi.cast<long double>();
        const WideMatrix projected =
            basis.transpose() * cross.cast<long double>();
        const WideMatrix residual =
            cross.cast<long double>() - basis * projected;
        WideMatrix action = basis *
                            noisy_eigenvalues.inverse()
                                .cast<long double>()
                                .matrix()
                                .asDiagonal() *
                            projected;
        action.noalias() +=
            static_cast<long double>(complement_weight) * residual;
        return action;
    };
    if (!matched_left.empty() &&
        matched_right.size() <
            static_cast<std::size_t>(right_channels.size())) {
        const auto action = inverse_cross(right);
        for (const auto row: matched_left)
            for (Eigen::Index col = 0; col < right_channels.size(); ++col)
                if (right_channels(col) < 0)
                    covariance(row, col) = static_cast<double>(
                        static_cast<long double>(statistical_sigma2) *
                        action(training_channels(row), col));
    }
    if (!matched_right.empty() &&
        matched_left.size() <
            static_cast<std::size_t>(training_channels.size())) {
        const auto action = inverse_cross(left);
        for (const auto col: matched_right)
            for (Eigen::Index row = 0; row < training_channels.size(); ++row)
                if (training_channels(row) < 0)
                    covariance(row, col) = static_cast<double>(
                        static_cast<long double>(statistical_sigma2) *
                        action(right_channels(col), row));
    }
    if (matched_left.empty() || matched_right.empty()) return;

    // Row selection preserves repeated training channels. The covariance
    // correction is Psi_L diag(inverse_correction) Psi_R^T.
    EigenMatrix weighted_left(matched_left.size(), psi.cols());
    EigenMatrix selected_right(matched_right.size(), psi.cols());
    for (Eigen::Index row = 0; row < weighted_left.rows(); ++row)
        weighted_left.row(row) =
            psi.row(training_channels(matched_left[row])).array() *
            inverse_correction.transpose();
    for (Eigen::Index col = 0; col < selected_right.rows(); ++col)
        selected_right.row(col) = psi.row(right_channels(matched_right[col]));
    const EigenMatrix correction = weighted_left * selected_right.transpose();
    const bool stable = linalg::stablePosteriorVarianceEnabled();

    for (Eigen::Index local_col = 0; local_col < correction.cols();
         ++local_col) {
        const Eigen::Index col = matched_right[local_col];
        const Eigen::Index train_col = right_channels(col);
        for (Eigen::Index local_row = 0; local_row < correction.rows();
             ++local_row) {
            const Eigen::Index row = matched_left[local_row];
            const Eigen::Index train_row = training_channels(row);
            double latent = 0.0;
            if (stable && train_row == train_col) {
                // The same exact accumulation as the diagonal identity, so a
                // marginal read from this block equals the one read from
                // applyHssvdTrainingRowLatentVariance. A value that is not
                // finite and nonnegative within roundoff is refused; there is
                // no binary64 subtraction and no floor behind it.
                linalg::ExactSum inverse_entry;
                inverse_entry.add(complement_weight);
                const auto basis_row = psi.row(train_row);
                for (Eigen::Index mode = 0; mode < inverse_correction.size();
                     ++mode)
                    inverse_entry.addTripleProduct(basis_row(mode),
                                                   basis_row(mode),
                                                   inverse_correction(mode));
                const double q = inverse_entry.value();
                linalg::ExactSum accumulated;
                accumulated.add(statistical_sigma2);
                accumulated.addTripleProduct(-statistical_sigma2,
                                             statistical_sigma2, q);
                latent = accumulated.value();
                if (!linalg::acceptStablePosteriorVariance(latent,
                                                           statistical_sigma2))
                    throw linalg::StableVarianceError(
                        "stable posterior covariance: the training-row "
                        "identity failed");
            } else {
                double inverse_entry =
                    train_row == train_col ? complement_weight : 0.0;
                inverse_entry += correction(local_row, local_col);
                latent =
                    (train_row == train_col ? statistical_sigma2 : 0.0) -
                    statistical_sigma2 * statistical_sigma2 * inverse_entry;
                if (!std::isfinite(latent)) continue;
                if (train_row == train_col && latent < 0.0)
                    latent = StableBasisND::floorLatentVariance(
                        latent,
                        hssvd_basis_.trainingRowLatentErrorBound(
                            train_row, statistical_sigma2),
                        nullptr);
            }
            covariance(row, col) = latent;
            if (replaced_diagonal && row == col)
                (*replaced_diagonal)[static_cast<std::size_t>(row)] = 1;
        }
    }
}

void GaussianProcessRegression::calculateVarianceHssvd(Observation& image1)
{
    const Eigen::Index N_im = image1.R.rows();
    const Eigen::Index D = image1.R.cols();
    if (N_im <= 0 || D <= 0 || R_matrix.rows() <= 0 ||
        R_indices.size() != R_matrix.rows() || hssvd_basis_.rank() <= 0) {
        fillConservativeVariance(image1);
        return;
    }

    if (hssvd_dual_kernel_) {
        EigenMatrix Kstar;
        Eigen::VectorXd prior_diag;
        if (assembleHssvdDualFullCrossCovariance(image1.R, Kstar,
                                                 &prior_diag) &&
            Kstar.rows() == hssvd_basis_.numObs() &&
            Kstar.cols() == N_im * (D + 1) &&
            prior_diag.size() == Kstar.cols()) {
            Eigen::VectorXd observation_noise =
                Eigen::VectorXd::Zero(prior_diag.size());
            {
                EigenMatrix query_rows;
                Eigen::VectorXd query_ind;
                aux::AuxiliaryFunctionality aux_layout;
                aux_layout.assembleMatrixOfRepetitiveCoordinates(
                    image1.R, query_rows, query_ind);
                if (query_rows.rows() == prior_diag.size()) {
                    priorFromKernelDiagonal(query_rows, observation_noise);
                    prior_diag += observation_noise;
                }
            }
            const double total_sigma2 = totalPosteriorNoiseVariance();
            // The allowance tracks the diagonal that is cancelled, which
            // already includes observation noise when that noise was added.
            const Eigen::VectorXd& signal = prior_diag;
            Eigen::VectorXd VarEG_R;
            bool ready = false;
            std::vector<char> replaced;
            if (linalg::stablePosteriorVarianceEnabled()) {
                stableRangePosteriorDiagonal(hssvd_basis_, Kstar, prior_diag,
                                             signal, N_im, total_sigma2,
                                             VarEG_R);
                ready = true;
            } else {
                const Eigen::VectorXd projected =
                    rangeSelfQuadraticByChannelBlock(hssvd_basis_, Kstar, N_im,
                                                     total_sigma2);
                if (projected.size() == Kstar.cols() && projected.allFinite()) {
                    VarEG_R = prior_diag - projected;
                    ready = true;
                }
            }
            if (ready) {
                // The latent training-row formula replaces the Schur value of
                // the channels it matches, so it runs first; the certified
                // floor then sees, and counts, only the entries that remain.
                if (!applyHssvdTrainingRowLatentVariance(
                        image1.R, VarEG_R, total_sigma2, &observation_noise,
                        &replaced))
                    throw linalg::StableVarianceError(
                        "stable posterior variance is not finite and "
                        "nonnegative");
                if (linalg::stablePosteriorVarianceEnabled())
                    for (Eigen::Index channel = 0; channel < VarEG_R.size();
                         ++channel)
                        if (!replaced[static_cast<std::size_t>(channel)])
                            linalg::requireStablePosteriorVariance(
                                VarEG_R(channel), signal(channel));
                if (!linalg::stablePosteriorVarianceEnabled())
                    hssvd_basis_.floorCertifiedSchurDiagonal(
                        Kstar, prior_diag, total_sigma2, VarEG_R, &replaced);

                // LOO calibration factor rescales the REPORTED variance only
                // (see hssvd_variance_calibration_factor_); the threshold
                // that gates against it must stay in the model's own units.
                scaleTrainingVarianceToPhysical(VarEG_R);
                image1.E.resize(1, N_im);
                image1.E =
                    Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), N_im);
                image1.G.resize(N_im, D);
                image1.G = Eigen::Map<const Eigen::Matrix<
                    double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>>(
                    VarEG_R.data() + N_im, N_im, D);
                return;
            }
        }
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);
    if (R_mod.rows() != N_im * (D + 1) || R_mod_ind.size() != R_mod.rows()) {
        fillConservativeVariance(image1);
        return;
    }

    EigenMatrix Kstar;
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, Kstar,
                             /*serial_per_rank=*/true);
    if (Kstar.rows() != hssvd_basis_.numObs() || Kstar.cols() != R_mod.rows()) {
        fillConservativeVariance(image1);
        return;
    }

    Eigen::VectorXd prior_diag = observationKernelDiagonal(image1.R);
    if (prior_diag.size() != R_mod.rows()) {
        fillConservativeVariance(image1);
        return;
    }

    const double total_sigma2 = totalPosteriorNoiseVariance();
    // R_mod is dim-major, so its first N_im rows are the energy channels.
    Eigen::VectorXd projected;
    if (!linalg::stablePosteriorVarianceEnabled()) {
        projected = rangeSelfQuadraticByChannelBlock(hssvd_basis_, Kstar, N_im,
                                                     total_sigma2);
        if (projected.size() != R_mod.rows()) {
            fillConservativeVariance(image1);
            return;
        }
    }

    Eigen::VectorXd observation_noise =
        Eigen::VectorXd::Zero(prior_diag.size());
    priorFromKernelDiagonal(R_mod, observation_noise);
    prior_diag += observation_noise;
    // The allowance tracks the diagonal that is cancelled, which already
    // includes observation noise.
    const Eigen::VectorXd& signal = prior_diag;
    Eigen::VectorXd VarEG_R;
    if (linalg::stablePosteriorVarianceEnabled()) {
        stableRangePosteriorDiagonal(hssvd_basis_, Kstar, prior_diag, signal,
                                     N_im, total_sigma2, VarEG_R);
    } else {
        VarEG_R = prior_diag - projected;
    }
    std::vector<char> replaced;
    if (!applyHssvdTrainingRowLatentVariance(image1.R, VarEG_R, total_sigma2,
                                             &observation_noise, &replaced))
        throw linalg::StableVarianceError(
            "stable posterior variance is not finite and nonnegative");
    if (linalg::stablePosteriorVarianceEnabled())
        for (Eigen::Index channel = 0; channel < VarEG_R.size(); ++channel)
            if (!replaced[static_cast<std::size_t>(channel)])
                linalg::requireStablePosteriorVariance(VarEG_R(channel),
                                                       signal(channel));
    if (!linalg::stablePosteriorVarianceEnabled())
        hssvd_basis_.floorCertifiedSchurDiagonal(
            Kstar, prior_diag, total_sigma2, VarEG_R, &replaced);

    // LOO calibration factor rescales the REPORTED variance only (see
    // hssvd_variance_calibration_factor_); the threshold that gates against
    // it must stay in the model's own units.
    scaleTrainingVarianceToPhysical(VarEG_R);

    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), N_im);
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + N_im, N_im, D);
}

void GaussianProcessRegression::scaleTrainingVarianceToPhysical(
    Eigen::Ref<Eigen::VectorXd> variance) const
{
    const double y_scale = y_scale_;
    const double calibration = hssvd_variance_calibration_factor_;
    if (!std::isfinite(y_scale) || !(y_scale > 0.0))
        throw std::domain_error(
            "training variance scaling needs a finite positive output scale");
    if (!std::isfinite(calibration) || !(calibration > 0.0))
        throw std::domain_error(
            "training variance scaling needs a finite positive calibration "
            "factor");
    const double factor = y_scale * y_scale * calibration;
    const bool normal_factor =
        std::isfinite(factor) && factor >= std::numeric_limits<double>::min();
    for (Eigen::Index i = 0; i < variance.size(); ++i) {
        const double value = variance(i);
        if (std::isinf(value) && value > 0.0) continue;
        variance(i) = normal_factor ? value * factor
                                    : value * y_scale * y_scale * calibration;
    }
}

bool GaussianProcessRegression::assembleHssvdDualCrossCovariance(
    const EigenMatrix& positions, EigenMatrix& Kstar,
    Eigen::VectorXd* prior_diag, bool energy_only) const
{
    Kstar.resize(0, 0);
    if (prior_diag != nullptr) prior_diag->resize(0);
    if ((!hssvd_dual_kernel_ && !descriptor_predictor_ready_) ||
        sexpat_cov_func == nullptr || positions.cols() <= 0 ||
        hssvd_train_qtil_.rows() <= 0 || hssvd_l_feat_.size() <= 0 ||
        hssvd_mean_feat_.size() != hssvd_l_feat_.size())
        return false;

    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index nquery = positions.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    const Eigen::Index dof = positions.cols();
    const Eigen::Index repeat = dof + 1;
    if (nquery <= 0 || R_matrix.rows() != ntrain * repeat ||
        R_indices.size() != R_matrix.rows() ||
        static_cast<Eigen::Index>(hssvd_train_jtil_.size()) != ntrain)
        return false;

    Eigen::MatrixXd query_qtil(nquery, dfeat);
    std::vector<Eigen::MatrixXd> query_jtil(static_cast<std::size_t>(nquery));
    for (Eigen::Index m = 0; m < nquery; ++m) {
        Coord xr = positions.row(m);
        Eigen::VectorXd q;
        EigenMatrix J;
        InverseDistanceDescriptor::computeWithJacobian(
            xr, sexpat_cov_func->getConfInfo(), q, J,
            sexpat_cov_func->farFieldRadius());
        if (q.size() != dfeat || J.rows() != dfeat || J.cols() != dof) {
            Kstar.resize(0, 0);
            if (prior_diag != nullptr) prior_diag->resize(0);
            return false;
        }
        for (Eigen::Index k = 0; k < dfeat; ++k) {
            if (!(hssvd_l_feat_(k) > 0.0)) {
                Kstar.resize(0, 0);
                if (prior_diag != nullptr) prior_diag->resize(0);
                return false;
            }
            query_qtil(m, k) = (q(k) - hssvd_mean_feat_(k)) / hssvd_l_feat_(k);
            J.row(k) /= hssvd_l_feat_(k);
        }
        query_jtil[static_cast<std::size_t>(m)] = J;
    }

    const double magn = sexpat_cov_func->getMagnSigma2();
    const double const_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    // The query side carries one energy column per configuration and,
    // unless energy_only, dof gradient columns; the training side always
    // carries every joint row so the projection sees the whole model.
    const Eigen::Index query_cols = energy_only ? nquery : nquery * repeat;
    Kstar = EigenMatrix::Zero(ntrain * repeat, query_cols);

    if (prior_diag != nullptr) {
        prior_diag->resize(query_cols);
        prior_diag->head(nquery).setConstant(const_sigma2 + magn);
        for (Eigen::Index d = 0; d < dof && !energy_only; ++d) {
            for (Eigen::Index m = 0; m < nquery; ++m) {
                const Eigen::MatrixXd& Jq =
                    query_jtil[static_cast<std::size_t>(m)];
                (*prior_diag)(nquery + d * nquery + m) =
                    2.0 * magn * Jq.col(d).squaredNorm();
            }
        }
    }

    for (Eigen::Index m = 0; m < nquery; ++m) {
        const Eigen::MatrixXd& Jq = query_jtil[static_cast<std::size_t>(m)];
        for (Eigen::Index i = 0; i < ntrain; ++i) {
            const Eigen::MatrixXd& Ji =
                hssvd_train_jtil_[static_cast<std::size_t>(i)];
            if (Ji.rows() != dfeat || Ji.cols() != dof) {
                Kstar.resize(0, 0);
                if (prior_diag != nullptr) prior_diag->resize(0);
                return false;
            }

            const Eigen::RowVectorXd r =
                hssvd_train_qtil_.row(i) - query_qtil.row(m);
            const double k = magn * rgsafemath_exp_scalar(-r.squaredNorm());
            const Eigen::VectorXd train_proj = Ji.transpose() * r.transpose();
            Kstar(i, m) = const_sigma2 + k;
            for (Eigen::Index c = 0; c < dof; ++c) {
                Kstar(ntrain + c * ntrain + i, m) = -2.0 * k * train_proj(c);
            }
            if (energy_only) continue;
            const Eigen::VectorXd query_proj = Jq.transpose() * r.transpose();
            const Eigen::MatrixXd jac_cross = Ji.transpose() * Jq;
            for (Eigen::Index d = 0; d < dof; ++d)
                Kstar(i, nquery + d * nquery + m) = 2.0 * k * query_proj(d);

            for (Eigen::Index c = 0; c < dof; ++c) {
                const Eigen::Index row = ntrain + c * ntrain + i;
                for (Eigen::Index d = 0; d < dof; ++d) {
                    Kstar(row, nquery + d * nquery + m) =
                        k * (2.0 * jac_cross(c, d) -
                             4.0 * train_proj(c) * query_proj(d));
                }
            }
        }
    }
    return Kstar.allFinite() &&
           (prior_diag == nullptr || prior_diag->allFinite());
}

void GaussianProcessRegression::calculateVarianceHssvdDual(Observation& image1)
{
    calculateVarianceHssvd(image1);
}

/**
 * @brief Emit a one-shot cond(Psi) validation line for the active HS-SVD basis.
 *
 * The stable basis is owned by refreshFullDataPosteriorHssvd(); this diagnostic
 * only reports the conditioning of that active posterior state.
 */
void GaussianProcessRegression::maybeDiagnoseHssvd()
{
    if (!use_hssvd_backend_) return;
    static bool printed = false;
    if (printed) return;  // the validation line is one-shot only
    printed = true;
    if (!hssvd_basis_valid_) {
        std::fprintf(stderr,
                     "[hssvd] stable-basis mapping unavailable; Cholesky\n");
        return;
    }
    // Only the dual-kernel path reaches this line, and that basis keeps no
    // Mercer modes, so numBasis() would print a 0 that reads as the rank.
    const Eigen::VectorXd& sr = hssvd_basis_.singularValues();
    const double eig_kept_min =
        sr.size() > 0 ? sr(sr.size() - 1) * sr(sr.size() - 1) : 0.0;
    std::fprintf(stderr,
                 "[hssvd] dual-kernel rank=%d of nobs=%lld cond(Psi)=%.6f"
                 " eig_kept_min=%.6e eig_dropped_max=%.6e\n",
                 hssvd_basis_.rank(),
                 static_cast<long long>(hssvd_basis_.numObs()),
                 hssvd_basis_.conditionNumber(), eig_kept_min,
                 hssvd_basis_.droppedEigenvalueMax());
}

void GaussianProcessRegression::extendTrainingInverseDiagonal(
    Eigen::Index old_order, Eigen::Index new_order)
{
    if (old_order <= 0 || new_order <= old_order ||
        training_inverse_diagonal_.size() != old_order) {
        training_inverse_diagonal_.resize(0);
        return;
    }
    const Eigen::Index added = new_order - old_order;
    EigenMatrix columns = EigenMatrix::Zero(new_order, added);
    columns.bottomRows(added).setIdentity();
    const auto solver = trainingSolver();
    const EigenMatrix whitened = solver.whitenColumns(columns);
    const EigenMatrix precision_columns = solver.unwhitenColumns(whitened);
    // For K' = [A B; B^T D], Q = K'^-1[:, new] has blocks
    // [-A^-1 B S^-1; S^-1], where S = D - B^T A^-1 B = Ls Ls^T.
    // The old inverse diagonal gains the row norms of Q_old Ls.
    // The lower block of L'^-1 [0; I] is Ls^-1, so a small triangular
    // solve forms that product without storing either full inverse.
    EigenMatrix correction = precision_columns.topRows(old_order).transpose();
    whitened.bottomRows(added)
        .transpose()
        .template triangularView<Eigen::Upper>()
        .solveInPlace(correction);
    Eigen::VectorXd diagonal(new_order);
    diagonal.head(old_order) = training_inverse_diagonal_ +
                               correction.colwise().squaredNorm().transpose();
    diagonal.tail(added) = precision_columns.bottomRows(added).diagonal();
    if (!diagonal.allFinite() || (diagonal.array() <= 0.0).any()) {
        training_inverse_diagonal_.resize(0);
        return;
    }
    training_inverse_diagonal_ = std::move(diagonal);
    ++inverse_diagonal_appends_for_testing_;
}

#ifdef GPR_LINALG_SCALAPACK
bool GaussianProcessRegression::decomposeCovarianceMatrixScalapack(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    if (use_rigid_null_deflation_) {
        detail::validateRigidNullDeflationConfiguration(
            true, principled_nugget_, /*scalapack_backend=*/true);
    }
    auto& st = backend().distributed();
    const detail::ObservationChannelLayout channels(x_ind);
    const bool rectangular = channels.valid() &&
                             channels.rowsPerChannel() > 0 &&
                             hasTrainingPermutation();
    const Index_t obs_tile_size =
        static_cast<Index_t>(detail::storedObservationChannelCount(x_ind));
    st.initialize(static_cast<int>(obs_tile_size));
    const auto discard_factor = [&]() {
        training_inverse_diagonal_.resize(0);
        st.invalidate_L();
        st.invalidate_inv();
        scalapack_state_->training_cholesky_is_distributed = false;
        scalapack_state_->distributed_factor_signature.valid = false;
    };

    const int n = static_cast<int>(x.rows());
    if (report_level >= 2) {
        log_man << "ScaLAPACK decompose: start rows=" << n
                << " tile=" << obs_tile_size << " ranks=" << st.nprocs()
                << ".\n";
    }
    if (obs_tile_size <= 0 || n <= 0) {
        discard_factor();
        is_training_cov_matrix_evaluated = false;
        is_decomposed_succesfully = false;
        return false;
    }

    const Index_t n_obs =
        rectangular ? static_cast<Index_t>(n) / obs_tile_size : 0;

    const int local_rows = st.local_rows(n);
    const EigenMatrix x_tiled = permuteTrainingRows(x);
    const Eigen::VectorXd x_ind_tiled = permuteTrainingVector(x_ind);
    const Eigen::VectorXd constant_update = permuteTrainingVector(
        detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind));
    const Eigen::VectorXd tile_ind = x_ind_tiled.head(obs_tile_size);
    Eigen::VectorXd tile_uDdim;
    extractUniqueIndices(tile_ind, tile_uDdim);

    int desc[9];
    st.make_desc(n, n, desc);
    // pdpotrf and the equilibration index columns by desc[8]. That
    // leading dimension is 1 when this rank owns no rows, so a buffer
    // of local_rows * local_cols is empty and the call reads a null
    // pointer. Idle ranks still enter the factorization.
    const int leading = desc[8];

    auto owns_any_entry = [&](const int row_start, const Index_t row_count,
                              const int col_start, const Index_t col_count) {
        for (Index_t local_j = 0; local_j < col_count; ++local_j) {
            const int global_j = col_start + static_cast<int>(local_j);
            for (Index_t local_i = 0; local_i < row_count; ++local_i) {
                const int global_i = row_start + static_cast<int>(local_i);
                if (st.owns_global_entry(global_i, global_j)) return true;
            }
        }
        return false;
    };

    auto add_diagonal_shift = [&](std::vector<double>& cov_dist,
                                  const double shift) {
        if (shift == 0.0) return;
        for (int i = 0; i < n; ++i) {
            if (!st.owns_global_entry(i, i)) continue;
            const int local_row_start = st.local_index_for_global(
                i, st.block_size(), st.myrow(), st.nprow());
            const int local_col_start = st.local_index_for_global(
                i, st.block_size(), st.mycol(), st.npcol());
            cov_dist[static_cast<size_t>(local_row_start) +
                     static_cast<size_t>(local_col_start) * leading] += shift;
        }
    };

    auto diagonal_sum = [&](const std::vector<double>& cov_dist) {
        // Exact accumulation: the trace does not depend on which rank owns
        // a diagonal entry.
        linalg::ExactAccumulator<1> sum;
        for (int i = 0; i < n; ++i) {
            if (!st.owns_global_entry(i, i)) continue;
            const int local_row_start = st.local_index_for_global(
                i, st.block_size(), st.myrow(), st.nprow());
            const int local_col_start = st.local_index_for_global(
                i, st.block_size(), st.mycol(), st.npcol());
            sum.add(cov_dist[static_cast<size_t>(local_row_start) +
                             static_cast<size_t>(local_col_start) * leading]);
        }
        if (st.nprocs() > 1) backend().exact_sum_bcast(&sum, 1);
        return sum.value();
    };

    // Per-row likelihood variance over the leading ~rows~ design rows, in
    // the tiled layout; part of what the cached factor represents.
    const auto training_noise = [&](Eigen::Index rows) {
        if (!rectangular)
            return lik_gaussian->evaluateTrainingVariance(
                x_tiled.topRows(rows));
        Eigen::VectorXd noise(rows);
        for (Eigen::Index start = 0; start + obs_tile_size <= rows;
             start += obs_tile_size)
            noise.segment(start, obs_tile_size) =
                lik_gaussian->evaluateTrainingVariance(
                    x_tiled.middleRows(start, obs_tile_size));
        return noise;
    };

    // Targets do not change the covariance. Keep its factor and inverse
    // diagonal when every input represented by the owned factor agrees.
    const auto can_reuse_factor = [&]() {
        const auto& signature = scalapack_state_->distributed_factor_signature;
        if (!rectangular || !signature.valid || use_correction_ ||
            lik_gaussian == nullptr || sexpat_cov_func == nullptr ||
            sexpat_cov_func->usesManifoldChart() ||
            sexpat_cov_func->usesGeodesicHeatKernel() ||
            !st.cached_L_owned_by(this) || st.cached_n() != n ||
            signature.rows.rows() != n ||
            signature.rows.cols() != x_tiled.cols() ||
            signature.indices.size() != n || signature.constant.size() != n ||
            signature.noise.size() != n ||
            signature.configured_jitter != jitter_sigma2 ||
            signature.nugget_coefficient != kernelNuggetCoefficient(n) ||
            !detail::sameSexpatGeometry(
                signature.kernel_configuration, sexpat_cov_func->getConfInfo(),
                signature.far_field_radius, sexpat_cov_func->farFieldRadius()))
            return false;
        return (signature.rows.array() == x_tiled.array()).all() &&
               (signature.indices.array() == x_ind_tiled.array()).all() &&
               (signature.constant.array() == constant_update.array()).all() &&
               signature.theta == sexpat_cov_func->combineParameters() &&
               signature.noise == training_noise(n);
    };
    int reuse_factor = can_reuse_factor() ? 1 : 0;
    if (st.nprocs() > 1)
        MPI_Allreduce(MPI_IN_PLACE, &reuse_factor, 1, MPI_INT, MPI_MIN,
                      st.world_comm());
    if (reuse_factor != 0) {
        C.resize(0, 0);
        is_training_cov_matrix_evaluated = true;
        scalapack_state_->training_cholesky_is_distributed = true;
        return true;
    }

    auto build_distributed_covariance = [&](Index_t first_obs) {
        std::vector<double> cov_dist(
            static_cast<std::size_t>(leading) *
                static_cast<std::size_t>(st.local_cols(n)),
            0.0);
        // A rank with no local columns still passes a pointer into
        // pdpotrf. One zero entry keeps that pointer non-null.
        if (cov_dist.empty()) cov_dist.resize(1, 0.0);
        if (!rectangular) {
            EigenMatrix covariance;
            evaluateTrainingCovarianceMatrix(x, x_ind, covariance,
                                             /*serial_per_rank=*/true,
                                             /*include_constant=*/false);
            if (hasTrainingPermutation())
                covariance =
                    permuteSymmetricMatrix(covariance, training_permutation_);
            for (int column = 0; column < n; ++column)
                for (int row = column; row < n; ++row) {
                    if (!st.owns_global_entry(row, column)) continue;
                    const int local_row = st.local_index_for_global(
                        row, st.block_size(), st.myrow(), st.nprow());
                    const int local_column = st.local_index_for_global(
                        column, st.block_size(), st.mycol(), st.npcol());
                    cov_dist[local_row +
                             static_cast<std::size_t>(local_column) * leading] =
                        covariance(row, column);
                }
            return cov_dist;
        }
        ScopedPhaseTimer assembly_timer(PhaseTimers::assembly_seconds);
        pairlocal::TiledLayoutSource tiles;
        if (use_pair_local_tiles_ && !sexpat_cov_func->usesManifoldChart() &&
            !sexpat_cov_func->usesGeodesicHeatKernel())
            (void)tiles.prepare(sexpat_cov_func->getConfInfo(),
                                sexpat_cov_func->combineParameters(), x_tiled,
                                obs_tile_size, tile_ind);

        const bool aligned = st.block_size() == obs_tile_size;
        const auto scatter_tile = [&](Index_t obs_i, Index_t obs_j,
                                      const EigenMatrix& tile_cov) {
            const int row_start = static_cast<int>(obs_i * obs_tile_size);
            const int col_start = static_cast<int>(obs_j * obs_tile_size);
            if (aligned) {
                const int dist_i = st.local_index_for_global(
                    row_start, st.block_size(), st.myrow(), st.nprow());
                const int dist_j = st.local_index_for_global(
                    col_start, st.block_size(), st.mycol(), st.npcol());
                Eigen::Map<EigenMatrix, 0, Eigen::OuterStride<>> target(
                    cov_dist.data() + static_cast<size_t>(dist_i) +
                        static_cast<size_t>(dist_j) * leading,
                    obs_tile_size, obs_tile_size,
                    Eigen::OuterStride<>(leading));
                target = tile_cov;
                return;
            }
            for (Index_t local_j = 0; local_j < obs_tile_size; ++local_j) {
                const int global_j = col_start + static_cast<int>(local_j);
                for (Index_t local_i = 0; local_i < obs_tile_size; ++local_i) {
                    const int global_i = row_start + static_cast<int>(local_i);
                    if (!st.owns_global_entry(global_i, global_j)) continue;
                    const int dist_i = st.local_index_for_global(
                        global_i, st.block_size(), st.myrow(), st.nprow());
                    const int dist_j = st.local_index_for_global(
                        global_j, st.block_size(), st.mycol(), st.npcol());
                    cov_dist[static_cast<size_t>(dist_i) +
                             static_cast<size_t>(dist_j) * leading] =
                        tile_cov(local_i, local_j);
                }
            }
        };

        const int thread_budget =
            std::max(1, std::max(backend().local().concurrency(),
                                 linalg::tileThreadCount().load()));
        if (tiles.ready() && thread_budget > 1) {
            std::vector<std::pair<Index_t, Index_t>> owned_tiles;
            for (Index_t obs_i = first_obs; obs_i < n_obs; ++obs_i) {
                const int row_start = static_cast<int>(obs_i * obs_tile_size);
                for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                    const int col_start =
                        static_cast<int>(obs_j * obs_tile_size);
                    if (aligned ? !st.owns_global_entry(row_start, col_start)
                                : !owns_any_entry(row_start, obs_tile_size,
                                                  col_start, obs_tile_size))
                        continue;
                    owned_tiles.emplace_back(obs_i, obs_j);
                }
            }
            const Eigen::VectorXd noise_tiled =
                lik_gaussian->evaluateTrainingVariance(x_tiled);
            const std::size_t workers = std::min(
                owned_tiles.size(), static_cast<std::size_t>(thread_budget));
            const auto run_worker = [&](long worker) {
                pairlocal::TileEvaluator evaluator = tiles.makeEvaluator();
                EigenMatrix tile_cov(obs_tile_size, obs_tile_size);
                EigenMatrix tile_temp;
                EigenMatrix scratch;
                for (std::size_t k = static_cast<std::size_t>(worker);
                     k < owned_tiles.size(); k += workers) {
                    const auto [obs_i, obs_j] = owned_tiles[k];
                    tiles.tileWith(obs_i, obs_j, evaluator, scratch, tile_temp);
                    tile_cov.setZero();
                    tile_cov.noalias() += tile_temp;
                    if (obs_i == obs_j) {
                        applyKernelNugget(tile_cov, n);
                        detail::addSeparatedConstantNugget(
                            const_cov_fun.get(), tile_ind,
                            kernelNuggetCoefficient(n), tile_cov);
                        tile_cov.diagonal() += noise_tiled.segment(
                            obs_i * obs_tile_size, obs_tile_size);
                    }
                    scatter_tile(obs_i, obs_j, tile_cov);
                }
            };
            if (workers > 1) {
                const linalg::ScopedSerialProducts serial_products;
                linalg::TilePool::instance().runWith(static_cast<int>(workers),
                                                     static_cast<long>(workers),
                                                     run_worker);
            } else if (workers == 1) {
                run_worker(0);
            }
            return cov_dist;
        }

        EigenMatrix tile_cov;
        EigenMatrix tile_temp;
        for (Index_t obs_i = first_obs; obs_i < n_obs; ++obs_i) {
            const int row_start = static_cast<int>(obs_i * obs_tile_size);
            const EigenMatrix x_tile_i =
                x_tiled.middleRows(row_start, obs_tile_size);

            for (Index_t obs_j = 0; obs_j <= obs_i; ++obs_j) {
                const int col_start = static_cast<int>(obs_j * obs_tile_size);
                if (aligned ? !st.owns_global_entry(row_start, col_start)
                            : !owns_any_entry(row_start, obs_tile_size,
                                              col_start, obs_tile_size))
                    continue;

                const EigenMatrix x_tile_j =
                    x_tiled.middleRows(col_start, obs_tile_size);
                tile_cov.resize(obs_tile_size, obs_tile_size);
                tile_cov.setZero();

                if (tiles.ready()) {
                    tiles.tile(obs_i, obs_j, tile_temp);
                } else {
                    applyCrossCovarianceFunction(
                        x_tile_i, x_tile_j, tile_ind, tile_uDdim, tile_ind,
                        tile_uDdim, *sexpat_cov_func, tile_temp, false);
                }
                tile_cov.noalias() += tile_temp;

                if (obs_i == obs_j) {
                    applyKernelNugget(tile_cov, n);
                    detail::addSeparatedConstantNugget(
                        const_cov_fun.get(), tile_ind,
                        kernelNuggetCoefficient(n), tile_cov);
                    tile_cov.diagonal() +=
                        lik_gaussian->evaluateTrainingVariance(x_tile_i);
                }
                scatter_tile(obs_i, obs_j, tile_cov);
            }
        }

        return cov_dist;
    };

    const auto local_offset = [&](int i, int j) {
        const int row = st.local_index_for_global(
            i, st.block_size(), st.myrow(), st.nprow());
        const int col = st.local_index_for_global(
            j, st.block_size(), st.mycol(), st.npcol());
        return static_cast<std::size_t>(row) +
               static_cast<std::size_t>(col) * leading;
    };
    const auto reference_column = [&](const std::vector<double>& matrix,
                                      int keep) {
        Eigen::VectorXd result = Eigen::VectorXd::Zero(n);
        if (keep > 0)
            result.head(keep) = scalapack_state_->distributed_factor_signature
                                    .reference_column.head(keep);
        for (int i = keep; i < n; ++i)
            if (st.owns_global_entry(i, 0))
                result(i) = matrix[local_offset(i, 0)];
        return result;
    };
    const auto factor_with_prior = [&](std::vector<double> matrix) {
        return backend().cholesky_distributed(std::move(matrix), desc, n, L) &&
               backend().cholesky_rank_update(L, constant_update);
    };

    // Rows appended to a design the cached factor already represents
    // extend that factor: with K' = [K B^T; B C] and K = L L^T,
    // L' = [L 0; L21 L22] with L21 = B L^-T (one triangular solve,
    // O(n^2 k)), L22 L22^T = C - L21 L21^T (O(n k^2 + k^3)). The new
    // rows use the fixed jitter of the prefix. A count-dependent nugget
    // requires a full rebuild.
    auto attempt_append = [&]() -> bool {
        auto& signature = scalapack_state_->distributed_factor_signature;
        int n_old = 0;
        const auto append_ready = [&]() {
            const double nugget = kernelNuggetCoefficient(n);
            if (!rectangular || !signature.valid || use_correction_ ||
                (principled_nugget_ && !principledNuggetFrozen()) ||
                signature.nugget_coefficient != nugget ||
                lik_gaussian == nullptr ||
                sexpat_cov_func->usesManifoldChart() ||
                sexpat_cov_func->usesGeodesicHeatKernel() ||
                signature.configured_jitter != jitter_sigma2 ||
                !detail::sameSexpatGeometry(signature.kernel_configuration,
                                            sexpat_cov_func->getConfInfo(),
                                            signature.far_field_radius,
                                            sexpat_cov_func->farFieldRadius()))
                return false;
            n_old = static_cast<int>(signature.rows.rows());
            if (n_old <= 0 || n <= n_old || (n - n_old) % obs_tile_size != 0)
                return false;
            if (signature.reference_column.size() != n_old ||
                n == std::numeric_limits<int>::max() ||
                (constant_update(0) == 0.0 && !constant_update.isZero(0.0)))
                return false;
            if (!st.cached_L_owned_by(this) || st.cached_n() != n_old)
                return false;
            if (signature.rows.cols() != x_tiled.cols() ||
                !(x_tiled.topRows(n_old).array() == signature.rows.array())
                     .all())
                return false;
            if (signature.indices.size() != n_old ||
                !(x_ind_tiled.head(n_old).array() == signature.indices.array())
                     .all())
                return false;
            if (signature.constant.size() != n_old ||
                !(constant_update.head(n_old).array() ==
                  signature.constant.array())
                     .all())
                return false;
            if (signature.theta.size() == 0 ||
                signature.theta != sexpat_cov_func->combineParameters())
                return false;
            const Eigen::VectorXd noise_now = training_noise(n_old);
            if (signature.noise.size() != n_old ||
                !(noise_now.array() == signature.noise.array()).all())
                return false;
            return true;
        };
        // Same rule as the reuse decision above. A rank that leaves
        // before the others skips Cpdgemr2d, pdtrsm, pdpotrf and the
        // distributed triangular solves in extendTrainingInverseDiagonal.
        int append_factor = append_ready() ? 1 : 0;
        if (st.nprocs() > 1)
            MPI_Allreduce(MPI_IN_PLACE, &append_factor, 1, MPI_INT, MPI_MIN,
                          st.world_comm());
        if (append_factor == 0) return false;
        int n_old_min = n_old;
        int n_old_max = n_old;
        if (st.nprocs() > 1) {
            MPI_Allreduce(MPI_IN_PLACE, &n_old_min, 1, MPI_INT, MPI_MIN,
                          st.world_comm());
            MPI_Allreduce(MPI_IN_PLACE, &n_old_max, 1, MPI_INT, MPI_MAX,
                          st.world_comm());
        }
        if (n_old_min != n_old_max) return false;
        auto snapshot = st.take_cached_L(this);
        int snapshot_ok = snapshot.valid() ? 1 : 0;
        if (st.nprocs() > 1)
            MPI_Allreduce(MPI_IN_PLACE, &snapshot_ok, 1, MPI_INT, MPI_MIN,
                          st.world_comm());
        if (snapshot_ok == 0) {
            if (snapshot.valid())
                (void)st.restore_cached_L(std::move(snapshot), this);
            return false;
        }
        // A rejected border has to leave the factor that was taken
        // above. Commit stays false until the new factor, its signature
        // and the inverse-diagonal update have all been stored, so a
        // false return or a throw from require_lp64 restores it.
        struct FactorRestore {
            linalg::DistributedState& state;
            linalg::DistributedState::CholeskyFactorSnapshot& snapshot;
            const GaussianProcessRegression* owner;
            bool commit = false;
            ~FactorRestore()
            {
                if (!commit && snapshot.valid())
                    (void)state.restore_cached_L(std::move(snapshot), owner);
            }
        } factor_restore{st, snapshot, this, false};
        // take_cached_L moved the buffer into the snapshot. Releasing
        // the empty cache drops the transpose and the inverse copy.
        st.invalidate_L();
        st.invalidate_inv();
        if (snapshot.values.empty()) snapshot.values.resize(1, 0.0);
        const int k = n - n_old;
        // The tile kernels extend a factor from a tile boundary. When the
        // old order ends inside a computation tile, the rows of that tile
        // are rebuilt from the covariance and factored with the new rows;
        // the factor of the leading n_keep rows and columns is kept.
        const int n_keep = n_old / desc[4] * desc[4];
        const Index_t first_obs = static_cast<Index_t>(n_keep) / obs_tile_size;
        std::vector<double> factor = build_distributed_covariance(first_obs);
        if (factor.empty()) factor.resize(1, 0.0);
        ++distributed_training_covariance_assemblies_for_testing_;
        const double shift = jitter_sigma2 + signature.jitter;
        add_diagonal_shift(factor, shift);
        auto reference = reference_column(factor, n_keep);
        ScopedPhaseTimer cholesky_timer(PhaseTimers::cholesky_seconds);
        const int* old_desc = snapshot.descriptor.data();
        if (old_desc[1] == desc[1] && old_desc[4] == desc[4] &&
            old_desc[5] == desc[5] && old_desc[6] == desc[6] &&
            old_desc[7] == desc[7]) {
            // Same grid and blocking: a global entry keeps its local
            // position, so the old factor moves column by column with
            // offsets in std::size_t. Cpdgemr2d forms LP64 offsets and
            // cannot reach past 2^31 - 1 local entries.
            const int old_rows = st.local_rows(n_keep);
            const int old_cols = st.local_cols(n_keep);
            for (int column = 0; column < old_cols && old_rows > 0; ++column)
                std::copy_n(
                    snapshot.values.data() +
                        static_cast<std::size_t>(column) * old_desc[8],
                    old_rows,
                    factor.data() + static_cast<std::size_t>(column) * desc[8]);
        } else if (n_keep > 0) {
            st.require_lp64(old_desc, "Cpdgemr2d");
            st.require_lp64(desc, "Cpdgemr2d");
            Cpdgemr2d(n_keep, n_keep, snapshot.values.data(), 1, 1, old_desc,
                      factor.data(), 1, 1, desc, st.context());
        }
        if (n_keep == 0) {
            // The only old tile is still growing. Factor it at the scale
            // of the signal and apply the constant by the same rotations
            // as a fresh fit.
            if (!factor_with_prior(std::move(factor))) return false;
        } else {
            // Replace each new energy E_i by E_i - E_0. The constant
            // cancels algebraically in this border, before a large prior
            // can round away the signal or the likelihood noise. Each
            // reference entry and the first pivot have a single owner.
            Eigen::VectorXd column(n + 1);
            column.head(n) = reference;
            column(n) = st.owns_global_entry(0, 0) ? factor[0] : 0.0;
            backend().ordered_sum_bcast(column.data(), n + 1);
            for (int i = n_keep; i < n; ++i) {
                const bool energy_i = constant_update(i) != 0.0;
                for (int j = 0; j <= i; ++j) {
                    const bool energy_j = j >= n_keep && constant_update(j) != 0.0;
                    if ((!energy_i && !energy_j) || !st.owns_global_entry(i, j))
                        continue;
                    double& entry = factor[local_offset(i, j)];
                    entry = centeredEntry(entry, column, i, j, energy_i,
                                          energy_j);
                }
            }
            linalg::prepareDistributedTiles(st);
            if (!linalg::canonical::potrfLower(st, factor.data(), desc, n,
                                               n_keep))
                return false;
            // Undo the change of variables on the factor. Row zero of
            // the lower triangle has only its diagonal entry.
            for (int i = n_keep; i < n; ++i)
                if (constant_update(i) != 0.0 && st.owns_global_entry(i, 0))
                    factor[local_offset(i, 0)] += column(n);
            st.cache_L(std::move(factor), desc, n);
        }
        st.claim_cached_L(this);
        clearTrainingCholeskyFactor();
        extendTrainingInverseDiagonal(n_old, n);
        ++distributed_factor_appends_for_testing_;
        ++incremental_cholesky_updates_for_testing_;
        signature.reference_column = std::move(reference);
        signature.rows = x_tiled;
        signature.indices = x_ind_tiled;
        signature.constant = constant_update;
        signature.noise = training_noise(n);
        signature.observations = n_obs;
        if (report_level >= 2) {
            log_man << "ScaLAPACK decompose: appended " << k
                    << " rows to the cached factor of order " << n_old << ".\n";
        }
        factor_restore.commit = true;
        return true;
    };
    if (attempt_append()) {
        clearTrainingCholeskyFactor();
        C.resize(0, 0);
        is_training_cov_matrix_evaluated = true;
        scalapack_state_->training_cholesky_is_distributed = true;
        return true;
    }
    if (require_factor_append_) return false;
    discard_factor();

    const std::vector<double> base_covariance = build_distributed_covariance(0);
    ++distributed_training_covariance_assemblies_for_testing_;
    if (report_level >= 2) {
        log_man << "ScaLAPACK decompose: covariance assembled local_rows="
                << local_rows << " local_cols=" << st.local_cols(n) << ".\n";
    }

    auto attempt_factorization = [&](const double extra_jitter) {
        std::vector<double> trial = base_covariance;
        add_diagonal_shift(trial, jitter_sigma2 + extra_jitter);

        if (use_correction_) {
            const double K_sum =
                diagonal_sum(trial) + constant_update.squaredNorm();
            const double denom =
                1.0 / correction_eps_ - static_cast<double>(n) * n;
            if (std::abs(denom) > 1e-30) {
                const double corr = K_sum * K_sum / denom;
                add_diagonal_shift(trial, corr);
            }
        }

        if (report_level >= 2) {
            log_man << "ScaLAPACK decompose: cholesky start extra_jitter="
                    << extra_jitter << ".\n";
        }
        ++full_cholesky_factorizations_for_testing_;
        ScopedPhaseTimer cholesky_timer(PhaseTimers::cholesky_seconds);
        return factor_with_prior(std::move(trial));
    };

    const auto record_signature = [&](double extra_jitter) {
        auto& signature = scalapack_state_->distributed_factor_signature;
        signature.reference_column = reference_column(base_covariance, 0);
        if (st.owns_global_entry(0, 0))
            signature.reference_column(0) += jitter_sigma2 + extra_jitter;
        signature.rows = x_tiled;
        signature.indices = x_ind_tiled;
        signature.constant = constant_update;
        signature.noise =
            lik_gaussian != nullptr ? training_noise(n) : Eigen::VectorXd();
        signature.theta = sexpat_cov_func->combineParameters();
        signature.kernel_configuration = sexpat_cov_func->getConfInfo();
        signature.far_field_radius = sexpat_cov_func->farFieldRadius();
        signature.observations = n_obs;
        signature.configured_jitter = jitter_sigma2;
        signature.jitter = extra_jitter;
        signature.nugget_coefficient = kernelNuggetCoefficient(n);
        signature.valid = rectangular && !use_correction_ &&
                          lik_gaussian != nullptr &&
                          !sexpat_cov_func->usesManifoldChart() &&
                          !sexpat_cov_func->usesGeodesicHeatKernel();
    };
    if (attempt_factorization(0.0)) {
        st.claim_cached_L(this);
        record_signature(0.0);
        if (report_level >= 2) {
            log_man << "ScaLAPACK decompose: cholesky done extra_jitter=0.\n";
        }
        C.resize(0, 0);
        is_training_cov_matrix_evaluated = true;
        scalapack_state_->training_cholesky_is_distributed = true;
        return true;
    }

    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (attempt_factorization(rescue_jitter)) {
            st.claim_cached_L(this);
            record_signature(rescue_jitter);
            if (report_level >= 2) {
                log_man << "ScaLAPACK decompose: cholesky done extra_jitter="
                        << rescue_jitter << ".\n";
            }
            C.resize(0, 0);
            is_training_cov_matrix_evaluated = true;
            scalapack_state_->training_cholesky_is_distributed = true;
            return true;
        }
        rescue_jitter *= 10.0;
    }

    C.resize(0, 0);
    is_training_cov_matrix_evaluated = false;
    is_decomposed_succesfully = false;
    // A failed pdpotrf does not cache, but a failed rank update can
    // return after cholesky_distributed has cached a factor of the
    // Gram without the constant kernel. Drop that factor.
    st.invalidate_L();
    st.invalidate_inv();
    scalapack_state_->training_cholesky_is_distributed = false;
    scalapack_state_->distributed_factor_signature.valid = false;
    return false;
}
#endif

std::string GaussianProcessRegression::conditioningPathSummary(
    Eigen::Index observations) const
{
    std::string out = "active correction ";
    out += active_posterior_ ? "yes" : "no";
#ifdef GPR_LINALG_KOKKOS
    out += ", device posterior ";
    out += hasDevicePosterior() ? "yes" : "no";
    out += ", device usable ";
    out += canUseDevicePosterior() ? "yes" : "no";
#endif
    out += ", principled nugget ";
    out += principled_nugget_ ? "yes" : "no";
    out += ", appendable ";
    out += trainingFactorAppendable(observations) ? "yes" : "no";
    return out;
}

void GaussianProcessRegression::freezePrincipledNugget()
{
    releasePrincipledNugget();
    if (!principled_nugget_ || !is_decomposed_succesfully) return;
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior() && device_posterior_->valid()) {
        frozen_nugget_coefficient_ = device_posterior_->relativeNugget();
        return;
    }
#endif
#ifdef GPR_LINALG_SCALAPACK
    if (scalapack_state_->distributed_factor_signature.valid)
        frozen_nugget_coefficient_ =
            scalapack_state_->distributed_factor_signature.nugget_coefficient;
#else
    if (serial_factor_signature_.valid)
        frozen_nugget_coefficient_ =
            serial_factor_signature_.nugget_coefficient;
#endif
}

bool GaussianProcessRegression::trainingFactorAppendable(
    Eigen::Index observations) const
{
    // An unfrozen principled nugget follows the row count: every diagonal
    // entry changes with a new row, so no factor can be extended.
    if (principled_nugget_ && !principledNuggetFrozen()) return false;
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior() && canUseDevicePosterior()) {
        if (!device_posterior_->matchesConfiguration(
                sexpat_cov_func->getConfInfo(),
                sexpat_cov_func->farFieldRadius()))
            return false;
        const auto& lengths = sexpat_cov_func->getLengthScaleRef();
        return device_posterior_->canAppend(
            observations,
            lik_gaussian->evaluateTrainingVariance(
                device_posterior_->trainingRows()),
            Eigen::Map<const Eigen::VectorXd>(lengths.data(), lengths.size()),
            sexpat_cov_func->getMagnSigma2(), const_cov_fun->getConstSigma2(),
            kernelNuggetCoefficient(observations), jitter_sigma2);
    }
#endif
#ifdef GPR_LINALG_SCALAPACK
    const auto& signature = scalapack_state_->distributed_factor_signature;
    if (!signature.valid || sexpat_cov_func == nullptr ||
        signature.rows.rows() <= 0 ||
        !scalapack_state_->training_cholesky_is_distributed ||
        use_correction_ ||
        signature.nugget_coefficient != kernelNuggetCoefficient(observations) ||
        sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel() ||
        signature.configured_jitter != jitter_sigma2 ||
        !detail::sameSexpatGeometry(
            signature.kernel_configuration, sexpat_cov_func->getConfInfo(),
            signature.far_field_radius, sexpat_cov_func->farFieldRadius()))
        return false;
    return observations > signature.observations &&
           signature.theta == sexpat_cov_func->combineParameters();
#else
    const auto& signature = serial_factor_signature_;
    const Eigen::Index rows = signature.rows.rows();
    if (!signature.valid || rows <= 0 || signature.indices.size() != rows ||
        !signature.indices.allFinite())
        return false;
    const Eigen::Index channels =
        detail::storedObservationChannelCount(signature.indices);
    if (channels <= 0 || rows % channels != 0) return false;
    for (Eigen::Index row = channels; row < rows; ++row)
        if (signature.indices(row) != signature.indices(row % channels))
            return false;
    const Eigen::Index expected_rows = activeFactorOrder(rows);
    if (observations <= rows / channels || sexpat_cov_func == nullptr ||
        lik_gaussian == nullptr || use_correction_ ||
        signature.nugget_coefficient != kernelNuggetCoefficient(observations) ||
        signature.manifold_chart || sexpat_cov_func->usesManifoldChart() ||
        signature.geodesic_heat != sexpat_cov_func->usesGeodesicHeatKernel() ||
        signature.heat_identity != sexpat_cov_func->geodesicHeatKernel() ||
        signature.jitter_sigma2 != jitter_sigma2 ||
        signature.theta != sexpat_cov_func->combineParameters() ||
        serial_factor_rigid_deflation_enabled_ != use_rigid_null_deflation_ ||
        !detail::sameSexpatGeometry(
            signature.kernel_geometry, sexpat_cov_func->getConfInfo(),
            signature.far_field_radius, sexpat_cov_func->farFieldRadius()) ||
        L.rows() != expected_rows || L.cols() != expected_rows ||
        C.rows() != expected_rows || C.cols() != expected_rows ||
        signature.indices.size() != rows || signature.constant.size() != rows ||
        signature.noise.size() != rows)
        return false;
    const Eigen::VectorXd noise =
        lik_gaussian->evaluateTrainingVariance(signature.rows);
    const Eigen::VectorXd constant = detail::constantCovarianceUpdate(
        const_cov_fun.get(), signature.indices);
    return noise == signature.noise && constant == signature.constant;
#endif
}

bool GaussianProcessRegression::reuseSerialFactorIfCurrent(
    const EigenMatrix& x_ordered, const Eigen::VectorXd& ind_ordered,
    const Eigen::VectorXd& constant_update)
{
#ifdef GPR_LINALG_SCALAPACK
    (void)x_ordered;
    (void)ind_ordered;
    (void)constant_update;
    return false;
#else
    const auto& signature = serial_factor_signature_;
    const Eigen::Index n = x_ordered.rows();
    const Eigen::Index expected_rows = activeFactorOrder(n);
    if (!signature.valid || use_correction_ || principled_nugget_ ||
        signature.nugget_coefficient != 0.0 || lik_gaussian == nullptr ||
        sexpat_cov_func == nullptr || n <= 0 ||
        serial_factor_rigid_deflation_enabled_ != use_rigid_null_deflation_ ||
        L.rows() != expected_rows || L.cols() != expected_rows ||
        C.rows() != expected_rows || C.cols() != expected_rows)
        return false;
    // The factor already belongs to this operator. A chart or geodesic
    // flag that has changed since it was recorded is a different kernel.
    // Chart length is the packed theta compared below. A new heat weight
    // replaces the const kernel pointer.
    if (sexpat_cov_func->usesManifoldChart() != signature.manifold_chart ||
        sexpat_cov_func->usesGeodesicHeatKernel() != signature.geodesic_heat ||
        signature.chart_identity != sexpat_cov_func->manifoldChart() ||
        signature.heat_identity != sexpat_cov_func->geodesicHeatKernel())
        return false;
    if (!detail::sameSexpatGeometry(
            signature.kernel_geometry, sexpat_cov_func->getConfInfo(),
            signature.far_field_radius, sexpat_cov_func->farFieldRadius()))
        return false;
    if (signature.jitter_sigma2 != jitter_sigma2 ||
        signature.rows.cols() != x_ordered.cols() ||
        signature.indices.size() != n || signature.constant.size() != n ||
        signature.noise.size() != n || signature.theta.size() == 0)
        return false;
    if (!(x_ordered.array() == signature.rows.array()).all() ||
        !(ind_ordered.array() == signature.indices.array()).all() ||
        !(constant_update.array() == signature.constant.array()).all() ||
        signature.theta != sexpat_cov_func->combineParameters())
        return false;
    const Eigen::VectorXd noise =
        lik_gaussian->evaluateTrainingVariance(x_ordered);
    if (noise.size() != n || !(noise.array() == signature.noise.array()).all())
        return false;
    is_training_cov_matrix_evaluated = true;
    ++serial_factor_reuses_for_testing_;
    return true;
#endif
}

bool GaussianProcessRegression::decomposeForFittedTargets()
{
    const bool decomposed = decomposeCovarianceMatrix(R_matrix, R_indices);
#ifdef GPR_LINALG_KOKKOS
    if (decomposed && hasDevicePosterior() && device_targets_placeholder_ &&
        energy_and_gradient.size() == R_matrix.rows())
        refreshPosteriorWeights(energy_and_gradient);
#endif
    return decomposed;
}

bool GaussianProcessRegression::decomposeCovarianceMatrix(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind)
{
    // An objective evaluation borrows this factor. factor_epoch_ still
    // counts only the fitted posterior.
    noteObjectiveFrameBorrowedFactor();
#ifdef GPR_LINALG_KOKKOS
    if (const auto value = conditionDevicePosterior(
            x, x_ind, Eigen::VectorXd::Zero(x.rows()), true))
        return std::isfinite(*value);
#endif
    prepareTrainingPermutation(x_ind);
    // The rank-one constant kernel needs the permuted design; it is bound
    // once the permutation is in place below.
    Eigen::VectorXd factor_constant;
    const auto timedFactor = [&](const EigenMatrix& matrix) {
        ++full_cholesky_factorizations_for_testing_;
        ScopedPhaseTimer cholesky_timer(PhaseTimers::cholesky_seconds);
        const bool accepted = linalg::linop::DenseCholeskySolver::factorize(
            backend(), matrix, factor_constant, L);
        if (accepted)
            retainTrainingCholeskyFactor();
        else
            releaseTrainingKokkosFactor();
        return accepted;
    };
#ifdef GPR_LINALG_SCALAPACK
    return decomposeCovarianceMatrixScalapack(x, x_ind);
#else
    EigenMatrix x_ordered = x;
    Eigen::VectorXd ind_ordered = x_ind;
    if (hasTrainingPermutation()) {
        x_ordered = permuteMatrixRows(x, training_permutation_);
        ind_ordered = permuteTrainingVector(x_ind);
    }
    const Eigen::VectorXd constant_update = permuteTrainingVector(
        detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind));
    const Eigen::Index n_rows = x_ordered.rows();
    auto invalidate_serial_signature = [&]() {
        serial_reference_column_.resize(0);
        serial_factor_signature_.valid = false;
        serial_factor_signature_.predictive = false;
    };
    auto record_serial_signature = [&]() {
        auto& signature = serial_factor_signature_;
        signature.rows = x_ordered;
        signature.indices = ind_ordered;
        signature.constant = constant_update;
        signature.jitter_sigma2 = jitter_sigma2;
        signature.nugget_coefficient = kernelNuggetCoefficient(n_rows);
        if (lik_gaussian != nullptr) {
            signature.noise = lik_gaussian->evaluateTrainingVariance(x_ordered);
        } else {
            signature.noise.resize(0);
        }
        if (sexpat_cov_func != nullptr) {
            signature.theta = sexpat_cov_func->combineParameters();
            signature.manifold_chart = sexpat_cov_func->usesManifoldChart();
            signature.geodesic_heat = sexpat_cov_func->usesGeodesicHeatKernel();
            signature.chart_identity = sexpat_cov_func->manifoldChart();
            signature.heat_identity = sexpat_cov_func->geodesicHeatKernel();
            signature.kernel_geometry = sexpat_cov_func->getConfInfo();
            signature.far_field_radius = sexpat_cov_func->farFieldRadius();
        } else {
            signature.theta.resize(0);
            signature.manifold_chart = false;
            signature.geodesic_heat = false;
            signature.chart_identity.reset();
            signature.heat_identity.reset();
            signature.kernel_geometry = AtomsConfiguration{};
            signature.far_field_radius = 0.0;
        }
        signature.correction = use_correction_;
        signature.rigid = use_rigid_null_deflation_;
        signature.rff = false;
        signature.rff_features = 0;
        signature.hssvd = false;
        // The right hand side of an objective factorization is not the
        // predictive posterior. Prediction notes the signature itself.
        signature.predictive = false;
        signature.valid = lik_gaussian != nullptr &&
                          sexpat_cov_func != nullptr && !use_correction_ &&
                          L.rows() == activeFactorOrder(n_rows) &&
                          C.rows() == activeFactorOrder(n_rows);
        serial_factor_rigid_deflation_enabled_ = use_rigid_null_deflation_;
    };
    // Fixed hyperparameters: the new permuted design is the cached one plus
    // k rows. Reuse the leading covariance and extend its Cholesky factor.
    // Woodbury on the inverse is the same block step; the factor is what
    // the solves store.
    auto try_serial_append = [&]() -> bool {
        auto& signature = serial_factor_signature_;
        const Eigen::Index n_old = signature.rows.rows();
        const Eigen::Index m_old = activeFactorOrder(n_old);
        // A relative nugget appends only while it is the factor's: the
        // principled nugget changes with the row count unless it is frozen.
        const double nugget = kernelNuggetCoefficient(n_rows);
        if (!signature.valid || use_correction_ ||
            signature.nugget_coefficient != nugget || lik_gaussian == nullptr ||
            sexpat_cov_func == nullptr ||
            serial_factor_rigid_deflation_enabled_ != use_rigid_null_deflation_)
            return false;
        if (rigid_deflation_.active && rigid_deflation_.full_rows != n_old)
            return false;
        // Theta does not identify the manifold chart or the geodesic
        // summand. The border below is the same cross operator as a full
        // factor, including a geodesic summand already present in the saved
        // factor. A chart, or a geodesic flag that differs from that factor,
        // rebuilds. Immutable chart and heat-kernel identities bind the factor
        // to its anchor, weight, and reference path.
        if (sexpat_cov_func->usesManifoldChart() || signature.manifold_chart ||
            sexpat_cov_func->usesGeodesicHeatKernel() !=
                signature.geodesic_heat ||
            signature.heat_identity != sexpat_cov_func->geodesicHeatKernel())
            return false;
        // factor_epoch_ counts a fitted posterior, not an objective
        // evaluation that borrows C and L. Geometry identity, including the
        // active type count, is detail::sameSexpatGeometry.
        if (!detail::sameSexpatGeometry(
                signature.kernel_geometry, sexpat_cov_func->getConfInfo(),
                signature.far_field_radius, sexpat_cov_func->farFieldRadius()))
            return false;
        if (n_old <= 0 || m_old <= 0 || n_rows <= n_old || L.rows() != m_old ||
            L.cols() != m_old || C.rows() != m_old || C.cols() != m_old)
            return false;
        if (signature.jitter_sigma2 != jitter_sigma2) return false;
        if (signature.rows.cols() != x_ordered.cols() ||
            signature.indices.size() != n_old ||
            signature.constant.size() != n_old ||
            serial_reference_column_.size() != m_old ||
            (constant_update(0) == 0.0 && !constant_update.isZero(0.0)) ||
            signature.noise.size() != n_old || signature.theta.size() == 0)
            return false;
        if (!(x_ordered.topRows(n_old).array() == signature.rows.array())
                 .all() ||
            !(ind_ordered.head(n_old).array() == signature.indices.array())
                 .all() ||
            !(constant_update.head(n_old).array() == signature.constant.array())
                 .all() ||
            signature.theta != sexpat_cov_func->combineParameters())
            return false;
        const Eigen::VectorXd noise_now =
            lik_gaussian->evaluateTrainingVariance(x_ordered);
        if (noise_now.size() != n_rows ||
            !(noise_now.head(n_old).array() == signature.noise.array()).all())
            return false;

        const Eigen::Index k = n_rows - n_old;
        const EigenMatrix x_new = x_ordered.bottomRows(k);
        const Eigen::VectorXd ind_new = ind_ordered.tail(k);
        // Cross-covariance assembly consumes contiguous channel blocks;
        // the cached factor orders every geometry's channels together.
        const auto new_groups = buildStructuredPermutation(ind_new);
        const auto all_groups = buildStructuredPermutation(ind_ordered);
        const EigenMatrix x_new_grouped = permuteMatrixRows(x_new, new_groups);
        const EigenMatrix x_all_grouped =
            permuteMatrixRows(x_ordered, all_groups);
        const Eigen::VectorXd ind_new_grouped =
            permuteVector(ind_new, new_groups);
        const Eigen::VectorXd ind_all_grouped =
            permuteVector(ind_ordered, all_groups);
        Eigen::VectorXd u_new, u_all;
        extractUniqueIndices(ind_new_grouped, u_new);
        extractUniqueIndices(ind_all_grouped, u_all);
        EigenMatrix grouped_kernel;
        applyCrossCovarianceFunction(x_new_grouped, x_all_grouped,
                                     ind_new_grouped, u_new, ind_all_grouped,
                                     u_all, *sexpat_cov_func, grouped_kernel,
                                     /*do_reduce=*/false);
        if (grouped_kernel.rows() != k || grouped_kernel.cols() != n_rows ||
            !grouped_kernel.allFinite())
            return false;
        EigenMatrix kernel(k, n_rows);
        for (Eigen::Index col = 0; col < n_rows; ++col)
            for (Eigen::Index row = 0; row < k; ++row)
                kernel(new_groups.perm[row], all_groups.perm[col]) =
                    grouped_kernel(row, col);
        grouped_kernel.resize(0, 0);
        if (nugget > 0.0) {
            auto diagonal = kernel.rightCols(k).diagonal();
            diagonal.array() += nugget * diagonal.array();
            if (const_cov_fun != nullptr) {
                const double offset = nugget * const_cov_fun->getConstSigma2();
                for (Eigen::Index i = 0; i < k; ++i)
                    if (ind_new(i) == 0.0) diagonal(i) += offset;
            }
        }
        EigenMatrix left_block;
        EigenMatrix right_block;
        detail::RigidDeflationState tail_state;
        RigidDeflationDiagnostic tail_diag;
        if (rigid_deflation_.active) {
            const AtomsConfiguration& effective_conf =
                sexpat_cov_func->getConfInfo().atoms_mov.type.size() > 0
                    ? sexpat_cov_func->getConfInfo()
                    : atoms_config;
            if (!detail::prepareRigidDeflationState(
                    use_rigid_null_deflation_, /*factor_order=*/true,
                    effective_conf, x_new, ind_new, noise_now.tail(k),
                    jitter_sigma2, /*unsupported=*/false, tail_state,
                    tail_diag))
                return false;
            EigenMatrix right_raw = kernel.rightCols(k);
            if (!detail::verifySignalKernelRigidNullspace(right_raw, tail_state,
                                                          tail_diag))
                return false;
            EigenMatrix left_raw = kernel.leftCols(n_old);
            if (!detail::verifyCrossBlockRigidNullspace(
                    left_raw, tail_state, rigid_deflation_, tail_diag))
                return false;
            left_block = tail_state.projectRows(left_raw);
            left_block = rigid_deflation_.projectRows(left_block.transpose())
                             .transpose();
            right_block = tail_state.projectSymmetric(right_raw);
            for (Eigen::Index i = 0; i < tail_state.num_geometries; ++i) {
                const auto& blk =
                    tail_state.blocks[static_cast<std::size_t>(i)];
                right_block(blk.deflated_row_offset, blk.deflated_row_offset) +=
                    noise_now(n_old + blk.full_row_offset) + jitter_sigma2;
                if (blk.deflated_grad_dim > 0) {
                    right_block.diagonal()
                        .segment(blk.deflated_row_offset + 1,
                                 blk.deflated_grad_dim)
                        .array() += blk.grad_noise_variance;
                }
            }
        } else {
            kernel.rightCols(k).diagonal() += noise_now.tail(k);
            if (jitter_sigma2 > 0.0)
                kernel.rightCols(k).diagonal().array() += jitter_sigma2;
            left_block = kernel.leftCols(n_old);
            right_block = kernel.rightCols(k);
        }

        const Eigen::Index k_eff = right_block.rows();
        const Eigen::Index m_new = m_old + k_eff;
        Eigen::VectorXd reference(m_new);
        reference.head(m_old) = serial_reference_column_;
        reference.tail(k_eff) = left_block.col(0);
        Eigen::VectorXd update(m_new);
        if (rigid_deflation_.active) {
            update.head(m_old) =
                rigid_deflation_.projectVector(constant_update.head(n_old));
            update.tail(k_eff) =
                tail_state.projectVector(constant_update.tail(k));
        } else {
            update = constant_update;
        }
        Eigen::MatrixXd border_old = left_block.transpose();
        Eigen::MatrixXd sym_right =
            0.5 * (right_block + right_block.transpose());
        for (Eigen::Index i = 0; i < k_eff; ++i) {
            const Eigen::Index row = m_old + i;
            const bool energy = update(row) != 0.0;
            if (energy) border_old.col(i) -= reference.head(m_old);
            for (Eigen::Index j = 0; j <= i; ++j) {
                const Eigen::Index col = m_old + j;
                sym_right(i, j) = sym_right(j, i) =
                    centeredEntry(sym_right(i, j), reference, row, col, energy,
                                  update(col) != 0.0);
            }
        }
        Eigen::MatrixXd schur_lower(k_eff, k_eff);
        try {
            // Certified compensated triangular solve L * border_old =
            // left_block^T, exact single-rounding Schur complement
            // S = sym(right_block) - border_old^T * border_old, and certified
            // rgsafemath Cholesky of the k_eff x k_eff Schur block. A constant
            // energy covariance can dwarf the conditional variance; exact
            // residual accumulation preserves the likelihood noise across
            // every architecture without holding a wider matrix.
            safemath::trsmDot2Cm(/*upper=*/false, /*unit_diag=*/false,
                                 /*transpose=*/false, /*sub_free=*/false, L,
                                 border_old);
            if (!border_old.allFinite()) return false;
            const Eigen::MatrixXd border_old_t = border_old.transpose();
            Eigen::MatrixXd schur = safemath::gemmExactResidual(
                border_old_t, border_old, sym_right);
            schur = 0.5 * (schur + schur.transpose());
            if (!schur.allFinite()) return false;
            const safemath::SpdFactor schur_factor(
                schur.data(), static_cast<std::size_t>(k_eff),
                safemath::SpdFactor::col_major);
            const std::vector<double> schur_lower_vec =
                schur_factor.lower(safemath::SpdFactor::col_major);
            schur_lower = Eigen::Map<const Eigen::MatrixXd>(
                schur_lower_vec.data(), k_eff, k_eff);
        } catch (const std::exception&) {
            return false;
        }

        // Restore absolute energies after the Schur complement. Row zero
        // of L contains just the pivot, so only the first column changes.
        for (Eigen::Index i = 0; i < k_eff; ++i)
            if (update(m_old + i) != 0.0) border_old(0, i) += L(0, 0);
        left_block.noalias() += update.tail(k_eff) * update.head(m_old).transpose();
        right_block.noalias() += update.tail(k_eff) * update.tail(k_eff).transpose();
        EigenMatrix factor = EigenMatrix::Zero(m_new, m_new);
        factor.topLeftCorner(m_old, m_old) = L;
        factor.bottomLeftCorner(k_eff, m_old) = border_old.transpose();
        factor.bottomRightCorner(k_eff, k_eff) = schur_lower;
        signature.valid = false;
        L = std::move(factor);
        retainTrainingCholeskyFactor();
        EigenMatrix covariance = EigenMatrix::Zero(m_new, m_new);
        covariance.topLeftCorner(m_old, m_old) = C;
        covariance.bottomLeftCorner(k_eff, m_old) = left_block;
        covariance.topRightCorner(m_old, k_eff) = left_block.transpose();
        covariance.bottomRightCorner(k_eff, k_eff) = right_block;
        C = std::move(covariance);
        if (rigid_deflation_.active) {
            for (auto blk: tail_state.blocks) {
                blk.full_row_offset += n_old;
                blk.deflated_row_offset += m_old;
                rigid_deflation_.blocks.push_back(std::move(blk));
            }
            rigid_deflation_.full_rows = n_rows;
            rigid_deflation_.deflated_rows = m_new;
            rigid_deflation_.num_geometries += tail_state.num_geometries;
            rigid_deflation_diag_.full_rows = n_rows;
            rigid_deflation_diag_.deflated_rows = m_new;
            rigid_deflation_diag_.geometries = rigid_deflation_.num_geometries;
            rigid_deflation_diag_.rigid_modes += tail_diag.rigid_modes;
            rigid_deflation_diag_.kernel_null_norm =
                std::max(rigid_deflation_diag_.kernel_null_norm,
                         tail_diag.kernel_null_norm);
            rigid_deflation_diag_.kernel_relative_null_norm =
                std::max(rigid_deflation_diag_.kernel_relative_null_norm,
                         tail_diag.kernel_relative_null_norm);
            rigid_deflation_diag_.kernel_schur_null_error =
                std::max(rigid_deflation_diag_.kernel_schur_null_error,
                         tail_diag.kernel_schur_null_error);
            rigid_deflation_diag_.kernel_relative_schur_null_error =
                std::max(rigid_deflation_diag_.kernel_relative_schur_null_error,
                         tail_diag.kernel_relative_schur_null_error);
            rigid_deflation_diag_.applied = true;
            rigid_deflation_diag_.reason =
                (rigid_deflation_diag_.reason == "deflated_exact" &&
                 tail_diag.reason == "deflated_exact")
                    ? "deflated_exact"
                    : "deflated_projected";
            training_inverse_diagonal_.resize(0);
        } else {
            extendTrainingInverseDiagonal(m_old, m_new);
        }
        is_training_cov_matrix_evaluated = true;
        ++incremental_cholesky_updates_for_testing_;
        serial_reference_column_ = std::move(reference);
        record_serial_signature();
        return signature.valid;
    };
    if (reuseSerialFactorIfCurrent(x_ordered, ind_ordered, constant_update))
        return true;
    if (try_serial_append()) return true;
    if (require_factor_append_) return false;
    training_inverse_diagonal_.resize(0);

    // Assemble C and apply every configured diagonal regularisation. Factored
    // out so the rescue path below rebuilds the same operator: rebuilding with
    // only the escalating jitter would drop the conditioning bound the
    // principled nugget exists to enforce, on exactly the matrices that just
    // failed to factorise.
    const bool can_attempt_deflation =
        use_rigid_null_deflation_ && supportsRigidNullDeflation() &&
        sexpat_cov_func != nullptr && lik_gaussian != nullptr &&
        !sexpat_cov_func->usesManifoldChart() &&
        !sexpat_cov_func->usesGeodesicHeatKernel() && !principled_nugget_;
    const Eigen::VectorXd noise_ordered =
        lik_gaussian != nullptr
            ? lik_gaussian->evaluateTrainingVariance(x_ordered)
            : Eigen::VectorXd::Zero(n_rows);
    const auto assemble_regularized_C = [&](double extra_jitter) {
        if (!evaluateTrainingCovarianceInFactorOrder(
                x, x_ind, C, /*include_noise=*/!can_attempt_deflation)) {
            evaluateTrainingCovarianceMatrix(
                x, x_ind, C,
                /*serial_per_rank=*/false,
                /*include_constant=*/false,
                /*include_noise=*/!can_attempt_deflation);
            if (hasTrainingPermutation())
                C = gpr::permuteSymmetricMatrix(C, training_permutation_);
        }
        if (!can_attempt_deflation) {
            if (jitter_sigma2 > 0.) C.diagonal().array() += jitter_sigma2;
            if (use_correction_) {
                double K_sum =
                    C.diagonal().sum() + constant_update.squaredNorm();
                Eigen::Index n = C.rows();
                double denom =
                    1.0 / correction_eps_ - static_cast<double>(n * n);
                if (std::abs(denom) > 1e-30) {
                    double corr = K_sum * K_sum / denom;
                    C.diagonal().array() += corr;
                }
            }
            if (extra_jitter > 0.) C.diagonal().array() += extra_jitter;
            (void)detail::prepareRigidDeflationState(
                use_rigid_null_deflation_, /*factor_order=*/true, atoms_config,
                x_ordered, ind_ordered, noise_ordered, jitter_sigma2,
                /*unsupported_kernel_or_likelihood=*/true, rigid_deflation_,
                rigid_deflation_diag_);
            rigid_deflation_.reset();
            factor_constant = constant_update;
            return;
        }
        double corr = 0.0;
        if (use_correction_) {
            const double K_sum = C.diagonal().sum() + noise_ordered.sum() +
                                 static_cast<double>(n_rows) * jitter_sigma2 +
                                 constant_update.squaredNorm();
            const Eigen::Index n = C.rows();
            const double denom =
                1.0 / correction_eps_ - static_cast<double>(n * n);
            if (std::abs(denom) > 1e-30) corr = K_sum * K_sum / denom;
        }
        const double extra_uniform = jitter_sigma2 + corr + extra_jitter;
        if (!tryDeflateFactorSignalCovariance(
                x_ordered, ind_ordered, noise_ordered, extra_uniform, C,
                constant_update, factor_constant, /*factor_order=*/true)) {
            C.diagonal() += noise_ordered;
            if (extra_uniform != 0.0) C.diagonal().array() += extra_uniform;
            factor_constant = constant_update;
        }
    };

    rigid_deflation_.reset();
    assemble_regularized_C(0.);

    const auto factor_covariance = [&](const EigenMatrix& matrix) {
        return timedFactor(matrix);
    };
    if (detail::factorCovarianceOrSymmetricPart(C, factor_covariance)) {
        if (C.cols() > 0) serial_reference_column_ = C.col(0);
        C.noalias() += factor_constant * factor_constant.transpose();
        record_serial_signature();
        return true;
    }

    // Cholesky failed: the covariance matrix is not positive definite.
    // This can happen at higher optimization levels (-O2/-O3) due to
    // floating-point rounding in the kernel evaluation. Retry with
    // progressively larger jitter as a numerical safeguard.
    double rescue_jitter = std::max(jitter_sigma2, 1e-10);
    for (int attempt = 0; attempt < 5; ++attempt) {
        // The quiet default used to retry an indefinite factor with no
        // trace. The extra factorizations are the stall, when they happen.
        std::fprintf(stderr, "[chol-rescue] n=%lld attempt=%d jitter=%.3g\n",
                     static_cast<long long>(C.rows()), attempt, rescue_jitter);
        assemble_regularized_C(rescue_jitter);
        if (timedFactor(C)) {
            C.noalias() += factor_constant * factor_constant.transpose();
            invalidate_serial_signature();
            return true;
        }
        rescue_jitter *= 10.0;
    }
    rigid_deflation_.reset();
    invalidate_serial_signature();
    return false;
#endif
}

}  // namespace gpr
