// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Predict-mean path: refreshPosteriorWeights (alpha = K^-1 y) + the
// calculatePotential dispatcher chain. Also includes
// calculatePosteriorMeanPrediction and usesRankOwnedMixturePosterior
// which feed the same path.

#include "../GaussianProcessRegression.h"
#ifdef GPR_LINALG_KOKKOS
#include "../../linalg/KokkosMolecularPosterior.h"
#endif
#include "../PhaseTimers.h"

#ifdef GPR_PREDICT_VIA_PCG
#include "../../linalg/IterativeSolver.h"
#endif

#include "../../../backend/DistributionFunctions.h"
#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/InverseDistanceDescriptor.h"
#include "../../linalg/LocalExecutor.h"
#include "../../linalg/SafeMath.h"
#include "CalibrationBounds.h"
#include "Helpers.h"
#include "KernelGeometryIdentity.h"
#include "LaplacePosteriorTypes.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#include "../../linalg/ExactSum.h"
#include "../../linalg/MpiCollectives.h"
#include "../../linalg/ScalapackBackend.h"
#include "ScalapackState.h"
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace gpr {

// Defined in gpr/ml/gp/EnergyGradient.cpp: running max|alpha| conditioning
// diagnostic, updated here on the live prediction path.
extern double g_max_abs_alpha;

namespace {

Eigen::VectorXd blockPrecisionLowerBounds(const EigenMatrix& factor,
                                          Eigen::Index order
#ifdef GPR_LINALG_SCALAPACK
                                          ,
                                          linalg::DistributedState* state
#endif
)
{
    constexpr Eigen::Index block_size = 64;
    if (order <= 2 * block_size ||
        order > std::numeric_limits<int>::max() / block_size)
        return {};
    Eigen::VectorXd bounds = Eigen::VectorXd::Zero(order);
    int rank = 0, ranks = 1;
    Eigen::MatrixXd packed;
#ifdef GPR_LINALG_SCALAPACK
    if (factor.rows() == order && factor.cols() == order) state = nullptr;
    if (state) {
        rank = state->myrank();
        ranks = state->nprocs();
        packed = Eigen::MatrixXd::Zero(order, block_size);
        const int* descriptor = state->cached_L_desc();
        for (int column = 0; column < state->local_cols(order); ++column) {
            const int global_column = state->global_index_for_local(
                column, state->block_size(), state->mycol(), state->npcol());
            if (global_column >= order) continue;
            const Eigen::Index end =
                std::min(order, (global_column / block_size + 1) * block_size);
            for (int global_row = global_column; global_row < end;
                 ++global_row) {
                if (!state->owns_global_entry(global_row, global_column))
                    continue;
                const int row = state->local_index_for_global(
                    global_row, state->block_size(), state->myrow(),
                    state->nprow());
                packed(global_row, global_column % block_size) =
                    state->cached_L()[row + static_cast<std::size_t>(column) *
                                                descriptor[8]];
            }
        }
        linalg::replicate_owned_values(packed.data(), packed.size(),
                                       state->communication()->view());
    }
#endif
    // A diagonal block of L^-1 is the inverse of the same diagonal block
    // of L. Its column norms omit nonnegative contributions outside that
    // block, so their lower bounds also bound diag((L L^T)^-1).
    const Eigen::Index blocks = (order + block_size - 1) / block_size;
    for (Eigen::Index block = rank; block < blocks; block += ranks) {
        const Eigen::Index start = block * block_size;
        const Eigen::Index count = std::min(block_size, order - start);
        const Eigen::MatrixXd diagonal =
            packed.size()
                ? Eigen::MatrixXd(packed.block(start, 0, count, count))
                : Eigen::MatrixXd(factor.block(start, start, count, count));
        const Eigen::VectorXd lower =
            detail::triangularPrecisionLowerBounds(diagonal);
        if (lower.size() == count) bounds.segment(start, count) = lower;
    }
#ifdef GPR_LINALG_SCALAPACK
    if (state)
        linalg::replicate_owned_values(bounds.data(), bounds.size(),
                                       state->communication()->view());
#endif
    return bounds;
}

#ifdef GPR_LINALG_SCALAPACK
struct PredictProfile {
    std::atomic<long long> nanos_total{0};
    std::atomic<long long> nanos_const{0};
    std::atomic<long long> nanos_sexpat{0};
    std::atomic<long long> calls{0};
    std::atomic<bool> enabled{false};
    ~PredictProfile()
    {
        if (!enabled.load(std::memory_order_relaxed)) return;
        const double s = 1e-9;
        std::fprintf(stderr,
                     "[predict-profile] calls=%lld total=%.6fs const=%.6fs "
                     "sexpat=%.6fs\n",
                     calls.load(), s * nanos_total.load(),
                     s * nanos_const.load(), s * nanos_sexpat.load());
    }
};

PredictProfile& predict_profile()
{
    static PredictProfile pp;
    return pp;
}
#endif

}  // namespace

void GaussianProcessRegression::calculatePosteriorMeanPrediction()
{
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        a.resize(0);
        return;
    }
#endif
    // This function mimics the following MATLAB code
    // a = L'\(L\[E_all;G_all(:)]);
    a = trainingSolver().unwhiten(b);
    if (rigid_deflation_.isActiveForFullOrder(R_matrix.rows()) &&
        a.size() == rigid_deflation_.deflated_rows) {
        a = rigid_deflation_.liftVectorZeroRigid(a);
    }
    noteSolvedWeightsForResidentFactor();
}

void GaussianProcessRegression::calculatePosteriorMeanPrediction(
    const Eigen::VectorXd& y)
{
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        device_posterior_->setTargets(permuteTrainingVector(y));
        device_targets_placeholder_ = false;
        a.resize(0);
        recordHyperparameterDataTerm(static_cast<double>(y.size()),
                                     device_posterior_->objectiveParts()[1]);
        return;
    }
#endif
    if (use_precision_) {
        const EigenMatrix precision = trainingSolver().inverse();
        const Eigen::VectorXd y_perm = permuteTrainingVector(y);
        if (rigid_deflation_.isActiveForFullOrder(y_perm.size())) {
            rigid_deflation_.updateTargetStats(y_perm);
            a = rigid_deflation_.liftVectorZeroRigid(
                precision * rigid_deflation_.projectVector(y_perm));
        } else {
            a.noalias() = precision * y_perm;
        }
    } else {
        calculatePosteriorMeanPrediction();
    }
}

bool GaussianProcessRegression::usesRankOwnedMixturePosterior() const noexcept
{
    return false;
}

void GaussianProcessRegression::refreshPosteriorWeights(
    const Eigen::VectorXd& y)
{
    ScopedPhaseTimer posterior_timer(PhaseTimers::posterior_seconds);
    full_cartesian_training_dimension_ = -1;
    if (sexpat_cov_func != nullptr && R_matrix.rows() == y.size() &&
        R_indices.size() == R_matrix.rows()) {
        const Eigen::Index dimensions =
            3 * sexpat_cov_func->getConfInfo().atoms_mov.type.size();
        const detail::ObservationChannelLayout channels(R_indices);
        if (channels.completeCartesian(dimensions) &&
            channels.repeatsCoordinates(R_matrix, dimensions))
            full_cartesian_training_dimension_ = dimensions;
    }
    refreshPosteriorWeightsImpl(y);
    prepareDescriptorPredictor();
}
void GaussianProcessRegression::prepareDescriptorPredictor()
{
    descriptor_predictor_ready_ = false;
    if (!descriptor_predictor_enabled_ || use_hssvd_backend_ ||
        full_cartesian_training_dimension_ < 0 || sexpat_cov_func == nullptr)
        return;
#ifdef GPR_LINALG_KOKKOS
    materializeDeviceAlpha();
#endif
    if (a.size() == 0 || R_matrix.rows() != a.size()) return;
    Eigen::VectorXd l_feat;
    Eigen::RowVectorXd mean_feat;
    Eigen::MatrixXd Q;
    std::vector<Eigen::MatrixXd> jac;
    if (!buildDualDescriptors(R_matrix, l_feat, mean_feat, Q, jac)) return;
    hssvd_l_feat_ = l_feat;
    hssvd_mean_feat_ = mean_feat;
    hssvd_train_qtil_ = Q;
    hssvd_train_jtil_ = jac;
    hssvd_dual_predict_weights_ =
        hasTrainingPermutation()
            ? gpr::unpermuteVector(a, training_permutation_)
            : a;
    descriptor_predictor_ready_ = true;
    refreshHssvdDualForceJacobianWeights();
}
void GaussianProcessRegression::refreshPosteriorWeightsImpl(
    const Eigen::VectorXd& y)
{
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        device_posterior_->setTargets(permuteTrainingVector(y));
        device_targets_placeholder_ = false;
        a.resize(0);
        recordHyperparameterDataTerm(static_cast<double>(y.size()),
                                     device_posterior_->objectiveParts()[1]);
        refreshDeviceVarianceCalibration();
        return;
    }
#endif
    // HS-SVD eigen-form posterior weights (#87). When the stable-basis backend
    // is active, alpha = (K + sigma2 I)^{-1} y is computed from the
    // eigendecomposition K = Psi diag(S^2) Psi^T (StableBasisND::solveNoisy),
    // which is O(1)-conditioned regardless of the nugget -- replacing the
    // Cholesky forward/back solve below. y is in the natural [E ; G
    // column-major] order, matching the component-major design rows, so
    // solveNoisy returns alpha in natural order; store it into `a` in the
    // permuted frame the predict path (calculatePotential) unpermutes.
    //
    // The diagonal noise MUST match the total the Cholesky path inverts. The
    // assembled training covariance C (CovarianceAssembly::
    // evaluateTrainingCovarianceMatrix) is K_const + K_sexpat + sigma2 I, where
    // sigma2 = lik_gaussian->getSigma2() is the uniform LikGaussian observation
    // noise set on every energy AND gradient row (LikGaussian::
    // evaluateTrainingCovarianceMatrix fills C.diagonal() with sigma2).
    // Decompose then adds jitter_sigma2 on top via its rescue ladder. Under
    // output standardization const_cov_fun is set to constSigma2 = 0, so
    // K_const vanishes and the stable basis (which models only K_sexpat) is
    // exact for the kernel; the effective nugget is sigma2 + jitter_sigma2.
    // Passing only jitter_sigma2 under-regularizes by orders of magnitude
    // (sigma2 >> jitter) and blows alpha up.
    //
    // Reset here (not just in clearHssvdBasisState): a caller that falls
    // through to the non-HS-SVD path below on this call must not keep a
    // calibration factor fit to a previous, now-stale basis.
    hssvd_variance_calibration_factor_ = 1.0;
    // The Gaussian override records nothing. The Student-t prefactor is the
    // dense quadratic form, which a truncated eigen-expansion does not
    // reproduce, so that model solves K y = targets and restores the flag
    // this assembly would otherwise leave set while the Cholesky is empty.
    const auto record_posterior_quadratic = [&](double approximate) {
        double quadratic = approximate;
        if (recordsDensePosteriorQuadratic() && y.size() == R_matrix.rows() &&
            y.allFinite()) {
            const bool training_cov_was_evaluated =
                is_training_cov_matrix_evaluated;
            EigenMatrix cov;
            evaluateTrainingCovarianceMatrix(
                R_matrix, R_indices, cov, /*serial_per_rank=*/true,
                /*include_constant=*/true, /*include_noise=*/false);
            is_training_cov_matrix_evaluated = training_cov_was_evaluated;
            if (cov.rows() == y.size() && cov.cols() == y.size() &&
                cov.allFinite()) {
                // The stable basis keeps per-row likelihood variance
                // (virtual pins and robust-geometry extras) and the weights
                // add only the uniform sigma2 + jitter nugget. Rebuilding
                // the signal kernel and adding that nugget drops the extras,
                // so y^T C^{-1} y is not the posterior the weights invert.
                // A uniform diagonal is the same addition as before.
                const Eigen::VectorXd row_noise =
                    lik_gaussian
                        ? lik_gaussian->evaluateTrainingVariance(R_matrix)
                        : Eigen::VectorXd();
                const double base_sigma2 =
                    lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
                const bool heteroscedastic =
                    cov.rows() > 0 && row_noise.size() == cov.rows() &&
                    (row_noise.array() - base_sigma2).abs().maxCoeff() > 0.0;
                if (heteroscedastic) {
                    cov.diagonal() += row_noise;
                    if (jitter_sigma2 != 0.0)
                        cov.diagonal().array() += jitter_sigma2;
                } else {
                    cov.diagonal().array() += totalPosteriorNoiseVariance();
                }
                const Eigen::MatrixXd kernel = cov;
                const Eigen::LLT<Eigen::MatrixXd> factor(kernel);
                if (factor.info() == Eigen::Success) {
                    const Eigen::VectorXd solved = factor.solve(y);
                    if (solved.allFinite()) quadratic = y.dot(solved);
                }
            }
        }
        if (std::isfinite(quadratic))
            recordHyperparameterDataTerm(static_cast<double>(y.size()),
                                         quadratic);
    };
    if (use_hssvd_backend_ && hssvd_basis_valid_ && y.size() > 0 &&
        hssvd_basis_.rank() > 0 && hssvd_basis_.numObs() == y.size()) {
        const double total_sigma2 = totalPosteriorNoiseVariance();
        const StableBasisPosteriorWeights weights =
            hssvd_basis_.noisyPosteriorWeights(y, total_sigma2);
        a = hasTrainingPermutation() ? permuteTrainingVector(weights.alpha)
                                     : weights.alpha;
        // Cancellation-free posterior-mean coefficients for the stable predict
        // path (predictPotentialHssvd): p = S^2/(S^2+sigma2) (Psi^T y), in the
        // natural [E ; G] order, never forming the large alpha.
        hssvd_p_ = weights.reduced;
        // Recomputed alongside hssvd_p_ so the calibration factor tracks the
        // basis/training targets it was fit from; see StableBasisND::
        // computeVarianceCalibrationFactor for the LOO derivation.
        hssvd_variance_calibration_factor_ =
            hssvd_basis_.computeVarianceCalibrationFactor(y, total_sigma2);
        if (hssvd_dual_kernel_) {
            const Eigen::ArrayXd singular_sq =
                hssvd_basis_.singularValues().array().square();
            const Eigen::ArrayXd dual_coeff = hssvd_p_.array() / singular_sq;
            if (!singular_sq.allFinite() || !hssvd_p_.allFinite() ||
                !dual_coeff.allFinite()) {
                hssvd_dual_predict_weights_.resize(0);
            } else {
                hssvd_dual_predict_weights_ =
                    hssvd_basis_.leftSingularVectors() * dual_coeff.matrix();
                if (!hssvd_dual_predict_weights_.allFinite()) {
                    hssvd_dual_predict_weights_.resize(0);
                }
            }
            refreshHssvdDualForceJacobianWeights();
            if (report_level >= 3) {
                static std::atomic<int> dbg_calls{0};
                const int dbg_call =
                    dbg_calls.fetch_add(1, std::memory_order_relaxed);
                if (dbg_call < 4) {
                    int rk = 0, np = 1;
#ifdef GPR_HAVE_MPI
                    int up = 0;
                    MPI_Initialized(&up);
                    if (up) {
                        MPI_Comm_rank(mpiContext().comm, &rk);
                        MPI_Comm_size(mpiContext().comm, &np);
                    }
#endif
                    std::fprintf(
                        stderr,
                        "[DUALW] call=%d np=%d rk=%d rank=%ld nobs=%ld "
                        "sigma2=%.17g y.norm=%.17g p.norm=%.17g "
                        "S0=%.17g Smin=%.17g dualw.norm=%.17g "
                        "dualw.max=%.17g\n",
                        dbg_call, np, rk, (long)hssvd_basis_.rank(),
                        (long)hssvd_basis_.numObs(), total_sigma2, y.norm(),
                        hssvd_p_.norm(),
                        hssvd_basis_.singularValues().size() > 0
                            ? hssvd_basis_.singularValues()(0)
                            : 0.0,
                        hssvd_basis_.singularValues().size() > 0
                            ? hssvd_basis_.singularValues()(
                                  hssvd_basis_.singularValues().size() - 1)
                            : 0.0,
                        hssvd_dual_predict_weights_.norm(),
                        hssvd_dual_predict_weights_.size() == 0
                            ? 0.0
                            : hssvd_dual_predict_weights_.cwiseAbs()
                                  .maxCoeff());
                }
            }
        } else {
            hssvd_dual_predict_weights_.resize(0);
            hssvd_dual_force_jacobian_weights_.resize(0, 0);
        }
        if (weights.alpha.size() == y.size() && weights.alpha.allFinite())
            record_posterior_quadratic(y.dot(weights.alpha));
        b.resize(0);
        return;
    }
    hssvd_p_.resize(0);
#ifdef GPR_LINALG_SCALAPACK
    if (usesRankOwnedMixturePosterior()) {
        b.resize(0);
        a.resize(0);
        return;
    }
#endif
#ifdef GPR_PREDICT_VIA_PCG
    // The iterative reference solves the same regularized covariance as the
    // direct path. Preconditioner quality controls work; acceptance requires
    // the explicitly evaluated residual of the original system.
    //
    // Regularization includes jitter and the configured diagonal correction.
    const int m = static_cast<int>(y.size());

    EigenMatrix K_dense;
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K_dense,
                                     /*serial_per_rank=*/true);
    if (jitter_sigma2 > 0.0) {
        K_dense.diagonal().array() += jitter_sigma2;
    }
    if (use_correction_) {
        const double K_sum = K_dense.diagonal().sum();
        const double denom = 1.0 / correction_eps_ - static_cast<double>(m) * m;
        if (std::abs(denom) > 1e-30) {
            const double corr = K_sum * K_sum / denom;
            K_dense.diagonal().array() += corr;
        }
    }

    // A replicated Cholesky preconditioner supplies a numerical reference for
    // the iterative path. Its cubic setup cost offers no factorization saving.
    Eigen::LLT<EigenMatrix> full_llt(K_dense);
    if (full_llt.info() != Eigen::Success) {
        calculateMeanPrediction(y);
        calculatePosteriorMeanPrediction(y);
        return;
    }

    const auto apply_K = [&](const Eigen::VectorXd& p) -> Eigen::VectorXd {
        return (K_dense * p).eval();
    };
    const auto apply_M_inv = [&](const Eigen::VectorXd& r) -> Eigen::VectorXd {
        return full_llt.solve(r);
    };

    linalg::PCGSettings pcg_settings;
    pcg_settings.rtol = 1e-12;
    pcg_settings.max_iterations = static_cast<int>(2 * m);
    auto pcg_result =
        linalg::preconditioned_cg(apply_K, apply_M_inv, y, pcg_settings);
    // An unconverged Krylov solve does not give slightly wrong representer
    // weights; it gives weights that are unconstrained in the directions the
    // solver never explored (Wenger et al., NeurIPS 2022,
    // DOI 10.48550/arxiv.2205.15449). Nothing downstream carries that
    // computational uncertainty, and the posterior variance is computed from a
    // separate path that would report the same confidence either way, so a
    // silent non-convergence here reads as a converged fit. Fall back to the
    // direct solve, exactly as a failed preconditioner factorization does.
    if (!pcg_result.converged) {
        log_man << "PCG did not converge after " << pcg_result.iterations
                << " iterations (relative residual "
                << pcg_result.final_residual
                << "); falling back to the direct solve\n";
        calculateMeanPrediction(y);
        calculatePosteriorMeanPrediction(y);
        return;
    }
    a = permuteTrainingVector(pcg_result.x);
    if (pcg_result.x.size() == y.size() && pcg_result.x.allFinite())
        record_posterior_quadratic(y.dot(pcg_result.x));
    b.resize(0);
    // LOO calibration from the same factor the mean used: q = diag(K^-1)
    // as the column norms of L^-1, alpha = the natural-order PCG solution
    // (the median z^2 is order-free). Previously this branch never set the
    // factor, so the dense backend reported 1.0 while the stable basis
    // reported the statistic.
    if (m >= 2) {
        const EigenMatrix L_dense = full_llt.matrixL();
        const Eigen::VectorXd q =
            backend().forward_solve_mat_colwise_squared_norm(
                L_dense, EigenMatrix::Identity(m, m));
        if (q.size() == pcg_result.x.size()) {
            hssvd_variance_calibration_factor_ =
                looVarianceCalibrationFactor(pcg_result.x, q);
        }
    }
#else
    calculateMeanPrediction(y);
    calculatePosteriorMeanPrediction(y);
    // Calibration uses the same alpha and inverse diagonal on every backend.
    // Both vectors share the factor's training permutation; the median is
    // independent of that ordering.
    if (a.size() >= 2 && hasTrainingCholeskyFactor(a.size())) {
        if (rigid_deflation_.isActiveForFullOrder(a.size())) {
            const Eigen::VectorXd a_full = a + rigid_deflation_.a_rigid;
            const Eigen::VectorXd& inverse_diagonal =
                trainingInverseDiagonalInFactorLayout();
            if (inverse_diagonal.size() == a_full.size()) {
                hssvd_variance_calibration_factor_ =
                    looVarianceCalibrationFactor(a_full, inverse_diagonal);
            }
            return;
        }
        if (training_inverse_diagonal_.size() != a.size()) {
            int unit_calibration = looCalibrationIsUnityFromCholeskyDiagonal(
                a, trainingCholeskyDiagonal());
#ifdef GPR_LINALG_SCALAPACK
            if (scalapack_state_->training_cholesky_is_distributed) {
                auto& state = backend().distributed();
                if (state.nprocs() > 1)
                    MPI_Allreduce(MPI_IN_PLACE, &unit_calibration, 1, MPI_INT,
                                  MPI_MIN, state.world_comm());
            }
#endif
            if (!unit_calibration) {
                const Eigen::VectorXd bounds = blockPrecisionLowerBounds(
                    L, a.size()
#ifdef GPR_LINALG_SCALAPACK
                           ,
                    scalapack_state_->training_cholesky_is_distributed
                        ? &backend().distributed()
                        : nullptr
#endif
                );
                unit_calibration =
                    detail::precisionBoundsCertifyUnitCalibration(a, bounds);
#ifdef GPR_LINALG_SCALAPACK
                if (scalapack_state_->training_cholesky_is_distributed) {
                    auto& state = backend().distributed();
                    if (state.nprocs() > 1)
                        MPI_Allreduce(MPI_IN_PLACE, &unit_calibration, 1,
                                      MPI_INT, MPI_MIN, state.world_comm());
                }
#endif
            }
            if (unit_calibration) {
                hssvd_variance_calibration_factor_ = 1.0;
                return;
            }
        }
        const Eigen::VectorXd& inverse_diagonal =
            trainingInverseDiagonalInFactorLayout();
        if (inverse_diagonal.size() == a.size()) {
            hssvd_variance_calibration_factor_ =
                looVarianceCalibrationFactor(a, inverse_diagonal);
        }
    }
#endif
}

Eigen::VectorXd GaussianProcessRegression::trainingCholeskyDiagonal() const
{
    const Eigen::Index order = a.size();
    if (!hasTrainingCholeskyFactor(order)) return {};
    if (L.rows() == order && L.cols() == order) return L.diagonal();
#ifdef GPR_LINALG_SCALAPACK
    auto& state = backend().distributed();
    Eigen::VectorXd diagonal = Eigen::VectorXd::Zero(order);
    const int* descriptor = state.cached_L_desc();
    for (int i = 0; i < order; ++i) {
        const int owner_row = (i / state.block_size()) % state.nprow();
        const int owner_col = (i / state.block_size()) % state.npcol();
        if (owner_row != state.myrow() || owner_col != state.mycol()) continue;
        const int row = state.local_index_for_global(
            i, state.block_size(), state.myrow(), state.nprow());
        const int column = state.local_index_for_global(
            i, state.block_size(), state.mycol(), state.npcol());
        diagonal(i) = state.cached_L()[row + static_cast<std::size_t>(column) *
                                                 descriptor[8]];
    }
    linalg::replicate_owned_values(diagonal.data(), diagonal.size(),
                                   state.communication()->view());
    return diagonal;
#else
    return {};
#endif
}

const Eigen::VectorXd&
GaussianProcessRegression::trainingInverseDiagonalInFactorLayout() const
{
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        if (training_inverse_diagonal_.size() != device_posterior_->order()) {
            training_inverse_diagonal_ =
                device_posterior_->downloadInverseDiagonal();
            ++inverse_diagonal_builds_for_testing_;
        }
        return training_inverse_diagonal_;
    }
#endif
    if (training_inverse_diagonal_.size() == a.size() ||
        !hasTrainingCholeskyFactor(a.size()))
        return training_inverse_diagonal_;
#ifdef GPR_LINALG_SCALAPACK
    if (scalapack_state_->training_cholesky_is_distributed) {
        training_inverse_diagonal_ =
            backend().cholesky_inverse_diagonal_distributed(
                L, static_cast<int>(a.size()));
    } else if (rigid_deflation_.isActiveForFullOrder(a.size())) {
        training_inverse_diagonal_ =
            rigid_deflation_.fullInverseDiagonalFromFactor(L);
    } else {
        const EigenMatrix inverse_factor =
            L.template triangularView<Eigen::Lower>().solve(
                EigenMatrix::Identity(a.size(), a.size()));
        training_inverse_diagonal_ =
            inverse_factor.colwise().squaredNorm().transpose();
    }
#else
    if (rigid_deflation_.isActiveForFullOrder(a.size())) {
        training_inverse_diagonal_ =
            rigid_deflation_.fullInverseDiagonalFromFactor(L);
    } else {
        training_inverse_diagonal_ = trainingSolver().quadraticDiagonal(
            EigenMatrix::Identity(a.size(), a.size()));
    }
#endif
    ++inverse_diagonal_builds_for_testing_;
    return training_inverse_diagonal_;
}

EigenMatrix GaussianProcessRegression::trainingLowerForTesting() const
{
#ifdef GPR_LINALG_SCALAPACK
    if (scalapack_state_->training_cholesky_is_distributed) {
        const auto& state = backend().distributed();
        if (!state.cached_L_owned_by(this) || state.cached_n() <= 0) return {};
        const int n = state.cached_n();
        EigenMatrix lower = state.gather(state.cached_L(), state.cached_L_desc(),
                                         n, n, true);
        lower.template triangularView<Eigen::StrictlyUpper>().setZero();
        return lower;
    }
#endif
    return getL().template triangularView<Eigen::Lower>();
}

#ifdef GPR_LINALG_SCALAPACK
EigenMatrix GaussianProcessRegression::wholeRankCachedCholeskyFactor() const
{
    auto& st = backend().distributed();
    if (st.nprocs() != 1 || !st.has_cached_L() || st.cached_n() <= 0)
        return EigenMatrix();
    const int n = st.cached_n();
    const int* desc = st.cached_L_desc();
    const int lld = desc ? std::max(desc[8], n) : n;
    Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> whole(
        st.cached_L(), n, n, Eigen::OuterStride<>(lld));
    EigenMatrix L_whole = EigenMatrix::Zero(n, n);
    L_whole.template triangularView<Eigen::Lower>() = whole;
    return L_whole;
}
#endif

void GaussianProcessRegression::refreshHssvdDualForceJacobianWeights()
{
    hssvd_dual_force_jacobian_weights_.resize(0, 0);
    hssvd_dual_alpha_k_prepared_ = SexpatCF::PreparedAlphaK{};
    const Eigen::Index ntrain = hssvd_train_qtil_.rows();
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    if (ntrain <= 0 || dfeat <= 0 ||
        static_cast<Eigen::Index>(hssvd_train_jtil_.size()) != ntrain)
        return;

    const Eigen::Index total_weights = hssvd_dual_predict_weights_.size();
    if (total_weights <= ntrain || total_weights % ntrain != 0) return;
    const Eigen::Index dof = total_weights / ntrain - 1;
    if (dof <= 0) return;

    for (const auto& Ji: hssvd_train_jtil_)
        if (Ji.rows() != dfeat || Ji.cols() != dof) return;

    if (sexpat_cov_func != nullptr &&
        full_cartesian_training_dimension_ == dof &&
        R_matrix.rows() == total_weights && R_matrix.cols() == dof + 1 &&
        R_matrix.rows() >= ntrain) {
        const Coord x_train = R_matrix.topRows(ntrain);
        SexpatCF::PreparedAlphaK prepared;
        if (sexpat_cov_func->prepareAlphaK(
                x_train, hssvd_dual_predict_weights_.head(ntrain),
                hssvd_dual_predict_weights_, prepared)) {
            hssvd_dual_alpha_k_prepared_ = std::move(prepared);
        }
    }

    hssvd_dual_force_jacobian_weights_ = descriptorForceJacobianWeights(
        hssvd_dual_alpha_k_prepared_, hssvd_train_jtil_,
        hssvd_dual_predict_weights_);
}

Eigen::MatrixXd GaussianProcessRegression::descriptorForceJacobianWeights(
    const SexpatCF::PreparedAlphaK& alpha_k,
    const std::vector<Eigen::MatrixXd>& train_jtil,
    const Eigen::VectorXd& predict_weights) const
{
    const Eigen::Index ntrain = static_cast<Eigen::Index>(train_jtil.size());
    const Eigen::Index dfeat = hssvd_l_feat_.size();
    Eigen::MatrixXd weights = Eigen::MatrixXd::Zero(ntrain, dfeat);
    if (ntrain <= 0 || predict_weights.size() % ntrain != 0) return weights;
    const Eigen::Index dof = predict_weights.size() / ntrain - 1;

    // Each inverse-distance feature row is +du/dx_a on atom a and -du/dx_a
    // on a moving partner b, so its weight is (w_a - w_b) . du/dx_a / l_k.
    // The predictor contracts that difference with a compensated sum; a
    // plain J^T w here cancels the translation part of large weights only
    // to rounding, and the Hessian would no longer differentiate the mean.
    if (alpha_k.valid && alpha_k.num_train == ntrain) {
        if (!hssvd_l_feat_.allFinite() || !(hssvd_l_feat_.array() > 0.0).all())
            throw std::logic_error(
                "descriptor length scales must be finite and positive");
        if (alpha_k.cutoff_rows.empty() &&
            static_cast<Eigen::Index>(alpha_k.pairs.size()) == dfeat &&
            static_cast<Eigen::Index>(alpha_k.c_p_train.size()) ==
                ntrain * dfeat) {
            for (Eigen::Index i = 0; i < ntrain; ++i)
                for (Eigen::Index k = 0; k < dfeat; ++k)
                    weights(i, k) = alpha_k.c_p_train[static_cast<std::size_t>(
                                        i * dfeat + k)] /
                                    hssvd_l_feat_(k);
            return weights;
        }
        if (static_cast<Eigen::Index>(alpha_k.cutoff_rows.size()) == ntrain &&
            static_cast<Eigen::Index>(alpha_k.cutoff_gradient_weights.size()) ==
                ntrain) {
            // Cutoff rows hold only the pairs present at each geometry; an
            // absent pair is a zero row of the dense Jacobian.
            const auto keys = InverseDistanceDescriptor::featurePairs(
                sexpat_cov_func->getConfInfo(),
                sexpat_cov_func->farFieldRadius());
            if (static_cast<Eigen::Index>(keys.size()) != dfeat)
                throw std::logic_error(
                    "descriptor pair vocabulary does not match its length "
                    "scales");
            std::map<std::pair<Eigen::Index, Eigen::Index>, Eigen::Index>
                feature;
            for (Eigen::Index k = 0; k < dfeat; ++k)
                feature.emplace(keys[static_cast<std::size_t>(k)], k);
            for (Eigen::Index i = 0; i < ntrain; ++i) {
                const auto& row =
                    alpha_k.cutoff_rows[static_cast<std::size_t>(i)];
                const auto& contracted =
                    alpha_k
                        .cutoff_gradient_weights[static_cast<std::size_t>(i)];
                for (std::size_t j = 0; j < row.size(); ++j) {
                    const Eigen::Index k =
                        feature.at({row[j].first, row[j].second});
                    weights(i, k) = contracted[j] / hssvd_l_feat_(k);
                }
            }
            return weights;
        }
    }

    for (Eigen::Index i = 0; i < ntrain; ++i) {
        const Eigen::MatrixXd& Ji = train_jtil[static_cast<std::size_t>(i)];
        Eigen::RowVectorXd gi = Eigen::RowVectorXd::Zero(dfeat);
        for (Eigen::Index c = 0; c < dof; ++c) {
            const double wG = predict_weights(ntrain + c * ntrain + i);
            gi.noalias() += wG * Ji.col(c).transpose();
        }
        weights.row(i) = gi;
    }
    return weights;
}

void GaussianProcessRegression::calculateMeanPrediction(
    const Eigen::VectorXd& y)
{
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        device_posterior_->setTargets(permuteTrainingVector(y));
        device_targets_placeholder_ = false;
        a.resize(0);
        recordHyperparameterDataTerm(static_cast<double>(y.size()),
                                     device_posterior_->objectiveParts()[1]);
        return;
    }
#endif
    // This function mimics the following MATLAB code
    // b = L\[E_all;G_all(:)];
    const Eigen::VectorXd y_perm = permuteTrainingVector(y);
    if (rigid_deflation_.isActiveForFullOrder(y_perm.size())) {
        rigid_deflation_.updateTargetStats(y_perm);
        b = trainingSolver().whiten(rigid_deflation_.projectVector(y_perm));
    } else {
        b = trainingSolver().whiten(y_perm);
    }
    recordHyperparameterDataTerm(static_cast<double>(y.size()), b.dot(b));
}

// Conditioning on y_0 makes a prediction of E(x) - y_0 equivalent to
// predicting E(x). Work with the difference when adding the constant
// would discard at least half the significand of the signal.
Eigen::VectorXd GaussianProcessRegression::predictionEnergyReference()
{
    const auto n = R_matrix.rows();
    if (n == 0 || !const_cov_fun || !sexpat_cov_func ||
        rigid_deflation_.active || !hasTrainingCholeskyFactor(n))
        return {};
    const double offset = const_cov_fun->getConstSigma2();
    const double signal = sexpat_cov_func->getMagnSigma2();
    if (!(offset > 0.0 && signal > 0.0) ||
        offset < std::ldexp(signal, std::numeric_limits<double>::digits / 2))
        return {};
#ifdef GPR_LINALG_SCALAPACK
    const auto& signature = scalapack_state_->distributed_factor_signature;
    const auto& column = signature.reference_column;
#else
    const auto& signature = serial_factor_signature_;
    const auto& column = serial_reference_column_;
#endif
    if (!signature.valid || column.size() != n ||
        signature.constant.size() != n || signature.constant(0) == 0.0)
        return {};
    Eigen::VectorXd reference = column;
#ifdef GPR_LINALG_SCALAPACK
    // Column zero has one owner per row, including the observation noise.
    backend().ordered_sum_bcast(reference.data(), static_cast<int>(n));
#endif
    return reference;
}

void GaussianProcessRegression::calculatePotential(Observation& image1)
{
    reconcilePredictiveFactorWithHyperparameters();
#ifdef GPR_LINALG_KOKKOS
    // When descriptor weights are ready and the Cartesian weights carry large
    // rigid-nullspace amplification, route through the descriptor-space
    // predictor so translation weights cancel identically like the analytic
    // descriptor Hessian. Well-conditioned fits stay resident on device.
    const bool need_descriptor_cancellation =
        descriptor_predictor_ready_ && !use_hssvd_backend_ &&
        hssvd_dual_predict_weights_.size() == R_matrix.rows() &&
        hssvd_train_qtil_.rows() > 0 &&
        hssvd_dual_predict_weights_.cwiseAbs().maxCoeff() > 1.0e4;
    if (!need_descriptor_cancellation && predictDevicePosterior(image1, false))
        return;
#endif
    if (atomic_environment_model_) {
        calculateAtomicEnvironmentPotential(image1);
        return;
    }
    // NOTE: C is a truncated covariance!

    Index_t N_im = image1.R.rows();
    Index_t D = image1.R.cols();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK;
    Eigen::VectorXd EG_R;
    aux::AuxiliaryFunctionality aux_func;

    // [repmat(R,D+1,1),reshape(repmat(0:D,N_im,1),[],1)]
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    // When the most recent Cholesky rescue in decomposeCovarianceMatrix fails,
    // `a` can retain a size from a differently-sized training set. Emit NaN
    // for energy/gradient so the caller's existing "Energy is not finite"
    // path handles the failure cleanly; the path is wired into the SCG/dimer
    // outer loops as a retry signal. Same NaN-fallback when the model has no
    // training data.
    // at all (R_matrix empty): the per-tile cross-cov assembly downstream
    // would otherwise dereference weights[0] on a zero-size alpha.
    if (R_matrix.rows() == 0 || a.size() == 0 || R_matrix.rows() != a.size()) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        for (Index_t i = 0; i < N_im; ++i)
            image1.E(0, i) = nan;
        for (Index_t i = 0; i < N_im; ++i)
            for (Index_t j = 0; j < D; ++j)
                image1.G(i, j) = nan;
        ++num_of_potential_calls;
        return;
    }

    // HS-SVD cancellation-free force path: predict energy + Cartesian forces
    // from the stable basis (predictEnergy/Gradient on the reduced coeff p),
    // never forming the ill-conditioned alpha = K^{-1} y. This is what makes
    // the HS-SVD path numerically robust WITHOUT output normalization. Gated
    // behind the backend (off by default; production path unchanged).
    if (use_hssvd_backend_ && hssvd_basis_valid_ &&
        hssvd_basis_.numObs() == energy_and_gradient.size() &&
        hssvd_p_.size() > 0 && hssvd_mean_feat_.size() > 0) {
        predictPotentialHssvd(image1);
        return;
    }
    // The descriptor shortcut assembles the full cross covariance for a
    // nonzero constant prior. Center first if that sum would lose the signal.
    const Eigen::VectorXd reference = predictionEnergyReference();
    const bool translate = reference.size() > 0 && reference.size() == a.size() &&
                           b.size() == a.size();
    if (!translate && descriptor_predictor_ready_ && !use_hssvd_backend_ &&
        hssvd_dual_predict_weights_.size() == R_matrix.rows() &&
        hssvd_train_qtil_.rows() > 0) {
        predictPotentialHssvdDual(image1);
        return;
    }

#ifdef GPR_LINALG_SCALAPACK
    Eigen::VectorXd a_unpermuted =
        hasTrainingPermutation()
            ? gpr::unpermuteVector(a, training_permutation_)
            : a;
    // Conditioning symptom on the live force path: alpha = K^{-1} y. With
    // O(1-10) eV / (eV/A) targets, max|alpha| >> ~1e2 means K^{-1} is
    // amplifying (ill-conditioned), so mu = sum alpha_i k_i cancels large
    // terms and 1 ULP anywhere blows up. Defined in EnergyGradient.cpp.
    if (a_unpermuted.size() > 0) {
        const double amax = a_unpermuted.cwiseAbs().maxCoeff();
        if (amax > g_max_abs_alpha) g_max_abs_alpha = amax;
    }
    Eigen::VectorXd EG_R_local = Eigen::VectorXd::Zero(R_mod.rows());
    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    auto& _pp = predict_profile();
    if (profile_predict_mean_) {
        _pp.enabled.store(true, std::memory_order_relaxed);
    }
    const auto _t0 = std::chrono::steady_clock::now();
    if (!translate)
        accumulateCrossCovarianceMatVecLocal(
            R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2, *const_cov_fun,
            a_unpermuted, EG_R_local,
            scalapack_state_->training_cholesky_is_distributed, true);
    const auto _t1 = std::chrono::steady_clock::now();
    {
        // Alpha-K Path 2 (Schmitz/Chmiela JPCL 2022 eq.6):
        // per-test-point per-pair predict-mean, bypassing the
        // (D_train x D_test) accumulator sub-block loop.
        if (use_alpha_k_predict_mean_ && sexpat_cov_func &&
            full_cartesian_training_dimension_ == D &&
            static_cast<Eigen::Index>(D) + 1 > 0 &&
            R_matrix.rows() % (static_cast<Eigen::Index>(D) + 1) == 0 &&
            !sexpat_cov_func->usesManifoldChart() &&
            !sexpat_cov_func->usesGeodesicHeatKernel()) {
            // R_matrix is the per-observation training matrix with each
            // training POSITION repeated (D + 1) times (one row per
            // energy + per gradient component). Extract the unique
            // training positions for the alpha-K predict: the first
            // num_train_pts rows (the energy-observation slab; matches
            // extractCoordinatesByIndex(x, ind, 0, x_loc_0)).
            const Eigen::Index num_train_pts = R_matrix.rows() / (D + 1);
            // a_unpermuted layout: [alpha_E (num_train_pts entries),
            // alpha_G for d=1 (num_train_pts), ..., alpha_G for d=D
            // (num_train_pts)]. predictMeanAlphaK indexes
            // alpha_G_flat[d * num_train + i] -- the SAME layout.

            Eigen::VectorXd alpha_k_mean = Eigen::VectorXd::Zero(R_mod.rows());
            Eigen::VectorXd mu_E_out = Eigen::VectorXd::Zero(N_im);
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                          Eigen::RowMajor>
                mu_G_out = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                         Eigen::RowMajor>::Zero(N_im, D);

            // The training points are contracted in chunks of a fixed size
            // that does not depend on the rank count. A chunk is evaluated
            // whole on one rank, so its partial means are a function of its
            // contents alone, and the chunk partials enter exact accumulators
            // whose merge is an integer sum. The reduced mean therefore
            // carries the same bits at every rank count, at one rank as well,
            // which contracts every chunk itself. A training set of one chunk
            // is the full contraction.
            constexpr Eigen::Index kAlphaKChunk = 64;
            const Eigen::Index chunks =
                (num_train_pts + kAlphaKChunk - 1) / kAlphaKChunk;
            int mpi_np = 1, mpi_rank = 0;
            if (chunks > 1 &&
                scalapack_state_->training_cholesky_is_distributed) {
                auto& alpha_st = backend().distributed();
                alpha_st.initialize();
                mpi_np = alpha_st.nprocs();
                mpi_rank = alpha_st.myrank();
            }

            // Cache PreparedAlphaK across inner GP surface evaluations that
            // reuse identical training rows, weights, and kernel parameters.
            const Eigen::VectorXd current_theta =
                sexpat_cov_func->combineParameters();
            const AtomsConfiguration& current_conf =
                sexpat_cov_func->getConfInfo();
            const double current_far_radius = sexpat_cov_func->farFieldRadius();
            const EigenMatrix current_x_train = R_matrix.topRows(num_train_pts);
            const auto same_bytes = [](const auto& lhs, const auto& rhs) {
                return lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols() &&
                       (lhs.size() == 0 ||
                        std::memcmp(
                            lhs.data(), rhs.data(),
                            static_cast<std::size_t>(lhs.size()) *
                                sizeof(typename std::decay_t<
                                       decltype(lhs)>::Scalar)) == 0);
            };
            auto& cache = alpha_k_predict_cache_;
            const bool cache_hit =
                cache.valid && cache.num_train_pts == num_train_pts &&
                cache.dof == D && cache.mpi_np == mpi_np &&
                cache.mpi_rank == mpi_rank &&
                detail::sameSexpatGeometry(cache.conf_info, current_conf,
                                           cache.far_field_radius,
                                           current_far_radius) &&
                same_bytes(cache.theta, current_theta) &&
                same_bytes(cache.alpha, a_unpermuted) &&
                same_bytes(cache.x_train, current_x_train);

            if (!cache_hit) {
                cache.valid = false;
                cache.chunks.clear();
                if (chunks <= 1) {
                    SexpatCF::PreparedAlphaK prepared;
                    (void)sexpat_cov_func->prepareAlphaK(
                        current_x_train, a_unpermuted.head(num_train_pts),
                        a_unpermuted, prepared);
                    cache.chunks.push_back(std::move(prepared));
                } else {
                    Eigen::VectorXd alpha_G_flat_slice;
                    for (Eigen::Index chunk = mpi_rank; chunk < chunks;
                         chunk += mpi_np) {
                        const Eigen::Index slice_start = chunk * kAlphaKChunk;
                        const Eigen::Index slice_count = std::min<Eigen::Index>(
                            kAlphaKChunk, num_train_pts - slice_start);
                        const EigenMatrix x_train_slice =
                            R_matrix.middleRows(slice_start, slice_count);
                        const Eigen::VectorXd alpha_E_slice =
                            a_unpermuted.segment(slice_start, slice_count);
                        // Re-pack alpha_G_flat for the train-slice layout
                        // predictMeanAlphaK expects: entry
                        // [d * slice_count + i] = full alpha
                        // [d * num_train_full + (slice_start + i)].
                        alpha_G_flat_slice.resize(slice_count * (D + 1));
                        for (Eigen::Index d = 0; d <= D; ++d) {
                            alpha_G_flat_slice.segment(d * slice_count,
                                                       slice_count) =
                                a_unpermuted.segment(
                                    d * num_train_pts + slice_start,
                                    slice_count);
                        }
                        SexpatCF::PreparedAlphaK prepared;
                        (void)sexpat_cov_func->prepareAlphaK(
                            x_train_slice, alpha_E_slice, alpha_G_flat_slice,
                            prepared);
                        cache.chunks.push_back(std::move(prepared));
                    }
                }
                cache.num_train_pts = num_train_pts;
                cache.dof = D;
                cache.mpi_np = mpi_np;
                cache.mpi_rank = mpi_rank;
                cache.far_field_radius = current_far_radius;
                cache.conf_info = current_conf;
                cache.theta = current_theta;
                cache.alpha = a_unpermuted;
                cache.x_train = current_x_train;
                cache.valid = true;
            }

            const double nan = std::numeric_limits<double>::quiet_NaN();
            if (chunks <= 1) {
                const auto& prepared = cache.chunks.front();
                if (!prepared.valid) {
                    mu_E_out.setConstant(nan);
                    mu_G_out.setConstant(nan);
                } else {
                    sexpat_cov_func->predictMeanAlphaKPrepared(
                        prepared, image1.R, mu_E_out, mu_G_out);
                }
            } else {
                // Reduce energy and gradient channels together. The chunk
                // boundaries and the order within each channel stay fixed.
                std::vector<linalg::ExactAccumulator<1>> means(
                    static_cast<std::size_t>(N_im) *
                    (static_cast<std::size_t>(D) + 1));
                auto* mean_E = means.data();
                auto* mean_G = mean_E + N_im;
                Eigen::VectorXd mu_E_chunk(N_im);
                Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                              Eigen::RowMajor>
                    mu_G_chunk(N_im, D);
                for (const auto& prepared_chunk: cache.chunks) {
                    if (!prepared_chunk.valid) {
                        mu_E_chunk.setConstant(nan);
                        mu_G_chunk.setConstant(nan);
                    } else {
                        mu_E_chunk.setZero();
                        mu_G_chunk.setZero();
                        sexpat_cov_func->predictMeanAlphaKPrepared(
                            prepared_chunk, image1.R, mu_E_chunk, mu_G_chunk);
                    }
                    for (Eigen::Index m = 0; m < N_im; ++m) {
                        mean_E[static_cast<std::size_t>(m)].add(mu_E_chunk(m));
                        for (Eigen::Index d = 0; d < D; ++d)
                            mean_G[static_cast<std::size_t>(m * D + d)].add(
                                mu_G_chunk(m, d));
                    }
                }
                if (mpi_np > 1)
                    backend().exact_sum_bcast(means.data(), means.size());
                for (Eigen::Index m = 0; m < N_im; ++m) {
                    mu_E_out(m) = mean_E[static_cast<std::size_t>(m)].value();
                    for (Eigen::Index d = 0; d < D; ++d)
                        mu_G_out(m, d) =
                            mean_G[static_cast<std::size_t>(m * D + d)].value();
                }
            }

            // Splice mu_E + mu_G into alpha_k_mean using the column-major
            // (m, d) layout matching image1.E / image1.G downstream.
            const Eigen::Index eg_need = static_cast<Eigen::Index>(N_im) *
                                         (static_cast<Eigen::Index>(D) + 1);
            if (eg_need < static_cast<Eigen::Index>(N_im) ||
                alpha_k_mean.size() < eg_need) {
                EG_R_local.setConstant(
                    std::numeric_limits<double>::quiet_NaN());
            } else {
                for (Index_t m = 0; m < N_im; ++m) {
                    alpha_k_mean(m) += mu_E_out(m);
                }
                for (Index_t d = 0; d < D; ++d) {
                    for (Index_t m = 0; m < N_im; ++m) {
                        alpha_k_mean(N_im + d * N_im + m) += mu_G_out(m, d);
                    }
                }
                EG_R_local += alpha_k_mean;
            }
        } else if (sexpat_cov_func != nullptr) {
            Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
            accumulateCrossCovarianceMatVecLocal(
                R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
                *sexpat_cov_func, a_unpermuted, tmp,
                scalapack_state_->training_cholesky_is_distributed, true);
            EG_R_local += tmp;
        }
    }
    const auto _t2 = std::chrono::steady_clock::now();
    if (profile_predict_mean_) {
        const auto to_ns = [](auto a, auto b) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a)
                .count();
        };
        _pp.nanos_const.fetch_add(to_ns(_t0, _t1), std::memory_order_relaxed);
        _pp.nanos_sexpat.fetch_add(to_ns(_t1, _t2), std::memory_order_relaxed);
        _pp.nanos_total.fetch_add(to_ns(_t0, _t2), std::memory_order_relaxed);
        _pp.calls.fetch_add(1, std::memory_order_relaxed);
    }

    // accumulateCrossCovarianceMatVecLocal() already returns the assembled
    // prediction vector on every rank. Reducing again here scales the final
    // prediction by nprocs and breaks multi-rank correctness.
    EG_R = EG_R_local;
#else
    if (translate)
        evaluateSignalCrossCovariance(R_matrix, R_mod, R_indices, R_mod_ind,
                                      KK, false);
    else
        evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);

    // EG_R = KK'*a. Compensated and the named modes share
    // evaluateStoredProduct. Compensated mode sums each TwoProductFMA
    // expansion with ExactSum and rounds once, so 2^54 + 1 - 2^54 stays 1
    // and a residual below the running Neumaier correction is kept.
    EG_R.resize(KK.cols());
    const auto product_mode = linalg::productMode();
    // Columns are the energy and the force components of each test point.
    // The local executor divides columns among workers. No dot product
    // crosses a worker boundary.
    linalg::contractPredictionMatrix(KK.data(), static_cast<int>(KK.rows()),
                                     static_cast<int>(KK.cols()), a.data(),
                                     EG_R.data(), product_mode);
#endif

    const Eigen::Index eg_need =
        static_cast<Eigen::Index>(N_im) * (static_cast<Eigen::Index>(D) + 1);
    if (eg_need < static_cast<Eigen::Index>(N_im) || EG_R.size() < eg_need) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        image1.E.resize(1, N_im);
        image1.G.resize(N_im, D);
        image1.E.setConstant(nan);
        image1.G.setConstant(nan);
        ++num_of_potential_calls;
        return;
    }

    if (translate) {
        // L(0,0) b(0) is the first target. Subtracting the first
        // covariance column cancels the constant before contraction.
        const double pivot =
            std::sqrt(const_cov_fun->getConstSigma2() + reference(0));
        const double origin = std::fma(pivot, b(0), -safemath::dot2(reference, a));
        EG_R.head(N_im).array() += origin;
    }

    // E_R = EG_R(1:N_im,1);
    image1.E.resize(1, N_im);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(EG_R.data(), N_im);

    // G_R = reshape(EG_R((N_im+1):end,1),N_im,D);
    // EG_R stores gradient columns contiguously in column-major order, so we
    // use a ColMajor map and assign to RowMajor G.
    image1.G.resize(N_im, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        EG_R.data() + N_im, N_im, D);

    ++num_of_potential_calls;
}

bool GaussianProcessRegression::canCertifyPosteriorMeanPrediction() const
{
    if (atomic_environment_model_ || active_posterior_ ||
        (rff_replaces_exact_ && rff_model_.isBuilt()) ||
        uncertainty_mode_ != UncertaintyMode::MAP || use_hssvd_backend_ ||
        hasDevicePosterior()) {
        return false;
    }
    bool distributed_factor = false;
#ifdef GPR_LINALG_SCALAPACK
    if (scalapack_state_ &&
        scalapack_state_->training_cholesky_is_distributed) {
        if (backend().distributed().nprocs() > 1) return false;
        distributed_factor = true;
    }
#endif
    if (y_scale_ != 1.0 || y_mean_ != 0.0 || priorMeanActive() ||
        secant_quadratic_prior_active_) {
        return false;
    }
    const Eigen::Index n = R_matrix.rows();
    if (n <= 0 || R_matrix.cols() <= 1 || R_indices.size() != n ||
        energy_and_gradient.size() != n || !energy_and_gradient.allFinite() ||
        sexpat_cov_func == nullptr) {
        return false;
    }
    if (rigid_deflation_.isActiveForFullOrder(n) ||
        !hasTrainingCholeskyFactor(n)) {
        return false;
    }
    if (!distributed_factor &&
        (L.rows() != n || L.cols() != n || !L.allFinite())) {
        return false;
    }
    return true;
}

bool GaussianProcessRegression::tryPredictCertifiedPotential(
    Observation& query, safemath::AdaptiveQueryOptions options,
    safemath::AdaptiveQueryStats* stats)
{
    if (stats != nullptr) *stats = safemath::AdaptiveQueryStats{};
    reconcilePredictiveFactorWithHyperparameters();
    if (!canCertifyPosteriorMeanPrediction()) return false;
    if (options.max_steps == 0) return false;
    const Eigen::Index expected_dof = R_matrix.cols() - 1;
    if (query.R.rows() <= 0 || expected_dof <= 0 ||
        query.R.cols() != expected_dof || !query.R.allFinite()) {
        return false;
    }

    const Eigen::Index n = R_matrix.rows();
    const Eigen::Index N_im = query.R.rows();
    const Eigen::Index D = query.R.cols();
    const Eigen::Index eg_need = N_im * (D + 1);
    if (eg_need <= 0) return false;

    const bool saved_cov_evaluated = is_training_cov_matrix_evaluated;
    struct RestoreCovFlag {
        bool& flag;
        bool saved;
        ~RestoreCovFlag()
        {
            flag = saved;
        }
    } restore_cov_flag{is_training_cov_matrix_evaluated, saved_cov_evaluated};

    EigenMatrix K;
    evaluateTrainingCovarianceMatrix(R_matrix, R_indices, K,
                                     /*serial_per_rank=*/true,
                                     /*include_constant=*/true,
                                     /*include_noise=*/true);
    if (K.rows() != n || K.cols() != n || !K.allFinite()) return false;
    K = K.selfadjointView<Eigen::Lower>();
    if (hasTrainingPermutation())
        K = gpr::permuteSymmetricMatrix(K, training_permutation_);

    Eigen::VectorXd d_noise =
        lik_gaussian != nullptr
            ? lik_gaussian->evaluateTrainingVariance(R_matrix)
            : Eigen::VectorXd::Zero(n);
    if (d_noise.size() != n || !d_noise.allFinite()) return false;
    if (hasTrainingPermutation()) d_noise = permuteTrainingVector(d_noise);
    if (jitter_sigma2 > 0.0) {
        K.diagonal().array() += jitter_sigma2;
        d_noise.array() += jitter_sigma2;
    }
    if (use_correction_) {
        const double K_sum = K.diagonal().sum();
        const double denom = 1.0 / correction_eps_ -
                             static_cast<double>(n) * static_cast<double>(n);
        if (std::abs(denom) > 1e-30) {
            const double corr = K_sum * K_sum / denom;
            if (!std::isfinite(corr)) return false;
            K.diagonal().array() += corr;
            d_noise.array() += corr;
        }
    }
    if ((d_noise.array() <= 0.0).any() || !d_noise.allFinite() ||
        !K.allFinite()) {
        return false;
    }

    const double min_noise = d_noise.minCoeff();
    const double max_noise = d_noise.maxCoeff();
    const bool uniform_noise = (min_noise == max_noise);
    constexpr double kFloorScales[2] = {0.99, 0.5};

    double proved_scalar_floor = 0.0;
    Eigen::VectorXd proved_diag_floor;
    bool floor_proved = false;
    if (uniform_noise) {
        for (const double scale: kFloorScales) {
            const double g = scale * min_noise;
            if (std::isfinite(g) && g > 0.0 &&
                safemath::provesPositiveDefinite(K, -g)) {
                proved_scalar_floor = g;
                floor_proved = true;
                break;
            }
        }
    } else {
        for (const double scale: kFloorScales) {
            const Eigen::VectorXd candidate = scale * d_noise;
            if ((candidate.array() > 0.0).all() && candidate.allFinite() &&
                safemath::provesNoiseFloor(K, candidate)) {
                proved_diag_floor = candidate;
                floor_proved = true;
                break;
            }
        }
    }
    if (!floor_proved) return false;

    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(query.R, R_mod, R_mod_ind);
    EigenMatrix KK;
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK,
                             /*serial_per_rank=*/true);
    if (hasTrainingPermutation()) KK = permuteTrainingRows(KK);
    if (KK.rows() != n || KK.cols() != eg_need || !KK.allFinite()) return false;

    const Eigen::VectorXd y_ordered =
        hasTrainingPermutation() ? permuteTrainingVector(energy_and_gradient)
                                 : energy_and_gradient;
    if (y_ordered.size() != n || !y_ordered.allFinite()) return false;

    const auto solver = trainingSolver();
    auto apply_solver = [&](std::span<double> rhs) -> bool {
        if (rhs.size() != static_cast<std::size_t>(n)) return false;
        Eigen::Map<Eigen::VectorXd> vec(rhs.data(), n);
        const Eigen::VectorXd solved = solver.solve(vec);
        if (solved.size() != n || !solved.allFinite()) return false;
        vec = solved;
        return true;
    };

    safemath::AdaptiveQueryOptions query_opts = options;
    query_opts.verify_floor = false;
    Eigen::VectorXd EG_R;
    const safemath::SolveStatus status =
        uniform_noise
            ? safemath::roundedSpdQueries(
                  K, y_ordered, KK, EG_R, proved_scalar_floor, apply_solver,
                  query_opts, stats, linalg::LocalExecutor().coarseTasks())
            : safemath::roundedSpdQueriesDiag(
                  K, y_ordered, KK, EG_R, proved_diag_floor, apply_solver,
                  query_opts, stats, linalg::LocalExecutor().coarseTasks());
    if (status != safemath::SolveStatus::certified || EG_R.size() != eg_need ||
        !EG_R.allFinite()) {
        return false;
    }

    query.E.resize(1, N_im);
    query.E = Eigen::Map<const Eigen::RowVectorXd>(EG_R.data(), N_im);
    query.G.resize(N_im, D);
    query.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                             Eigen::Dynamic, Eigen::ColMajor>>(
        EG_R.data() + N_im, N_im, D);
    ++num_of_potential_calls;
    return true;
}

void GaussianProcessRegression::calculatePotentialDispatched(
    Observation& image1)
{
    ScopedPredictTimer predict_timer;
    reconcilePredictiveFactorWithHyperparameters();
    if (atomic_environment_model_) {
        calculateAtomicEnvironmentPotential(image1);
        return;
    }
    if (active_posterior_) {
        calculateActivePosteriorMean(image1);
        return;
    }
    calculateBackgroundPotentialDispatched(image1);
}

void GaussianProcessRegression::calculateBackgroundPotentialDispatched(
    Observation& image1)
{
    if (atomic_environment_model_) {
        calculateAtomicEnvironmentPotential(image1);
        return;
    }
    // The trained model is in standardized output coordinates (targets
    // E~=(E-y_mean_)/y_scale_, G~=G/y_scale_), so the inner predicts below
    // return E~ and its raw-descriptor gradient. Un-normalize once after
    // dispatch: E = y_scale_*E~ + y_mean_, grad = y_scale_*grad~ (derived in
    // scripts/derive_gp_normalization.py). Variance is un-normalized in
    // calculateVarianceDispatched (* y_scale_^2).
    //
    // RFF-replace path: above the design cutoff the exact dual-kernel
    // eigensolve was skipped (rff_replaces_exact_), so the RFF model is
    // the only fitted model -- route the mean through it regardless of
    // uncertainty_mode_. Below the cutoff this is false and the
    // mode-specific dispatch below runs unchanged (the LAPLACE_SLICE arm
    // keeps its own layered-RFF fast path).
    if (rff_replaces_exact_ && rff_model_.isBuilt()) {
        calculatePotentialRFF(image1);
        return;
    }
    switch (uncertainty_mode_) {
        case UncertaintyMode::LAPLACE:
            calculatePotentialLaplace(image1);
            break;
        case UncertaintyMode::LAPLACE_SLICE:
            // Cheap-mean path. The dimer's mean predict gets called many
            // times per outer iter (rotation/translation steps) but the
            // variance-gated
            // acquisition only consults variance. Route the mean through
            // MAP (single Cholesky-solve on the trained model, no
            // M-burst) and keep calibrated Bayesian variance via the
            // slice cache in calculateVarianceLaplaceSlice. Mirror of the
            // EB pattern at line 3429.
            //
            // RFF layered path: when rff_features_ > 0 and the model is
            // built (buildRFFModel ran post-fit), route mean predicts
            // through the RFF model instead of MAP. The per-call cost
            // drops from O(N (D+1)) (MAP cross-cov + matvec) to
            // O(D_rff D) (constant in N). INLA-Delta variance is
            // unchanged; only the predict-mean hot path is replaced.
            //
            // calculatePotentialLaplaceSlice() (the slice mixture mean)
            // is kept reachable for off-dispatch benches and the unit
            // test fixture; it just isn't on the production hot path.
            if (rff_features_ > 0 && rff_model_.isBuilt()) {
                // calculatePotentialRFF un-standardizes when the features
                // were trained on standardized residuals and adds the
                // physical prior. The result is already in physical units.
                // Return before the output transform below, matching the
                // rff_replaces_exact_ arm; falling through applies it a
                // second time.
                calculatePotentialRFF(image1);
                return;
            }
            calculatePotential(image1);
            break;
        case UncertaintyMode::SVGD:
            calculatePotentialSVGD(image1);
            break;
        case UncertaintyMode::EB:
            // Empirical Bayes: use the MAP point estimate for the mean
            // (no Taylor correction risk on small data) but route the
            // variance through the LAPLACE mixture for calibrated
            // hyperparameter uncertainty. Carlin & Louis 2008 standard;
            // R-INLA's approx hyperpar.dist mode does the same.
            calculatePotential(image1);
            break;
        case UncertaintyMode::BMA:
            calculatePotentialBMA(image1);
            break;
        case UncertaintyMode::MAP:
        default:
            calculatePotential(image1);
            break;
    }
    // Un-normalize the standardized prediction back to physical units.
    if (y_scale_ != 1.0 || y_mean_ != 0.0) {
        if (image1.E.size() > 0)
            image1.E.array() = y_scale_ * image1.E.array() + y_mean_;
        if (image1.G.size() > 0) image1.G.array() *= y_scale_;
    }
    addPriorMeanToObservation(image1);
}

namespace {

bool stackSameCompositionQueries(const std::vector<Observation*>& queries,
                                 Observation& stacked,
                                 std::vector<Index_t>& row_counts)
{
    stacked = Observation{};
    row_counts.clear();
    Index_t total = 0;
    Index_t D = 0;
    for (Observation* q: queries) {
        if (q == nullptr || q->R.rows() <= 0 || q->R.cols() <= 0) return false;
        if (D == 0) D = q->R.cols();
        if (q->R.cols() != D) return false;
        row_counts.push_back(q->R.rows());
        total += q->R.rows();
    }
    if (total <= 0 || D <= 0) return false;
    stacked.R.resize(total, D);
    Index_t offset = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        stacked.R.block(offset, 0, row_counts[i], D) = queries[i]->R;
        offset += row_counts[i];
    }
    return true;
}

void unstackEnergyGradient(const Observation& stacked,
                           const std::vector<Observation*>& queries,
                           const std::vector<Index_t>& row_counts)
{
    const Index_t D = stacked.R.cols();
    Index_t offset = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const Index_t n = row_counts[i];
        queries[i]->E.resize(1, n);
        queries[i]->G.resize(n, D);
        if (stacked.E.rows() >= 1 && stacked.E.cols() >= offset + n)
            queries[i]->E = stacked.E.block(0, offset, 1, n);
        else
            queries[i]->E.setConstant(std::numeric_limits<double>::quiet_NaN());
        if (stacked.G.rows() >= offset + n && stacked.G.cols() >= D)
            queries[i]->G = stacked.G.block(offset, 0, n, D);
        else
            queries[i]->G.setConstant(std::numeric_limits<double>::quiet_NaN());
        offset += n;
    }
}

}  // namespace

void GaussianProcessRegression::calculatePotentialBatch(
    std::vector<Observation*> queries)
{
    Observation stacked;
    std::vector<Index_t> row_counts;
    if (!stackSameCompositionQueries(queries, stacked, row_counts)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (Observation* q: queries) {
            if (q == nullptr || q->R.rows() < 0 || q->R.cols() < 0) continue;
            q->E.resize(1, q->R.rows());
            q->G.resize(q->R.rows(), q->R.cols());
            q->E.setConstant(nan);
            q->G.setConstant(nan);
        }
        return;
    }
    calculatePotentialDispatched(stacked);
    unstackEnergyGradient(stacked, queries, row_counts);
}

void GaussianProcessRegression::calculateVarianceBatch(
    std::vector<Observation*> queries)
{
    Observation stacked;
    std::vector<Index_t> row_counts;
    if (!stackSameCompositionQueries(queries, stacked, row_counts)) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (Observation* q: queries) {
            if (q == nullptr || q->R.rows() < 0 || q->R.cols() < 0) continue;
            q->E.resize(1, q->R.rows());
            q->G.resize(q->R.rows(), q->R.cols());
            q->E.setConstant(nan);
            q->G.setConstant(nan);
        }
        return;
    }
    calculateVarianceDispatched(stacked);
    unstackEnergyGradient(stacked, queries, row_counts);
}

GaussianProcessRegression::LeaveOneOutCalibrationReport
GaussianProcessRegression::calibrateLeaveOneOut(
    const double nominal_probability) const
{
    const double central_probability = 0.5 * (1.0 + nominal_probability);
    if (!(nominal_probability > 0.0 && nominal_probability < 1.0) ||
        !std::isfinite(nominal_probability) || !(central_probability < 1.0)) {
        throw std::invalid_argument(
            "LOO calibration requires a representable central Gaussian "
            "probability in (0, 1)");
    }

#ifdef GPR_LINALG_KOKKOS
    materializeDeviceAlpha();
#endif
    Eigen::VectorXd weights;
    Eigen::VectorXd inverse_diagonal;
    if (use_hssvd_backend_ && hssvd_basis_valid_ &&
        energy_and_gradient.size() > 0 && hssvd_basis_.rank() > 0 &&
        hssvd_basis_.numObs() == energy_and_gradient.size()) {
        const double total_noise_variance = totalPosteriorNoiseVariance();
        weights =
            hssvd_basis_.solveNoisy(energy_and_gradient, total_noise_variance);
        inverse_diagonal =
            hssvd_basis_.noisyInverseDiagonal(total_noise_variance);
    } else if (a.size() > 0 && hasTrainingCholeskyFactor(a.size())) {
        weights = rigid_deflation_.isActiveForFullOrder(a.size())
                      ? (a + rigid_deflation_.a_rigid).eval()
                      : a;
        inverse_diagonal = trainingInverseDiagonalInFactorLayout();
    } else {
        throw std::runtime_error(
            "closed-form LOO calibration requires a trained GP posterior");
    }
    if (weights.size() == 0 || weights.size() != inverse_diagonal.size()) {
        throw std::runtime_error(
            "closed-form LOO inverse diagonal size mismatch");
    }

    const double physical_variance_scale = outputVarianceScaleSquared();
    if (!(physical_variance_scale > 0.0) ||
        !std::isfinite(physical_variance_scale)) {
        throw std::runtime_error("posterior output variance scale is invalid");
    }
    const double quantile = math::DistributionFunctions().normalCDFInverse(
        central_probability, 0.0, 1.0);
    if (!(quantile > 0.0) || !std::isfinite(quantile))
        throw std::runtime_error("normal quantile is invalid");

    std::vector<double> standardized;
    standardized.reserve(static_cast<std::size_t>(weights.size()));
    double sum = 0.0;
    double sumsq = 0.0;
    double sum_log_predictive_density = 0.0;
    std::size_t covered = 0;
    for (Eigen::Index index = 0; index < weights.size(); ++index) {
        const double inverse_variance = inverse_diagonal(index);
        const double weight = weights(index);
        if (!(inverse_variance > 0.0) || !std::isfinite(inverse_variance) ||
            !std::isfinite(weight)) {
            throw std::runtime_error(
                "closed-form LOO calibration encountered a non-positive "
                "inverse diagonal or non-finite weight");
        }
        // Rasmussen & Williams (2006), eq. 5.12:
        // y_i - mu_{-i} = alpha_i / q_i and var_{-i} = 1 / q_i.
        const double z = weight / std::sqrt(inverse_variance);
        const double physical_variance =
            physical_variance_scale / inverse_variance;
        const double log_predictive_density =
            -0.5 * (std::log(2.0 * M_PI * physical_variance) + z * z);
        if (!std::isfinite(z) || !std::isfinite(log_predictive_density))
            throw std::runtime_error(
                "closed-form LOO residual or log predictive density is "
                "non-finite");
        standardized.push_back(z);
        sum += z;
        sumsq += z * z;
        sum_log_predictive_density += log_predictive_density;
        if (std::abs(z) <= quantile) ++covered;
    }

    const double count = static_cast<double>(standardized.size());
    const double rms = std::sqrt(sumsq / count);
    std::size_t calibrated_covered = 0;
    for (const double z: standardized)
        if (std::abs(z) <= quantile * rms) ++calibrated_covered;

    LeaveOneOutCalibrationReport report;
    report.components = standardized.size();
    report.nominal_probability = nominal_probability;
    report.empirical_coverage = static_cast<double>(covered) / count;
    report.calibrated_coverage =
        static_cast<double>(calibrated_covered) / count;
    report.calibration_scale = rms;
    report.mean_standardized_residual = sum / count;
    report.rms_standardized_residual = rms;
    report.mean_log_predictive_density = sum_log_predictive_density / count;
    return report;
}

}  // namespace gpr
