// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Variance / variance-local / potential-local prediction. The MAP-path
// variance estimator and the rank-local prediction helpers used inside
// the Laplace K-grid loop and the SVGD per-particle predict loop.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/Distance.h"
#include "../../linalg/ExactSchur.h"
#include "../../linalg/SafeMath.h"
#include "../AtomicInducingPosterior.h"
#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"
#include "ExtendedReal.h"
#include "Helpers.h"
#include "LaplacePosteriorTypes.h"
#include "PairLocalKernel.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#include "ScalapackState.h"
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace gpr {
namespace {

// The subset factor is empty under ScaLAPACK: the factorization caches it
// and clears the host matrix. Reading that matrix reports +inf and the
// bordered diagonal then allows only four ulps. The cache holds the error.
template <typename Backend>
double varianceSubsetSchurRelativeError(Backend& backend,
                                        const Eigen::MatrixXd& factor,
                                        Eigen::Index order)
{
#ifdef GPR_LINALG_SCALAPACK
    return linalg::subsetFactorSchurRelativeError(backend, factor,
                                                  static_cast<int>(order));
#else
    (void)backend;
    (void)order;
    return linalg::denseCholeskySchurRelativeError(factor);
#endif
}

void subtractCholeskyCrossCovariance(
    const linalg::linop::DenseCholeskySolver& solver, const EigenMatrix& left,
    const EigenMatrix& right, EigenMatrix& covariance)
{
    // C(A,B) uses K(X,A)^T C(X,X)^-1 K(X,B). Solving the
    // smaller side twice avoids whitening every retained row.
    if (right.cols() < left.cols()) {
        const EigenMatrix solved = solver.solveColumns(right);
        covariance.noalias() -= left.transpose() * solved;
    } else if (left.cols() < right.cols()) {
        const EigenMatrix solved = solver.solveColumns(left);
        covariance.noalias() -= solved.transpose() * right;
    } else {
        EigenMatrix joined(left.rows(), left.cols() + right.cols());
        joined.leftCols(left.cols()) = left;
        joined.rightCols(right.cols()) = right;
        const EigenMatrix solved = solver.whitenColumns(joined);
        covariance.noalias() -= solved.leftCols(left.cols()).transpose() *
                                solved.rightCols(right.cols());
    }
}

}  // namespace

Eigen::VectorXd applyStableBasisStatisticalInverse(const StableBasisND& basis,
                                                   const Eigen::VectorXd& rhs,
                                                   double noise)
{
    const auto& psi = basis.leftSingularVectors();
    const auto& singular = basis.singularValues();
    const double sigma2 = basis.conditionFlooredNoise(noise);
    if (psi.rows() != rhs.size() || psi.cols() != singular.size() ||
        !(sigma2 > 0.0) || !std::isfinite(sigma2))
        return {};
    const Eigen::VectorXd z = psi.transpose() * rhs;
    const Eigen::VectorXd residual = rhs - psi * z;
    Eigen::VectorXd action =
        psi * (z.array() / (singular.array().square() + sigma2)).matrix();
    const double weight = basis.covarianceComplementWeight(sigma2);
    if (weight > 0.0)
        action.noalias() +=
            weight * (residual - psi * (psi.transpose() * residual));
    return action;
}

bool subtractStableBasisProjectedCrossCovariance(
    const StableBasisND& basis, const EigenMatrix& Kstar,
    const EigenMatrix& Kright, const EigenMatrix& prior,
    const double total_sigma2, EigenMatrix& K_post, bool contracted_mean,
    Eigen::Index left_queries, Eigen::Index right_queries)
{
    const Eigen::MatrixXd& psi = basis.leftSingularVectors();
    const Eigen::VectorXd& singular_values = basis.singularValues();
    if (psi.rows() != Kstar.rows() || psi.cols() != singular_values.size() ||
        Kright.rows() != Kstar.rows() || prior.rows() != Kstar.cols() ||
        prior.cols() != Kright.cols())
        return false;

    // The covariance inverts the K + sigma2 I whose inverse gives the
    // posterior weights, with sigma2 the likelihood variance plus the
    // jitter; any other sigma2 gives the covariance of another posterior
    // than the mean. The spectrum-derived condition floor raises sigma2
    // only where machine precision cannot resolve the spectrum.
    const double sigma2_eff = basis.conditionFlooredNoise(total_sigma2);
    const Eigen::ArrayXd inv_projected =
        (singular_values.array().square() + sigma2_eff).inverse();
    // (K + sigma2 I)^-1 k* = Psi diag(1/(s^2 + sigma2)) Psi^T k*
    //                        + w_c (k* - Psi Psi^T k*).
    // The second term is the complement of the retained basis, weighted by
    // w_c = 1/(s2_drop + sigma2) with s2_drop at least the resolution
    // n eps s2_max, so it never exceeds the exact weight of a dropped
    // component and the joint covariance stays positive semidefinite when
    // sigma2 sits at the condition floor. Dropping it (range-only
    // subtraction) left the training-row latent variance 1.66x the explicit
    // posterior on the CuH2 fixture, because the complement carries the k*
    // mass of the near-null directions that the noise alone resolves.
    if (!(sigma2_eff > 0.0) || !std::isfinite(sigma2_eff)) return false;
    if (contracted_mean) {
        if (Kright.cols() != 1) return false;
        // Both residual factors contribute (I - Psi Psi^T). Keeping the
        // second projection also preserves the algebra when the computed
        // singular vectors are not perfectly orthogonal.
        const Eigen::VectorXd action = applyStableBasisStatisticalInverse(
            basis, Kright.col(0), total_sigma2);
        if (action.size() != Kstar.rows()) return false;
        K_post = prior;
        K_post.col(0).noalias() -= Kstar.transpose() * action;
        return K_post.allFinite();
    }
    const bool same_operand = &Kstar == &Kright;
    // A self covariance is a variance; the stable reduction forms it from
    // the nonnegative eigenmode sums. Its diagonal is validated by the caller
    // once the training-row identity has been applied. A cross covariance
    // between different query sets has no sign to check.
    if (linalg::stablePosteriorVarianceEnabled() && same_operand) {
        K_post = basis.posteriorCovariance(Kstar, prior, total_sigma2);
        return true;
    }
    // Range term Z^T D Z with Z = Psi^T k*, complement term w_c R^T R.
    // The products are double GEMMs. A second projection puts an in-range
    // query in the complement, so w_c does not turn one product rounding
    // into a variance. What an in-range query then leaves on the diagonal
    // is the rounding of the basis column norms, a few ulps of the prior.
    const auto project = [&](const EigenMatrix& cross, Eigen::Index queries) {
        EigenMatrix contrasts = cross;
        const bool centered = queries > 1 && cross.cols() % queries == 0;
        if (centered)
            for (Eigen::Index first = 0; first < cross.cols(); first += queries)
                contrasts.middleCols(first + 1, queries - 1).colwise() -=
                    contrasts.col(first);
        EigenMatrix projected = psi.transpose() * contrasts;
        EigenMatrix residual = contrasts - psi * projected;
        residual.noalias() -= psi * (psi.transpose() * residual);
        if (centered)
            for (Eigen::Index first = 0; first < cross.cols();
                 first += queries) {
                projected.middleCols(first + 1, queries - 1).colwise() +=
                    projected.col(first);
                residual.middleCols(first + 1, queries - 1).colwise() +=
                    residual.col(first);
            }
        return std::make_pair(std::move(projected), std::move(residual));
    };
    const auto [Z, R] = project(Kstar, left_queries);
    EigenMatrix right_Z, right_R;
    if (!same_operand) {
        auto projected = project(Kright, right_queries);
        right_Z = std::move(projected.first);
        right_R = std::move(projected.second);
    }
    const EigenMatrix& Z_other = same_operand ? Z : right_Z;
    const EigenMatrix& R_other = same_operand ? R : right_R;
    const EigenMatrix projected_term =
        Z.transpose() * inv_projected.matrix().asDiagonal() * Z_other;
    EigenMatrix posterior = prior;
    posterior.noalias() -= projected_term;
    const double w_c = basis.covarianceComplementWeight(sigma2_eff);
    EigenMatrix complement_term;
    if (w_c > 0.0) {
        complement_term = w_c * (R.transpose() * R_other);
        posterior.noalias() -= complement_term;
    }
    if (same_operand && !contracted_mean) {
        for (Eigen::Index i = 0; i < posterior.rows() && i < posterior.cols();
             ++i) {
            // Preserve develop's negative-by-ulp behavior, but bound
            // cancellation by the local subtraction magnitudes so
            // sanitizer-only drift does not grow past a small multiple of the
            // floating-point roundoff.
            constexpr double kCancellationUlps = 2.0;
            // Clang 18 + ASan can widen the cancellation residue to ~2.7 ulps
            // while preserving the same sign and local scale, so allow a small
            // sanitizer-only slack before capping at one roundoff unit.
            constexpr double kCancellationSlack = 3.0;
            const double local_scale =
                std::abs(prior(i, i)) + std::abs(projected_term(i, i)) +
                (w_c > 0.0 ? std::abs(complement_term(i, i)) : 0.0);
            const double roundoff = kCancellationUlps *
                                    std::numeric_limits<double>::epsilon() *
                                    local_scale;
            if (posterior(i, i) < 0.0 && roundoff > 0.0 &&
                std::abs(posterior(i, i)) <= kCancellationSlack * roundoff) {
                posterior(i, i) = std::max(posterior(i, i), -roundoff);
            }
        }
    }
    K_post = std::move(posterior);
    return K_post.allFinite();
}

namespace {

bool subtractStableBasisProjectedDiagonal(const StableBasisND& basis,
                                          const EigenMatrix& cross,
                                          const Eigen::VectorXd& prior,
                                          double noise, EigenMatrix& posterior);

bool subtractStableBasisProjectedCovariance(const StableBasisND& basis,
                                            const EigenMatrix& Kstar,
                                            const EigenMatrix& K_qq,
                                            const double total_sigma2,
                                            EigenMatrix& K_post,
                                            Eigen::Index query_count)
{
    if (!subtractStableBasisProjectedCrossCovariance(
            basis, Kstar, Kstar, K_qq, total_sigma2, K_post, false, query_count,
            query_count))
        return false;
    K_post = 0.5 * (K_post + K_post.transpose()).eval();
    return true;
}

bool subtractStableBasisProjectedDiagonal(const StableBasisND& basis,
                                          const EigenMatrix& cross,
                                          const Eigen::VectorXd& prior,
                                          double noise, EigenMatrix& posterior)
{
    if (linalg::stablePosteriorVarianceEnabled()) {
        posterior = basis.posteriorVarianceDiagonal(cross, prior, noise);
        return true;
    }
    const auto& psi = basis.leftSingularVectors();
    const auto& singular = basis.singularValues();
    const double sigma2 = basis.conditionFlooredNoise(noise);
    if (psi.rows() != cross.rows() || psi.cols() != singular.size() ||
        prior.size() != cross.cols() || !(sigma2 > 0.0) ||
        !std::isfinite(sigma2))
        return false;
    const Eigen::ArrayXd inverse =
        (singular.array().square() + sigma2).inverse();
    const EigenMatrix projected = psi.transpose() * cross;
    const EigenMatrix residual = cross - psi * projected;
    const double complement = basis.covarianceComplementWeight(sigma2);
    posterior.resize(prior.size(), 1);
    for (Eigen::Index i = 0; i < prior.size(); ++i) {
        long double value =
            static_cast<long double>(prior(i)) -
            (projected.col(i).cast<long double>().array().square() *
             inverse.cast<long double>())
                .sum();
        if (complement > 0.0)
            value -= static_cast<long double>(complement) *
                     residual.col(i).cast<long double>().squaredNorm();
        posterior(i, 0) = static_cast<double>(value);
    }
    return posterior.allFinite();
}

}  // namespace

Eigen::VectorXd GaussianProcessRegression::conditionalBackgroundMeanWeights(
    const EigenMatrix& positions, const Eigen::VectorXd& weights)
{
    ensurePosteriorFactorForPrediction();
    EigenMatrix rows, cross;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    if (weights.size() != rows.rows() || !weights.allFinite()) return {};
    const bool spectral = canUseHssvdVariance();
    if (!spectral && hasTrainingCholeskyFactor(R_matrix.rows()) &&
        prepareVarianceSubset(positions)) {
        if (!varianceSubsetCrossCovariance(rows, indices, cross)) return {};
        const Eigen::VectorXd rhs = cross * weights;
        const Eigen::VectorXd selected = variance_subset_backend_->back_solve(
            variance_subset_factor_, variance_subset_backend_->forward_solve(
                                         variance_subset_factor_, rhs));
        const Eigen::Index channels = positions.cols() + 1;
        const Eigen::Index training_count = R_matrix.rows() / channels;
        const Eigen::Index subset_count = variance_subset_ids_.size();
        Eigen::VectorXd result = Eigen::VectorXd::Zero(R_matrix.rows());
        // The conditional covariance and its mean expansion subtract the
        // same subset projection. Rows outside that subset have zero weight
        // in this correction; the background mean retains all its rows.
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            for (Eigen::Index observation = 0; observation < subset_count;
                 ++observation) {
#ifdef GPR_LINALG_SCALAPACK
                const Eigen::Index source = observation * channels + channel;
#else
                const Eigen::Index source =
                    channel * subset_count + observation;
#endif
                result(channel * training_count +
                       variance_subset_ids_[observation]) = selected(source);
            }
        return result;
    }
    if (!spectral ||
        !assembleHssvdDualFullCrossCovariance(positions, cross, nullptr))
        evaluateCovarianceMatrix(R_matrix, rows, R_indices, indices, cross,
                                 /*serial_per_rank=*/true);
    const Eigen::VectorXd rhs = cross * weights;
    if (spectral)
        return applyStableBasisStatisticalInverse(
            hssvd_basis_, rhs, totalPosteriorNoiseVariance());
    if (!hasTrainingCholeskyFactor(R_matrix.rows())) return {};
    return unpermuteTrainingVector(
        solveTrainingCovarianceInFactorLayout(permuteTrainingVector(rhs)));
}

void GaussianProcessRegression::calculateMapVarianceInTrainingUnits(
    Observation& image)
{
    const bool physical_units = canUseHssvdVariance();
    calculateVariance(image);
    // Stable-basis variance includes the output transform. The mixture
    // dispatcher applies that transform to its final moments exactly once.
    if (physical_units && y_scale_ != 1.0) {
        if (!std::isfinite(y_scale_) || !(y_scale_ > 0.0))
            throw std::domain_error(
                "MAP variance in training units needs a finite positive "
                "output scale");
        const double scale2 = y_scale_ * y_scale_;
        // A square that overflowed or underflowed is not the inverse of
        // the chained product used when that square is not a normal value.
        if (std::isfinite(scale2) && scale2 > 0.0) {
            image.E /= scale2;
            image.G /= scale2;
        } else {
            image.E /= y_scale_;
            image.E /= y_scale_;
            image.G /= y_scale_;
            image.G /= y_scale_;
        }
    }
}

void GaussianProcessRegression::calculateVariance(Observation& image1)
{
    reconcilePredictiveFactorWithHyperparameters();
    ScopedVarianceTimer variance_timer;
#ifdef GPR_LINALG_KOKKOS
    if (predictDevicePosterior(image1, true)) return;
#endif
    if (atomic_environment_model_) {
        calculateAtomicEnvironmentVariance(image1);
        return;
    }
    if (canUseHssvdVariance()) {
        calculateVarianceHssvd(image1);
        return;
    }
    // NOTE: C is a truncated covariance!
    Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK;
    Eigen::VectorXd V;
    Eigen::VectorXd VarEG_R;
    aux::AuxiliaryFunctionality aux_func;

    // R2 = [repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)];
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    const Eigen::VectorXd reference = predictionEnergyReference();
    const bool translate = reference.size() != 0;
    // Var(E* - y_0) = S** + S00 - 2 S*0. The energy-independent
    // rank-one term cancels. S00 includes the noise of observation zero.
    const auto difference = [&](double prior, double cross) {
        const double terms[] = {prior, reference(0), -cross, -cross};
        return safemath::sum2(terms, 4);
    };
    V = observationKernelDiagonal(image1.R, !translate);
#ifndef GPR_LINALG_SCALAPACK
    if (translate) {
        evaluateSignalCrossCovariance(R_matrix, R_mod, R_indices, R_mod_ind,
                                      KK, false);
        KK = permuteTrainingRows(KK);
        for (Eigen::Index j = 0; j < image1.R.rows(); ++j) {
            V(j) = difference(V(j), KK(0, j));
            KK.col(j) -= reference;
        }
    } else {
        KK = trainingCrossCovarianceInFactorRows(R_mod, R_mod_ind,
                                                 /*serial_per_rank=*/false);
    }
#endif
    priorFromKernelDiagonal(R_mod, V);

    const bool has_training_factor = R_matrix.rows() > 0 &&
                                     R_indices.size() > 0 &&
                                     hasTrainingCholeskyFactor(R_matrix.rows());
    if (!has_training_factor) {
        VarEG_R = V;
    } else {
        // Var = diag(K) - ||L^{-1} K_*||^2. One triangular solve of every
        // consumed column. The precision form K_*^T (L L^T)^{-1} K_* is the
        // same quadratic and is not materialized.
        // VarEG_R = diag(Cov) - sum((L\KK)'.*(L\KK)',2)
#ifdef GPR_LINALG_SCALAPACK
        // assembleCrossCovarianceDistributed assumes both x1_ind and x2_ind
        // come in observation-major: each block-cyclic tile is one observation
        // with repeating index pattern [0..D]. The training side is permuted
        // into that layout by prepareTrainingPermutation, but the query R_mod
        // from assembleMatrixOfRepetitiveCoordinates ships in dim-major (N_im
        // copies of dim 0, then dim 1, ...). Permute the query into obs-major
        // for the distributed assemble + solve, then map the variance vector
        // back to the caller layout.
        const Index_t n_q = static_cast<Index_t>(image1.R.rows());
        const Index_t D_q = static_cast<Index_t>(image1.R.cols());
        const Index_t mod_rows = (D_q + 1) * n_q;
        std::vector<Index_t> q_perm(mod_rows);
        for (Index_t k = 0; k < n_q; ++k)
            for (Index_t i = 0; i <= D_q; ++i)
                q_perm[k * (D_q + 1) + i] = i * n_q + k;

        EigenMatrix R_mod_perm(R_mod.rows(), R_mod.cols());
        Eigen::VectorXd R_mod_ind_perm(R_mod_ind.size());
        for (Index_t r = 0; r < mod_rows; ++r) {
            R_mod_perm.row(r) = R_mod.row(q_perm[r]);
            R_mod_ind_perm(r) = R_mod_ind(q_perm[r]);
        }
        Eigen::VectorXd V_perm(V.size());
        for (Index_t r = 0; r < mod_rows; ++r)
            V_perm(r) = V(q_perm[r]);

        EigenMatrix R_train =
            hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
        Eigen::VectorXd R_train_ind = hasTrainingPermutation()
                                          ? permuteTrainingVector(R_indices)
                                          : R_indices;
        int desc_kk[9];
        std::vector<double> KK_dist;
        assembleCrossCovarianceDistributed(
            R_train, R_mod_perm, R_train_ind, R_mod_ind_perm, KK_dist, desc_kk,
            nullptr, /*lower_only=*/false, /*include_constant=*/!translate);
        if (translate) {
            auto& st = backend().distributed();
            Eigen::VectorXd cross = Eigen::VectorXd::Zero(n_q);
            const int step = static_cast<int>(D_q) + 1;
            const int rows = st.local_rows(static_cast<int>(R_train.rows()));
            const int cols = st.local_cols(static_cast<int>(mod_rows));
            for (int j = 0; j < cols; ++j) {
                const int col = st.global_index_for_local(
                    j, desc_kk[5], st.mycol(), st.npcol());
                if (col % step != 0) continue;
                const auto start = static_cast<std::size_t>(j) * desc_kk[8];
                for (int i = 0; i < rows; ++i) {
                    const int row = st.global_index_for_local(
                        i, desc_kk[4], st.myrow(), st.nprow());
                    double& entry = KK_dist[start + i];
                    if (row == 0) cross(col / step) = entry;
                    entry -= reference(row);
                }
            }
            // Each first-row entry belongs to one rank. The prior diagonal
            // is replicated in observation order on the complete grid.
            backend().ordered_sum_bcast(cross.data(), static_cast<int>(n_q));
            for (Eigen::Index j = 0; j < cross.size(); ++j)
                V_perm(j * step) = difference(V_perm(j * step), cross(j));
        }
        Eigen::VectorXd VarEG_perm;
        if (linalg::stablePosteriorVarianceEnabled()) {
            VarEG_perm = backend().bordered_cholesky_diagonal_distributed(
                L, std::move(KK_dist), desc_kk,
                static_cast<int>(R_train.rows()),
                static_cast<int>(R_mod_perm.rows()), V_perm);
        } else {
            VarEG_perm =
                V_perm -
                backend().forward_solve_mat_colwise_squared_norm_distributed(
                    L, std::move(KK_dist), desc_kk,
                    static_cast<int>(R_train.rows()),
                    static_cast<int>(R_mod_perm.rows()));
        }

        VarEG_R.resize(VarEG_perm.size());
        for (Index_t r = 0; r < mod_rows; ++r)
            VarEG_R(q_perm[r]) = VarEG_perm(r);
#else
        const EigenMatrix kk_eval =
            rigid_deflation_.isActiveForFullOrder(KK.rows())
                ? rigid_deflation_.projectRows(KK)
                : KK;
        if (linalg::stablePosteriorVarianceEnabled())
            VarEG_R = trainingSolver().posteriorVarianceDiagonal(kk_eval, V);
        else
            VarEG_R = V - trainingSolver().quadraticDiagonal(kk_eval);
#endif
    }

    // VarE_R = VarEG_R(1:n,:);
    // Reported variance carries the same LOO calibration as the HS-SVD
    // backend (hssvd_variance_calibration_factor_ is backend-independent);
    // certification code divides it back out through
    // reportedVarianceCalibrationFactor().
    VarEG_R *= hssvd_variance_calibration_factor_;

    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);

    // G_R = reshape(VarEG_R((n+1):end), n, D);
    Index_t D = image1.R.cols();
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

bool GaussianProcessRegression::denseVariancePanelForTesting(
    const EigenMatrix& positions, EigenMatrix& whitened,
    Eigen::VectorXd& prior) const
{
    if (R_matrix.rows() == 0 || R_indices.size() == 0 ||
        !hasTrainingCholeskyFactor(R_matrix.rows()) || L.rows() == 0)
        return false;
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    const EigenMatrix cross = trainingCrossCovarianceInFactorRows(
        rows, indices, /*serial_per_rank=*/false);
    whitened = trainingSolver().whitenColumns(cross);
    prior = observationKernelDiagonal(positions);
    priorFromKernelDiagonal(rows, prior);
    return true;
}

Eigen::VectorXd GaussianProcessRegression::observationKernelDiagonal(
    const EigenMatrix& positions, bool include_constant) const
{
    const Eigen::Index count = positions.rows();
    const Eigen::Index channels = positions.cols() + 1;
    Eigen::VectorXd diagonal(count * channels);
    if (count == 0) return diagonal;

    pairlocal::Geometry geometry;
    if (use_pair_local_tiles_ && !sexpat_cov_func->usesManifoldChart() &&
        !sexpat_cov_func->usesGeodesicHeatKernel() &&
        pairlocal::buildGeometry(sexpat_cov_func->getConfInfo(), positions,
                                 geometry, sexpat_cov_func->farFieldRadius()) &&
        geometry.dof == positions.cols()) {
        const auto weights = pairlocal::weightsFromLogParameters(
            sexpat_cov_func->combineParameters(), geometry.n_pt);
        if (weights.valid) {
            pairlocal::TileEvaluator evaluator(geometry, weights);
            EigenMatrix entries;
            const double constant = include_constant && const_cov_fun
                                        ? const_cov_fun->getConstSigma2()
                                        : 0.0;
            for (Eigen::Index row = 0; row < count; ++row) {
                evaluator.prepare(row, row);
                evaluator.diagonals(entries);
                diagonal(row) = entries(0, 0) + constant;
                for (Eigen::Index channel = 1; channel < channels; ++channel)
                    diagonal(channel * count + row) = entries(0, channel);
            }
            return diagonal;
        }
    }

    // General kernels need only the self block of one configuration. The
    // rank-local assembly leaves the distributed training factor untouched.
    aux::AuxiliaryFunctionality auxiliary;
    EigenMatrix query_rows, self;
    Eigen::VectorXd indices;
    for (Eigen::Index row = 0; row < count; ++row) {
        auxiliary.assembleMatrixOfRepetitiveCoordinates(
            positions.middleRows(row, 1), query_rows, indices);
        evaluateSignalCrossCovariance(query_rows, query_rows, indices, indices,
                                      self, /*serial_per_rank=*/true);
        if (include_constant)
            detail::addConstantCovarianceBlock(const_cov_fun.get(), indices,
                                               indices, self);
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            diagonal(channel * count + row) = self(channel, channel);
    }
    return diagonal;
}

Eigen::VectorXd GaussianProcessRegression::calculateObservationNoiseDiagonal(
    const EigenMatrix& positions) const
{
    if (positions.rows() == 0) return Eigen::VectorXd(0);
    if (!lik_gaussian || positions.cols() == 0 || !positions.allFinite())
        throw std::invalid_argument(
            "Finite Gaussian observation sites required");
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    Eigen::VectorXd noise = likelihoodDiagonal(rows);
    noise.array() += jitter_sigma2;
    noise *= checkedOutputVarianceScaleSquared();
    if (!noise.allFinite() || (noise.array() < 0).any())
        throw std::runtime_error("Gaussian observation noise is invalid");
    return noise;
}

Eigen::VectorXd GaussianProcessRegression::likelihoodDiagonal(
    const Coord& rows) const
{
    if (!lik_gaussian || rows.rows() == 0)
        return Eigen::VectorXd::Zero(rows.rows());
    return lik_gaussian->evaluateTrainingVariance(rows);
}
void GaussianProcessRegression::priorFromKernelDiagonal(
    const Coord& rows, Eigen::VectorXd& prior_diag) const
{
    if (variance_convention_ == VarianceConvention::Predictive &&
        prior_diag.size() == rows.rows()) {
        prior_diag += likelihoodDiagonal(rows);
    }
}
void GaussianProcessRegression::priorFromTrainingDiagonal(
    const Coord& rows, Eigen::VectorXd& prior_diag) const
{
    removeKernelNuggetFromDiagonal(rows, prior_diag);
    if (variance_convention_ == VarianceConvention::Latent &&
        prior_diag.size() == rows.rows()) {
        prior_diag -= likelihoodDiagonal(rows);
    }
}

void GaussianProcessRegression::removeKernelNuggetFromDiagonal(
    const Coord& rows, Eigen::VectorXd& diagonal) const
{
    const double eta = kernelNuggetCoefficient(rows.rows());
    if (eta > 0.0 && diagonal.size() == rows.rows()) {
        const Eigen::VectorXd noise = likelihoodDiagonal(rows);
        diagonal = ((diagonal - noise) / (1.0 + eta) + noise).eval();
    }
}

bool GaussianProcessRegression::tryGateEnergyVariance(
    const Observation& query, Eigen::RowVectorXd& energy_variance)
{
    reconcilePredictiveFactorWithHyperparameters();
    ScopedVarianceTimer variance_timer;
    energy_variance.resize(0);
    const auto apply_predictive_scale = [&]() {
        const double scale = predictiveVarianceScale();
        if (scale != 1.0 && std::isfinite(scale) && energy_variance.size() > 0)
            energy_variance.array() *= scale;
    };
    const Index_t n = query.R.rows();
    const Index_t D = query.R.cols();
    if (n <= 0 || D <= 0) return false;
    // Publish a training-unit energy row. A non-finite scale or calibration
    // is rejected. When roundoff is allowed, a residue below -1e-8 is past
    // the cancellation band of a reported energy variance.
    const auto publish_training_energy =
        [&](const Eigen::VectorXd& training_units,
            bool allow_roundoff_negative) {
            if (training_units.size() != n || !training_units.allFinite() ||
                !std::isfinite(y_scale_) ||
                !std::isfinite(hssvd_variance_calibration_factor_))
                return false;
            energy_variance =
                (y_scale_ * y_scale_ * hssvd_variance_calibration_factor_) *
                training_units.transpose();
            apply_predictive_scale();
            if (energy_variance.size() != n || !energy_variance.allFinite()) {
                energy_variance.resize(0);
                return false;
            }
            if (allow_roundoff_negative) {
                for (Eigen::Index i = 0; i < energy_variance.size(); ++i) {
                    if (energy_variance(i) < -1.0e-8) {
                        energy_variance.resize(0);
                        return false;
                    }
                }
            }
            return true;
        };
    if (atomic_environment_model_) {
        if (!atomicEnvironmentPosteriorBuilt())
            throw std::logic_error(
                "atomic environment posterior requires conditioning with the "
                "selected state");
        atomic_environment_posterior_->calculateEnergyVariance(query.R,
                                                               energy_variance);
        if (variance_convention_ == VarianceConvention::Predictive)
            energy_variance.array() +=
                trainingToPhysicalNoiseVariance(lik_gaussian->getSigma2());
        energy_variance *= reportedVarianceCalibrationFactor();
        return energy_variance.allFinite();
    }
    if (R_matrix.rows() <= 0 || R_indices.size() != R_matrix.rows())
        return false;

    const auto joint_marginal = [&]() {
        Observation probe;
        probe.R = query.R;
        calculateVarianceDispatched(probe);
        if (probe.E.rows() <= 0 || probe.E.cols() != n) return false;
        energy_variance = probe.E.row(0);
        return energy_variance.allFinite();
    };
    // A Cartesian MAP posterior needs only the query energy columns of its
    // joint training covariance. Descriptor charts and mixture posteriors
    // provide their marginal through their corresponding full operators.
    if (active_posterior_) {
        Eigen::VectorXd energy;
        if (tryActivePosteriorEnergyVariance(query.R, energy) &&
            energy.size() == n) {
            energy_variance = energy.transpose();
            return energy_variance.allFinite();
        }
        return joint_marginal();
    }
    if ((sexpat_cov_func && sexpat_cov_func->usesManifoldChart()) ||
        (rff_replaces_exact_ && rff_model_.isBuilt()) ||
        uncertainty_mode_ != UncertaintyMode::MAP)
        return joint_marginal();

    EigenMatrix R_e = query.R;
    Eigen::VectorXd R_e_ind = Eigen::VectorXd::Zero(n);

    if (canUseHssvdVariance()) {
        // Same model as calculateVarianceHssvd: the dual (descriptor) kernel
        // when the basis was built on it, else the Cartesian kernel.
        EigenMatrix Kstar;
        Eigen::VectorXd prior_diag;
        if (assembleHssvdDualCrossCovariance(R_e, Kstar, &prior_diag,
                                             /*energy_only=*/true)) {
            priorFromKernelDiagonal(R_e, prior_diag);
        } else {
            evaluateCovarianceMatrix(R_matrix, R_e, R_indices, R_e_ind, Kstar,
                                     /*serial_per_rank=*/true);
            EigenMatrix cov_matrix;
            evaluateTrainingCovarianceMatrix(R_e, R_e_ind, cov_matrix,
                                             /*serial_per_rank=*/true);
            if (cov_matrix.rows() != n || cov_matrix.cols() != n) return false;
            prior_diag = cov_matrix.diagonal();
            priorFromTrainingDiagonal(R_e, prior_diag);
        }
        if (Kstar.rows() != hssvd_basis_.numObs() || Kstar.cols() != n ||
            prior_diag.size() != n)
            return false;
        const double total_sigma2 = totalPosteriorNoiseVariance();
        Eigen::VectorXd var_e;
        if (linalg::stablePosteriorVarianceEnabled()) {
            var_e = hssvd_basis_.stableRangePosteriorDiagonal(
                Kstar, prior_diag, prior_diag, total_sigma2,
                /*check_variance=*/false);
        } else {
            Eigen::VectorXd projected =
                hssvd_basis_.noisyRangeSelfQuadratic(Kstar, total_sigma2);
            if (projected.size() != n || !projected.allFinite()) return false;
            var_e = prior_diag - projected;
        }
        if (var_e.size() != n || !var_e.allFinite()) return false;
        Eigen::VectorXd var_full = Eigen::VectorXd::Zero(n * (D + 1));
        var_full.head(n) = var_e;
        Eigen::VectorXd energy_noise = Eigen::VectorXd::Zero(n);
        priorFromKernelDiagonal(R_e, energy_noise);
        Eigen::VectorXd observation_noise =
            Eigen::VectorXd::Zero(var_full.size());
        observation_noise.head(n) = energy_noise;
        std::vector<char> replaced;
        if (!applyHssvdTrainingRowLatentVariance(
                query.R, var_full, total_sigma2, &observation_noise, &replaced))
            return false;
        var_e = var_full.head(n);
        for (Eigen::Index row = 0; row < var_e.size(); ++row) {
            if (linalg::stablePosteriorVarianceEnabled() &&
                !replaced[static_cast<std::size_t>(row)])
                linalg::requireStablePosteriorVariance(var_e(row),
                                                       prior_diag(row));
            if (!std::isfinite(var_e(row)) || !(var_e(row) >= 0.0))
                return false;
        }
        return publish_training_energy(var_e, false);
    }

#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) return joint_marginal();
#endif
    if (!hasTrainingCholeskyFactor(R_matrix.rows())) return joint_marginal();

#ifdef GPR_LINALG_SCALAPACK
    // hasTrainingCholeskyFactor accepts EITHER an n-by-n dense L or a
    // distributed factor owned by this instance, so a distributed factor
    // reaches here with the dense L still 0-by-0. calculateVariance solves
    // that case through the distributed path; the energy gate needs the
    // same, with none of the sibling's dim-major to observation-major
    // permutation: R_e carries one channel per configuration, so the query
    // side is already observation-major.
    //
    // Order matters. DistributedState::initialize re-initializes the BLACS
    // grid whenever the requested block size differs from the live one, and
    // that drops the cached factor. The query side carries one channel per
    // configuration, so assembling its covariance first would request a
    // block size of 1 against a training grid tiled by D+1 and destroy the
    // very factor this solve needs. The projection is taken while the
    // factor is still live, and the prior diagonal afterwards.
    if (scalapack_state_->training_cholesky_is_distributed) {
        const EigenMatrix R_train =
            hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
        const Eigen::VectorXd R_train_ind =
            hasTrainingPermutation() ? permuteTrainingVector(R_indices)
                                     : R_indices;
        int desc_kk[9];
        std::vector<double> KK_dist;
        assembleCrossCovarianceDistributed(R_train, R_e, R_train_ind, R_e_ind,
                                           KK_dist, desc_kk);
        EigenMatrix prior_matrix;
        evaluateTrainingCovarianceMatrix(R_e, R_e_ind, prior_matrix,
                                         /*serial_per_rank=*/true);
        // Every rank must take the same branch around the triangular solve.
        int prior_ok =
            (prior_matrix.rows() == n && prior_matrix.cols() == n) ? 1 : 0;
        const auto communication = backend().mpi();
        if (communication.is_distributed())
            MPI_Allreduce(MPI_IN_PLACE, &prior_ok, 1, MPI_INT, MPI_MIN,
                          communication.comm);
        if (prior_ok == 0) return false;
        Eigen::VectorXd prior_diag = prior_matrix.diagonal();
        priorFromTrainingDiagonal(R_e, prior_diag);
        Eigen::VectorXd var_e;
        int solved_ok = 0;
        if (linalg::stablePosteriorVarianceEnabled()) {
            var_e = backend().bordered_cholesky_diagonal_distributed(
                L, std::move(KK_dist), desc_kk,
                static_cast<int>(R_train.rows()), static_cast<int>(n),
                prior_diag);
            solved_ok = (var_e.size() == n && var_e.allFinite()) ? 1 : 0;
        } else {
            const Eigen::VectorXd projected =
                backend().forward_solve_mat_colwise_squared_norm_distributed(
                    L, std::move(KK_dist), desc_kk,
                    static_cast<int>(R_train.rows()), static_cast<int>(n));
            if (projected.size() == n) {
                var_e = prior_diag - projected;
                solved_ok = (var_e.size() == n && var_e.allFinite()) ? 1 : 0;
            }
        }
        if (communication.is_distributed())
            MPI_Allreduce(MPI_IN_PLACE, &solved_ok, 1, MPI_INT, MPI_MIN,
                          communication.comm);
        if (solved_ok == 0) return false;
        return publish_training_energy(var_e, true);
    }
#endif

    EigenMatrix cov_matrix;
    evaluateTrainingCovarianceMatrix(R_e, R_e_ind, cov_matrix,
                                     /*serial_per_rank=*/true);
    if (cov_matrix.rows() != n || cov_matrix.cols() != n) return false;
    const EigenMatrix KK = trainingCrossCovarianceInFactorRows(
        R_e, R_e_ind, /*serial_per_rank=*/true);
    if (KK.rows() != R_matrix.rows() || KK.cols() != n) return false;
    Eigen::VectorXd prior_diag = cov_matrix.diagonal();
    priorFromTrainingDiagonal(R_e, prior_diag);
    const EigenMatrix kk_eval = rigid_deflation_.isActiveForFullOrder(KK.rows())
                                    ? rigid_deflation_.projectRows(KK)
                                    : KK;
    Eigen::VectorXd var_e;
    if (linalg::stablePosteriorVarianceEnabled())
        var_e = trainingSolver().posteriorVarianceDiagonal(kk_eval, prior_diag);
    else
        var_e = prior_diag - trainingSolver().quadraticDiagonal(kk_eval);
    return publish_training_energy(var_e, true);
}

bool GaussianProcessRegression::canCertifyEnergyVarianceInterval() const
{
    return !(atomic_environment_model_ || active_posterior_ ||
             (sexpat_cov_func && sexpat_cov_func->usesManifoldChart()) ||
             (rff_replaces_exact_ && rff_model_.isBuilt()) ||
             uncertainty_mode_ != UncertaintyMode::MAP ||
             R_matrix.rows() <= 0 || R_indices.size() != R_matrix.rows() ||
             !canUseHssvdVariance() ||
             !hssvd_basis_.supportsBorderedVarianceInterval());
}

bool GaussianProcessRegression::tryBorderedNoiseReport(
    BorderedNoiseReport& report)
{
    // The certificate reads the HS-SVD basis. A discarded basis is rebuilt
    // by the same entry the energy-variance interval uses, then certified.
    reconcilePredictiveFactorWithHyperparameters();
    if (!canCertifyEnergyVarianceInterval()) return false;
    // The report is in gpr_model_get_sigma2 units: y_scale^2 only. The LOO
    // calibration rescales predicted variance, never the noise or the
    // certificate gap. y_scale = 1 is disabled normalization, where the units
    // coincide. Any other scale that is not finite and positive with a normal
    // square has no units to report in, and is rejected instead of reporting
    // the training-unit values as physical ones. The scale stays in the
    // working type, as in the energy gate: the report is decided from the
    // enclosure of y_scale^2, never from a binary64 y_scale * y_scale, and an
    // enclosure that is not positive and finite certifies nothing.
    if (!outputScaleConvertsUnits())
        throw std::domain_error(
            "the noise floor report needs a finite positive output scale "
            "whose square is a normal binary64");
    const double y_scale = y_scale_;
    if (!gpr::extended::varianceScaleEnclosure<gpr::extended::WorkingReal>(
             y_scale, 1.0)
             .valid)
        return false;
    report = hssvd_basis_.borderedNoiseReport(totalPosteriorNoiseVariance(),
                                              y_scale, 1.0);
    return true;
}

bool GaussianProcessRegression::tryGateEnergyVarianceInterval(
    const Observation& query, Eigen::RowVectorXd& energy_variance_lower,
    Eigen::RowVectorXd& energy_variance_upper)
{
    reconcilePredictiveFactorWithHyperparameters();
    ScopedVarianceTimer variance_timer;
    energy_variance_lower.resize(0);
    energy_variance_upper.resize(0);
    const Index_t n = query.R.rows();
    const Index_t D = query.R.cols();
    if (n <= 0 || D <= 0) return false;
    if (!canCertifyEnergyVarianceInterval()) return false;

    EigenMatrix R_e = query.R;
    Eigen::VectorXd R_e_ind = Eigen::VectorXd::Zero(n);
    EigenMatrix Kstar;
    Eigen::VectorXd prior_diag;
    if (assembleHssvdDualCrossCovariance(R_e, Kstar, &prior_diag,
                                         /*energy_only=*/true)) {
        priorFromKernelDiagonal(R_e, prior_diag);
    } else {
        evaluateCovarianceMatrix(R_matrix, R_e, R_indices, R_e_ind, Kstar,
                                 /*serial_per_rank=*/true);
        EigenMatrix cov_matrix;
        evaluateTrainingCovarianceMatrix(R_e, R_e_ind, cov_matrix,
                                         /*serial_per_rank=*/true);
        if (cov_matrix.rows() != n || cov_matrix.cols() != n)
            throw std::logic_error(
                "energy variance interval prior assembly failed");
        prior_diag = cov_matrix.diagonal();
        priorFromTrainingDiagonal(R_e, prior_diag);
    }
    if (Kstar.rows() != hssvd_basis_.numObs() || Kstar.cols() != n ||
        prior_diag.size() != n)
        throw std::logic_error(
            "energy variance interval covariance assembly failed");

    std::vector<BorderedVarianceInterval> intervals;
    try {
        intervals = hssvd_basis_.noisyBorderedVarianceIntervals(
            Kstar, prior_diag, totalPosteriorNoiseVariance());
    } catch (const std::runtime_error& err) {
        throw std::domain_error(err.what());
    }
    if (static_cast<Index_t>(intervals.size()) != n)
        throw std::logic_error(
            "energy variance interval result extent mismatch");

    using Work = gpr::extended::WorkingReal;
    const auto scale = gpr::extended::varianceScaleEnclosure<Work>(
        y_scale_, hssvd_variance_calibration_factor_);
    if (!scale.valid) return false;

    energy_variance_lower.resize(n);
    energy_variance_upper.resize(n);
    for (Index_t i = 0; i < n; ++i) {
        const auto& iv = intervals[static_cast<std::size_t>(i)];
        if (!std::isfinite(iv.lower) || !std::isfinite(iv.upper)) return false;
        const double lo = gpr::extended::scaledLowerBound(iv.lower, scale);
        const double hi = gpr::extended::scaledUpperBound(iv.upper, scale);
        if (!(hi >= lo))
            throw std::logic_error(
                "energy variance interval endpoints are inconsistent");
        energy_variance_lower(i) = lo;
        energy_variance_upper(i) = hi;
    }
    // The energy gate multiplies by this factor when it is finite and not 1.
    // These endpoints are that operator after the output-scale and calibration
    // enclosure, so they take the same factor before the sign check. A unit
    // factor, which is every Gaussian process, leaves the stored endpoints
    // untouched. A negative finite factor reverses them; the upper endpoint
    // is then negative, which is the documented domain_error.
    const double predictive_scale = predictiveVarianceScale();
    if (predictive_scale != 1.0 && std::isfinite(predictive_scale)) {
        energy_variance_lower.array() *= predictive_scale;
        energy_variance_upper.array() *= predictive_scale;
        for (Index_t i = 0; i < n; ++i) {
            if (!(energy_variance_upper(i) >= 0.0))
                throw std::domain_error(
                    "the bordered variance upper bound is negative");
            if (!(energy_variance_upper(i) >= energy_variance_lower(i)))
                throw std::logic_error(
                    "energy variance interval endpoints are inconsistent");
        }
    }
    return true;
}

void GaussianProcessRegression::
    calculateBackgroundObservationPosteriorCrossCovariance(
        const EigenMatrix& left, const EigenMatrix& right,
        EigenMatrix& covariance, const Eigen::VectorXd* mean_weights)
{
    if (left.cols() != right.cols() || !left.allFinite() || !right.allFinite())
        throw std::invalid_argument(
            "invalid posterior cross-covariance geometry");
    const Eigen::Index channels = left.cols() + 1;
    if (mean_weights && (mean_weights->size() != right.rows() * channels ||
                         !mean_weights->allFinite()))
        throw std::invalid_argument("invalid posterior mean coefficients");
    if (left.rows() == 0 || right.rows() == 0) {
        covariance = EigenMatrix::Zero(
            left.rows() * channels, mean_weights ? 1 : right.rows() * channels);
        return;
    }
    const double variance_scale2 = checkedOutputVarianceScaleSquared();
    if (detail::matrixExactlyEqual(left, right)) {
        calculateBackgroundObservationPosteriorCovariance(left, covariance,
                                                          false);
        if (mean_weights) covariance = (covariance * *mean_weights).eval();
        return;
    }
    ensurePosteriorFactorForPrediction();
    const bool spectral = canUseHssvdVariance();
    // Coincident training channels use the statistical-noise identity below.
    // Its entrywise corrections precede contraction with the fitted weights.
    const bool training_pair =
        spectral && mean_weights &&
        ((hssvdTrainingChannelsForQueries(left).array() >= 0).any() ||
         (hssvdTrainingChannelsForQueries(right).array() >= 0).any());
    const bool contract = mean_weights && !training_pair;
    aux::AuxiliaryFunctionality layout;
    EigenMatrix left_rows, right_rows;
    Eigen::VectorXd left_indices, right_indices;
    layout.assembleMatrixOfRepetitiveCoordinates(left, left_rows, left_indices);
    layout.assembleMatrixOfRepetitiveCoordinates(right, right_rows,
                                                 right_indices);
    EigenMatrix prior;
    evaluateCovarianceMatrix(left_rows, right_rows, left_indices, right_indices,
                             prior, /*serial_per_rank=*/true);
    if (contract) prior = (prior * *mean_weights).eval();
    covariance = prior;

    // Each cross block conditions on the same retained background. The
    // query self-covariance and residual self-covariance are unnecessary for
    // K(left,right | training) and for its contraction in the active mean.
    const auto training_cross = [&](const EigenMatrix& positions,
                                    const EigenMatrix& rows,
                                    const Eigen::VectorXd& indices,
                                    EigenMatrix& cross, bool spectral) {
        if (!spectral ||
            !assembleHssvdDualFullCrossCovariance(positions, cross, nullptr)) {
            evaluateCovarianceMatrix(R_matrix, rows, R_indices, indices, cross,
                                     /*serial_per_rank=*/true);
        }
    };
    if (spectral) {
        EigenMatrix left_cross, right_cross;
        training_cross(left, left_rows, left_indices, left_cross, true);
        training_cross(right, right_rows, right_indices, right_cross, true);
        if (contract) right_cross = (right_cross * *mean_weights).eval();
        const double noise = totalPosteriorNoiseVariance();
        if (subtractStableBasisProjectedCrossCovariance(
                hssvd_basis_, left_cross, right_cross, prior, noise, covariance,
                contract, left.rows(), right.rows())) {
            if (!contract)
                applyHssvdTrainingRowLatentCrossCovariance(left, right,
                                                           covariance, noise);
        } else if (linalg::stablePosteriorVarianceEnabled()) {
            throw linalg::StableVarianceError(
                "stable posterior cross covariance: the HS-SVD cross "
                "covariance does not match the basis");
        } else {
            covariance = prior;
        }
    } else if (hasTrainingCholeskyFactor(R_matrix.rows()) &&
               prepareVarianceSubset(left)) {
        // Conditioned on the subset chosen for the left query (the active
        // posterior asks for the cross covariance between a query and
        // every active row; the full solve was 1.9 s per band outer on
        // oxirane).
        EigenMatrix left_cross, right_cross;
        if (!varianceSubsetCrossCovariance(left_rows, left_indices,
                                           left_cross) ||
            !varianceSubsetCrossCovariance(right_rows, right_indices,
                                           right_cross))
            throw std::runtime_error("variance subset cross covariance failed");
        ++variance_subset_queries_;
        if (contract) right_cross = (right_cross * *mean_weights).eval();
        subtractCholeskyCrossCovariance(
            {*variance_subset_backend_, variance_subset_factor_}, left_cross,
            right_cross, covariance);
    } else if (hasTrainingCholeskyFactor(R_matrix.rows())) {
        EigenMatrix left_cross, right_cross;
        training_cross(left, left_rows, left_indices, left_cross, false);
        training_cross(right, right_rows, right_indices, right_cross, false);
        left_cross = permuteTrainingRows(left_cross);
        if (contract) {
            right_cross = permuteTrainingRows(right_cross * *mean_weights);
        } else {
            right_cross = permuteTrainingRows(right_cross);
        }
        if (rigid_deflation_.isActiveForFullOrder(left_cross.rows())) {
            left_cross = rigid_deflation_.projectRows(left_cross);
            right_cross = rigid_deflation_.projectRows(right_cross);
        }
        if (contract) {
            const Eigen::VectorXd action =
                trainingSolver().solve(right_cross.col(0));
            covariance.col(0).noalias() -= left_cross.transpose() * action;
            covariance *= variance_scale2;
            return;
        }
        subtractCholeskyCrossCovariance(trainingSolver(), left_cross,
                                        right_cross, covariance);
    }
    covariance *= variance_scale2;
    if (mean_weights && !contract)
        covariance = (covariance * *mean_weights).eval();
}

void GaussianProcessRegression::
    calculateBackgroundObservationMarginalAndCrossCovariance(
        const EigenMatrix& left, const EigenMatrix& right,
        EigenMatrix& diagonal, EigenMatrix& cross)
{
    const double variance_scale2 = checkedOutputVarianceScaleSquared();
    ensurePosteriorFactorForPrediction();
    if (canUseHssvdVariance() || left.rows() >= right.rows() ||
        !hasTrainingCholeskyFactor(R_matrix.rows()) ||
        !prepareVarianceSubset(left)) {
        calculateBackgroundObservationPosteriorCovariance(left, diagonal, false,
                                                          true);
        calculateBackgroundObservationPosteriorCrossCovariance(left, right,
                                                               cross);
        return;
    }

    aux::AuxiliaryFunctionality layout;
    EigenMatrix left_rows, right_rows;
    Eigen::VectorXd left_indices, right_indices;
    layout.assembleMatrixOfRepetitiveCoordinates(left, left_rows, left_indices);
    layout.assembleMatrixOfRepetitiveCoordinates(right, right_rows,
                                                 right_indices);
    EigenMatrix left_cross, right_cross;
    if (!varianceSubsetCrossCovariance(left_rows, left_indices, left_cross) ||
        !varianceSubsetCrossCovariance(right_rows, right_indices, right_cross))
        throw std::runtime_error("variance subset cross covariance failed");

    // Both moments use the same query columns and subset factor. Their
    // common forward solve is W = L^-1 K(S,left); the rectangular
    // correction is (L^-T W)^T K(S,right). Solving the smaller query side
    // preserves the cross-covariance algorithm and its contraction order.
    const EigenMatrix whitened = variance_subset_backend_->forward_solve_mat(
        variance_subset_factor_, left_cross);
    const Eigen::VectorXd prior = observationKernelDiagonal(left);
    if (linalg::stablePosteriorVarianceEnabled())
        diagonal = linalg::borderedCholeskyDiagonalWith(prior, whitened, [&] {
            return varianceSubsetSchurRelativeError(
                *variance_subset_backend_, variance_subset_factor_,
                variance_subset_rows_.rows());
        });
    else
        diagonal = prior - whitened.colwise().squaredNorm().transpose();
    evaluateCovarianceMatrix(left_rows, right_rows, left_indices, right_indices,
                             cross, /*serial_per_rank=*/true);
    const EigenMatrix action = variance_subset_backend_->back_solve_mat(
        variance_subset_factor_, whitened);
    cross.noalias() -= action.transpose() * right_cross;
    variance_subset_queries_ += 2;

    diagonal *= variance_scale2;
    cross *= variance_scale2;
}

void GaussianProcessRegression::calculateObservationPosteriorCovariance(
    const EigenMatrix& positions, EigenMatrix& K_post,
    const bool allow_hssvd_local)
{
    reconcilePredictiveFactorWithHyperparameters();
    (void)checkedOutputVarianceScaleSquared();
    if (atomic_environment_model_) {
        calculateAtomicEnvironmentCovariance(positions, K_post);
        return;
    }
    if (active_posterior_) {
        calculateActivePosteriorCovariance(positions, K_post);
        return;
    }
    // Above the design cutoff the exact factor is cleared and the feature
    // regression is the posterior. The kernel prior of that cleared factor
    // is not the predictive covariance. Layered Laplace-slice features
    // replace the mean only, so their variance stays on the arms below.
    if (rff_replaces_exact_ && rff_model_.isBuilt()) {
        rff_model_.calculateObservationCovariance(positions, K_post);
        if (rff_standardized_targets_) {
            const double scale =
                (std::isfinite(y_scale_) && y_scale_ > 0.0) ? y_scale_ : 1.0;
            const double scale_sq = scale * scale;
            if (scale_sq != 1.0) K_post *= scale_sq;
        }
        return;
    }
    if (calculateLaplaceObservationCovariance(positions, K_post)) return;
    calculateBackgroundObservationPosteriorCovariance(positions, K_post,
                                                      allow_hssvd_local);
}

double GaussianProcessRegression::calculateObservationFunctionalVariance(
    const EigenMatrix& positions, const Eigen::VectorXd& weights)
{
    if (positions.cols() <= 0 || !positions.allFinite() ||
        weights.size() != positions.rows() * (positions.cols() + 1) ||
        !weights.allFinite())
        throw std::invalid_argument("invalid posterior observation functional");
    if (positions.rows() == 0) return 0.0;
    reconcilePredictiveFactorWithHyperparameters();
    (void)checkedOutputVarianceScaleSquared();
    if (atomic_environment_model_)
        return calculateAtomicEnvironmentFunctionalVariance(positions, weights);
    if (active_posterior_)
        return calculateActivePosteriorFunctionalVariance(positions, weights);
    if (rff_replaces_exact_ && rff_model_.isBuilt()) {
        EigenMatrix covariance;
        rff_model_.calculateObservationCovariance(positions, covariance);
        if (rff_standardized_targets_) {
            const double scale =
                (std::isfinite(y_scale_) && y_scale_ > 0.0) ? y_scale_ : 1.0;
            const double scale_sq = scale * scale;
            if (scale_sq != 1.0) covariance *= scale_sq;
        }
        return static_cast<double>(weights.cast<long double>().dot(
            covariance.cast<long double>() * weights.cast<long double>()));
    }
    EigenMatrix integrated;
    if (calculateLaplaceObservationCovariance(positions, integrated, &weights))
        return integrated(0, 0);
    return calculateBackgroundObservationFunctionalVariance(positions, weights);
}

double
GaussianProcessRegression::calculateBackgroundObservationFunctionalVariance(
    const EigenMatrix& positions, const Eigen::VectorXd& weights)
{
    const double variance_scale2 = checkedOutputVarianceScaleSquared();
    ensurePosteriorFactorForPrediction();
    const bool spectral = canUseHssvdVariance();
    if (spectral && !linalg::stablePosteriorVarianceEnabled()) {
        // The functional is w^T K w of the joint posterior. The rank
        // truncation, its second residual projection, and the training-row
        // latent identity are applied to that matrix before the contraction.
        // A separate projection leaves an in-range component in the
        // complement and skips the identity, which moves a curvature
        // uncertainty off w^T K w by a few nanounits.
        EigenMatrix covariance;
        calculateBackgroundObservationPosteriorCovariance(positions, covariance,
                                                          false);
        return static_cast<double>(weights.cast<long double>().dot(
            covariance.cast<long double>() * weights.cast<long double>()));
    }
    EigenMatrix rows, prior, cross;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    evaluateCovarianceMatrix(rows, rows, indices, indices, prior,
                             /*serial_per_rank=*/true);
    if (spectral) {
        const Eigen::VectorXi training_channels =
            hssvdTrainingChannelsForQueries(positions);
        if (training_channels.size() == weights.size() &&
            (training_channels.array() >= 0).any()) {
            // Coincident training channels need the exact latent-row identity
            // for all mixed entries before the contraction.
            EigenMatrix covariance;
            calculateBackgroundObservationPosteriorCovariance(
                positions, covariance, false);
            linalg::ExactSum value;
            linalg::ExactSum signal;
            for (Eigen::Index column = 0; column < covariance.cols(); ++column)
                for (Eigen::Index row = 0; row < covariance.rows(); ++row) {
                    value.addTripleProduct(
                        weights(row), covariance(row, column), weights(column));
                    signal.addTripleProduct(weights(row), prior(row, column),
                                            weights(column));
                }
            double variance = value.value();
            linalg::requireStablePosteriorVariance(
                variance, signal.value() * variance_scale2);
            return variance;
        }
        if (!assembleHssvdDualFullCrossCovariance(positions, cross, nullptr))
            evaluateCovarianceMatrix(R_matrix, rows, R_indices, indices, cross,
                                     /*serial_per_rank=*/true);
        double variance = hssvd_basis_.posteriorVarianceAction(
            cross, prior, weights, totalPosteriorNoiseVariance());
        linalg::ExactSum signal;
        for (Eigen::Index column = 0; column < prior.cols(); ++column)
            for (Eigen::Index row = 0; row < prior.rows(); ++row)
                signal.addTripleProduct(weights(row), prior(row, column),
                                        weights(column));
        linalg::requireStablePosteriorVariance(variance, signal.value());
        return variance * variance_scale2;
    }

    if (!linalg::stablePosteriorVarianceEnabled()) {
        const long double prior_variance = weights.cast<long double>().dot(
            prior.cast<long double>() * weights.cast<long double>());
        long double projected_variance = 0.0L;
        if (hasTrainingCholeskyFactor(R_matrix.rows()) &&
            prepareVarianceSubset(positions)) {
            if (!varianceSubsetCrossCovariance(rows, indices, cross))
                throw std::runtime_error(
                    "variance subset cross covariance failed");
            const Eigen::VectorXd rhs =
                (cross.cast<long double>() * weights.cast<long double>())
                    .cast<double>();
            const Eigen::VectorXd solved =
                variance_subset_backend_->forward_solve(variance_subset_factor_,
                                                        rhs);
            projected_variance = solved.cast<long double>().squaredNorm();
            ++variance_subset_queries_;
        } else if (hasTrainingCholeskyFactor(R_matrix.rows())) {
            evaluateCovarianceMatrix(R_matrix, rows, R_indices, indices, cross,
                                     /*serial_per_rank=*/true);
            const Eigen::VectorXd rhs =
                (cross.cast<long double>() * weights.cast<long double>())
                    .cast<double>();
            const Eigen::VectorXd rhs_perm = permuteTrainingVector(rhs);
            const Eigen::VectorXd rhs_proj =
                rigid_deflation_.isActiveForFullOrder(rhs_perm.size())
                    ? rigid_deflation_.projectVector(rhs_perm)
                    : rhs_perm;
            const Eigen::VectorXd solved = trainingSolver().whiten(rhs_proj);
            projected_variance = solved.cast<long double>().squaredNorm();
        }
        return static_cast<double>((prior_variance - projected_variance) *
                                   variance_scale2);
    }

    Eigen::VectorXd solved;
    bool solved_with_subset_factor = false;
    if (hasTrainingCholeskyFactor(R_matrix.rows()) &&
        prepareVarianceSubset(positions)) {
        // A functional and the joint covariance condition on the same
        // configured observations, including a caller-supplied footprint.
        if (!varianceSubsetCrossCovariance(rows, indices, cross))
            throw std::runtime_error("variance subset cross covariance failed");
        // A scalar functional needs one right-hand side: L^-1(K w) equals
        // (L^-1 K) w. The wide contraction retains signed-stencil cancellation
        // before the subset's distributed or local triangular solve.
        const Eigen::VectorXd rhs =
            (cross.cast<long double>() * weights.cast<long double>())
                .cast<double>();
        solved = variance_subset_backend_->forward_solve(
            variance_subset_factor_, rhs);
        ++variance_subset_queries_;
        solved_with_subset_factor = true;
    } else if (hasTrainingCholeskyFactor(R_matrix.rows())) {
        evaluateCovarianceMatrix(R_matrix, rows, R_indices, indices, cross,
                                 /*serial_per_rank=*/true);
        const Eigen::VectorXd rhs =
            (cross.cast<long double>() * weights.cast<long double>())
                .cast<double>();
        const Eigen::VectorXd rhs_perm = permuteTrainingVector(rhs);
        const Eigen::VectorXd rhs_proj =
            rigid_deflation_.isActiveForFullOrder(rhs_perm.size())
                ? rigid_deflation_.projectVector(rhs_perm)
                : rhs_perm;
        solved = trainingSolver().whiten(rhs_proj);
    }
    return linalg::borderedCholeskyActionVarianceWith(
               prior, weights, solved,
               [&] {
                   return solved_with_subset_factor
                              ? varianceSubsetSchurRelativeError(
                                    *variance_subset_backend_,
                                    variance_subset_factor_,
                                    variance_subset_rows_.rows())
                              : trainingSolver().schurRelativeError();
               }) *
           variance_scale2;
}

#ifdef GPR_LINALG_SCALAPACK
void GaussianProcessRegression::calculateCholeskyPosteriorCovarianceDistributed(
    linalg::BackendContext& execution, const EigenMatrix& factor,
    const EigenMatrix& training_rows, const Eigen::VectorXd& training_indices,
    const EigenMatrix& query_rows, const Eigen::VectorXd& query_indices,
    const EigenMatrix& prior, EigenMatrix& posterior, const bool diagonal_only)
{
    // Training rows follow the factor. Joint query channels are interleaved
    // by geometry for assembly and restored to channel order in the result.
    // The cross covariance and its solved panels remain distributed.
    const Eigen::Index channels = query_rows.cols();
    const Eigen::Index n_channels = query_rows.rows();
    const Eigen::Index n_query = n_channels / channels;
    std::vector<Index_t> query_permutation(
        static_cast<std::size_t>(n_channels));
    for (Eigen::Index image = 0; image < n_query; ++image)
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            query_permutation[static_cast<std::size_t>(
                image * channels + channel)] = channel * n_query + image;

    EigenMatrix query_rows_permuted(n_channels, query_rows.cols());
    Eigen::VectorXd query_indices_permuted(n_channels);
    for (Eigen::Index row = 0; row < n_channels; ++row) {
        const Index_t source = query_permutation[static_cast<std::size_t>(row)];
        query_rows_permuted.row(row) = query_rows.row(source);
        query_indices_permuted(row) = query_indices(source);
    }

    int descriptor[9];
    std::vector<double> cross_covariance;
    assembleCrossCovarianceDistributed(
        training_rows, query_rows_permuted, training_indices,
        query_indices_permuted, cross_covariance, descriptor, &execution);
    if (!linalg::stablePosteriorVarianceEnabled()) {
        EigenMatrix projected;
        if (diagonal_only) {
            projected =
                execution.forward_solve_mat_colwise_squared_norm_distributed(
                    factor, std::move(cross_covariance), descriptor,
                    static_cast<int>(training_rows.rows()),
                    static_cast<int>(n_channels));
        } else {
            projected = execution.forward_solve_mat_bilinear_distributed(
                factor, std::move(cross_covariance), descriptor,
                static_cast<int>(training_rows.rows()),
                static_cast<int>(n_channels));
        }
        posterior = prior;
        for (Eigen::Index row = 0; row < n_channels; ++row) {
            const Index_t destination_row =
                query_permutation[static_cast<std::size_t>(row)];
            if (diagonal_only) {
                posterior(destination_row, 0) -= projected(row, 0);
                continue;
            }
            for (Eigen::Index column = 0; column < n_channels; ++column) {
                const Index_t destination_column =
                    query_permutation[static_cast<std::size_t>(column)];
                posterior(destination_row, destination_column) -=
                    projected(row, column);
            }
        }
        return;
    }
    EigenMatrix projected;
    Eigen::VectorXd diagonal;
    Eigen::VectorXd prior_permuted(n_channels);
    for (Eigen::Index row = 0; row < n_channels; ++row)
        prior_permuted(row) = prior(
            query_permutation[static_cast<std::size_t>(row)],
            diagonal_only ? 0
                          : query_permutation[static_cast<std::size_t>(row)]);
    if (diagonal_only) {
        diagonal = execution.bordered_cholesky_diagonal_distributed(
            factor, std::move(cross_covariance), descriptor,
            static_cast<int>(training_rows.rows()),
            static_cast<int>(n_channels), prior_permuted);
    } else {
        projected = execution.forward_solve_mat_bilinear_distributed(
            factor, std::move(cross_covariance), descriptor,
            static_cast<int>(training_rows.rows()),
            static_cast<int>(n_channels), &prior_permuted, &diagonal);
    }
    posterior = prior;
    for (Eigen::Index row = 0; row < n_channels; ++row) {
        const Index_t destination_row =
            query_permutation[static_cast<std::size_t>(row)];
        if (diagonal_only) {
            posterior(destination_row, 0) = diagonal(row);
            continue;
        }
        for (Eigen::Index column = 0; column < n_channels; ++column) {
            const Index_t destination_column =
                query_permutation[static_cast<std::size_t>(column)];
            posterior(destination_row, destination_column) -=
                projected(row, column);
        }
    }
    if (!diagonal_only)
        for (Eigen::Index row = 0; row < n_channels; ++row) {
            const Index_t destination =
                query_permutation[static_cast<std::size_t>(row)];
            posterior(destination, destination) = diagonal(row);
        }
}
#endif

void GaussianProcessRegression::
    calculateBackgroundObservationPosteriorCovariance(
        const EigenMatrix& positions, EigenMatrix& K_post,
        const bool allow_hssvd_local, const bool diagonal_only)
{
    const Eigen::Index n_query = positions.rows();
    const Eigen::Index dimensions = positions.cols();
    hssvd_last_local_posterior_config_count_for_testing_ = 0;
    hssvd_last_local_posterior_observation_count_for_testing_ = 0;
    hssvd_last_local_posterior_condition_for_testing_ = 0.0;
    if (n_query <= 0 || dimensions <= 0) {
        K_post.resize(0, 0);
        return;
    }
    const double variance_scale2 = checkedOutputVarianceScaleSquared();

    ensurePosteriorFactorForPrediction();

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux_func.assembleMatrixOfRepetitiveCoordinates(positions, query_rows,
                                                   query_indices);

    EigenMatrix prior;
    if (diagonal_only) {
        prior = observationKernelDiagonal(positions);
    } else {
        evaluateCovarianceMatrix(query_rows, query_rows, query_indices,
                                 query_indices, prior,
                                 /*serial_per_rank=*/true);
    }

    bool used_global_hssvd = false;
    bool used_local = false;
    bool schur_checked = false;
    if (canUseHssvdVariance()) {
        used_local = allow_hssvd_local && !diagonal_only &&
                     calculateObservationPosteriorCovarianceHssvdLocal(
                         positions, query_rows, query_indices, prior, K_post);
        if (!used_local) {
            EigenMatrix cross_covariance;
            if (!assembleHssvdDualFullCrossCovariance(
                    positions, cross_covariance, nullptr)) {
                evaluateCovarianceMatrix(R_matrix, query_rows, R_indices,
                                         query_indices, cross_covariance,
                                         /*serial_per_rank=*/true);
            }
            const double total_sigma2 = totalPosteriorNoiseVariance();
            const bool reduced =
                cross_covariance.rows() == hssvd_basis_.numObs() &&
                cross_covariance.cols() == query_rows.rows() &&
                (diagonal_only ? subtractStableBasisProjectedDiagonal(
                                     hssvd_basis_, cross_covariance,
                                     prior.col(0), total_sigma2, K_post)
                               : subtractStableBasisProjectedCovariance(
                                     hssvd_basis_, cross_covariance, prior,
                                     total_sigma2, K_post, n_query));
            if (!reduced) {
                if (linalg::stablePosteriorVarianceEnabled())
                    throw linalg::StableVarianceError(
                        "stable posterior covariance: the HS-SVD cross "
                        "covariance does not match the basis or the reduction "
                        "failed");
                K_post = prior;
            } else {
                used_global_hssvd = true;
                // The latent training-row formula rewrites the entries of the
                // channels it matches, so it runs before the certified floor,
                // which then skips them and counts only what remains.
                std::vector<char> replaced;
                if (diagonal_only) {
                    Eigen::VectorXd diagonal = K_post.col(0);
                    if (!applyHssvdTrainingRowLatentVariance(
                            positions, diagonal, total_sigma2, nullptr,
                            &replaced) &&
                        linalg::stablePosteriorVarianceEnabled())
                        throw linalg::StableVarianceError(
                            "stable posterior variance: the training-row "
                            "identity failed");
                    K_post = diagonal;
                } else {
                    applyHssvdTrainingRowLatentCovariance(
                        positions, K_post, total_sigma2, &replaced);
                }
                if (!linalg::stablePosteriorVarianceEnabled()) {
                    Eigen::VectorXd schur_diagonal =
                        diagonal_only ? Eigen::VectorXd(K_post.col(0))
                                      : Eigen::VectorXd(K_post.diagonal());
                    const Eigen::VectorXd schur_prior =
                        diagonal_only ? Eigen::VectorXd(prior.col(0))
                                      : Eigen::VectorXd(prior.diagonal());
                    hssvd_basis_.floorCertifiedSchurDiagonal(
                        cross_covariance, schur_prior, total_sigma2,
                        schur_diagonal, &replaced);
                    if (diagonal_only)
                        K_post.col(0) = schur_diagonal;
                    else
                        K_post.diagonal() = schur_diagonal;
                }
            }
        }
    } else if (!hasTrainingCholeskyFactor(R_matrix.rows())) {
        K_post = prior;
    } else if (calculateObservationPosteriorCovarianceSubset(
                   positions, query_rows, query_indices, prior, K_post,
                   diagonal_only)) {
        // Conditioned on the nearest configurations only.
        schur_checked = true;
    } else {
        schur_checked = true;
#ifdef GPR_LINALG_SCALAPACK
        const EigenMatrix training_rows =
            hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
        const Eigen::VectorXd training_indices =
            hasTrainingPermutation() ? permuteTrainingVector(R_indices)
                                     : R_indices;
        calculateCholeskyPosteriorCovarianceDistributed(
            backend(), L, training_rows, training_indices, query_rows,
            query_indices, prior, K_post, diagonal_only);
#else
        const EigenMatrix cross_covariance =
            trainingCrossCovarianceInFactorRows(query_rows, query_indices,
                                                /*serial_per_rank=*/false);
        const EigenMatrix cross_proj =
            rigid_deflation_.isActiveForFullOrder(cross_covariance.rows())
                ? rigid_deflation_.projectRows(cross_covariance)
                : cross_covariance;
        if (diagonal_only) {
            if (linalg::stablePosteriorVarianceEnabled())
                K_post = trainingSolver().posteriorVarianceDiagonal(
                    cross_proj, prior.col(0));
            else {
                const EigenMatrix solved =
                    trainingSolver().whitenColumns(cross_proj);
                K_post =
                    prior.col(0) - solved.colwise().squaredNorm().transpose();
            }
        } else {
            const EigenMatrix solved =
                trainingSolver().whitenColumns(cross_proj);
            K_post = prior - solved.transpose() * solved;
            if (linalg::stablePosteriorVarianceEnabled())
                K_post.diagonal() = linalg::borderedCholeskyDiagonalWith(
                    prior.diagonal(), solved,
                    [&] { return trainingSolver().schurRelativeError(); });
        }
#endif
    }

    if (!diagonal_only) K_post = 0.5 * (K_post + K_post.transpose()).eval();
    if (linalg::stablePosteriorVarianceEnabled()) {
        // A Cholesky-backed diagonal was checked against its factor's
        // allowance and clamped where it was formed. The remaining paths
        // (stable basis, the prior alone) have no solve behind them and keep
        // the compensated-sum allowance.
        if (!schur_checked)
            for (Eigen::Index i = 0; i < K_post.rows(); ++i) {
                const Eigen::Index column = diagonal_only ? 0 : i;
                linalg::requireStablePosteriorVariance(K_post(i, column),
                                                       prior(i, column));
            }
        // The global and local HS-SVD covariances are formed by a
        // projection, not a Cholesky factor. A correctly rounded reduction
        // can still leave a tiny negative eigenvalue while the marginal
        // variances stay nonnegative. Project that matrix onto the PSD cone
        // without touching those variances.
        if ((used_global_hssvd || used_local) && !diagonal_only &&
            !stabilizePosteriorCovariance(K_post))
            throw linalg::StableVarianceError(
                "stable posterior covariance is not positive semidefinite");
    }
    K_post *= variance_scale2;
}

bool GaussianProcessRegression::prepareVarianceSubset(
    const EigenMatrix& positions)
{
    const Eigen::Index dof = R_matrix.cols() - 1;
    const Eigen::Index repeat = dof + 1;
    const bool forced = !variance_subset_forced_ids_.empty();
    if ((!forced && variance_subset_configurations_ <= 0) || dof <= 0 ||
        R_matrix.rows() % repeat != 0 || R_indices.size() != R_matrix.rows() ||
        positions.rows() <= 0 || positions.cols() != dof)
        return false;
    const Eigen::Index ntrain = R_matrix.rows() / repeat;
    std::vector<int> selected;
    if (forced) {
        // The caller's configurations (the search footprint), those that
        // exist; every configuration selected is the full solve.
        for (const int id: variance_subset_forced_ids_)
            if (id >= 0 && id < ntrain) selected.push_back(id);
        if (selected.empty() ||
            static_cast<Eigen::Index>(selected.size()) >= ntrain)
            return false;
    } else {
        const int m = variance_subset_configurations_;
        if (ntrain <= m) return false;
        // The nearest configurations to any query row, in the
        // pair-distance metric the admission rules use; a tie keeps the
        // earlier row.
        const Coord training = R_matrix.topRows(ntrain);
        std::vector<double> distances(static_cast<std::size_t>(ntrain),
                                      std::numeric_limits<double>::infinity());
        aux::Distance distance;
        for (Eigen::Index r = 0; r < positions.rows(); ++r) {
            const Coord query = positions.row(r);
            FieldMatrixd dist;
            distance.dist_emd(query, training, atoms_config, dist);
            if (dist.size() != ntrain || !dist.allFinite()) return false;
            for (Eigen::Index i = 0; i < ntrain; ++i)
                distances[static_cast<std::size_t>(i)] = std::min(
                    distances[static_cast<std::size_t>(i)], dist.data()[i]);
        }
        selected.resize(static_cast<std::size_t>(ntrain));
        std::iota(selected.begin(), selected.end(), 0);
        std::partial_sort(
            selected.begin(), selected.begin() + m, selected.end(),
            [&](int a, int b) {
                const double da = distances[static_cast<std::size_t>(a)];
                const double db = distances[static_cast<std::size_t>(b)];
                return da == db ? a < b : da < db;
            });
        selected.resize(static_cast<std::size_t>(m));
        std::sort(selected.begin(), selected.end());
    }
    const int m = static_cast<int>(selected.size());
    const bool cached = variance_subset_epoch_ == factor_epoch_ &&
                        variance_subset_ids_ == selected &&
                        variance_subset_backend_ != nullptr &&
                        variance_subset_rows_.rows() == m * repeat;
    if (cached) return true;
    EigenMatrix local_x(m * repeat, R_matrix.cols());
    Eigen::VectorXd local_ind(m * repeat);
    for (Eigen::Index block = 0; block < repeat; ++block)
        for (Eigen::Index j = 0; j < m; ++j) {
            const Eigen::Index src =
                block * ntrain + selected[static_cast<std::size_t>(j)];
            local_x.row(block * m + j) = R_matrix.row(src);
            local_ind(block * m + j) = R_indices(src);
        }
    const double full_nugget = kernelNuggetCoefficient(R_matrix.rows());
    double diagonal_shift = std::max(0.0, jitter_sigma2);
    if (use_correction_) {
        const Eigen::Index full_rows = R_matrix.rows();
        const double trace =
            (1.0 + full_nugget) *
                observationKernelDiagonal(R_matrix.topLeftCorner(ntrain, dof))
                    .sum() +
            likelihoodDiagonal(R_matrix).sum() +
            static_cast<double>(full_rows) * std::max(0.0, jitter_sigma2);
        const double denominator =
            1.0 / correction_eps_ - static_cast<double>(full_rows) * full_rows;
        if (std::abs(denominator) > 1e-30)
            diagonal_shift += trace * trace / denominator;
    }
    // The subset owns its factor; its solves cannot replace the background
    // posterior's factor. Distributed backends share the process group and
    // partition both the factorization and triangular solves across it.
#ifdef GPR_LINALG_SCALAPACK
    auto& background_execution = backend().distributed();
    auto subset_backend = std::make_shared<linalg::BackendContext>(
        background_execution.communication());
    subset_backend->distributed().configure(background_execution.block_size(),
                                            background_execution.nprow());
    // The factor stores observation-major rows. Assemble its lower blocks
    // on their owners without a replicated subset covariance.
    EigenMatrix ordered_x(local_x.rows(), local_x.cols());
    Eigen::VectorXd ordered_ind(local_ind.size());
    for (Eigen::Index observation = 0; observation < m; ++observation)
        for (Eigen::Index channel = 0; channel < repeat; ++channel) {
            const Eigen::Index source = channel * m + observation;
            const Eigen::Index destination = observation * repeat + channel;
            ordered_x.row(destination) = local_x.row(source);
            ordered_ind(destination) = local_ind(source);
        }
    int descriptor[9];
    std::vector<double> distributed_kernel;
    assembleCrossCovarianceDistributed(
        ordered_x, ordered_x, ordered_ind, ordered_ind, distributed_kernel,
        descriptor, subset_backend.get(), /*lower_only=*/true);
    auto& execution = subset_backend->distributed();
    const Eigen::VectorXd noise = likelihoodDiagonal(ordered_x);
    for (int row = 0; row < ordered_x.rows(); ++row) {
        if (!execution.owns_global_entry(row, row)) continue;
        const int local_row = execution.local_index_for_global(
            row, execution.block_size(), execution.myrow(), execution.nprow());
        const int local_col = execution.local_index_for_global(
            row, execution.block_size(), execution.mycol(), execution.npcol());
        double& entry = distributed_kernel[static_cast<std::size_t>(local_row) +
                                           static_cast<std::size_t>(local_col) *
                                               descriptor[8]];
        entry += full_nugget * entry;
        entry += noise(row);
        entry += diagonal_shift;
    }
    int finite =
        std::all_of(distributed_kernel.begin(), distributed_kernel.end(),
                    [](double value) { return std::isfinite(value); });
    const auto communication = subset_backend->mpi();
    if (communication.is_distributed())
        MPI_Allreduce(MPI_IN_PLACE, &finite, 1, MPI_INT, MPI_MIN,
                      communication.comm);
    if (!finite) return false;
    EigenMatrix subset_factor;
    const bool factorized = subset_backend->cholesky_distributed(
        std::move(distributed_kernel), descriptor,
        static_cast<int>(ordered_x.rows()), subset_factor);
#else
    auto subset_backend = std::make_shared<linalg::BackendContext>();
    EigenMatrix local_kernel;
    evaluateTrainingCovarianceMatrix(local_x, local_ind, local_kernel,
                                     /*serial_per_rank=*/true);
    if (local_kernel.rows() != m * repeat ||
        local_kernel.cols() != m * repeat || !local_kernel.allFinite())
        return false;
    const double subset_nugget = kernelNuggetCoefficient(local_kernel.rows());
    if (full_nugget != subset_nugget) {
        // Remove statistical noise before recovering the signal diagonal.
        // A principal covariance block retains the full model's nugget.
        const Eigen::VectorXd signal_diagonal =
            (local_kernel.diagonal() - likelihoodDiagonal(local_x)) /
            (1.0 + subset_nugget);
        local_kernel.diagonal().noalias() +=
            (full_nugget - subset_nugget) * signal_diagonal;
    }
    local_kernel.diagonal().array() += diagonal_shift;
    EigenMatrix subset_factor;
    const bool factorized =
        subset_backend->cholesky(local_kernel, subset_factor);
#endif
    if (!factorized) {
        variance_subset_backend_.reset();
        variance_subset_factor_.resize(0, 0);
        variance_subset_ids_.clear();
        return false;
    }
    variance_subset_backend_ = std::move(subset_backend);
    variance_subset_factor_ = std::move(subset_factor);
    variance_subset_rows_ = local_x;
    variance_subset_indices_ = local_ind;
    variance_subset_ids_ = selected;
    variance_subset_epoch_ = factor_epoch_;
    ++variance_subset_factorizations_;
    if (report_level >= 2)
        log_man << "Posterior variance from " << m << " of " << ntrain
                << " configurations (" << m * repeat << " rows).\n";
    return true;
}

bool GaussianProcessRegression::varianceSubsetCrossCovariance(
    const EigenMatrix& rows, const Eigen::VectorXd& indices,
    EigenMatrix& solved)
{
    evaluateCovarianceMatrix(variance_subset_rows_, rows,
                             variance_subset_indices_, indices, solved,
                             /*serial_per_rank=*/true);
    if (solved.rows() != variance_subset_rows_.rows() ||
        solved.cols() != rows.rows())
        return false;
    if (!variance_subset_backend_) return false;
#ifdef GPR_LINALG_SCALAPACK
    const Eigen::Index channels = variance_subset_rows_.cols();
    const Eigen::Index observations = solved.rows() / channels;
    EigenMatrix ordered(solved.rows(), solved.cols());
    for (Eigen::Index observation = 0; observation < observations;
         ++observation)
        for (Eigen::Index channel = 0; channel < channels; ++channel)
            ordered.row(observation * channels + channel) =
                solved.row(channel * observations + observation);
    solved = std::move(ordered);
#endif
    return true;
}

bool GaussianProcessRegression::varianceSubsetSolve(
    const EigenMatrix& rows, const Eigen::VectorXd& indices,
    EigenMatrix& solved)
{
    if (!varianceSubsetCrossCovariance(rows, indices, solved)) return false;
    solved = variance_subset_backend_->forward_solve_mat(
        variance_subset_factor_, solved);
    return true;
}

bool GaussianProcessRegression::calculateObservationPosteriorCovarianceSubset(
    const EigenMatrix& positions, const EigenMatrix& query_rows,
    const Eigen::VectorXd& query_indices, const EigenMatrix& prior,
    EigenMatrix& K_post, const bool diagonal_only)
{
    if (!prepareVarianceSubset(positions)) return false;
    EigenMatrix cross;
    if (!linalg::stablePosteriorVarianceEnabled()) {
        if (!varianceSubsetSolve(query_rows, query_indices, cross))
            return false;
        if (diagonal_only)
            K_post = prior.col(0) - cross.colwise().squaredNorm().transpose();
        else
            K_post = prior - cross.transpose() * cross;
        if (!K_post.allFinite()) return false;
        ++variance_subset_queries_;
        return true;
    }
    if (!varianceSubsetCrossCovariance(query_rows, query_indices, cross))
        return false;
    if (diagonal_only) {
        K_post = variance_subset_backend_->bordered_cholesky_diagonal(
            variance_subset_factor_, cross, prior.col(0));
    } else {
        cross = variance_subset_backend_->forward_solve_mat(
            variance_subset_factor_, cross);
        K_post = prior - cross.transpose() * cross;
        K_post.diagonal() =
            linalg::borderedCholeskyDiagonalWith(prior.diagonal(), cross, [&] {
                return varianceSubsetSchurRelativeError(
                    *variance_subset_backend_, variance_subset_factor_,
                    variance_subset_rows_.rows());
            });
    }
    ++variance_subset_queries_;
    return true;
}

bool GaussianProcessRegression::
    calculateObservationPosteriorCovarianceHssvdLocal(
        const EigenMatrix& positions, const EigenMatrix& query_rows,
        const Eigen::VectorXd& query_indices, const EigenMatrix& prior,
        EigenMatrix& K_post)
{
    const Eigen::Index n_query = positions.rows();
    const Eigen::Index dimensions = positions.cols();
    if (!use_hssvd_backend_ || !hssvd_basis_valid_ || !hssvd_dual_kernel_ ||
        hssvd_local_posterior_active_set_size_ <= 0 || n_query <= 0 ||
        dimensions <= 0 || hssvd_train_qtil_.rows() <= 0 ||
        R_matrix.cols() != dimensions + 1) {
        return false;
    }

    const std::vector<int> selected = selectHssvdLocalActiveSetForPositions(
        positions, hssvd_local_posterior_active_set_size_);
    if (selected.empty()) return false;

    HssvdDualLocalModel local_model;
    if (!buildHssvdDualLocalModelFromSelection(selected, local_model) ||
        local_model.basis.rank() <= 0 ||
        local_model.basis.numObs() != local_model.train_x.rows()) {
        return false;
    }

    EigenMatrix cross_covariance;
    evaluateCovarianceMatrix(local_model.train_x, query_rows,
                             local_model.train_indices, query_indices,
                             cross_covariance,
                             /*serial_per_rank=*/true);
    if (cross_covariance.rows() != local_model.basis.numObs() ||
        cross_covariance.cols() != query_rows.rows() ||
        !subtractStableBasisProjectedCovariance(
            local_model.basis, cross_covariance, prior,
            totalPosteriorNoiseVariance(), K_post, positions.rows())) {
        return false;
    }
    // The same certified floor as the global posterior, on the local basis
    // whose cross covariance and Schur complement these are. The stable
    // posterior never floors: a diagonal that is not finite and nonnegative
    // is refused by the caller, and the floor would turn it into +inf or a
    // positive value before that check and count it in the process totals.
    if (!linalg::stablePosteriorVarianceEnabled()) {
        Eigen::VectorXd schur_diagonal = K_post.diagonal();
        local_model.basis.floorCertifiedSchurDiagonal(
            cross_covariance, prior.diagonal(), totalPosteriorNoiseVariance(),
            schur_diagonal);
        K_post.diagonal() = schur_diagonal;
    }

    hssvd_last_local_posterior_config_count_for_testing_ =
        local_model.config_count;
    hssvd_last_local_posterior_observation_count_for_testing_ =
        local_model.observation_count;
    hssvd_last_local_posterior_condition_for_testing_ =
        local_model.condition_number;
    return true;
}

bool GaussianProcessRegression::hssvdLocalPosteriorCovarianceForTesting(
    const EigenMatrix& positions, const EigenMatrix& prior, EigenMatrix& K_post)
{
    EigenMatrix query_rows;
    Eigen::VectorXd query_indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, query_rows, query_indices);
    return calculateObservationPosteriorCovarianceHssvdLocal(
        positions, query_rows, query_indices, prior, K_post);
}

void GaussianProcessRegression::calculatePotentialLocal(
    Observation& image1, const Eigen::VectorXd& alpha_local)
{
    // Local-only mean prediction: mu = KK^T * alpha_local.
    // Used inside the per-rank tile of the Laplace K-grid loop and
    // inside the per-particle SVGD predict loop, where each rank
    // holds a different theta_k -- so the cross-cov assembly must
    // run serial-per-rank to avoid the round-robin block distribution
    // and the trailing MPI_Allreduce that the default path fires.
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    Eigen::VectorXd uDdim, uDdim2;
    extractUniqueIndices(R_indices, uDdim);
    extractUniqueIndices(R_mod_ind, uDdim2);

    Eigen::VectorXd mu = Eigen::VectorXd::Zero(R_mod.rows());
    accumulateCrossCovarianceMatVecLocal(R_matrix, R_mod, R_indices, uDdim,
                                         R_mod_ind, uDdim2, *const_cov_fun,
                                         alpha_local, mu, /*do_reduce=*/false);
    {
        Eigen::VectorXd tmp = Eigen::VectorXd::Zero(R_mod.rows());
        accumulateCrossCovarianceMatVecLocal(
            R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
            *sexpat_cov_func, alpha_local, tmp, /*do_reduce=*/false);
        mu += tmp;
    }

    const Index_t n = image1.R.rows();
    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(mu.data(), n);
    image1.G.resize(n, D);
    image1.G =
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                       Eigen::ColMajor>>(mu.data() + n, n, D);
}

void GaussianProcessRegression::calculateVarianceLocal(
    Observation& image1, const EigenMatrix& L_local)
{
    // Local-only variance: V - sum((L_local \ KK)^2, 1)^T.
    // Both kernel assemblies run serial-per-rank since this helper is
    // called from per-particle / per-grid-point loops where each rank
    // holds a different theta and a collective would deadlock.
    const Index_t n = image1.R.rows();
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    EigenMatrix KK;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK,
                             /*serial_per_rank=*/true);
    Eigen::VectorXd V = observationKernelDiagonal(image1.R);
    priorFromKernelDiagonal(R_mod, V);
    L_local.triangularView<Eigen::Lower>().solveInPlace(KK);
    const Eigen::VectorXd VarEG_R =
        linalg::stablePosteriorVarianceEnabled()
            ? linalg::borderedCholeskyDiagonal(V, KK, L_local)
            : V - KK.colwise().squaredNorm().transpose();

    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

}  // namespace gpr
