// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Variance / variance-local / potential-local prediction. The MAP-path
// variance estimator and the rank-local prediction helpers used inside
// the Laplace K-grid loop and the SVGD per-particle predict loop.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/Distance.h"
#include "../AtomicInducingPosterior.h"
#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"
#include "Helpers.h"
#include "LaplacePosteriorTypes.h"
#include "NestedDelta.h"
#include "PairLocalKernel.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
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
#include <vector>

namespace gpr {
namespace {

void subtractCholeskyCrossCovariance(linalg::BackendContext& execution,
                                     const EigenMatrix& factor,
                                     const EigenMatrix& left,
                                     const EigenMatrix& right,
                                     EigenMatrix& covariance)
{
    // C(A,B) uses K(X,A)^T C(X,X)^-1 K(X,B). Solving the
    // smaller side twice avoids whitening every retained row.
    if (right.cols() < left.cols()) {
        EigenMatrix solved = execution.forward_solve_mat(factor, right);
        solved = execution.back_solve_mat(factor, solved);
        covariance.noalias() -= left.transpose() * solved;
    } else if (left.cols() < right.cols()) {
        EigenMatrix solved = execution.forward_solve_mat(factor, left);
        solved = execution.back_solve_mat(factor, solved);
        covariance.noalias() -= solved.transpose() * right;
    } else {
        EigenMatrix joined(left.rows(), left.cols() + right.cols());
        joined.leftCols(left.cols()) = left;
        joined.rightCols(right.cols()) = right;
        const EigenMatrix solved = execution.forward_solve_mat(factor, joined);
        covariance.noalias() -= solved.leftCols(left.cols()).transpose() *
                                solved.rightCols(right.cols());
    }
}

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
    const double likelihood_sigma2, EigenMatrix& K_post,
    bool contracted_mean = false, Eigen::Index left_queries = 1,
    Eigen::Index right_queries = 1)
{
    const Eigen::MatrixXd& psi = basis.leftSingularVectors();
    const Eigen::VectorXd& singular_values = basis.singularValues();
    if (psi.rows() != Kstar.rows() || psi.cols() != singular_values.size() ||
        Kright.rows() != Kstar.rows() || prior.rows() != Kstar.cols() ||
        prior.cols() != Kright.cols())
        return false;

    // Statistical covariance conditions on likelihood noise. Diagonal jitter
    // stabilizes posterior-mean solves but does not represent uncertainty in
    // the observed potential. The spectrum-derived condition floor remains
    // part of the covariance solve because it is determined by machine
    // precision rather than a configured observation-noise surrogate.
    const double sigma2_eff = basis.conditionFlooredNoise(likelihood_sigma2);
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
            basis, Kright.col(0), likelihood_sigma2);
        if (action.size() != Kstar.rows()) return false;
        K_post = prior;
        K_post.col(0).noalias() -= Kstar.transpose() * action;
        return K_post.allFinite();
    }
    // Range term Z^T D Z with Z = Psi^T k*, complement term w_c R^T R with
    // R = k* - Psi Z formed as residual VECTORS: the difference of squared
    // norms cancels catastrophically when k* lies in the retained range,
    // and w_c ~ 1/sigma2 would turn that rounding into negative variances.
    using WideMatrix =
        Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
    // Channel-major query columns share a reference column. Their
    // contrasts and spectral projections retain extended precision: both
    // small retained singular values and the complement weight amplify
    // errors rounded independently in nearby derivative columns.
    const auto project = [&](const EigenMatrix& cross, Eigen::Index queries) {
        WideMatrix contrasts = cross.cast<long double>();
        const bool centered = queries > 1 && cross.cols() % queries == 0;
        if (centered)
            for (Eigen::Index first = 0; first < cross.cols(); first += queries)
                contrasts.middleCols(first + 1, queries - 1).colwise() -=
                    contrasts.col(first);
        WideMatrix projected = psi.transpose().cast<long double>() * contrasts;
        WideMatrix residual = contrasts - psi.cast<long double>() * projected;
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
    WideMatrix right_Z, right_R;
    const bool same_operand = &Kstar == &Kright;
    if (!same_operand) {
        auto projected = project(Kright, right_queries);
        right_Z = std::move(projected.first);
        right_R = std::move(projected.second);
    }
    const WideMatrix& Z_other = same_operand ? Z : right_Z;
    const WideMatrix& R_other = same_operand ? R : right_R;
    // Nearby derivative queries have nearly equal covariance entries. Keep
    // the Gram contractions and prior subtraction in extended precision so
    // a subsequent finite-difference functional retains their small contrast.
    WideMatrix posterior = prior.cast<long double>();
    posterior.noalias() -=
        Z.transpose() *
        inv_projected.cast<long double>().matrix().asDiagonal() * Z_other;
    const double w_c = basis.covarianceComplementWeight(sigma2_eff);
    if (w_c > 0.0)
        posterior.noalias() -=
            static_cast<long double>(w_c) * (R.transpose() * R_other);
    K_post = posterior.cast<double>();
    return K_post.allFinite();
}

bool subtractStableBasisProjectedCovariance(const StableBasisND& basis,
                                            const EigenMatrix& Kstar,
                                            const EigenMatrix& K_qq,
                                            const double likelihood_sigma2,
                                            EigenMatrix& K_post,
                                            Eigen::Index query_count)
{
    if (!subtractStableBasisProjectedCrossCovariance(
            basis, Kstar, Kstar, K_qq, likelihood_sigma2, K_post, false,
            query_count, query_count))
        return false;
    K_post = 0.5 * (K_post + K_post.transpose()).eval();
    for (Eigen::Index i = 0; i < K_post.rows(); ++i) {
        const double roundoff = std::numeric_limits<double>::epsilon() *
                                std::max(1.0, std::abs(K_qq(i, i)));
        if (K_post(i, i) < 0.0 && std::abs(K_post(i, i)) <= roundoff)
            K_post(i, i) = 0.0;
    }
    return true;
}

bool subtractStableBasisProjectedDiagonal(const StableBasisND& basis,
                                          const EigenMatrix& cross,
                                          const Eigen::VectorXd& prior,
                                          double noise, EigenMatrix& posterior)
{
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
            hssvd_basis_, rhs, lik_gaussian ? lik_gaussian->getSigma2() : 0.0);
    if (!hasTrainingCholeskyFactor(R_matrix.rows())) return {};
    return unpermuteTrainingVector(backend().back_solve(
        L, backend().forward_solve(L, permuteTrainingVector(rhs))));
}

void GaussianProcessRegression::calculateMapVarianceInTrainingUnits(
    Observation& image)
{
    const bool physical_units = canUseHssvdVariance();
    calculateVariance(image);
    // Stable-basis variance includes the output transform. The mixture
    // dispatcher applies that transform to its final moments exactly once.
    if (physical_units && y_scale_ != 1.0) {
        const double scale2 = y_scale_ * y_scale_;
        image.E /= scale2;
        image.G /= scale2;
    }
}

void GaussianProcessRegression::calculateVariance(Observation& image1)
{
    ScopedVarianceTimer variance_timer;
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

    std::vector<char> nested_hits;
    Observation nested_recalled;
    if (nestedRecallPredictions(image1, nested_hits, nested_recalled, true)) {
        const int nested_hit_count = static_cast<int>(
            std::count(nested_hits.begin(), nested_hits.end(),
                       static_cast<char>(1)));
        if (nested_hit_count == static_cast<int>(n)) {
            image1.E = nested_recalled.E;
            image1.G = nested_recalled.G;
            return;
        }
    }

#ifndef GPR_LINALG_SCALAPACK
    // KK =
    // gp_cov(gp,R_all2,[repmat(R,D+1,1),reshape(repmat(0:D,n,1),[],1)]);
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
    KK = permuteTrainingRows(KK);
#endif

    V = observationKernelDiagonal(image1.R);
    priorFromKernelDiagonal(R_mod, V);

    const bool has_training_factor = R_matrix.rows() > 0 &&
                                     R_indices.size() > 0 &&
                                     hasTrainingCholeskyFactor(R_matrix.rows());
    if (!has_training_factor) {
        VarEG_R = V;
    } else if (use_precision_) {
#ifdef GPR_LINALG_SCALAPACK
        evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind, KK);
        KK = permuteTrainingRows(KK);
#endif
        const EigenMatrix precision = backend().cholesky_inverse(L);
        const EigenMatrix applied = precision * KK;
        VarEG_R = V - KK.cwiseProduct(applied).colwise().sum().transpose();
    } else {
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
        assembleCrossCovarianceDistributed(R_train, R_mod_perm, R_train_ind,
                                           R_mod_ind_perm, KK_dist, desc_kk);
        Eigen::VectorXd VarEG_perm =
            V_perm -
            backend().forward_solve_mat_colwise_squared_norm_distributed(
                L, std::move(KK_dist), desc_kk,
                static_cast<int>(R_train.rows()),
                static_cast<int>(R_mod_perm.rows()));

        VarEG_R.resize(VarEG_perm.size());
        for (Index_t r = 0; r < mod_rows; ++r)
            VarEG_R(q_perm[r]) = VarEG_perm(r);
#else
        if (nested_banded_active_ && nested_band_channels_ > 0 &&
            nested_band_kd_ >= 0 && C.rows() == KK.rows()) {
            VarEG_R.resize(KK.cols());
            for (Eigen::Index column = 0; column < KK.cols(); ++column) {
                const auto solved = nested::solveBandedCorrected(
                    C, KK.col(column), nested_band_channels_, nested_band_kd_,
                    1e-12);
                const double explained =
                    solved.converged ? KK.col(column).dot(solved.x) : 0.0;
                VarEG_R(column) = V(column) - explained;
            }
        } else {
            VarEG_R =
                V - backend().forward_solve_mat_colwise_squared_norm(L, KK);
        }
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
    nestedStorePredictions(image1, true);
}

Eigen::VectorXd GaussianProcessRegression::observationKernelDiagonal(
    const EigenMatrix& positions) const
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
            const double constant =
                const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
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
        evaluateCovarianceMatrix(query_rows, query_rows, indices, indices, self,
                                 /*serial_per_rank=*/true);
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
        throw std::invalid_argument("Finite Gaussian observation sites required");
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality{}.assembleMatrixOfRepetitiveCoordinates(
        positions, rows, indices);
    Eigen::VectorXd noise = likelihoodDiagonal(rows);
    noise.array() += jitter_sigma2;
    noise *= outputVarianceScaleSquared();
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
    ScopedVarianceTimer variance_timer;
    energy_variance.resize(0);
    const Index_t n = query.R.rows();
    const Index_t D = query.R.cols();
    if (n <= 0 || D <= 0) return false;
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
    if (active_posterior_ ||
        (sexpat_cov_func && sexpat_cov_func->usesManifoldChart()) ||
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
        const double likelihood_sigma2 =
            lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
        Eigen::VectorXd projected =
            hssvd_basis_.noisyRangeSelfQuadratic(Kstar, likelihood_sigma2);
        if (projected.size() != n || !projected.allFinite()) return false;
        Eigen::VectorXd var_e = prior_diag - projected;
        for (Eigen::Index i = 0; i < var_e.size(); ++i) {
            const double prior = prior_diag(i);
            const double roundoff = std::numeric_limits<double>::epsilon() *
                                    std::max(1.0, std::abs(prior));
            if (!std::isfinite(var_e(i))) {
                var_e(i) = std::numeric_limits<double>::infinity();
            } else if (var_e(i) < 0.0) {
                var_e(i) = (std::abs(var_e(i)) <= roundoff)
                               ? 0.0
                               : std::numeric_limits<double>::infinity();
            }
        }
        if (!var_e.allFinite()) return false;
        Eigen::VectorXd var_full = Eigen::VectorXd::Zero(n * (D + 1));
        var_full.head(n) = var_e;
        applyHssvdTrainingRowLatentVariance(query.R, var_full,
                                            likelihood_sigma2);
        var_e = var_full.head(n);
        const double s2 = y_scale_ * y_scale_;
        var_e *= s2 * hssvd_variance_calibration_factor_;
        energy_variance = var_e.transpose();
        return energy_variance.size() == n;
    }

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
    if (training_cholesky_is_distributed_) {
        const EigenMatrix R_train =
            hasTrainingPermutation() ? permuteTrainingRows(R_matrix) : R_matrix;
        const Eigen::VectorXd R_train_ind =
            hasTrainingPermutation() ? permuteTrainingVector(R_indices)
                                     : R_indices;
        int desc_kk[9];
        std::vector<double> KK_dist;
        assembleCrossCovarianceDistributed(R_train, R_e, R_train_ind, R_e_ind,
                                           KK_dist, desc_kk);
        const Eigen::VectorXd projected =
            backend().forward_solve_mat_colwise_squared_norm_distributed(
                L, std::move(KK_dist), desc_kk,
                static_cast<int>(R_train.rows()), static_cast<int>(n));
        if (projected.size() != n) return false;
        EigenMatrix prior_matrix;
        evaluateTrainingCovarianceMatrix(R_e, R_e_ind, prior_matrix,
                                         /*serial_per_rank=*/true);
        if (prior_matrix.rows() != n || prior_matrix.cols() != n) return false;
        Eigen::VectorXd prior_diag = prior_matrix.diagonal();
        priorFromTrainingDiagonal(R_e, prior_diag);
        const Eigen::VectorXd var_e = prior_diag - projected;
        if (var_e.size() != n || !var_e.allFinite()) return false;
        energy_variance =
            (y_scale_ * y_scale_ * hssvd_variance_calibration_factor_) *
            var_e.transpose();
        return true;
    }
#endif

    EigenMatrix cov_matrix;
    evaluateTrainingCovarianceMatrix(R_e, R_e_ind, cov_matrix,
                                     /*serial_per_rank=*/true);
    if (cov_matrix.rows() != n || cov_matrix.cols() != n) return false;
    EigenMatrix KK;
    evaluateCovarianceMatrix(R_matrix, R_e, R_indices, R_e_ind, KK,
                             /*serial_per_rank=*/true);
    KK = permuteTrainingRows(KK);
    if (KK.rows() != R_matrix.rows() || KK.cols() != n) return false;
    Eigen::VectorXd prior_diag = cov_matrix.diagonal();
    priorFromTrainingDiagonal(R_e, prior_diag);
    const Eigen::VectorXd var_e =
        prior_diag - backend().forward_solve_mat_colwise_squared_norm(L, KK);
    if (var_e.size() != n || !var_e.allFinite()) return false;
    energy_variance =
        (y_scale_ * y_scale_ * hssvd_variance_calibration_factor_) *
        var_e.transpose();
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
        const double noise = lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
        if (subtractStableBasisProjectedCrossCovariance(
                hssvd_basis_, left_cross, right_cross, prior, noise, covariance,
                contract, left.rows(), right.rows())) {
            if (!contract)
                applyHssvdTrainingRowLatentCrossCovariance(left, right,
                                                           covariance, noise);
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
        subtractCholeskyCrossCovariance(*variance_subset_backend_,
                                        variance_subset_factor_, left_cross,
                                        right_cross, covariance);
    } else if (hasTrainingCholeskyFactor(R_matrix.rows())) {
        EigenMatrix left_cross, right_cross;
        training_cross(left, left_rows, left_indices, left_cross, false);
        training_cross(right, right_rows, right_indices, right_cross, false);
        if (contract) {
            const Eigen::VectorXd rhs =
                permuteTrainingVector(right_cross * *mean_weights);
            const Eigen::VectorXd action =
                backend().back_solve(L, backend().forward_solve(L, rhs));
            covariance.col(0).noalias() -=
                permuteTrainingRows(left_cross).transpose() * action;
            covariance *= outputVarianceScaleSquared();
            return;
        }
        left_cross = permuteTrainingRows(left_cross);
        right_cross = permuteTrainingRows(right_cross);
        subtractCholeskyCrossCovariance(backend(), L, left_cross, right_cross,
                                        covariance);
    }
    covariance *= outputVarianceScaleSquared();
    if (mean_weights && !contract)
        covariance = (covariance * *mean_weights).eval();
}

void GaussianProcessRegression::
    calculateBackgroundObservationMarginalAndCrossCovariance(
        const EigenMatrix& left, const EigenMatrix& right,
        EigenMatrix& diagonal, EigenMatrix& cross)
{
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
    diagonal = prior - whitened.colwise().squaredNorm().transpose();
    evaluateCovarianceMatrix(left_rows, right_rows, left_indices, right_indices,
                             cross, /*serial_per_rank=*/true);
    const EigenMatrix action = variance_subset_backend_->back_solve_mat(
        variance_subset_factor_, whitened);
    cross.noalias() -= action.transpose() * right_cross;
    variance_subset_queries_ += 2;

    for (Eigen::Index row = 0; row < diagonal.rows(); ++row) {
        const double roundoff = std::numeric_limits<double>::epsilon() *
                                std::max(1.0, std::abs(prior(row)));
        if (diagonal(row, 0) < 0.0 && std::abs(diagonal(row, 0)) <= roundoff)
            diagonal(row, 0) = 0.0;
    }
    diagonal *= outputVarianceScaleSquared();
    cross *= outputVarianceScaleSquared();
}

void GaussianProcessRegression::calculateObservationPosteriorCovariance(
    const EigenMatrix& positions, EigenMatrix& K_post,
    const bool allow_hssvd_local)
{
    if (atomic_environment_model_) {
        calculateAtomicEnvironmentCovariance(positions, K_post);
        return;
    }
    if (active_posterior_) {
        calculateActivePosteriorCovariance(positions, K_post);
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
    if (atomic_environment_model_)
        return calculateAtomicEnvironmentFunctionalVariance(positions, weights);
    if (active_posterior_)
        return calculateActivePosteriorFunctionalVariance(positions, weights);
    EigenMatrix integrated;
    if (calculateLaplaceObservationCovariance(positions, integrated, &weights))
        return integrated(0, 0);
    return calculateBackgroundObservationFunctionalVariance(positions, weights);
}

double
GaussianProcessRegression::calculateBackgroundObservationFunctionalVariance(
    const EigenMatrix& positions, const Eigen::VectorXd& weights)
{
    ensurePosteriorFactorForPrediction();
    const bool spectral = canUseHssvdVariance();
    if (spectral &&
        (hssvdTrainingChannelsForQueries(positions).array() >= 0).any()) {
        // Coincident channels use the statistical-noise identity, whose
        // entrywise corrections must precede the functional contraction.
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
    const long double prior_variance = weights.cast<long double>().dot(
        prior.cast<long double>() * weights.cast<long double>());
    long double projected_variance = 0.0L;
    if (!spectral && hasTrainingCholeskyFactor(R_matrix.rows()) &&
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
        const Eigen::VectorXd solved = variance_subset_backend_->forward_solve(
            variance_subset_factor_, rhs);
        projected_variance = solved.cast<long double>().squaredNorm();
        ++variance_subset_queries_;
    } else if (spectral || hasTrainingCholeskyFactor(R_matrix.rows())) {
        if (!spectral ||
            !assembleHssvdDualFullCrossCovariance(positions, cross, nullptr))
            evaluateCovarianceMatrix(R_matrix, rows, R_indices, indices, cross,
                                     /*serial_per_rank=*/true);
        if (spectral) {
            const double noise = hssvd_basis_.conditionFlooredNoise(
                lik_gaussian ? lik_gaussian->getSigma2() : 0.0);
            const auto& psi = hssvd_basis_.leftSingularVectors();
            const auto& singular = hssvd_basis_.singularValues();
            if (psi.rows() != cross.rows() || psi.cols() != singular.size() ||
                !(noise > 0.0) || !std::isfinite(noise))
                return std::numeric_limits<double>::quiet_NaN();
            using WideVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
            const WideVector weighted =
                cross.cast<long double>() * weights.cast<long double>();
            const WideVector projection =
                psi.transpose().cast<long double>() * weighted;
            const WideVector residual =
                weighted - psi.cast<long double>() * projection;
            const Eigen::ArrayXd inverse =
                (singular.array().square() + noise).inverse();
            projected_variance =
                (projection.array().square() * inverse.cast<long double>())
                    .sum() +
                static_cast<long double>(
                    hssvd_basis_.covarianceComplementWeight(noise)) *
                    residual.squaredNorm();
            if (!std::isfinite(projected_variance))
                return std::numeric_limits<double>::quiet_NaN();
        } else {
            const Eigen::VectorXd rhs =
                (cross.cast<long double>() * weights.cast<long double>())
                    .cast<double>();
            const Eigen::VectorXd solved =
                backend().forward_solve(L, permuteTrainingVector(rhs));
            projected_variance = solved.cast<long double>().squaredNorm();
        }
    }
    return static_cast<double>((prior_variance - projected_variance) *
                               outputVarianceScaleSquared());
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
    if (canUseHssvdVariance()) {
        const bool used_local =
            allow_hssvd_local && !diagonal_only &&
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
            const double likelihood_sigma2 =
                lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
            if (cross_covariance.rows() != hssvd_basis_.numObs() ||
                cross_covariance.cols() != query_rows.rows() ||
                !(diagonal_only ? subtractStableBasisProjectedDiagonal(
                                      hssvd_basis_, cross_covariance,
                                      prior.col(0), likelihood_sigma2, K_post)
                                : subtractStableBasisProjectedCovariance(
                                      hssvd_basis_, cross_covariance, prior,
                                      likelihood_sigma2, K_post, n_query))) {
                K_post = prior;
            } else {
                used_global_hssvd = true;
            }
        }
    } else if (!hasTrainingCholeskyFactor(R_matrix.rows())) {
        K_post = prior;
    } else if (calculateObservationPosteriorCovarianceSubset(
                   positions, query_rows, query_indices, prior, K_post,
                   diagonal_only)) {
        // Conditioned on the nearest configurations only.
    } else {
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
        EigenMatrix cross_covariance;
        evaluateCovarianceMatrix(R_matrix, query_rows, R_indices, query_indices,
                                 cross_covariance);
        cross_covariance = permuteTrainingRows(cross_covariance);
        const EigenMatrix solved =
            backend().forward_solve_mat(L, cross_covariance);
        if (diagonal_only)
            K_post = prior.col(0) - solved.colwise().squaredNorm().transpose();
        else
            K_post = prior - solved.transpose() * solved;
#endif
    }

    if (used_global_hssvd) {
        const double likelihood_sigma2 =
            lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
        if (diagonal_only) {
            Eigen::VectorXd diagonal = K_post.col(0);
            applyHssvdTrainingRowLatentVariance(positions, diagonal,
                                                likelihood_sigma2);
            K_post = diagonal;
        } else {
            applyHssvdTrainingRowLatentCovariance(positions, K_post,
                                                  likelihood_sigma2);
        }
    }
    if (!diagonal_only) K_post = 0.5 * (K_post + K_post.transpose()).eval();
    for (Eigen::Index i = 0; i < K_post.rows(); ++i) {
        const Eigen::Index column = diagonal_only ? 0 : i;
        const double scale = std::max(1.0, std::abs(prior(i, column)));
        const double roundoff = std::numeric_limits<double>::epsilon() * scale;
        if (K_post(i, column) < 0.0 &&
            std::abs(K_post(i, column)) <= roundoff) {
            K_post(i, column) = 0.0;
        }
    }
    K_post *= outputVarianceScaleSquared();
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
    if (!varianceSubsetSolve(query_rows, query_indices, cross)) return false;
    if (diagonal_only)
        K_post = prior.col(0) - cross.colwise().squaredNorm().transpose();
    else
        K_post = prior - cross.transpose() * cross;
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
    const double likelihood_sigma2 =
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
    if (cross_covariance.rows() != local_model.basis.numObs() ||
        cross_covariance.cols() != query_rows.rows() ||
        !subtractStableBasisProjectedCovariance(
            local_model.basis, cross_covariance, prior, likelihood_sigma2,
            K_post, positions.rows())) {
        return false;
    }

    hssvd_last_local_posterior_config_count_for_testing_ =
        local_model.config_count;
    hssvd_last_local_posterior_observation_count_for_testing_ =
        local_model.observation_count;
    hssvd_last_local_posterior_condition_for_testing_ =
        local_model.condition_number;
    return true;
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
    const Eigen::VectorXd VarEG_R = V - KK.colwise().squaredNorm().transpose();

    const Index_t D = image1.R.cols();
    image1.E.resize(1, n);
    image1.E = Eigen::Map<const Eigen::RowVectorXd>(VarEG_R.data(), n);
    image1.G.resize(n, D);
    image1.G = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic,
                                              Eigen::Dynamic, Eigen::ColMajor>>(
        VarEG_R.data() + n, n, D);
}

}  // namespace gpr
