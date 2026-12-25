// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Exact NLML Hessian and directional-curvature evaluations.
// evaluateDirectionalCurvature is the scalar p^T H p oracle.
// evaluateNlmlHessianVector is the matrix-free product H v.
// assembleExactHessian builds the full p x p Hessian.
// assembleExactHessianLocalDense is the rank-local helper.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../linalg/KernelInverse.h"
#include "../../linalg/MpiContext.h"
#include "../../linalg/ProbeExecutor.h"
#include "../../linalg/TeamFactor.h"
#include "../GaussianProcessRegression.h"
#include "../PhaseTimers.h"
#include "Helpers.h"
#include "NlmlHessianVector.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#endif

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace gpr {

using detail::localTraceProduct;
using detail::priorParametersVector;
using detail::symmetrizeObservedInformation;

namespace {

/// Non-owning KernelInverse adapter over the cached training Cholesky factor
/// and its linalg backend so directional-curvature algebra routes through the
/// KernelInverse operator contract without refactorising C.
class TrainingFactorKernelInverse final : public linalg::KernelInverse {
public:
    TrainingFactorKernelInverse(linalg::linop::DenseCholeskySolver solver,
                                linalg::BackendContext& backend_ctx,
                                const EigenMatrix& factor) noexcept
        : solver_(std::move(solver)), backend_(backend_ctx), factor_(factor)
    {
    }

    [[nodiscard]] Kind kind() const noexcept override
    {
#ifdef GPR_LINALG_SCALAPACK
        return Kind::Distributed;
#else
        return Kind::RankLocal;
#endif
    }

    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::VectorXd& rhs) const override
    {
        return solver_.solve(rhs);
    }

    [[nodiscard]] EigenMatrix solve_mat(const EigenMatrix& rhs) const override
    {
        return solver_.solveColumns(rhs);
    }

    [[nodiscard]] double log_det() const override
    {
        return solver_.logDeterminant();
    }

    [[nodiscard]] double trace_inv_times(const EigenMatrix& A) const override
    {
        // Distributed builds use tile-ordered factor trace so the sum is
        // invariant across rank counts without caching C^{-1}.
#ifdef GPR_LINALG_SCALAPACK
        return backend_.trace_inverse_times_symmetric(factor_, A);
#else
        (void)factor_;
        return backend_.trace_product(solver_.inverse(), A);
#endif
    }

private:
    linalg::linop::DenseCholeskySolver solver_;
    linalg::BackendContext& backend_;
    const EigenMatrix& factor_;
};

/// Williams-Rasmussen 5.9 data curvature term:
///   0.5 * (-tr(K^{-1} D K^{-1} D) + tr(K^{-1} E)
///          + 2 alpha^T D K^{-1} D alpha - alpha^T E alpha).
[[nodiscard]] double directionalCurvatureFromKernelInverse(
    const linalg::KernelInverse& kernel_inverse,
    linalg::BackendContext& backend_ctx, const Eigen::VectorXd& alpha,
    const EigenMatrix& first, const EigenMatrix& second)
{
    const EigenMatrix sym_first = 0.5 * (first + first.transpose());
    const EigenMatrix sym_second = 0.5 * (second + second.transpose());
    const EigenMatrix solve_first = kernel_inverse.solve_mat(sym_first);
    const double trace_adad =
        backend_ctx.trace_product(solve_first, solve_first.transpose());
    const Eigen::VectorXd v = sym_first * alpha;
    const Eigen::VectorXd z = kernel_inverse.solve(v);
    const double trace_ae = kernel_inverse.trace_inv_times(sym_second);
    const double quad = v.dot(z);
    const double alpha_e_alpha = alpha.dot(sym_second * alpha);
    return 0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha);
}

/// First and second directional derivative of the charted covariance along
/// `direction`. `terms` holds one dK/dtheta per covariance parameter, and
/// `second` arrives holding the covariance-function part of
/// sum_ij v_i v_j d^2K/(dtheta_i dtheta_j). A direction longer than the
/// covariance parameters ends in the learned log noise variance, which adds
/// noise * v to the first derivative and noise * v^2 to the second along the
/// diagonal.
bool composeChartDirection(const std::vector<EigenMatrix>& terms,
                           Eigen::Index n_covariance, double noise,
                           bool learn_noise, const Eigen::VectorXd& direction,
                           EigenMatrix& first, EigenMatrix& second)
{
    if (terms.empty() ||
        direction.size() > n_covariance + (learn_noise ? 1 : 0) ||
        static_cast<Eigen::Index>(terms.size()) != n_covariance) {
        return false;
    }
    const Eigen::Index n = terms.front().rows();
    if (second.rows() != n || second.cols() != n) return false;
    first = EigenMatrix::Zero(n, n);
    const Eigen::Index n_terms = std::min(direction.size(), n_covariance);
    for (Eigen::Index i = 0; i < n_terms; ++i) {
        const EigenMatrix& term = terms[static_cast<std::size_t>(i)];
        if (term.rows() != n || term.cols() != n) return false;
        first.noalias() += direction(i) * term;
    }
    if (learn_noise && direction.size() > n_covariance && noise > 0.0) {
        const double noise_direction = direction(n_covariance);
        first.diagonal().array() += noise * noise_direction;
        second.diagonal().array() += noise * noise_direction * noise_direction;
    }
    return first.allFinite() && second.allFinite();
}

}  // namespace

std::pair<double, double> GaussianProcessRegression::rigidNoiseDerivatives(
    const Eigen::VectorXd& direction) const
{
    const double noise = likelihoodNoiseVariance();
    if (direction.size() <= covarianceParameterCount() || !(noise > 0.0))
        return {0.0, 0.0};
    const double noise_direction = direction(direction.size() - 1);
    return {noise * noise_direction, noise * noise_direction * noise_direction};
}

bool GaussianProcessRegression::evaluateDirectionalCurvature(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, const Eigen::VectorXd& direction,
    double& curvature, const TrainingKernelGeometry* training_geom)
{
    const auto curvature_start = std::chrono::steady_clock::now();
    const double solve0 = linalg::teamSolveWallSeconds();
    const double factor0 = linalg::teamFactorWallSeconds();
    const double eigen0 = PhaseTimers::eigensolve_seconds;
    const double kernel0 = PhaseTimers::assembly_seconds;
    struct ExclusiveCurvature {
        std::chrono::steady_clock::time_point start;
        double solve0, factor0, eigen0, kernel0;
        ~ExclusiveCurvature()
        {
            const double wall = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
            const double nested = (linalg::teamSolveWallSeconds() - solve0) +
                                  (linalg::teamFactorWallSeconds() - factor0) +
                                  (PhaseTimers::eigensolve_seconds - eigen0) +
                                  (PhaseTimers::assembly_seconds - kernel0);
            PhaseTimers::curvature_seconds += std::max(0.0, wall - nested);
        }
    } exclusive{curvature_start, solve0, factor0, eigen0, kernel0};
    curvature = std::numeric_limits<double>::quiet_NaN();

    // Rasmussen-Williams 5.9 is the Gaussian NLML Hessian. Student-t, LOO and
    // LOCAL_LOO energy/gradient already switch; SCG uses the Moller FD probe
    // when this returns false.
    if (!hyperparameterEnergyIsGaussian() ||
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO ||
        hyperparameter_objective_mode_ ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
        return false;
    }

    if (!is_decomposed_succesfully || direction.size() == 0 ||
        !direction.allFinite())
        return false;
    if (sexpat_cov_func == nullptr) return false;
    // The analytic oracle is valid for single-pair-type systems:
    // the closed-form derivation
    // (Williams-Rasmussen 5.9: -(1/2) tr(ADAD) + (1/2) tr(AE)
    //  + alpha^T DAD alpha - (1/2) alpha^T E alpha) is well-defined for
    // any n_ls >= 0; assembleDirectionalCovarianceDerivatives + the
    // SexpatCF kernels handle n_ls=1 correctly.

    // alpha = back_solve(L, b) = K_perm^{-1} (P y) lives in the same permuted
    // frame as L. The directional derivatives below are assembled in the
    // original (un-permuted) atom order, so we permute them to match L before
    // doing the trace algebra. All traces here are basis-invariant under the
    // symmetric similarity P (·) P^T, so the final scalar curvature is
    // unaffected by which frame we operate in - what matters is that alpha,
    // first, second, and L all agree.
    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    // A charted (composite) Sexpat has no pair-distance geometry; its
    // curvature comes from the composite tensors instead:
    //   d^2 L[p,p] = 1/2 tr(C^-1 C_pp) - 1/2 tr(C^-1 C_p C^-1 C_p)
    //                - 1/2 a^T C_pp a + a^T C_p C^-1 C_p a,   a = C^-1 y,
    // with C_p = sum_i p_i dC/dtheta_i over every covariance direction, plus
    // noise * p_noise on the diagonal for a learned noise direction, and C_pp
    // from the second-order tensors
    // (scripts/derive_chart_second_derivatives.py).
    if (sexpat_cov_func && sexpat_cov_func->usesManifoldChart()) {
        std::vector<EigenMatrix> dC;
        EigenMatrix Cpp;
        EigenMatrix Cp;
        if (!assembleCompositeJointCovarianceDerivatives(
                x, x_ind, *sexpat_cov_func, dC) ||
            !assembleCompositeJointCovarianceSecondDerivative(
                x, x_ind, *sexpat_cov_func, direction, Cpp) ||
            !composeChartDirection(
                dC, covarianceParameterCount(), likelihoodNoiseVariance(),
                lik_gaussian != nullptr && lik_gaussian->getOptimizeSigma2(),
                direction, Cp, Cpp)) {
            return false;
        }
        EigenMatrix C;
        evaluateTrainingCovarianceMatrix(x, x_ind, C, /*serial_per_rank=*/true,
                                         /*include_constant=*/false);
        if (jitter_sigma2 > 0.0) C.diagonal().array() += jitter_sigma2;
        const Eigen::Index n = C.rows();
        if (n == 0 || y.size() != n || dC[0].rows() != n || Cpp.rows() != n)
            return false;
        Eigen::LLT<EigenMatrix> llt(C);
        if (llt.info() != Eigen::Success) return false;
        EigenMatrix factor = llt.matrixL();
        if (!linalg::rank_one_update_lower(
                factor,
                detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind)))
            return false;
        const auto solve = [&](const EigenMatrix& rhs) -> EigenMatrix {
            const EigenMatrix forward =
                factor.triangularView<Eigen::Lower>().solve(rhs);
            return factor.transpose().triangularView<Eigen::Upper>().solve(
                forward);
        };
        const Eigen::VectorXd alpha = solve(y);
        const EigenMatrix CinvCp = solve(Cp);
        const EigenMatrix CinvCpp = solve(Cpp);
        const Eigen::VectorXd Cp_alpha = Cp * alpha;
        const Eigen::VectorXd solved_Cp_alpha = solve(Cp_alpha);
        curvature =
            0.5 * CinvCpp.trace() -
            0.5 * (CinvCp.cwiseProduct(CinvCp.transpose())).sum() -
            0.5 * alpha.dot(Cpp * alpha) + Cp_alpha.dot(solved_Cp_alpha) -
            sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);
        return std::isfinite(curvature);
    }
    EigenMatrix first, second;
    bool derivatives_ready = false;
    // Prefer the precomputed-geometry derivative assembly even when the caller
    // did not pass a geometry: build one locally. The geometry and live-rebuild
    // paths round the shared kernel differently, and the Q-form curvature
    // amplifies that by 1/sigma^2; routing both through the geometry assembly
    // makes the curvature path-invariant (geometry-passed vs not) to rounding.
    // Pair tiles reuse the fit's geometry cache. That cache is coordinates,
    // channels and the kernel geometry; theta, the probe direction and the
    // Cholesky factor are not stored in it.
    TrainingKernelGeometry local_geom;
    if (training_geom == nullptr) {
        if (use_pair_local_directional_tiles_ && use_pair_local_tiles_)
            training_geom = fitGeometryFor(x, x_ind);
        else if (prepareTrainingKernelGeometry(x, x_ind, local_geom))
            training_geom = &local_geom;
    }
    if (training_geom != nullptr) {
        derivatives_ready =
            assembleDirectionalCovarianceDerivativesFromGeometry(
                *training_geom, x, x_ind, uDdim, direction, first, second,
                /*serial_per_rank=*/false);
    }
    if (!derivatives_ready) {
        assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                 first, second,
                                                 /*serial_per_rank=*/false);
    }

    if (first.size() == 0 || second.size() == 0) return false;

    // Energy/gradient on the HS-SVD contractions path cache a Cholesky
    // factor of the same C (hssvd_objective_trace_via_cholesky_). The
    // Q-form Woodbury contraction of that cache is a different K^{-1}
    // and diverges by O(cond * eps) from the Cholesky reduction SCG
    // just used for E/g. assembleExactHessian and the gradient walk
    // already refuse that mix; the directional oracle must too.
    const bool use_hssvd_curvature =
        use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
        hssvdObjectiveStampMatches() && !hssvd_objective_trace_via_cholesky_ &&
        hssvd_objective_alpha_.size() == y.size() &&
        hssvd_objective_trace_basis_.rows() == y.size() &&
        hssvd_objective_trace_weighted_basis_.rows() == y.size() &&
        hssvd_objective_trace_basis_.cols() ==
            hssvd_objective_trace_weighted_basis_.cols();

    if (use_hssvd_curvature) {
        const EigenMatrix& Q = hssvd_objective_trace_basis_;
        const EigenMatrix& Qshrink = hssvd_objective_trace_weighted_basis_;
        const Eigen::VectorXd& alpha = hssvd_objective_alpha_;
        const double inv_noise = hssvd_objective_trace_inv_noise_;

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);
        EigenMatrix solve_first;
        Eigen::VectorXd z;
        double trace_ae = 0.0;
        if (hssvd_objective_trace_direct_inverse_) {
            solve_first = Qshrink * (Q.transpose() * first);
            const Eigen::VectorXd v_direct = first * alpha;
            z = Qshrink * (Q.transpose() * v_direct);
            trace_ae = (Q.array() * (second * Qshrink).array()).sum();
        } else if (inv_noise > 0.0) {
            solve_first =
                inv_noise * (first - Qshrink * (Q.transpose() * first));
            const double projected_trace =
                (Q.array() * (second * Qshrink).array()).sum();
            trace_ae = inv_noise * (second.trace() - projected_trace);
        } else {
            return false;
        }
        const double trace_adad =
            backend().trace_product(solve_first, solve_first.transpose());
        const Eigen::VectorXd v = first * alpha;
        if (!hssvd_objective_trace_direct_inverse_) {
            z = inv_noise * (v - Qshrink * (Q.transpose() * v));
        }
        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);

        curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            prior_curvature;
        return std::isfinite(curvature);
    }

    if (hasTrainingPermutation()) {
        first = gpr::permuteSymmetricMatrix(first, training_permutation_);
        second = gpr::permuteSymmetricMatrix(second, training_permutation_);
    }

    // Route Williams-Rasmussen 5.9 trace and solve contractions through the
    // KernelInverse operator backed by the cached training factor.
    const double prior_curvature =
        -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

    const bool factor_ready = hasTrainingCholeskyFactor(y.rows());
    if (b.rows() != activeFactorOrder(y.rows()) || !factor_ready) {
        // Distributed Cholesky leaves the dense member empty. Ownership
        // and order distinguish its live factor from a consumed or foreign
        // factor before the triangular solves.
        if (!factor_ready && x.rows() > 0) {
            (void)decomposeCovarianceMatrix(x, x_ind);
            if (!is_decomposed_succesfully) return false;
        }
        calculateMeanPrediction(y);
    }

    // A device-resident posterior leaves b empty and keeps the weights on the
    // device.
    Eigen::VectorXd alpha;
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        materializeDeviceAlpha();
        alpha = a;
    } else
#endif
        alpha = trainingSolver().unwhiten(b);
    // The deflated objective is block diagonal in [T, U]: the factor carries
    // T^T C T and the rigid block is the noise alone. Contract the projected
    // derivatives against the factor and add the rigid block in closed form.
    const bool deflated = rigid_deflation_.isActiveForFullOrder(y.rows());
    double rigid_curvature = 0.0;
    if (deflated) {
        if (alpha.size() != rigid_deflation_.deflated_rows) return false;
        if (rigid_deflation_.a_rigid.size() != y.rows()) {
            rigid_deflation_.updateTargetStats(
                hasTrainingPermutation() ? permuteTrainingVector(y) : y);
        }
        first = rigid_deflation_.projectSymmetric(first);
        second = rigid_deflation_.projectSymmetric(second);
        const auto [noise_first, noise_second] =
            rigidNoiseDerivatives(direction);
        rigid_curvature = rigid_deflation_.rigidCurvature(
            noise_first, noise_first, noise_second);
    }
    const TrainingFactorKernelInverse kernel_inverse(trainingSolver(),
                                                     backend(), L);
    curvature = directionalCurvatureFromKernelInverse(kernel_inverse, backend(),
                                                      alpha, first, second) +
                rigid_curvature + prior_curvature;
    return std::isfinite(curvature);
}

bool GaussianProcessRegression::evaluateDirectionalCurvatureWithInverse(
    const linalg::KernelInverse& kernel_inverse, const Eigen::VectorXd& x_ind,
    const EigenMatrix& x, const Eigen::VectorXd& y,
    const Eigen::VectorXd& direction, double& curvature,
    const TrainingKernelGeometry* training_geom)
{
    curvature = std::numeric_limits<double>::quiet_NaN();

    if (!hyperparameterEnergyIsGaussian() ||
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO ||
        hyperparameter_objective_mode_ ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
        return false;
    }
    if (direction.size() == 0 || !direction.allFinite() || y.size() == 0) {
        return false;
    }
    if (sexpat_cov_func == nullptr) return false;

    const double prior_curvature =
        -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

    if (sexpat_cov_func->usesManifoldChart()) {
        std::vector<EigenMatrix> dC;
        EigenMatrix Cpp;
        EigenMatrix Cp;
        if (!assembleCompositeJointCovarianceDerivatives(
                x, x_ind, *sexpat_cov_func, dC) ||
            !assembleCompositeJointCovarianceSecondDerivative(
                x, x_ind, *sexpat_cov_func, direction, Cpp) ||
            !composeChartDirection(
                dC, covarianceParameterCount(), likelihoodNoiseVariance(),
                lik_gaussian != nullptr && lik_gaussian->getOptimizeSigma2(),
                direction, Cp, Cpp) ||
            Cp.rows() != y.size() || Cpp.rows() != y.size()) {
            return false;
        }
        const Eigen::VectorXd alpha = kernel_inverse.solve(y);
        if (alpha.size() != y.size() || !alpha.allFinite()) return false;
        curvature = directionalCurvatureFromKernelInverse(
                        kernel_inverse, backend(), alpha, Cp, Cpp) +
                    prior_curvature;
        return std::isfinite(curvature);
    }

    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    EigenMatrix first;
    EigenMatrix second;
    bool derivatives_ready = false;
    TrainingKernelGeometry local_geom;
    if (training_geom == nullptr) {
        if (use_pair_local_directional_tiles_ && use_pair_local_tiles_)
            training_geom = fitGeometryFor(x, x_ind);
        else if (prepareTrainingKernelGeometry(x, x_ind, local_geom))
            training_geom = &local_geom;
    }
    if (training_geom != nullptr) {
        derivatives_ready =
            assembleDirectionalCovarianceDerivativesFromGeometry(
                *training_geom, x, x_ind, uDdim, direction, first, second,
                /*serial_per_rank=*/false);
    }
    if (!derivatives_ready) {
        assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                 first, second,
                                                 /*serial_per_rank=*/false);
    }
    if (first.rows() != y.size() || second.rows() != y.size()) return false;

    const Eigen::VectorXd alpha = kernel_inverse.solve(y);
    if (alpha.size() != y.size() || !alpha.allFinite()) return false;

    curvature = directionalCurvatureFromKernelInverse(kernel_inverse, backend(),
                                                      alpha, first, second) +
                prior_curvature;
    return std::isfinite(curvature);
}

void GaussianProcessRegression::noteNlmlHessianVectorFallback(const char* where,
                                                              const char* why)
{
    ++nlml_hessian_vector_fallbacks_;
    if (report_level >= 1) {
        log_man << "curvature_mode nlml_hessian_vector: " << why << "; "
                << where << " takes the finite_difference path.\n";
    }
}

bool GaussianProcessRegression::evaluateNlmlHessianVector(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, const Eigen::VectorXd& direction,
    Eigen::VectorXd& product, const TrainingKernelGeometry* training_geom)
{
    const auto curvature_start = std::chrono::steady_clock::now();
    const double solve0 = linalg::teamSolveWallSeconds();
    const double factor0 = linalg::teamFactorWallSeconds();
    const double eigen0 = PhaseTimers::eigensolve_seconds;
    const double kernel0 = PhaseTimers::assembly_seconds;
    struct ExclusiveCurvature {
        std::chrono::steady_clock::time_point start;
        double solve0, factor0, eigen0, kernel0;
        ~ExclusiveCurvature()
        {
            const double wall = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
            const double nested = (linalg::teamSolveWallSeconds() - solve0) +
                                  (linalg::teamFactorWallSeconds() - factor0) +
                                  (PhaseTimers::eigensolve_seconds - eigen0) +
                                  (PhaseTimers::assembly_seconds - kernel0);
            PhaseTimers::curvature_seconds += std::max(0.0, wall - nested);
        }
    } exclusive{curvature_start, solve0, factor0, eigen0, kernel0};

    if (!exactNlmlHessianVectorAvailable() ||
        fail_nlml_hessian_vector_for_testing_) {
        return false;
    }
    if (!is_decomposed_succesfully || sexpat_cov_func == nullptr ||
        direction.size() == 0 || !direction.allFinite() || y.size() == 0) {
        return false;
    }
    // The Q-form Woodbury inverse is not the Cholesky factor. Applying the
    // factor to that objective would be a different operator.
    if (use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
        hssvdObjectiveStampMatches() && !hssvd_objective_trace_via_cholesky_) {
        return false;
    }
    if (!hasTrainingCholeskyFactor(y.rows())) return false;
#ifdef GPR_LINALG_KOKKOS
    if (!hasDevicePosterior() && b.rows() != activeFactorOrder(y.rows()))
        return false;
#else
    if (b.rows() != activeFactorOrder(y.rows())) return false;
#endif

    Eigen::VectorXd alpha;
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior()) {
        materializeDeviceAlpha();
        alpha = a;
    } else
#endif
        alpha = trainingSolver().unwhiten(b);
#ifndef GPR_LINALG_SCALAPACK
    const EigenMatrix inverse = trainingSolver().inverse();
#endif
    // As in evaluateDirectionalCurvature: contract the projected derivatives
    // against the deflated factor and add the noise-only rigid block in
    // closed form.
    const bool deflated = rigid_deflation_.isActiveForFullOrder(y.rows());
    const Eigen::Index order = activeFactorOrder(y.rows());
    if (deflated && rigid_deflation_.a_rigid.size() != y.rows()) {
        rigid_deflation_.updateTargetStats(
            hasTrainingPermutation() ? permuteTrainingVector(y) : y);
    }
#ifdef GPR_LINALG_SCALAPACK
    if (alpha.size() != order || !alpha.allFinite()) {
        return false;
    }
#else
    if (alpha.size() != order || !alpha.allFinite() ||
        inverse.rows() != order || inverse.cols() != order ||
        !inverse.allFinite()) {
        return false;
    }
#endif

    const Eigen::Index p = direction.size();
    Eigen::VectorXd probe_direction = direction;
    double probe_scale = 1.0;
    const double dir_inf = direction.lpNorm<Eigen::Infinity>();
    if (dir_inf > 0.0 && dir_inf != 1.0) {
        probe_scale = dir_inf;
        probe_direction /= dir_inf;
        if (!probe_direction.allFinite()) return false;
    }
    const bool permute = hasTrainingPermutation();
    const auto factor_frame = [&](EigenMatrix& matrix) {
        if (permute) {
            matrix = gpr::permuteSymmetricMatrix(matrix, training_permutation_);
        }
        if (deflated) matrix = rigid_deflation_.projectSymmetric(matrix);
    };

    // beta = K^{-1} (D alpha) is the one triangular pair. Under serial builds
    // the factor's cached inverse gives metric = K^{-1} D K^{-1}; under
    // ScaLAPACK distributed builds we mirror evaluateDirectionalCurvature and
    // contract via solveColumns + trace_inverse_times_symmetric so every rank
    // count follows the same rank-invariant trace path.
    Eigen::VectorXd data(p);
    auto contract = [&](auto&& assemble) -> bool {
        EigenMatrix directional;
        EigenMatrix second_direction;
        if (!assemble(probe_direction, directional, second_direction))
            return false;
        factor_frame(directional);
        const Eigen::VectorXd beta =
            trainingSolver().solve(directional * alpha);
        if (beta.size() != alpha.size() || !beta.allFinite()) return false;
#ifdef GPR_LINALG_SCALAPACK
        const EigenMatrix solve_directional =
            trainingSolver().solveColumns(directional);
#else
        const EigenMatrix metric = (inverse * directional) * inverse;
#endif
        const auto [noise_first, noise_second] =
            rigidNoiseDerivatives(probe_direction);
        for (Eigen::Index i = 0; i < p; ++i) {
            const Eigen::VectorXd axis = Eigen::VectorXd::Unit(p, i);
            EigenMatrix kernel_i;
            EigenMatrix second_i;
            EigenMatrix unused;
            EigenMatrix second_sum;
            if (!assemble(axis, kernel_i, second_i) ||
                !assemble(probe_direction + axis, unused, second_sum)) {
                return false;
            }
            EigenMatrix mixed =
                0.5 * (second_sum - second_direction - second_i);
            factor_frame(kernel_i);
            factor_frame(mixed);
#ifdef GPR_LINALG_SCALAPACK
            const EigenMatrix solve_kernel_i =
                trainingSolver().solveColumns(kernel_i);
            const double trace_kernel = backend().trace_product(
                solve_directional, solve_kernel_i.transpose());
            const double trace_second =
                backend().trace_inverse_times_symmetric(L, mixed);
            const double quadratic = (kernel_i * alpha).dot(beta);
            const double second_quadratic = alpha.dot(mixed * alpha);
            data(i) = -0.5 * trace_kernel + 0.5 * trace_second + quadratic -
                      0.5 * second_quadratic;
#else
            data(i) = detail::nlmlHessianVectorComponent(
                inverse, alpha, beta, metric, kernel_i, mixed);
#endif
            if (deflated) {
                const auto [axis_first, axis_second] =
                    rigidNoiseDerivatives(axis);
                const double sum_second =
                    rigidNoiseDerivatives(probe_direction + axis).second;
                data(i) += rigid_deflation_.rigidCurvature(
                    noise_first, axis_first,
                    0.5 * (sum_second - noise_second - axis_second));
            }
        }
        return data.allFinite();
    };

    bool contracted = false;
    if (sexpat_cov_func->usesManifoldChart()) {
        std::vector<EigenMatrix> kernel_derivatives;
        if (!assembleCompositeJointCovarianceDerivatives(
                x, x_ind, *sexpat_cov_func, kernel_derivatives) ||
            kernel_derivatives.empty() ||
            static_cast<Eigen::Index>(kernel_derivatives.size()) !=
                covarianceParameterCount() ||
            kernel_derivatives.front().rows() != y.rows()) {
            return false;
        }
        const auto assemble_chart = [&](const Eigen::VectorXd& dir,
                                        EigenMatrix& first,
                                        EigenMatrix& second) -> bool {
            if (!assembleCompositeJointCovarianceSecondDerivative(
                    x, x_ind, *sexpat_cov_func, dir, second)) {
                return false;
            }
            return second.rows() == y.rows() &&
                   composeChartDirection(kernel_derivatives,
                                         covarianceParameterCount(),
                                         likelihoodNoiseVariance(),
                                         lik_gaussian != nullptr &&
                                             lik_gaussian->getOptimizeSigma2(),
                                         dir, first, second) &&
                   first.rows() == y.rows();
        };
        contracted = contract(assemble_chart);
    } else {
        Eigen::VectorXd uDdim;
        extractUniqueIndices(x_ind, uDdim);
        TrainingKernelGeometry local_geom;
        if (training_geom == nullptr) {
            if (use_pair_local_directional_tiles_ && use_pair_local_tiles_)
                training_geom = fitGeometryFor(x, x_ind);
            else if (prepareTrainingKernelGeometry(x, x_ind, local_geom))
                training_geom = &local_geom;
        }
        const auto assemble_pair = [&](const Eigen::VectorXd& dir,
                                       EigenMatrix& first,
                                       EigenMatrix& second) -> bool {
            bool ready = false;
            if (training_geom != nullptr) {
                ready = assembleDirectionalCovarianceDerivativesFromGeometry(
                    *training_geom, x, x_ind, uDdim, dir, first, second,
                    /*serial_per_rank=*/false);
            }
            if (!ready) {
                assembleDirectionalCovarianceDerivatives(
                    x, x_ind, uDdim, dir, first, second,
                    /*serial_per_rank=*/false);
            }
            return first.rows() == y.rows() && first.cols() == y.rows() &&
                   second.rows() == y.rows() && second.cols() == y.rows() &&
                   first.allFinite() && second.allFinite();
        };
        contracted = contract(assemble_pair);
    }
    if (!contracted) return false;

    const double prior_direction =
        sexpat_cov_func->calculateDirectionalLogPriorCurvature(probe_direction);
    for (Eigen::Index i = 0; i < p; ++i) {
        const Eigen::VectorXd axis = Eigen::VectorXd::Unit(p, i);
        const double prior_axis =
            sexpat_cov_func->calculateDirectionalLogPriorCurvature(axis);
        const double prior_sum =
            sexpat_cov_func->calculateDirectionalLogPriorCurvature(
                probe_direction + axis);
        data(i) -= 0.5 * (prior_sum - prior_direction - prior_axis);
    }
    data *= probe_scale;
    if (!data.allFinite()) return false;
    product = std::move(data);
    return true;
}

bool GaussianProcessRegression::assembleExactHessian(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, int n_hyperparameters, Eigen::MatrixXd& H)
{
    if (n_hyperparameters <= 0) {
        H.resize(0, 0);
        return false;
    }
    return assembleHessianInDirections(
        x_ind, x, y,
        Eigen::MatrixXd::Identity(n_hyperparameters, n_hyperparameters), H);
}

bool GaussianProcessRegression::assembleHessianInDirections(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, const Eigen::MatrixXd& directions,
    Eigen::MatrixXd& H)
{
    // Polarisation identity, symbolically validated in
    // python/tests/test_sympy_laplace.py::test_polarisation_identity_recovers_off_diagonal.
    // Uses p(p+1)/2 directional probes at theta*: p for the diagonal,
    // p(p-1)/2 for the off-diagonal recovered via
    //   H_ij = ( (e_i+e_j)^T H (e_i+e_j) - H_ii - H_jj ) / 2.
    //
    // alpha = K^{-1} y and invC = K^{-1} are
    // loop-invariants of the Cholesky polarisation path: they depend on
    // the training-set factor, not on the probe direction. Structured
    // HS-SVD objectives instead reuse evaluateDirectionalCurvature so the
    // same Hessian probes are contracted through the orthonormal Psi basis.
    const int p = static_cast<int>(directions.cols());
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (p <= 0 || directions.rows() < p || !directions.allFinite())
        return false;
    if (!hyperparameterEnergyIsGaussian() ||
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO ||
        hyperparameter_objective_mode_ ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
        return false;
    }
    if (sexpat_cov_func == nullptr) return false;
    // Pair-distance second derivatives do not describe a charted kernel.
    if (sexpat_cov_func->usesManifoldChart()) return false;
    if (!is_decomposed_succesfully) return false;
    auto hssvd_curvature_ready = [&]() {
        return use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
               hssvdObjectiveStampMatches() &&
               // The Cholesky-trace SCG objective state caches a factor and an
               // alpha tied to the last line-search theta; rebuild a clean
               // self-contained Q-form objective for the exact-Hessian probes
               // at theta* rather than reuse it.
               !hssvd_objective_trace_via_cholesky_ &&
               hssvd_objective_alpha_.size() == y.size() &&
               hssvd_objective_trace_basis_.rows() == y.size() &&
               hssvd_objective_trace_weighted_basis_.rows() == y.size() &&
               hssvd_objective_trace_basis_.cols() ==
                   hssvd_objective_trace_weighted_basis_.cols();
    };
    bool use_hssvd_curvature = hssvd_curvature_ready();
    if (!use_hssvd_curvature && use_hssvd_backend_ &&
        use_hssvd_objective_contractions_) {
        const double total_sigma2 =
            (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
        auto install_noisy_hssvd_objective =
            [&](const StableBasisND& basis, const Eigen::VectorXd& y_factor,
                const bool unpermute_from_factor_layout) {
                if (basis.rank() <= 0 || basis.numObs() != y.size() ||
                    y_factor.size() != y.size() || !(total_sigma2 > 0.0)) {
                    return false;
                }
                const StableBasisPosteriorWeights weights =
                    basis.noisyPosteriorWeights(y_factor, total_sigma2);
                const EigenMatrix& Q = basis.leftSingularVectors();
                const Eigen::ArrayXd s2 =
                    basis.singularValues().array().square();
                const Eigen::VectorXd shrink =
                    (s2 / (s2 + total_sigma2)).matrix();
                const EigenMatrix Qshrink = Q * shrink.asDiagonal();
                clearHssvdPendingCovariance();
                hssvd_objective_trace_basis_ =
                    unpermute_from_factor_layout
                        ? gpr::unpermuteMatrixRows(Q, training_permutation_)
                        : Q;
                hssvd_objective_trace_weighted_basis_ =
                    unpermute_from_factor_layout
                        ? gpr::unpermuteMatrixRows(Qshrink,
                                                   training_permutation_)
                        : Qshrink;
                hssvd_objective_alpha_ =
                    unpermute_from_factor_layout
                        ? gpr::unpermuteVector(weights.alpha,
                                               training_permutation_)
                        : weights.alpha;
                hssvd_objective_trace_inv_noise_ = 1.0 / total_sigma2;
                hssvd_objective_trace_direct_inverse_ = false;
                // This install builds the orthonormal Q-form trace state with
                // no cached Cholesky factor, so the curvature must use the
                // Q-form, not the Cholesky path. Clear any stale via-cholesky
                // flag left by a prior geometry objective evaluation.
                hssvd_objective_trace_via_cholesky_ = false;
                hssvd_objective_basis_valid_ =
                    hssvd_objective_alpha_.size() == y.size() &&
                    hssvd_objective_alpha_.allFinite();
                stampHssvdObjective();
                return hssvd_curvature_ready();
            };

        // The HS-SVD basis the posterior is fitted with is the curvature
        // model consistent with that posterior, and it is rank-sized (n x
        // r). It is tried first. The full-spectrum rebuild below is the
        // fallback when no valid basis exists: it materialises the dense
        // noisy kernel, its symmetrised copy and a complete eigenvector
        // matrix (n x n each), which on a 16-image, 14-atom band with 200
        // rows (8600 joint rows) took the process to 17 GB and the OOM
        // killer (17_claisen), for a curvature the truncated model does not
        // even use.
        if (!use_hssvd_curvature && hssvd_basis_valid_ &&
            hssvd_basis_.rank() > 0 && hssvd_basis_.numObs() == y.size() &&
            total_sigma2 > 0.0) {
            use_hssvd_curvature =
                install_noisy_hssvd_objective(hssvd_basis_, y,
                                              /*unpermute_from_factor_layout=*/
                                              false);
        }
        // Rebuild a self-contained Q-form objective at theta* from the noisy
        // kernel C (full spectrum mu_i = eig(C)). This leaves no Cholesky-trace
        // flag or cached factor, so the Laplace mean path that follows is not
        // perturbed, and the curvature is consistent at theta*.
        if (!use_hssvd_curvature && total_sigma2 > 0.0) {
            TrainingKernelGeometry geom;
            if (prepareTrainingKernelGeometry(x, x_ind, geom)) {
                prepareTrainingPermutation(x_ind);
                EigenMatrix noisy_cov;
                if (evaluateTrainingCovarianceMatrixFromGeometry(
                        geom, x, x_ind, noisy_cov,
                        /*serial_per_rank=*/false)) {
                    const bool permuted_factor_layout =
                        hasTrainingPermutation() &&
                        static_cast<Eigen::Index>(
                            training_permutation_.perm.size()) == y.size();
                    if (permuted_factor_layout) {
                        noisy_cov = gpr::permuteSymmetricMatrix(
                            noisy_cov, training_permutation_);
                    }
                    if (jitter_sigma2 > 0.0) {
                        noisy_cov.diagonal().array() += jitter_sigma2;
                    }
                    if (use_correction_) {
                        const double K_sum = noisy_cov.diagonal().sum();
                        const Eigen::Index n_ind = noisy_cov.rows();
                        const double denom = 1.0 / correction_eps_ -
                                             static_cast<double>(n_ind * n_ind);
                        if (std::abs(denom) > 1e-30) {
                            const double corr = K_sum * K_sum / denom;
                            noisy_cov.diagonal().array() += corr;
                        }
                    }

                    noisy_cov =
                        (0.5 * (noisy_cov + noisy_cov.transpose())).eval();

                    // Factorize the noisy kernel directly (full spectrum
                    // mu_i = eig(C)); the signal-kernel subtract-then-
                    // eigendecompose path loses precision on an
                    // ill-conditioned C and can flip the Hessian sign.
                    StableBasisND objective_basis(backend_context_);
                    objective_basis.factorizeNoisyKernel(noisy_cov,
                                                         total_sigma2);
                    const Eigen::VectorXd y_factor =
                        permuted_factor_layout ? permuteTrainingVector(y) : y;
                    use_hssvd_curvature = install_noisy_hssvd_objective(
                        objective_basis, y_factor, permuted_factor_layout);
                }
            }
        }
        if (!use_hssvd_curvature) return false;
    }

#ifdef GPR_LINALG_SCALAPACK
    const int mpi_nprocs = backend().distributed().nprocs();
    const bool distributed_probes = mpi_nprocs > 1;
#else
    constexpr bool distributed_probes = false;
#endif

    Eigen::VectorXd alpha;
    EigenMatrix invC;
    // The deflated objective is contracted as in evaluateDirectionalCurvature.
    bool deflated = false;
    if (!use_hssvd_curvature) {
        const bool factor_ready = hasTrainingCholeskyFactor(y.rows());
        if (b.rows() != activeFactorOrder(y.rows()) || !factor_ready) {
            // Every polarization probe uses the same owned training factor.
            if (!factor_ready && x.rows() > 0) {
                (void)decomposeCovarianceMatrix(x, x_ind);
                if (!is_decomposed_succesfully) return false;
            }
            calculateMeanPrediction(y);
        }
        // A device-resident posterior leaves b empty and keeps the weights on
        // the device.
#ifdef GPR_LINALG_KOKKOS
        if (hasDevicePosterior()) {
            materializeDeviceAlpha();
            alpha = a;
        } else
#endif
            alpha = trainingSolver().unwhiten(b);
        deflated = rigid_deflation_.isActiveForFullOrder(y.rows());
        if (deflated && rigid_deflation_.a_rigid.size() != y.rows()) {
            rigid_deflation_.updateTargetStats(
                hasTrainingPermutation() ? permuteTrainingVector(y) : y);
        }
        // The trace tr(C^-1 C_dd) is linear in the second derivative.
        // One inverse of the common training factor serves every direction;
        // solving against each C_dd repeats cubic work for the same operator.
        invC = trainingSolver().inverse();
        const Eigen::Index order = activeFactorOrder(y.rows());
        if (alpha.size() != order || invC.rows() != order ||
            invC.cols() != order || !invC.allFinite())
            return false;
    }
    Eigen::VectorXd uDdim;
    if (!use_hssvd_curvature) extractUniqueIndices(x_ind, uDdim);
    TrainingKernelGeometry training_geometry;
    const bool geometry_ready =
        prepareTrainingKernelGeometry(x, x_ind, training_geometry);

    auto probe = [&](const Eigen::VectorXd& direction) -> double {
        PhaseTimers::notePeak("curvature_probe");
        if (use_hssvd_curvature) {
            double curvature = std::numeric_limits<double>::quiet_NaN();
            return evaluateDirectionalCurvature(
                       x_ind, x, y, direction, curvature,
                       geometry_ready ? &training_geometry : nullptr)
                       ? curvature
                       : std::numeric_limits<double>::quiet_NaN();
        }

        EigenMatrix first, second;
        if (!geometry_ready ||
            !assembleDirectionalCovarianceDerivativesFromGeometry(
                training_geometry, x, x_ind, uDdim, direction, first, second,
                /*serial_per_rank=*/false)) {
            assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                     first, second,
                                                     /*serial_per_rank=*/false);
        }
        if (first.size() == 0 || second.size() == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (hasTrainingPermutation()) {
            first = gpr::permuteSymmetricMatrix(first, training_permutation_);
            second = gpr::permuteSymmetricMatrix(second, training_permutation_);
        }
        double rigid_curvature = 0.0;
        if (deflated) {
            first = rigid_deflation_.projectSymmetric(first);
            second = rigid_deflation_.projectSymmetric(second);
            const auto [noise_first, noise_second] =
                rigidNoiseDerivatives(direction);
            rigid_curvature = rigid_deflation_.rigidCurvature(
                noise_first, noise_first, noise_second);
        }

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);

        const EigenMatrix solve_first = trainingSolver().solveColumns(first);
        const double trace_adad =
            backend().trace_product(solve_first, solve_first.transpose());
        const Eigen::VectorXd v = first * alpha;
        const Eigen::VectorXd z = trainingSolver().solve(v);

        const double trace_ae = backend().trace_product(invC, second);

        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);

        const double curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            rigid_curvature + prior_curvature;
        return std::isfinite(curvature)
                   ? curvature
                   : std::numeric_limits<double>::quiet_NaN();
    };

    // Layout of the flat probe vector (length n_probes = p(p+1)/2):
    //   [0 .. p)               -> H(i, i) diagonal probes (one per i)
    //   [p .. p + p(p-1)/2)    -> H(i, j) off-diagonal sum probes
    //                             ordered (0,1), (0,2), .., (0,p-1),
    //                                     (1,2), .., (p-2, p-1).
    const int n_diag = p;
    const long long n_off_ll =
        static_cast<long long>(p) * static_cast<long long>(p - 1) / 2;
    if (n_off_ll > static_cast<long long>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int n_off = static_cast<int>(n_off_ll);
    const int n_probes = n_diag + n_off;

    auto direction_for_probe = [p, n_diag, &directions](int probe_idx) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(directions.rows());
        if (probe_idx < n_diag) {
            direction = directions.col(probe_idx);
            return direction;
        }

        int off_idx = probe_idx - n_diag;
        for (int i = 0; i < p; ++i) {
            const int row_count = p - i - 1;
            if (off_idx < row_count) {
                const int j = i + 1 + off_idx;
                direction = directions.col(i) + directions.col(j);
                return direction;
            }
            off_idx -= row_count;
        }

        return direction;
    };

    auto pair_curvature = [&](const Eigen::VectorXd& u,
                              const Eigen::VectorXd& v) -> double {
        if (use_hssvd_curvature) {
            const double qs = probe(u + v);
            const double qu = probe(u);
            const double qv = probe(v);
            if (!std::isfinite(qs) || !std::isfinite(qu) ||
                !std::isfinite(qv)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return 0.5 * (qs - qu - qv);
        }
        const double su = u.lpNorm<Eigen::Infinity>();
        const double sv = v.lpNorm<Eigen::Infinity>();
        if (!(su > 0.0) || !(sv > 0.0)) return 0.0;
        const Eigen::VectorXd us = u / su;
        const Eigen::VectorXd vs = v / sv;
        auto load = [&](const Eigen::VectorXd& dir, EigenMatrix& first,
                        EigenMatrix& second) -> bool {
            if (!geometry_ready ||
                !assembleDirectionalCovarianceDerivativesFromGeometry(
                    training_geometry, x, x_ind, uDdim, dir, first, second,
                    /*serial_per_rank=*/false)) {
                assembleDirectionalCovarianceDerivatives(
                    x, x_ind, uDdim, dir, first, second,
                    /*serial_per_rank=*/false);
            }
            if (first.size() == 0 || second.size() == 0 || !first.allFinite() ||
                !second.allFinite()) {
                return false;
            }
            first = 0.5 * (first + first.transpose());
            second = 0.5 * (second + second.transpose());
            if (hasTrainingPermutation()) {
                first =
                    gpr::permuteSymmetricMatrix(first, training_permutation_);
                second =
                    gpr::permuteSymmetricMatrix(second, training_permutation_);
            }
            if (deflated) {
                first = rigid_deflation_.projectSymmetric(first);
                second = rigid_deflation_.projectSymmetric(second);
            }
            return true;
        };
        EigenMatrix Du;
        EigenMatrix Eu;
        EigenMatrix Dv;
        EigenMatrix Ev;
        EigenMatrix Dsum;
        EigenMatrix Esum;
        if (!load(us, Du, Eu) || !load(vs, Dv, Ev) ||
            !load(us + vs, Dsum, Esum)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const EigenMatrix mixed = 0.5 * (Esum - Eu - Ev);
        const EigenMatrix solve_u = trainingSolver().solveColumns(Du);
        const EigenMatrix solve_v = trainingSolver().solveColumns(Dv);
        const double trace_cross =
            backend().trace_product(solve_u, solve_v.transpose());
        const double trace_second = backend().trace_product(invC, mixed);
        const double quad =
            (Du * alpha).dot(trainingSolver().solve(Dv * alpha));
        const double second_quad = alpha.dot(mixed * alpha);
        double rigid_b = 0.0;
        if (deflated) {
            const auto nu = rigidNoiseDerivatives(us);
            const auto nv = rigidNoiseDerivatives(vs);
            const double n2s = rigidNoiseDerivatives(us + vs).second;
            rigid_b = rigid_deflation_.rigidCurvature(
                nu.first, nv.first, 0.5 * (n2s - nu.second - nv.second));
        }
        const double cu =
            sexpat_cov_func->calculateDirectionalLogPriorCurvature(us);
        const double cv =
            sexpat_cov_func->calculateDirectionalLogPriorCurvature(vs);
        const double cs =
            sexpat_cov_func->calculateDirectionalLogPriorCurvature(us + vs);
        const double prior_b = -0.5 * (cs - cu - cv);
        const double kernel_b =
            -0.5 * trace_cross + 0.5 * trace_second + quad - 0.5 * second_quad;
        const double value = (kernel_b + rigid_b + prior_b) * su * sv;
        return std::isfinite(value) ? value
                                    : std::numeric_limits<double>::quiet_NaN();
    };

    const std::function<double(int)> probe_by_index = [&](int probe_idx) {
        if (probe_idx < n_diag || use_hssvd_curvature) {
            return probe(direction_for_probe(probe_idx));
        }
        int off_idx = probe_idx - n_diag;
        for (int i = 0; i < p; ++i) {
            const int row_count = p - i - 1;
            if (off_idx < row_count) {
                const int j = i + 1 + off_idx;
                return pair_curvature(directions.col(i), directions.col(j));
            }
            off_idx -= row_count;
        }
        return std::numeric_limits<double>::quiet_NaN();
    };

    linalg::MpiContext probe_ctx = linalg::MpiContext::local();
    linalg::KernelInverse::Kind probe_kind =
        linalg::KernelInverse::Kind::RankLocal;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        probe_ctx = mpiContext();
        if (distributed_probes) {
            probe_kind = linalg::KernelInverse::Kind::Distributed;
        }
    }
#endif

    const linalg::ProbeExecutor probe_exec;
    const Eigen::VectorXd probe_values =
        probe_exec.run(n_probes, probe_by_index, probe_kind, probe_ctx);
    if (report_level >= 1) {
        log_man << "[laplace-curvature-work] streamed="
                << training_geometry.streamed << " geometry_blocks="
                << training_geometry.directional_geometry_blocks_for_testing
                << " available_blocks=" << training_geometry.blocks.size()
                << " probes=" << n_probes << "\n";
    }
    if (probe_values.size() != n_probes || !probe_values.allFinite()) {
        return false;
    }

    // Assemble the symmetric H from the flat probe vector.
    for (int i = 0; i < p; ++i) {
        H(i, i) = probe_values(i);
    }
    int off_idx = 0;
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j, ++off_idx) {
            const double h_sum = probe_values(n_diag + off_idx);
            const double h_ij =
                use_hssvd_curvature ? 0.5 * (h_sum - H(i, i) - H(j, j)) : h_sum;
            H(i, j) = h_ij;
            H(j, i) = h_ij;
        }
    }

    // The exact-Hessian assembly builds a self-contained objective basis for
    // its directional probes. Drop it on exit so it is not a cross-call cache:
    // each Laplace/SVGD fit (which re-runs assembleExactHessian) pays the same
    // objective build, keeping the per-call SVGD wall flat instead of cheap
    // after a one-time install. The Laplace predict path has its own posterior
    // cache (ensureLaplacePosterior) and is unaffected; the MAP path assembles
    // the Hessian once per fit, so no reuse is lost.
    if (use_hssvd_curvature) {
        hssvd_objective_basis_valid_ = false;
        clearHssvdPendingCovariance();
        hssvd_objective_trace_via_cholesky_ = false;
    }

    return true;
}

bool GaussianProcessRegression::assembleExactHessianLocalDense(
    const Eigen::VectorXd& x_ind, const EigenMatrix& x,
    const Eigen::VectorXd& y, int n_hyperparameters, Eigen::MatrixXd& H)
{
    const int p = n_hyperparameters;
    if (p <= 0 || sexpat_cov_func == nullptr || y.rows() != x.rows() ||
        rigid_deflation_.isActiveForFullOrder(y.rows())) {
        H.resize(0, 0);
        return false;
    }
    H = Eigen::MatrixXd::Constant(p, p,
                                  std::numeric_limits<double>::quiet_NaN());
    if (!hyperparameterEnergyIsGaussian() ||
        hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO ||
        hyperparameter_objective_mode_ ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
        return false;
    }
    // The local oracle uses the same pair-distance derivative assembly.
    if (sexpat_cov_func->usesManifoldChart()) return false;

    EigenMatrix C_local;
    evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                     /*serial_per_rank=*/true,
                                     /*include_constant=*/false);
    if (jitter_sigma2 > 0.0) C_local.diagonal().array() += jitter_sigma2;

    Eigen::LLT<EigenMatrix> llt(C_local);
    if (llt.info() != Eigen::Success) return false;
    EigenMatrix factor = llt.matrixL();
    if (!linalg::rank_one_update_lower(factor, detail::constantCovarianceUpdate(
                                                   const_cov_fun.get(), x_ind)))
        return false;
    const auto solve = [&](const EigenMatrix& rhs) -> EigenMatrix {
        const EigenMatrix forward =
            factor.triangularView<Eigen::Lower>().solve(rhs);
        return factor.transpose().triangularView<Eigen::Upper>().solve(forward);
    };

    const Eigen::VectorXd alpha = solve(y);
    const EigenMatrix invC =
        solve(EigenMatrix::Identity(C_local.rows(), C_local.cols()));

    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);
    TrainingKernelGeometry training_geometry;
    const bool geometry_ready =
        prepareTrainingKernelGeometry(x, x_ind, training_geometry,
                                      /*reused=*/false, /*rank_local=*/true);

    auto probe = [&](const Eigen::VectorXd& direction) -> double {
        EigenMatrix first, second;
        if (!geometry_ready ||
            !assembleDirectionalCovarianceDerivativesFromGeometry(
                training_geometry, x, x_ind, uDdim, direction, first, second,
                /*serial_per_rank=*/true)) {
            assembleDirectionalCovarianceDerivatives(x, x_ind, uDdim, direction,
                                                     first, second,
                                                     /*serial_per_rank=*/true);
        }
        if (first.size() == 0 || second.size() == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        const double prior_curvature =
            -sexpat_cov_func->calculateDirectionalLogPriorCurvature(direction);
        const EigenMatrix solve_first = solve(first);
        const double trace_adad =
            localTraceProduct(solve_first, solve_first.transpose());
        const double trace_ae = localTraceProduct(invC, second);
        const Eigen::VectorXd v = first * alpha;
        const Eigen::VectorXd z = solve(v);
        const double quad = v.dot(z);
        const double alpha_e_alpha = alpha.dot(second * alpha);
        const double curvature =
            0.5 * (-trace_adad + trace_ae + 2.0 * quad - alpha_e_alpha) +
            prior_curvature;
        return std::isfinite(curvature)
                   ? curvature
                   : std::numeric_limits<double>::quiet_NaN();
    };

    const int n_diag = p;
    const long long n_off_ll =
        static_cast<long long>(p) * static_cast<long long>(p - 1) / 2;
    if (n_off_ll > static_cast<long long>(std::numeric_limits<int>::max())) {
        return false;
    }
    const int n_off = static_cast<int>(n_off_ll);
    const int n_probes = n_diag + n_off;

    auto direction_for_probe = [p, n_diag](int probe_idx) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(p);
        if (probe_idx < n_diag) {
            direction(probe_idx) = 1.0;
            return direction;
        }

        int off_idx = probe_idx - n_diag;
        for (int i = 0; i < p; ++i) {
            const int row_count = p - i - 1;
            if (off_idx < row_count) {
                const int j = i + 1 + off_idx;
                direction(i) = 1.0;
                direction(j) = 1.0;
                return direction;
            }
            off_idx -= row_count;
        }
        return direction;
    };

    const std::function<double(int)> probe_by_index = [&](int probe_idx) {
        return probe(direction_for_probe(probe_idx));
    };

    const linalg::ProbeExecutor probe_exec;
    const Eigen::VectorXd probe_values = probe_exec.run(
        n_probes, probe_by_index, linalg::KernelInverse::Kind::RankLocal,
        linalg::MpiContext::local());
    if (probe_values.size() != n_probes || !probe_values.allFinite()) {
        return false;
    }

    for (int i = 0; i < p; ++i)
        H(i, i) = probe_values(i);
    int off_idx = 0;
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j, ++off_idx) {
            const double h_sum = probe_values(n_diag + off_idx);
            const double h_ij = 0.5 * (h_sum - H(i, i) - H(j, j));
            H(i, j) = h_ij;
            H(j, i) = h_ij;
        }
    }

    return true;
}

}  // namespace gpr
