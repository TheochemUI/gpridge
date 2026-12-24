// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// SCG-side NLML evaluation: energy, gradient, and joint energy+gradient
// entrypoints used inside the SCG outer loop. The local variants
// (evaluateEnergyAndGradientLocal, evaluateEnergyLocal, etc.) skip
// MPI/ScaLAPACK collectives so per-rank theta_k chains in SVGD can use
// them without deadlocking the global Cholesky.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../auxiliary/Distance.h"
#include "../../linalg/ExactSum.h"
#include "../../linalg/MpiContext.h"
#include "../../linalg/ProbeExecutor.h"
#include "../../numerics/PortableMath.h"
#include "../GaussianProcessRegression.h"
#include "../HyperparameterDomain.h"
#include "Helpers.h"
#include "PriorFreeInverse.h"
#ifdef GPR_LINALG_SCALAPACK
#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#include "ScalapackState.h"
#endif

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <utility>

#include "../../linalg/TeamFactor.h"
#include "../PhaseTimers.h"

namespace gpr {

using detail::addConstantCovarianceBlock;
using detail::applyPrincipledDiagonalNugget;
using detail::computePrincipledNugget;
using detail::principledKappaMaxDefault;
using detail::priorParametersVector;
using detail::reduce_laplace_factor_vectors_in_grid_order;

// Conditioning diagnostics: running max of cond(K), estimated as
// (max |L_ii| / min |L_ii|)^2 from the Cholesky diagonal, and of max|alpha|
// across SCG NLML evaluations. Surfaced in the end-of-run telemetry to
// discriminate ill-conditioning (huge alpha, the prediction
// mu = sum alpha_i k_i becomes a catastrophic cancellation of large terms)
// from descriptor cancellation as the source of FP hypersensitivity.
// The rank-local SVGD evaluator and the dense SCG Cholesky solve both
// update these.
double g_max_cond_k = 0.0;
double g_max_abs_alpha = 0.0;

namespace {
// cond(K) ~ (max |L_ii| / min |L_ii|)^2, and max|alpha| of the weights that
// factor produced. Both are running maxima over successful evaluations.
void noteScgNlmlConditioning(const EigenMatrix& factor,
                             const Eigen::VectorXd& alpha)
{
    if (factor.rows() > 0 && factor.rows() == factor.cols()) {
        const auto ldiag = factor.diagonal().array().abs();
        const double lmin = ldiag.minCoeff();
        const double lmax = ldiag.maxCoeff();
        if (lmin > 0.0) {
            const double ratio = lmax / lmin;
            const double cond = ratio * ratio;
            if (cond > g_max_cond_k) g_max_cond_k = cond;
        }
    }
    if (alpha.size() > 0) {
        const double amax = alpha.cwiseAbs().maxCoeff();
        if (amax > g_max_abs_alpha) g_max_abs_alpha = amax;
    }
}

bool extractGroupedGeometryPositions(
    const EigenMatrix& rows, const detail::ObservationChannelLayout& channels,
    const AtomsConfiguration& configuration, Coord& positions)
{
    const Eigen::Index dimensions = 3 * configuration.atoms_mov.type.size();
    const Eigen::Index geometries = channels.rowsPerChannel();
    if (!channels.valid() || channels.channelCount() <= 0 || geometries <= 0 ||
        dimensions <= 0 || rows.cols() < dimensions ||
        rows.rows() != geometries * channels.channelCount())
        return false;
    positions = rows.topLeftCorner(geometries, dimensions);
    if (!positions.allFinite()) return false;
    for (Eigen::Index channel = 1; channel < channels.channelCount(); ++channel)
        if (!(rows.block(channel * geometries, 0, geometries, dimensions)
                  .array() == positions.array())
                 .all())
            return false;
    return true;
}

// Component fingerprints locate a rounding difference in a detailed fit log.
std::uint64_t fitComponentFingerprint(const double* values, std::size_t count)
{
    std::uint64_t value = 14695981039346656037ULL;
    for (std::size_t index = 0; index < count; ++index) {
        value ^= std::bit_cast<std::uint64_t>(values[index]);
        value *= 1099511628211ULL;
    }
    return value;
}

// The first detailed objective records the scalar kernel arguments. Hexadecimal
// values preserve every bit needed to compare elementary-function libraries.
void traceFitKernelArguments(const pairlocal::Geometry& geometry,
                             const Eigen::VectorXd& theta)
{
    static thread_local bool recorded = false;
    if (recorded || !geometry.valid) return;
    const auto weights =
        pairlocal::weightsFromLogParameters(theta, geometry.n_pt);
    if (!weights.valid) return;
    recorded = true;
    std::fprintf(
        stderr,
        "[map-kernel-input] geometry=%016llx gradient=%016llx "
        "theta=%016llx weights=%016llx magnitude=%a\n",
        static_cast<unsigned long long>(
            fitComponentFingerprint(geometry.q.data(), geometry.q.size())),
        static_cast<unsigned long long>(fitComponentFingerprint(
            geometry.grad.data(), geometry.grad.size())),
        static_cast<unsigned long long>(
            fitComponentFingerprint(theta.data(), theta.size())),
        static_cast<unsigned long long>(fitComponentFingerprint(
            weights.inverse_square.data(), weights.inverse_square.size())),
        weights.magnitude);
    Eigen::VectorXd distances = Eigen::VectorXd::Zero(geometry.n_pt);
    for (Eigen::Index i = 0; i < geometry.n_conf; ++i)
        for (Eigen::Index j = 0; j <= i; ++j) {
            distances.setZero();
            for (Eigen::Index f = 0;
                 f < static_cast<Eigen::Index>(geometry.pairs.size()); ++f) {
                const auto type =
                    geometry.pairs[static_cast<std::size_t>(f)].type;
                const double delta = geometry.q(i, f) - geometry.q(j, f);
                distances(type) += weights.inverse_square(type) * delta * delta;
            }
            const double exponent = -distances.sum();
            std::fprintf(stderr,
                         "[map-kernel] i=%lld j=%lld exponent=%a value=%a\n",
                         static_cast<long long>(i), static_cast<long long>(j),
                         exponent, weights.magnitude * numerics::exp(exponent));
        }
}
}  // namespace

void GaussianProcessRegression::evaluateEnergyAndGradient(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
    EnergyAndGradient& energy_and_gradient)
{
    if (detail::rejectInvalidHyperparameters(w, energy_and_gradient)) {
        rememberMarginalLikelihood(energy_and_gradient.energy);
        return;
    }
    if (hyperparameter_objective_mode_ ==
        HyperparameterObjectiveMode::LOCAL_LOO) {
        // Neighborhood LOO needs neither the full-training geometry cache
        // nor the HS-SVD backend (each held-out geometry gets its own
        // small dense solve), so it bypasses the geometry auto-build
        // below entirely. The geometry argument is unused (see the
        // declaration in GaussianProcessRegression.h).
        const TrainingKernelGeometry unused_geometry;
        evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
            w, unused_geometry, x, x_ind, y, energy_and_gradient);
        rememberMarginalLikelihood(energy_and_gradient.energy);
        return;
    }
    ++PhaseTimers::objective_count;
    ScopedPhaseTimer objective_timer(PhaseTimers::objective_seconds);
    PhaseTimers::objective_rows += x.rows();
    PhaseTimers::objective_channels += y.size();
    if (use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
        hyperparameterEnergyIsGaussian() &&
        hyperparameter_objective_mode_ != HyperparameterObjectiveMode::LOO) {
        // The block geometry does not depend on theta: one build serves
        // every evaluation of the fit (16_oxirane: 31 evaluations per
        // refit each rebuilt and streamed the 3403 blocks of the same ten
        // configurations, 0.5 s each).
        if (const TrainingKernelGeometry* geom = fitGeometryFor(x, x_ind)) {
            evaluateEnergyAndGradientFromGeometry(w, *geom, x, x_ind, y,
                                                  energy_and_gradient);
            rememberMarginalLikelihood(energy_and_gradient.energy);
            return;
        }
    }

    setParameters(w);

    energy_and_gradient.energy = evaluateEnergy(x, x_ind, y);

    if (!std::isfinite(energy_and_gradient.energy)) {
        if (report_level >= 1) {
            log_man << "Energy is not finite; skipping gradient "
                       "evaluation.\n";
        }
        // When energy is non-finite, fall back to a sized zero gradient.
        // setConstant(NaN) cascades through SCG's evaluate_penalized retry
        // loop and corrupts the next iteration's gamma = (p.dot(r_new - r))
        // / sigma step. A finite NLML near zero is a real stationary
        // candidate only when its gradient says so: the data term
        // 1/2 log|2 pi K| crosses zero at a positive noise or amplitude
        // derivative.
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
    } else {
        evaluateGradient(x, x_ind, y, energy_and_gradient.gradient);
    }
    rememberMarginalLikelihood(energy_and_gradient.energy);
}

void GaussianProcessRegression::evaluateEnergyAndGradientLocal(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
    EnergyAndGradient& energy_and_gradient)
{
    if (detail::rejectInvalidHyperparameters(w, energy_and_gradient)) return;
    // Local-only NLML + gradient evaluator. Uses Eigen LLT on a stack-
    // local copy of the training kernel; never enters the ScaLAPACK
    // collective Cholesky path and never mutates rigid_deflation_. Required
    // by the SVGD particle oracle distributed across MPI ranks: each rank
    // holds a different theta_k and a collective Cholesky would either
    // deadlock or feed different matrices into the same global call.
    const detail::RigidDeflationState no_deflation;
    setParameters(w);

    const Eigen::Index n = x.rows();

    // Build the training kernel matrix on this rank only:
    // serial_per_rank=true skips the round-robin block distribution
    // and the MPI_Reduce that the default assembly fires. Required by
    // the SVGD per-rank oracle (each rank holds a different theta_k;
    // a collective would deadlock on mismatched matrices).
    EigenMatrix C_local;
    TrainingKernelGeometry geometry;
    const TrainingKernelGeometry* gradient_geometry = nullptr;
    if (use_training_geometry_handle_ &&
        // Objective values share the reusable fit's derivative arithmetic;
        // retaining geometry changes its storage, not its kernel values.
        prepareTrainingKernelGeometry(x, x_ind, geometry, /*reused=*/true) &&
        evaluateTrainingCovarianceMatrixFromGeometry(
            geometry, x, x_ind, C_local, /*serial_per_rank=*/true,
            /*include_constant=*/false)) {
        // Alpha and inverse entries use the original observation channels;
        // the full geometry has the same ordering on every particle rank.
        // Its derivative tensors serve both assembly and this gradient.
        gradient_geometry = &geometry;
    } else {
        evaluateTrainingCovarianceMatrix(x, x_ind, C_local,
                                         /*serial_per_rank=*/true,
                                         /*include_constant=*/false);
    }
    prepareTrainingPermutationLocal(x_ind);
    Eigen::VectorXd constant_update =
        detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind);
    EigenMatrix C_factor = C_local;
    Eigen::VectorXd y_factor = y;
    if (hasTrainingPermutation()) {
        C_factor = gpr::permuteSymmetricMatrix(C_factor, training_permutation_);
        y_factor = permuteTrainingVector(y_factor);
        constant_update = permuteTrainingVector(constant_update);
    }
    if (jitter_sigma2 > 0.0) C_factor.diagonal().array() += jitter_sigma2;
    Eigen::VectorXd uDdim_local;
    extractUniqueIndices(x_ind, uDdim_local);

    Eigen::VectorXd alpha_local;
    Eigen::VectorXd alpha_factor;
    Eigen::VectorXd b_local;
    double log_det = 0.0;
    bool factorise_ok = true;

    Eigen::LLT<EigenMatrix> llt(C_factor);
    EigenMatrix matrix_llt;
    if (llt.info() == Eigen::Success) matrix_llt = llt.matrixL();
    factorise_ok = llt.info() == Eigen::Success &&
                   linalg::rank_one_update_lower(matrix_llt, constant_update);
    if (factorise_ok) {
        const auto lower = matrix_llt.template triangularView<Eigen::Lower>();
        b_local = lower.solve(y_factor);
        alpha_factor = lower.adjoint().solve(b_local);
        log_det = matrix_llt.diagonal().array().log().sum();
        if (hasTrainingPermutation()) {
            alpha_local =
                gpr::unpermuteVector(alpha_factor, training_permutation_);
        } else {
            alpha_local = alpha_factor;
        }
        // cond(K) ~ (max |L_ii| / min |L_ii|)^2 from this factor, and
        // max|alpha|, the same running maxima the SCG solve records.
        noteScgNlmlConditioning(matrix_llt, alpha_local);
    }

    if (!factorise_ok) {
        // Non-PD kernel -- fall back to NaN energy + zero gradient,
        // mirroring the distributed evaluator's failure path so SVGD
        // (and other consumers) treat both backends identically.
        energy_and_gradient.energy = std::numeric_limits<double>::quiet_NaN();
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
        return;
    }

    // log marginal likelihood: 0.5 n log(2 pi) + sum(log diag(L))
    //                          + 0.5 ||L^{-1} y||^2 - log p(theta).
    const double e_data =
        0.5 * static_cast<double>(n) * numerics::log(2.0 * M_PI) + log_det +
        0.5 * b_local.squaredNorm();
    double e_prior = 0.0;
    if (const_cov_fun) e_prior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) e_prior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) e_prior -= lik_gaussian->evaluateLogPrior();

    const double energy = e_data + e_prior;
    energy_and_gradient.energy = energy;

    if (!std::isfinite(energy)) {
        // Mirror evaluateEnergyAndGradient: SCG's evaluate_penalized
        // retry loop expects a sized zero gradient (not NaN) when the
        // objective is not finite. A finite value inside an ulp of zero
        // still has a derivative.
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
        return;
    }

    // Gradient w.r.t. hyperparameters. The quadratic term is alpha alpha^T.
    // The trace solves against each dK instead of forming K^{-1}.
    FieldMatrixd gdata;
    FieldMatrixd gprior;
    const EigenMatrix no_inverse;
    calculateGradientWithCovFunc(x, x_ind, uDdim_local, alpha_local, no_inverse,
                                 *const_cov_fun, gdata, gprior,
                                 /*serial_per_rank=*/true, gradient_geometry,
                                 &matrix_llt, &no_deflation);
    calculateGradientWithCovFunc(x, x_ind, uDdim_local, alpha_local, no_inverse,
                                 *sexpat_cov_func, gdata, gprior,
                                 /*serial_per_rank=*/true, gradient_geometry,
                                 &matrix_llt, &no_deflation);

    FieldMatrixd gprior_lik;
    if (lik_gaussian) lik_gaussian->evaluateLogPriorGradient(gprior_lik);
    if (gprior_lik.size() != 0) {
        gprior_lik *= -1.;
        gpr::field::appendRows(gprior, gprior_lik);
    }

    // matrix_llt is this rank's Eigen LLT. The noise trace has to stay
    // on that dense factor. A collective trace_inverse would write it
    // over the shared distributed factor cache.
    appendLikelihoodNoiseGradient(alpha_local, no_inverse, matrix_llt,
                                  /*use_solve_based_trace=*/true, gdata, gprior,
                                  &no_deflation);

    if (gprior.size() != 0) {
        if (energy_and_gradient.gradient.rows() != gprior.size()) {
            energy_and_gradient.gradient.resize(gprior.size());
        }
        energy_and_gradient.gradient =
            Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
            Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());
    } else {
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
    }
}

double GaussianProcessRegression::evaluateEnergy(const Eigen::VectorXd& w,
                                                 const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y)
{
    if (!detail::logParametersAreRepresentable(w)) {
        return std::numeric_limits<double>::infinity();
    }
    if (hyperparameter_objective_mode_ ==
        HyperparameterObjectiveMode::LOCAL_LOO) {
        return evaluateLocalNeighborhoodLooEnergy(w, x, x_ind, y);
    }
    if (use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
        hyperparameterEnergyIsGaussian() &&
        hyperparameter_objective_mode_ != HyperparameterObjectiveMode::LOO) {
        if (const TrainingKernelGeometry* geom = fitGeometryFor(x, x_ind)) {
            const double energy =
                evaluateEnergyFromGeometry(w, *geom, x, x_ind, y);
            if (std::isfinite(energy)) last_objective_theta_ = w;
            return energy;
        }
    }

    setParameters(w);
    const double energy = evaluateEnergy(x, x_ind, y);
    if (std::isfinite(energy)) last_objective_theta_ = w;
    return energy;
}

bool GaussianProcessRegression::evaluateGradientAfterEnergy(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
    Eigen::VectorXd& gradient)
{
    if (hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO ||
        hyperparameter_objective_mode_ ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
        return false;
    }
    if (last_objective_theta_.size() != w.size() ||
        last_objective_theta_ != w || !is_decomposed_succesfully ||
        !is_training_cov_matrix_evaluated || y.size() != x.rows()) {
        return false;
    }
#ifndef GPR_LINALG_SCALAPACK
#ifdef GPR_LINALG_KOKKOS
    if (!hasDevicePosterior())
#endif
        if (L.rows() != activeFactorOrder(y.size()) ||
            L.cols() != activeFactorOrder(y.size()))
            return false;
#endif
    gradient.resize(w.size());
    evaluateGradient(x, x_ind, y, gradient);
    return gradient.size() == w.size() && gradient.allFinite();
}

double GaussianProcessRegression::evaluateEnergy(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y)
{
#ifdef GPR_LINALG_KOKKOS
    if (canUseDevicePosterior() && x.rows() != 0)
        noteObjectiveFrameBorrowedFactor();
    if (const auto value = conditionDevicePosterior(x, x_ind, y))
        return unregularized_marginal_likelihood_
                   ? *value
                   : *value - const_cov_fun->calculateLogPrior() -
                         sexpat_cov_func->calculateLogPrior() -
                         lik_gaussian->evaluateLogPrior();
#endif
    // Precomputed-geometry objective fast path, kept behind this virtual so a
    // subclass that overrides evaluateEnergy intercepts it.
    // active_training_geom_ and active_training_w_ are set by the geometry
    // objective entry points around their virtual call (and cleared right
    // after).
    if (active_training_geom_ != nullptr && active_training_w_ != nullptr) {
        const TrainingKernelGeometry* geom = active_training_geom_;
        const Eigen::VectorXd* w = active_training_w_;
        active_training_geom_ = nullptr;
        active_training_w_ = nullptr;
        return evaluateEnergyFromGeometry(*w, *geom, x, x_ind, y);
    }
    const bool profile_energy_split = profile_energy_split_;
    auto reduce_max_seconds = [&](const double local_seconds) {
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (!mpi_up) return local_seconds;

        int nprocs = 1;
        MPI_Comm_size(mpiContext().comm, &nprocs);
        if (nprocs == 1) return local_seconds;

        const double send_seconds = local_seconds;
        double global_seconds = 0.0;
        MPI_Allreduce(&send_seconds, &global_seconds, 1, MPI_DOUBLE, MPI_MAX,
                      mpiContext().comm);
        return global_seconds;
#else
        return local_seconds;
#endif
    };
    auto elapsed_seconds =
        [&](const std::chrono::steady_clock::time_point& start) {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

    Index_t n = (Index_t)x.rows();
    double zc = 0., edata = 0., eprior = 0.;
    double energy = 0.;

    const auto decompose_start = std::chrono::steady_clock::now();
    is_decomposed_succesfully = decomposeCovarianceMatrix(x, x_ind);
    const double decompose_seconds =
        profile_energy_split
            ? reduce_max_seconds(elapsed_seconds(decompose_start))
            : 0.0;

    // Test if the matrix is positive definite
    if (!is_decomposed_succesfully) {
        if (report_level >= 1)
            log_man << "Warning! Matrix L is not positive definite\n";
        energy = std::numeric_limits<double>::quiet_NaN();
        ;
    } else {
        const auto posterior_start = std::chrono::steady_clock::now();
        calculateMeanPrediction(y);

        zc = trainingSolver().halfLogDeterminant();
        const Index_t n_eff = rigid_deflation_.isActiveForFullOrder(n)
                                  ? rigid_deflation_.deflated_rows
                                  : n;
        edata = 0.5 * n_eff * numerics::log(2 * M_PI) + zc +
                0.5 * b.dot(b);  // Line 7, zc should be negative
        if (rigid_deflation_.isActiveForFullOrder(n)) {
            edata += rigid_deflation_.nlmlPenalty();
        }

        // Evaluate the prior contribution to the error from covariance
        // functions
#ifndef NDEBUG
        gpr::assertMsg(const_cov_fun != nullptr,
                       "Object of Gausian likelihood is not allocated!");
        gpr::assertMsg(sexpat_cov_func != nullptr,
                       "Object of Gausian likelihood is not allocated!");
#endif

        eprior -= const_cov_fun->calculateLogPrior();

        eprior -= sexpat_cov_func->calculateLogPrior();

        // Evaluate the prior contribution to the error from Gaussian likelihood
        eprior -= lik_gaussian->evaluateLogPrior();

        energy = edata + eprior;
        const double posterior_seconds =
            profile_energy_split
                ? reduce_max_seconds(elapsed_seconds(posterior_start))
                : 0.0;
        if (profile_energy_split) {
            recordEnergyProfileSplit(0.0, decompose_seconds, posterior_seconds);
        }
    }

    if (profile_energy_split && !is_decomposed_succesfully) {
        recordEnergyProfileSplit(0.0, decompose_seconds, 0.0);
    }
    //    std::cout << "\n in evaluateEnergy(): \n" << y << "\n\n";
    return energy;
}

bool GaussianProcessRegression::ensureHssvdObjectiveTraceBasis() const
{
    if (!hssvdObjectiveStampMatches()) return false;
    if (hssvd_objective_trace_basis_.size() > 0) return true;
    const Eigen::Index n_obs = hssvd_objective_alpha_.size();
#ifdef GPR_LINALG_SCALAPACK
    if (n_obs > 0 &&
        scalapack_state_->hssvd_objective_pending_descriptor[2] == n_obs) {
        EigenMatrix lower = backend().distributed().gather(
            scalapack_state_->hssvd_objective_pending_owned.data(),
            scalapack_state_->hssvd_objective_pending_descriptor.data(),
            static_cast<int>(n_obs), static_cast<int>(n_obs));
        hssvd_objective_pending_covariance_ =
            lower.selfadjointView<Eigen::Lower>();
        std::vector<double>().swap(
            scalapack_state_->hssvd_objective_pending_owned);
        scalapack_state_->hssvd_objective_pending_descriptor.fill(0);
    }
#endif
    if (n_obs == 0 || hssvd_objective_pending_covariance_.rows() != n_obs ||
        hssvd_objective_pending_covariance_.cols() != n_obs ||
        !(hssvd_objective_pending_noise_ > 0.0)) {
        return false;
    }
    StableBasisND basis(backend_context_);
    if (!hssvd_objective_pending_lapack_rrr_ ||
        !basis.factorizeNoisyKernelLapackRrr(
            hssvd_objective_pending_covariance_,
            hssvd_objective_pending_noise_)) {
        basis.factorizeNoisyKernel(hssvd_objective_pending_covariance_,
                                   hssvd_objective_pending_noise_);
    }
    const EigenMatrix& Q = basis.leftSingularVectors();
    const Eigen::ArrayXd mu = basis.noisyEigenvalues().array();
    if (basis.numObs() != n_obs || Q.cols() != mu.size() || !Q.allFinite() ||
        !mu.isFinite().all() || !(mu > 0.0).all()) {
        return false;
    }
    const Eigen::VectorXd shrink =
        (1.0 - hssvd_objective_pending_noise_ / mu).matrix();
    const EigenMatrix weighted = Q * shrink.asDiagonal();
    const bool permuted =
        static_cast<Eigen::Index>(
            hssvd_objective_pending_permutation_.perm.size()) == n_obs;
    hssvd_objective_trace_basis_ =
        permuted
            ? gpr::unpermuteMatrixRows(Q, hssvd_objective_pending_permutation_)
            : Q;
    hssvd_objective_trace_weighted_basis_ =
        permuted ? gpr::unpermuteMatrixRows(
                       weighted, hssvd_objective_pending_permutation_)
                 : weighted;
    clearHssvdPendingCovariance();
    return true;
}

double GaussianProcessRegression::evaluateEnergyFromGeometry(
    const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y)
{
    if (!detail::logParametersAreRepresentable(w)) {
        return std::numeric_limits<double>::infinity();
    }
    const auto energy_start = std::chrono::steady_clock::now();
    const double solve0 = linalg::teamSolveWallSeconds();
    const double factor0 = linalg::teamFactorWallSeconds();
    const double eigen0 = PhaseTimers::eigensolve_seconds;
    const double kernel0 = PhaseTimers::assembly_seconds;
    const double curvature0 = PhaseTimers::curvature_seconds;
    struct ExclusiveEnergy {
        std::chrono::steady_clock::time_point start;
        double solve0, factor0, eigen0, kernel0, curvature0;
        ~ExclusiveEnergy()
        {
            const double wall = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
            const double nested = (linalg::teamSolveWallSeconds() - solve0) +
                                  (linalg::teamFactorWallSeconds() - factor0) +
                                  (PhaseTimers::eigensolve_seconds - eigen0) +
                                  (PhaseTimers::assembly_seconds - kernel0) +
                                  (PhaseTimers::curvature_seconds - curvature0);
            PhaseTimers::energy_seconds += std::max(0.0, wall - nested);
        }
    } exclusive_energy{energy_start, solve0,  factor0,
                       eigen0,       kernel0, curvature0};
    // Objective evaluations replace the cached factor independently of the
    // fitted posterior. Its append signature cannot describe that factor.
#ifdef GPR_LINALG_SCALAPACK
    scalapack_state_->distributed_factor_signature.valid = false;
#endif
    serial_factor_signature_.valid = false;
    serial_factor_signature_.predictive = false;
    setParameters(w);
    // This evaluation replaces the cached factor independently of the
    // fitted posterior. The frame records the borrow so leave can drop it.
    noteObjectiveFrameBorrowedFactor();
#ifdef GPR_LINALG_KOKKOS
    if (hasDevicePosterior() && canUseDevicePosterior()) {
        const double energy = evaluateEnergy(x, x_ind, y);
        if (std::isfinite(energy)) last_objective_theta_ = w;
        return energy;
    }
#endif
    hssvd_objective_basis_valid_ = false;
    clearHssvdPendingCovariance();
    hssvd_objective_alpha_.resize(0);
    hssvd_objective_trace_basis_.resize(0, 0);
    hssvd_objective_trace_weighted_basis_.resize(0, 0);
    hssvd_objective_trace_inv_noise_ = 0.0;
    hssvd_objective_trace_direct_inverse_ = false;
    hssvd_objective_trace_via_cholesky_ = false;
    hssvd_trace_basis_ = nullptr;
    hssvd_trace_weighted_basis_ = nullptr;
    hssvd_trace_inv_noise_ = 0.0;
    hssvd_trace_direct_inverse_ = false;
    const bool profile_energy_split = profile_energy_split_;
    auto reduce_max_seconds = [&](const double local_seconds) {
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (!mpi_up) return local_seconds;

        int nprocs = 1;
        MPI_Comm_size(mpiContext().comm, &nprocs);
        if (nprocs == 1) return local_seconds;

        const double send_seconds = local_seconds;
        double global_seconds = 0.0;
        MPI_Allreduce(&send_seconds, &global_seconds, 1, MPI_DOUBLE, MPI_MAX,
                      mpiContext().comm);
        return global_seconds;
#else
        return local_seconds;
#endif
    };
    auto elapsed_seconds =
        [&](const std::chrono::steady_clock::time_point& start) {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

    // Geometry-driven training-cov assembly. Same algebraic K(theta) as
    // evaluateTrainingCovarianceMatrix, but the per-block geometric work
    // (dist_at + per-pair derivatives) was paid once in
    // prepareTrainingKernelGeometry and is just elementwise-applied here.
    const auto covariance_start = std::chrono::steady_clock::now();
    prepareTrainingPermutation(x_ind);
    rigid_deflation_.reset();
    rigid_deflation_diag_ = RigidDeflationDiagnostic{};
    Eigen::VectorXd constant_update = permuteTrainingVector(
        detail::constantCovarianceUpdate(const_cov_fun.get(), x_ind));
    bool distributed_covariance = false;
    bool covariance_valid = true;
    if (use_rigid_null_deflation_) {
        detail::validateRigidNullDeflationConfiguration(true,
                                                        principled_nugget_);
    }
#ifdef GPR_LINALG_SCALAPACK
    std::vector<double> covariance_owned;
    int covariance_descriptor[9];
    if ((!use_hssvd_backend_ || use_hssvd_objective_contractions_) &&
        !use_correction_) {
        const auto status = assembleTrainingCovarianceDistributedFromGeometry(
            geom, x, x_ind, covariance_owned, covariance_descriptor);
        covariance_valid = status != DistributedCovarianceStatus::Invalid;
        distributed_covariance =
            status == DistributedCovarianceStatus::Assembled;
    }
#endif
    const bool can_attempt_deflation =
        use_rigid_null_deflation_ && supportsRigidNullDeflation() &&
        sexpat_cov_func != nullptr && lik_gaussian != nullptr &&
        !sexpat_cov_func->usesManifoldChart() &&
        !sexpat_cov_func->usesGeodesicHeatKernel() && !principled_nugget_;
    const bool placed =
        covariance_valid && !distributed_covariance &&
        evaluateTrainingCovarianceInFactorOrderFromGeometry(
            geom, x, x_ind, C, /*include_noise=*/!can_attempt_deflation);
    if (!covariance_valid || (!distributed_covariance && !placed &&
                              !evaluateTrainingCovarianceMatrixFromGeometry(
                                  geom, x, x_ind, C, /*serial_per_rank=*/false,
                                  /*include_constant=*/false,
                                  /*include_noise=*/!can_attempt_deflation))) {
        if (profile_energy_split) {
            const double covariance_seconds =
                reduce_max_seconds(elapsed_seconds(covariance_start));
            recordEnergyProfileSplit(covariance_seconds, 0.0, 0.0);
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    Eigen::VectorXd factor_constant = constant_update;
    if (distributed_covariance) {
        C.resize(0, 0);
    } else {
        if (!placed && hasTrainingPermutation())
            C = gpr::permuteSymmetricMatrix(C, training_permutation_);
        if (!can_attempt_deflation) {
            if (jitter_sigma2 > 0.) C.diagonal().array() += jitter_sigma2;
            if (use_correction_) {
                const double K_sum =
                    C.diagonal().sum() + constant_update.squaredNorm();
                const Eigen::Index n_ind = C.rows();
                const double denom =
                    1.0 / correction_eps_ - static_cast<double>(n_ind * n_ind);
                if (std::abs(denom) > 1e-30) {
                    const double corr = K_sum * K_sum / denom;
                    C.diagonal().array() += corr;
                }
            }
            const EigenMatrix x_ordered =
                hasTrainingPermutation() ? permuteTrainingRows(x) : x;
            const Eigen::VectorXd ind_ordered = permuteTrainingVector(x_ind);
            const Eigen::VectorXd noise_ordered =
                lik_gaussian != nullptr
                    ? lik_gaussian->evaluateTrainingVariance(x_ordered)
                    : Eigen::VectorXd::Zero(x_ordered.rows());
            Eigen::VectorXd unused_constant;
            (void)detail::prepareRigidDeflationState(
                use_rigid_null_deflation_, /*factor_order=*/true, atoms_config,
                x_ordered, ind_ordered, noise_ordered, jitter_sigma2,
                /*unsupported_kernel_or_likelihood=*/true, rigid_deflation_,
                rigid_deflation_diag_);
            rigid_deflation_.reset();
            factor_constant = constant_update;
        } else {
            const EigenMatrix x_ordered =
                hasTrainingPermutation() ? permuteTrainingRows(x) : x;
            const Eigen::VectorXd ind_ordered = permuteTrainingVector(x_ind);
            const Eigen::VectorXd noise_ordered =
                lik_gaussian != nullptr
                    ? lik_gaussian->evaluateTrainingVariance(x_ordered)
                    : Eigen::VectorXd::Zero(x_ordered.rows());
            double corr = 0.0;
            if (use_correction_) {
                const double K_sum =
                    C.diagonal().sum() + noise_ordered.sum() +
                    static_cast<double>(C.rows()) * jitter_sigma2 +
                    constant_update.squaredNorm();
                const Eigen::Index n_ind = C.rows();
                const double denom =
                    1.0 / correction_eps_ - static_cast<double>(n_ind * n_ind);
                if (std::abs(denom) > 1e-30) corr = K_sum * K_sum / denom;
            }
            const double extra_uniform = jitter_sigma2 + corr;
            const bool maybe_krylov =
                !use_hssvd_backend_ &&
                (objective_backend_override_ == ObjectiveBackend::Krylov ||
                 (objective_backend_override_ == ObjectiveBackend::Auto &&
                  krylov_objective_.plan.order == C.rows() &&
                  krylov_objective_.plan.krylov));
            if (maybe_krylov ||
                !tryDeflateFactorSignalCovariance(
                    x_ordered, ind_ordered, noise_ordered, extra_uniform, C,
                    constant_update, factor_constant, /*factor_order=*/true)) {
                C.diagonal() += noise_ordered;
                if (extra_uniform != 0.0) C.diagonal().array() += extra_uniform;
                factor_constant = constant_update;
            }
        }
    }
    const double covariance_seconds =
        profile_energy_split
            ? reduce_max_seconds(elapsed_seconds(covariance_start))
            : 0.0;

    const bool trace_dense_fit = report_level >= 3 && mpiContext().nprocs == 1;
    std::uint64_t covariance_fingerprint = 0;
    if (trace_dense_fit) {
        traceFitKernelArguments(geom.pair_local,
                                sexpat_cov_func->combineParameters());
#ifdef GPR_LINALG_SCALAPACK
        if (distributed_covariance)
            covariance_fingerprint = fitComponentFingerprint(
                covariance_owned.data(), covariance_owned.size());
        else
#endif
            covariance_fingerprint =
                fitComponentFingerprint(C.data(), C.size());
    }

    if (use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
        !use_correction_ &&
        (distributed_covariance ||
         (C.rows() == C.cols() && C.rows() == activeFactorOrder(y.size())))) {
        const double total_sigma2 =
            (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
        if (total_sigma2 > 0.0) {
            const auto hssvd_start = std::chrono::steady_clock::now();

            // The objective and gradient share the Cholesky reduction of C.
            // The diagnostic eigenbasis is materialized only on request.
#ifdef GPR_LINALG_SCALAPACK
            auto& st_obj = backend().distributed();
            st_obj.invalidate_L();
            st_obj.invalidate_inv();
            scalapack_state_->training_cholesky_is_distributed = false;
#endif
            // Retain diagnostic input in the same distributed layout as
            // the factor. Normal objective and gradient calls need no gather.
#ifdef GPR_LINALG_SCALAPACK
            std::vector<double> pending_owned;
            if (distributed_covariance) pending_owned = covariance_owned;
#endif
            const bool chol_ok =
#ifdef GPR_LINALG_SCALAPACK
                (distributed_covariance
                     ? backend().cholesky_distributed(
                           std::move(covariance_owned), covariance_descriptor,
                           static_cast<int>(x.rows()), L)
                     : backend().cholesky(C, L)) &&
                backend().cholesky_rank_update(L, factor_constant);
#else
                linalg::linop::DenseCholeskySolver::factorize(
                    backend(), C, factor_constant, L);
#endif
#ifdef GPR_LINALG_KOKKOS
            // Host versus device retention is decided in
            // retainTrainingCholeskyFactor. A failed factor must release the
            // device posterior as well: clearing only the resident pointer
            // leaves hasTrainingCholeskyFactor to dereference it.
            if (chol_ok)
                retainTrainingCholeskyFactor();
            else
                releaseTrainingKokkosFactor();
#endif
            double obj_cnorm = (report_level >= 3) ? C.norm() : 0.0;
#ifdef GPR_LINALG_SCALAPACK
            if (distributed_covariance && report_level >= 3) {
                double norm_squared = 0.0;
                const int order = static_cast<int>(x.rows());
                for (int col = 0; col < st_obj.local_cols(order); ++col) {
                    const int j = st_obj.global_index_for_local(
                        col, st_obj.block_size(), st_obj.mycol(),
                        st_obj.npcol());
                    for (int row = 0; row < st_obj.local_rows(order); ++row) {
                        const int i = st_obj.global_index_for_local(
                            row, st_obj.block_size(), st_obj.myrow(),
                            st_obj.nprow());
                        if (i < j) continue;
                        const double value =
                            pending_owned[row + static_cast<std::size_t>(col) *
                                                    covariance_descriptor[8]];
                        norm_squared += (i == j ? 1.0 : 2.0) * value * value;
                    }
                }
                backend().ordered_sum_bcast(&norm_squared, 1);
                obj_cnorm = std::sqrt(norm_squared);
            }
#endif
            if (chol_ok) {
                const bool permuted_factor_layout =
                    hasTrainingPermutation() &&
                    static_cast<Eigen::Index>(
                        training_permutation_.perm.size()) == y.size();
                const Eigen::VectorXd y_factor =
                    permuted_factor_layout ? permuteTrainingVector(y) : y;
                const bool deflated_obj =
                    rigid_deflation_.isActiveForFullOrder(y_factor.size());
                if (deflated_obj) {
                    rigid_deflation_.updateTargetStats(y_factor);
                }
                // b = L^{-1} y, alpha = L^{-T} b, logdet = 2 sum log diag(L);
                // identical reduction to the Cholesky-backend objective.
                const auto solver = trainingSolver();
                const Eigen::VectorXd b_obj = solver.whiten(
                    deflated_obj ? rigid_deflation_.projectVector(y_factor)
                                 : y_factor);
                Eigen::VectorXd alpha_factor = solver.unwhiten(b_obj);
                if (deflated_obj) {
                    alpha_factor =
                        rigid_deflation_.liftVectorZeroRigid(alpha_factor);
                }
                const Eigen::VectorXd alpha =
                    permuted_factor_layout
                        ? gpr::unpermuteVector(alpha_factor,
                                               training_permutation_)
                        : alpha_factor;
                const double quad = b_obj.dot(b_obj);
                const double logdet = solver.logDeterminant();
                if (alpha.size() == y.size() && std::isfinite(logdet) &&
                    alpha.allFinite()) {
#ifdef GPR_LINALG_SCALAPACK
                    if (distributed_covariance) {
                        const int order = static_cast<int>(x.rows());
                        for (int col = 0; col < st_obj.local_cols(order);
                             ++col) {
                            const int j = st_obj.global_index_for_local(
                                col, st_obj.block_size(), st_obj.mycol(),
                                st_obj.npcol());
                            for (int row = 0; row < st_obj.local_rows(order);
                                 ++row) {
                                const int i = st_obj.global_index_for_local(
                                    row, st_obj.block_size(), st_obj.myrow(),
                                    st_obj.nprow());
                                if (i >= j)
                                    pending_owned
                                        [row + static_cast<std::size_t>(col) *
                                                   covariance_descriptor[8]] +=
                                        constant_update(i) * constant_update(j);
                            }
                        }
                        scalapack_state_->hssvd_objective_pending_owned =
                            std::move(pending_owned);
                        std::copy_n(
                            covariance_descriptor, 9,
                            scalapack_state_->hssvd_objective_pending_descriptor
                                .begin());
                    } else
#endif
                        if (!deflated_obj) {
                        C.noalias() +=
                            constant_update * constant_update.transpose();
                        hssvd_objective_pending_covariance_ = std::move(C);
                    } else {
                        clearHssvdPendingCovariance();
                    }
                    hssvd_objective_pending_permutation_ =
                        permuted_factor_layout ? training_permutation_
                                               : StructuredPermutation{};
                    hssvd_objective_pending_noise_ = total_sigma2;
                    hssvd_objective_pending_lapack_rrr_ =
                        hssvd_dual_lapack_rrr_;
                    hssvd_objective_alpha_ = alpha;
                    hssvd_objective_trace_inv_noise_ = 1.0 / total_sigma2;
                    hssvd_objective_trace_direct_inverse_ = false;
                    hssvd_objective_basis_valid_ = true;
                    stampHssvdObjective();
                    // Drive the gradient trace from the cached Cholesky factor.
                    hssvd_objective_trace_via_cholesky_ = true;
                    b = b_obj;
                    recordHyperparameterDataTerm(static_cast<double>(y.size()),
                                                 quad);
                    is_training_cov_matrix_evaluated = true;
#ifdef GPR_LINALG_SCALAPACK
                    if (chol_ok) {
                        C.resize(0, 0);
                        st_obj.claim_cached_L(this);
                        scalapack_state_->training_cholesky_is_distributed =
                            true;
                    }
#else
                    C.resize(0, 0);
#endif
                    is_decomposed_succesfully = true;

                    const Index_t n = deflated_obj
                                          ? static_cast<Index_t>(
                                                rigid_deflation_.deflated_rows)
                                          : static_cast<Index_t>(x.rows());
                    if (report_level >= 3) {
                        static int obj_dbg = 0;
                        if (obj_dbg++ < 14) {
                            int rk = 0;
                            int np = 1;
#ifdef GPR_LINALG_SCALAPACK
                            int mpi_initialized = 0;
                            MPI_Initialized(&mpi_initialized);
                            if (mpi_initialized) {
                                MPI_Comm_rank(mpiContext().comm, &rk);
                                MPI_Comm_size(mpiContext().comm, &np);
                            }
#endif
                            if (rk == 0)
                                std::fprintf(
                                    stderr,
                                    "[OBJ] np=%d n=%lld ynorm=%.17g "
                                    "Cnorm=%.17g logdet=%.17g quad=%.17g\n",
                                    np, (long long)n, y.norm(), obj_cnorm,
                                    logdet, quad);
                        }
                    }
                    const double edata =
                        0.5 * static_cast<double>(n) *
                            numerics::log(2.0 * M_PI) +
                        0.5 * logdet + 0.5 * quad +
                        (deflated_obj ? rigid_deflation_.nlmlPenalty() : 0.0);
                    double eprior = 0.0;
                    if (const_cov_fun) {
                        eprior -= const_cov_fun->calculateLogPrior();
                    }
                    if (sexpat_cov_func)
                        eprior -= sexpat_cov_func->calculateLogPrior();
                    if (lik_gaussian) {
                        eprior -= lik_gaussian->evaluateLogPrior();
                    }
                    if (profile_energy_split) {
                        const double hssvd_seconds =
                            reduce_max_seconds(elapsed_seconds(hssvd_start));
                        recordEnergyProfileSplit(covariance_seconds,
                                                 hssvd_seconds, 0.0);
                    }
                    return edata + eprior;
                }
            }
#ifdef GPR_LINALG_SCALAPACK
            if (distributed_covariance)
                covariance_owned = std::move(pending_owned);
#endif
        }
    }

    krylov_objective_.solver.reset();
    krylov_objective_.covariance.reset();
#ifndef GPR_LINALG_SCALAPACK
    if (const auto krylov_data =
            evaluateKrylovObjective(constant_update, x, y)) {
        double eprior = 0.0;
        if (const_cov_fun) eprior -= const_cov_fun->calculateLogPrior();
        if (sexpat_cov_func) eprior -= sexpat_cov_func->calculateLogPrior();
        if (lik_gaussian) eprior -= lik_gaussian->evaluateLogPrior();
        is_training_cov_matrix_evaluated = true;
        return *krylov_data + eprior;
    }
#endif
    const auto cholesky_start = std::chrono::steady_clock::now();
#ifdef GPR_LINALG_SCALAPACK
    auto& st = backend().distributed();
    st.invalidate_L();
    st.invalidate_inv();
    scalapack_state_->training_cholesky_is_distributed = false;
    is_decomposed_succesfully =
        (distributed_covariance
             ? backend().cholesky_distributed(std::move(covariance_owned),
                                              covariance_descriptor,
                                              static_cast<int>(x.rows()), L)
             : backend().cholesky(C, L)) &&
        backend().cholesky_rank_update(L, factor_constant);
#else
    is_decomposed_succesfully = linalg::linop::DenseCholeskySolver::factorize(
        backend(), C, factor_constant, L);
#endif
#ifdef GPR_LINALG_KOKKOS
    if (is_decomposed_succesfully)
        retainTrainingCholeskyFactor();
    else
        releaseTrainingKokkosFactor();
#endif
    if (is_decomposed_succesfully && !distributed_covariance)
        C.noalias() += factor_constant * factor_constant.transpose();
#ifdef GPR_LINALG_SCALAPACK
    if (is_decomposed_succesfully) {
        C.resize(0, 0);
        st.claim_cached_L(this);
        scalapack_state_->training_cholesky_is_distributed = true;
    }
#endif
    if (!is_decomposed_succesfully) {
#ifdef GPR_LINALG_SCALAPACK
        scalapack_state_->training_cholesky_is_distributed = false;
#endif
        if (profile_energy_split) {
            const double cholesky_seconds =
                reduce_max_seconds(elapsed_seconds(cholesky_start));
            recordEnergyProfileSplit(covariance_seconds, cholesky_seconds, 0.0);
        }
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double cholesky_seconds =
        profile_energy_split
            ? reduce_max_seconds(elapsed_seconds(cholesky_start))
            : 0.0;

    const auto posterior_start = std::chrono::steady_clock::now();
    calculateMeanPrediction(y);
#ifndef GPR_LINALG_SCALAPACK
    if (objective_backend_override_ == ObjectiveBackend::Auto)
        planObjectiveBackend(x, y);
#endif

    const Index_t n = rigid_deflation_.isActiveForFullOrder(x.rows())
                          ? static_cast<Index_t>(rigid_deflation_.deflated_rows)
                          : static_cast<Index_t>(x.rows());
    const double zc = trainingSolver().halfLogDeterminant();
    double edata = 0.5 * n * numerics::log(2.0 * M_PI) + zc + 0.5 * b.dot(b);
    if (rigid_deflation_.isActiveForFullOrder(x.rows())) {
        edata += rigid_deflation_.nlmlPenalty();
    }
    double eprior = 0.0;
    if (const_cov_fun) eprior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) eprior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) eprior -= lik_gaussian->evaluateLogPrior();
    if (trace_dense_fit) {
        std::uint64_t factor_fingerprint = 0;
#ifdef GPR_LINALG_SCALAPACK
        if (scalapack_state_->training_cholesky_is_distributed &&
            st.has_cached_L())
            factor_fingerprint = fitComponentFingerprint(
                st.cached_L(), static_cast<std::size_t>(st.cached_L_desc()[8]) *
                                   st.local_cols(st.cached_n()));
        else
#endif
            factor_fingerprint = fitComponentFingerprint(L.data(), L.size());
        std::fprintf(
            stderr,
            "[map-objective] n=%lld covariance=%016llx constant=%016llx "
            "factor=%016llx data=%016llx solution=%016llx "
            "logdet_half=%.17g quadratic=%.17g prior=%.17g\n",
            static_cast<long long>(n),
            static_cast<unsigned long long>(covariance_fingerprint),
            static_cast<unsigned long long>(fitComponentFingerprint(
                constant_update.data(), constant_update.size())),
            static_cast<unsigned long long>(factor_fingerprint),
            static_cast<unsigned long long>(
                fitComponentFingerprint(y.data(), y.size())),
            static_cast<unsigned long long>(
                fitComponentFingerprint(b.data(), b.size())),
            zc, b.dot(b), eprior);
    }
    is_training_cov_matrix_evaluated = true;
    if (profile_energy_split) {
        const double posterior_seconds =
            reduce_max_seconds(elapsed_seconds(posterior_start));
        recordEnergyProfileSplit(covariance_seconds, cholesky_seconds,
                                 posterior_seconds);
    }
    return edata + eprior;
}

void GaussianProcessRegression::evaluateEnergyAndGradientFromGeometry(
    const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, EnergyAndGradient& energy_and_gradient)
{
    if (detail::rejectInvalidHyperparameters(w, energy_and_gradient)) return;
    ++PhaseTimers::objective_count;
    ScopedPhaseTimer objective_timer(PhaseTimers::objective_seconds);
    PhaseTimers::objective_rows += x.rows();
    PhaseTimers::objective_channels += y.size();
    // Route the scalar energy through the virtual evaluateEnergy so a subclass
    // that overrides it (e.g. forcing a non-finite energy to exercise the
    // optimizer rollback) intercepts the geometry fast path. setParameters is
    // applied inside the geometry path; pre-set it here so the virtual sees the
    // active hyperparameters.
    setParameters(w);
    active_training_geom_ = &geom;
    active_training_w_ = &w;
    energy_and_gradient.energy = evaluateEnergy(x, x_ind, y);
    active_training_geom_ = nullptr;
    active_training_w_ = nullptr;
#ifdef GPR_LINALG_SCALAPACK
    // Every rank must make the same decision before the gradient's solves.
    // A rank-local non-finite energy invalidates the collective objective.
    const auto process_group = mpiContext();
    if (process_group.is_distributed()) {
        int finite_energy = std::isfinite(energy_and_gradient.energy) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &finite_energy, 1, MPI_INT, MPI_MIN,
                      process_group.comm);
        if (finite_energy == 0)
            energy_and_gradient.energy =
                std::numeric_limits<double>::quiet_NaN();
    }
#endif
    if (!std::isfinite(energy_and_gradient.energy)) {
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
        return;
    }

    // The geometry handle covers K(theta) assembly and the SExp dK/dtheta
    // block walk. Other covariance functions keep the live assembly path.
    evaluateGradientWithGeometry(x, x_ind, y, energy_and_gradient.gradient,
                                 &geom);
}

bool GaussianProcessRegression::evaluateGradientAfterEnergyFromGeometry(
    const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& gradient)
{
    if (hyperparameter_objective_mode_ == HyperparameterObjectiveMode::LOO ||
        hyperparameter_objective_mode_ ==
            HyperparameterObjectiveMode::LOCAL_LOO) {
        return false;
    }
    gradient.resize(w.size());
    evaluateGradientWithGeometry(x, x_ind, y, gradient, &geom);
    return gradient.size() == w.size() && gradient.allFinite();
}

void GaussianProcessRegression::
    evaluateLeaveOneOutEnergyAndGradientFromGeometry(
        const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, EnergyAndGradient& energy_and_gradient)
{
    if (detail::rejectInvalidHyperparameters(w, energy_and_gradient)) return;
    ++leave_one_out_objective_evaluations_for_testing_;

    auto fail = [&]() {
        energy_and_gradient.energy = std::numeric_limits<double>::quiet_NaN();
        energy_and_gradient.gradient.resize(w.size());
        energy_and_gradient.gradient.setZero();
    };

    setParameters(w);
    hssvd_objective_basis_valid_ = false;
    clearHssvdPendingCovariance();
    hssvd_objective_alpha_.resize(0);
    hssvd_objective_trace_basis_.resize(0, 0);
    hssvd_objective_trace_weighted_basis_.resize(0, 0);
    hssvd_objective_trace_inv_noise_ = 0.0;
    hssvd_objective_trace_direct_inverse_ = false;
    hssvd_objective_trace_via_cholesky_ = false;

    if (!use_hssvd_backend_ || !use_hssvd_objective_contractions_) {
        fail();
        return;
    }

    const detail::ObservationChannelLayout channels(x_ind);
    Coord geometry_positions;
    if (sexpat_cov_func == nullptr || y.size() != x.rows() ||
        x_ind.size() != x.rows() ||
        !extractGroupedGeometryPositions(
            x, channels, sexpat_cov_func->getConfInfo(), geometry_positions)) {
        fail();
        return;
    }
    const Eigen::Index n_geom = channels.rowsPerChannel();

    prepareTrainingPermutation(x_ind);
    EigenMatrix noisy_cov;
    if (!evaluateTrainingCovarianceMatrixFromGeometry(
            geom, x, x_ind, noisy_cov, /*serial_per_rank=*/false)) {
        fail();
        return;
    }
    if (hasTrainingPermutation())
        noisy_cov =
            gpr::permuteSymmetricMatrix(noisy_cov, training_permutation_);
    if (jitter_sigma2 > 0.0) noisy_cov.diagonal().array() += jitter_sigma2;
    if (use_correction_) {
        const double K_sum = noisy_cov.diagonal().sum();
        const Eigen::Index n_ind = noisy_cov.rows();
        const double denom =
            1.0 / correction_eps_ - static_cast<double>(n_ind * n_ind);
        if (std::abs(denom) > 1e-30) {
            const double corr = K_sum * K_sum / denom;
            noisy_cov.diagonal().array() += corr;
        }
    }

    const double total_sigma2 =
        (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
    if (!(total_sigma2 > 0.0) || noisy_cov.rows() != noisy_cov.cols() ||
        noisy_cov.rows() != y.size()) {
        fail();
        return;
    }

    EigenMatrix kernel = noisy_cov;
    kernel.diagonal().array() -= total_sigma2;
    kernel = 0.5 * (kernel + kernel.transpose().eval());

    StableBasisND loo_basis(backend_context_);
    // sqrt(eps) relative cutoff (NOT 0.0): a zero cutoff keeps singular modes
    // down to the float64 noise floor whose 1/S reinjection makes the LOO
    // objective depend on BLAS blocking (thread count), drifting the SCG theta
    // it feeds. sqrt(eps) drops only sub-precision noise and bounds the basis
    // condition at 1/sqrt(eps) = kappa_max, matching the dual-kernel cutoff in
    // factorizeStableBasisFromTraining; the colPivHouseholderQr solve is
    // rank-robust so the LOO residuals stay exact on the retained modes.
    const double loo_sv_rtol =
        std::sqrt(std::numeric_limits<double>::epsilon());
    loo_basis.factorizeKernel(kernel, /*sv_rtol=*/loo_sv_rtol,
                              /*sv_abs_tol=*/0.0, /*sv_chop_tol=*/0.0);
    if (loo_basis.rank() <= 0 || loo_basis.numObs() != y.size()) {
        fail();
        return;
    }

    const bool permuted_factor_layout =
        hasTrainingPermutation() &&
        static_cast<Eigen::Index>(training_permutation_.perm.size()) ==
            y.size();
    const Eigen::VectorXd y_factor =
        permuted_factor_layout ? permuteTrainingVector(y) : y;
    const StableBasisPosteriorWeights weights =
        loo_basis.noisyPosteriorWeights(y_factor, total_sigma2);
    if (weights.alpha.size() != y.size() || !weights.alpha.allFinite()) {
        fail();
        return;
    }

    const EigenMatrix& Q_factor = loo_basis.leftSingularVectors();
    const Eigen::ArrayXd s2 = loo_basis.singularValues().array().square();
    const Eigen::VectorXd shrink = (s2 / (s2 + total_sigma2)).matrix();
    const EigenMatrix Qshrink_factor = Q_factor * shrink.asDiagonal();

    hssvd_objective_trace_basis_ =
        permuted_factor_layout
            ? gpr::unpermuteMatrixRows(Q_factor, training_permutation_)
            : Q_factor;
    hssvd_objective_trace_weighted_basis_ =
        permuted_factor_layout
            ? gpr::unpermuteMatrixRows(Qshrink_factor, training_permutation_)
            : Qshrink_factor;
    hssvd_objective_alpha_ =
        permuted_factor_layout
            ? gpr::unpermuteVector(weights.alpha, training_permutation_)
            : weights.alpha;
    hssvd_objective_trace_inv_noise_ = 1.0 / total_sigma2;
    hssvd_objective_trace_direct_inverse_ = false;
    hssvd_objective_basis_valid_ = true;
    stampHssvdObjective();

    const Eigen::Index n = y.size();
    // Per-geometry blocks contain every stored channel for one geometry.
    // Leaving out a whole geometry is the
    // correct derivative-GP LOO; a per-row LOO is blind to length-scale
    // collapse (same-geometry rows pin the held-out row), which lets ls -> 0
    // and blows up the dimer Hessian (~1/ls^4). The key is permuted into the
    // factor layout to match the basis rows.
    //
    // x_ind is NOT a geometry handle: it tags the derivative CHANNEL of a row
    // (0 = energy, 1..D = gradient component).
    // assembleMatrixOfRepetitiveCoordinates replicates the coordinate block
    // once per channel and assembleVectorFromEnergyAndGradient lays the
    // targets out channel-major (all energies, then all dE/dx, then dE/dy),
    // so rows sharing an x_ind value are one channel across EVERY geometry.
    // Grouping on it holds out a whole channel and leaves the remaining
    // channels at the held-out geometry in the training set -- which is the
    // same-geometry pinning this grouping exists to remove, so the length-
    // scale collapse it guards against survives it. Geometry g owns row
    // g + c * n_geom for stored channel ordinal c.
    Eigen::VectorXd geometry_id(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        geometry_id(i) = static_cast<double>(n_geom > 0 ? i % n_geom : i);
    }
    const Eigen::VectorXd geometry_id_factor =
        permuted_factor_layout ? permuteTrainingVector(geometry_id)
                               : geometry_id;
    std::vector<std::vector<Eigen::Index>> loo_groups;
    {
        std::unordered_map<long long, std::size_t> geom_to_group;
        for (Eigen::Index i = 0; i < geometry_id_factor.size(); ++i) {
            const long long gid =
                static_cast<long long>(std::llround(geometry_id_factor(i)));
            auto it = geom_to_group.find(gid);
            if (it == geom_to_group.end()) {
                geom_to_group.emplace(gid, loo_groups.size());
                loo_groups.emplace_back(1, i);
            } else {
                loo_groups[it->second].push_back(i);
            }
        }
    }
    // A geometry is one indivisible energy-and-gradient observation. Holding
    // out individual channels lets the retained channels at the same geometry
    // reveal the target and makes the score blind to length-scale collapse.
    const double loo_data =
        loo_basis.leaveOneOutNegativeLogPredictiveDensityGrouped(
            y_factor, total_sigma2, loo_groups);
    if (!std::isfinite(loo_data)) {
        fail();
        return;
    }

    double eprior = 0.0;
    if (const_cov_fun) eprior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) eprior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) eprior -= lik_gaussian->evaluateLogPrior();
    energy_and_gradient.energy = loo_data + eprior;

    energy_and_gradient.gradient.resize(w.size());
    energy_and_gradient.gradient.setZero();

    Eigen::VectorXd uDdim;
    extractUniqueIndices(x_ind, uDdim);

    for (Eigen::Index j = 0; j < w.size(); ++j) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(w.size());
        direction(j) = 1.0;
        EigenMatrix dK;
        EigenMatrix d2K;
        if (!assembleDirectionalCovarianceDerivativesFromGeometry(
                geom, x, x_ind, uDdim, direction, dK, d2K,
                /*serial_per_rank=*/true)) {
            fail();
            return;
        }
        if (dK.rows() != n || dK.cols() != n || !dK.allFinite()) {
            fail();
            return;
        }
        if (permuted_factor_layout)
            dK = gpr::permuteSymmetricMatrix(dK, training_permutation_);
        dK = 0.5 * (dK + dK.transpose().eval());

        const double derivative =
            loo_basis
                .leaveOneOutNegativeLogPredictiveDensityGroupedDirectionalDerivative(
                    y_factor, total_sigma2, dK, loo_groups);
        if (!std::isfinite(derivative)) {
            fail();
            return;
        }
        energy_and_gradient.gradient(j) = derivative;
    }

    if (sexpat_cov_func) {
        const FieldMatrixd gprior_cf =
            -sexpat_cov_func->calculateLogPriorGradient();
        const Eigen::Index n_prior = std::min<Eigen::Index>(
            gprior_cf.size(), energy_and_gradient.gradient.size());
        if (n_prior > 0) {
            energy_and_gradient.gradient.head(n_prior) +=
                Eigen::Map<const Eigen::VectorXd>(gprior_cf.data(), n_prior);
        }
    }
    if (theta_includes_likelihood_noise_ && lik_gaussian &&
        energy_and_gradient.gradient.size() > covarianceParameterCount()) {
        FieldMatrixd gprior_lik;
        lik_gaussian->evaluateLogPriorGradient(gprior_lik);
        if (gprior_lik.size() > 0) {
            energy_and_gradient.gradient(energy_and_gradient.gradient.size() -
                                         1) += -gprior_lik(0, 0);
        }
    }
    if (std::getenv("GPR_LOO_TRACE")) {
        static int loo_trace_count = 0;
        std::fprintf(stderr,
                     "[loo-trace] eval=%d n=%lld theta=", loo_trace_count++,
                     static_cast<long long>(n));
        for (Eigen::Index j = 0; j < w.size(); ++j)
            std::fprintf(stderr, " %.17g", w(j));
        std::fprintf(stderr,
                     "\n[loo-trace]   covnorm=%.17g covtrace=%.17g "
                     "covsum=%.17g sigma2=%.17g rank=%d\n",
                     noisy_cov.norm(), noisy_cov.trace(), noisy_cov.sum(),
                     total_sigma2, loo_basis.rank());
        std::fprintf(stderr, "[loo-trace]   S=");
        for (Eigen::Index j = 0; j < loo_basis.singularValues().size(); ++j)
            std::fprintf(stderr, " %.17g", loo_basis.singularValues()(j));
        std::fprintf(stderr,
                     "\n[loo-trace]   loo_data=%.17g eprior=%.17g "
                     "energy=%.17g grad=",
                     loo_data, eprior, energy_and_gradient.energy);
        for (Eigen::Index j = 0; j < energy_and_gradient.gradient.size(); ++j)
            std::fprintf(stderr, " %.17g", energy_and_gradient.gradient(j));
        std::fprintf(stderr, "\n");
    }
}

namespace {

// Each stored channel occupies n_geom rows in geometry order. The block
// ordinal identifies storage independently of its physical derivative label.
std::vector<Eigen::Index> localLooGeometryBlockRows(
    const std::vector<Eigen::Index>& geometry_ids, Eigen::Index n_geom,
    Eigen::Index n_blocks)
{
    std::vector<Eigen::Index> rows;
    rows.reserve(geometry_ids.size() * static_cast<std::size_t>(n_blocks));
    for (Eigen::Index b = 0; b < n_blocks; ++b) {
        for (const Eigen::Index g: geometry_ids)
            rows.push_back(b * n_geom + g);
    }
    return rows;
}

void localLooGatherRows(const EigenMatrix& x, const Eigen::VectorXd& x_ind,
                        const Eigen::VectorXd& y,
                        const std::vector<Eigen::Index>& rows,
                        EigenMatrix& x_out, Eigen::VectorXd& x_ind_out,
                        Eigen::VectorXd& y_out)
{
    const Eigen::Index n = static_cast<Eigen::Index>(rows.size());
    x_out.resize(n, x.cols());
    x_ind_out.resize(n);
    y_out.resize(n);
    for (Eigen::Index r = 0; r < n; ++r) {
        const Eigen::Index src = rows[static_cast<std::size_t>(r)];
        x_out.row(r) = x.row(src);
        x_ind_out(r) = x_ind(src);
        y_out(r) = y(src);
    }
}

// Neighborhood of held-out geometry i: every other geometry within one
// SExpAt correlation length (r <= 1, corr = exp(-r^2/2), the model's own
// validity radius -- see the GPNEB kernel-support-bound comment this
// mirrors). Degenerate guard: fewer than 2 geometries inside that radius
// is not a well-posed local solve (one point gives no handle on
// curvature vs. noise), so the neighborhood widens to the nearest 2
// geometries by r regardless of the radius; if fewer than 2 OTHER
// geometries exist at all, every one of them is used (there is no way to
// reach 2).
std::vector<Eigen::Index> localLooNeighborIndices(
    const gpr::FieldMatrixd& geom_dist, Eigen::Index i, Eigen::Index n_geom)
{
    std::vector<Eigen::Index> radius;
    radius.reserve(static_cast<std::size_t>(n_geom - 1));
    for (Eigen::Index j = 0; j < n_geom; ++j) {
        if (j == i) continue;
        if (std::isfinite(geom_dist(i, j)) && geom_dist(i, j) <= 1.0)
            radius.push_back(j);
    }
    if (static_cast<Eigen::Index>(radius.size()) >= 2) return radius;

    std::vector<Eigen::Index> nearest;
    nearest.reserve(static_cast<std::size_t>(n_geom - 1));
    for (Eigen::Index j = 0; j < n_geom; ++j) {
        if (j == i) continue;
        // NaN is unordered. std::sort requires a strict weak ordering, and a
        // NaN distance compares equivalent to every finite value.
        if (std::isnan(geom_dist(i, j))) continue;
        nearest.push_back(j);
    }
    std::sort(nearest.begin(), nearest.end(),
              [&](Eigen::Index a, Eigen::Index b) {
                  return geom_dist(i, a) < geom_dist(i, b);
              });
    const std::size_t keep = std::min<std::size_t>(2, nearest.size());
    nearest.resize(keep);
    return nearest;
}

// Sexpat directional cross-covariance of two arbitrary observation
// matrices. Empty where a block should exist is a refusal: the local-LOO
// gradient does not replace that with a difference.
bool sexpatCrossDirectional(const GaussianProcessRegression& model,
                            const EigenMatrix& left,
                            const Eigen::VectorXd& left_index,
                            const EigenMatrix& right,
                            const Eigen::VectorXd& right_index,
                            const Eigen::VectorXd& direction,
                            EigenMatrix& derivative)
{
    derivative.resize(left.rows(), right.rows());
    derivative.setZero();
    if (model.sexpat_cov_func == nullptr) return false;
    if (left.rows() == 0 || right.rows() == 0) return true;

    SexpatCF& cov = *model.sexpat_cov_func;
    Eigen::VectorXd u_left, u_right;
    model.extractUniqueIndices(left_index, u_left);
    model.extractUniqueIndices(right_index, u_right);
    Eigen::Map<const Eigen::ArrayXd> left_arr(left_index.data(),
                                              left_index.size());
    Eigen::Map<const Eigen::ArrayXd> right_arr(right_index.data(),
                                               right_index.size());

    FieldMatrixd left_0, right_0, left_1, right_1;
    FieldMatrixd block_first, block_second;
    FieldMatrixIdx dims_left(1, 1), dims_right(1, 1);
    const Eigen::Index n_left_0 = (left_arr == 0).count();
    const Eigen::Index n_right_0 = (right_arr == 0).count();

    auto coordinates = [&](const EigenMatrix& rows,
                           const Eigen::VectorXd& index, Index_t channel,
                           Eigen::Index count, FieldMatrixd& out) {
        out.resize(count, rows.cols() + 1);
        out.setZero();
        model.extractCoordinatesByIndex(rows, index, channel, out);
    };
    auto place = [&](Index_t row_channel, Index_t col_channel,
                     const FieldMatrixd& field, bool transpose,
                     Eigen::Index field_rows, Eigen::Index field_cols) {
        if (field.rows() < field_rows || field.cols() < field_cols)
            return false;
        model.assignBlockToMatrix(left_index, right_index, row_channel,
                                  col_channel, field, derivative, transpose);
        return true;
    };

    if (n_left_0 > 0 && n_right_0 > 0) {
        coordinates(left, left_index, 0, n_left_0, left_0);
        coordinates(right, right_index, 0, n_right_0, right_0);
        cov.calculateDirectionalCovarianceMatrix(left_0, right_0, direction,
                                                 block_first, block_second);
        if (!place(0, 0, block_first, false, n_left_0, n_right_0)) return false;
    }
    if (n_left_0 > 0) {
        if (left_0.rows() != n_left_0)
            coordinates(left, left_index, 0, n_left_0, left_0);
        for (Eigen::Index j = 0; j < u_right.size(); ++j) {
            const auto channel = static_cast<Index_t>(u_right[j]);
            const Eigen::Index count = (right_arr == u_right[j]).count();
            if (count == 0) continue;
            dims_right(0, 0) = channel;
            coordinates(right, right_index, channel, count, right_1);
            cov.calculateDirectionalCovarianceMatrixWithDerivatives(
                right_1, left_0, dims_right, direction, block_first,
                block_second);
            if (!place(0, channel, block_first, true, count, n_left_0))
                return false;
        }
    }
    if (n_right_0 > 0) {
        if (right_0.rows() != n_right_0)
            coordinates(right, right_index, 0, n_right_0, right_0);
        for (Eigen::Index i = 0; i < u_left.size(); ++i) {
            const auto channel = static_cast<Index_t>(u_left[i]);
            const Eigen::Index count = (left_arr == u_left[i]).count();
            if (count == 0) continue;
            dims_left(0, 0) = channel;
            coordinates(left, left_index, channel, count, left_1);
            cov.calculateDirectionalCovarianceMatrixWithDerivatives(
                left_1, right_0, dims_left, direction, block_first,
                block_second);
            if (!place(channel, 0, block_first, false, count, n_right_0))
                return false;
        }
    }
    for (Eigen::Index i = 0; i < u_left.size(); ++i) {
        const auto left_channel = static_cast<Index_t>(u_left[i]);
        const Eigen::Index n_left = (left_arr == u_left[i]).count();
        if (n_left == 0) continue;
        dims_left(0, 0) = left_channel;
        coordinates(left, left_index, left_channel, n_left, left_1);
        for (Eigen::Index j = 0; j < u_right.size(); ++j) {
            const auto right_channel = static_cast<Index_t>(u_right[j]);
            const Eigen::Index n_right = (right_arr == u_right[j]).count();
            if (n_right == 0) continue;
            dims_right(0, 0) = right_channel;
            coordinates(right, right_index, right_channel, n_right, right_1);
            cov.calculateDirectionalCovarianceMatrixWithDerivatives2(
                left_1, right_1, dims_left, dims_right, direction, block_first,
                block_second);
            if (!place(left_channel, right_channel, block_first, false, n_left,
                       n_right))
                return false;
        }
    }
    return derivative.allFinite();
}

}  // namespace

double
GaussianProcessRegression::evaluateLocalNeighborhoodLooGeometryTermForTesting(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
    Eigen::Index geometry_index)
{
    if (!detail::logParametersAreRepresentable(w)) {
        return std::numeric_limits<double>::infinity();
    }
    setParameters(w);
    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr ||
        x.rows() == 0 || x_ind.size() != x.rows() || y.size() != x.rows()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const detail::ObservationChannelLayout channels(x_ind);
    const Eigen::Index n_blocks = channels.channelCount();
    const Eigen::Index n_geom = channels.rowsPerChannel();
    const auto& configuration = sexpat_cov_func->getConfInfo();
    Coord R_geom;
    if (!extractGroupedGeometryPositions(x, channels, configuration, R_geom)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_geom < 2 || geometry_index < 0 || geometry_index >= n_geom) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const gpr::FieldMatrixd& ls_ref = sexpat_cov_func->getLengthScaleRef();
    if (ls_ref.size() == 0) return std::numeric_limits<double>::quiet_NaN();

    aux::Distance kernel_distance;
    gpr::FieldMatrixd geom_dist;
    kernel_distance.dist_at(R_geom, R_geom, configuration, ls_ref, geom_dist);
    if (geom_dist.rows() != n_geom || geom_dist.cols() != n_geom) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double total_sigma2 = lik_gaussian->getSigma2() + jitter_sigma2;
    if (!(total_sigma2 > 0.0)) return std::numeric_limits<double>::quiet_NaN();

    return evaluateLocalLooGeometryTerm(x, x_ind, y, geom_dist, geometry_index,
                                        n_geom, n_blocks, total_sigma2);
}

double GaussianProcessRegression::evaluateLocalLooGeometryTerm(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, const gpr::FieldMatrixd& geom_dist,
    Eigen::Index i, Eigen::Index n_geom, Eigen::Index n_blocks,
    double total_sigma2, Eigen::VectorXd* parameter_gradient)
{
    const std::vector<Eigen::Index> neighbors =
        localLooNeighborIndices(geom_dist, i, n_geom);
    if (neighbors.empty()) return std::numeric_limits<double>::quiet_NaN();

    const std::vector<Eigen::Index> rows_i =
        localLooGeometryBlockRows({i}, n_geom, n_blocks);
    const std::vector<Eigen::Index> rows_J =
        localLooGeometryBlockRows(neighbors, n_geom, n_blocks);

    EigenMatrix x_i, x_J;
    Eigen::VectorXd x_ind_i, x_ind_J, y_i, y_J;
    localLooGatherRows(x, x_ind, y, rows_i, x_i, x_ind_i, y_i);
    localLooGatherRows(x, x_ind, y, rows_J, x_J, x_ind_J, y_J);

    // K_JJ is the ordinary NOISY training covariance of the neighborhood
    // (evaluateTrainingCovarianceMatrix already adds lik_gaussian's sigma2
    // diagonal); jitter_sigma2 is layered on top to match the global LOO
    // path's total_sigma2 = getSigma2() + jitter_sigma2 convention.
    EigenMatrix K_JJ;
    evaluateTrainingCovarianceMatrix(x_J, x_ind_J, K_JJ,
                                     /*serial_per_rank=*/true);
    if (K_JJ.rows() != K_JJ.cols() || K_JJ.rows() != x_J.rows() ||
        !K_JJ.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (jitter_sigma2 > 0.0) K_JJ.diagonal().array() += jitter_sigma2;
    // Marchildon-Zingg principled nugget (see Helpers.h): a data-driven
    // condition-floor for the dense LLT solve, the local-block analogue of
    // the HS-SVD path's conditionFlooredSigma2 (that helper floors the
    // singular values of a StableBasisND factorization, which this plain
    // dense block does not have). Small neighborhoods are exactly where
    // this matters: the degenerate-guard widening above can pull in two
    // near-duplicate geometries, and a handful of rows gives the LLT much
    // less slack against near-singularity than the full training kernel.
    if (!principled_nugget_)
        applyPrincipledDiagonalNugget(
            K_JJ, static_cast<Eigen::Index>(neighbors.size()), n_blocks - 1,
            principledKappaMaxDefault(),
            /*gradient_enhanced=*/true);

    const Eigen::LLT<EigenMatrix> llt(K_JJ);
    if (llt.info() != Eigen::Success) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    EigenMatrix K_iJ, K_ii;
    evaluateCovarianceMatrix(x_i, x_J, x_ind_i, x_ind_J, K_iJ,
                             /*serial_per_rank=*/true);
    evaluateCovarianceMatrix(x_i, x_i, x_ind_i, x_ind_i, K_ii,
                             /*serial_per_rank=*/true);
    if (K_iJ.rows() != y_i.size() || K_iJ.cols() != y_J.size() ||
        !K_iJ.allFinite() || !K_ii.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    // Standard GP posterior predictive of a NEW noisy observation at i
    // given the neighborhood J: mu = K_iJ (K_JJ)^-1 y_J,
    // Sigma = K_ii - K_iJ (K_JJ)^-1 K_Ji + total_sigma2 I (the "+ noise"
    // term matches predicting y, not the latent f, the same convention the
    // global LOO path uses for its C = K + sigma2 I).
    // One refinement step. On this neighbourhood the unrefined solve
    // misses Richardson by 2.64e-9 on component 1 and the retired
    // cbrt(eps) difference by 1.15e-6, past the 1e-6 check. The extra
    // triangular correction brings those errors to 1.95e-9 and 6.63e-7.
    auto refine_vector = [&](const Eigen::VectorXd& rhs) {
        Eigen::VectorXd solved = llt.solve(rhs);
        solved += llt.solve(rhs - K_JJ * solved);
        return solved;
    };
    auto refine_matrix = [&](const EigenMatrix& rhs) {
        EigenMatrix solved = llt.solve(rhs);
        solved += llt.solve(rhs - K_JJ * solved);
        return solved;
    };
    const Eigen::VectorXd alpha_J = refine_vector(y_J);
    const EigenMatrix W = refine_matrix(K_iJ.transpose());
    const Eigen::VectorXd mu_i = K_iJ * alpha_J;
    EigenMatrix Sigma_i = K_ii - K_iJ * W;
    Sigma_i.diagonal().array() += total_sigma2;

    double nlp = 0.0;
    const double log_two_pi = numerics::log(2.0 * std::acos(-1.0));
    for (Eigen::Index r = 0; r < y_i.size(); ++r) {
        const double v = Sigma_i(r, r);
        if (!(v > 0.0) || !std::isfinite(v)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double resid = y_i(r) - mu_i(r);
        nlp += 0.5 * (log_two_pi + numerics::log(v) + resid * resid / v);
    }
    if (parameter_gradient == nullptr || parameter_gradient->size() == 0)
        return nlp;

    // Neighbors stay at the current length scale. The radius cutoff is
    // piecewise smooth; off that kink the derivative is this contraction.
    // A directional block that does not assemble refuses with NaN rather
    // than a difference of the scalar above.
    Eigen::VectorXd term_gradient =
        Eigen::VectorXd::Zero(parameter_gradient->size());
    Eigen::VectorXd u_J;
    extractUniqueIndices(x_ind_J, u_J);
    const double eta =
        principled_nugget_
            ? 0.0
            : computePrincipledNugget(
                  static_cast<Eigen::Index>(neighbors.size()), n_blocks - 1,
                  principledKappaMaxDefault(), /*gradient_enhanced=*/true);
    const double diagonal_scale = 1.0 + eta;
    const Eigen::Index n_cov = covarianceParameterCount();
    for (Eigen::Index j = 0; j < term_gradient.size(); ++j) {
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(term_gradient.size());
        direction(j) = 1.0;
        EigenMatrix dK_JJ, unused_second;
        assembleDirectionalCovarianceDerivatives(x_J, x_ind_J, u_J, direction,
                                                 dK_JJ, unused_second,
                                                 /*serial_per_rank=*/true);
        if (dK_JJ.rows() != K_JJ.rows() || dK_JJ.cols() != K_JJ.cols() ||
            !dK_JJ.allFinite()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        dK_JJ = 0.5 * (dK_JJ + dK_JJ.transpose().eval());
        if (diagonal_scale != 1.0) dK_JJ.diagonal().array() *= diagonal_scale;

        EigenMatrix dK_iJ, dK_ii;
        if (!sexpatCrossDirectional(*this, x_i, x_ind_i, x_J, x_ind_J,
                                    direction, dK_iJ) ||
            dK_iJ.rows() != K_iJ.rows() || dK_iJ.cols() != K_iJ.cols() ||
            !sexpatCrossDirectional(*this, x_i, x_ind_i, x_i, x_ind_i,
                                    direction, dK_ii) ||
            dK_ii.rows() != K_ii.rows() || dK_ii.cols() != K_ii.cols()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        dK_ii = 0.5 * (dK_ii + dK_ii.transpose().eval());

        const Eigen::VectorXd d_alpha = refine_vector(-(dK_JJ * alpha_J));
        const EigenMatrix dW = refine_matrix(dK_iJ.transpose() - dK_JJ * W);
        const Eigen::VectorXd d_mu = dK_iJ * alpha_J + K_iJ * d_alpha;
        const EigenMatrix d_sigma = dK_ii - dK_iJ * W - K_iJ * dW;
        if (!d_mu.allFinite() || !d_sigma.allFinite()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double d_noise =
            (theta_includes_likelihood_noise_ &&
             j + 1 == term_gradient.size() && term_gradient.size() > n_cov)
                ? likelihoodNoiseVariance()
                : 0.0;
        double d_nlp = 0.0;
        for (Eigen::Index r = 0; r < y_i.size(); ++r) {
            const double v = Sigma_i(r, r);
            const double resid = y_i(r) - mu_i(r);
            const double dv = d_sigma(r, r) + d_noise;
            d_nlp += 0.5 * (1.0 - resid * resid / v) * (dv / v) -
                     (resid / v) * d_mu(r);
        }
        if (!std::isfinite(d_nlp))
            return std::numeric_limits<double>::quiet_NaN();
        term_gradient(j) = d_nlp;
    }
    parameter_gradient->noalias() += term_gradient;
    return nlp;
}

double GaussianProcessRegression::evaluateLocalNeighborhoodLooEnergy(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y)
{
    return evaluateLocalNeighborhoodLooObjective(w, x, x_ind, y, nullptr);
}

double GaussianProcessRegression::evaluateLocalNeighborhoodLooObjective(
    const Eigen::VectorXd& w, const EigenMatrix& x,
    const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
    Eigen::VectorXd* gradient)
{
    if (!detail::logParametersAreRepresentable(w)) {
        return std::numeric_limits<double>::infinity();
    }
    setParameters(w);
    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr ||
        x.rows() == 0 || x_ind.size() != x.rows() || y.size() != x.rows()) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    // Directional consumers reuse the training permutation, so the objective
    // refreshes its factor layout for the supplied observation rows.
    prepareTrainingPermutation(x_ind);

    const detail::ObservationChannelLayout channels(x_ind);
    const Eigen::Index n_blocks = channels.channelCount();
    const Eigen::Index n_geom = channels.rowsPerChannel();
    const auto& configuration = sexpat_cov_func->getConfInfo();
    Coord R_geom;
    if (!extractGroupedGeometryPositions(x, channels, configuration, R_geom)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (n_geom < 2) return std::numeric_limits<double>::quiet_NaN();

    const gpr::FieldMatrixd& ls_ref = sexpat_cov_func->getLengthScaleRef();
    if (ls_ref.size() == 0) return std::numeric_limits<double>::quiet_NaN();

    aux::Distance kernel_distance;
    gpr::FieldMatrixd geom_dist;
    kernel_distance.dist_at(R_geom, R_geom, configuration, ls_ref, geom_dist);
    if (geom_dist.rows() != n_geom || geom_dist.cols() != n_geom) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double total_sigma2 = lik_gaussian->getSigma2() + jitter_sigma2;
    if (!(total_sigma2 > 0.0)) return std::numeric_limits<double>::quiet_NaN();

    int rank = 0;
    int nprocs = 1;
#ifdef GPR_LINALG_SCALAPACK
    {
        auto& st = backend().distributed();
        st.initialize();
        rank = st.myrank();
        nprocs = st.nprocs();
    }
#endif

    // Rank r owns geometries with i % nprocs == r. Each term is a
    // deterministic double, so an exact accumulator merged by integer
    // addition gives the same objective for every rank count.
    linalg::ExactSum objective;
    std::vector<linalg::ExactSum> grad_sums;
    if (gradient != nullptr) grad_sums.resize(gradient->size());
    for (Eigen::Index i = 0; i < n_geom; ++i) {
        if (static_cast<int>(i % nprocs) != rank) continue;
        if (gradient == nullptr) {
            objective.add(evaluateLocalLooGeometryTerm(
                x, x_ind, y, geom_dist, i, n_geom, n_blocks, total_sigma2));
            continue;
        }
        Eigen::VectorXd term_gradient = Eigen::VectorXd::Zero(gradient->size());
        objective.add(evaluateLocalLooGeometryTerm(
            x, x_ind, y, geom_dist, i, n_geom, n_blocks, total_sigma2,
            &term_gradient));
        for (Eigen::Index j = 0; j < term_gradient.size(); ++j)
            grad_sums[static_cast<std::size_t>(j)].add(term_gradient(j));
    }

#ifdef GPR_LINALG_SCALAPACK
    if (nprocs > 1) {
        backend().exact_sum_bcast(&objective, 1);
        for (auto& component: grad_sums)
            backend().exact_sum_bcast(&component, 1);
    }
#endif

    double eprior = 0.0;
    if (const_cov_fun) eprior -= const_cov_fun->calculateLogPrior();
    if (sexpat_cov_func) eprior -= sexpat_cov_func->calculateLogPrior();
    if (lik_gaussian) eprior -= lik_gaussian->evaluateLogPrior();
    if (gradient != nullptr) {
        for (Eigen::Index j = 0; j < gradient->size(); ++j)
            (*gradient)(j) = grad_sums[static_cast<std::size_t>(j)].value();
        if (sexpat_cov_func) {
            const FieldMatrixd gprior_cf =
                -sexpat_cov_func->calculateLogPriorGradient();
            const Eigen::Index n_prior =
                std::min<Eigen::Index>(gprior_cf.size(), gradient->size());
            if (n_prior > 0) {
                gradient->head(n_prior) += Eigen::Map<const Eigen::VectorXd>(
                    gprior_cf.data(), n_prior);
            }
        }
        if (theta_includes_likelihood_noise_ && lik_gaussian &&
            gradient->size() > covarianceParameterCount()) {
            FieldMatrixd gprior_lik;
            lik_gaussian->evaluateLogPriorGradient(gprior_lik);
            if (gprior_lik.size() > 0)
                (*gradient)(gradient->size() - 1) += -gprior_lik(0, 0);
        }
    }
    return objective.value() + eprior;
}

void GaussianProcessRegression::
    evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
        const Eigen::VectorXd& w, const TrainingKernelGeometry& /*geom*/,
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, EnergyAndGradient& energy_and_gradient)
{
    if (detail::rejectInvalidHyperparameters(w, energy_and_gradient)) return;
    ++local_loo_objective_evaluations_for_testing_;

    energy_and_gradient.gradient.resize(w.size());
    energy_and_gradient.gradient.setZero();
    energy_and_gradient.energy = evaluateLocalNeighborhoodLooObjective(
        w, x, x_ind, y, &energy_and_gradient.gradient);
    if (!std::isfinite(energy_and_gradient.energy)) {
        energy_and_gradient.gradient.setZero();
        setParameters(w);
        return;
    }
    // The objective's setParameters(w) is the point the returned energy
    // and gradient are at. Repeat it so a later read cannot observe a
    // directional assembly's temporary kernel state.
    setParameters(w);
}

void GaussianProcessRegression::evaluateGradient(const EigenMatrix& x,
                                                 const Eigen::VectorXd& x_ind,
                                                 const Eigen::VectorXd& y,
                                                 Eigen::VectorXd& gradient)
{
    // Both objective entry points use the same derivative assembly. A local
    // handle follows the current atom configuration and observation indices.
#ifdef GPR_LINALG_KOKKOS
    if (devicePosteriorGradient(gradient)) return;
#endif
    TrainingKernelGeometry geometry;
    const TrainingKernelGeometry* handle = nullptr;
    if (use_training_geometry_handle_) {
        // Distances do not depend on theta. The fit's first evaluation
        // builds them; the gradient at that same theta applies them.
        handle = fitGeometryFor(x, x_ind);
        if (handle == nullptr &&
            prepareTrainingKernelGeometry(x, x_ind, geometry,
                                          /*reused=*/true)) {
            handle = &geometry;
        }
    }
    evaluateGradientWithGeometry(x, x_ind, y, gradient, handle);
}

void GaussianProcessRegression::evaluateGradientWithGeometry(
    const EigenMatrix& x, const Eigen::VectorXd& x_ind,
    const Eigen::VectorXd& y, Eigen::VectorXd& gradient,
    const TrainingKernelGeometry* training_geom)
{
    gradient_replicated_inverse_entries_for_testing_ = 0;
#ifdef GPR_LINALG_KOKKOS
    if (devicePosteriorGradient(gradient)) return;
#endif
    const bool profile_gradient_split = profile_gradient_split_;
    auto reduce_max_seconds = [&](const double local_seconds) {
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (!mpi_up) return local_seconds;

        int nprocs = 1;
        MPI_Comm_size(mpiContext().comm, &nprocs);
        if (nprocs == 1) return local_seconds;

        const double send_seconds = local_seconds;
        double global_seconds = 0.0;
        MPI_Allreduce(&send_seconds, &global_seconds, 1, MPI_DOUBLE, MPI_MAX,
                      mpiContext().comm);
        return global_seconds;
#else
        return local_seconds;
#endif
    };
    auto elapsed_seconds =
        [&](const std::chrono::steady_clock::time_point& start) {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

    EigenMatrix invC;
    Eigen::VectorXd alpha;
    Eigen::VectorXd uDdim;
    FieldMatrixd gdata;
    FieldMatrixd gprior;

    // Note: the calculateTrainingCovarianceMatrix() method is always called in
    // the evaluateEnergy() method, and we always call for the
    // evaluateGradient() method after evaluateEnergy() being called (see
    // evaluateEnergyAndGradient(). So, there is no point to re-evaluate
    // covariance metrix here. However, we keep it hear guarded by an
    // if-statement for sake of unit tests. Otherwise, the matrix C will not be
    // allocated.
    if (!is_training_cov_matrix_evaluated) {
        prepareTrainingPermutation(x_ind);
        evaluateTrainingCovarianceMatrix(x, x_ind, C);
        if (hasTrainingPermutation())
            C = gpr::permuteSymmetricMatrix(C, training_permutation_);
    }

    const double hssvd_likelihood_sigma2 =
        lik_gaussian ? lik_gaussian->getSigma2() : 0.0;
    const double hssvd_total_sigma2 = hssvd_likelihood_sigma2 + jitter_sigma2;
    // The objective trace state can be active either as the orthonormal
    // Q-form contraction (use_hssvd_gradient) or, when the objective kept the
    // canonical Cholesky factor, through that factor exactly like the Cholesky
    // backend (hssvd_objective_trace_via_cholesky_). The latter keeps the
    // gradient bit-consistent with the reference; the eigenbasis markers stay
    // valid for diagnostics either way.
    const bool hssvd_objective_active =
        use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
        hssvdObjectiveStampMatches() &&
        hssvd_objective_trace_basis_.rows() == y.size() &&
        hssvd_objective_trace_weighted_basis_.rows() == y.size() &&
        hssvd_objective_trace_basis_.cols() ==
            hssvd_objective_trace_weighted_basis_.cols() &&
        hssvd_objective_alpha_.size() == y.size() && hssvd_total_sigma2 > 0.0;
    const bool use_hssvd_gradient =
        hssvd_objective_active && !hssvd_objective_trace_via_cholesky_;

#ifndef GPR_LINALG_SCALAPACK
    const auto& krylov = krylov_objective_.solver;
    if (!use_hssvd_gradient && krylov &&
        krylov_objective_.y.size() == y.size() && krylov_objective_.y == y &&
        krylov_objective_.theta == objectiveParameterStamp()) {
        evaluateKrylovGradient(x, x_ind, gradient, training_geom);
        return;
    }
    if (!use_hssvd_gradient && L.rows() != activeFactorOrder(y.rows()))
        is_decomposed_succesfully = decomposeCovarianceMatrix(x, x_ind);
#endif
    if (!use_hssvd_gradient && b.rows() != activeFactorOrder(y.rows())) {
        calculateMeanPrediction(y);
    }

    const auto alpha_start = std::chrono::steady_clock::now();
    if (use_hssvd_gradient) {
        alpha = hssvd_objective_alpha_;
        hssvd_trace_basis_ = &hssvd_objective_trace_basis_;
        hssvd_trace_weighted_basis_ = &hssvd_objective_trace_weighted_basis_;
        hssvd_trace_inv_noise_ = hssvd_objective_trace_inv_noise_;
        hssvd_trace_direct_inverse_ = hssvd_objective_trace_direct_inverse_;
    } else {
        // Keep the SCG algebra in terms of the Cholesky factor and solves:
        // alpha = C^{-1} y is obtained as alpha = L^{-T} (L^{-1} y).
        alpha = trainingSolver().unwhiten(b);
        if (rigid_deflation_.isActiveForFullOrder(y.rows()) &&
            alpha.size() == rigid_deflation_.deflated_rows) {
            alpha = rigid_deflation_.liftVectorZeroRigid(alpha);
        }
    }
    const double alpha_seconds =
        profile_gradient_split
            ? reduce_max_seconds(elapsed_seconds(alpha_start))
            : 0.0;

    double inverse_seconds = 0.0;
#ifdef GPR_LINALG_SCALAPACK
    auto& st = backend().distributed();
    if (!use_hssvd_gradient) {
        gpr::assertMsg(
            st.has_cached_L() && st.cached_n() == static_cast<int>(x.rows()),
            "ScaLAPACK gradient path requires the active distributed "
            "Cholesky factor");
    }
#endif

    // The dense gradient does not replicate K^{-1}. Trace terms solve
    // against dK, so two factors of the same Gram do not each grow their
    // own inverse by cond(K) * eps.
    gradient_replicated_inverse_entries_for_testing_ = 0;
    if (!use_hssvd_gradient && hasTrainingPermutation()) {
#ifndef GPR_LINALG_SCALAPACK
        alpha = gpr::unpermuteVector(alpha, training_permutation_);
#endif
    }

    // The end-of-run line is the running max of this estimate across SCG
    // NLML evaluations. Record the factor this solve used, before the
    // data-term scale (that scale is a gradient weight, not K^{-1} y).
    // Student-t leaves the decomposition flag unset; INLA treats that flag
    // as permission to run RFO.
    if (!use_hssvd_gradient &&
        (is_decomposed_succesfully || !hyperparameterEnergyIsGaussian()))
        noteScgNlmlConditioning(L, alpha);

    if (const double data_term_scale = hyperparameterDataTermScale();
        data_term_scale != 1.0)
        alpha *= std::sqrt(data_term_scale);

    // Gradient with respect to covariance function parameters
    extractUniqueIndices(x_ind, uDdim);

    // Hutchinson stochastic-trace estimator for the hyperparameter-gradient
    // trace term tr(K^-1 dK), controlled by the config field hutch_num_probes_
    // (setHutchinsonProbes; default 0 = off, exact). m Rademacher probes z_j
    // with w_j = K^-1 z_j;
    // accumulateBlockContribution estimates the trace from {w_j, z_j} instead
    // of contracting the full dense inverse, leaving the quadratic (alpha-K)
    // term exact. Fixed seed so SCG sees a deterministic gradient surrogate
    // across NLML evaluations. w_j = K^{-1} z_j is a solve against the
    // factor, in observation order. A ScaLAPACK/SLATE build keeps the exact
    // distributed trace, so probes are not installed there: the shared 1/m
    // normalisation would divide that exact trace by the probe count.
#ifndef GPR_LINALG_SCALAPACK
    EigenMatrix hutch_Z, hutch_W;
    {
        const int hutch_m = hutch_num_probes_;
        if (!use_hssvd_gradient && hutch_m > 0 &&
            L.rows() == activeFactorOrder(y.size()) &&
            L.cols() == activeFactorOrder(y.size())) {
            const Eigen::Index N = y.size();
            std::mt19937 rng(0x9E3779B9u);
            hutch_Z.resize(N, hutch_m);
            for (Eigen::Index a = 0; a < N; ++a)
                for (int j = 0; j < hutch_m; ++j)
                    hutch_Z(a, j) = (rng() & 1u) ? 1.0 : -1.0;
            const EigenMatrix Z_factor =
                hasTrainingPermutation()
                    ? gpr::permuteMatrixRows(hutch_Z, training_permutation_)
                    : hutch_Z;
            EigenMatrix W_factor;
            if (rigid_deflation_.isActiveForFullOrder(N)) {
                const EigenMatrix Z_r = rigid_deflation_.projectRows(Z_factor);
                const EigenMatrix W_r = linalg::back_solve_mat(
                    L, linalg::forward_solve_mat(L, Z_r));
                W_factor = rigid_deflation_.liftSolvedColumns(Z_factor, W_r);
            } else {
                W_factor = linalg::back_solve_mat(
                    L, linalg::forward_solve_mat(L, Z_factor));
            }
            hutch_W =
                hasTrainingPermutation()
                    ? gpr::unpermuteMatrixRows(W_factor, training_permutation_)
                    : W_factor;
            hutch_trace_W_ = &hutch_W;
            hutch_trace_Z_ = &hutch_Z;
        }
    }
#endif

    // Surrogate fits take tr(K^{-1} dK) from a solve, so two factors of one
    // Gram do not each grow an inverse by cond(K) * eps. That is the
    // OCINEB curvature. The prior-free marginal-likelihood fit was measured
    // on the explicit inverse: the solve disagrees by about that cond(K) *
    // eps, and this fit then stops one step early (27 against the measured
    // 28). Eigen forms that inverse again for the prior-free fit only.
    // CHOLMOD's solve already takes the measured number of steps.
    // ScaLAPACK and SLATE take the trace from the distributed factor and
    // never read this inverse.
    const bool prior_free_inverse = priorFreeReplicatedInverse(
#ifdef GPR_LINALG_CHOLMOD
        true,
#else
        false,
#endif
#ifdef GPR_LINALG_SCALAPACK
        true,
#else
        false,
#endif
#ifdef GPR_LINALG_SLATE
        true,
#else
        false,
#endif
        unregularized_marginal_likelihood_, use_hssvd_gradient);
    const bool deflated_grad =
        !use_hssvd_gradient && rigid_deflation_.isActiveForFullOrder(y.size());
    if (prior_free_inverse) {
        invC = trainingSolver().inverse();
        if (deflated_grad) {
            invC = rigid_deflation_.liftInverse(invC);
        }
        if (hasTrainingPermutation())
            invC = gpr::unpermuteSymmetricMatrix(invC, training_permutation_);
        gradient_replicated_inverse_entries_for_testing_ =
            static_cast<std::size_t>(invC.size());
    }
#ifdef GPR_LINALG_SCALAPACK
    const bool distributed_factor =
        scalapack_state_->training_cholesky_is_distributed;
#else
    constexpr bool distributed_factor = false;
#endif
    const EigenMatrix* trace_factor = nullptr;
    if (useDenseFactorForTrace(
            prior_free_inverse, use_hssvd_gradient, distributed_factor,
            static_cast<long long>(L.rows()), static_cast<long long>(L.cols()),
            static_cast<long long>(activeFactorOrder(y.size())))) {
        trace_factor = &L;
    }

    const auto const_start = std::chrono::steady_clock::now();
    const double inverse_before_const = PhaseTimers::gradient_inverse_seconds;
    calculateGradientWithCovFunc(
        x, x_ind, uDdim, alpha, invC, *const_cov_fun, gdata, gprior,
        /*serial_per_rank=*/use_hssvd_gradient, training_geom, trace_factor);
    const double const_inverse_seconds =
        PhaseTimers::gradient_inverse_seconds - inverse_before_const;
    const double const_seconds =
        profile_gradient_split
            ? reduce_max_seconds(std::max(
                  0.0, elapsed_seconds(const_start) - const_inverse_seconds))
            : 0.0;

    const auto sexpat_start = std::chrono::steady_clock::now();
    const double inverse_before_sexpat = PhaseTimers::gradient_inverse_seconds;
    calculateGradientWithCovFunc(
        x, x_ind, uDdim, alpha, invC, *sexpat_cov_func, gdata, gprior,
        /*serial_per_rank=*/use_hssvd_gradient, training_geom, trace_factor);
    hutch_trace_W_ = nullptr;
    hutch_trace_Z_ = nullptr;
    const double sexpat_inverse_seconds =
        PhaseTimers::gradient_inverse_seconds - inverse_before_sexpat;
    const double sexpat_seconds =
        profile_gradient_split
            ? reduce_max_seconds(std::max(
                  0.0, elapsed_seconds(sexpat_start) - sexpat_inverse_seconds))
            : 0.0;

    // Gradient with respect to Gaussian likelihood function parameters
    // Evaluate the gradient from Gaussian likelihood
    FieldMatrixd gprior_lik;

#ifndef NDEBUG
    gpr::assertMsg(lik_gaussian != nullptr,
                   "Object of Gausian likelihood is not allocated!");
#endif
    lik_gaussian->evaluateLogPriorGradient(gprior_lik);

    if (gprior_lik.size() != 0) {
        gprior_lik *= -1.;
        gpr::field::appendRows(gprior, gprior_lik);
    }

#ifdef GPR_LINALG_SCALAPACK
    const bool use_solve_based_trace = true;
#else
    constexpr bool use_solve_based_trace = false;
#endif
    // Use the same guarded trace_factor as the covariance derivatives: when
    // prior_free_inverse, use_hssvd_gradient, a distributed factor, or a
    // missing/mismatched factor leaves trace_factor null, passing an empty
    // matrix avoids stale L and selects invC.trace() or the distributed trace.
    const EigenMatrix no_factor;
    appendLikelihoodNoiseGradient(
        alpha, invC, trace_factor != nullptr ? *trace_factor : no_factor,
        use_solve_based_trace, gdata, gprior);
    hssvd_trace_basis_ = nullptr;
    hssvd_trace_weighted_basis_ = nullptr;
    hssvd_trace_inv_noise_ = 0.0;
    hssvd_trace_direct_inverse_ = false;

    if (gprior.size() != 0) {
        if (gradient.rows() != gprior.size()) gradient.resize(gprior.size());
        gradient =
            Eigen::Map<const Eigen::VectorXd>(gdata.data(), gdata.size()) +
            Eigen::Map<const Eigen::VectorXd>(gprior.data(), gprior.size());
    }

    if (report_level >= 3 && mpiContext().nprocs == 1) {
        const double* inverse_data = invC.data();
        std::size_t inverse_size = static_cast<std::size_t>(invC.size());
#ifdef GPR_LINALG_SCALAPACK
        if (st.has_cached_inv()) {
            inverse_data = st.cached_inv();
            inverse_size = static_cast<std::size_t>(st.cached_inv_desc()[8]) *
                           st.local_cols(st.cached_inv_n());
        }
#endif
        std::fprintf(
            stderr,
            "[map-gradient] alpha=%016llx inverse=%016llx data=%016llx "
            "prior=%016llx result=%016llx\n",
            static_cast<unsigned long long>(
                fitComponentFingerprint(alpha.data(), alpha.size())),
            static_cast<unsigned long long>(
                fitComponentFingerprint(inverse_data, inverse_size)),
            static_cast<unsigned long long>(
                fitComponentFingerprint(gdata.data(), gdata.size())),
            static_cast<unsigned long long>(
                fitComponentFingerprint(gprior.data(), gprior.size())),
            static_cast<unsigned long long>(
                fitComponentFingerprint(gradient.data(), gradient.size())));
    }

    if (profile_gradient_split) {
        inverse_seconds +=
            reduce_max_seconds(const_inverse_seconds + sexpat_inverse_seconds);
        recordGradientProfileSplit(alpha_seconds, inverse_seconds,
                                   const_seconds, sexpat_seconds);
    }
}

double GaussianProcessRegression::traceInverseProduct(
    const EigenMatrix& factor, const EigenMatrix& observation_order,
    const detail::RigidDeflationState* deflation_override) const
{
    if (observation_order.rows() != observation_order.cols())
        return std::numeric_limits<double>::quiet_NaN();
    const detail::RigidDeflationState& active_deflation =
        deflation_override != nullptr ? *deflation_override : rigid_deflation_;
    if (active_deflation.isActiveForFullOrder(observation_order.rows()) &&
        factor.rows() == active_deflation.deflated_rows &&
        factor.cols() == active_deflation.deflated_rows) {
        EigenMatrix factor_order = observation_order;
        if (hasTrainingPermutation() &&
            static_cast<Eigen::Index>(training_permutation_.perm.size()) ==
                observation_order.rows()) {
            factor_order = gpr::permuteSymmetricMatrix(observation_order,
                                                       training_permutation_);
        }
        return linalg::trace_solve_product(
            factor, active_deflation.projectSymmetric(factor_order));
    }
    if (factor.rows() != observation_order.rows() ||
        factor.cols() != observation_order.cols())
        return std::numeric_limits<double>::quiet_NaN();
    if (hasTrainingPermutation() &&
        static_cast<Eigen::Index>(training_permutation_.perm.size()) ==
            factor.rows()) {
        return linalg::trace_solve_product(
            factor, gpr::permuteSymmetricMatrix(observation_order,
                                                training_permutation_));
    }
    return linalg::trace_solve_product(factor, observation_order);
}

}  // namespace gpr
