// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Slice-Laplace and PSIS-Laplace posterior caches plus the matched
// predict / variance entrypoints. Includes the INLA-Delta cache, the
// fit-from-scratch helper, and the calculatePotentialLaplace
// dispatcher that the main predict path delegates to.

#include "../GaussianProcessRegression.h"

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../LaplaceINLA.h"
#include "../laplace/PsisLaplace.h"
#include "../laplace/ScopedKernelState.h"
#include "../laplace/SliceSampler.h"
#include "Helpers.h"
#include "LaplacePosteriorTypes.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>
#include "../../linalg/Backend.h"
#include "../../linalg/ScalapackState.h"
#endif

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace gpr {

using detail::addConstantCovarianceBlock;
using detail::reduce_laplace_factor_vectors_in_grid_order;
using detail::symmetrizeObservedInformation;
using detail::writeBMAOutput;
using detail::writePredictionVectorToObservation;

bool GaussianProcessRegression::ensureSliceLaplacePosterior()
{
    // Route to the PSIS-Laplace path when use_psis_laplace_ is set.
    // Same cache, same downstream predict, different sampler. The
    // PSIS path produces the same SliceLaplaceState shape (theta /
    // alpha / L per sample) plus the per-sample importance weights
    // and the Pareto k_hat diagnostic. Vault note
    // PSIS_Laplace_Design_2026_05.org.
    if (use_psis_laplace_) return ensurePsisLaplacePosterior();

    // Reuse the LAPLACE-CCD arm's stamp/signature so the slice cache and
    // the CCD cache invalidate at the same boundaries (training-data
    // change, theta_* shift, kernel-state mutation, MPI rank change).
    // Mirrors ensureLaplacePosterior structurally.
    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        slice_laplace_state_.reset();
        return false;
    }
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        slice_laplace_state_->stamp.matches(stamp)) {
        return true;
    }

    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::VectorXd theta_init = packInlaHyperparameters();
    if (theta_init.size() == 0 || !theta_init.allFinite()) {
        slice_laplace_state_.reset();
        return false;
    }
    Eigen::VectorXd y_train = energy_and_gradient;
    if (y_train.size() == 0) {
        slice_laplace_state_.reset();
        return false;
    }

    // Snapshot kernel state; both log-target and alpha_fn mutate
    // (magn, ls, sigma2) per slice step. Restored at scope exit so
    // MAP-path callers see the original kernel.
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    const bool saved_theta_includes_noise =
        theta_includes_likelihood_noise_;

    // log-target: -NLML(theta). evaluateEnergyLocalOnly does an Eigen
    // LLT internally (no MPI collectives). Slice burst must be local-
    // per-rank like the SVGD per-particle oracle in
    // fitSVGDFromScratch -- the slice chain on rank k diverges from
    // rank k+1, so a collective inside the target would deadlock.
    auto log_target = [this, &y_train](const Eigen::VectorXd& theta) {
        const double e = evaluateEnergyLocalOnly(theta, R_matrix,
                                                 R_indices, y_train);
        if (!std::isfinite(e)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return -e;  // log p(theta | y) = -NLML
    };

    // alpha_fn: K(theta_k)^-1 y at the accepted theta_k. Slice
    // sampler's accept path always calls this immediately after a
    // log_target(theta) evaluation that succeeded with the SAME
    // theta. evaluateEnergyLocalOnly stashes the L factor into
    // local_llt_cached_* (Commit Q); reuse it here when theta matches
    // (the common case) -- 2 Cholesky factorisations per accepted
    // sample collapse to 1, additive on top of Commit P's chain
    // distribution.
    //
    // Side channel L_per_sample (Commit S, GPOptim-z1r2): per accepted
    // sample we also push the lower-triangular Cholesky factor used
    // for the alpha solve into a parallel vector. Consumed downstream
    // for the law-of-total-variance estimator in
    // calculateVarianceLaplaceSlice (within-sample variance term needs
    // K^{-1} k_cross per query, computed via two triangular solves
    // against the cached L_k).
    std::vector<EigenMatrix> L_per_sample;
    auto alpha_fn = [this, &y_train, &L_per_sample](
                        const Eigen::VectorXd& theta) {
        if (local_llt_cache_valid_ &&
            local_llt_cached_theta_.size() == theta.size() &&
            local_llt_cached_L_.rows() == y_train.size() &&
            local_llt_cached_theta_.isApprox(theta)) {
            // Same theta as the most recent successful local LLT;
            // reuse the cached L factor for K^{-1} y.
            const Eigen::VectorXd b =
                local_llt_cached_L_
                    .template triangularView<Eigen::Lower>()
                    .solve(y_train);
            const Eigen::VectorXd alpha =
                local_llt_cached_L_.transpose()
                    .template triangularView<Eigen::Upper>()
                    .solve(b);
            L_per_sample.push_back(local_llt_cached_L_);
            return alpha;
        }
        // Cache miss: fall back to a full local Cholesky.
        setParameters(theta);
        EigenMatrix C_local;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
        if (jitter_sigma2 > 0.0) {
            C_local.diagonal().array() += jitter_sigma2;
        }
        Eigen::LLT<EigenMatrix> llt(C_local);
        if (llt.info() != Eigen::Success) {
            return Eigen::VectorXd();  // signals failure to the sampler
        }
        EigenMatrix L =
            llt.matrixLLT().template triangularView<Eigen::Lower>();
        L_per_sample.push_back(L);
        return Eigen::VectorXd(llt.solve(y_train));
    };

    // Distribute M slice chains round-robin across MPI ranks (mirror of
    // Commit D's per-particle SVGD distribution). Each rank runs an
    // independent slice chain (different seed = different sample
    // trajectory; chains are independent by construction) producing
    // ~M / mpi_size samples; an Allgatherv at the end collects them
    // into the global cache. Per-rank wall on the slice burst drops
    // from M * burst to (M / mpi_size) * burst -- ideal mpi_size-x
    // speedup since chains have no cross-dependencies.
    int mpi_rank = 0;
    int mpi_size = 1;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    }
#endif

    const int M_total = std::max(1, slice_laplace_opts_.n_samples);
    const int M_per_rank =
        (M_total + mpi_size - 1) / mpi_size;  // ceil(M / mpi_size)

    laplace::SliceSamplerOptions per_rank_opts = slice_laplace_opts_;
    per_rank_opts.n_samples = M_per_rank;
    // Distinct seed per rank so chains diverge into different parts of
    // the posterior. Same logic as Commit D's seed offset by rank.
    per_rank_opts.seed = slice_laplace_opts_.seed +
                         static_cast<std::uint64_t>(mpi_rank) * 1009ULL;

    laplace::SliceSampler sampler(per_rank_opts);
    laplace::SliceSamplerState sampler_state;
    const bool ok_local = sampler.sample(theta_init, log_target, alpha_fn,
                                         sampler_state);
    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;

    bool any_failed = !ok_local || sampler_state.theta_samples.empty() ||
                      sampler_state.alpha_cache.size() !=
                          sampler_state.theta_samples.size();

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        // OR-reduce per-rank failure flag so any rank's failure aborts
        // the whole Allgather (avoids gathering uninitialised buffers).
        int local_fail = any_failed ? 1 : 0;
        int global_fail = 0;
        MPI_Allreduce(&local_fail, &global_fail, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        any_failed = (global_fail != 0);
    }
#endif

    if (any_failed) {
        slice_laplace_state_.reset();
        return false;
    }

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        const Eigen::Index p = theta_init.size();
        const Eigen::Index n = y_train.size();
        // Stack all M_per_rank theta and alpha samples into contiguous
        // buffers, then Allgatherv into the global stack. Use Allgather
        // (fixed M_per_rank per rank) -- the M_total = M_per_rank *
        // mpi_size convention pads up to the next multiple of mpi_size
        // so all ranks contribute the same count. The trailing
        // overshoot (if M_total > slice_laplace_opts_.n_samples) is
        // accepted; it just gives a slightly larger cache than asked.
        std::vector<double> theta_send(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(p));
        std::vector<double> alpha_send(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(n));
        for (int k = 0; k < M_per_rank; ++k) {
            const auto& theta_k = sampler_state.theta_samples[k];
            const auto& alpha_k = sampler_state.alpha_cache[k];
            std::copy(theta_k.data(), theta_k.data() + p,
                      theta_send.data() + static_cast<size_t>(k) * p);
            std::copy(alpha_k.data(), alpha_k.data() + n,
                      alpha_send.data() + static_cast<size_t>(k) * n);
        }

        std::vector<double> theta_recv(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(p));
        std::vector<double> alpha_recv(static_cast<size_t>(M_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(n));
        MPI_Allgather(theta_send.data(),
                      static_cast<int>(M_per_rank * p), MPI_DOUBLE,
                      theta_recv.data(),
                      static_cast<int>(M_per_rank * p), MPI_DOUBLE,
                      MPI_COMM_WORLD);
        MPI_Allgather(alpha_send.data(),
                      static_cast<int>(M_per_rank * n), MPI_DOUBLE,
                      alpha_recv.data(),
                      static_cast<int>(M_per_rank * n), MPI_DOUBLE,
                      MPI_COMM_WORLD);

        const int M_global = M_per_rank * mpi_size;
        sampler_state.theta_samples.clear();
        sampler_state.alpha_cache.clear();
        sampler_state.theta_samples.reserve(M_global);
        sampler_state.alpha_cache.reserve(M_global);
        for (int k = 0; k < M_global; ++k) {
            Eigen::VectorXd theta_k(p);
            Eigen::VectorXd alpha_k(n);
            std::copy(theta_recv.data() + static_cast<size_t>(k) * p,
                      theta_recv.data() + static_cast<size_t>(k + 1) * p,
                      theta_k.data());
            std::copy(alpha_recv.data() + static_cast<size_t>(k) * n,
                      alpha_recv.data() + static_cast<size_t>(k + 1) * n,
                      alpha_k.data());
            sampler_state.theta_samples.push_back(std::move(theta_k));
            sampler_state.alpha_cache.push_back(std::move(alpha_k));
        }
    }
#endif

    // L_samples (Commit S, GPOptim-z1r2): kept LOCAL only (per rank),
    // not Allgathered (each L is n x n doubles -- gathering across
    // ranks would cost mpi_size * M_per_rank * n^2 bytes Bcast, which
    // dominates the slice burst itself at PET-MAD scale). Each rank
    // owns L's for its OWN slice samples (theta_samples indices
    // [mpi_rank * M_per_rank, (mpi_rank+1) * M_per_rank)) and computes
    // its piece of the within-sample variance during predict, then
    // Reduce-averages across ranks. theta/alpha are globally
    // available everywhere; L's are partitioned.
    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->theta_samples = std::move(sampler_state.theta_samples);
    state->alpha_samples = std::move(sampler_state.alpha_cache);
    state->L_samples = std::move(L_per_sample);
    state->n_target_evals = sampler_state.n_target_evals;
    state->n_accepted = sampler_state.n_accepted;
    state->n_stuck = sampler_state.n_stuck;
    state->n_steps = sampler_state.n_steps;
    state->valid = true;
    slice_laplace_state_ = std::move(state);
    return true;
}

bool GaussianProcessRegression::ensurePsisLaplacePosterior()
{
    // PSIS-Laplace path: replaces the slice burst with K importance
    // samples drawn from the standard Laplace proposal q(theta) =
    // N(theta_MAP, H^{-1}). PSIS smooths the upper tail of the
    // weights and reports k_hat as the reliability diagnostic. SymPy
    // proof of the weighted LOTV identity used downstream:
    // python/tests/test_sympy_psis_laplace.py (P1-P6).
    //
    // Same cache-validity machinery as the slice path so the same
    // invalidation triggers (training-data, theta_*, kernel-state,
    // MPI rank) wipe both.
    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        slice_laplace_state_.reset();
        return false;
    }
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        slice_laplace_state_->stamp.matches(stamp)) {
        return true;
    }

    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::VectorXd theta_map = packInlaHyperparameters();
    if (theta_map.size() == 0 || !theta_map.allFinite()) {
        slice_laplace_state_.reset();
        return false;
    }
    Eigen::VectorXd y_train = energy_and_gradient;
    if (y_train.size() == 0) {
        slice_laplace_state_.reset();
        return false;
    }

    // Hessian H = -d^2 log p(theta | y) / dtheta^2 |_{theta_MAP}.
    // Use the same assembleExactHessian path the LAPLACE-CCD arm
    // uses (Williams-Rasmussen 5.9 directional curvature with
    // polarisation-identity recovery of the off-diagonal entries).
    const int p_dim = static_cast<int>(theta_map.size());
    Eigen::VectorXd y_for_curv =
        energy_and_gradient.size() > 0 ? energy_and_gradient : b;
    Eigen::MatrixXd H;
    if (!assembleExactHessian(R_indices, R_matrix, y_for_curv, p_dim, H)) {
        slice_laplace_state_.reset();
        return false;
    }
    if (!symmetrizeObservedInformation(H)) {
        slice_laplace_state_.reset();
        return false;
    }

    // Snapshot kernel state; log_target / alpha_fn mutate the kernel
    // per-sample and the dtor restores at scope exit.
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    const bool saved_theta_includes_noise =
        theta_includes_likelihood_noise_;

    auto log_target = [this, &y_train](const Eigen::VectorXd& theta) {
        const double e = evaluateEnergyLocalOnly(theta, R_matrix,
                                                 R_indices, y_train);
        if (!std::isfinite(e)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return -e;  // log p(theta | y) = -NLML(theta)
    };

    std::vector<EigenMatrix> L_per_sample;
    auto alpha_fn = [this, &y_train, &L_per_sample](
                        const Eigen::VectorXd& theta) {
        if (local_llt_cache_valid_ &&
            local_llt_cached_theta_.size() == theta.size() &&
            local_llt_cached_L_.rows() == y_train.size() &&
            local_llt_cached_theta_.isApprox(theta)) {
            const Eigen::VectorXd b_solve =
                local_llt_cached_L_
                    .template triangularView<Eigen::Lower>()
                    .solve(y_train);
            const Eigen::VectorXd alpha =
                local_llt_cached_L_.transpose()
                    .template triangularView<Eigen::Upper>()
                    .solve(b_solve);
            L_per_sample.push_back(local_llt_cached_L_);
            return alpha;
        }
        setParameters(theta);
        EigenMatrix C_local;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
        if (jitter_sigma2 > 0.0) {
            C_local.diagonal().array() += jitter_sigma2;
        }
        Eigen::LLT<EigenMatrix> llt(C_local);
        if (llt.info() != Eigen::Success) return Eigen::VectorXd();
        EigenMatrix L =
            llt.matrixLLT().template triangularView<Eigen::Lower>();
        L_per_sample.push_back(L);
        return Eigen::VectorXd(llt.solve(y_train));
    };

    // Distribute the K samples across MPI ranks the same way the
    // slice burst does: each rank draws K_per_rank samples with a
    // distinct RNG seed (rank * 1009 offset), evaluates them locally,
    // then Allgathers theta + alpha + log_w. L_samples stay local
    // (memory: avoid mpi_size * K_per_rank * n^2 Bcast).
    int mpi_rank = 0;
    int mpi_size = 1;
#ifdef GPR_LINALG_SCALAPACK
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
    }
#endif

    // Sample distribution: random IS draws split across ranks for
    // ideal scaling; deterministic axial grid runs the same K = 1 +
    // 2 p samples on every rank (no Allgather, no per-rank seed
    // offset) so the predict variance is bit-stable across np. The
    // np-fragility of the random PSIS path was traced to the rank
    // seed offset producing different sample sets at np=4 vs np=16
    // that fired the variance gate on different points. With a
    // deterministic grid every rank computes the SAME 9 NLML values
    // and gets the SAME variance gate decision -- np-reproducible by
    // construction.
    const bool deterministic = psis_laplace_opts_.deterministic_axial_grid;
    const int K_total = std::max(1, psis_laplace_opts_.n_samples);
    const int K_per_rank =
        deterministic ? K_total : (K_total + mpi_size - 1) / mpi_size;

    laplace::PsisLaplaceOptions per_rank_opts = psis_laplace_opts_;
    per_rank_opts.n_samples = K_per_rank;
    per_rank_opts.seed =
        deterministic
            ? psis_laplace_opts_.seed
            : (psis_laplace_opts_.seed +
               static_cast<std::uint64_t>(mpi_rank) * 1009ULL);

    laplace::PsisLaplace sampler(per_rank_opts);
    laplace::PsisLaplaceState psis_state;
    const bool ok_local =
        sampler.fit(theta_map, H, log_target, alpha_fn, psis_state);

    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;

    bool any_failed = !ok_local || !psis_state.valid ||
                      psis_state.theta_samples.empty();

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        int local_fail = any_failed ? 1 : 0;
        int global_fail = 0;
        MPI_Allreduce(&local_fail, &global_fail, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        any_failed = (global_fail != 0);
    }
#endif

    if (any_failed) {
        slice_laplace_state_.reset();
        return false;
    }

    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->theta_samples = std::move(psis_state.theta_samples);
    state->alpha_samples = std::move(psis_state.alpha_samples);
    state->L_samples = std::move(L_per_sample);

#ifdef GPR_LINALG_SCALAPACK
    if (!deterministic && mpi_up && mpi_size > 1) {
        const Eigen::Index p_h = theta_map.size();
        const Eigen::Index n_y = y_train.size();
        // Allgather theta, alpha, and log-weights across ranks. Same
        // pattern as the slice path.
        std::vector<double> theta_send(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(p_h));
        std::vector<double> alpha_send(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(n_y));
        std::vector<double> logw_send(static_cast<size_t>(K_per_rank));
        for (int k = 0; k < K_per_rank; ++k) {
            const auto& theta_k = state->theta_samples[k];
            const auto& alpha_k = state->alpha_samples[k];
            std::copy(theta_k.data(), theta_k.data() + p_h,
                      theta_send.data() + static_cast<size_t>(k) * p_h);
            if (alpha_k.size() == n_y) {
                std::copy(
                    alpha_k.data(), alpha_k.data() + n_y,
                    alpha_send.data() + static_cast<size_t>(k) * n_y);
            }
            logw_send[k] = psis_state.log_weights_raw[k];
        }
        std::vector<double> theta_recv(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(p_h));
        std::vector<double> alpha_recv(static_cast<size_t>(K_per_rank) *
                                       static_cast<size_t>(mpi_size) *
                                       static_cast<size_t>(n_y));
        std::vector<double> logw_recv(static_cast<size_t>(K_per_rank) *
                                      static_cast<size_t>(mpi_size));
        MPI_Allgather(theta_send.data(),
                      static_cast<int>(K_per_rank * p_h), MPI_DOUBLE,
                      theta_recv.data(),
                      static_cast<int>(K_per_rank * p_h), MPI_DOUBLE,
                      MPI_COMM_WORLD);
        MPI_Allgather(alpha_send.data(),
                      static_cast<int>(K_per_rank * n_y), MPI_DOUBLE,
                      alpha_recv.data(),
                      static_cast<int>(K_per_rank * n_y), MPI_DOUBLE,
                      MPI_COMM_WORLD);
        MPI_Allgather(logw_send.data(), K_per_rank, MPI_DOUBLE,
                      logw_recv.data(), K_per_rank, MPI_DOUBLE,
                      MPI_COMM_WORLD);

        const int K_global = K_per_rank * mpi_size;
        state->theta_samples.clear();
        state->alpha_samples.clear();
        state->theta_samples.reserve(K_global);
        state->alpha_samples.reserve(K_global);
        std::vector<double> log_w_global(K_global);
        for (int k = 0; k < K_global; ++k) {
            Eigen::VectorXd theta_k(p_h);
            Eigen::VectorXd alpha_k(n_y);
            std::copy(theta_recv.data() + static_cast<size_t>(k) * p_h,
                      theta_recv.data() + static_cast<size_t>(k + 1) * p_h,
                      theta_k.data());
            std::copy(alpha_recv.data() + static_cast<size_t>(k) * n_y,
                      alpha_recv.data() + static_cast<size_t>(k + 1) * n_y,
                      alpha_k.data());
            log_w_global[k] = logw_recv[k];
            state->theta_samples.push_back(std::move(theta_k));
            state->alpha_samples.push_back(std::move(alpha_k));
        }
        // Re-normalise weights across the global K. PSIS k_hat is
        // computed locally on each rank's K_per_rank; for the cache
        // we re-derive it from the global weights.
        state->sample_weights = laplace::selfNormalisedWeights(log_w_global);
        std::vector<double> w_sorted = state->sample_weights;
        std::sort(w_sorted.begin(), w_sorted.end(),
                  std::greater<double>());
        const int M_pareto = std::min(
            std::max(K_global / 5, 4), K_global - 1);
        state->k_hat =
            laplace::estimateParetoKHat(w_sorted, M_pareto);
    } else
#endif
    {
        state->sample_weights = std::move(psis_state.weights);
        state->k_hat = psis_state.k_hat;
    }
    state->psis_reliable = (state->k_hat <= psis_laplace_opts_.k_hat_threshold);
    state->n_target_evals = psis_state.n_target_evals;
    // Stash the upper Cholesky of the hyperparameter Hessian H = U^T U
    // computed at theta_MAP. Consumed by the Laplace-driven skip-SCG
    // predicate (computeLaplaceSkipScgShiftNorm) so the predicate has
    // access to ||H^-1 g_new||_H without needing a separate
    // ensureDeltaMethodLaplacePosterior fit. Cheap (one p x p LLT,
    // p = O(10)) and reuses H already assembled above.
    {
        Eigen::LLT<Eigen::MatrixXd> llt_H(H);
        if (llt_H.info() == Eigen::Success) {
            state->hessian_chol_U = llt_H.matrixU();
        }
    }
    state->valid = true;
    slice_laplace_state_ = std::move(state);
    return true;
}

bool GaussianProcessRegression::runSliceLaplacePredict(Observation& image1,
                                                       bool want_variance)
{
    if (!ensureSliceLaplacePosterior()) return false;
    if (!slice_laplace_state_ || !slice_laplace_state_->valid) return false;

    const Index_t N_im = static_cast<Index_t>(image1.R.rows());
    const Index_t D = static_cast<Index_t>(image1.R.cols());
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    const Eigen::Index n_query = R_mod.rows();
    const Eigen::Index expected =
        static_cast<Eigen::Index>(N_im) * (D + 1);
    if (n_query != expected) return false;

    // Snapshot kernel state; per-sample setParameters mutates and we
    // restore at scope exit so subsequent MAP-path predicts see the
    // original kernel.
    laplace::ScopedKernelState predict_guard(*sexpat_cov_func, sigma2,
                                             lik_gaussian.get());

    const auto& thetas = slice_laplace_state_->theta_samples;
    const auto& alphas = slice_laplace_state_->alpha_samples;
    const std::size_t M = thetas.size();
    if (M == 0 || alphas.size() != M) return false;

    // Per-sample posterior weights. Slice arm leaves sample_weights
    // empty -> treat as uniform 1/M (the unweighted LOTV form). PSIS
    // arm provides the importance weights from N(theta_MAP, H^{-1});
    // sympy proof of the weighted LOTV identity P2/P3 in
    // python/tests/test_sympy_psis_laplace.py.
    const auto& w_in = slice_laplace_state_->sample_weights;
    std::vector<double> w(M);
    if (w_in.size() == M) {
        std::copy(w_in.begin(), w_in.end(), w.begin());
    } else {
        std::fill(w.begin(), w.end(), 1.0 / static_cast<double>(M));
    }

    // Per-sample mean: mu_k = K_train_query(theta_k)^T * alpha_k.
    // Weighted posterior predictive mean = sum_k w_k mu_k.
    // For variance: also accumulate sum_k w_k mu_k^2 so we can form
    // the between-sample variance Var_theta[mu(theta)] in one pass.
    Eigen::VectorXd mu_sum = Eigen::VectorXd::Zero(n_query);
    Eigen::VectorXd mu_sq_sum =
        want_variance ? Eigen::VectorXd::Zero(n_query)
                      : Eigen::VectorXd();

    // Alpha-K mean accumulator (Schmitz/Chmiela JPCL 2022 eq.6) for the
    // !want_variance branch. The variance branch needs K_train_query
    // materialised in the within-sample triangular solve below, so it
    // keeps the mat-vec form for cache reuse. Mirrors the calculate-
    // Potential alpha-K branch (Predict.cpp:271, GPR_ALPHA_K_GG); same
    // SexpAt + ConstantCF split.
    const Index_t D_im = D;
    const Eigen::Index num_train_pts =
        (D_im > 0) ? R_matrix.rows() / (D_im + 1) : R_matrix.rows();
    const bool alpha_k_slice_mean =
        !want_variance && sexpat_cov_func != nullptr && num_train_pts > 0 &&
        R_matrix.rows() == num_train_pts * (D_im + 1);

    for (std::size_t k = 0; k < M; ++k) {
        if (thetas[k].size() == 0 || alphas[k].size() == 0) continue;
        setParameters(thetas[k]);

        Eigen::VectorXd mu_k(n_query);
        if (alpha_k_slice_mean && alphas[k].size() == R_matrix.rows()) {
            // SexpAt alpha-K contraction.
            Eigen::VectorXd mu_E_out = Eigen::VectorXd::Zero(N_im);
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                          Eigen::RowMajor>
                mu_G_out = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                         Eigen::RowMajor>::Zero(N_im, D);
            sexpat_cov_func->predictMeanAlphaK(
                R_matrix.topRows(num_train_pts), image1.R,
                alphas[k].head(num_train_pts), alphas[k], mu_E_out,
                mu_G_out);
            // ConstantCF contribution via the existing accumulator.
            Eigen::VectorXd uDdim, uDdim2;
            extractUniqueIndices(R_indices, uDdim);
            extractUniqueIndices(R_mod_ind, uDdim2);
            Eigen::VectorXd const_contrib =
                Eigen::VectorXd::Zero(n_query);
            accumulateCrossCovarianceMatVecLocal(
                R_matrix, R_mod, R_indices, uDdim, R_mod_ind, uDdim2,
                *const_cov_fun, alphas[k], const_contrib);
            // Splice SexpAt mu_E / mu_G into the (E_0..E_{N-1},
            // G_{m=0,d=0}, ..., G_{m=N-1,d=D-1}) layout.
            mu_k.setZero();
            for (Index_t m = 0; m < N_im; ++m) {
                mu_k(m) = mu_E_out(m) + const_contrib(m);
            }
            for (Index_t d = 0; d < D; ++d) {
                for (Index_t m = 0; m < N_im; ++m) {
                    const Eigen::Index idx = N_im + d * N_im + m;
                    mu_k(idx) = mu_G_out(m, d) + const_contrib(idx);
                }
            }
        } else {
            EigenMatrix K_train_query;
            evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                     K_train_query);
            // K_train_query is (n_train x n_query); align dims with alpha_k.
            if (K_train_query.rows() != alphas[k].size()) continue;
            mu_k = K_train_query.transpose() * alphas[k];
        }
        if (mu_k.size() != n_query) continue;

        mu_sum += w[k] * mu_k;
        if (want_variance)
            mu_sq_sum.array() += w[k] * mu_k.array().square();
    }

    const Eigen::VectorXd mu_avg = mu_sum;

    if (want_variance) {
        // Law-of-total-variance estimator (Commit S, GPOptim-z1r2):
        //   Var(y* | y) = E_theta[ Var(y* | y, theta) ]
        //              + Var_theta[ E(y* | y, theta) ]
        // The first term (within-sample) needs K(theta_k)^-1 k_cross
        // per cached theta per query point; computed via two
        // triangular solves on the cached L_k (Commit S extends
        // SliceLaplaceState to hold L per local sample). The second
        // term (between-sample) is the same one Commit J computed.
        //
        // Within-sample term is partitioned across MPI ranks: each
        // rank owns L_samples for its M_per_rank local slice samples
        // and contributes its piece of the average; MPI_Allreduce
        // sum + divide by M_global gives the global average. Between-
        // sample term uses the global theta/alpha already Allgathered
        // by Commit P, so each rank can compute it independently.
        const auto& L_local = slice_laplace_state_->L_samples;
        const std::size_t M_local = L_local.size();

        // Local within-sample accumulator. Each rank's L_local[i]
        // corresponds to global theta_samples[mpi_rank * M_per_rank + i]
        // (per the partitioning convention in ensureSliceLaplacePosterior).
        Eigen::VectorXd within_sample_local =
            Eigen::VectorXd::Zero(n_query);
        int mpi_rank = 0;
        int mpi_size = 1;
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
            MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
        }
#endif
        // Deterministic-grid mode: every rank holds ALL M samples
        // (no rank partition; each rank has the same L_local), so
        // the within-sample loop iterates ALL M samples on every
        // rank. The kernel evaluation runs distributed (do_reduce =
        // true) with consistent iteration counts across ranks. The
        // trailing Allreduce on within_sample_local is skipped --
        // all ranks already compute the same value redundantly.
        const bool deterministic_layout =
            use_psis_laplace_ &&
            psis_laplace_opts_.deterministic_axial_grid;
        const std::size_t M_per_rank =
            deterministic_layout
                ? M
                : (M + static_cast<std::size_t>(mpi_size) - 1) /
                      static_cast<std::size_t>(mpi_size);
        const std::size_t local_base =
            deterministic_layout
                ? 0
                : static_cast<std::size_t>(mpi_rank) * M_per_rank;

        for (std::size_t i = 0; i < M_local; ++i) {
            const std::size_t k_global = local_base + i;
            if (k_global >= M) break;
            const auto& theta_k = thetas[k_global];
            const auto& L_k = L_local[i];
            if (theta_k.size() == 0 || L_k.rows() == 0) continue;
            setParameters(theta_k);

            // Cross-cov K(X_train, X_query; theta_k): n_train x n_query.
            EigenMatrix K_train_query;
            evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                     K_train_query);

            // Within-sample variance per query point:
            //   sigma2_k(x*) = k(x*, x*; theta_k)
            //                - k_cross^T K(theta_k)^-1 k_cross
            // Compute K(theta_k)^-1 k_cross via two triangular solves
            // on cached L_k. Then take per-column squared norms of the
            // intermediate forward-solve vector for the quadratic
            // term: ||L^-1 k_cross||^2 = k_cross^T K^-1 k_cross.
            const EigenMatrix beta = L_k
                .template triangularView<Eigen::Lower>()
                .solve(K_train_query);
            // Per query point j: k_diag(j) - sum_i beta(i,j)^2
            const Eigen::VectorXd quad_form =
                beta.colwise().squaredNorm().transpose();

            // Diagonal kernel evaluation at the query points.
            EigenMatrix K_query_query;
            evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, K_query_query,
                                             /*serial_per_rank=*/true);
            const Eigen::VectorXd k_diag = K_query_query.diagonal();

            const Eigen::VectorXd sigma2_k =
                (k_diag - quad_form).cwiseMax(0.0);
            // Weighted sum: w_k * sigma_k^2. Slice arm w_k = 1/M
            // recovers the unweighted average post-Allreduce. PSIS arm
            // uses the per-sample importance weight directly.
            within_sample_local += w[k_global] * sigma2_k;
        }

#ifdef GPR_LINALG_SCALAPACK
        // Sum-reduce the per-rank within-sample contribution. The
        // alpha + theta global cache means every rank computes the
        // same between-sample variance independently below; only the
        // within-sample term needs a collective. Skipped in
        // deterministic-grid layout because every rank already
        // computed the same total over all M samples (no rank
        // partition).
        if (!deterministic_layout && mpi_up && mpi_size > 1) {
            MPI_Allreduce(MPI_IN_PLACE, within_sample_local.data(),
                          static_cast<int>(n_query), MPI_DOUBLE,
                          MPI_SUM, MPI_COMM_WORLD);
        }
#endif
        // Weights already contain the 1/M factor (uniform when slice,
        // PSIS-normalised when PSIS) so the within_sample_local sum is
        // already the weighted average after Allreduce.
        Eigen::VectorXd within_sample_avg = within_sample_local;

        // Between-sample variance: sum_k w_k mu_k^2 - (sum_k w_k mu_k)^2.
        // Sympy proof: test_P2_weighted_LOTV_identity_K3.
        Eigen::VectorXd between_sample =
            mu_sq_sum - mu_avg.array().square().matrix();
        between_sample = between_sample.cwiseMax(0.0);

        Eigen::VectorXd var_avg = within_sample_avg + between_sample;
        var_avg = var_avg.cwiseMax(0.0);  // clip round-off negatives
        writeBMAOutput(var_avg, N_im, D, image1);
    } else {
        writeBMAOutput(mu_avg, N_im, D, image1);
    }
    return true;
}

void GaussianProcessRegression::calculatePotentialLaplaceSlice(
    Observation& image1)
{
    if (!runSliceLaplacePredict(image1, /*want_variance=*/false)) {
        calculatePotential(image1);
        return;
    }
    ++num_of_potential_calls;
}

void GaussianProcessRegression::calculateVarianceLaplaceSlice(
    Observation& image1)
{
    if (!runSliceLaplacePredict(image1, /*want_variance=*/true)) {
        calculateVariance(image1);
        return;
    }
}

bool GaussianProcessRegression::ensureLaplaceDeltaCache()
{
    // INLA Gaussian-mode delta-method variance cache (Rue 2009 sec
    // 3.2; GPstuff INLA mode 0 'gaussian'). Stores at theta_MAP:
    //   - U_H : upper-triangular Cholesky of the Hessian H = U^T U
    //   - dalpha_dtheta[j] = -K^{-1} (dK/dtheta_j) alpha for j=1..p
    // Per-call delta variance per query x*:
    //   g(x*)_j = k_cross(X, x*; theta_MAP)^T dalpha_dtheta[j]
    //   delta_var = ||U^{-T} g||^2
    // (Drops the (dk_cross/dtheta)^T alpha term; this is exact for
    // noise hyperparameters and a controlled approximation for
    // length-scale hyperparameters in the sharply-peaked-posterior
    // regime that the Laplace approximation already assumes.)
    //
    // Cache is keyed on the same LaplacePosteriorStamp as the slice/
    // PSIS path so it invalidates on training-data, theta_MAP, kernel
    // state, or MPI rank changes.

    const LaplacePosteriorStamp stamp = currentLaplacePosteriorStamp();
    if (!stamp.validForPosterior()) {
        slice_laplace_state_.reset();
        return false;
    }
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        slice_laplace_state_->delta_method &&
        slice_laplace_state_->stamp.matches(stamp)) {
        return true;
    }

    if (R_matrix.size() == 0 || sexpat_cov_func == nullptr) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::VectorXd theta_map = packInlaHyperparameters();
    if (theta_map.size() == 0 || !theta_map.allFinite()) {
        slice_laplace_state_.reset();
        return false;
    }
    const Eigen::Index p = theta_map.size();

    // Need MAP-side training Cholesky L and alpha (b). Both are
    // populated by the standard MAP fit path. If they are missing,
    // call calculateMeanPrediction to populate b.
    if (energy_and_gradient.size() == 0) {
        slice_laplace_state_.reset();
        return false;
    }
    if (b.size() != energy_and_gradient.size() || L.rows() == 0) {
        calculateMeanPrediction(energy_and_gradient);
    }
    if (b.size() == 0 || L.rows() == 0) {
        slice_laplace_state_.reset();
        return false;
    }

    // Hessian H = -d^2 log p(theta | y) / dtheta^2 |_{theta_MAP}.
    Eigen::MatrixXd H;
    if (!assembleExactHessian(R_indices, R_matrix, energy_and_gradient,
                              static_cast<int>(p), H)) {
        slice_laplace_state_.reset();
        return false;
    }
    if (!symmetrizeObservedInformation(H)) {
        slice_laplace_state_.reset();
        return false;
    }

    // Cholesky H = U^T U, with jitter retry for borderline-PD H.
    Eigen::LLT<Eigen::MatrixXd> llt_H(H);
    if (llt_H.info() != Eigen::Success) {
        double jitter = 1.0e-9;
        bool ok = false;
        while (jitter <= 1.0e-3) {
            Eigen::MatrixXd Hj = H;
            Hj.diagonal().array() += jitter;
            llt_H.compute(Hj);
            if (llt_H.info() == Eigen::Success) { ok = true; break; }
            jitter *= 10.0;
        }
        if (!ok) {
            slice_laplace_state_.reset();
            return false;
        }
    }
    const Eigen::MatrixXd U_H = llt_H.matrixU();

    // dK/dtheta_j on training cov. calculateGradOfCovMatrix returns
    // the analytical kernel partials in log-space (matching the SCG
    // gradient convention). Note: this uses the value-only cov
    // gradient; for derivative-augmented training observations the
    // partial w.r.t. the value-block dominates and the derivative-
    // block correction is small in the well-conditioned regime
    // (sympy proof D2: delta method is the leading O(sigma^2) Taylor
    // term, higher-order corrections are O(sigma^4)).
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    setParameters(theta_map);
    // calculateGradOfCovMatrix returns FieldMatrixd (RowMajor) per
    // parameter; the matvec dKj * b works regardless of storage
    // since Eigen handles mixed-layout binary ops.
    std::vector<FieldMatrixd> dK_dtheta;
    {
        Coord R_train_coord = R_matrix;
        Coord R_train_coord_copy = R_matrix;
        sexpat_cov_func->calculateGradOfCovMatrix(R_train_coord,
                                                  R_train_coord_copy,
                                                  dK_dtheta);
    }

    // dalpha/dtheta_j = -L^{-T} L^{-1} (dK/dtheta_j alpha).
    // Cached training Cholesky L gives both solves in O(N^2) each.
    std::vector<Eigen::VectorXd> dalpha_dtheta;
    dalpha_dtheta.reserve(dK_dtheta.size());
    const Eigen::Index n_train = b.size();
    const auto L_lower = L.template triangularView<Eigen::Lower>();
    const auto L_upper_T = L.transpose().template triangularView<Eigen::Upper>();
    for (std::size_t j = 0; j < dK_dtheta.size(); ++j) {
        const FieldMatrixd& dKj = dK_dtheta[j];
        if (dKj.rows() != n_train || dKj.cols() != n_train) {
            // Kernel partial dim mismatch (likely a derivative-aware
            // kernel that uses a different layout); fall back to MAP.
            slice_laplace_state_.reset();
            return false;
        }
        const Eigen::VectorXd v = dKj * b;          // (dK/dtheta_j) alpha
        const Eigen::VectorXd t = L_lower.solve(v);  // L^{-1} v
        Eigen::VectorXd dalpha_j = L_upper_T.solve(t);  // L^{-T} L^{-1} v
        dalpha_j *= -1.0;
        dalpha_dtheta.push_back(std::move(dalpha_j));
    }
    fit_guard.restore();

    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->delta_method = true;
    state->theta_samples = {theta_map};
    state->alpha_samples = {b};
    state->L_samples = {L};
    state->hessian_chol_U = U_H;
    state->dalpha_dtheta = std::move(dalpha_dtheta);
    state->valid = true;
    slice_laplace_state_ = std::move(state);
    return true;
}

void GaussianProcessRegression::calculateVarianceLaplaceDelta(
    Observation& image1)
{
    // Step 1: standard MAP within-sample variance (writes per-query
    // variance into image1.E and image1.G). This is the sigma^2 at
    // theta_MAP, accounting for the GP's epistemic uncertainty given
    // a fixed theta.
    calculateVariance(image1);

    // Step 2: add the delta-method between-sample variance from the
    // INLA Gaussian quadrature. Cheap analytical formula -- per-query
    // cost is p matvecs of size n_train against cached
    // dalpha/dtheta_j vectors plus a p^2 quadratic form via U_H.
    if (!ensureLaplaceDeltaCache()) {
        // Cache build failed (e.g. derivative-aware kernel partial
        // not supported); fall back to within-sample-only variance,
        // already written by calculateVariance above.
        return;
    }
    const auto& state = *slice_laplace_state_;
    const std::size_t p = state.dalpha_dtheta.size();
    if (p == 0) return;

    // Cross-covariance K(X_train, X_query; theta_MAP). Reuse the
    // standard predict path to assemble.
    Index_t N_im = static_cast<Index_t>(image1.R.rows());
    Index_t D = static_cast<Index_t>(image1.R.cols());
    EigenMatrix R_mod;
    Eigen::VectorXd R_mod_ind;
    aux::AuxiliaryFunctionality aux_func;
    aux_func.assembleMatrixOfRepetitiveCoordinates(image1.R, R_mod, R_mod_ind);

    laplace::ScopedKernelState predict_guard(*sexpat_cov_func, sigma2,
                                             lik_gaussian.get());
    setParameters(state.theta_samples[0]);

    EigenMatrix K_train_query;
    evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                             K_train_query);

    // Layout note: K_train_query is (n_train x n_query). The query
    // axis (columns) is what assembleMatrixOfRepetitiveCoordinates
    // lays out as (N_im energies, then N_im * D gradient components,
    // col-major) -- so the first N_im entries of delta_var (a
    // n_query-length vector) are the per-atom energy variance and
    // the trailing N_im * D entries are the per-atom-component
    // gradient variance. The gate consumes image1.E only, but
    // image1.G is updated alongside for consistency with the slice/
    // PSIS predict path's writeBMAOutput convention.
    const Eigen::Index n_query = K_train_query.cols();

    // g matrix (n_query x p): g(:, j) = K_train_query^T dalpha_dtheta[j].
    // Per-query g_q is a p-vector; delta_var_q = ||U_H^{-T} g_q||^2.
    Eigen::MatrixXd G(n_query, p);
    for (std::size_t j = 0; j < p; ++j) {
        const auto& da = state.dalpha_dtheta[j];
        if (da.size() != K_train_query.rows()) return;
        G.col(static_cast<Eigen::Index>(j)) = K_train_query.transpose() * da;
    }

    // Solve U_H^T u = g(q, :) for each query q. Equivalently, solve
    // the entire (n_query x p) system at once: U_H^T U_dummy^T = G^T,
    // i.e. (U_H_lower) X = G^T  -> X has same shape as G^T (p x n_q).
    // Then delta_var(q) = ||X(:, q)||^2.
    //
    // Conditioning gate. When the Hessian H of the NLML is poorly
    // conditioned at the current theta_MAP (small training-set
    // regime, or near a flat ridge of the NLML), U_H^{-T} amplifies
    // the gradient vector g(q, :) without limit and delta_var blows
    // up to physically meaningless magnitudes (observed 1e15 to 1e17
    // eV^2 vs MAP variance of order 1 eV^2 on Baker-NEB 01_hcn outer
    // iters 0 to 8). Two complementary guards:
    //   (1) skip the DELTA correction when min(diag(U_H)) is below a
    //       tolerance (Hessian effectively singular along some
    //       direction); the MAP variance alone is the best estimate
    //       we have in that regime.
    //   (2) clip per-query delta_var to a constant multiple of
    //       max(magnSigma2, 1e-12) so even a marginal H doesn't push
    //       the corrected variance past a physically sensible cap.
    //
    // Env knobs: GPR_OPTIM_DELTA_UH_MIN_DIAG (default 1e-6) gates (1);
    // GPR_OPTIM_DELTA_MAX_RATIO (default 100.0) sets (2). Both
    // disabled when their env var is set to a non-positive value.
    const auto U_H_T_lower =
        state.hessian_chol_U.transpose().template triangularView<Eigen::Lower>();
    double min_uh_diag_floor = 1e-6;
    if (const char* env = std::getenv("GPR_OPTIM_DELTA_UH_MIN_DIAG")) {
        const double v = std::atof(env);
        if (v >= 0.0) min_uh_diag_floor = v;
    }
    const double min_uh_diag =
        state.hessian_chol_U.diagonal().cwiseAbs().minCoeff();
    Eigen::VectorXd delta_var = Eigen::VectorXd::Zero(n_query);
    if (!(min_uh_diag_floor > 0.0) || min_uh_diag >= min_uh_diag_floor) {
        const Eigen::MatrixXd X =
            U_H_T_lower.solve(G.transpose());  // (p x n_q)
        delta_var = X.colwise().squaredNorm().transpose();  // (n_query)
        delta_var = delta_var.cwiseMax(0.0);

        double max_ratio = 100.0;
        if (const char* env = std::getenv("GPR_OPTIM_DELTA_MAX_RATIO")) {
            const double v = std::atof(env);
            if (v >= 0.0) max_ratio = v;
        }
        if (max_ratio > 0.0 && sexpat_cov_func != nullptr) {
            const double magn = sexpat_cov_func->getMagnSigma2();
            const double cap = max_ratio * std::max(magn, 1e-12);
            if (std::isfinite(cap)) {
                delta_var = delta_var.cwiseMin(cap);
            }
        }
    }
    // delta_var stays zero when the conditioning gate fires; the
    // caller then uses MAP variance unchanged for the image1.E slot.

    // Add delta_var to image1.E (energy variance per atom) and
    // image1.G (gradient variance per atom-component). The gate
    // currently only consults image1.E but image1.G stays consistent.
    // Layout follows the BMA writer: first N_im entries = energy,
    // next N_im * D entries = gradient (col-major).
    if (delta_var.size() < static_cast<Eigen::Index>(N_im)) return;
    for (Index_t i = 0; i < N_im; ++i) {
        image1.E(0, i) += delta_var(static_cast<Eigen::Index>(i));
    }
    if (delta_var.size() ==
        static_cast<Eigen::Index>(N_im) * (D + 1)) {
        for (Index_t i = 0; i < N_im; ++i) {
            for (Index_t d = 0; d < D; ++d) {
                const Eigen::Index idx =
                    static_cast<Eigen::Index>(N_im) +
                    static_cast<Eigen::Index>(d) *
                        static_cast<Eigen::Index>(N_im) +
                    static_cast<Eigen::Index>(i);
                if (idx < delta_var.size()) {
                    image1.G(i, d) += delta_var(idx);
                }
            }
        }
    }
}

bool GaussianProcessRegression::fitLaplaceFromScratch(LaplaceINLA& out)
{
    // Extract theta_star from the current kernel state. The Laplace
    // mixture over hyperparameters sits in LOG-space to match the SCG
    // parameterisation (SCG optimises in log-space; eigendecomposition
    // and CCD grid stretch the Gaussian approximation there).
    //
    // Convention: theta = (log magnSigma2, log lengthscales...).
    if (sexpat_cov_func == nullptr) return false;
    const Eigen::VectorXd theta_star = packInlaHyperparameters();
    if (theta_star.size() == 0 || !theta_star.allFinite()) return false;

    // Hessian at MAP via polarisation on evaluateDirectionalCurvature.
    // Pass the actual training targets (energy_and_gradient) so the
    // directional oracle's `if (b.rows() != y.rows())
    // calculateMeanPrediction(y)` guard fires correctly when b is stale.
    const int p = static_cast<int>(theta_star.size());
    Eigen::VectorXd y_for_curv;
    if (energy_and_gradient.size() > 0) y_for_curv = energy_and_gradient;
    else if (b.size() > 0) y_for_curv = b;  // solved target fallback
    Eigen::MatrixXd H;
    const bool hessian_ok =
        assembleExactHessian(R_indices, R_matrix, y_for_curv, p, H);
    if (!hessian_ok) return false;
    if (!symmetrizeObservedInformation(H)) return false;

    try {
        out.setTheta0(theta_star);
        out.setHessian(H);
        // Axial-only CCD grid (1 + 2p points = 9 at p = 4) instead of
        // the full 1 + 2p + 2^p (= 25) grid. Drops 16 of the 25
        // per-call Cholesky factorisations the LAPLACE-mixture predict
        // path used to do, at the cost of the off-diagonal covariance
        // information the corner points carry. Vault note
        // Cheap_Mean_Bounded_INLA_Adaptive_Quadrature_2026_05.org;
        // Commit M of the K -> L -> M chain.
        out.buildGrid(/*f0=*/-1.0, /*include_corners=*/false);
        // fit() needs a KernelBuilder + y; the predict-site does that
        // step so the closure captures the right training data at call
        // time. The structural setup (theta0 + H + CCD grid) is enough
        // for the LAPLACE-mixture predict path.
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void GaussianProcessRegression::calculatePotentialLaplace(Observation& image1)
{
    if (!ensureLaplacePosterior()) {
        calculatePotential(image1);
        return;
    }

    Observation mean_out = image1;
    if (!calculateLaplacePosteriorMoments(*laplace_posterior_, image1,
                                          mean_out, nullptr)) {
        calculatePotential(image1);
        return;
    }
    image1.E = mean_out.E;
    image1.G = mean_out.G;
    ++num_of_potential_calls;
}

}  // namespace gpr
