// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Slice-Laplace and PSIS-Laplace posterior caches plus the matched
// predict / variance entrypoints. Includes the INLA-Delta cache, the
// fit-from-scratch helper, and the calculatePotentialLaplace
// dispatcher that the main predict path delegates to.

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../GaussianProcessRegression.h"
#include "../LaplaceINLA.h"
#include "../laplace/PsisLaplace.h"
#include "../laplace/ScopedKernelState.h"
#include "../laplace/SliceSampler.h"
#include "Helpers.h"
#include "KernelGeometryIdentity.h"
#include "LaplacePosteriorTypes.h"
#ifdef GPR_LINALG_SCALAPACK
#include <mpi.h>

#include "../../linalg/Backend.h"
#include "../../linalg/DistributedState.h"
#endif

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <chrono>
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
    // and the Pareto k_hat diagnostic.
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
    // A delta-method or PSIS cache shares this slot and the same stamp.
    // Reusing either one would report a one-point or importance-weighted
    // posterior as the uniform slice mixture.
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        !slice_laplace_state_->delta_method &&
        slice_laplace_state_->sample_weights.empty() &&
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
    const bool saved_theta_includes_noise = theta_includes_likelihood_noise_;

    // log-target: -NLML(theta). evaluateEnergyLocalOnly does an Eigen
    // LLT internally (no MPI collectives). Slice burst must be local-
    // per-rank like the SVGD per-particle oracle in
    // fitSVGDFromScratch -- the slice chain on rank k diverges from
    // rank k+1, so a collective inside the target would deadlock.
    auto log_target = [this, &y_train](const Eigen::VectorXd& theta) {
        const double e =
            evaluateEnergyLocalOnly(theta, R_matrix, R_indices, y_train);
        if (!std::isfinite(e)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return -e;  // log p(theta | y) = -NLML
    };

    // Each accepted sample forms its own covariance and factorization.
    // The resulting factors define the sampled posterior variances.
    std::vector<EigenMatrix> L_per_sample;
    auto alpha_fn = [this, &y_train,
                     &L_per_sample](const Eigen::VectorXd& theta) {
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
        EigenMatrix L = llt.matrixLLT().template triangularView<Eigen::Lower>();
        L_per_sample.push_back(L);
        return Eigen::VectorXd(llt.solve(y_train));
    };

    // Distribute M slice chains round-robin across MPI ranks. Each rank runs an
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
        MPI_Comm_rank(mpiContext().comm, &mpi_rank);
        MPI_Comm_size(mpiContext().comm, &mpi_size);
    }
#endif

    const int M_total = std::max(1, slice_laplace_opts_.n_samples);
    const int M_per_rank =
        (M_total + mpi_size - 1) / mpi_size;  // ceil(M / mpi_size)

    laplace::SliceSamplerOptions per_rank_opts = slice_laplace_opts_;
    per_rank_opts.n_samples = M_per_rank;
    // Distinct seed per rank so chains diverge into different parts of
    // the posterior.
    per_rank_opts.seed = slice_laplace_opts_.seed +
                         static_cast<std::uint64_t>(mpi_rank) * 1009ULL;

    laplace::SliceSampler sampler(per_rank_opts);
    laplace::SliceSamplerState sampler_state;
    const bool ok_local =
        sampler.sample(theta_init, log_target, alpha_fn, sampler_state);
    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;

    const Eigen::Index p_dim = theta_init.size();
    const Eigen::Index n_dim = y_train.size();
    bool gather_counts = false;
#ifdef GPR_LINALG_SCALAPACK
    gather_counts = mpi_up && mpi_size > 1;
#endif
    const std::size_t n_theta = sampler_state.theta_samples.size();
    bool shape_ok = ok_local && n_theta > 0 &&
                    sampler_state.alpha_cache.size() == n_theta &&
                    L_per_sample.size() == n_theta;
    // Allgather indexes exactly M_per_rank samples on every rank. A short
    // cache is safe only when this rank does not enter the collective.
    if (gather_counts && shape_ok &&
        n_theta != static_cast<std::size_t>(M_per_rank)) {
        shape_ok = false;
    }
    if (shape_ok) {
        for (std::size_t k = 0; k < n_theta; ++k) {
            const auto& theta_k = sampler_state.theta_samples[k];
            const auto& alpha_k = sampler_state.alpha_cache[k];
            const auto& L_k = L_per_sample[k];
            if (theta_k.size() != p_dim || alpha_k.size() != n_dim ||
                !theta_k.allFinite() || !alpha_k.allFinite() ||
                L_k.rows() != n_dim || L_k.cols() != n_dim) {
                shape_ok = false;
                break;
            }
            for (Eigen::Index r = 0; r < L_k.rows(); ++r) {
                const double piv = L_k(r, r);
                // A non-positive pivot makes the later triangular solve
                // divide by zero and return Inf.
                if (!std::isfinite(piv) || !(piv > 0.0)) {
                    shape_ok = false;
                    break;
                }
            }
            if (!shape_ok) break;
        }
    }
    bool counts_fit = true;
    if (gather_counts) {
        const unsigned long long lim =
            static_cast<unsigned long long>(std::numeric_limits<int>::max());
        const unsigned long long mcount =
            static_cast<unsigned long long>(M_per_rank > 0 ? M_per_rank : 0);
        const unsigned long long pcount =
            static_cast<unsigned long long>(p_dim > 0 ? p_dim : 0);
        const unsigned long long ncount =
            static_cast<unsigned long long>(n_dim > 0 ? n_dim : 0);
        // MPI_Allgather takes an int count. A truncated count overruns
        // the send and receive buffers.
        if (pcount == 0 || ncount == 0 || mcount == 0 || mcount > lim ||
            mcount > lim / pcount || mcount > lim / ncount) {
            counts_fit = false;
        }
    }
    bool any_failed = !shape_ok || !counts_fit;

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        // OR-reduce per-rank failure flag so any rank's failure aborts
        // the whole Allgather (avoids gathering uninitialised buffers).
        int local_fail = any_failed ? 1 : 0;
        int global_fail = 0;
        MPI_Allreduce(&local_fail, &global_fail, 1, MPI_INT, MPI_MAX,
                      mpiContext().comm);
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
        MPI_Allgather(theta_send.data(), static_cast<int>(M_per_rank * p),
                      MPI_DOUBLE, theta_recv.data(),
                      static_cast<int>(M_per_rank * p), MPI_DOUBLE,
                      mpiContext().comm);
        MPI_Allgather(alpha_send.data(), static_cast<int>(M_per_rank * n),
                      MPI_DOUBLE, alpha_recv.data(),
                      static_cast<int>(M_per_rank * n), MPI_DOUBLE,
                      mpiContext().comm);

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

    // L_samples: kept LOCAL only (per rank), not Allgathered (each L is
    // n x n doubles -- gathering across
    // ranks would cost mpi_size * M_per_rank * n^2 bytes Bcast, which
    // dominates the slice burst itself at PET-MAD scale). Each rank
    // owns L's for its OWN slice samples (theta_samples indices
    // [mpi_rank * M_per_rank, (mpi_rank+1) * M_per_rank)) and computes
    // its piece of the within-sample variance during predict, then
    // Reduce-averages across ranks. theta/alpha are globally
    // available everywhere; L's are partitioned.
    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->delta_method = false;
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
    // Do not reuse a slice cache (uniform, empty weights) or a delta
    // cache as if it were an importance-sampled posterior.
    if (slice_laplace_state_ && slice_laplace_state_->valid &&
        !slice_laplace_state_->delta_method &&
        !slice_laplace_state_->sample_weights.empty() &&
        slice_laplace_state_->sample_weights.size() ==
            slice_laplace_state_->theta_samples.size() &&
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
    // q(theta) = N(theta_MAP, H^{-1}) exists only for a finite SPD H.
    // The same absolute jitter ladder as the delta cache repairs a
    // borderline factor; an indefinite Hessian is not a proposal.
    if (!H.allFinite()) {
        slice_laplace_state_.reset();
        return false;
    }
    {
        Eigen::LLT<Eigen::MatrixXd> llt_probe(H);
        if (llt_probe.info() != Eigen::Success) {
            double jitter = 1.0e-9;
            bool repaired = false;
            while (jitter <= 1.0e-3) {
                Eigen::MatrixXd Hj = H;
                Hj.diagonal().array() += jitter;
                llt_probe.compute(Hj);
                if (llt_probe.info() == Eigen::Success) {
                    H = std::move(Hj);
                    repaired = true;
                    break;
                }
                jitter *= 10.0;
            }
            if (!repaired) {
                slice_laplace_state_.reset();
                return false;
            }
        }
    }

    // Snapshot kernel state; log_target / alpha_fn mutate the kernel
    // per-sample and the dtor restores at scope exit.
    laplace::ScopedKernelState fit_guard(*sexpat_cov_func, sigma2,
                                         lik_gaussian.get());
    const bool saved_theta_includes_noise = theta_includes_likelihood_noise_;

    auto log_target = [this, &y_train](const Eigen::VectorXd& theta) {
        const double e =
            evaluateEnergyLocalOnly(theta, R_matrix, R_indices, y_train);
        if (!std::isfinite(e)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return -e;  // log p(theta | y) = -NLML(theta)
    };

    std::vector<EigenMatrix> L_per_sample;
    auto alpha_fn = [this, &y_train,
                     &L_per_sample](const Eigen::VectorXd& theta) {
        setParameters(theta);
        EigenMatrix C_local;
        evaluateTrainingCovarianceMatrix(R_matrix, R_indices, C_local,
                                         /*serial_per_rank=*/true);
        if (jitter_sigma2 > 0.0) {
            C_local.diagonal().array() += jitter_sigma2;
        }
        Eigen::LLT<EigenMatrix> llt(C_local);
        if (llt.info() != Eigen::Success) return Eigen::VectorXd();
        EigenMatrix L = llt.matrixLLT().template triangularView<Eigen::Lower>();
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
        MPI_Comm_rank(mpiContext().comm, &mpi_rank);
        MPI_Comm_size(mpiContext().comm, &mpi_size);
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
    per_rank_opts.seed = deterministic
                             ? psis_laplace_opts_.seed
                             : (psis_laplace_opts_.seed +
                                static_cast<std::uint64_t>(mpi_rank) * 1009ULL);

    laplace::PsisLaplace sampler(per_rank_opts);
    laplace::PsisLaplaceState psis_state;
    const bool ok_local =
        sampler.fit(theta_map, H, log_target, alpha_fn, psis_state);

    fit_guard.restore();
    theta_includes_likelihood_noise_ = saved_theta_includes_noise;

    const Eigen::Index p_expect = theta_map.size();
    const Eigen::Index n_expect = y_train.size();
    bool gather_counts = false;
#ifdef GPR_LINALG_SCALAPACK
    gather_counts = !deterministic && mpi_up && mpi_size > 1;
#endif
    const std::size_t n_theta = psis_state.theta_samples.size();
    bool shape_ok = ok_local && psis_state.valid && n_theta > 0 &&
                    psis_state.alpha_samples.size() == n_theta &&
                    psis_state.log_weights_raw.size() == n_theta &&
                    L_per_sample.size() == n_theta;
    if (gather_counts && shape_ok &&
        n_theta != static_cast<std::size_t>(K_per_rank)) {
        shape_ok = false;
    }
    bool saw_finite_logw = false;
    if (shape_ok) {
        for (std::size_t k = 0; k < n_theta; ++k) {
            const auto& theta_k = psis_state.theta_samples[k];
            const auto& alpha_k = psis_state.alpha_samples[k];
            const auto& L_k = L_per_sample[k];
            const double lw = psis_state.log_weights_raw[k];
            // -inf is a zero importance weight. NaN and +inf are not.
            if (!std::isfinite(lw) && !(lw < 0.0)) {
                shape_ok = false;
                break;
            }
            if (std::isfinite(lw)) saw_finite_logw = true;
            if (theta_k.size() != p_expect || alpha_k.size() != n_expect ||
                !theta_k.allFinite() || !alpha_k.allFinite() ||
                L_k.rows() != n_expect || L_k.cols() != n_expect) {
                shape_ok = false;
                break;
            }
            for (Eigen::Index r = 0; r < L_k.rows(); ++r) {
                const double piv = L_k(r, r);
                if (!std::isfinite(piv) || !(piv > 0.0)) {
                    shape_ok = false;
                    break;
                }
            }
            if (!shape_ok) break;
        }
    }
    // A gathered rank may hold only -inf weights; the global sum is
    // checked after Allgather. A non-gathered cache is the published one.
    if (shape_ok && !gather_counts && !saw_finite_logw) shape_ok = false;
    bool counts_fit = true;
    if (gather_counts) {
        const unsigned long long lim =
            static_cast<unsigned long long>(std::numeric_limits<int>::max());
        const unsigned long long mcount =
            static_cast<unsigned long long>(K_per_rank > 0 ? K_per_rank : 0);
        const unsigned long long pcount =
            static_cast<unsigned long long>(p_expect > 0 ? p_expect : 0);
        const unsigned long long ncount =
            static_cast<unsigned long long>(n_expect > 0 ? n_expect : 0);
        if (pcount == 0 || ncount == 0 || mcount == 0 || mcount > lim ||
            mcount > lim / pcount || mcount > lim / ncount) {
            counts_fit = false;
        }
    }
    bool any_failed = !shape_ok || !counts_fit;

#ifdef GPR_LINALG_SCALAPACK
    if (mpi_up && mpi_size > 1) {
        int local_fail = any_failed ? 1 : 0;
        int global_fail = 0;
        MPI_Allreduce(&local_fail, &global_fail, 1, MPI_INT, MPI_MAX,
                      mpiContext().comm);
        any_failed = (global_fail != 0);
    }
#endif

    if (any_failed) {
        slice_laplace_state_.reset();
        return false;
    }

    auto state = std::make_unique<SliceLaplaceState>();
    state->stamp = stamp;
    state->delta_method = false;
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
                std::copy(alpha_k.data(), alpha_k.data() + n_y,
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
        MPI_Allgather(theta_send.data(), static_cast<int>(K_per_rank * p_h),
                      MPI_DOUBLE, theta_recv.data(),
                      static_cast<int>(K_per_rank * p_h), MPI_DOUBLE,
                      mpiContext().comm);
        MPI_Allgather(alpha_send.data(), static_cast<int>(K_per_rank * n_y),
                      MPI_DOUBLE, alpha_recv.data(),
                      static_cast<int>(K_per_rank * n_y), MPI_DOUBLE,
                      mpiContext().comm);
        MPI_Allgather(logw_send.data(), K_per_rank, MPI_DOUBLE,
                      logw_recv.data(), K_per_rank, MPI_DOUBLE,
                      mpiContext().comm);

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
        std::sort(w_sorted.begin(), w_sorted.end(), std::greater<double>());
        const int M_pareto = std::min(std::max(K_global / 5, 4), K_global - 1);
        state->k_hat = laplace::estimateParetoKHat(w_sorted, M_pareto);
    } else
#endif
    {
        state->sample_weights = std::move(psis_state.weights);
        state->k_hat = psis_state.k_hat;
    }
    if (state->sample_weights.size() != state->theta_samples.size()) {
        slice_laplace_state_.reset();
        return false;
    }
    {
        double weight_sum = 0.0;
        bool weights_ok = !state->sample_weights.empty();
        for (double& wk: state->sample_weights) {
            if (!std::isfinite(wk) || wk < -1.0e-10) {
                weights_ok = false;
                break;
            }
            if (wk < 0.0) wk = 0.0;
            weight_sum += wk;
        }
        // selfNormalisedWeights divides by the sum of exp(log w). A zero
        // or non-finite sum is the underflow / overflow failure mode.
        if (!weights_ok || !std::isfinite(weight_sum) || !(weight_sum > 0.0)) {
            slice_laplace_state_.reset();
            return false;
        }
        if (std::abs(weight_sum - 1.0) > 1.0e-8) {
            for (double& wk: state->sample_weights)
                wk /= weight_sum;
        }
    }
    if (!std::isfinite(state->k_hat)) {
        state->k_hat = std::numeric_limits<double>::infinity();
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
    const Eigen::Index expected = static_cast<Eigen::Index>(N_im) * (D + 1);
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
    bool weights_ok = w_in.size() == M;
    bool weights_clamped = false;
    double weight_sum = 0.0;
    if (weights_ok) {
        for (double wk: w_in) {
            if (!std::isfinite(wk)) {
                weights_ok = false;
                break;
            }
            if (wk < 0.0) {
                if (wk < -1.0e-10) {
                    weights_ok = false;
                    break;
                }
                weights_clamped = true;
                continue;
            }
            weight_sum += wk;
        }
    }
    if (!weights_ok || !std::isfinite(weight_sum) || !(weight_sum > 0.0)) {
        std::fill(w.begin(), w.end(), 1.0 / static_cast<double>(M));
    } else if (!weights_clamped && std::abs(weight_sum - 1.0) <= 1.0e-12) {
        std::copy(w_in.begin(), w_in.end(), w.begin());
    } else {
        for (std::size_t k = 0; k < M; ++k) {
            const double wk = w_in[k] < 0.0 ? 0.0 : w_in[k];
            w[k] = wk / weight_sum;
        }
    }

    // Per-sample mean: mu_k = K_train_query(theta_k)^T * alpha_k.
    // Weighted posterior predictive mean = sum_k w_k mu_k.
    // For variance: also accumulate sum_k w_k mu_k^2 so we can form
    // the between-sample variance Var_theta[mu(theta)] in one pass.
    Eigen::VectorXd mu_sum = Eigen::VectorXd::Zero(n_query);
    Eigen::VectorXd mu_sq_sum =
        want_variance ? Eigen::VectorXd::Zero(n_query) : Eigen::VectorXd();

    // Alpha-K mean accumulator (Schmitz/Chmiela JPCL 2022 eq.6) for the
    // !want_variance branch. The variance branch needs K_train_query
    // materialised in the within-sample triangular solve below, so it
    // keeps the mat-vec form for cache reuse. Mirrors the MAP alpha-K
    // branch; same SexpAt + ConstantCF split.
    const Index_t D_im = D;
    const Eigen::Index num_train_pts =
        (D_im > 0) ? R_matrix.rows() / (D_im + 1) : R_matrix.rows();
    const bool alpha_k_slice_mean =
        !want_variance && sexpat_cov_func != nullptr &&
        const_cov_fun != nullptr && num_train_pts > 0 &&
        full_cartesian_training_dimension_ == D_im &&
        R_matrix.rows() == num_train_pts * (D_im + 1);

    bool mean_finite = true;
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
                alphas[k].head(num_train_pts), alphas[k], mu_E_out, mu_G_out);
            // ConstantCF contribution via the existing accumulator.
            Eigen::VectorXd uDdim, uDdim2;
            extractUniqueIndices(R_indices, uDdim);
            extractUniqueIndices(R_mod_ind, uDdim2);
            Eigen::VectorXd const_contrib = Eigen::VectorXd::Zero(n_query);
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
        if (mu_k.size() != n_query || !mu_k.allFinite()) {
            mean_finite = false;
            continue;
        }

        mu_sum += w[k] * mu_k;
        if (want_variance) mu_sq_sum.array() += w[k] * mu_k.array().square();
    }

    if (!mean_finite) return false;

    const Eigen::VectorXd mu_avg = mu_sum;

    if (want_variance) {
        // Law-of-total-variance estimator:
        //   Var(y* | y) = E_theta[ Var(y* | y, theta) ]
        //              + Var_theta[ E(y* | y, theta) ]
        // The first term (within-sample) needs K(theta_k)^-1 k_cross
        // per cached theta per query point; computed via two triangular
        // solves on the cached L_k held per local sample. The second term is
        // the between-sample mean variance.
        //
        // Within-sample term is partitioned across MPI ranks: each
        // rank owns L_samples for its M_per_rank local slice samples
        // and contributes its piece of the average; MPI_Allreduce
        // sum + divide by M_global gives the global average. Between-
        // sample term uses the global theta/alpha already Allgathered, so
        // each rank can compute it independently.
        const auto& L_local = slice_laplace_state_->L_samples;
        const std::size_t M_local = L_local.size();

        // Local within-sample accumulator. Each rank's L_local[i]
        // corresponds to global theta_samples[mpi_rank * M_per_rank + i]
        // (per the partitioning convention in ensureSliceLaplacePosterior).
        Eigen::VectorXd within_sample_local = Eigen::VectorXd::Zero(n_query);
        int mpi_rank = 0;
        int mpi_size = 1;
#ifdef GPR_LINALG_SCALAPACK
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_rank(mpiContext().comm, &mpi_rank);
            MPI_Comm_size(mpiContext().comm, &mpi_size);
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
            use_psis_laplace_ && psis_laplace_opts_.deterministic_axial_grid;
        const std::size_t M_per_rank =
            deterministic_layout
                ? M
                : (M + static_cast<std::size_t>(mpi_size) - 1) /
                      static_cast<std::size_t>(mpi_size);
        const std::size_t local_base =
            deterministic_layout
                ? 0
                : static_cast<std::size_t>(mpi_rank) * M_per_rank;

        std::vector<linalg::ExactAccumulator<2>> within_sample_exact(
            static_cast<std::size_t>(n_query));
        for (std::size_t i = 0; i < M_local; ++i) {
            const std::size_t k_global = local_base + i;
            if (k_global >= M) break;
            const auto& theta_k = thetas[k_global];
            const auto& L_k = L_local[i];
            if (theta_k.size() == 0 || L_k.rows() == 0) continue;
            setParameters(theta_k);

            // Both kernel evaluations run before any sample-dependent
            // return so every rank makes the same collective calls.
            EigenMatrix K_train_query;
            evaluateCovarianceMatrix(R_matrix, R_mod, R_indices, R_mod_ind,
                                     K_train_query);
            EigenMatrix K_query_query;
            evaluateTrainingCovarianceMatrix(R_mod, R_mod_ind, K_query_query,
                                             /*serial_per_rank=*/true);

            Eigen::VectorXd sigma2_k = Eigen::VectorXd::Zero(n_query);
            const bool dims_ok = L_k.rows() == K_train_query.rows() &&
                                 L_k.cols() == L_k.rows() &&
                                 K_train_query.cols() == n_query &&
                                 K_query_query.rows() == n_query &&
                                 K_query_query.cols() == n_query;
            bool pivots_ok = dims_ok;
            if (pivots_ok) {
                for (Eigen::Index r = 0; r < L_k.rows(); ++r) {
                    const double piv = L_k(r, r);
                    if (!std::isfinite(piv) || !(piv > 0.0)) {
                        pivots_ok = false;
                        break;
                    }
                }
            }
            if (pivots_ok) {
                // sigma2_k(x*) = k(x*, x*) - ||L^{-1} k_cross||^2.
                const EigenMatrix beta =
                    L_k.template triangularView<Eigen::Lower>().solve(
                        K_train_query);
                const Eigen::VectorXd quad_form =
                    beta.colwise().squaredNorm().transpose();
                Eigen::VectorXd k_diag = K_query_query.diagonal();
                if (beta.allFinite() && quad_form.size() == n_query &&
                    k_diag.size() == n_query && k_diag.allFinite() &&
                    quad_form.allFinite()) {
                    removeKernelNuggetFromDiagonal(R_mod, k_diag);
                    for (Eigen::Index j = 0; j < n_query; ++j) {
                        const double v = k_diag(j) - quad_form(j);
                        // cwiseMax(0) keeps NaN. Store only finite variance.
                        sigma2_k(j) = (std::isfinite(v) && v > 0.0) ? v : 0.0;
                    }
                }
            }
            const double wk = (k_global < w.size() &&
                               std::isfinite(w[k_global]) && w[k_global] >= 0.0)
                                  ? w[k_global]
                                  : 0.0;
            for (Eigen::Index j = 0; j < n_query; ++j) {
                within_sample_exact[static_cast<std::size_t>(j)].addProduct(
                    wk, sigma2_k(j));
            }
        }

#ifdef GPR_LINALG_SCALAPACK
        if (!deterministic_layout && mpi_up && mpi_size > 1) {
            linalg::exact_sum_bcast(within_sample_exact.data(),
                                    static_cast<int>(n_query), mpiContext());
        }
#endif
        for (Eigen::Index j = 0; j < n_query; ++j) {
            within_sample_local(j) =
                within_sample_exact[static_cast<std::size_t>(j)].value();
        }
        // Weights already contain the 1/M factor (uniform when slice,
        // PSIS-normalised when PSIS) so the within_sample_local sum is
        // already the weighted average after Allreduce.
        Eigen::VectorXd within_sample_avg = within_sample_local;

        // Between-sample variance: sum_k w_k mu_k^2 - (sum_k w_k mu_k)^2.
        // Sympy proof: test_P2_weighted_LOTV_identity_K3.
        auto finite_positive = [](Eigen::VectorXd& v) {
            for (Eigen::Index j = 0; j < v.size(); ++j) {
                // Inf - Inf is NaN, and cwiseMax(0) does not clear NaN.
                if (!(v(j) > 0.0) || !std::isfinite(v(j))) v(j) = 0.0;
            }
        };
        Eigen::VectorXd between_sample =
            mu_sq_sum - mu_avg.array().square().matrix();
        finite_positive(between_sample);
        finite_positive(within_sample_avg);
        Eigen::VectorXd var_avg = within_sample_avg + between_sample;
        finite_positive(var_avg);  // clip round-off negatives and overflow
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
        calculateMapVarianceInTrainingUnits(image1);
        return;
    }
}

void GaussianProcessRegression::captureFittedHyperparameterDensity(
    const Coord& positions, const Eigen::VectorXd& targets,
    const Eigen::VectorXd& theta, const funcmin::MapObjectiveConfig& penalty,
    double target_scale, bool use_ties)
{
    fitted_hyperparameter_density_.reset();
    if (!retain_fitted_hyperparameter_density_) return;
    slice_laplace_state_.reset();
    if (failedOptimizer || sexpat_cov_func == nullptr ||
        lik_gaussian == nullptr || positions.rows() <= 0 ||
        positions.cols() <= 0 ||
        targets.size() != positions.rows() * (positions.cols() + 1) ||
        !positions.allFinite() || !targets.allFinite() || !theta.allFinite() ||
        !(target_scale > 0.0) || !std::isfinite(target_scale) ||
        hyperparameter_objective_mode_ != HyperparameterObjectiveMode::NLML ||
        use_hssvd_backend_ || use_correction_ || robust_nu_ > 0.0 ||
        use_chem_factorized_hyper_ || rff_features_requested_ > 0 ||
        rff_auto_ || sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->geodesicHeatKernel() != nullptr ||
        atoms_config.pair_cutoff > 0.0 ||
        !funcmin::mapParametersInDomain(theta, penalty)) {
        return;
    }
    const Eigen::Index covariance_count =
        sexpat_cov_func->combineParameters().size();
    const Eigen::Index length_count = covariance_count - 1;
    if (theta.size() != covariance_count &&
        !(lik_gaussian->getOptimizeSigma2() &&
          theta.size() == covariance_count + 1)) {
        return;
    }
    auto density = std::make_unique<FittedHyperparameterDensity>();
    density->parameter_group.assign(static_cast<std::size_t>(theta.size()), -1);
    std::vector<Eigen::Index> columns(static_cast<std::size_t>(theta.size()),
                                      -1);
    const bool tied = use_ties && lengthScaleTiesActive(length_count);
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        const Eigen::Index leader =
            tied && i > 0 && i <= length_count
                ? 1 + length_scale_ties_.leader[static_cast<std::size_t>(i - 1)]
                : i;
        const bool masked =
            penalty.active_parameters.size() ==
                static_cast<std::size_t>(theta.size()) &&
            !penalty.active_parameters[static_cast<std::size_t>(leader)];
        const bool fixed =
            penalty.parameter_lower.size() == theta.size() &&
            penalty.parameter_upper.size() == theta.size() &&
            penalty.parameter_lower(leader) == penalty.parameter_upper(leader);
        if (masked || fixed) continue;
        // An interior Gaussian approximation has no free coordinate on a box
        // face.
        if ((penalty.parameter_lower.size() == theta.size() &&
             !(theta(i) > penalty.parameter_lower(i))) ||
            (penalty.parameter_upper.size() == theta.size() &&
             !(theta(i) < penalty.parameter_upper(i)))) {
            return;
        }
        auto& column = columns[static_cast<std::size_t>(leader)];
        if (column < 0) column = density->free_count++;
        density->parameter_group[static_cast<std::size_t>(i)] = column;
    }
    if (density->free_count == 0) return;
    density->positions = positions;
    density->targets = targets;
    density->theta = theta;
    density->posterior_theta = theta;
    density->posterior_theta(0) += 2.0 * std::log(target_scale);
    if (theta.size() > covariance_count)
        density->posterior_theta(theta.size() - 1) +=
            2.0 * std::log(target_scale);
    density->penalty = penalty;
    density->configuration = atoms_config;
    // The fit is finished; retain its kernel state without distance scratch.
    sexpat_cov_func->clearDistanceCache();
    density->kernel = std::make_unique<SexpatCF>(*sexpat_cov_func);
    density->kernel->setParameters(theta.head(covariance_count));
    density->likelihood_sigma2 = lik_gaussian->getSigma2();
    density->learn_likelihood_noise = lik_gaussian->getOptimizeSigma2();
    density->constant_sigma2 =
        const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0;
    density->jitter_sigma2 = jitter_sigma2;
    density->target_scale = target_scale;
    density->principled_nugget = principled_nugget_;
    density->kappa_max = kappa_max_;
    density->model_profile = model_profile_;
    fitted_hyperparameter_density_ = std::move(density);
}

void GaussianProcessRegression::setRetainFittedHyperparameterDensity(
    bool retain) noexcept
{
    retain_fitted_hyperparameter_density_ = retain;
    if (!retain) fitted_hyperparameter_density_.reset();
}

bool GaussianProcessRegression::fittedHyperparameterInformation(
    Eigen::MatrixXd& information, Eigen::MatrixXd& directions)
{
    information.resize(0, 0);
    directions.resize(0, 0);
    if (!fitted_hyperparameter_density_ || !sexpat_cov_func || !lik_gaussian)
        return false;
    const auto& density = *fitted_hyperparameter_density_;
    const Eigen::VectorXd current = packInlaHyperparameters();
    if (current.size() != density.posterior_theta.size() ||
        !current.allFinite() || use_hssvd_backend_ || use_correction_ ||
        robust_nu_ > 0.0 || rff_features_requested_ > 0 || rff_auto_ ||
        active_posterior_ || sexpat_cov_func->usesManifoldChart() ||
        sexpat_cov_func->usesGeodesicHeatKernel() ||
        model_profile_ != density.model_profile ||
        principled_nugget_ != density.principled_nugget ||
        kappa_max_ != density.kappa_max || !density.kernel ||
        !detail::sameSexpatGeometry(sexpat_cov_func->getConfInfo(),
                                    density.kernel->getConfInfo(),
                                    sexpat_cov_func->farFieldRadius(),
                                    density.kernel->farFieldRadius()) ||
        !detail::sameSexpatGeometry(atoms_config, density.configuration)) {
        return false;
    }
    const double epsilon = 64.0 * std::numeric_limits<double>::epsilon();
    for (Eigen::Index i = 0; i < current.size(); ++i) {
        if (std::abs(current(i) - density.posterior_theta(i)) >
            epsilon * std::max(1.0, std::abs(density.posterior_theta(i))))
            return false;
    }
    const auto same_scale = [epsilon](double a, double b) {
        return std::isfinite(a) && std::isfinite(b) &&
               std::abs(a - b) <= epsilon * std::max(std::abs(a), std::abs(b));
    };
    const double scale2 = density.target_scale * density.target_scale;
    if ((!density.learn_likelihood_noise &&
         !same_scale(lik_gaussian->getSigma2(),
                     density.likelihood_sigma2 * scale2)) ||
        !same_scale(jitter_sigma2, density.jitter_sigma2 * scale2) ||
        !same_scale(const_cov_fun ? const_cov_fun->getConstSigma2() : 0.0,
                    density.constant_sigma2 * scale2)) {
        return false;
    }
    Eigen::MatrixXd selected =
        Eigen::MatrixXd::Zero(density.theta.size(), density.free_count);
    for (Eigen::Index i = 0; i < density.theta.size(); ++i) {
        const Eigen::Index group =
            density.parameter_group[static_cast<std::size_t>(i)];
        if (group >= 0) selected(i, group) = 1.0;
    }
    std::unique_ptr<GaussianProcessRegression> objective;
#if defined(GPR_HAVE_MPI) || defined(GPR_LINALG_SCALAPACK)
    const auto communication = mpiContext();
    if (communication.comm != linalg::kMpiCommNull) {
        objective = std::make_unique<GaussianProcessRegression>(
            std::make_shared<linalg::MpiCommunicator>(communication.comm));
    }
#endif
    if (!objective) objective = std::make_unique<GaussianProcessRegression>();
    objective->sexpat_cov_func = std::make_unique<SexpatCF>(*density.kernel);
    objective->atoms_config = density.configuration;
    objective->model_profile_ = density.model_profile;
    objective->use_hssvd_backend_ = false;
    objective->use_hssvd_objective_contractions_ = false;
    objective->principled_nugget_ = density.principled_nugget;
    objective->kappa_max_ = density.kappa_max;
    objective->lik_gaussian->setSigma2(density.likelihood_sigma2);
    objective->lik_gaussian->setOptimizeSigma2(density.learn_likelihood_noise);
    objective->const_cov_fun->setConstSigma2(density.constant_sigma2);
    objective->jitter_sigma2 = density.jitter_sigma2;
    objective->scalapack_block_size_ = scalapack_block_size_;
    objective->scalapack_nprow_ = scalapack_nprow_;
    objective->configureDistributedTrainingGrid();
    objective->setParameters(density.theta);
    EigenMatrix rows;
    Eigen::VectorXd indices;
    aux::AuxiliaryFunctionality auxiliary;
    auxiliary.assembleMatrixOfRepetitiveCoordinates(density.positions, rows,
                                                    indices);
    objective->is_decomposed_succesfully =
        objective->decomposeCovarianceMatrix(rows, indices);
    if (!objective->is_decomposed_succesfully) return false;
    objective->calculateMeanPrediction(density.targets);
    Eigen::MatrixXd hessian;
    if (!objective->assembleHessianInDirections(indices, rows, density.targets,
                                                selected, hessian)) {
        return false;
    }
    // The selected prior penalty is separable; disjoint tie groups preserve
    // its diagonal reduced Hessian. The kernel's intrinsic prior is in hessian.
    for (Eigen::Index j = 0; j < selected.cols(); ++j)
        hessian(j, j) += funcmin::mapPenaltyDirectionalCurvature(
            density.theta, selected.col(j), density.penalty);
    if (!symmetrizeObservedInformation(hessian)) return false;
    information = std::move(hessian);
    directions = std::move(selected);
    return true;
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
    const bool factor_ready =
        hasTrainingCholeskyFactor(energy_and_gradient.size());
    if (b.size() != activeFactorOrder(energy_and_gradient.size()) ||
        !factor_ready) {
        // The MAP factor can live in the owned distributed solve slot.
        // Reconstruct it only when that factor is absent or belongs to
        // another model.
        if (!factor_ready && R_matrix.rows() > 0) {
            (void)decomposeCovarianceMatrix(R_matrix, R_indices);
        }
        if (!is_decomposed_succesfully) {
            slice_laplace_state_.reset();
            return false;
        }
        calculateMeanPrediction(energy_and_gradient);
    }
    if (b.size() == 0 || !is_decomposed_succesfully) {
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
            if (llt_H.info() == Eigen::Success) {
                ok = true;
                break;
            }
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
        sexpat_cov_func->calculateGradOfCovMatrix(
            R_train_coord, R_train_coord_copy, dK_dtheta);
    }

    // dalpha/dtheta_j = -K^{-1} (dK/dtheta_j) alpha.
    // Triangular solve on an empty or singular L aborts or returns Inf.
    // An empty dense factor is valid when the ScaLAPACK factor is the
    // one hasTrainingCholeskyFactor accepted; that path goes through
    // solveTrainingCovarianceInFactorLayout.
    std::vector<Eigen::VectorXd> dalpha_dtheta;
    dalpha_dtheta.reserve(dK_dtheta.size());
    const Eigen::Index n_train = b.size();
    const bool dense_factor = L.rows() == n_train && L.cols() == n_train;
    bool dense_pivots_ok = dense_factor;
    if (dense_factor) {
        for (Eigen::Index r = 0; r < n_train; ++r) {
            const double piv = L(r, r);
            if (!std::isfinite(piv) || !(piv > 0.0)) {
                dense_pivots_ok = false;
                break;
            }
        }
    }
    if (dense_factor && !dense_pivots_ok) {
        slice_laplace_state_.reset();
        return false;
    }
    for (std::size_t j = 0; j < dK_dtheta.size(); ++j) {
        const FieldMatrixd& dKj = dK_dtheta[j];
        if (dKj.rows() != n_train || dKj.cols() != n_train) {
            // Kernel partial dim mismatch (likely a derivative-aware
            // kernel that uses a different layout); fall back to MAP.
            slice_laplace_state_.reset();
            return false;
        }
        Eigen::VectorXd dalpha_j;
        if (dense_pivots_ok) {
            const Eigen::VectorXd v = dKj * b;  // (dK/dtheta_j) alpha
            if (v.size() != n_train || !v.allFinite()) {
                slice_laplace_state_.reset();
                return false;
            }
            const Eigen::VectorXd t =
                L.template triangularView<Eigen::Lower>().solve(v);
            dalpha_j =
                L.transpose().template triangularView<Eigen::Upper>().solve(t);
        } else {
            EigenMatrix dK_factor = dKj;
            dK_factor = symmetricMatrixInTrainingFactorLayout(dK_factor);
            if (dK_factor.rows() != b.size() || dK_factor.cols() != b.size()) {
                slice_laplace_state_.reset();
                return false;
            }
            const Eigen::VectorXd v_factor = dK_factor * b;
            if (v_factor.size() != b.size() || !v_factor.allFinite()) {
                slice_laplace_state_.reset();
                return false;
            }
            dalpha_j = solveTrainingCovarianceInFactorLayout(v_factor);
        }
        if (dalpha_j.size() != b.size() || !dalpha_j.allFinite()) {
            slice_laplace_state_.reset();
            return false;
        }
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
    calculateMapVarianceInTrainingUnits(image1);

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
    // Conditioning gate + magnitude cap on the DELTA variance
    // correction (see GaussianProcessRegression::setDeltaUHMinDiag /
    // setDeltaMaxRatio docstring). H = U_H^T U_H; min(diag(U_H)) is a
    // lower bound on sqrt(lambda_min(H)). When that bound is below
    // delta_uh_min_diag_, H is effectively singular along some theta
    // direction and the Mahalanobis form g^T H^{-1} g is not a
    // trustworthy variance estimate -> we leave delta_var = 0 (MAP
    // variance unchanged downstream). Otherwise compute the
    // correction and clip per-query to delta_max_ratio_ * magnSigma2
    // so even a marginal H cannot push the corrected variance past a
    // physically sensible cap.
    Eigen::VectorXd delta_var = Eigen::VectorXd::Zero(n_query);
    // minCoeff on an empty diagonal aborts. A non-positive U pivot
    // makes the triangular solve divide by zero.
    if (state.hessian_chol_U.rows() > 0 &&
        state.hessian_chol_U.rows() == state.hessian_chol_U.cols()) {
        const double min_uh_diag =
            state.hessian_chol_U.diagonal().cwiseAbs().minCoeff();
        if (std::isfinite(min_uh_diag) && min_uh_diag > 0.0 &&
            (!(delta_uh_min_diag_ > 0.0) ||
             min_uh_diag >= delta_uh_min_diag_)) {
            const Eigen::MatrixXd X =
                state.hessian_chol_U.transpose()
                    .template triangularView<Eigen::Lower>()
                    .solve(G.transpose());  // (p x n_q)
            if (X.allFinite()) {
                delta_var = X.colwise().squaredNorm().transpose();
                for (Eigen::Index j = 0; j < delta_var.size(); ++j) {
                    if (!(delta_var(j) > 0.0) || !std::isfinite(delta_var(j)))
                        delta_var(j) = 0.0;
                }
                if (delta_max_ratio_ > 0.0 && sexpat_cov_func != nullptr) {
                    const double magn = sexpat_cov_func->getMagnSigma2();
                    const double cap = delta_max_ratio_ * std::max(magn, 1e-12);
                    if (std::isfinite(cap)) delta_var = delta_var.cwiseMin(cap);
                }
            }
        }
    }

    // Add delta_var to image1.E (energy variance per atom) and
    // image1.G (gradient variance per atom-component). The gate
    // currently only consults image1.E but image1.G stays consistent.
    // Layout follows the BMA writer: first N_im entries = energy,
    // next N_im * D entries = gradient (col-major).
    if (delta_var.size() < static_cast<Eigen::Index>(N_im)) return;
    if (image1.E.rows() < 1 ||
        image1.E.cols() < static_cast<Eigen::Index>(N_im)) {
        return;
    }
    for (Index_t i = 0; i < N_im; ++i) {
        const double dv = delta_var(static_cast<Eigen::Index>(i));
        if (std::isfinite(dv) && dv > 0.0) image1.E(0, i) += dv;
    }
    if (image1.G.rows() < static_cast<Eigen::Index>(N_im) ||
        image1.G.cols() < static_cast<Eigen::Index>(D)) {
        return;
    }
    if (delta_var.size() == static_cast<Eigen::Index>(N_im) * (D + 1)) {
        for (Index_t i = 0; i < N_im; ++i) {
            for (Index_t d = 0; d < D; ++d) {
                const Eigen::Index idx = static_cast<Eigen::Index>(N_im) +
                                         static_cast<Eigen::Index>(d) *
                                             static_cast<Eigen::Index>(N_im) +
                                         static_cast<Eigen::Index>(i);
                if (idx < delta_var.size()) {
                    const double dv = delta_var(idx);
                    if (std::isfinite(dv) && dv > 0.0) image1.G(i, d) += dv;
                }
            }
        }
    }
}

Eigen::MatrixXd GaussianProcessRegression::hyperparameterDirections(
    Eigen::Index parameter_count) const
{
    const Eigen::Index length_count =
        sexpat_cov_func->getLengthScaleRef().size();
    if (!lengthScaleTiesActive(length_count)) {
        return Eigen::MatrixXd::Identity(parameter_count, parameter_count);
    }
    if (parameter_count < 1 + length_count) return {};
    const auto& leaders = length_scale_ties_.leader;
    std::vector<Eigen::Index> columns(static_cast<std::size_t>(length_count));
    Eigen::Index free_count = 1;
    for (Eigen::Index t = 0; t < length_count; ++t) {
        if (leaders[t] == t) columns[t] = free_count++;
    }
    const Eigen::Index trailing = parameter_count - 1 - length_count;
    Eigen::MatrixXd directions =
        Eigen::MatrixXd::Zero(parameter_count, free_count + trailing);
    directions(0, 0) = 1.0;
    for (Eigen::Index t = 0; t < length_count; ++t) {
        directions(1 + t, columns[leaders[t]]) = 1.0;
    }
    for (Eigen::Index t = 0; t < trailing; ++t) {
        directions(1 + length_count + t, free_count + t) = 1.0;
    }
    return directions;
}

bool GaussianProcessRegression::fitLaplaceFromScratch(LaplaceINLA& out)
{
    // Extract theta_star from the current kernel state. The Laplace
    // mixture over hyperparameters sits in LOG-space to match the SCG
    // parameterisation (SCG optimises in log-space; eigendecomposition
    // and CCD grid stretch the Gaussian approximation there).
    //
    // Convention: theta = (log magnSigma2, log lengthscales...) with an
    // optional trailing log(sigma_n^2) likelihood-noise coordinate.
    if (sexpat_cov_func == nullptr) return false;
    const Eigen::VectorXd theta_star = packInlaHyperparameters();
    if (theta_star.size() == 0 || !theta_star.allFinite()) return false;

    // Hessian at MAP via polarisation on evaluateDirectionalCurvature.
    // Pass the actual training targets (energy_and_gradient) so the
    // directional oracle's `if (b.rows() != y.rows())
    // calculateMeanPrediction(y)` guard fires correctly when b is stale.
    const Eigen::MatrixXd directions =
        hyperparameterDirections(theta_star.size());
    if (report_level >= 1) {
        const Eigen::Index free_count = directions.cols();
        log_man << "[laplace-curvature] rows=" << energy_and_gradient.size()
                << " parameters=" << theta_star.size() << " free=" << free_count
                << " probes=" << free_count * (free_count + 1) / 2 << "\n";
    }
    const auto curvature_start = std::chrono::steady_clock::now();
    Eigen::VectorXd y_for_curv;
    if (energy_and_gradient.size() > 0)
        y_for_curv = energy_and_gradient;
    else if (b.size() > 0)
        y_for_curv = b;  // solved target fallback
    Eigen::MatrixXd H;
    const bool hessian_ok = assembleHessianInDirections(
        R_indices, R_matrix, y_for_curv, directions, H);
    if (report_level >= 1) {
        log_man << "[laplace-curvature] seconds="
                << std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - curvature_start)
                       .count()
                << " valid=" << hessian_ok << "\n";
    }
    if (!hessian_ok) return false;
    if (!symmetrizeObservedInformation(H)) return false;

    try {
        out.setTheta0(theta_star);
        if (directions.cols() == theta_star.size()) {
            out.setHessian(H);
        } else {
            out.setHessian(H, directions);
        }
        // Axial-only CCD grid (1 + 2p points = 9 at p = 4) instead of
        // the full 1 + 2p + 2^p (= 25) grid. Drops 16 of the 25
        // per-call Cholesky factorisations of the full-grid
        // LAPLACE-mixture predict path. Its weights preserve the Gaussian
        // mean and covariance; higher mixed moments depend on the rule.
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
    if (!calculateLaplacePosteriorMoments(*laplace_posterior_, image1, mean_out,
                                          nullptr)) {
        calculatePotential(image1);
        return;
    }
    image1.E = mean_out.E;
    image1.G = mean_out.G;
    ++num_of_potential_calls;
}

}  // namespace gpr
