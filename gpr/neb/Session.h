// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file Session.h
 * @brief ActiveLearningSession: shared GP + training data across
 *        GP-NEB and GP-Dimer phases.
 *
 * A long-lived owner of:
 *   - one growing ~gpr::Observation training_obs~ buffer
 *   - one ~gpr::GaussianProcessRegression~ instance
 *   - the ~gp_setup~ callback used to initialise the GP from a
 *     reactant frame
 *
 * Designed so the caller (typically a controller like
 * ~OCINEBController~) owns the session across NEB and Dimer phases.
 * Each phase reads/writes the same ~training_obs~ and the same ~gp~;
 * no copies, no parallel buffers, no duplicate oracle evaluations.
 *
 * Forward compatibility note: a future hierarchical per-image GP
 * (~theta_i ~ N(theta_global, tau^2)~) swaps the ~gp~ field for a
 * ~HierarchicalGP~ container without touching call sites in
 * ~gpNEB~ or ~AtomicDimer~. The Session is the single swap point.
 *
 * @see GPNEB, AtomicDimer
 */

#ifndef GPR_NEB_SESSION_H_
#define GPR_NEB_SESSION_H_

#include <Eigen/Dense>
#include <algorithm>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "gpr/auxiliary/Distance.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "structures/Structures.h"

namespace gpr {
namespace neb {

/// Shared GP + training data state for an active-learning saddle
/// search session. Caller-owned, passed by pointer to ~gpNEB~ and
/// ~AtomicDimer~ entry points.
///
/// Two GP tiers live here:
///
///   - ~gp~ + ~training_obs~ :: the *global* GP, owning every oracle
///     call from every phase (NEB explore, NEB CI, Dimer MMF). Used
///     for hyperparameter optimisation and for prediction when the
///     local GP at a given image lacks data.
///
///   - ~image_gps[i]~ + ~image_training_obs[i]~ :: per-image *local*
///     GPs. Each image i owns the subset of oracle calls evaluated
///     while it was the worst image (NEB picker) or while it was the
///     CI image (OCINEB burst). Local GPs share theta with the global
///     (kernel optimisation only happens on global) and use Eigen-only
///     Cholesky -- they bypass the distributed ScalapackState
///     singleton because their training sets are small (a few rows
///     per image). The per-image GP for image i answers ~predictAtImage~
///     when ~image_training_obs[i].E.rows() >= min_per_image_n_train~;
///     otherwise the call falls back to the global GP.
struct ActiveLearningSession {
    /// Growing training data. Appended by every oracle call from
    /// every phase (NEB explore, NEB CI, Dimer MMF).
    gpr::Observation training_obs;

    /// Global GP instance. Initialised lazily via ~initialise()~ from
    /// ~gp_setup~. Owns hyperparameter optimisation and the dense
    /// distributed Cholesky used for chain-wide variance probes.
    gpr::GaussianProcessRegression gp;

    /// Per-image local training data. Populated by ~initializePerImage~;
    /// each oracle call at image i appends through the
    /// ~appendObservation(int image_idx, ...)~ overload, which writes
    /// to both the global ~training_obs~ AND the image's local set.
    std::vector<gpr::Observation> image_training_obs;

    /// Per-image local GPs. One per intermediate image; the endpoints
    /// are not modelled (they are fixed-energy reference frames).
    /// Index alignment matches ~image_training_obs~ -- entry i holds
    /// image i's local surrogate. Theta is synced from ~gp~ on each
    /// refit; per-image Cholesky uses Eigen LLT (small training size).
    /// Heap-stored because ~GaussianProcessRegression~ holds members
    /// that are not move-constructible (kernel objects, distributed
    /// state handles), so a contiguous vector of values cannot resize.
    std::vector<std::unique_ptr<gpr::GaussianProcessRegression>> image_gps;

    /// Fallback threshold: ~predictAtImage(i, ...)~ routes through the
    /// global ~gp~ until image i has accumulated this many oracle
    /// evaluations. With the hierarchical prior pulling theta_i back
    /// toward the global MAP, the per-image fit on a single
    /// observation is already well-posed -- so the threshold is 1
    /// (the local fit kicks in on the first image-resolved oracle).
    int min_per_image_n_train = 1;

    /// Variance of the hierarchical-Bayes prior on the per-image
    /// log-kernel-parameters: ~log(theta_i) ~ N(log(theta_global),
    /// per_image_prior_s2_log * I)~. Default 0.1 corresponds to
    /// roughly ~30% drift around the global MAP per parameter (in
    /// linear lengthscale / magnSigma2). Without this prior, per-image
    /// SCG on 3-10 rows is unregularised and drifts to noisy local
    /// optima; the resulting inflated per-image variance stalls the
    /// NEB acquisition picker in Phase 1. Tighter values pull
    /// per-image theta_i closer to the global anchor.
    double per_image_prior_s2_log = 0.1;

    /// Atoms configuration cached from ~gp_setup~. Required by
    /// ~setHyperparameters~ and the EMD distance metric.
    gpr::AtomsConfiguration atoms_config;

    /// Callback that builds the (parameters, atoms_config) pair the
    /// GP needs to ~initialize()~. Same shape as
    /// ~GPNEBConfig::gp_setup~. Populated by the caller (typically
    /// from a loaded ~.con~ frame).
    std::function<void(gpr::InputParameters&, gpr::AtomsConfiguration&)>
        gp_setup;

    /// True once ~initialise()~ has populated ~gp~ + ~atoms_config~
    /// from ~gp_setup~. Idempotent across calls.
    bool initialised = false;

    /// Tracks which GP currently owns the ScalapackState singleton's
    /// distributed L factor. ~-1~ means the global ~gp~; ~i >= 0~ means
    /// ~image_gps[i]~. All ~calculate*Dispatched~ predict / variance
    /// paths read from this singleton, so the session refactorises
    /// before handing the singleton to a different owner. Lazy: an
    /// owner switch only triggers a refactor when the next predict
    /// actually arrives, so consecutive predicts on the same GP cost
    /// nothing extra.
    int active_singleton_owner = -1;

    /// Idempotent: build ~gp~ + ~atoms_config~ from ~gp_setup~. After
    /// this the GP is ready for ~setHyperparameters~ + ~optimize~ but
    /// holds no training data yet.
    void initialise()
    {
        if (initialised) return;
        if (!gp_setup) return;
        gpr::InputParameters parameters;
        gp_setup(parameters, atoms_config);
        gp.initialize(parameters, atoms_config);
        initialised = true;
    }

    /// Allocate per-image local GPs sized to the NEB chain. Each
    /// local GP gets the same kernel setup as the global ~gp~ (same
    /// ~gp_setup~ -> identical kernel functions / atoms config) but
    /// starts with an empty training set. Idempotent: redundant calls
    /// with the same ~n_images~ are no-ops; resizing to a different
    /// chain length blows away the previous per-image state.
    void initializePerImage(int n_images)
    {
        if (!initialised) initialise();
        if (!gp_setup) return;
        if (static_cast<int>(image_gps.size()) == n_images) return;
        image_gps.clear();
        image_training_obs.clear();
        image_gps.reserve(n_images);
        image_training_obs.resize(n_images);
        // Per-image kernel sizing placeholder: a 1-row observation
        // with zeros at the dof dimensionality the kernel expects.
        // ~initialize~ does not size the SExp lengthscale vector (it
        // stays at ~[0, 0]~); the data-driven cold start in
        // ~setHyperparameters~ does, but only on a non-empty
        // observation -- ~mean()~ / ~maxCoeff()~ on empty matrices is
        // undefined. A 1-row placeholder hits the cold-start branch,
        // sizes the lengthscale to ~n_pt~, and runs the
        // ~CovalentBondPrior~ seed; subsequent ~refitImageGP~ calls
        // overwrite that seed with the global theta. Without this
        // priming, ~setParameters(global_theta)~ writes past the empty
        // lengthscale and ~decomposeCovarianceMatrix~ aborts in
        // ~SexpatCF::calculateCovarianceMatrix~ with an Eigen
        // out-of-bounds.
        const Eigen::Index D =
            static_cast<Eigen::Index>(atoms_config.positions.cols() *
                                      atoms_config.positions.rows());
        gpr::Observation seed_obs;
        if (D > 0) {
            seed_obs.R.resize(1, D);
            seed_obs.R.setZero();
            seed_obs.E.resize(1, 1);
            seed_obs.E.setZero();
            seed_obs.G.resize(1, D);
            seed_obs.G.setZero();
        }
        for (int i = 0; i < n_images; ++i) {
            gpr::InputParameters parameters;
            gpr::AtomsConfiguration ac_local;
            gp_setup(parameters, ac_local);
            auto g = std::make_unique<gpr::GaussianProcessRegression>();
            g->initialize(parameters, ac_local);
            if (D > 0) {
                g->setHyperparameters(seed_obs, ac_local, true, true, true);
            }
            image_gps.push_back(std::move(g));
        }
        active_singleton_owner = -1;
    }

    /// Append one observation row to ~training_obs~. Mirrors the
    /// internal ~appendObservation~ helper in ~GPNEB.cpp~; lives here
    /// so the controller can use it directly without leaking that
    /// helper.
    void appendObservation(const Eigen::VectorXd& positions, double energy,
                           const Eigen::VectorXd& gradient)
    {
        appendRow(training_obs, positions, energy, gradient);
    }

    /// Build image i's local training subset from the K-nearest
    /// global ~training_obs~ rows to the supplied position, measured
    /// in the kernel's actual EMD distance metric
    /// (~aux::Distance::dist_at~ with unit lengthscale -- the same
    /// metric the SExp kernel uses for covariance assembly, so the
    /// local subset matches the kernel's notion of "near"). When the
    /// global set has fewer than K rows, the subset is the whole set.
    /// Refreshes ~image_training_obs[i]~ in place; per-image GP refit
    /// then runs on this local subset on the next ~refitImageGP(i)~
    /// call. Designed to be called once per outer iter (positions
    /// barely change during inner relax, so the K-NN set is stable).
    void refreshImageLocal(int i, const Eigen::VectorXd& probe_positions,
                           int K = 10)
    {
        if (i < 0 || i >= static_cast<int>(image_training_obs.size())) return;
        const Eigen::Index N = training_obs.R.rows();
        if (N == 0) return;
        const Eigen::Index D = probe_positions.size();
        if (D == 0 || training_obs.R.cols() != D) return;

        gpr::Coord probe_R;
        probe_R.resize(1, D);
        for (Eigen::Index j = 0; j < D; ++j) probe_R(0, j) = probe_positions(j);

        aux::Distance distance;
        gpr::FieldMatrixd dist;
        gpr::FieldMatrixd unit_lengthscale;
        unit_lengthscale.resize(1, 1);
        unit_lengthscale.setConstant(1.0);
        distance.dist_at(probe_R, training_obs.R, atoms_config,
                         unit_lengthscale, dist);

        const Eigen::Index k_eff =
            std::min<Eigen::Index>(K, N);
        std::vector<std::pair<double, Eigen::Index>> ranked;
        ranked.reserve(N);
        for (Eigen::Index n = 0; n < N; ++n) {
            const double d = (dist.cols() > 0) ? dist(0, n) : 0.0;
            ranked.emplace_back(std::isfinite(d) ? d : std::numeric_limits<double>::infinity(), n);
        }
        std::partial_sort(ranked.begin(),
                          ranked.begin() + k_eff,
                          ranked.end());

        image_training_obs[i].R.resize(k_eff, D);
        image_training_obs[i].E.resize(k_eff, 1);
        image_training_obs[i].G.resize(k_eff, D);
        for (Eigen::Index k = 0; k < k_eff; ++k) {
            const Eigen::Index src = ranked[k].second;
            image_training_obs[i].R.row(k) = training_obs.R.row(src);
            image_training_obs[i].E(k, 0) = training_obs.E(src, 0);
            image_training_obs[i].G.row(k) = training_obs.G.row(src);
        }
        // Local set changed -> per-image GP must be re-fitted before
        // the next predictAtImage / varianceAtImage call. Force the
        // singleton to refit by clearing the active owner cache.
        if (active_singleton_owner == i) active_singleton_owner = -1;
    }

    /// Dual-update overload: append to the global ~training_obs~ AND
    /// to image ~image_idx~'s local training set. The per-image set
    /// drives ~predictAtImage(image_idx, ...)~ once it crosses the
    /// ~min_per_image_n_train~ threshold; below threshold those calls
    /// fall through to the global ~gp~. Out-of-range ~image_idx~ (or
    /// per-image storage uninitialised) just degenerates to a
    /// global-only append, matching the single-argument overload.
    void appendObservation(int image_idx, const Eigen::VectorXd& positions,
                           double energy, const Eigen::VectorXd& gradient)
    {
        appendRow(training_obs, positions, energy, gradient);
        if (image_idx >= 0 &&
            image_idx < static_cast<int>(image_training_obs.size())) {
            appendRow(image_training_obs[image_idx], positions, energy,
                      gradient);
        }
    }

    /// Refit image ~i~'s local GP on its current training data, with
    /// theta inherited from the global ~gp~ (no per-image SCG: the
    /// local data is too sparse to give a meaningful hyperparameter
    /// fit, and the shared theta makes the local + global predictions
    /// consistent at the per-image data boundary). After this call
    /// the ScalapackState singleton holds image ~i~'s factor, so
    /// ~active_singleton_owner~ is updated accordingly. No-op if the
    /// local training set is empty.
    void refitImageGP(int i)
    {
        if (i < 0 || i >= static_cast<int>(image_gps.size())) return;
        if (!image_gps[i]) return;
        if (image_training_obs[i].R.rows() == 0) return;
        // Hierarchical-Bayes per-image fit. The earlier
        // ~setParameters(global_theta)~ shortcut collapsed each
        // per-image GP to the global MAP, so per-image variance at
        // well-sampled points pinned to zero (same as global) and
        // the acquisition picker had no signal to distinguish images
        // by information content. The user's "hyperparams are stuck"
        // diagnosis: at the GP-min trap, repeated oracle pings on
        // the same geometry add near-redundant rows; if every image
        // shares one theta and that theta is at a flat SCG MAP, the
        // chain pins.
        //
        // Per-image SCG warm-started from the global theta gives
        // each image its own theta_i that drifts under per-image
        // data (the warm-start anchors the search near the global
        // optimum, the data-driven cold-start priors from
        // ~setHyperparameters~ regularise the small-N fit). Combined
        // with the per-image GP's LAPLACE_SLICE uncertainty mode
        // already wired through ~applyConfigToGP~, the per-image
        // predictive distribution now integrates over a per-image
        // theta posterior -- so per-image variance carries genuine
        // hyperparameter-uncertainty signal even at well-sampled
        // points.
        //
        // This is a first-pass hierarchical fit: it warm-starts at
        // the global MAP but adds no explicit prior density on
        // ~theta_i - theta_global~. The full hierarchy
        // (~theta_i ~ N(theta_global, tau^2)~ with a Gaussian prior
        // on the kernel parameters centred at the global MAP) is
        // the next layer if the warm-start anchor turns out to be
        // too loose under sparse per-image data.
        const Eigen::VectorXd theta_global = gp.packInlaHyperparameters();
        image_gps[i]->setHyperparameters(image_training_obs[i], atoms_config,
                                         true, true, true);
        if (theta_global.size() > 0) image_gps[i]->setParameters(theta_global);
        // Activate the hierarchical-Bayes prior on the per-image
        // kernel log-parameters. The first-pass version of this method
        // ran per-image SCG with only the data-driven seeds from
        // ~setHyperparameters~ + a warm start at the global MAP --
        // unregularised on 3-10 rows, so ~theta_i~ drifted to noisy
        // local optima, inflating per-image variance and stalling the
        // NEB picker in Phase 1 (~ntrain~ blew to 90+ on baker_02_hcch
        // before CI activation). The hierarchical prior
        // ~log(theta_i) ~ N(log(theta_global), s2_log)~ adds a
        // log-space Gaussian density to the SCG NLML objective; the
        // posterior shrinks per-image ~theta_i~ back toward the global
        // anchor while still allowing data-driven drift when per-image
        // observations genuinely disagree with the global fit.
        if (theta_global.size() > 0 && per_image_prior_s2_log > 0.0) {
            image_gps[i]->setHierarchicalPrior(theta_global,
                                               per_image_prior_s2_log);
        }
        image_gps[i]->optimize(image_training_obs[i]);
        image_gps[i]->updateModelWithFullData(image_training_obs[i]);
        active_singleton_owner = i;
    }

    /// Ensure the global ~gp~ owns the singleton. Cheap when already
    /// active (returns immediately); refactorises the global K when
    /// switching from a per-image owner. Call before any ~gp.calculate*~
    /// or any ~gp~ predict that needs the cached factor.
    void ensureSingletonForGlobal()
    {
        if (active_singleton_owner == -1) return;
        if (training_obs.R.rows() == 0) return;
        gp.updateModelWithFullData(training_obs);
        active_singleton_owner = -1;
    }

    /// Ensure image ~i~'s local GP owns the singleton, refitting on
    /// demand. Cheap when already active; otherwise re-syncs theta
    /// from the global and refactorises the per-image K. Call before
    /// any ~image_gps[i].calculate*~ predict.
    void ensureSingletonForImage(int i)
    {
        if (i < 0 || i >= static_cast<int>(image_gps.size())) return;
        if (image_training_obs[i].R.rows() == 0) return;
        if (active_singleton_owner == i) return;
        refitImageGP(i);
    }

    /// Per-image predict with global fallback. Returns the predicted
    /// (energy, gradient) in ~probe~. If image ~i~'s local set has at
    /// least ~min_per_image_n_train~ rows the call goes through the
    /// local GP; otherwise it routes through the global ~gp~ (the
    /// usual case during the first few outer iters before any image
    /// has been oracled repeatedly).
    void predictAtImage(int i, gpr::Observation& probe)
    {
        const bool use_local =
            i >= 0 && i < static_cast<int>(image_gps.size()) &&
            image_gps[i] &&
            image_training_obs[i].E.rows() >= min_per_image_n_train;
        if (use_local) {
            ensureSingletonForImage(i);
            image_gps[i]->calculatePotentialDispatched(probe);
        } else {
            ensureSingletonForGlobal();
            gp.calculatePotentialDispatched(probe);
        }
    }

    /// Per-image variance probe with global fallback. Same fallback
    /// rule as ~predictAtImage~; lives separately because the variance
    /// path uses ~calculateVarianceDispatched~ rather than the mean
    /// dispatcher.
    void varianceAtImage(int i, gpr::Observation& probe)
    {
        const bool use_local =
            i >= 0 && i < static_cast<int>(image_gps.size()) &&
            image_gps[i] &&
            image_training_obs[i].E.rows() >= min_per_image_n_train;
        if (use_local) {
            ensureSingletonForImage(i);
            image_gps[i]->calculateVarianceDispatched(probe);
        } else {
            ensureSingletonForGlobal();
            gp.calculateVarianceDispatched(probe);
        }
    }

    /// Convenience: refit hyperparameters then optimize.
    /// ~reinit_seeds~ controls whether ~setHyperparameters~ re-derives
    /// seeds from data statistics (cold) or warm-starts from the
    /// previous fit. See ~GPNEB.cpp~ for the cold/warm rationale.
    void refitGP(bool reinit_seeds)
    {
        if (!initialised) initialise();
        gp.setHyperparameters(training_obs, atoms_config, reinit_seeds,
                              reinit_seeds, reinit_seeds);
        gp.optimize(training_obs);
    }

    /// Rebuild ~gp~'s internal model state (R_matrix, R_indices,
    /// energy_and_gradient, distributed Cholesky factor, posterior
    /// weights) from the current ~training_obs~ WITHOUT re-running
    /// hyperparameter optimisation. Use after a sibling phase (e.g.
    /// OCINEB MMF burst) mutates ~training_obs~ between outer-iter
    /// retrains: the burst's internal AtomicDimer GP factorises a
    /// different-sized covariance into the singleton
    /// ~ScalapackState~ cache, so ~gp~'s distributed L is stale by
    /// the time the next NEB iter probes variance / runs a solve.
    /// ~updateModelWithFullData~ reassembles R_matrix and calls
    /// ~decomposeCovarianceMatrix~, which repopulates the singleton
    /// cache with ~gp~'s factor at the new training size. Cheaper
    /// than ~refitGP~ (no SCG NLML evaluations); the next outer
    /// iter's natural retrain handles hyperparameter updates.
    void refreshCovarianceCache()
    {
        if (!initialised) return;
        if (training_obs.R.rows() == 0) return;
        gp.updateModelWithFullData(training_obs);
        active_singleton_owner = -1;
    }

private:
    /// Shared row-append helper for both the global and per-image
    /// ~training_obs~ buffers. Conservative-resizes preserve previously
    /// committed rows when growing the Observation in place.
    static void appendRow(gpr::Observation& obs,
                          const Eigen::VectorXd& positions, double energy,
                          const Eigen::VectorXd& gradient)
    {
        const Eigen::Index D = positions.size();
        const Eigen::Index n0 = obs.R.rows();
        if (n0 == 0) {
            obs.R.resize(1, D);
            obs.E.resize(1, 1);
            obs.G.resize(1, D);
        } else {
            obs.R.conservativeResize(n0 + 1, D);
            obs.E.conservativeResize(n0 + 1, 1);
            obs.G.conservativeResize(n0 + 1, D);
        }
        const Eigen::Index k = obs.R.rows() - 1;
        for (Eigen::Index j = 0; j < D; ++j) obs.R(k, j) = positions(j);
        obs.E(k, 0) = energy;
        for (Eigen::Index j = 0; j < D; ++j) obs.G(k, j) = gradient(j);
    }
};

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_SESSION_H_
