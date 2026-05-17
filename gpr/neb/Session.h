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
#include <functional>

#include "gpr/ml/GaussianProcessRegression.h"
#include "structures/Structures.h"

namespace gpr {
namespace neb {

/// Shared GP + training data state for an active-learning saddle
/// search session. Caller-owned, passed by pointer to ~gpNEB~ and
/// ~AtomicDimer~ entry points.
struct ActiveLearningSession {
    /// Growing training data. Appended by every oracle call from
    /// every phase (NEB explore, NEB CI, Dimer MMF).
    gpr::Observation training_obs;

    /// Single GP instance. Initialised lazily via ~initialise()~ from
    /// ~gp_setup~. Queried by NEB inner relaxation, NEB picker
    /// variance probes, and Dimer rotation/translation.
    gpr::GaussianProcessRegression gp;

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

    /// Append one observation row to ~training_obs~. Mirrors the
    /// internal ~appendObservation~ helper in ~GPNEB.cpp~; lives here
    /// so the controller can use it directly without leaking that
    /// helper.
    void appendObservation(const Eigen::VectorXd& positions, double energy,
                           const Eigen::VectorXd& gradient)
    {
        const Eigen::Index D = positions.size();
        const Eigen::Index n0 = training_obs.R.rows();
        if (n0 == 0) {
            training_obs.R.resize(1, D);
            training_obs.E.resize(1, 1);
            training_obs.G.resize(1, D);
        } else {
            training_obs.R.conservativeResize(n0 + 1, D);
            training_obs.E.conservativeResize(n0 + 1, 1);
            training_obs.G.conservativeResize(n0 + 1, D);
        }
        const Eigen::Index k = training_obs.R.rows() - 1;
        for (Eigen::Index j = 0; j < D; ++j) training_obs.R(k, j) = positions(j);
        training_obs.E(k, 0) = energy;
        for (Eigen::Index j = 0; j < D; ++j) training_obs.G(k, j) = gradient(j);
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
    }
};

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_SESSION_H_
