// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "ActiveGP.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pot {
namespace {

bool sampleFinite(const double* values, long count)
{
    if (values == nullptr) return false;
    for (long i = 0; i < count; ++i)
        if (!std::isfinite(values[i])) return false;
    return true;
}

}  // namespace

ActiveGP::ActiveGP(std::shared_ptr<gpr::neb::ActiveLearningSession> session,
                   OracleFn oracle, Config config)
    : session_(std::move(session)), oracle_(std::move(oracle)), config_(config)
{
    if (!session_) throw std::invalid_argument("ActiveGP: null session");
    if (!oracle_) throw std::invalid_argument("ActiveGP: null oracle");
    session_->setRefitTrainingRevisions(config_.refit_training_revisions);
    // The gate asks how much of the function the rows leave undetermined and
    // compares that with the noise. A predictive variance already contains
    // the noise, so its root never falls below one sigma and the gate at
    // sigma_lo_factor = 1 would never open.
    session_->gp.setVarianceConvention(
        gpr::GaussianProcessRegression::VarianceConvention::Latent);
}

std::uint64_t ActiveGP::modelState() const noexcept
{
    return session_->surfaceEpoch();
}

long ActiveGP::trainingSize() const noexcept
{
    return static_cast<long>(session_->training_obs.R.rows());
}

double ActiveGP::noiseSigma() const
{
    // Likelihood variance plus jitter in the units of the reported variances:
    // the diagonal the posterior conditions on. The latent variance of a
    // trained row stays below it, so a gate at one sigma does not ask again
    // for what the model has learned, unless the calibration of the reported
    // variances finds the rows worse predicted than the kernel promises.
    return std::sqrt(session_->gp.getPhysicalTotalDiagonalRegularization());
}

void ActiveGP::predict(long n_atoms, const double* positions, double* forces,
                       double* energy, double* variance)
{
    const long dof = 3 * n_atoms;
    // The model answers from the posterior of the last boundary, which the
    // caller has activated. The session would first condition on every row it
    // stores, so a prediction through it moves the surface under a host that
    // declared no boundary.
    gpr::GaussianProcessRegression& gp = session_->gp;
    gpr::Observation query;
    query.R = Eigen::Map<const Eigen::RowVectorXd>(positions, dof);
    gp.calculatePotentialDispatched(query);

    *energy = (query.E.size() > 0) ? query.E(0, 0) : 0.0;
    if (query.G.rows() > 0 && query.G.cols() == dof) {
        for (long i = 0; i < dof; ++i)
            forces[i] = -query.G(0, i);
    } else {
        for (long i = 0; i < dof; ++i)
            forces[i] = 0.0;
    }

    double var = std::numeric_limits<double>::infinity();
    Eigen::RowVectorXd gate;
    if (gp.tryGateEnergyVariance(query, gate) && gate.size() > 0) {
        var = gate(0);
    } else {
        gpr::Observation probe;
        probe.R = query.R;
        gp.calculateVarianceDispatched(probe);
        if (probe.E.size() > 0) var = probe.E(0, 0);
    }
    *variance = std::max(var, 0.0);
}

double ActiveGP::forceSigma(long n_atoms, const double* positions)
{
    const long dof = 3 * n_atoms;
    gpr::Observation probe;
    probe.R = Eigen::Map<const Eigen::RowVectorXd>(positions, dof);
    // Read from the active posterior, as in predict().
    session_->gp.calculateVarianceDispatched(probe);
    if (probe.G.rows() != 1 || probe.G.cols() != dof || !probe.G.allFinite())
        return std::numeric_limits<double>::infinity();
    return std::sqrt(std::max(probe.G.maxCoeff(), 0.0));
}

int ActiveGP::acquire(long n_atoms, const double* positions,
                      const int* atomic_nrs, const double* box, double* energy,
                      double* forces, AcquireReason reason, bool learn)
{
    if (on_acquire_) on_acquire_(reason);
    const int rc = oracle_(n_atoms, positions, atomic_nrs, box, energy, forces);
    ++oracle_calls_;
    if (rc != 0) return rc;
    // 3 * n_atoms overflows a hostile count. A non-finite sample would
    // stay in the posterior: distances and the kernel become NaN.
    if (n_atoms <= 0 || n_atoms > std::numeric_limits<long>::max() / 3)
        return -1;
    const long dof = 3 * n_atoms;
    if (energy == nullptr || positions == nullptr || !std::isfinite(*energy) ||
        !sampleFinite(positions, dof) || !sampleFinite(forces, dof))
        return 1;
    if (!learn) return 0;

    Eigen::VectorXd R(dof);
    Eigen::VectorXd G(dof);
    for (long i = 0; i < dof; ++i) {
        R(i) = positions[i];
        G(i) = -forces[i];
    }
    // Acquisition: the row is recorded (and archived) immediately.
    // Incorporation -- the refit that moves the surface -- waits for a
    // declared boundary.
    session_->appendObservation(R, *energy, G);
    pending_incorporation_ = true;
    return 0;
}

void ActiveGP::incorporate()
{
    std::lock_guard<std::mutex> guard(mutex_);
    if (!pending_incorporation_) return;
    const std::uint64_t before = session_->surfaceEpoch();
    // The session's own training-revision cadence decides whether this
    // is a full hyperparameter refit or a fixed-theta rematerialize.
    session_->refreshCovarianceCache();
    pending_incorporation_ = false;
    const std::uint64_t after = session_->surfaceEpoch();
    if (after != before && on_model_update_) on_model_update_(after);
}

int ActiveGP::force(long n_atoms, const double* positions,
                    const int* atomic_nrs, double* forces, double* energy,
                    double* variance, const double* box)
{
    if (n_atoms <= 0 || positions == nullptr || forces == nullptr ||
        energy == nullptr) {
        return -1;
    }
    std::lock_guard<std::mutex> guard(mutex_);

    // Acquired rows do not define a posterior before incorporation.
    const bool cold = !session_->gp.activateMaterializedPosterior();
    double var = 0.0;
    bool prediction_bad = false;
    if (!cold) {
        predict(n_atoms, positions, forces, energy, &var);
        // *energy is the prediction only after this write. On the cold
        // path the caller's slot is unread and must not skip acquisition.
        // A non-finite prediction is delegated. abs is not applied to a
        // non-finite force, and a zero gradient is not returned as success.
        prediction_bad = !std::isfinite(*energy) || !std::isfinite(var) ||
                         !sampleFinite(forces, 3 * n_atoms);
    }

    const double sigma = noiseSigma();
    const double lo = config_.sigma_lo_factor * sigma;
    const double hi = config_.sigma_hi_factor * sigma;
    const double sd = std::sqrt(var);

    // A cold model has no posterior to gate on, and a prediction that is not
    // finite has no deviation: the oracle answers, and the row is learned.
    const bool predicted = !cold && !prediction_bad;
    const bool refused = predicted && sd > hi;
    bool delegate = !predicted || sd > lo;
    if (!delegate) delegate = !(forceSigma(n_atoms, positions) <= lo);
    AcquireReason reason =
        refused ? AcquireReason::Reject : AcquireReason::Variance;
    bool learn = !refused;

    // Certify below force: a surrogate convergence claim is verified
    // against ground truth before it can stand. A non-finite prediction
    // already delegated, so this loop only sees finite forces.
    if (!delegate && config_.certify_below_force > 0.0) {
        double max_force = 0.0;
        for (long i = 0; i < 3 * n_atoms; ++i)
            max_force = std::max(max_force, std::abs(forces[i]));
        if (max_force < config_.certify_below_force) {
            delegate = true;
            reason = AcquireReason::Certify;
            learn = true;
        }
    }

    if (!delegate) {
        if (variance != nullptr) *variance = var;
        return 0;
    }

    const int rc = acquire(n_atoms, positions, atomic_nrs, box, energy, forces,
                           reason, learn);
    if (rc != 0) return rc;
    // The oracle is exact at the point it was called.
    if (variance != nullptr) *variance = 0.0;
    return 0;
}

int ActiveGP::forceBatch(long n_systems, long n_atoms, const double* positions,
                         const int* atomic_nrs, double* forces,
                         double* energies, double* variances,
                         const double* boxes)
{
    if (n_systems <= 0 || n_atoms <= 0 || positions == nullptr ||
        forces == nullptr || energies == nullptr) {
        return -1;
    }
    std::lock_guard<std::mutex> guard(mutex_);
    const long dof = 3 * n_atoms;
    // Acquired rows do not define a posterior before incorporation.
    const bool cold = !session_->gp.activateMaterializedPosterior();

    std::vector<double> var(static_cast<std::size_t>(n_systems), 0.0);
    long worst = -1;
    double worst_sd = -1.0;
    long bad = -1;
    for (long s = 0; s < n_systems; ++s) {
        if (cold) {
            // No posterior yet. Zero force and zero variance on a system
            // this call does not acquire would be a stationary, exact
            // answer. Leave those slots non-finite and infinitely
            // uncertain. The acquired system is overwritten below.
            energies[s] = std::numeric_limits<double>::quiet_NaN();
            var[static_cast<std::size_t>(s)] =
                std::numeric_limits<double>::infinity();
            for (long i = 0; i < dof; ++i)
                forces[s * dof + i] = std::numeric_limits<double>::quiet_NaN();
        } else {
            predict(n_atoms, positions + s * dof, forces + s * dof,
                    &energies[s], &var[static_cast<std::size_t>(s)]);
            const bool finite_prediction =
                std::isfinite(energies[s]) &&
                std::isfinite(var[static_cast<std::size_t>(s)]) &&
                sampleFinite(forces + s * dof, dof);
            // NaN does not compare above worst_sd, so a broken prediction
            // would otherwise be skipped and returned as success.
            if (!finite_prediction) {
                if (bad < 0) bad = s;
                continue;
            }
        }
        const double sd = std::sqrt(var[static_cast<std::size_t>(s)]);
        if (sd > worst_sd) {
            worst_sd = sd;
            worst = s;
        }
    }

    const double sigma = noiseSigma();
    const double lo = config_.sigma_lo_factor * sigma;
    const double hi = config_.sigma_hi_factor * sigma;

    // Acquisition: one system is worth a true evaluation this round. A
    // prediction that is not finite comes first and is always learned, then
    // the energy with the largest deviation above the gate. The force
    // components are asked for when every energy is resolved.
    long pick = cold ? 0 : bad;
    bool learn = true;
    if (pick < 0 && worst_sd > lo) {
        pick = worst;
        learn = !(worst_sd > hi);
    } else if (pick < 0) {
        double largest = lo;
        for (long s = 0; s < n_systems; ++s) {
            const double sd = forceSigma(n_atoms, positions + s * dof);
            if (sd <= largest) continue;
            largest = sd;
            pick = s;
        }
    }
    if (pick >= 0) {
        const int rc = acquire(n_atoms, positions + pick * dof, atomic_nrs,
                               boxes != nullptr ? boxes + pick * 9 : nullptr,
                               &energies[pick], forces + pick * dof,
                               AcquireReason::Batch, learn);
        if (rc != 0) return rc;
        var[static_cast<std::size_t>(pick)] = 0.0;
    }

    if (variances != nullptr) {
        for (long s = 0; s < n_systems; ++s) {
            variances[s] = var[static_cast<std::size_t>(s)];
        }
    }

    // The batch call is an incorporation boundary.
    if (pending_incorporation_) {
        const std::uint64_t before = session_->surfaceEpoch();
        session_->refreshCovarianceCache();
        pending_incorporation_ = false;
        const std::uint64_t after = session_->surfaceEpoch();
        if (after != before && on_model_update_) on_model_update_(after);
    }
    // Cold leftovers stay non-finite on purpose (see above) and the
    // batch contract still returns 0 after the one acquisition. A warm
    // batch that still holds a non-finite system did not answer.
    if (!cold) {
        for (long s = 0; s < n_systems; ++s) {
            if (!std::isfinite(energies[s]) ||
                !sampleFinite(forces + s * dof, dof))
                return 1;
        }
    }
    return 0;
}

}  // namespace pot
