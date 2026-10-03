// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "ActiveGP.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pot {

ActiveGP::ActiveGP(std::shared_ptr<gpr::neb::ActiveLearningSession> session,
                   OracleFn oracle, Config config)
    : session_(std::move(session)), oracle_(std::move(oracle)), config_(config)
{
    if (!session_) throw std::invalid_argument("ActiveGP: null session");
    if (!oracle_) throw std::invalid_argument("ActiveGP: null oracle");
    session_->setRefitTrainingRevisions(config_.refit_training_revisions);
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
    const double sigma2 = session_->gp.getLikGaussian().getSigma2();
    return std::sqrt(std::max(sigma2, 0.0));
}

void ActiveGP::predict(long n_atoms, const double* positions, double* forces,
                       double* energy, double* variance)
{
    const long dof = 3 * n_atoms;
    gpr::Observation query;
    query.R.resize(1, dof);
    for (long i = 0; i < dof; ++i)
        query.R(0, i) = positions[i];
    session_->predictAtImage(-1, query);

    *energy = (query.E.size() > 0) ? query.E(0, 0) : 0.0;
    if (query.G.rows() > 0 && query.G.cols() == dof) {
        for (long i = 0; i < dof; ++i)
            forces[i] = -query.G(0, i);
    } else {
        for (long i = 0; i < dof; ++i)
            forces[i] = 0.0;
    }

    double var = 0.0;
    Eigen::RowVectorXd gate;
    if (session_->gp.tryGateEnergyVariance(query, gate) && gate.size() > 0) {
        var = gate(0);
    } else {
        gpr::Observation probe = query;
        session_->gp.calculateVariance(probe);
        if (probe.E.size() > 0) var = probe.E(0, 0);
    }
    *variance = std::max(var, 0.0);
}

int ActiveGP::acquire(long n_atoms, const double* positions,
                      const int* atomic_nrs, const double* box, double* energy,
                      double* forces, AcquireReason reason, bool learn)
{
    if (on_acquire_) on_acquire_(reason);
    const int rc = oracle_(n_atoms, positions, atomic_nrs, box, energy, forces);
    ++oracle_calls_;
    if (rc != 0) return rc;
    if (!learn) return 0;

    const long dof = 3 * n_atoms;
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
    if (!cold) {
        predict(n_atoms, positions, forces, energy, &var);
        // *energy is the prediction only after this write. On the cold
        // path the caller's slot is unread and must not skip acquisition.
        // A non-finite prediction returns a sized zero gradient and does
        // not call abs on the force.
        if (!std::isfinite(*energy)) {
            for (long i = 0; i < 3 * n_atoms; ++i)
                forces[i] = 0.0;
            if (variance != nullptr) *variance = var;
            return 0;
        }
    }

    const double sigma = noiseSigma();
    const double lo = config_.sigma_lo_factor * sigma;
    const double hi = config_.sigma_hi_factor * sigma;
    const double sd = std::sqrt(var);

    // A cold model has no posterior to gate on.
    bool delegate = cold || sd > lo;
    AcquireReason reason =
        cold ? AcquireReason::Variance
             : (sd > hi ? AcquireReason::Reject : AcquireReason::Variance);
    bool learn = !(!cold && sd > hi);

    // Certify below force: a surrogate convergence claim is verified
    // against ground truth before it can stand.
    if (!delegate && config_.certify_below_force > 0.0) {
        double max_force = 0.0;
        bool finite_forces = true;
        for (long i = 0; i < 3 * n_atoms; ++i) {
            if (!std::isfinite(forces[i])) {
                finite_forces = false;
                break;
            }
            max_force = std::max(max_force, std::abs(forces[i]));
        }
        if (!finite_forces) {
            for (long i = 0; i < 3 * n_atoms; ++i)
                forces[i] = 0.0;
        } else if (max_force < config_.certify_below_force) {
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
    for (long s = 0; s < n_systems; ++s) {
        if (cold) {
            for (long i = 0; i < dof; ++i)
                forces[s * dof + i] = 0.0;
            energies[s] = 0.0;
        } else {
            predict(n_atoms, positions + s * dof, forces + s * dof,
                    &energies[s], &var[static_cast<std::size_t>(s)]);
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

    // Acquisition: the least resolved system above the gate is the
    // one worth a true evaluation this round.
    if (cold || (worst >= 0 && worst_sd > lo)) {
        const long pick = cold ? 0 : worst;
        const bool learn = cold || worst_sd <= hi;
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
    return 0;
}

}  // namespace pot
