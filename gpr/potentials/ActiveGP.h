// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_POTENTIALS_ACTIVEGP_H_
#define GPR_POTENTIALS_ACTIVEGP_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "gpr/neb/Session.h"

namespace pot {

/// Learn-on-the-fly surrogate that IS a potential.
///
/// A caller that can hold a potential can hold this: force() answers
/// from the Gaussian process when the posterior is resolved and
/// delegates to the oracle when it is not, so eOn, ASE, or any driver
/// gets active learning without owning a loop.
///
/// The gate is two-sided and self-referential: the latent standard
/// deviation of the energy in multiples of the model's own noise
/// (FLARE/VASP/DP-GEN prior art). Under ~sigma_lo~ the GP answers;
/// between ~sigma_lo~ and ~sigma_hi~ the oracle is called and the row
/// is learned; above ~sigma_hi~ the geometry is treated as
/// unresolvable garbage -- the oracle still answers, but the row is
/// not incorporated.
///
/// Acquisition and incorporation are split. An oracle result is
/// returned verbatim the moment it is obtained (acquisition, always
/// allowed), and its row is stored. The model takes stored rows in
/// only at a declared boundary: a batch call or an explicit hint. The
/// training-revision cadence of the session decides there whether the
/// hyperparameters are fitted again. Between two boundaries every
/// answer comes from the same posterior, so drivers that keep
/// quasi-Newton history can trust the surface; modelState() reports
/// the epoch, and the update hook fires when a boundary changes it.
/// Gate and cadence settings for [`ActiveGP`].
struct ActiveGPConfig {
    /// Delegate above this multiple of the noise: the square root of the
    /// likelihood variance plus jitter, in the units of the energy.
    double sigma_lo_factor = 1.0;
    /// Above this multiple the geometry is not learned from.
    double sigma_hi_factor = 20.0;
    /// A GP force magnitude under this triggers an unconditional
    /// oracle call, so a driver's convergence claim is always backed
    /// by ground truth (FINETUNA relaxed-only rule). Non-positive
    /// disables the certificate.
    double certify_below_force = 0.0;
    /// Refit cadence in training-set appends, forwarded to the
    /// session. Zero refits at every incorporation boundary.
    std::uint64_t refit_training_revisions = 5;
};

class ActiveGP {
public:
    /// Ground truth. Returns 0 on success, positive recoverable,
    /// negative fatal, matching the engine ABI convention.
    using OracleFn = std::function<int(long n_atoms, const double* positions,
                                       const int* atomic_nrs, const double* box,
                                       double* energy, double* forces)>;

    /// Fired when a point is delegated, before the oracle runs.
    enum class AcquireReason { Variance, Certify, Batch, Reject };
    using AcquireHook = std::function<void(AcquireReason)>;
    /// Fired after an incorporation changed the surface.
    using ModelUpdateHook = std::function<void(std::uint64_t epoch)>;

    using Config = ActiveGPConfig;

    ActiveGP(std::shared_ptr<gpr::neb::ActiveLearningSession> session,
             OracleFn oracle, Config config = Config());

    /// Monotone surface epoch: changes only when an incorporation
    /// changes the posterior. Host caches key on this.
    [[nodiscard]] std::uint64_t modelState() const noexcept;

    /// Training rows currently held.
    [[nodiscard]] long trainingSize() const noexcept;

    /// Oracle calls made through this surrogate.
    [[nodiscard]] long oracleCalls() const noexcept
    {
        return oracle_calls_;
    }

    void setAcquireHook(AcquireHook hook)
    {
        on_acquire_ = std::move(hook);
    }
    void setModelUpdateHook(ModelUpdateHook hook)
    {
        on_model_update_ = std::move(hook);
    }

    /// LOTF force. Returns 0 on success; a nonzero oracle return is
    /// propagated unchanged.
    int force(long n_atoms, const double* positions, const int* atomic_nrs,
              double* forces, double* energy, double* variance,
              const double* box);

    /// Batched channel and incorporation boundary. Every system is
    /// predicted; the least resolved one above the gate is delegated
    /// to the oracle and learned, which is OIE-class argmax-variance
    /// acquisition from inside a passive potential. Systems share one
    /// composition.
    int forceBatch(long n_systems, long n_atoms, const double* positions,
                   const int* atomic_nrs, double* forces, double* energies,
                   double* variances, const double* boxes);

    /// Host-requested incorporation boundary (the ABI hint channel).
    void incorporate();

private:
    std::shared_ptr<gpr::neb::ActiveLearningSession> session_;
    OracleFn oracle_;
    Config config_;
    AcquireHook on_acquire_;
    ModelUpdateHook on_model_update_;
    long oracle_calls_ = 0;
    bool pending_incorporation_ = false;
    mutable std::mutex mutex_;

    /// Mean and latent energy variance at one geometry. The variance is
    /// infinite when the model reports none, so a missing variance never
    /// reads as an exact answer.
    void predict(long n_atoms, const double* positions, double* forces,
                 double* energy, double* variance);

    /// Call the oracle and record the row unless it is rejected.
    int acquire(long n_atoms, const double* positions, const int* atomic_nrs,
                const double* box, double* energy, double* forces,
                AcquireReason reason, bool learn);

    [[nodiscard]] double noiseSigma() const;
};

}  // namespace pot

#endif
