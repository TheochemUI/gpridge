// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_SCOPED_KERNEL_STATE_H_
#define GPR_ML_LAPLACE_SCOPED_KERNEL_STATE_H_

#include "../../../data_types/EigenHelpers.h"
#include "../../covariance_functions/SexpatCF.h"

namespace gpr {
namespace laplace {

/// RAII guard: snapshots (magnSigma2, lengthScales, sigma2) at
/// construction and restores them at destruction.
///
/// Used by calculatePotentialLaplace to mutate kernel hyperparameters
/// per CCD grid point without risking state leakage on early returns.
/// Before this guard existed, the function had 80+ lines of manual
/// save/restore sprinkled across multiple early-return paths -- every
/// new bail-out was a potential state-leak bug.
///
/// Non-copyable, non-movable: the guard owns a fixed scope.
class ScopedKernelState {
public:
    /// @param kernel  SexpAt covariance function whose magn + ls to snapshot
    /// @param sigma2  reference to the noise variance member in the GPR
    ScopedKernelState(SexpatCF& kernel, double& sigma2) noexcept
        : kernel_(kernel),
          sigma2_ref_(sigma2),
          saved_magn_(kernel.getMagnSigma2()),
          saved_ls_(kernel.getLengthScaleRef()),
          saved_sigma2_(sigma2)
    {}

    ~ScopedKernelState() noexcept { restore(); }

    /// Restore the snapshot mid-scope. Called automatically by the
    /// dtor; exposed publicly so callers that need the snapshot's
    /// state side-effects (e.g. re-decomposing the covariance matrix
    /// at theta_star while still owning the guard) don't have to
    /// drop the guard. Idempotent.
    void restore() noexcept
    {
        kernel_.setMagnSigma2(saved_magn_);
        kernel_.getLengthScaleRef() = saved_ls_;
        sigma2_ref_ = saved_sigma2_;
    }

    ScopedKernelState(const ScopedKernelState&) = delete;
    ScopedKernelState(ScopedKernelState&&) = delete;
    ScopedKernelState& operator=(const ScopedKernelState&) = delete;
    ScopedKernelState& operator=(ScopedKernelState&&) = delete;

    /// Apply a theta vector to the kernel state.
    /// theta = (log magn, log ls_1, ..., log ls_nls, log noise).
    void applyTheta(const Eigen::VectorXd& theta)
    {
        if (theta.size() < 2) return;
        kernel_.setMagnSigma2(std::exp(theta(0)));
        auto& ls = kernel_.getLengthScaleRef();
        const int n_ls = static_cast<int>(ls.size());
        for (int i = 0; i < n_ls && (1 + i) < theta.size() - 1; ++i) {
            ls(0, i) = std::exp(theta(1 + i));
        }
        sigma2_ref_ = std::exp(theta(theta.size() - 1));
    }

private:
    SexpatCF& kernel_;
    double& sigma2_ref_;
    const double saved_magn_;
    const FieldMatrixd saved_ls_;
    const double saved_sigma2_;
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_SCOPED_KERNEL_STATE_H_
