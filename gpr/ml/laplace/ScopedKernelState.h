// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_SCOPED_KERNEL_STATE_H_
#define GPR_ML_LAPLACE_SCOPED_KERNEL_STATE_H_

#include "../../../data_types/EigenHelpers.h"
#include "../../covariance_functions/SexpatCF.h"
#include "../../observation_models/LikGaussian.h"

namespace gpr {
namespace laplace {

/// RAII guard: snapshots (magnSigma2, lengthScales, sigma2) at
/// construction and restores them at destruction.
///
/// Used by Laplace and SVGD grid/particle loops to mutate hyperparameters
/// without leaking rank-local state across early returns.
///
/// Non-copyable, non-movable: the guard owns a fixed scope.
class ScopedKernelState {
public:
    /// @param kernel  SexpAt covariance function whose magn + ls to snapshot
    /// @param sigma2  reference to the noise variance member in the GPR
    /// @param likelihood optional Gaussian likelihood whose noise is theta-owned
    ScopedKernelState(SexpatCF& kernel, double& sigma2,
                      LikGaussian* likelihood = nullptr) noexcept
        : kernel_(kernel),
          sigma2_ref_(sigma2),
          likelihood_(likelihood),
          saved_magn_(kernel.getMagnSigma2()),
          saved_ls_(kernel.getLengthScaleRef()),
          saved_sigma2_(sigma2),
          saved_likelihood_sigma2_(likelihood != nullptr
                                        ? likelihood->getSigma2()
                                        : 0.0)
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
        if (likelihood_ != nullptr) {
            likelihood_->setSigma2(saved_likelihood_sigma2_);
        }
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
        const int n_cov = 1 + n_ls;
        for (int i = 0; i < n_ls && (1 + i) < theta.size(); ++i) {
            ls(0, i) = std::exp(theta(1 + i));
        }
        if (theta.size() > n_cov) {
            const double noise = std::exp(theta(theta.size() - 1));
            sigma2_ref_ = noise;
            if (likelihood_ != nullptr) {
                likelihood_->setSigma2(noise);
            }
        }
    }

private:
    SexpatCF& kernel_;
    double& sigma2_ref_;
    LikGaussian* const likelihood_;
    const double saved_magn_;
    const FieldMatrixd saved_ls_;
    const double saved_sigma2_;
    const double saved_likelihood_sigma2_;
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_SCOPED_KERNEL_STATE_H_
