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
/// construction and restores them at destruction. Used by the Laplace
/// predictor to mutate the kernel hyperparameters per CCD grid point
/// without leaking that state to downstream callers.
///
/// Non-copyable and non-movable: the guard owns a fixed scope.
class ScopedKernelState {
public:
    /// @param kernel   the SexpAt covariance function whose magn + ls to save
    /// @param sigma2   the noise variance member reference in the GPR
    ScopedKernelState(SexpatCF& kernel, double& sigma2) noexcept
        : kernel_(kernel),
          sigma2_ref_(sigma2),
          saved_magn_(kernel.getMagnSigma2()),
          saved_ls_(kernel.getLengthScaleRef()),
          saved_sigma2_(sigma2)
    {}

    ~ScopedKernelState() noexcept
    {
        kernel_.setMagnSigma2(saved_magn_);
        kernel_.getLengthScaleRef() = saved_ls_;
        sigma2_ref_ = saved_sigma2_;
    }

    ScopedKernelState(const ScopedKernelState&) = delete;
    ScopedKernelState(ScopedKernelState&&) = delete;
    ScopedKernelState& operator=(const ScopedKernelState&) = delete;
    ScopedKernelState& operator=(ScopedKernelState&&) = delete;

    /// Apply theta to the kernel: theta = (log magn, log ls..., log noise).
    /// Utility for CCD grid iteration; separated from the guard so tests
    /// can construct the guard independently of the grid logic.
    void applyTheta(const Eigen::VectorXd& theta)
    {
        if (theta.size() < 2) return;  // need at least magn + noise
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
