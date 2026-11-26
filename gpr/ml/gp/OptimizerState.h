// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_GP_OPTIMIZER_STATE_H_
#define GPR_ML_GP_OPTIMIZER_STATE_H_

#include "../GaussianProcessRegression.h"
#include "../ParamOpt.h"

namespace gpr {

/// Private optimizer storage. Prediction clients depend on the model API
/// without instantiating solver variants or their objective templates.
struct GaussianProcessRegression::OptimizerState {
    funcmin::ParamOptimizer optimizer;
#ifdef USE_RGMIN
    /// The L-BFGS fit that takes over from a stalled SCG; kept across
    /// fits so its session memory warm-starts the next.
    funcmin::RgminOpt scg_alternative;
#endif
    bool require_scg_fallback_improvement = false;
    bool last_input_marginal_likelihood_nonfinite = false;
    std::size_t nonfinite_marginal_likelihood_rejections = 0;
    bool last_fallback_rejected = false;
    /// Test hooks for the mean Hessian. They live with the optimizer
    /// state so the model object keeps the layout it had before these
    /// hooks existed.
    struct MeanHessianTesting {
        std::shared_ptr<const KernelOperator> map_kernel;
        bool map_kernel_overrides_hssvd = false;
        bool active_posterior_actions = false;
        GaussianProcessRegression::MeanHessianPreparation background;
        bool background_exact = false;
        GaussianProcessRegression::MeanHessianPreparation residual;
        bool residual_exact = false;
        mutable bool hssvd_block_apply_fails = false;
        mutable std::size_t dispatched_map_hessian_actions = 0;
    };
    MeanHessianTesting mean_hessian;
    struct ConditionedHessianEntry {
        Eigen::VectorXd point;
        Eigen::MatrixXd hessian;
    };
    std::vector<ConditionedHessianEntry> conditioned_hessians;
};

}  // namespace gpr

#endif  // GPR_ML_GP_OPTIMIZER_STATE_H_
