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
};

}  // namespace gpr

#endif  // GPR_ML_GP_OPTIMIZER_STATE_H_
