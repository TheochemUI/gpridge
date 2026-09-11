// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem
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
};

}  // namespace gpr

#endif  // GPR_ML_GP_OPTIMIZER_STATE_H_
