// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_LBFGS_H_
#define GPR_ML_RGMIN_LBFGS_H_

#ifdef USE_RGMIN

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "USE_RGMIN requires dest rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <Eigen/Dense>
#include <cstddef>
#include <limits>
#include <vector>

#include "RgminAbi.h"

namespace funcmin {

/// L-BFGS waist through dest rgmin. The loop lives in Rust.
class RgminLbfgs {
public:
    bool failedOptim = false;
    std::size_t maxiter = 200;
    double gtol = 1e-6;
    std::size_t memory = 20;
    double maxmove = 0.0;
    std::size_t lastSteps = 0;
    double lastValue = 0.0;
    double lastGradNorm = 0.0;

    template <typename EvalGrad>
    void minimize(Eigen::VectorXd& x, EvalGrad eval_grad);
};

}  // namespace funcmin

#include "RgminLbfgs.inl"

#endif /* USE_RGMIN */
#endif /* GPR_ML_RGMIN_LBFGS_H_ */
