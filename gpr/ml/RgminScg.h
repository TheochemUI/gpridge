// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_SCG_H_
#define GPR_ML_RGMIN_SCG_H_

#if defined(__has_include)
#if !__has_include(<rgmin.h>)
#error "gpridge requires rgmin include/rgmin.h"
#endif
#endif
#include <rgmin.h>

#include <Eigen/Dense>
#include <cstddef>
#include <limits>
#include <vector>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"
#include "RgminAbi.h"

namespace funcmin {

/// SCG waist through rgmin. The loop lives in Rust. SCG mode selects
/// this optimizer.
class RgminScg {
public:
    bool failedOptim = false;
    bool exhaustedIterationBudget = false;
    int completedIterations = 0;
    /// As SCG::hessianVectorFallback: nlml_hessian_vector continued with
    /// rgmin's finite-difference curvature probe.
    bool hessianVectorFallback = false;

    void setAlgorithmSettings(const gpr::ScgOptimizationSettings& s)
    {
        settings = s;
    }

    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd(),
                  const MapObjectiveConfig* objective_config = nullptr);

private:
    gpr::ScgOptimizationSettings settings;
};

}  // namespace funcmin

#include "RgminScg.inl"

#endif /* GPR_ML_RGMIN_SCG_H_ */
