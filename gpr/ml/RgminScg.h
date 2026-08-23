// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_SCG_H_
#define GPR_ML_RGMIN_SCG_H_

#ifdef USE_RGMIN

#if defined(__has_include)
#if !__has_include(<xts.h>)
#error "USE_RGMIN requires dest rgmin include/xts.h"
#endif
#endif
#include <xts.h>
#ifndef rgmin_status_t
#define rgmin_status_t xts_status_t
#endif
#ifndef rgmin_eval_fn
#define rgmin_eval_fn xts_eval_fn
#define rgmin_grad_fn xts_grad_fn
#define rgmin_control_t xts_control_t
#define rgmin_report_t xts_report_t
#define RGMIN_SUCCESS XTS_SUCCESS
#define RGMIN_INVALID_PARAMETER XTS_INVALID_PARAMETER
#endif

#include <Eigen/Dense>
#include <cstddef>
#include <limits>
#include <vector>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"

namespace funcmin {

/// SCG waist through rgmin. Same MAP penalty as SCG.inl; the loop lives
/// in Rust. In-tree SCG remains the default optimizer.
class RgminScg {
public:
    bool failedOptim = false;
    bool exhaustedIterationBudget = false;

    void setAlgorithmSettings(const gpr::ScgOptimizationSettings& s)
    {
        settings = s;
    }

    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double,
                  const Eigen::VectorXd& lengthscale_rho0 = Eigen::VectorXd());

private:
    gpr::ScgOptimizationSettings settings;
};

}  // namespace funcmin

#include "RgminScg.inl"

#endif /* USE_RGMIN */
#endif /* GPR_ML_RGMIN_SCG_H_ */
