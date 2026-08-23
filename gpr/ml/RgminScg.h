// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_RGMIN_SCG_H_
#define GPR_ML_RGMIN_SCG_H_

#ifdef USE_RGMIN

#include <Eigen/Dense>
#include <cstddef>
#include <limits>
#include <vector>

#include "../../structures/Structures.h"
#include "MapObjective.h"
#include "MapPriorBarrier.h"

extern "C" {
struct DLManagedTensorVersioned;
typedef enum {
    RGMIN_SUCCESS = 0,
    RGMIN_INVALID_PARAMETER = 1,
    RGMIN_INTERNAL_ERROR = 2,
    RGMIN_UNSUPPORTED_DEVICE = 3
} rgmin_status_t;
typedef rgmin_status_t (*rgmin_eval_fn)(void*,
                                        const struct DLManagedTensorVersioned*,
                                        double*);
typedef rgmin_status_t (*rgmin_grad_fn)(void*,
                                        const struct DLManagedTensorVersioned*,
                                        struct DLManagedTensorVersioned*);
typedef rgmin_status_t (*rgmin_curv_fn)(void*,
                                        const struct DLManagedTensorVersioned*,
                                        const struct DLManagedTensorVersioned*,
                                        double*);
typedef struct rgmin_control_t {
    size_t maxiter;
    double gtol;
    double istep;
    size_t memory;
    double maxmove;
} rgmin_control_t;
typedef struct rgmin_scg_params_t {
    double sigma0;
    double lambda;
    double lambda_limit;
    double tol_sol;
    double tol_func;
} rgmin_scg_params_t;
typedef struct rgmin_report_t {
    double value;
    size_t steps;
    double grad_norm;
} rgmin_report_t;
struct DLManagedTensorVersioned* rgmin_tensor_borrow_cpu_f64(double*, size_t);
void rgmin_tensor_free(struct DLManagedTensorVersioned*);
rgmin_status_t rgmin_minimize_scg(rgmin_eval_fn, rgmin_grad_fn, rgmin_curv_fn,
                                  void*, struct DLManagedTensorVersioned*,
                                  const rgmin_control_t*,
                                  const rgmin_scg_params_t*, rgmin_report_t*);
}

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
