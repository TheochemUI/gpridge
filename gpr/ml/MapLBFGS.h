// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

#ifndef GPR_ML_MAP_LBFGS_H_
#define GPR_ML_MAP_LBFGS_H_

#include <Eigen/Dense>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"

namespace funcmin {

/**
 * @brief Limited-memory BFGS optimizer for the MAP hyperparameter objective.
 *
 * Uses the same weakly-informative MAP objective regularisation as SCG and the
 * shared gpr::optim L-BFGS kernel. The scalar initial inverse Hessian is the
 * Barzilai-Borwein BB2 scale (doi:10.1093/imanum/8.1.141), retained by the
 * optimizer object across consecutive MAP fits.
 */
class MapLBFGS {
public:
    MapLBFGS();
    bool failedOptim;
    virtual ~MapLBFGS();

    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder, double);

    inline void setAlgorithmSettings(
        const gpr::ScgOptimizationSettings& _settings);

private:
    gpr::ScgOptimizationSettings settings;
    double inverse_scale_seed_ = 1.0;
};

}  // namespace funcmin

#include "MapLBFGS.inl"

#endif  // GPR_ML_MAP_LBFGS_H_
