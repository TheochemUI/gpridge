#pragma once

#include <Eigen/Dense>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "Highs.h"

namespace funcmin {

/**
 * @brief Wrapper for the HiGHS Interior-Point Method (IPM) for nonlinear
 * optimization.
 *
 * This class provides an interface to the robust HiGHS solver, which natively
 * handles the bounds constraints required for stable hyperparameter
 * optimization.
 */
class HiGHS_IPM {
public:
    HiGHS_IPM();
    bool failedOptim;
    virtual ~HiGHS_IPM() { }

    /**
     * @brief Optimization function using the HiGHS solver.
     */
    template <typename ClassName, typename FuncName>
    void optimize(const gpr::EigenMatrix& x, const Eigen::VectorXd& x_ind,
                  const Eigen::VectorXd& y, Eigen::VectorXd& w,
                  FuncName func_to_min, ClassName& holder);

    /**
     * @brief Set parameters of the optimization algorithm.
     */
    inline void setAlgorithmSettings(
        const gpr::OptimizationAlgorithmSettings& _settings);

private:
    gpr::OptimizationAlgorithmSettings settings;
};

}  // namespace funcmin

#include "HiGHS_IPM.inl"
