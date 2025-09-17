#pragma once

#include "data_types/Coord.h"
namespace gpr {
namespace optim {

/**
 * @brief Structure to hold the history for the CG algorithm.
 * @note Unlike LBFGS, this state MUST be updated on each iteration.
 * It stores the force and search direction from the previous step.
 */
struct CGInfo {
    // We use Eigen::VectorXd here directly to avoid repeated conversions
    // from the Coord object inside the execute method.
    Eigen::VectorXd forceOld;
    Eigen::VectorXd directionOld;
    bool initialized = false;  // Flag to handle the very first step.
};

/**
 * @brief Conjugate Gradient (CG) algorithm implemented as a stateless utility.
 * @note This class calculates the next search direction based on the current
 * gradient and the history from the previous step. The optimization
 * loop (line search, convergence check) is managed by the caller.
 */
class CG {
public:
    CG();
    ~CG();

    /**
     * @brief Executes the CG algorithm to find the next search direction.
     * @param F The current force (will be converted to negative gradient).
     * @param info Structure with the information from the previous iteration.
     * This will be updated for the next iteration.
     * @param search_direction The calculated search direction (output).
     */
    void execute(const Coord& F, CGInfo& info,
                 Eigen::VectorXd& search_direction);
};

}  // namespace optim
}  // namespace gpr
