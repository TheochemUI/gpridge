// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * LBFGS.h
 *
 *  Created on: 31 Mar 2021
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_LBFGS_H
#define GPR_LBFGS_H

#include <Eigen/Core>

#include <deque>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"

namespace gpr {
namespace optim {

/**
 * @brief Nocedal two-loop recursion (the LBFGS kernel).
 *
 * Computes z = H^{-1} (-force) where H is the inverse-Hessian
 * approximation reconstructed from m curvature pairs (s_k, y_k) and
 * their reciprocal dot products rho_k = 1 / (y_k . s_k). The caller
 * applies the step as x <- x - z (force-convention: z points
 * downhill when force is the negative gradient).
 *
 * H0 is the initial-iter inverse-Hessian diagonal scaling. The
 * recommended choice is gamma = s_{m-1}.y_{m-1} / y_{m-1}.y_{m-1}
 * (Nocedal & Wright eq. 7.20). On empty history (m == 0) the caller
 * must pass a sentinel scaling (typical: 0.01) since no curvature is
 * available; the function uses H0 directly.
 *
 * No internal mutation of the history; the caller owns appending,
 * trimming, and resetting. Both gpr::optim::LBFGS::execute (dimer
 * translation + rotation) and gpr::neb::detail::GlobalLBFGSOptimizer
 * call into this kernel so the recursion is defined once.
 */
[[nodiscard]] Eigen::VectorXd twoLoopRecursion(
    const std::deque<Eigen::VectorXd>& s_hist,
    const std::deque<Eigen::VectorXd>& y_hist,
    const std::deque<double>& rho_hist,
    const Eigen::VectorXd& force, double H0);

/**
 * @brief Limited-memory BFGS algorithm.
 */
class LBFGS {
public:
    LBFGS();
    ~LBFGS();

    /**
     * @brief Executes LBFGS algorithm to find rotational direction.
     * @param F Force.
     * @param info Structure with the information from the previous external
     *             iterations.
     * @param z Final result on search direction.
     */
    void execute(const FieldMatrixd& F, const LBFGSInfo& info,
                 Eigen::VectorXd& z);

private:
    double default_scaling;
};

} /* namespace optim */
} /* namespace gpr */

#endif /* GPR_LBFGS_H */
