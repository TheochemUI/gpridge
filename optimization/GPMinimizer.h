// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file GPMinimizer.h
 * @brief GP-accelerated geometry minimization.
 *
 * Uses a Gaussian process surrogate to accelerate minimization by reducing
 * the number of expensive oracle (energy/force) evaluations. The surrogate
 * is trained on accumulated observations and used for inner L-BFGS steps.
 * The oracle is called only when the GP variance exceeds a threshold or
 * the step leaves the trust region.
 *
 * From ChemGP minimize.rs.
 *
 * @see GaussianProcessRegression, NEBPath, AtomicDimer
 */

#ifndef GPR_OPTIMIZATION_GPMINIMIZER_H_
#define GPR_OPTIMIZATION_GPMINIMIZER_H_

#include <Eigen/Dense>
#include <functional>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"

namespace gpr {
namespace optim {

/**
 * @brief Configuration for GP-guided minimization.
 */
struct MinimizationConfig {
    double trust_radius = 0.1;
    double conv_tol = 5e-3;         // max force convergence
    int max_iter = 500;
    int max_oracle_calls = 0;       // 0 = unlimited
    int gp_train_iter = 300;
    int n_initial_perturb = 4;
    double perturb_scale = 0.1;
    double max_move = 0.1;          // max displacement per step
    int max_training_points = 0;    // 0 = keep all
    int fps_history = 0;            // 0 = no FPS pruning
    double jitter_sigma2 = 1e-6;
    bool verbose = true;
    unsigned int seed = 42;
};

/**
 * @brief Result of GP-guided minimization.
 */
struct MinimizationResult {
    Eigen::VectorXd x_final;
    double e_final = 0.0;
    Eigen::VectorXd g_final;
    bool converged = false;
    int oracle_calls = 0;
    int total_iterations = 0;
    std::vector<double> energy_trajectory;
};

/**
 * @brief Oracle function: positions -> (energy, gradient).
 */
using OracleFn = std::function<std::pair<double, Eigen::VectorXd>(
    const Eigen::VectorXd& positions)>;

/**
 * @brief GP-accelerated geometry minimization.
 *
 * @param oracle Energy/gradient evaluation function
 * @param x_init Initial positions (flat 3*N_atoms vector)
 * @param atoms_config Atomic configuration for GP kernel
 * @param config Minimization parameters
 * @return MinimizationResult
 */
MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                                const AtomsConfiguration& atoms_config,
                                const MinimizationConfig& config = {});

}  // namespace optim
}  // namespace gpr

#endif  // GPR_OPTIMIZATION_GPMINIMIZER_H_
