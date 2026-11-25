// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file GPMinimizer.h
 * @brief GP-accelerated geometry minimization.
 *
 * Uses a Gaussian process surrogate to accelerate minimization by reducing
 * the number of expensive oracle (energy/force) evaluations. The surrogate
 * is trained on accumulated observations and used for inner L-BFGS steps.
 * The oracle is called when the step leaves the trust region and when the
 * surrogate gradient proposes a stop: convergence is decided by the oracle
 * gradient at the reported point, never by the surrogate.
 *
 * From ChemGP minimize.rs.
 *
 * @see GaussianProcessRegression, NEBPath, AtomicDimer
 */

#ifndef GPR_OPTIMIZATION_GPMINIMIZER_H_
#define GPR_OPTIMIZATION_GPMINIMIZER_H_

#include <Eigen/Dense>
#include <functional>
#include <limits>
#include <vector>

#include "../../backend/Macros.h"
#include "../../structures/Structures.h"
#include "gpr/optimization/SecantHessian.h"
#include "gpr/policy/TrainingPolicy.h"

namespace gpr {
namespace optim {

/**
 * @brief Configuration for GP-guided minimization.
 */
struct MinimizationConfig {
    /// Default maximum inner surrogate L-BFGS steps per outer cycle.
    static constexpr int kDefaultMaxInnerSteps = 200;

    double trust_radius = 0.1;
    double conv_tol = 5e-3;  // oracle gradient norm at the reported point
    int max_iter =
        500;  // max outer cycles (up to max_inner_steps inner steps each)
    int max_inner_steps =
        kDefaultMaxInnerSteps;  // max inner surrogate L-BFGS steps per cycle
    int max_oracle_calls = 0;   // 0 = unlimited; never exceeded
    int gp_train_iter = 300;
    int n_initial_perturb = 4;
    double perturb_scale = 0.1;
    double max_move = 0.1;        // max displacement per step
    int max_training_points = 0;  // 0 = keep all
    int fps_history = 0;          // 0 = no FPS pruning
    double jitter_sigma2 = 1e-6;
    bool use_hssvd_solver = true;
    bool verbose = true;
    unsigned int seed = 42;
    /// True-force secant curvature features. Every member is off by default.
    SecantHessianConfig secant;
};

/**
 * @brief Result of GP-guided minimization.
 *
 * x_final, e_final and g_final are exact oracle values from an evaluation at
 * x_final (never surrogate predictions or merged/averaged session rows). When
 * converged, they are an oracle evaluation whose gradient norm is below
 * conv_tol; otherwise they are the lowest-energy finite oracle evaluation of
 * the run.
 */
struct MinimizationResult {
    Eigen::VectorXd x_final;
    double e_final = 0.0;
    Eigen::VectorXd g_final;
    bool converged = false;
    int oracle_calls = 0;
    int total_iterations =
        0;  // inner surrogate steps taken across outer cycles
    int secant_pairs = 0;
    int secant_update_failures = 0;
    int finite_difference_hvp_calls = 0;
    int secant_curvature_seed_steps = 0;
    double last_secant_relative_error =
        std::numeric_limits<double>::quiet_NaN();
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
 *
 * The four-argument overload is the original symbol. A defaulted fifth
 * parameter would change that mangled name, so the policy is a separate
 * overload and is not defaulted.
 */
MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config = {});

/**
 * @brief GP-accelerated geometry minimization with a training policy.
 *
 * @param policy Training policy. Null keeps the engine's decisions.
 */
MinimizationResult gp_minimize(OracleFn oracle, const Eigen::VectorXd& x_init,
                               const AtomsConfiguration& atoms_config,
                               const MinimizationConfig& config,
                               const policy::TrainingPolicy* policy);

}  // namespace optim
}  // namespace gpr

#endif  // GPR_OPTIMIZATION_GPMINIMIZER_H_
