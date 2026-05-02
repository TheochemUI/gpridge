// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * @file GPNEB.h
 * @brief GP-accelerated NEB: AIE and OIE variants.
 *
 * Orchestrates the surrogate loop for NEB path optimization:
 * 1. Evaluate images with oracle (all for AIE, selected for OIE)
 * 2. Train GP on accumulated observations
 * 3. Relax images on GP surface
 * 4. Repeat until convergence
 *
 * From ChemGP neb.rs (standard + AIE) and neb_oie.rs (OIE).
 *
 * @see NEBPath, AcquisitionStrategy, GaussianProcessRegression
 */

#ifndef GPR_NEB_GPNEB_H_
#define GPR_NEB_GPNEB_H_

#include <Eigen/Dense>
#include <functional>
#include <memory>
#include <vector>

#include "AcquisitionStrategy.h"
#include "NEBPath.h"

namespace gpr {
namespace neb {

/**
 * @brief NEB evaluation mode.
 */
enum class NEBMode {
    Standard,  // All images evaluated every iteration (no GP)
    AIE,       // All Images Evaluated with GP inner relaxation
    OIE,       // One Image Evaluated per iteration (GP-accelerated)
};

/**
 * @brief Posterior variance estimator: positions -> scalar predictive
 *        variance of the energy (or any monotonic proxy for "how uncertain
 *        is my current surrogate at these positions"). Consumed by
 *        OIE acquisition strategies (MaxVariance, UCB, ThompsonSampling).
 *
 * Default binding: returns 1.0 (constant) which degrades MaxVariance/UCB/
 * ThompsonSampling to MaxForce + random noise -- the legacy behaviour.
 *
 * Production bindings wrap GaussianProcessRegression::calculateVarianceDispatched
 * so the Laplace mixture variance drives OIE image selection (more force
 * calls on genuinely uncertain images, fewer where the GP is already
 * confident).
 */
using VarianceEstimator =
    std::function<double(const Eigen::VectorXd& positions)>;

/**
 * @brief Configuration for GP-NEB.
 */
struct GPNEBConfig {
    NEBMode mode = NEBMode::AIE;
    double conv_tol = 0.01;           // max force convergence
    int max_outer_iter = 50;
    int max_inner_iter = 100;         // GP inner relaxation iterations
    double inner_step_size = 0.01;    // steepest descent step on GP surface
    double spring_constant = 0.1;
    bool climbing_image = true;
    double ci_activation_tol = 0.5;   // activate CI when max_f < this
    int n_atoms = 0;                  // for IDPP
    bool use_idpp = true;
    AcquisitionType acquisition = AcquisitionType::ThompsonSampling;
    double ucb_kappa = 1.0;
    int evals_per_iter = 1;           // OIE: images per outer iteration
    bool use_triplet = false;         // evaluate i-1, i, i+1
    unsigned int seed = 42;
    bool verbose = true;

    /// Optional variance estimator for OIE. If unset, variances default to
    /// 1.0 (legacy placeholder). When wired to a GP with uncertainty_mode
    /// set to LAPLACE, the OIE loop picks images by proper predictive
    /// variance instead of a constant -- which is what makes MaxVariance,
    /// UCB, and ThompsonSampling actually do their jobs.
    VarianceEstimator variance_estimator;
};

/**
 * @brief Result of GP-NEB optimization.
 */
struct GPNEBResult {
    std::unique_ptr<NEBPath> path;
    bool converged = false;
    int oracle_calls = 0;
    int outer_iterations = 0;
    int max_energy_image = 0;
    double barrier_energy = 0.0;
    std::vector<double> max_force_history;
};

/**
 * @brief Oracle function: positions -> (energy, gradient).
 */
using NEBOracle = std::function<std::pair<double, Eigen::VectorXd>(
    const Eigen::VectorXd& positions)>;

/**
 * @brief Run GP-accelerated NEB.
 *
 * @param oracle Energy/gradient evaluation function
 * @param initial Initial state positions (flat)
 * @param final_state Final state positions (flat)
 * @param n_images Number of intermediate images
 * @param config NEB configuration
 * @return GPNEBResult
 */
GPNEBResult gpNEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  const GPNEBConfig& config = {});

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_GPNEB_H_
