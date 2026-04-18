// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "GPNEB.h"
#include "IDPP.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace gpr {
namespace neb {

GPNEBResult gpNEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  const GPNEBConfig& config)
{
    GPNEBResult result;

    // Initialize path
    auto path_ptr = std::make_unique<NEBPath>(initial, final_state, n_images,
                                              config.spring_constant);
    NEBPath& path = *path_ptr;
    if (config.use_idpp && config.n_atoms > 0) {
        path.initializeIDPP(config.n_atoms, false);
    }

    result.oracle_calls = 0;
    std::mt19937 rng(config.seed);
    bool ci_active = false;

    // Evaluate endpoints (always needed)
    {
        auto [e0, g0] = oracle(initial);
        path.image(0).energy = e0;
        path.image(0).gradient = g0;
        path.image(0).evaluated = true;
        result.oracle_calls++;

        auto [ef, gf] = oracle(final_state);
        path.image(path.numImages() - 1).energy = ef;
        path.image(path.numImages() - 1).gradient = gf;
        path.image(path.numImages() - 1).evaluated = true;
        result.oracle_calls++;
    }

    // Initial evaluation of all intermediate images
    for (int i = 1; i < path.numImages() - 1; ++i) {
        auto [e, g] = oracle(path.image(i).positions);
        path.image(i).energy = e;
        path.image(i).gradient = g;
        path.image(i).evaluated = true;
        result.oracle_calls++;
    }

    // Compute initial NEB forces
    path.computeNEBForces();

    // Main outer loop
    for (int outer = 0; outer < config.max_outer_iter; ++outer) {
        // Check convergence
        double max_force = 0.0;
        for (int i = 1; i < path.numImages() - 1; ++i) {
            double f = path.nebForce(i).norm();
            max_force = std::max(max_force, f);
        }
        result.max_force_history.push_back(max_force);

        if (config.verbose && outer % 5 == 0) {
            // Log progress (would use log_man in production)
        }

        if (max_force < config.conv_tol) {
            result.converged = true;
            break;
        }

        // Climbing image activation
        if (config.climbing_image && !ci_active &&
            max_force < config.ci_activation_tol) {
            path.enableClimbingImage();
            ci_active = true;
        }

        // Step on the surface (steepest descent along NEB forces)
        for (int i = 1; i < path.numImages() - 1; ++i) {
            Eigen::VectorXd step = config.inner_step_size * path.nebForce(i);
            double step_norm = step.norm();
            if (step_norm > 0.1) {  // max_move clip
                step *= 0.1 / step_norm;
            }
            path.image(i).positions += step;
        }

        // Re-evaluate based on mode
        switch (config.mode) {
            case NEBMode::Standard:
            case NEBMode::AIE: {
                // Evaluate all intermediate images
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    auto [e, g] = oracle(path.image(i).positions);
                    path.image(i).energy = e;
                    path.image(i).gradient = g;
                    result.oracle_calls++;
                }
                break;
            }

            case NEBMode::OIE: {
                // Select image(s) to evaluate via acquisition strategy.
                int n_int = path.numIntermediate();
                std::vector<Eigen::VectorXd> forces(n_int);
                // Pull posterior variance from the caller's estimator when
                // supplied (wired to GaussianProcessRegression::calculateVarianceDispatched
                // by gprd/GPR consumers). Fall back to 1.0 to preserve
                // the legacy MaxForce-equivalent behaviour for acquisition
                // strategies that don't otherwise know about the GP.
                std::vector<double> variances(n_int, 1.0);
                const bool have_variance_estimator =
                    static_cast<bool>(config.variance_estimator);
                std::vector<Eigen::VectorXd> tangents(n_int);
                std::vector<bool> evaluated(n_int, false);

                for (int i = 0; i < n_int; ++i) {
                    forces[i] = path.nebForce(i + 1);
                    // Tangent at image i+1
                    Eigen::VectorXd tau = path.image(i + 2).positions -
                                          path.image(i).positions;
                    double tn = tau.norm();
                    if (tn > 1e-10) tau /= tn;
                    tangents[i] = tau;

                    if (have_variance_estimator) {
                        const double v =
                            config.variance_estimator(path.image(i + 1).positions);
                        variances[i] = std::isfinite(v) && v >= 0.0 ? v : 0.0;
                    }
                }

                // Select images to evaluate
                std::vector<int> to_eval;
                for (int ev = 0; ev < config.evals_per_iter; ++ev) {
                    int sel = selectNextImage(forces, variances, tangents,
                                             evaluated, config.acquisition,
                                             config.ucb_kappa, &rng);
                    if (sel >= 0) {
                        if (config.use_triplet) {
                            auto triplet = expandToTriplet(sel + 1,
                                                          path.numImages());
                            for (int idx : triplet) {
                                if (idx > 0 && idx < path.numImages() - 1) {
                                    to_eval.push_back(idx);
                                    evaluated[idx - 1] = true;
                                }
                            }
                        } else {
                            to_eval.push_back(sel + 1);
                            evaluated[sel] = true;
                        }
                    }
                }

                // Evaluate selected images
                for (int idx : to_eval) {
                    auto [e, g] = oracle(path.image(idx).positions);
                    path.image(idx).energy = e;
                    path.image(idx).gradient = g;
                    result.oracle_calls++;
                }
                break;
            }
        }

        // Recompute NEB forces with updated energies/gradients
        path.computeNEBForces();
        result.outer_iterations = outer + 1;
    }

    // Find barrier
    result.max_energy_image = path.highestEnergyImageIndex();
    result.barrier_energy = path.image(result.max_energy_image).energy -
                            std::min(path.image(0).energy,
                                     path.image(path.numImages() - 1).energy);
    result.path = std::move(path_ptr);

    return result;
}

}  // namespace neb
}  // namespace gpr
