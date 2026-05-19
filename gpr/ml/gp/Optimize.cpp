// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Hyperparameter optimisation entrypoints (SCG warm-start, monitor /
// adapt history, full-data refit, ARD-disabled factorized path) plus
// the configuration update hook. All methods stay on
// GaussianProcessRegression; their definitions move into this TU so the
// monolithic .cpp can keep shrinking.

#include "../GaussianProcessRegression.h"

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../FactorizedLikelihood.h"
#include "../NoiseGridSearch.h"
#include "LaplacePosteriorTypes.h"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <unordered_set>
#include <utility>

namespace gpr {

void GaussianProcessRegression::optimize(const Observation& observation)
{
    has_been_optimized_ = true;

    if (hyperparameter_optimization_mode_ ==
        HyperparameterOptimizationMode::INLA) {
        optimizeLaplaceINLA(observation);
        return;
    }

    const int max_retries = 3;  // To prevent potential infinite loops
    int retry_count = 0;
    const Eigen::VectorXd fallback_parameters =
        sexpat_cov_func->combineParameters();

    // Bounded INLA-style trust update via SCG cap. Once we have a
    // previous accepted optimisation (post-warmup), cap SCG's NLML
    // budget to warm_start_max_iter_ (default 3) so each subsequent
    // outer dimer iter does at most 2-3 NLML evaluations instead of
    // the full ~10. The previous theta_* is the warm-start seed; SCG
    // refines it with a small budget. If SCG returns failedOptimizer
    // the cap is dropped once and we retry with the original budget
    // (warm_start_recently_failed_ stays high for the next call so we
    // don't oscillate). Vault note
    // Cheap_Mean_Bounded_INLA_Adaptive_Quadrature_2026_05.org.
    const int saved_max_iter = scg_opt_settings.common.max_iter;
    bool warm_start_capped = false;
    if (prev_optimization_succeeded_ && !warm_start_recently_failed_ &&
        warm_start_max_iter_ > 0 &&
        warm_start_max_iter_ < saved_max_iter) {
        scg_opt_settings.common.max_iter = warm_start_max_iter_;
        warm_start_capped = true;
        if (report_level >= 1) {
            log_man << "Warm-start trust update active: SCG capped at "
                    << warm_start_max_iter_ << " iters.\n";
        }
    }

    while (retry_count <= max_retries) {
        // 1. Select a subset of data for efficient optimization based on the
        // current history size.
        Observation optimization_observation =
            selectOptimizationSubset(observation);

        // 2. Run the numerical optimization on the subset.
        // Pre-cache inverse distances: positions are fixed during optimization,
        // only lengthscales change.  This avoids redundant coordinate
        // extractions and norm computations on every iteration.
        sexpat_cov_func->cacheDistances(optimization_observation.R,
                                        optimization_observation.R);
        Eigen::VectorXd optimized_parameters =
            performHyperparameterOptimization(optimization_observation);
        sexpat_cov_func->clearDistanceCache();

        // Warm-start retry: if the cap was active and SCG failed,
        // drop the cap once and rerun with the full max_iter budget
        // before falling through to the FPS-history retry below.
        if (failedOptimizer && warm_start_capped) {
            warm_start_capped = false;
            warm_start_recently_failed_ = true;
            scg_opt_settings.common.max_iter = saved_max_iter;
            failedOptimizer = false;
            if (report_level >= 1) {
                log_man << "Warm-start trust step failed; retrying SCG with "
                           "full max_iter = "
                        << saved_max_iter << ".\n";
            }
            continue;  // do not increment retry_count
        }

        // If the numerical optimization itself fails, retrying with more data
        // is unlikely to help. We break the loop and proceed with the failed
        // state.
        if (failedOptimizer) {
            if (report_level >= 1) {
                log_man << "Numerical optimization failed. Aborting "
                           "optimization attempts.\n";
            }
            setParameters(fallback_parameters);
            break;
        }

        // 3. Set the new parameters so they can be monitored.
        setParameters(optimized_parameters);

        // 4. Monitor for instability. If it returns true, we need to retry.
        if (use_hod) {
            bool should_retry =
                monitorAndAdaptHyperparameters(optimized_parameters);

            if (should_retry) {
                retry_count++;
                if (report_level >= 1) {
                    log_man << "Instability detected. Re-running optimization "
                               "with an increased dataset. Attempt "
                            << retry_count << "/" << max_retries << ".\n";
                }
            } else {
                // Stability is acceptable, optimization is complete.
                if (report_level >= 1) {
                    log_man << "Hyperparameters appear stable. Finalizing "
                               "optimization.\n";
                }
                break;  // Exit the while loop
            }
        } else {
            // no oscillation check, just exit
            break;  // Exit the while loop
        }
    }

    if (retry_count > max_retries) {
        if (report_level >= 1) {
            log_man << "Warning: Reached max retries for optimization due to "
                       "persistent instability.\n";
        }
    }

    // 5. Update the model's internal state using the full dataset and the last
    // successful set of hyperparameters.
    updateModelWithFullData(observation);

    if (!is_decomposed_succesfully) {
        if (report_level >= 1) {
            log_man << "Reverting to the last feasible hyperparameters after "
                       "full-dataset factorization failed.\n";
        }
        setParameters(fallback_parameters);
        updateModelWithFullData(observation);
    }

    // RFF layered predict: rebuild the random-feature model on the
    // freshly-fit kernel hyperparameters. Per-fit cost O(N D D_rff +
    // D_rff^3); per-call mean predict cost then drops from O(N (D+1))
    // to O(D_rff D), constant in N. Skipped when D_rff <= 0
    // (default; bit-identical to main). The LaplacePosteriorStamp
    // policy invalidates the slice/PSIS cache on the same boundary
    // so RFF stays in sync with the variance arm. Vault note
    // RFF_LayeredPredict_2026_05.org.
    if (rff_features_requested_ > 0 && is_decomposed_succesfully &&
        observation.E.size() > 0) {
        // Overdetermined-BLR guard: the RFF design matrix has
        // n_obs * (1 + D) rows and D_rff columns. The Bayesian linear
        // regression needs the system to be at least 2x overdetermined
        // for the BLR posterior mean to be well-conditioned (otherwise
        // the predict mean is dominated by the prior and produces NaN
        // gradients downstream of the dimer). Skip the build until
        // the observation count crosses that threshold; the dispatch
        // then falls back to the cheap-mean MAP predict for the
        // early outer iters (when N is small enough that MAP is
        // already cheap anyway).
        const Eigen::Index n_obs = observation.R.rows();
        const Eigen::Index D = observation.R.cols();
        const Eigen::Index n_design = n_obs * (1 + D);
        if (n_design < 2 * static_cast<Eigen::Index>(rff_features_requested_)) {
            if (report_level >= 1) {
                log_man << "RFF layered predict: skipping build (n_design="
                        << n_design << " < 2 * D_rff="
                        << 2 * rff_features_requested_
                        << "); MAP cross-cov path retained for this iter.\n";
            }
            rff_features_ = 0;
        } else {
            try {
                buildRFFModel(observation, rff_features_requested_);
                if (report_level >= 1) {
                    log_man << "RFF layered predict: built D_rff="
                            << rff_features_requested_
                            << " features on " << n_obs
                            << " observations (n_design=" << n_design
                            << ", backend="
                            << rff_model_.normalEquationBackendName()
                            << ").\n";
                }
            } catch (const std::exception& ex) {
                // RFF build failure is non-fatal: the dispatch falls
                // back to MAP cross-cov + matvec. Log and continue.
                rff_features_ = 0;
                if (report_level >= 1) {
                    log_man << "RFF build failed: " << ex.what()
                            << "; falling back to exact GP predict.\n";
                }
            }
        }
    }

    // Restore the SCG max_iter override (if any) and update the
    // warm-start eligibility flags for the next call.
    scg_opt_settings.common.max_iter = saved_max_iter;
    if (!failedOptimizer && is_decomposed_succesfully) {
        prev_optimization_succeeded_ = true;
        // One successful re-run with the full budget clears the recent-
        // failure flag so the next call gets the warm-start cap again.
        warm_start_recently_failed_ = false;
    } else {
        prev_optimization_succeeded_ = false;
    }
}

/**
 * @brief Selects a subset of observations for hyperparameter optimization using
 * Farthest Point Sampling (FPS), after filtering out high-force configurations.
 *
 * This function first filters the full dataset to exclude any points where the
 * maximum force component exceeds a defined threshold. It then uses a combined
 * strategy on the remaining valid points:
 * 1. Selects the most recent valid points.
 * 2. Selects the rest using Farthest Point Sampling (FPS) for diversity.
 *
 * @param full_observation The complete set of observations.
 * @return An Observation object containing the selected subset.
 */
Observation GaussianProcessRegression::selectOptimizationSubset(
    const Observation& full_observation) const
{
    Observation optimization_observation;
    const int num_optimization_points = fps_options.history;
    const int num_latest_points = fps_options.latest_points;
    const int num_total_points = full_observation.R.rows();
    const bool energy_is_row_vector =
        full_observation.E.rows() == 1 &&
        full_observation.E.cols() == num_total_points;
    auto resize_subset = [&](const int num_rows) {
        optimization_observation.R.resize(num_rows, full_observation.R.cols());
        optimization_observation.R.setZero();
        if (energy_is_row_vector) {
            optimization_observation.E.resize(1, num_rows);
        } else {
            optimization_observation.E.resize(num_rows,
                                              full_observation.E.cols());
        }
        optimization_observation.E.setZero();
        optimization_observation.G.resize(num_rows, full_observation.G.cols());
        optimization_observation.G.setZero();
    };
    auto copy_subset_row = [&](const int dest_row_idx,
                               const int src_row_idx) {
        optimization_observation.R.row(dest_row_idx) =
            full_observation.R.row(src_row_idx);
        if (energy_is_row_vector) {
            optimization_observation.E(0, dest_row_idx) =
                full_observation.E(0, src_row_idx);
        } else {
            optimization_observation.E.row(dest_row_idx) =
                full_observation.E.row(src_row_idx);
        }
        optimization_observation.G.row(dest_row_idx) =
            full_observation.G.row(src_row_idx);
    };
    // TODO(rg): Make this a configurable parameter
    const double force_threshold = std::numeric_limits<double>::infinity();
    std::vector<int> valid_indices;
    valid_indices.reserve(num_total_points);

    for (int i = 0; i < num_total_points; ++i) {
        double max_force = 0.0;
        for (int j = 0; j < full_observation.G.cols(); ++j) {
            max_force = std::max(max_force, std::abs(full_observation.G(i, j)));
        }
        if (max_force < force_threshold) {
            valid_indices.push_back(i);
        }
    }

    const int num_valid_points = valid_indices.size();

    if (num_valid_points <= num_optimization_points) {
        // Take all valid points
        resize_subset(num_valid_points);

        for (int i = 0; i < num_valid_points; ++i) {
            int idx = valid_indices[i];
            copy_subset_row(i, idx);
        }
        return optimization_observation;
    }

    // --- Combined Latest + Farthest Point Sampling (FPS) on VALID points ---
    aux::Distance distance_calculator;
    std::vector<int> selected_indices;
    std::unordered_set<int> selected_indices_set;

    // 1. Start with the 'num_latest_points' most recent *valid* points.
    int actual_latest_points = std::min(num_latest_points, num_valid_points);
    int num_fps_points_to_select =
        std::max(0, num_optimization_points - actual_latest_points);

    for (int i = 0; i < actual_latest_points; ++i) {
        int current_idx = valid_indices[num_valid_points - 1 - i];
        selected_indices.push_back(current_idx);
        selected_indices_set.insert(current_idx);
    }

    if (num_fps_points_to_select > 0) {
        // --- FPS Implementation for the remaining points ---
        std::unordered_map<int, double> min_dists_map;
        const Eigen::Index n_cols = full_observation.R.cols();

        // Pre-allocate reusable buffers outside loops
        FieldMatrixd candidate_coord(1, n_cols);
        FieldMatrixd ref_coord(1, n_cols);
        FieldMatrixd dist_matrix;

        // Helper lambda to compute distance between two single-row coords
        auto compute_dist = [&](const FieldMatrixd& c1,
                                const FieldMatrixd& c2) -> double {
            switch (fps_options.metric) {
                case DistanceMetricType::MAX_1D_LOG:
                    distance_calculator.dist_max1Dlog(
                        c1, c2, this->atoms_config, dist_matrix);
                    break;
                case DistanceMetricType::EMD:
                    distance_calculator.dist_emd(c1, c2, this->atoms_config,
                                                 dist_matrix);
                    break;
                case DistanceMetricType::RMSD:
                    distance_calculator.dist_rmsd(c1, c2, this->atoms_config,
                                                  dist_matrix);
                    break;
                default:
                    throw("Invalid distance metric for FPS.");
            }
            return dist_matrix(0, 0);
        };

        // Initialize min_dists for all valid, unselected points
        for (int candidate_idx: valid_indices) {
            if (selected_indices_set.count(candidate_idx) == 0) {
                double current_min_dist = std::numeric_limits<double>::max();
                candidate_coord.row(0) = full_observation.R.row(candidate_idx);

                for (int latest_idx: selected_indices) {
                    ref_coord.row(0) = full_observation.R.row(latest_idx);
                    current_min_dist =
                        std::min(current_min_dist,
                                 compute_dist(candidate_coord, ref_coord));
                }
                min_dists_map[candidate_idx] = current_min_dist;
            }
        }

        // 2. Iteratively select the remaining FPS points.
        for (int i = 0; i < num_fps_points_to_select; ++i) {
            std::vector<std::pair<int, double>> candidate_distances;
            candidate_distances.reserve(min_dists_map.size());
            for (auto const& [idx, dist]: min_dists_map) {
                candidate_distances.emplace_back(idx, dist);
            }
            const int farthest_point_idx =
                chooseFarthestPointDeterministic(candidate_distances);

            if (farthest_point_idx != -1) {
                selected_indices.push_back(farthest_point_idx);
                selected_indices_set.insert(farthest_point_idx);
                min_dists_map.erase(farthest_point_idx);

                ref_coord.row(0) = full_observation.R.row(farthest_point_idx);

                for (auto& [candidate_idx, current_min_dist]: min_dists_map) {
                    candidate_coord.row(0) =
                        full_observation.R.row(candidate_idx);
                    current_min_dist =
                        std::min(current_min_dist,
                                 compute_dist(candidate_coord, ref_coord));
                }
            } else {
                break;
            }
        }
    }

    // 3. Build the final optimization_observation from the selected indices
    std::sort(selected_indices.begin(), selected_indices.end());
    int num_final = selected_indices.size();
    resize_subset(num_final);

    for (int i = 0; i < num_final; ++i) {
        int idx = selected_indices[i];
        copy_subset_row(i, idx);
    }

    return optimization_observation;
}

int GaussianProcessRegression::chooseFarthestPointDeterministic(
    const std::vector<std::pair<int, double>>& candidate_distances,
    double tolerance)
{
    double max_min_dist = -std::numeric_limits<double>::infinity();
    int farthest_point_idx = -1;

    for (const auto& [idx, dist]: candidate_distances) {
        if (dist > max_min_dist + tolerance) {
            max_min_dist = dist;
            farthest_point_idx = idx;
            continue;
        }

        if (std::abs(dist - max_min_dist) <= tolerance &&
            (farthest_point_idx == -1 || idx < farthest_point_idx)) {
            farthest_point_idx = idx;
        }
    }

    return farthest_point_idx;
}

/**
 * @brief Performs the numerical optimization of hyperparameters.
 *
 * This function assembles the necessary matrices from the observation subset,
 * invokes the chosen optimization algorithm, and returns the optimized
 * parameters.
 *
 * @param opt_observation The subset of data to use for optimization.
 * @return An Eigen::VectorXd containing the optimized hyperparameters.
 */
Eigen::VectorXd GaussianProcessRegression::performHyperparameterOptimization(
    const Observation& opt_observation)
{
    aux::AuxiliaryFunctionality aux_func;
    aux::Distance distance;
    Eigen::MatrixXd opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;
    FieldMatrixd dist;
    FieldMatrixd unit_lengthscale(1, 1);

    aux_func.assembleMatrixOfRepetitiveCoordinates(opt_observation.R,
                                                   opt_R_matrix, opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(opt_observation,
                                                 opt_energy_and_gradient);

    // Get current parameters to serve as the initial guess
    Eigen::VectorXd parameters_cf = sexpat_cov_func->combineParameters();
    Eigen::VectorXd old_parameters_cf = parameters_cf;
    const double max_log_magnsigma2 = std::log(2.0);

    if (parameters_cf.size() > 0) {
        parameters_cf(0) = std::min(parameters_cf(0), max_log_magnsigma2 - 1e-3);
    }

    unit_lengthscale.setConstant(1.0);
    distance.dist_at(opt_observation.R, opt_observation.R, atoms_config,
                     unit_lengthscale, dist);
    const double range_x = dist.size() == 0 ? 0.0 : dist.maxCoeff();
    const double min_lengthscale = std::max(1e-6, range_x * 1e-3);
    // Drop the lengthscale lower-barrier interior-point penalty: the
    // half-Student-t(4, 1) prior on each log-lengthscale in SCG.inl
    // is the principled weakly-informative regulariser (Koistinen
    // 2017/2019), and the SCG Cholesky-rescue path (incremental
    // jitter in decomposeCovarianceMatrix) handles the rare
    // numerical collapse at very small ell that the floor used to
    // catch. Removing the floor closes the only double-counting
    // path between SCG.inl's Bayesian additions and the legacy
    // interior-point machinery.
    scg_opt_settings.use_tail_lower_barrier = false;
    scg_opt_settings.tail_lower_barrier =
        -std::numeric_limits<double>::infinity();

    std::visit(
        [&](auto& opt) {
            using OptType = std::decay_t<decltype(opt)>;
            if constexpr (std::is_same_v<OptType, funcmin::SCG>) {
                opt.setAlgorithmSettings(scg_opt_settings);
            }
#ifdef USE_CERES
            else if constexpr (std::is_same_v<OptType, funcmin::Ceres>) {
                opt.setAlgorithmSettings(ceres_opt_settings);
            }
#endif
        },
        popt);

    if (this->report_level >= 2) {
        log_man << "Starting optimization with " << opt_R_matrix.rows()
                << " data points.\n";
        if (scg_opt_settings.use_tail_lower_barrier) {
            log_man << "Lengthscale lower barrier at exp("
                    << scg_opt_settings.tail_lower_barrier << ") = "
                    << std::exp(scg_opt_settings.tail_lower_barrier) << "\n";
        }
    }

    double initial_strength = 1e-4;
    double growth_factor = 1e-3;
    double current_barrier_strength =
        initial_strength +
        growth_factor * gpr::coord::numPoints(opt_observation.R);
    auto start = std::chrono::steady_clock::now();

    // Laplace-driven skip-SCG (vault note
    // Laplace_Driven_Skip_SCG_Design_2026_05_09.org). When the previous
    // outer iter ran a LAPLACE-mode fit and cached the Hessian H at
    // theta_MAP, the posterior shift under one new observation is
    // delta = -H^{-1} g_new where g_new is the NLML gradient at theta_MAP
    // on the augmented training set. If ||delta||_M is below
    // skip_scg_threshold, the new observation does not move theta
    // meaningfully and we skip SCG entirely, reusing theta_MAP.
    //
    // Gated by GPR_SKIP_SCG_THRESHOLD (env). Default off so existing
    // benches and bit-equivalence tests are unchanged. Predicate fires
    // only when laplace_posterior_ has a valid Hessian; pure-MAP paths
    // (no LAPLACE arm) leave laplace_posterior_ null and always fall
    // through to SCG.
    const char* skip_scg_env = std::getenv("GPR_SKIP_SCG_THRESHOLD");
    const double skip_scg_threshold = skip_scg_env ? std::atof(skip_scg_env)
                                                   : 0.0;
    const bool has_posterior_hessian =
        (laplace_posterior_ && laplace_posterior_->valid) ||
        (slice_laplace_state_ && slice_laplace_state_->valid &&
         slice_laplace_state_->hessian_chol_U.size() > 0);
    if (skip_scg_threshold > 0.0 && has_posterior_hessian) {
        const double shift_norm = computeLaplaceSkipScgShiftNorm(
            opt_R_matrix, opt_R_indices, opt_energy_and_gradient);
        if (std::isfinite(shift_norm) && shift_norm < skip_scg_threshold) {
            if (report_level >= 1) {
                log_man << "Laplace skip-SCG: ||H^-1 g_new||="
                        << shift_norm << " < " << skip_scg_threshold
                        << "; reusing theta_MAP.\n";
            }
            return parameters_cf;
        }
        if (report_level >= 1) {
            log_man << "Laplace skip-SCG: ||H^-1 g_new||="
                    << shift_norm << " >= " << skip_scg_threshold
                    << "; running SCG.\n";
        }
    }

    // Analytic IMSPE-flavoured skip-SCG predicate. Different signal
    // from the ||H^{-1} g_new|| Mahalanobis-norm predicate above: this
    // gates on the FIRST-ORDER TAYLOR ESTIMATE of expected reduction
    // in summed chain posterior variance under one Newton step. The
    // SymPy proof (python/tests/test_sympy_imspe_scg_skip.py) shows
    // this is identically zero at theta_MAP and grows quadratically
    // with ||g_new||; the absolute-variance predicate above does not
    // have this self-justifying property and was empirically a net
    // wall loss on PET-MAD (vault: laplace_skip_scg_empirical_loss).
    //
    // Requires a query chain (the chain images at which we measure
    // summed posterior variance) and the LAPLACE-cached H. Off by
    // default; A/B against the shift-norm predicate above by setting
    // GPR_OPTIM_IMSPE_SCG_THRESHOLD to a non-zero magnitude in
    // (per-image-posterior-var units).
    const char* imspe_skip_env = std::getenv("GPR_OPTIM_IMSPE_SCG_THRESHOLD");
    const double imspe_skip_threshold =
        imspe_skip_env ? std::atof(imspe_skip_env) : 0.0;
    if (imspe_skip_threshold > 0.0 && has_posterior_hessian &&
        scg_skip_chain_positions_.rows() > 0) {
        const double delta_v = computeImspeScgSkipExpectedReduction(
            opt_R_matrix, opt_R_indices, opt_energy_and_gradient,
            scg_skip_chain_positions_);
        if (std::isfinite(delta_v) && delta_v < imspe_skip_threshold) {
            if (report_level >= 1) {
                log_man << "IMSPE skip-SCG: |Delta V|=" << delta_v
                        << " < " << imspe_skip_threshold
                        << "; reusing theta_MAP.\n";
            }
            return parameters_cf;
        }
        if (report_level >= 1) {
            log_man << "IMSPE skip-SCG: |Delta V|=" << delta_v << " >= "
                    << imspe_skip_threshold << "; running SCG.\n";
        }
    }

    // Per-outer-iter training-kernel geometry handle. Built once here and
    // explicitly passed into the inner sweep via the
    // evaluateEnergyAndGradientFromGeometry callback so the inner-iter K
    // assembly skips dist_at + per-pair derivative recompute and apply theta
    // to the cached per-block unit-lengthscale geometry. The original
    // evaluateEnergyAndGradient callback is used when prepareTrainingKernel-
    // Geometry rejects the inputs (1D inputs, missing covariance function);
    // the dispatch is at the driver level (here), not buried inside
    // evaluateTrainingCovarianceMatrix as a conditional.
    TrainingKernelGeometry training_geom;
    // Operator-side switch for bench A/B: GPR_DISABLE_GEOM_HANDLE=1 skips
    // the geometry handoff and uses the live evaluateEnergyAndGradient
    // callback. Identical binary on either side of the comparison.
    const bool training_geom_ready =
        std::getenv("GPR_DISABLE_GEOM_HANDLE") == nullptr &&
        prepareTrainingKernelGeometry(opt_R_matrix, opt_R_indices,
                                      training_geom);

    if (training_geom_ready) {
        // Install the geometry handle for the SCG/ADAM inner sweep. The
        // trampoline evaluateEnergyAndGradientViaActiveGeometry reads this
        // through current_training_kernel_geometry_ and forwards every call
        // to evaluateEnergyAndGradientFromGeometry. The guard guarantees
        // the pointer is non-null for the optimize() body, so the
        // trampoline's null branch is dead code under correct usage and
        // not a runtime dispatch.
        TrainingGeometryGuard scoped_geometry(*this, training_geom);
        std::visit(
            [&](auto& _popt) {
                _popt.optimize(
                    opt_R_matrix, opt_R_indices, opt_energy_and_gradient,
                    parameters_cf,
                    &gpr::GaussianProcessRegression::
                        evaluateEnergyAndGradientViaActiveGeometry,
                    *this, current_barrier_strength);
                failedOptimizer = _popt.failedOptim;
            },
            popt);
    } else {
        std::visit(
            [&](auto& _popt) {
                _popt.optimize(
                    opt_R_matrix, opt_R_indices, opt_energy_and_gradient,
                    parameters_cf,
                    &gpr::GaussianProcessRegression::evaluateEnergyAndGradient,
                    *this, current_barrier_strength);
                failedOptimizer = _popt.failedOptim;
            },
            popt);
    }

    if (this->report_level >= 2) {
        auto elp_time = (std::chrono::steady_clock::now() - start);
        auto elp_seconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(elp_time);

        log_man << "Optimization finished in: " << elp_seconds.count()
                << "s. Success: " << !failedOptimizer << "\n";
        log_man << "Parameter change norm: "
                << (old_parameters_cf - parameters_cf).norm() << "\n";
    }

    return parameters_cf;
}

/**
 * @brief Monitors hyperparameter history for oscillations and adapts the FPS
 * history size.
 *
 * If the ratio of sign flips in the recent history of hyperparameter updates
 * exceeds a threshold, it indicates instability. In response, the size of the
 * data subset for future optimizations is increased.
 *
 * @param new_parameters The latest vector of optimized hyperparameters.
 * @return bool Returns 'true' if the history size was increased (signaling a
 * need to retry), 'false' otherwise.
 */
bool GaussianProcessRegression::monitorAndAdaptHyperparameters(
    const Eigen::VectorXd& new_parameters)
{
    // 1. Store the latest hyperparameter vector and maintain history buffer
    // size.
    hyperparameter_history_.push_back(new_parameters);
    while (static_cast<int>(hyperparameter_history_.size()) > monitoring_window_ + 1) {
        hyperparameter_history_.pop_front();
    }

    // 2. Check for instability only if we have enough data and history is not
    // maxed out.
    if (static_cast<int>(hyperparameter_history_.size()) != monitoring_window_ + 1 ||
        fps_options.history >= max_history_) {
        return false;  // Not enough data or already maxed out, so no retry.
    }

    const int num_params = new_parameters.size();
    const int total_possible_flips = num_params * (monitoring_window_ - 1);
    if (total_possible_flips <= 0) {
        return false;  // Cannot compute flips, so no retry.
    }

    int sign_flips = 0;
    // Iterate through a 3-point sliding window to check for oscillations.
    for (int i = 0; i < monitoring_window_ - 1; ++i) {
        const Eigen::VectorXd& h_old = hyperparameter_history_[i];
        const Eigen::VectorXd& h_mid = hyperparameter_history_[i + 1];
        const Eigen::VectorXd& h_new = hyperparameter_history_[i + 2];

        Eigen::VectorXd delta1 = h_mid - h_old;
        Eigen::VectorXd delta2 = h_new - h_mid;

        // Check for sign flips for each hyperparameter component
        for (int j = 0; j < num_params; ++j) {
            if (delta1(j) * delta2(j) < -1e-9) {  // Using a small tolerance
                sign_flips++;
            }
        }
    }

    // 3. If instability is detected, increase the history size and signal for a
    // retry.
    double flip_ratio = static_cast<double>(sign_flips) / total_possible_flips;
    if (flip_ratio > flip_threshold_) {
        if (report_level >= 1) {
            log_man << "Hyperparameter instability detected! Flip ratio: "
                    << flip_ratio << " > " << flip_threshold_ << "\n";
        }

        int old_history = fps_options.history;
        fps_options.history =
            std::min(old_history + history_increment_, max_history_);

        if (report_level >= 1) {
            log_man << "Increasing FPS history size from " << old_history
                    << " to " << fps_options.history << "\n";
        }

        // Clear history after adjustment to start fresh monitoring on the next
        // attempt.
        hyperparameter_history_.clear();
        return true;  // Signal to retry
    }

    // No instability detected, no retry needed.
    return false;
}

/**
 * @brief Updates the GPR model's internal state using the full dataset.
 *
 * After hyperparameters are optimized, this function re-evaluates the
 * covariance matrix and its Cholesky decomposition using all available data
 * points.
 *
 * @param full_observation The complete set of observations.
 */
double GaussianProcessRegression::computeLaplaceSkipScgShiftNorm(
    const EigenMatrix& opt_R_matrix, const Eigen::VectorXd& opt_R_indices,
    const Eigen::VectorXd& opt_y)
{
    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr) {
        return std::numeric_limits<double>::infinity();
    }

    // The predicate consumes the Mahalanobis shift norm
    //   sqrt(g_new^T H^{-1} g_new) = ||L^T g_new||_2
    // where L L^T = H^{-1}. Two posterior caches can supply L: the
    // delta-method INLA / standard Laplace path uses laplace_posterior_,
    // while the laplace-slice + PSIS path stashes U_H with H = U_H^T U_H
    // in slice_laplace_state_->hessian_chol_U. Reading either keeps the
    // predicate live in whichever uncertainty mode the driver picked.
    const Eigen::MatrixXd* L_posterior = nullptr;
    Eigen::MatrixXd L_from_slice;
    if (laplace_posterior_ && laplace_posterior_->valid) {
        const Eigen::MatrixXd& L_p =
            laplace_posterior_->laplace.lScale();
        if (L_p.size() > 0) {
            L_posterior = &L_p;
        }
    }
    if (L_posterior == nullptr && slice_laplace_state_ &&
        slice_laplace_state_->valid &&
        slice_laplace_state_->hessian_chol_U.size() > 0) {
        // H = U^T U; sqrt(g^T H^{-1} g) = ||U^{-T} g||_2. Solve once.
        const auto& U = slice_laplace_state_->hessian_chol_U;
        L_from_slice = U.transpose()
                           .template triangularView<Eigen::Lower>()
                           .solve(Eigen::MatrixXd::Identity(U.rows(),
                                                            U.cols()));
        L_posterior = &L_from_slice;
    }
    if (L_posterior == nullptr) {
        return std::numeric_limits<double>::infinity();
    }
    const Eigen::MatrixXd& L = *L_posterior;

    // Reuse current cov-func parameters (theta_MAP from the prior fit).
    const Eigen::VectorXd theta_map = sexpat_cov_func->combineParameters();
    double energy_buf = 0.0;
    Eigen::VectorXd grad_buf = Eigen::VectorXd::Zero(theta_map.size());
    EnergyAndGradient eg(energy_buf, grad_buf);
    // evaluateEnergyAndGradient does setParameters(theta_map) internally,
    // so the GP state is restored to theta_MAP on return.
    evaluateEnergyAndGradient(theta_map, opt_R_matrix, opt_R_indices, opt_y,
                              eg);
    if (!std::isfinite(energy_buf) || grad_buf.size() != L.rows() ||
        !grad_buf.allFinite()) {
        return std::numeric_limits<double>::infinity();
    }
    const Eigen::VectorXd v = L.transpose() * grad_buf;
    return v.norm();
}

double GaussianProcessRegression::computeImspeScgSkipExpectedReduction(
    const EigenMatrix& opt_R_matrix, const Eigen::VectorXd& opt_R_indices,
    const Eigen::VectorXd& opt_y, const EigenMatrix& chain_positions)
{
    // The predicate consumes the SymPy-verified Newton-step IMSPE
    // formula (python/tests/test_sympy_imspe_scg_skip.py)
    //   Delta V  =  (sum_i grad_theta sigma^2_i)^T u_Newton
    //            =  -(sum_i grad_theta sigma^2_i)^T H^{-1} g_new
    //
    // We evaluate the directional derivative
    //   D u  V  =  sum_i grad_theta sigma^2_i . u_Newton
    // via central finite differences along the Newton direction
    //   u_Newton  =  -H^{-1} g_new
    // The Newton direction itself is computed from the cached
    // posterior Cholesky factor (laplace_posterior_->laplace.lScale()
    // or slice_laplace_state_->hessian_chol_U), so no new H solve is
    // introduced.
    //
    // Cost: two re-decomposition + summed-chain-variance evaluations
    // at theta_MAP +/- eps * u_Newton, plus one restore-decompose so
    // downstream callers see theta_MAP again. Each re-decomposition
    // is the same distributed Cholesky path SCG itself uses, and each
    // chain-variance evaluation reuses calculateChainPosteriorCovariance.
    // Both code paths are already ScaLAPACK-distributed; this
    // predicate does NOT introduce any new rank-local matrix work
    // outside the existing N x n_chain cross-cov gather.
    constexpr double kStepFraction = 1e-2;
    constexpr double kFloorAbs = 1e-8;

    if (sexpat_cov_func == nullptr || lik_gaussian == nullptr) {
        return std::numeric_limits<double>::infinity();
    }
    if (chain_positions.rows() == 0) {
        return 0.0;
    }

    // Same Hessian source as the existing ||L^T g_new||_2 predicate:
    // either laplace_posterior_->laplace.lScale() (L s.t. L L^T = H^{-1})
    // or slice_laplace_state_->hessian_chol_U inverted on demand.
    const Eigen::MatrixXd* L_posterior = nullptr;
    Eigen::MatrixXd L_from_slice;
    if (laplace_posterior_ && laplace_posterior_->valid) {
        const Eigen::MatrixXd& L_p =
            laplace_posterior_->laplace.lScale();
        if (L_p.size() > 0) {
            L_posterior = &L_p;
        }
    }
    if (L_posterior == nullptr && slice_laplace_state_ &&
        slice_laplace_state_->valid &&
        slice_laplace_state_->hessian_chol_U.size() > 0) {
        const auto& U = slice_laplace_state_->hessian_chol_U;
        L_from_slice = U.transpose()
                           .template triangularView<Eigen::Lower>()
                           .solve(Eigen::MatrixXd::Identity(U.rows(),
                                                            U.cols()));
        L_posterior = &L_from_slice;
    }
    if (L_posterior == nullptr) {
        return std::numeric_limits<double>::infinity();
    }
    const Eigen::MatrixXd& L_H = *L_posterior;

    const Eigen::VectorXd theta_map = sexpat_cov_func->combineParameters();
    if (theta_map.size() != L_H.rows()) {
        return std::numeric_limits<double>::infinity();
    }

    // Evaluate g_new at theta_MAP on the augmented training set. The
    // call sets parameters internally, so restore on exit.
    double energy_buf = 0.0;
    Eigen::VectorXd grad_buf = Eigen::VectorXd::Zero(theta_map.size());
    EnergyAndGradient eg(energy_buf, grad_buf);
    evaluateEnergyAndGradient(theta_map, opt_R_matrix, opt_R_indices, opt_y,
                              eg);
    if (!std::isfinite(energy_buf) ||
        grad_buf.size() != theta_map.size() ||
        !grad_buf.allFinite()) {
        // Ensure theta_MAP is the live state before returning.
        setParameters(theta_map);
        return std::numeric_limits<double>::infinity();
    }

    // Newton step: u_Newton = -H^{-1} g_new = -L_H L_H^T g_new.
    const Eigen::VectorXd L_grad = L_H.transpose() * grad_buf;
    const Eigen::VectorXd u_newton = -(L_H * L_grad);
    const double u_norm = u_newton.norm();
    if (!std::isfinite(u_norm) || u_norm <= kFloorAbs) {
        setParameters(theta_map);
        return 0.0;
    }

    // Step size for the central-difference probe. Use a fraction of
    // ||theta_MAP|| (or kFloorAbs if theta_MAP is at the origin) so
    // the probe lives inside the Taylor radius of theta_MAP.
    const double theta_norm = theta_map.norm();
    const double eps_step =
        kStepFraction * std::max(theta_norm, kFloorAbs) / u_norm;

    // Evaluate summed chain posterior variance at the current
    // parameters via calculateChainPosteriorCovariance. Returns
    // sum_i K_post(i, i) - this is the sigma^2 chain trace (function
    // posterior variance; the observation variance adds a constant
    // sigma_n^2 per image which cancels under finite differences).
    auto summed_chain_variance = [&]() -> double {
        EigenMatrix K_post;
        try {
            calculateChainPosteriorCovariance(chain_positions, K_post);
        } catch (...) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        double trace = 0.0;
        for (Eigen::Index i = 0; i < K_post.rows(); ++i) {
            trace += K_post(i, i);
        }
        return trace;
    };

    auto re_decompose_with_theta = [&](const Eigen::VectorXd& theta) -> bool {
        setParameters(theta);
        return decomposeCovarianceMatrix(R_matrix, R_indices);
    };

    // theta_MAP + eps * u_Newton
    Eigen::VectorXd theta_plus = theta_map + eps_step * u_newton;
    if (!re_decompose_with_theta(theta_plus)) {
        // restore
        setParameters(theta_map);
        decomposeCovarianceMatrix(R_matrix, R_indices);
        return std::numeric_limits<double>::infinity();
    }
    const double V_plus = summed_chain_variance();

    // theta_MAP - eps * u_Newton
    Eigen::VectorXd theta_minus = theta_map - eps_step * u_newton;
    if (!re_decompose_with_theta(theta_minus)) {
        setParameters(theta_map);
        decomposeCovarianceMatrix(R_matrix, R_indices);
        return std::numeric_limits<double>::infinity();
    }
    const double V_minus = summed_chain_variance();

    // Restore theta_MAP before returning so subsequent SCG /
    // predictions see a consistent state.
    setParameters(theta_map);
    decomposeCovarianceMatrix(R_matrix, R_indices);

    if (!std::isfinite(V_plus) || !std::isfinite(V_minus)) {
        return std::numeric_limits<double>::infinity();
    }

    // Directional derivative of V in direction u_Newton at theta_MAP.
    const double dV_du = (V_plus - V_minus) / (2.0 * eps_step);
    // Delta V_estimate = dV/du . (Newton step magnitude). The Newton
    // step magnitude in direction u_Newton is exactly 1 (u_Newton is
    // already -H^{-1} g_new, not normalised), so |Delta V| = |dV_du|.
    if (!std::isfinite(dV_du)) {
        return std::numeric_limits<double>::infinity();
    }
    return std::abs(dV_du);
}

void GaussianProcessRegression::updateModelWithFullData(
    const Observation& full_observation)
{
    aux::AuxiliaryFunctionality aux_func;

    // Assemble matrices with the full dataset.
    aux_func.assembleMatrixOfRepetitiveCoordinates(full_observation.R, R_matrix,
                                                   R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(full_observation,
                                                 energy_and_gradient);
    ++laplace_model_revision_;
    // Do not reset laplace_posterior_ here. The stamp on the cached posterior
    // captures the old laplace_model_revision_; ensureLaplacePosterior()
    // detects the mismatch and rebuilds on next use. Keeping the old H around
    // is required for the Laplace-driven skip-SCG predicate, which uses the
    // old H to estimate the Newton-step magnitude under the new data.

    // Re-decompose the covariance matrix with new hyperparameters and full data
    is_decomposed_succesfully = decomposeCovarianceMatrix(R_matrix, R_indices);

    if (!is_decomposed_succesfully) {
        if (report_level >= 1) {
            log_man << "Warning! Matrix L is not positive definite after "
                       "re-evaluation with full dataset.\n";
        }
    } else {
        refreshPosteriorWeights(energy_and_gradient);
    }

    if (this->report_level >= 2) {
        log_man << "Final model updated with " << full_observation.R.rows()
                << " data points.\n";
        log_man << "magnSigma2: " << sexpat_cov_func->getMagnSigma2() << "\n";
        log_man << "lengthScales:\n"
                << Eigen::Map<Eigen::VectorXd>(
                       sexpat_cov_func->getLengthScaleRef().data(),
                       sexpat_cov_func->getLengthScaleRef().size())
                << "\n";
    }
}

void GaussianProcessRegression::updateConfiguration(
    const AtomsConfiguration& conf_info)
{
    this->atoms_config = conf_info;

    if (sexpat_cov_func != nullptr) {
        sexpat_cov_func->setConfInfo(conf_info);
    }

    is_training_cov_matrix_evaluated = false;
    ++laplace_model_revision_;
    laplace_posterior_.reset();
}

void GaussianProcessRegression::optimizeFactorized(
    const Observation& observation)
{
    // For ARD (multiple lengthscales per pairtype), the factorized path
    // does not apply. Fall back to the SCG-based optimizer.
    if (sexpat_cov_func->getLengthScaleRef().cols() > 1) {
        optimize(observation);
        return;
    }

    aux::AuxiliaryFunctionality aux_func;
    EigenMatrix opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;

    // Assemble training coordinates and targets
    aux_func.assembleMatrixOfRepetitiveCoordinates(observation.R, opt_R_matrix,
                                                    opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(observation,
                                                  opt_energy_and_gradient);

    // Build the noiseless covariance matrix K_XX
    EigenMatrix K_XX;
    evaluateTrainingCovarianceMatrix(opt_R_matrix, opt_R_indices, K_XX);

    // Eigendecompose K_XX
    Eigen::SelfAdjointEigenSolver<EigenMatrix> solver(K_XX);
    Eigen::VectorXd eigenvalues = solver.eigenvalues();
    EigenMatrix eigenvectors = solver.eigenvectors();

    // Use FactorizedLikelihood + NoiseGridSearch to find optimal noise
    FactorizedLikelihood fl;
    fl.setEigendecomposition(eigenvalues, eigenvectors,
                             opt_energy_and_gradient);

    NoiseGridSearch searcher;
    NoiseSearchResult result = searcher.searchGP(fl);

    // Set the optimized parameters back
    sexpat_cov_func->setMagnSigma2(result.best_prefactor);
    lik_gaussian->setSigma2(result.best_noise);

    if (this->report_level >= 2) {
        log_man << "Factorized optimization: noise=" << result.best_noise
                << " prefactor=" << result.best_prefactor
                << " NLML=" << result.best_likelihood
                << " evals=" << result.total_evaluations << "\n";
    }

    // Rebuild the model with optimal parameters using the full dataset
    updateModelWithFullData(observation);
}

}  // namespace gpr
