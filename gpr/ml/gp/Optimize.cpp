// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

// Hyperparameter optimisation entrypoints (SCG warm-start, monitor /
// adapt history, full-data refit, ARD-disabled factorized path) plus
// the configuration update hook. All methods stay on
// GaussianProcessRegression; their definitions move into this TU so the
// monolithic .cpp can keep shrinking.

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <typeinfo>
#include <unordered_set>
#include <utility>

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

#include "../../auxiliary/AdditionalFunctionality.h"
#include "../../prior/CovalentBondPrior.h"
#include "../FactorizedLikelihood.h"
#include "../GaussianProcessRegression.h"
#include "../NoiseGridSearch.h"
#include "LaplacePosteriorTypes.h"

namespace gpr {
namespace {

struct TrainingGeometryObjective {
    GaussianProcessRegression& gp;
    const TrainingKernelGeometry& geometry;

    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   EnergyAndGradient& energy_and_gradient)
    {
        gp.evaluateEnergyAndGradientFromGeometry(w, geometry, x, x_ind, y,
                                                 energy_and_gradient);
    }

    bool evaluateDirectionalCurvature(const Eigen::VectorXd& x_ind,
                                      const EigenMatrix& x,
                                      const Eigen::VectorXd& y,
                                      const Eigen::VectorXd& direction,
                                      double& curvature)
    {
        return gp.evaluateDirectionalCurvature(x_ind, x, y, direction,
                                               curvature);
    }
};

}  // namespace

bool GaussianProcessRegression::canUseTrainingGeometryObjective() const noexcept
{
    return typeid(*this) == typeid(GaussianProcessRegression);
}

void GaussianProcessRegression::optimize(const Observation& observation)
{
    int gdb_log_rank = 0;
#ifdef GPR_HAVE_MPI
    int gdb_mpi_up = 0;
    MPI_Initialized(&gdb_mpi_up);
    if (gdb_mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &gdb_log_rank);
#endif
    if (gdb_log_rank == 0) {
        std::cerr << "[opt-entry] mode="
                  << static_cast<int>(hyperparameter_optimization_mode_)
                  << " n_train=" << observation.R.rows() << std::endl;
        std::cerr.flush();
    }
    has_been_optimized_ = true;

    if (hyperparameter_optimization_mode_ ==
        HyperparameterOptimizationMode::INLA) {
        if (gdb_log_rank == 0) {
            std::cerr << "[opt-inla-early-exit]" << std::endl;
        }
        optimizeLaplaceINLA(observation);
        return;
    }

    const int max_retries = 3;  // To prevent potential infinite loops
    int retry_count = 0;
    const Eigen::VectorXd fallback_parameters =
        sexpat_cov_func->combineParameters();

    // Bounded INLA-style trust update via SCG cap. Accepted warm-start
    // parameters seed SCG with a small NLML budget, so each outer dimer
    // iteration does only a few NLML evaluations. If SCG returns
    // failedOptimizer, the retry uses the full budget and raises
    // warm_start_recently_failed_ so the capped path stays disabled for one
    // call.
    const int saved_max_iter = scg_opt_settings.common.max_iter;
    bool warm_start_capped = false;
    if (prev_optimization_succeeded_ && !warm_start_recently_failed_ &&
        warm_start_max_iter_ > 0 && warm_start_max_iter_ < saved_max_iter) {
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
            if (gdb_log_rank == 0) {
                std::cerr << "[opt-failed] retry=" << retry_count
                          << std::endl;
            }
            if (report_level >= 1) {
                log_man << "Numerical optimization failed. Aborting "
                           "optimization attempts.\n";
            }
            setParameters(fallback_parameters);
            break;
        }

        // 3. Set the new parameters so they can be monitored.
        setParameters(optimized_parameters);

        // Clamp lengthscale to at least the Cordero 2008
        // covalent-radius sum per pairtype. Diagnostic on Baker24
        // cell 06: SCG fits very short lengthscales (~0.1 A) on the
        // 10 seed_full_chain observations, well below physical
        // bond lengths (1.5 A for C-C). The over-fitted kernel
        // collapses GP correlation to ~0 at any query point even
        // 0.2 A from a training point, so GP predictions revert to
        // mean(training) almost everywhere. The chain L-BFGS sees
        // this mean-energy plateau as a global min and pulls the
        // chain down 3.5 eV from SIDPP positions (chain collapse).
        // A hard floor at the covalent bond length keeps GP
        // smoothing on the bond-length scale of the system.
        {
            const priors::CovalentBondPrior bond_prior(atoms_config);
            const Eigen::VectorXd cov_ls =
                bond_prior.lengthScalePerPairtype();
            auto& ls_ref = sexpat_cov_func->getLengthScaleRef();
            bool clamped = false;
            const Eigen::Index n_clamp = std::min<Eigen::Index>(
                cov_ls.size(), ls_ref.size());
            int log_rank_clamp = 0;
#ifdef GPR_HAVE_MPI
            int mpi_up_clamp = 0;
            MPI_Initialized(&mpi_up_clamp);
            if (mpi_up_clamp) {
                MPI_Comm_rank(MPI_COMM_WORLD, &log_rank_clamp);
            }
#endif
            if (log_rank_clamp == 0) {
                std::cerr << "[ls-post-scg]";
                for (Eigen::Index k = 0; k < n_clamp; ++k) {
                    std::cerr << " " << ls_ref(0, k) << "/"
                              << cov_ls(k);
                }
                std::cerr << " n_train="
                          << observation.R.rows() << std::endl;
            }
            for (Eigen::Index k = 0; k < n_clamp; ++k) {
                const double floor_ls = cov_ls(k);
                if (ls_ref(0, k) < floor_ls) {
                    ls_ref(0, k) = floor_ls;
                    clamped = true;
                }
            }
            if (clamped) {
                optimized_parameters =
                    sexpat_cov_func->combineParameters();
            }
        }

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
                        << n_design
                        << " < 2 * D_rff=" << 2 * rff_features_requested_
                        << "); MAP cross-cov path retained for this iter.\n";
            }
            rff_features_ = 0;
        } else {
            try {
                buildRFFModel(observation, rff_features_requested_);
                if (report_level >= 1) {
                    log_man << "RFF layered predict: built D_rff="
                            << rff_features_requested_ << " features on "
                            << n_obs << " observations (n_design=" << n_design
                            << ", backend="
                            << rff_model_.normalEquationBackendName() << ").\n";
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
    auto copy_subset_row = [&](const int dest_row_idx, const int src_row_idx) {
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
    Eigen::MatrixXd opt_R_matrix;
    Eigen::VectorXd opt_R_indices;
    Eigen::VectorXd opt_energy_and_gradient;

    aux_func.assembleMatrixOfRepetitiveCoordinates(opt_observation.R,
                                                   opt_R_matrix, opt_R_indices);
    aux_func.assembleVectorFromEnergyAndGradient(opt_observation,
                                                 opt_energy_and_gradient);

    // Get current parameters to serve as the initial guess
    Eigen::VectorXd parameters_cf = sexpat_cov_func->combineParameters();
    Eigen::VectorXd old_parameters_cf = parameters_cf;
    const double max_log_magnsigma2 = std::log(2.0);

    if (parameters_cf.size() > 0) {
        parameters_cf(0) =
            std::min(parameters_cf(0), max_log_magnsigma2 - 1e-3);
    }

    // Lengthscale regularisation lives in SCG.inl as a half-Student-t(4, 1)
    // prior on each log-lengthscale. The incremental-jitter Cholesky rescue
    // path handles non-positive-definite kernels without an additional
    // interior-point floor.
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
                    << scg_opt_settings.tail_lower_barrier
                    << ") = " << std::exp(scg_opt_settings.tail_lower_barrier)
                    << "\n";
        }
    }

    double initial_strength = 1e-4;
    double growth_factor = 1e-3;
    double current_barrier_strength =
        initial_strength +
        growth_factor * gpr::coord::numPoints(opt_observation.R);
    auto start = std::chrono::steady_clock::now();

    // Laplace-driven skip-SCG. A cached Hessian H at theta_MAP predicts the
    // posterior shift under one new observation as delta = -H^{-1} g_new,
    // where g_new is the augmented-set NLML gradient at theta_MAP. If
    // ||delta||_M is below skip_scg_threshold, the observation does not move
    // theta meaningfully and SCG reuses theta_MAP.
    const double skip_scg_threshold = laplace_skip_scg_threshold_;
    const bool has_posterior_hessian =
        (laplace_posterior_ && laplace_posterior_->valid) ||
        (slice_laplace_state_ && slice_laplace_state_->valid &&
         slice_laplace_state_->hessian_chol_U.size() > 0);
    if (skip_scg_threshold > 0.0 && has_posterior_hessian) {
        const double shift_norm = computeLaplaceSkipScgShiftNorm(
            opt_R_matrix, opt_R_indices, opt_energy_and_gradient);
        if (std::isfinite(shift_norm) && shift_norm < skip_scg_threshold) {
            if (report_level >= 1) {
                log_man << "Laplace skip-SCG: ||H^-1 g_new||=" << shift_norm
                        << " < " << skip_scg_threshold
                        << "; reusing theta_MAP.\n";
            }
            return parameters_cf;
        }
        if (report_level >= 1) {
            log_man << "Laplace skip-SCG: ||H^-1 g_new||=" << shift_norm
                    << " >= " << skip_scg_threshold << "; running SCG.\n";
        }
    }

    // Per-outer-iter training-kernel geometry handle. Built once here and
    // owned by a lexical objective holder so the inner-iter K assembly skips
    // dist_at + per-pair derivative recompute and applies theta to the
    // per-block unit-lengthscale geometry. The live evaluateEnergyAndGradient
    // callback handles inputs without a geometry representation, keeping
    // dispatch at the driver level.
    TrainingKernelGeometry training_geom;
    const bool training_geom_ready =
        canUseTrainingGeometryObjective() && use_training_geometry_handle_ &&
        prepareTrainingKernelGeometry(opt_R_matrix, opt_R_indices,
                                      training_geom);

    if (training_geom_ready) {
        TrainingGeometryObjective geometry_objective{*this, training_geom};
        std::visit(
            [&](auto& _popt) {
                _popt.optimize(opt_R_matrix, opt_R_indices,
                               opt_energy_and_gradient, parameters_cf,
                               &TrainingGeometryObjective::
                                   evaluateEnergyAndGradient,
                               geometry_objective, current_barrier_strength);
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
    while (static_cast<int>(hyperparameter_history_.size()) >
           monitoring_window_ + 1) {
        hyperparameter_history_.pop_front();
    }

    // 2. Check for instability only if we have enough data and history is not
    // maxed out.
    if (static_cast<int>(hyperparameter_history_.size()) !=
            monitoring_window_ + 1 ||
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
        const Eigen::MatrixXd& L_p = laplace_posterior_->laplace.lScale();
        if (L_p.size() > 0) {
            L_posterior = &L_p;
        }
    }
    if (L_posterior == nullptr && slice_laplace_state_ &&
        slice_laplace_state_->valid &&
        slice_laplace_state_->hessian_chol_U.size() > 0) {
        // H = U^T U; sqrt(g^T H^{-1} g) = ||U^{-T} g||_2. Solve once.
        const auto& U = slice_laplace_state_->hessian_chol_U;
        L_from_slice =
            U.transpose().template triangularView<Eigen::Lower>().solve(
                Eigen::MatrixXd::Identity(U.rows(), U.cols()));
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
