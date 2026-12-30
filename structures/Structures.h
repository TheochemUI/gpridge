/*
 * Structures.h
 *
 *  Created on: 17 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef STRUCTURES_STRUCTURES_H_
#define STRUCTURES_STRUCTURES_H_

#include <Eigen/Dense>
#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "../data_types/Coord.h"
#include "../data_types/Field.h"
#include "../gpr/Enums.h"
#include "../managers/io/ErrorManager.h"
#include "../managers/io/LogManager.h"

namespace dimer {
class SphereRotation;
}

namespace gpr {

/**
 * @brief Structure of a string key and template value.
 */
template <typename T>
struct KeyValuePair {
    std::string key;
    T value;
};

/**
 * @brief A simple pair with identical datatypes.
 */
template <typename T>
struct Pair {
    T first;
    T second;
};

/**
 * @brief A simple triplet with identical datatypes.
 */
template <typename T>
struct Triplet {
    T first;
    T second;
    T third;
};

/**
 * @brief Structure of directional derivatives.
 */
template <typename T>
struct Derivatives {
    T D1;
    T D2;
    T D12;
};

/**
 * @brief Structure of pair of indices.
 */
struct Indices2D {
    Eigen::Index i;
    Eigen::Index j;
};

/**
 * @brief Structure of limits for iterational loops.
 */
struct IterationsLimits {
    Index_t outer = 0;
    Index_t inner = 0;

    void setZero()
    {
        outer = inner = 0;
    }
};

[[nodiscard]] constexpr bool iterationAllowedByLimit(
    Index_t iteration, Index_t configured_limit) noexcept
{
    return configured_limit <= 0 || iteration < configured_limit;
}

/// Weighting of weakly-informative MAP prior terms vs the barrier anneal.
/// Annealed (default): prior weight = min(barrier_strength, 0.5).
/// Full: prior weight identically 1.0; barrier terms still use annealed
/// strength.
enum class MapPriorWeightMode : uint8_t { Annealed = 0, Full = 1 };

/**
 * @brief Structure of GPR properties.
 */
struct GPRSetup {
    double sigma2;
    double jitter_sigma2;
    double tol_fun;
    double tol_X;
    uint8_t optimization_alg;
    // Two-sided log-Gaussian length-scale prior centred on the per-pairtype
    // chemistry scale (Decompose-time hierarchical prior). Was env
    // GPR_LS_PRIOR.
    bool ls_prior;
    // Marchildon-Zingg principled diagonal nugget on the (dual) kernel before
    // factorization, bounding cond(K_tilde + eta I) <= kappa_max. Was env
    // GPR_PRINCIPLED_NUGGET.
    bool principled_nugget;
    // Condition-number cap for the principled nugget. 0 (or <=1) means use
    // detail::principledKappaMaxDefault(). Was env GPR_KAPPA_MAX.
    double kappa_max;
    // MAP hyperparameter prior weight mode (annealed default; full = weight 1).
    // Applied to ScgOptimizationSettings when setParameters(GPRSetup) runs.
    MapPriorWeightMode map_prior_weight_mode;
    // When true, MAP optimizers use PriorSqrtt/PriorT|Gaussian params from
    // setPriorParameters* instead of the hard-coded weakly-informative
    // defaults. Default false so existing fits stay bit-identical.
    bool map_use_configured_priors;

    GPRSetup()
    {
        clear();
    }

    void clear()
    {
        sigma2 = 0.;
        jitter_sigma2 = 0.;
        tol_fun = 0.;
        tol_X = 0.;
        optimization_alg = 0;
        ls_prior = false;
        principled_nugget = false;
        kappa_max = 0.;
        map_prior_weight_mode = MapPriorWeightMode::Annealed;
        map_use_configured_priors = false;
    }
};

/**
 * @brief Selects how SCG computes the directional curvature term.
 *
 * EXACT uses the closed-form analytic curvature derived from the squared
 * exponential covariance + Cholesky factor. FINITE_DIFFERENCE uses a
 * sigma-perturbation probe. NLML_HESSIAN_VECTOR (opt-in) takes the curvature
 * of SCG, of the length-scale tie screen and of the stationarity check from
 * the exact Hessian-vector product of the Gaussian negative log marginal
 * likelihood. Where that product does not exist or fails, each takes the
 * FINITE_DIFFERENCE path, with a log line.
 */
enum class ScgCurvatureMode {
    EXACT = 0,
    FINITE_DIFFERENCE = 1,
    NLML_HESSIAN_VECTOR = 2
};

/// Selector for the uncertainty-quantification path consumed by
/// AcquisitionStrategy / AtomicDimer / GPNEB. MAP is the default
/// point-estimate variance from calculateVariance; LAPLACE
/// routes through a Rue et al. 2009 CCD mixture over the hyperparameter
/// posterior; LAPLACE_SLICE replaces the CCD quadrature with Neal 2003
/// doubling slice sampling on the same NLML target (asymptotically
/// exact instead of quadrature-on-Laplace-ellipsoid; per-fit cost is
/// M ~ 100 Cholesky bursts but per-predict cost is O(M * n^2) with no
/// new Cholesky); BMA uses BayesianModelAveraging's uniform grid (for
/// reference timing only -- rarely used in production).
enum class UncertaintyMode {
    MAP = 0,
    BMA = 1,
    LAPLACE = 2,
    EB = 3,
    SVGD = 4,
    LAPLACE_SLICE = 5
};

/// Gaussian-process model profiles.
///
/// A profile bundles kernel-prior, fitting, and target-frame settings.
/// CHEMGP and GPRD_ZBL use the same classic model path; their distinct
/// values preserve configuration compatibility. Search algorithms and
/// benchmark datasets are configured independently.
///
/// CHEMGP: joint energy-force inverse-distance GP with raw targets,
/// NLML/SCG defaults and Sexpat priors including log-space Jacobians.
/// GPRD_ZBL: the same classic settings, named for the dimer reference.
/// Explicit CLI fitting choices take precedence over profile defaults.
/// The ZBL prior mean is independent. Attached composite kernels stay
/// active and use exact covariance factorization.
/// EXTENDED: solver, objective, normalization and prior choices stay
/// under their existing independent controls.
enum class GPModelProfile : uint8_t { CHEMGP = 0, GPRD_ZBL = 1, EXTENDED = 2 };

/// Classic joint [E, F] inverse-distance profiles share the original Sexpat
/// prior density (PriorSqrtt on magnSigma2, PriorGaussian on length scales,
/// plus the packed-parameter log Jacobian).
[[nodiscard]] inline bool usesClassicJointEnergyForcePrior(
    GPModelProfile profile) noexcept
{
    return profile == GPModelProfile::CHEMGP ||
           profile == GPModelProfile::GPRD_ZBL;
}

/**
 * @brief Settings shared by every hyperparameter optimizer.
 */
struct OptimizerCommonSettings {
    bool check_derivative;
    uint8_t report_level;
    Index_t max_iter;
    double tolerance_func;
    double tolerance_sol;
    /// Optional shared deadline. Optimizers consult it at iteration
    /// boundaries; an empty function leaves their arithmetic untouched.
    std::function<bool()> stop_requested;

    OptimizerCommonSettings()
    {
        setDefault();
    }

    void setDefault()
    {
        check_derivative = false;
        report_level = 1;
        max_iter = 400;
        tolerance_func = 1e-4;
        tolerance_sol = 1e-4;
        stop_requested = {};
    }
};

/**
 * @brief SCG-specific settings (trust-region scale, log-magnSigma2 barriers,
 *        curvature mode).
 */
struct ScgOptimizationSettings {
    OptimizerCommonSettings common;
    double lambda_limit;
    double lambda;
    bool use_tail_lower_barrier;
    double tail_lower_barrier;
    ScgCurvatureMode curvature_mode;
    GPModelProfile model_profile;
    /// Annealed (default) or full prior weight; see MapPriorWeightMode.
    MapPriorWeightMode map_prior_weight_mode;
    /// When true, MAP objective uses configured PriorSqrtt params on magnSigma2
    /// instead of the half-Cauchy default (from setPriorParametersSqrtt).
    bool map_use_configured_magn_prior;
    /// When true, MAP objective uses a log-normal prior on the positive
    /// signal variance magnSigma2 (PriorLogNormal; mu and s2 from
    /// map_magn_prior_*). Default false. Takes precedence over the
    /// half-Cauchy and the configured half-Student-t magnitude priors.
    bool map_use_lognormal_magn_prior;
    double map_magn_prior_mu;
    double map_magn_prior_s2;
    double map_magn_prior_nu;
    /// When true, MAP objective uses configured PriorT (nu>0) or PriorGaussian
    /// on lengthscales instead of the Student-t default
    /// (setPriorParametersGaussian).
    bool map_use_configured_lengthscale_prior;
    double map_lengthscale_prior_mu;
    double map_lengthscale_prior_s2;
    double map_lengthscale_prior_nu;
    /// Empty selects every parameter; false entries remain fixed during
    /// fitting.
    /// Stop the fit when the step falls below tolerance_sol times one
    /// plus the parameter norm, the stationarity scale of the refit-skip
    /// test; set by the model when that test is in force.
    bool stationarity_step_stop = false;
    std::vector<bool> active_parameters;

    ScgOptimizationSettings()
    {
        setDefault();
    }

    void setDefault()
    {
        common.setDefault();
        lambda_limit = 1e20;
        lambda = 10.;
        use_tail_lower_barrier = false;
        tail_lower_barrier = -std::numeric_limits<double>::infinity();
        curvature_mode = ScgCurvatureMode::EXACT;
        stationarity_step_stop = false;
        model_profile = GPModelProfile::EXTENDED;
        map_prior_weight_mode = MapPriorWeightMode::Annealed;
        map_use_configured_magn_prior = false;
        map_use_lognormal_magn_prior = false;
        map_magn_prior_mu = 0.;
        map_magn_prior_s2 = 0.;
        map_magn_prior_nu = 0.;
        map_use_configured_lengthscale_prior = false;
        map_lengthscale_prior_mu = 0.;
        map_lengthscale_prior_s2 = 0.;
        map_lengthscale_prior_nu = 0.;
        active_parameters.clear();
    }
};

/**
 * @brief ADAM-specific settings (learning rate, decay, momentum, AMSGrad).
 */
struct AdamOptimizationSettings {
    OptimizerCommonSettings common;
    double learning_rate;
    double learning_rate_decay;
    double beta1;
    double beta2;
    double epsilon;
    double weight_decay;
    bool amsgrad;

    AdamOptimizationSettings()
    {
        setDefault();
    }

    void setDefault()
    {
        common.setDefault();
        // NOTE(rg): Generally a high learning rate here is fine, just need to
        // reach a low value, fast
        learning_rate = 1e-1;  // from PyTorch
        learning_rate_decay = 0.99;
        beta1 = 0.9;
        beta2 = 0.999;
        epsilon = 1.0e-8;
        weight_decay = 0.1;
        amsgrad = true;
    }
};

/**
 * @brief Ceres-specific settings (currently only the common fields).
 */
struct CeresOptimizationSettings {
    OptimizerCommonSettings common;

    CeresOptimizationSettings()
    {
        common.setDefault();
    }
};

/**
 * @brief Structure of energy and gradient stored in Eigen-compatible form.
 */
struct EnergyAndGradient {
    double& energy;
    Eigen::VectorXd& gradient;
    EnergyAndGradient(double& e, Eigen::VectorXd& g)
        : energy(e), gradient(g) { }
};

/**
 * @brief Structure of the input parameters.
 * All input parameters are pairs of string names and values.
 */
struct InputParameters {
    KeyValuePair<int> i_dist = {"i_dist", 0};
    KeyValuePair<int> i_run = {"i_run", 0};

    KeyValuePair<double[4]> dist_sp = {"dist_sp", {0., 0., 0., 0.}};

    /**
     * Activation distance for moving+frozen atom pairs (inf if all active).
     */
    KeyValuePair<double> actdist_fro = {"actdist_fro", 5.0};
    KeyValuePair<int> evict_frozen = {"evict_frozen", 0};
    KeyValuePair<int> nn_frozen = {"nn_frozen", 0};
    KeyValuePair<int> nn_auto = {"nn_auto", 1};

    /**
     * Coordinates of the initial data points (N_obs x D).
     */
    KeyValuePair<double*> R_all_init = {"R_all_init", nullptr};

    /**
     * Energies at the initial data points (N_obs x 1).
     */
    KeyValuePair<double*> E_all_init = {"E_all_init", nullptr};

    /**
     * Gradients at the initial data points (N_obs x D).
     */
    KeyValuePair<double*> G_all_init = {"G_all_init", nullptr};

    /**
     * Coordinates of the middle point of the initial dimer (1 x D).
     */
    KeyValuePair<double[3]> R_init = {"R_init", {0., 0., 0.}};

    /**
     * Energy at the middle point of the initial dimer (if not empty, 'R_init'
     * should be included in 'R_all_init').
     */
    KeyValuePair<double> E_init = {"E_init", 0.};

    /**
     * Gradient at the middle point of the initial dimer (1 x D) (if not empty,
     * 'R_init' should be included in 'R_all_init').
     */
    KeyValuePair<double[3]> G_init = {"G_init", {0., 0., 0.}};

    /**
     * Unit vector along the direction of the initial dimer (1 x D).
     */
    KeyValuePair<double[3]> orient_init = {"orient_init", {0., 0., 0.}};

    /**
     * Dimer separation (distance from the middle point of the dimer to the two
     * images).
     */
    KeyValuePair<double> dimer_sep = {"dimer_sep", 0.};

    /**
     * Use automatic redundant-internal Sella partitioned-RFO with analytic
     * GP Hessian-vector products for surrogate relaxation inside AtomicDimer.
     */
    KeyValuePair<bool> use_sella_internal = {"use_sella_internal", false};

    /**
     * A function defining the rotation step.
     */
    KeyValuePair<std::string> method_rot = {"method_rot", "none"};

    /**
     * A function defining the translation step.
     */
    KeyValuePair<std::string> method_trans = {"method_trans", "none"};

    /**
     * Parameters of the translation method (shape depends on 'method_trans').
     */
    KeyValuePair<double[2]> param_trans = {"param_trans", {0., 0.}};

    /**
     * Indicator if image 1 of the dimer is evaluted (1) or not (0) after each
     * relaxation phase in addition to the middle point of the dimer.
     */
    KeyValuePair<int> eval_image1 = {"eval_image1", 0};

    /**
     * Final convergence threshold for the midpoint force, compared with
     * forceNormForConvergence. Default norm is L2 of the full gradient
     * (convergence_force_norm = 0). Linf and per-atom max are selectable.
     */
    KeyValuePair<double> T_dimer = {"T_dimer", 0.};

    /**
     * Norm used for force convergence testing.
     * 0 = L2 norm (default, used in published results),
     * 1 = L-infinity norm (max absolute component, matches MATLAB reference),
     * 2 = max force on atom (max per-atom force magnitude).
     */
    KeyValuePair<int> convergence_force_norm = {"convergence_force_norm", 0};

    /**
     * Indicator if the initial rotations are performed without GP (1) or with
     * GP (0).
     */
    KeyValuePair<int> initrot_nogp = {"initrot_nogp", 0};

    /**
     * Convergence threshold for rotation angle in the initial rotations (the
     * dimer is not rotated when the estimated rotation angle is less than
     * this).
     */
    KeyValuePair<double> T_anglerot_init = {"T_anglerot_init", 0.};

    /**
     * Maximum number of initial rotations (0 if initial rotations skipped).
     */
    KeyValuePair<int> num_iter_initrot = {"num_iter_initrot", 0};

    /**
     * Convergence threshold for rotation angle during a relaxation phase.
     */
    KeyValuePair<double> T_anglerot_gp = {"T_anglerot_gp", 0.};

    /**
     * Maximum number of rotation iterations per translation during a relaxation
     * phase.
     */
    KeyValuePair<int> num_iter_rot_gp = {"num_iter_rot_gp", 0};

    /**
     * If this option is set on (> 0), the convergence threshold for a
     * relaxation phase is 1/'divisor_T_dimer_gp' of the smallest accurate
     * 'maxF_R' obtained so far, but not less than 1/10 of 'T_dimer' (otherwise
     * the GP convergence threshold is always 1/10 of 'T_dimer').
     */
    KeyValuePair<int> divisor_T_dimer_gp = {"divisor_T_dimer_gp", 0};

    /**
     * Maximum displacement of the middle point of the dimer from the nearest
     * observed data point (the relaxation phase is stopped if 'disp_max' is
     * reached).
     */
    KeyValuePair<double> disp_max = {"disp_max", 0.};

    /**
     * Limit for the ratio (< 1) of inter-atomic distances between image and its
     * "nearest" observed data point (the relaxation phase is stopped if
     * 'ratio_at_limit' is reached for any image).
     */
    KeyValuePair<double> ratio_at_limit = {"ratio_at_limit", 0.};

    /**
     * Number of outer iterations started from the initial location 'R_init'
     * (after that, each relaxation phase is started from the latest converged
     * dimer).
     */
    KeyValuePair<int> num_bigiter_initloc = {"num_bigiter_initloc", 0};

    /**
     * Number of outer iterations where the hyperparameter optimization is
     * started from values initialized based on the range of the current data
     * (after that, the optimization is started from the values of the previous
     * round).
     */
    KeyValuePair<int> num_bigiter_initparam = {"num_bigiter_initparam", 0};

    /**
     * Maximum number of outer iterations (new pairs of observations).
     */
    KeyValuePair<int> num_bigiter = {"num_bigiter", 0};

    /**
     * Maximum number of inner iterations (steps during a relaxation phase).
     */
    KeyValuePair<int> num_iter = {"num_iter", 0};

    /**
     * indicator if 'num_iter' is assumed to be much larger than required for
     * dimer convergence on accurate energy surface (if not, the next relaxation
     * phase is continued from the current path if 'num_iter' is reached).
     */
    KeyValuePair<int> islarge_num_iter = {"islarge_num_iter", 0};

    /**
     * Path to the data file required to continue from a cancelled run (empty if
     * started normally from the beginning).
     */
    KeyValuePair<std::string> load_file = {"load_file", "none"};

    /**
     * Path to the data file required to continue from a cancelled run (empty if
     * started normally from the beginning).
     */
    KeyValuePair<std::string> save_file = {"save_file", "none"};

    /* * --- FOR PRUNE * */
    /*
     * Activation
     */
    KeyValuePair<bool> use_prune = {"use_prune", false};

    /// Materialize the direct posterior's dense precision from its active
    /// Cholesky factor. No inverse is cached across objective evaluations.
    KeyValuePair<bool> use_precision = {"use_precision", false};

    /**
     * Number of values to keep before prune begins
     */
    KeyValuePair<int> start_prune_at = {"start_prune_at", 10};

    /**
     * Number of values drop
     */
    KeyValuePair<int> nprune_vals = {"nprune_vals", 3};

    /**
     * Threshold below which candidates will be dropped
     */
    KeyValuePair<double> prune_threshold = {"prune_threshold", 0.5};

    /* * --- FOR DEBUGGING * */
    KeyValuePair<std::string> debug_output_dir = {"debug_output_dir", "output"};
    KeyValuePair<std::string> debug_output_file_R = {"debug_output_file_R",
                                                     "position"};
    KeyValuePair<std::string> debug_output_file_E = {"debug_output_file_E",
                                                     "energy"};
    KeyValuePair<std::string> debug_output_file_G = {"debug_output_file_G",
                                                     "gradient"};
    KeyValuePair<std::string> debug_output_file_extension = {
        "debug_output_file_extension", "dat"};
    KeyValuePair<double> debug_offset_from_mid_point = {
        "debug_offset_from_mid_point", 3.};
    KeyValuePair<double> debug_dy = {"debug_dy", 0.1};
    KeyValuePair<double> debug_dz = {"debug_dz", 0.1};
    KeyValuePair<int> debug_level = {"debug_level", 0};

    KeyValuePair<std::string> pot_general = {"pot_general", "none"};
    KeyValuePair<std::string*> conf_info = {"conf_info", nullptr};
    KeyValuePair<std::string*> conf_info_inactive = {"conf_info_inactive",
                                                     nullptr};
    KeyValuePair<int> gp_nonperiodic = {"gp_nonperiodic", 0};

    KeyValuePair<double[9]> cell_dimensions = {
        "cell_dimensions", {0., 0., 0., 0., 0., 0., 0., 0., 0.}};
    /// Periodic axes a, b, c of cell_dimensions (nonzero is periodic). The
    /// GP takes the minimum image along the periodic axes only; the rows of
    /// the open ones are set to zero (see geometry::PairBox).
    KeyValuePair<int[3]> cell_periodic = {"cell_periodic", {1, 1, 1}};

    KeyValuePair<double> gp_sigma2 = {"gp_sigma2", 0.};
    KeyValuePair<double> jitter_sigma2 = {"jitter_sigma2", 0.};
    KeyValuePair<std::string> optimization_alg = {"optimization_alg",
                                                  "SCG_opt"};
    KeyValuePair<double> sigma2 = {"sigma2", 0.};
    KeyValuePair<double> magnSigma2 = {"magnSigma2", 0.};
    KeyValuePair<double> constSigma2 = {"constSigma2", 0.};
    KeyValuePair<bool> use_alpha_k_predict_mean = {"use_alpha_k_predict_mean",
                                                   true};
    KeyValuePair<bool> use_alpha_k_laplace_mean = {"use_alpha_k_laplace_mean",
                                                   true};
    KeyValuePair<double> laplace_skip_scg_threshold = {
        "laplace_skip_scg_threshold", 0.0};
    KeyValuePair<bool> use_training_geometry_handle = {
        "use_training_geometry_handle", true};
    KeyValuePair<bool> use_rigid_null_deflation = {"use_rigid_null_deflation",
                                                   false};
    KeyValuePair<bool> profile_predict_mean = {"profile_predict_mean", false};
    KeyValuePair<bool> profile_energy_split = {"profile_energy_split", false};
    KeyValuePair<bool> profile_gradient_split = {"profile_gradient_split",
                                                 false};
    KeyValuePair<bool> profile_dimer_times = {"profile_dimer_times", false};
    KeyValuePair<bool> log_training_geometry = {"log_training_geometry", false};
    KeyValuePair<bool> log_rank_block_cholesky = {"log_rank_block_cholesky",
                                                  false};
    KeyValuePair<int> scalapack_block_size = {"scalapack_block_size", 0};
    KeyValuePair<int> scalapack_nprow = {"scalapack_nprow", 0};
    KeyValuePair<std::string> cutlass_plugin_path = {"cutlass_plugin_path", ""};

    // Zero is not a sentinel. PriorSqrtt and PriorT divide by nu and s2,
    // and initialize rejects a non-positive value. initialize() copies this
    // (prior_mu, prior_nu, prior_s2) triple onto the Student-t magnitude,
    // Gaussian length-scale, and log-normal priors as their initial
    // parameters; data-bearing setHyperparameters() then overwrites
    // Student-t s2 with target_variance and Gaussian s2 with
    // seed_length_scale_^2 rather than keeping a single shared scale.
    KeyValuePair<double> prior_mu = {"prior_mu", 0.};
    KeyValuePair<double> prior_nu = {"prior_nu", 20.};
    KeyValuePair<double> prior_s2 = {"prior_s2", 1.};

    KeyValuePair<DistanceMetricType> es_dist_metric = {"es_dist_metric",
                                                       DistanceMetricType::EMD};
    KeyValuePair<double> es_threshold = {"es_threshold", 1.2};
    KeyValuePair<bool> es_use_adaptive_threshold = {"es_use_adaptive_threshold",
                                                    false};
    KeyValuePair<double> es_adaptive_A = {"es_adaptive_A", 1.3};
    KeyValuePair<double> es_adaptive_floor = {"es_adaptive_floor", 0.25};
    KeyValuePair<double> es_t_min = {"es_t_min", 0.15};
    KeyValuePair<double> es_delta_explore = {"es_delta_explore", 0.35};
    KeyValuePair<int> es_half_life = {"es_half_life", 50};

    KeyValuePair<DistanceMetricType> fps_metric = {"fps_metric",
                                                   DistanceMetricType::EMD};
    KeyValuePair<int> fps_history = {"fps_history", 5};

    KeyValuePair<double> rotation_removal_projection_threshold = {
        "rotation_removal_projection_threshold",
        std::numeric_limits<double>::infinity()};
    KeyValuePair<std::string> rot_opt = {"rot_opt", "lbfgs"};

    KeyValuePair<std::string> check_derivative = {"check_derivative", "false"};
    KeyValuePair<int> report_level = {"report_level", 1};
    KeyValuePair<int> max_iter = {"max_iter", 400};
    KeyValuePair<double> tolerance_func = {"tolerance_func", 1e-4};
    KeyValuePair<double> tolerance_sol = {"tolerance_sol", 1e-4};
    KeyValuePair<double> lambda_limit = {"lambda_limit", 1e20};
    KeyValuePair<double> lambda = {"lambda", 10.};
    KeyValuePair<std::string> curvature_mode = {"curvature_mode", "exact"};
    KeyValuePair<double> learning_rate = {"learning_rate", 0.8};
    KeyValuePair<double> learning_rate_decay = {"learning_rate_decay", 0.999};
    KeyValuePair<double> beta1 = {"beta1", 0.9};
    KeyValuePair<double> beta2 = {"beta2", 0.99};
    KeyValuePair<double> epsilon = {"epsilon", 1.0e-8};
    KeyValuePair<double> weight_decay = {"weight_decay", 0.0};
    KeyValuePair<bool> amsgrad = {"amsgrad", true};

    void print()
    {
        io::LogManager log_man;

        log_man << i_dist.key << " : " << i_dist.value << "\n";
        log_man << i_run.key << " : " << i_run.value << "\n";
        log_man << dist_sp.key << " : " << dist_sp.value[0] << " "
                << dist_sp.value[1] << " " << dist_sp.value[2] << " "
                << dist_sp.value[3] << "\n";
        log_man << actdist_fro.key << " : " << actdist_fro.value << "\n";
        log_man << dimer_sep.key << " : " << dimer_sep.value << "\n";
        log_man << use_sella_internal.key << " : " << use_sella_internal.value
                << "\n";
        log_man << method_rot.key << " : " << method_rot.value << "\n";
        log_man << method_trans.key << " : " << method_trans.value << "\n";
        log_man << param_trans.key << " : " << param_trans.value[0] << " "
                << param_trans.value[1] << "\n";
        log_man << eval_image1.key << " : " << eval_image1.value << "\n";
        log_man << T_dimer.key << " : " << T_dimer.value << "\n";
        log_man << initrot_nogp.key << " : " << initrot_nogp.value << "\n";
        log_man << T_anglerot_init.key << " : " << T_anglerot_init.value
                << "\n";
        log_man << num_iter_initrot.key << " : " << num_iter_initrot.value
                << "\n";
        log_man << T_anglerot_gp.key << " : " << T_anglerot_gp.value << "\n";
        log_man << num_iter_rot_gp.key << " : " << num_iter_rot_gp.value
                << "\n";
        log_man << divisor_T_dimer_gp.key << " : " << divisor_T_dimer_gp.value
                << "\n";
        log_man << disp_max.key << " : " << disp_max.value << "\n";
        log_man << ratio_at_limit.key << " : " << ratio_at_limit.value << "\n";
        log_man << num_bigiter.key << " : " << num_bigiter.value << "\n";
        log_man << num_iter.key << " : " << num_iter.value << "\n";
        log_man << islarge_num_iter.key << " : " << islarge_num_iter.value
                << "\n";
        log_man << load_file.key << " : " << load_file.value << "\n";
        log_man << save_file.key << " : " << save_file.value << "\n";

        log_man << debug_output_dir.key << " : " << debug_output_dir.value
                << "\n";
        log_man << debug_output_file_R.key << " : " << debug_output_file_R.value
                << "\n";
        log_man << debug_output_file_E.key << " : " << debug_output_file_E.value
                << "\n";
        log_man << debug_output_file_G.key << " : " << debug_output_file_G.value
                << "\n";
        log_man << debug_output_file_extension.key << " : "
                << debug_output_file_extension.value << "\n";
        log_man << debug_offset_from_mid_point.key << " : "
                << debug_offset_from_mid_point.value << "\n";
        log_man << debug_dy.key << " : " << debug_dy.value << "\n";
        log_man << debug_dz.key << " : " << debug_dz.value << "\n";
        log_man << debug_level.key << " : " << (int)debug_level.value << "\n";

        log_man << cell_dimensions.key << " : " << cell_dimensions.value[0]
                << " " << cell_dimensions.value[1] << " "
                << cell_dimensions.value[2] << " " << cell_dimensions.value[3]
                << " " << cell_dimensions.value[4] << " "
                << cell_dimensions.value[5] << " " << cell_dimensions.value[6]
                << " " << cell_dimensions.value[7] << " "
                << cell_dimensions.value[8] << "\n";

        log_man << use_precision.key << " : " << use_precision.value << "\n";
        log_man << gp_sigma2.key << " : " << gp_sigma2.value << "\n";
        log_man << jitter_sigma2.key << " : " << jitter_sigma2.value << "\n";
        log_man << optimization_alg.key << " : " << optimization_alg.value
                << "\n";

        log_man << sigma2.key << " : " << sigma2.value << "\n";
        log_man << magnSigma2.key << " : " << magnSigma2.value << "\n";
        log_man << constSigma2.key << " : " << constSigma2.value << "\n";
        log_man << use_alpha_k_predict_mean.key << " : "
                << use_alpha_k_predict_mean.value << "\n";
        log_man << use_alpha_k_laplace_mean.key << " : "
                << use_alpha_k_laplace_mean.value << "\n";
        log_man << laplace_skip_scg_threshold.key << " : "
                << laplace_skip_scg_threshold.value << "\n";
        log_man << use_training_geometry_handle.key << " : "
                << use_training_geometry_handle.value << "\n";
        log_man << profile_predict_mean.key << " : "
                << profile_predict_mean.value << "\n";
        log_man << profile_energy_split.key << " : "
                << profile_energy_split.value << "\n";
        log_man << profile_gradient_split.key << " : "
                << profile_gradient_split.value << "\n";
        log_man << profile_dimer_times.key << " : " << profile_dimer_times.value
                << "\n";
        log_man << log_training_geometry.key << " : "
                << log_training_geometry.value << "\n";
        log_man << log_rank_block_cholesky.key << " : "
                << log_rank_block_cholesky.value << "\n";
        log_man << scalapack_block_size.key << " : "
                << scalapack_block_size.value << "\n";
        log_man << scalapack_nprow.key << " : " << scalapack_nprow.value
                << "\n";
        log_man << cutlass_plugin_path.key << " : " << cutlass_plugin_path.value
                << "\n";

        log_man << prior_mu.key << " : " << prior_mu.value << "\n";
        log_man << prior_nu.key << " : " << prior_nu.value << "\n";
        log_man << prior_s2.key << " : " << prior_s2.value << "\n";

        log_man << check_derivative.key << " : " << check_derivative.value
                << "\n";
        log_man << report_level.key << " : " << report_level.value << "\n";
        log_man << max_iter.key << " : " << max_iter.value << "\n";
        log_man << tolerance_func.key << " : " << tolerance_func.value << "\n";
        log_man << tolerance_sol.key << " : " << tolerance_sol.value << "\n";
        log_man << lambda_limit.key << " : " << lambda_limit.value << "\n";
        log_man << lambda.key << " : " << lambda.value << "\n";
        log_man << curvature_mode.key << " : " << curvature_mode.value << "\n";

        log_man << start_prune_at.key << " : " << start_prune_at.value << "\n";
        log_man << nprune_vals.key << " : " << nprune_vals.value << "\n";
        log_man << prune_threshold.key << " : " << prune_threshold.value
                << "\n";
        log_man << use_rigid_null_deflation.key << " : "
                << use_rigid_null_deflation.value << "\n";
    }
};

/**
 * @brief Structure of atoms positions and types.
 */
struct AtomsPositionAndType {
    Coord positions;
    FieldMatrixIdx type;

    void resize(const Index_t num_atoms)
    {
        const Eigen::Index n_atoms = static_cast<Eigen::Index>(num_atoms);
        if (n_atoms < 0 ||
            n_atoms > (std::numeric_limits<Eigen::Index>::max() / 3)) {
            throw std::invalid_argument(
                "AtomsPositionAndType::resize atom count overflows");
        }
        positions.resize(1, n_atoms * 3);
        positions.setZero();
        type.resize(1, n_atoms);
        type.setZero();
    }

    void clear()
    {
        positions.resize(0, 0);
        type.resize(0, 0);
    }
};

/**
 * @brief Stores configurations of all atoms in the system.
 */
struct AtomsConfiguration {
    Coord positions;          //!< Positions of all atoms in the system
    FieldMatrixU8 is_frozen;  //!< Indicates whether atom is frozen or not
    FieldMatrixIdx id;        //!< ID of each atom (we do not use it)
    FieldMatrixi atomicNrs;   //!< Atomic Number of each atom
    Eigen::VectorXd
        atomic_masses;    //!< Per-atom input masses; empty selects unit masses
    FieldMatrixIdx type;  //!< Type of each atom

    AtomsPositionAndType atoms_froz_active;  //!< Info on active frozen atoms
    AtomsPositionAndType
        atoms_froz_inactive;         //!< Info on inactive frozen atoms
    AtomsPositionAndType atoms_mov;  //!< Info on moving atoms

    FieldMatrixi
        pairtype;  //!< Pairtype indices for pairs of  atomtypes (n_at x n_at).
                   //!< Active pairtypes are indexed as 0,1,2,...,n_pt-1.
                   //!< Inactive pairtypes are given index -1.
    Index_t n_pt = 0;  //!< Number of active pairtypes
    //!< Base pair type of every pair type when the pair types refine a
    //!< coarser typing (environment sub-types of the element-and-role
    //!< types); empty when every pair type stands on its own.
    std::vector<Index_t> pair_type_parent;
    Index_t n_base_pt = 0;  //!< Number of base pair types (0: none)

    //!< ASE-style 3x3 cell, row-major lattice vectors a, b, c. All
    //!< zeros is an isolated molecule: Sexpat pair vectors stay on
    //!< the Cartesian difference. A nonzero cell wraps through the
    //!< LODE minimage mi_* ABI.
    double cell[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};

    //!< Zero retains the unbounded inverse-distance kernel. Positive values
    //!< use a C2 switching shell; zero width selects min(1 A, cutoff / 5).
    double pair_cutoff = 0.0;
    double pair_cutoff_width = 0.0;

    //!< Active-frozen-set policy (config options; default monotonic radius).
    //!< evict_frozen returns active atoms that leave actdist_fro to the
    //!< inactive set (non-monotonic radius window). nn_frozen, when > 0, keeps
    //!< the nn_frozen frozen atoms nearest the moving atoms (a fixed-size set)
    //!< and takes precedence over the radius rule.
    bool evict_frozen = false;
    Index_t nn_frozen = 0;
    //!< Default policy: after the initial radius activation, fix the active set
    //!< at that size and maintain it with the nearest-neighbour rule (seeds
    //!< nn_frozen from the radius-activated count). Set false for the pure
    //!< radius rule (monotonic, or eviction when evict_frozen). No effect when
    //!< there are no frozen atoms (the count is zero) or nn_frozen/evict_frozen
    //!< are set explicitly.
    bool nn_auto = true;

    /**
     * @brief Seed the fixed-N nearest-neighbour set from the current active
     * (radius-activated) frozen count. Call once after the initial radius
     * activation. No-op unless nn_auto is set and neither an explicit
     * nn_frozen nor eviction was requested, and when there are no active
     * frozen atoms (molecular systems).
     */
    void seedNearestNeighbourFromActive()
    {
        if (nn_auto && nn_frozen == 0 && !evict_frozen) {
            const Index_t n =
                static_cast<Index_t>(atoms_froz_active.positions.cols() / 3);
            if (n > 0) nn_frozen = n;
        }
    }

    /**
     * @brief Extract data from a 5-column \e field.
     */
    void assignFromField(const FieldMatrixd& field)
    {
#ifndef NDEBUG
        assertMsg(field.size() != 0, "The reference field cannot be empty!");
        assertMsg(field.cols() >= 5,
                  "The reference field should have 5 or more columns!");
#endif
        if (field.rows() > 0 && field.cols() < 5) {
            throw std::invalid_argument(
                "AtomsConfiguration::assignFromField requires 5 columns");
        }

        const auto non_finite = [](double value) {
            return !(value <= std::numeric_limits<double>::max() &&
                     value >= -std::numeric_limits<double>::max());
        };
        const Eigen::Index n_atoms = field.rows();
        constexpr double kExactInt = 9007199254740992.0;
        double id_lo = static_cast<double>(std::numeric_limits<Index_t>::min());
        double id_hi = static_cast<double>(std::numeric_limits<Index_t>::max());
        if (id_lo < -kExactInt) id_lo = -kExactInt;
        if (id_hi > kExactInt) id_hi = kExactInt;
        for (Eigen::Index i = 0; i < n_atoms; ++i) {
            for (Eigen::Index j = 0; j < 3; ++j) {
                if (non_finite(field(i, j))) {
                    throw std::invalid_argument(
                        "AtomsConfiguration::assignFromField non-finite "
                        "coordinate");
                }
            }
            if (non_finite(field(i, 3))) {
                throw std::invalid_argument(
                    "AtomsConfiguration::assignFromField non-finite freeze "
                    "flag");
            }
            const double raw_id = field(i, 4);
            if (non_finite(raw_id) || raw_id < id_lo || raw_id > id_hi) {
                throw std::invalid_argument(
                    "AtomsConfiguration::assignFromField atom id out of range");
            }
        }

        Eigen::Index counter = 0;
        positions.resize(1, 3 * n_atoms);
        positions.setZero();
        is_frozen.resize(1, n_atoms);
        is_frozen.setZero();
        id.resize(1, n_atoms);
        id.setZero();

        for (Eigen::Index i = 0; i < n_atoms; ++i) {
            for (Eigen::Index j = 0; j < 3; ++j)
                *(positions.data() + counter++) = field(i, j);
            if (field(i, 3) == 0)
                *(is_frozen.data() + i) = MOVING_ATOM;
            else
                *(is_frozen.data() + i) = FROZEN_ATOM;
            *(id.data() + i) = static_cast<Index_t>(field(i, 4));
        }

        atoms_froz_active.clear();
        atoms_froz_inactive.clear();
        atoms_mov.clear();
        if (atomicNrs.size() != 0 && atomicNrs.size() != n_atoms)
            atomicNrs.resize(0, 0);
        if (type.size() != 0 && type.size() != n_atoms) type.resize(0, 0);
        if (atomic_masses.size() != 0 && atomic_masses.size() != n_atoms)
            atomic_masses.resize(0);
        if (n_atoms == 0 || pairtype.rows() != n_atoms ||
            pairtype.cols() != n_atoms) {
            pairtype.resize(0, 0);
            n_pt = 0;
            pair_type_parent.clear();
            n_base_pt = 0;
        }
    }

    void clear()
    {
        positions.resize(0, 0);
        is_frozen.resize(0, 0);
        id.resize(0, 0);
        atomicNrs.resize(0, 0);
        atomic_masses.resize(0);
        type.resize(0, 0);
        atoms_froz_active.clear();
        atoms_froz_inactive.clear();
        atoms_mov.clear();
        pairtype.resize(0, 0);
        n_pt = 0;
        pair_type_parent.clear();
        n_base_pt = 0;
        for (int i = 0; i < 9; ++i)
            cell[i] = 0.0;
        pair_cutoff = 0.0;
        pair_cutoff_width = 0.0;
    }

    void clearDistribution()
    {
        atoms_froz_active.clear();
        atoms_froz_inactive.clear();
        atoms_mov.clear();
        pairtype.resize(0, 0);
        n_pt = 0;
        pair_type_parent.clear();
        n_base_pt = 0;
    }

    void copy(const AtomsConfiguration& other)
    {
        *this = other;
    }

    Index_t countMovingAtoms()
    {
        Index_t count = 0;
        for (Eigen::Index i = 0; i < is_frozen.size(); ++i) {
            if (*(is_frozen.data() + i) == MOVING_ATOM) ++count;
        }
        return count;
    }
};

/**
 * @brief Structure with information for the LBFGS method.
 */
struct LBFGSInfo {
    /// A copied history starts an independent sphere solve when written.
    std::shared_ptr<dimer::SphereRotation> sphere_rotation;

    Index_t num_cg_iter = 0;     //!< Maximum number of conjugate gradient
                                 //!< iterations before resetting the
                                 //!< conjugate directions
    Index_t num_lbfgs_iter = 0;  //!< Maximum number of previous LBFGS
                                 //!< iterations kept in memory

    void clear()
    {
        sphere_rotation.reset();
        num_cg_iter = 0;
        num_lbfgs_iter = 0;
    }

    // For debugging
    void print()
    {
        io::LogManager log_man;

        log_man << "num_cg_iter: " << num_cg_iter << "\n";
        log_man << "num_lbfgs_iter: " << num_lbfgs_iter << "\n";
    }
};

/**
 * @brief Structure of translation parameters
 */
struct TransitionParameters {
    double step_length = 0.;
    double max_step_length = 0.;
    double rotrem_thresh = 0.;
};

/**
 * @brief Stores stop criteria for dimer method (e.g. LBFGS).
 */
struct StopCriteriaForDimer {
    double force = 0.;
    double angle_rotation = 0.;

    void clear()
    {
        force = angle_rotation = 0.;
    }
};

/**
 * @brief Measured positions, energies and energy gradients.
 *
 * Each training row describes one geometry. R and G have n rows and
 * three columns per moving atom (x0, y0, z0, x1, ...). R is in angstroms,
 * E holds n energies in eV as a column or row vector, and G is dE/dR in
 * eV per angstrom. Negate forces once when constructing G.
 *
 * For two atoms 1.5 angstroms apart on the x axis, R(i, 3) is the second
 * atom's x position. A force of -1 along that axis gives G(i, 3) = 1.
 */
struct Observation {
    Coord R;
    FieldMatrixd E;
    Coord G;

    void clear()
    {
        R.resize(0, 0);
        E.resize(0, 0);
        G.resize(0, 0);
    }

    /// @brief Check for one scalar energy and a gradient per geometry.
    /// The coordinates may be stored separately from the surface results.
    [[nodiscard]] bool hasSurfaceShape(Eigen::Index rows,
                                       Eigen::Index dof) const
    {
        return E.size() == rows && (E.rows() == 1 || E.cols() == 1) &&
               G.rows() == rows && G.cols() == dof;
    }

    /// @brief Remove one geometry and its aligned surface data in order.
    void eraseRow(Eigen::Index row)
    {
        const Eigen::Index n = R.rows();
        if (row < 0 || row >= n) return;
        if (!hasSurfaceShape(n, R.cols()))
            throw std::logic_error(
                "observation row erase requires aligned energy and gradient");
        const Eigen::Index tail = n - 1 - row;
        const auto erase = [&](auto& matrix) {
            if (tail > 0)
                matrix.middleRows(row, tail) = matrix.bottomRows(tail).eval();
            matrix.conservativeResize(n - 1, Eigen::NoChange);
        };
        erase(R);
        erase(G);
        if (E.cols() == 1) {
            erase(E);
        } else {
            if (tail > 0) E.middleCols(row, tail) = E.rightCols(tail).eval();
            E.conservativeResize(Eigen::NoChange, n - 1);
        }
    }

    /// Energies are one row or one column. When either side is a row, the
    /// energies are joined in storage order and keep the orientation stored
    /// here; stacking a row under a column would write past the block.
    void append(const Observation& other)
    {
        if (this == &other) {
            const Observation copy = *this;
            append(copy);
            return;
        }
        const bool vectors = (E.rows() == 1 || E.cols() == 1) &&
                             (other.E.rows() == 1 || other.E.cols() == 1);
        const bool join_vector = E.size() > 0 && other.E.size() > 0 &&
                                 vectors &&
                                 (E.cols() > 1 || other.E.cols() > 1);
        if (!join_vector && E.size() > 0 && other.E.rows() > 0 &&
            E.cols() != other.E.cols()) {
            throw std::invalid_argument(
                "Observation::append requires energies of matching width");
        }
        gpr::field::appendRows(R, other.R);
        if (join_vector) {
            const Eigen::Index n = E.size();
            const Eigen::Index k = other.E.size();
            FieldMatrixd joined =
                E.cols() > 1 ? FieldMatrixd(1, n + k) : FieldMatrixd(n + k, 1);
            std::copy_n(E.data(), n, joined.data());
            std::copy_n(other.E.data(), k, joined.data() + n);
            E = std::move(joined);
        } else {
            gpr::field::appendRows(E, other.E);
        }
        gpr::field::appendRows(G, other.G);
    }

    void resizeToMatch(const Observation& other, const Index_t num_rows)
    {
        const Eigen::Index rows = static_cast<Eigen::Index>(num_rows);
        if (rows < 0) {
            throw std::invalid_argument(
                "Observation::resizeToMatch negative row count");
        }
        R.resize(rows, other.R.cols());
        R.setZero();
        // A 1 x N energy, N > 1, is N scalar energies in storage order.
        if (other.E.rows() == 1 && other.E.cols() > 1)
            E.resize(rows, 1);
        else
            E.resize(rows, other.E.cols());
        E.setZero();
        G.resize(rows, other.G.cols());
        G.setZero();
    }

    void copyRow(const Index_t dest_row_idx, const Observation& other,
                 const Index_t src_row_idx)
    {
        const Eigen::Index dest = static_cast<Eigen::Index>(dest_row_idx);
        const Eigen::Index src = static_cast<Eigen::Index>(src_row_idx);
        if (dest < 0 || src < 0 || dest >= R.rows() || src >= other.R.rows() ||
            dest >= G.rows() || src >= other.G.rows() ||
            R.cols() != other.R.cols() || G.cols() != other.G.cols()) {
            throw std::invalid_argument(
                "Observation::copyRow index or width mismatch");
        }
        const bool src_row = other.E.rows() == 1 && other.E.cols() > 1;
        const bool dst_row = E.rows() == 1 && E.cols() > 1;
        if (src_row || dst_row) {
            if (src_row) {
                if (src >= other.E.cols()) {
                    throw std::out_of_range(
                        "Observation::copyRow energy index");
                }
            } else if (other.E.cols() != 1 || src >= other.E.rows()) {
                throw std::invalid_argument(
                    "Observation::copyRow energy layout mismatch");
            }
            if (dst_row) {
                if (dest >= E.cols()) {
                    throw std::out_of_range(
                        "Observation::copyRow energy index");
                }
            } else if (E.cols() != 1 || dest >= E.rows()) {
                throw std::invalid_argument(
                    "Observation::copyRow energy layout mismatch");
            }
            const double value = src_row ? other.E(0, src) : other.E(src, 0);
            R.row(dest) = other.R.row(src);
            E(dst_row ? 0 : dest, dst_row ? dest : 0) = value;
            G.row(dest) = other.G.row(src);
            return;
        }
        if (dest >= E.rows() || src >= other.E.rows() ||
            E.cols() != other.E.cols()) {
            throw std::invalid_argument(
                "Observation::copyRow energy shape mismatch");
        }
        R.row(dest) = other.R.row(src);
        E.row(dest) = other.E.row(src);
        G.row(dest) = other.G.row(src);
    }

    // for debugging
    void printSizes()
    {
        io::LogManager log_man;

        log_man << "R size: " << R.size() << "\n";
        log_man << "R (rows, cols): " << R.rows() << " " << R.cols() << "\n\n";

        log_man << "E size: " << E.size() << "\n";
        log_man << "E (rows, cols): " << E.rows() << " " << E.cols() << "\n\n";

        log_man << "G size: " << G.size() << "\n";
        log_man << "G (rows, cols): " << G.rows() << " " << G.cols() << "\n\n";
    }
};

/**
 * @brief A structure with information used to write the energy surface to a
 * file.
 */
struct EnergySurfaceOutputInfo {
    std::string out_dir = "output";
    std::string file_name_R = "position";
    std::string file_name_E = "energy";
    std::string file_name_G = "gradient";
    std::string file_extension = "dat";
    double offset = 3.;
    double dy = 0.1;
    double dz = 0.1;
    uint8_t debug_level = DEBUG_L0;
};

} /* namespace gpr */

#endif /* STRUCTURES_STRUCTURES_H_ */
