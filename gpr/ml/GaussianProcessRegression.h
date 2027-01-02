// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * GaussianProcessRegression.h
 *
 *  Created on: 3 Nov 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ML_GAUSSIANPROCESSREGRESSION_H_
#define GPR_ML_GAUSSIANPROCESSREGRESSION_H_

#include <rgmin.h>

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../data_types/EigenHelpers.h"
#include "../../managers/io/LogManager.h"
#include "../../structures/Structures.h"
#include "../covariance_functions/ConstantCF.h"
#include "../covariance_functions/SexpatCF.h"
#include "../observation_models/LikGaussian.h"
#include "../prior/MorsePriorMean.h"
#include "../prior/PopulationPrior.h"
#include "../prior/ZBLPriorMean.h"
#include "BayesianModelAveraging.h"  // for BMAPrediction (out-param of runBMAGrid)
#include "ModeRefitPolicy.h"
#include "ObservationAcquisition.h"
#include "PhaseTimers.h"
#include "RFFFeatureSelection.h"
#include "RFFModel.h"  // RFFModel for the layered RFF predict path
#include "RgminAbi.h"
#include "gp/PairLocalKernel.h"
#include "gp/RigidNullDeflation.h"
#include "gpr/Enums.h"
#include "gpr/PublicLayout.h"
#include "gpr/linalg/BackendContext.h"
#include "gpr/linalg/SafeMath.h"
#include "gpr/linalg/linop/CovarianceSolver.h"
#include "laplace/PsisLaplace.h"       // for PsisLaplaceOptions (POD)
#include "laplace/SliceSampler.h"      // for SliceSamplerOptions (POD)
#include "laplace/SteinVariational.h"  // for SteinVariationalConfig (POD)

namespace funcmin {
struct MapObjectiveConfig;
}

namespace gpr {
namespace detail {
template <class Inner>
struct TiedLengthScaleObjective;
}
namespace linalg {
class KernelInverse;
class KokkosFactor;
class KokkosMolecularPosterior;
}  // namespace linalg
class AtomicInducingPosterior;
class KernelOperator;
class LaplaceINLA;  // out-param of fitLaplaceFromScratch (impl in cpp)
namespace laplace {
class SteinVariational;  // out-param of fitSVGDFromScratch (impl in cpp)
}  // namespace laplace
}  // namespace gpr
#include "gpr/ml/PermutationUtils.h"
#include "gpr/ml/gp/StableBasis.h"  // HS-SVD eigen-form solver backend (#87)

namespace gpr {

namespace tests {
class GaussianProcessRegressionTest;
}

namespace priors {
class PotentialPriorMean;
}

namespace laplace {
class SteinVariational;  // fwd
}

// Per-outer-iter training-kernel geometry handle. The SCG hyperparameter
// sweep populates it once through prepareTrainingKernelGeometry and consults
// it from evaluateTrainingCovarianceMatrix to skip repeated dist_at +
// per-pair derivative work. Each entry stores a SexpatCF cross-block geometry
// at unit lengthscale; the apply step multiplies by magnSigma2 *
// exp(-0.5 * inv_l^2 * ...) with the current theta.
/// Factored training geometry: the inverse-distance features Q (n_conf x
/// d_feat) and their Jacobian per coordinate dimension J[d] (n_conf x
/// d_feat). Every derivative block of the pair-type distance
/// d_pt(i,j) = sum_{f in pt} (Q(i,f) - Q(j,f))^2 is a sum of separable terms
/// in (i,j):
///   d12 = -2 J_n[:,F] J_m[:,F]^T,
///   d1  =  2 c_n 1^T - 2 J_n[:,F] Q[:,F]^T,   c_n(i) = sum_f J_n(i,f) Q(i,f),
///   d2  =  2 1 c_m^T - 2 Q[:,F] J_m[:,F]^T,
/// so a block is three small matrix products of rank at most the number of
/// force rows plus one instead of a
/// walk over atom pairs, and the factors are O(n_conf d_feat D) in memory.
struct FactoredTrainingGeometry {
    EigenMatrix Q;               ///< n_conf x d_feat
    std::vector<EigenMatrix> J;  ///< per dimension, n_conf x d_feat
    std::vector<std::vector<Index_t>> features_by_pt;
    Index_t n_pt = 0;
    bool valid = false;
};

/// A fallback block consumer initializes the dense Jacobians once. Pair-local
/// assembly uses its compact geometry without allocating these factors.
struct LazyFactoredTrainingGeometry {
    LazyFactoredTrainingGeometry(const AtomsConfiguration& conf,
                                 const FieldMatrixd& rows, double radius = 0.0)
        : configuration(conf), coordinates(rows), far_field_radius(radius)
    {
    }
    AtomsConfiguration configuration;
    FieldMatrixd coordinates;
    double far_field_radius = 0.0;
    std::once_flag initialize;
    FactoredTrainingGeometry factors;
};

[[nodiscard]] bool buildFactoredTrainingGeometry(
    const AtomsConfiguration& conf_info, const FieldMatrixd& x_loc,
    FactoredTrainingGeometry& out, double far_field_radius = 0.0);

/// Rebuild one block's d1/d2/d12 fields from the factors, in the layout
/// and sign convention of SexpatCF::buildCrossBlockDerivativesOnly.
[[nodiscard]] bool buildCrossBlockDerivativesFactored(
    const FactoredTrainingGeometry& factors, Index_t block_n, Index_t block_m,
    uint8_t derivative_options, SexpatCF::CrossBlockGeometry& out);

struct TrainingKernelGeometryBlock {
    // Block coordinates in (block_n, block_m) -- the derivative-dim
    // indices that applyCovarianceFunction walks. block_n == block_m == 0
    // is the function-value Kff block; block_n != 0 or block_m != 0 are
    // derivative blocks.
    Index_t block_n = 0;
    Index_t block_m = 0;
    // (0, D1, D1|D2|D12) per evaluateCrossBlockGeometry contract.
    uint8_t derivative_options = 0;
    SexpatCF::CrossBlockGeometry geometry;
};

// Per-rank owned-subset slice of the training-kernel geometry. At np=1 this
// is the full geometry (owned_obs_rows == owned_obs_cols == all observations);
// at np>1 the per-rank slice is sized to the rank's BLACS-grid-assigned
// observation subset. The permuted distributed gradient walk in
// calculateGradientWithCovFunc consumes one of these per rank instead of
// the full geometry, so the dK-from-geometry dispatch fires at every
// process count.
struct TrainingKernelGeometrySubset {
    // (rows, cols) shape: rows from this rank's owned_obs_rows, cols from
    // owned_obs_cols. May differ across ranks at np>1.
    std::vector<TrainingKernelGeometryBlock> blocks;
    std::vector<FieldMatrixd> shared_distance_neg_per_pt;
    std::map<std::pair<Index_t, Index_t>, std::size_t> block_index_by_nm;
    Index_t n_rows = 0;
    Index_t n_cols = 0;
    bool valid = false;
    void clear()
    {
        blocks.clear();
        shared_distance_neg_per_pt.clear();
        block_index_by_nm.clear();
        n_rows = 0;
        n_cols = 0;
        valid = false;
    }
    [[nodiscard]] const TrainingKernelGeometryBlock* find(Index_t block_n,
                                                          Index_t block_m) const
    {
        auto it = block_index_by_nm.find({block_n, block_m});
        if (it == block_index_by_nm.end()) return nullptr;
        return &blocks[it->second];
    }
};

struct TrainingKernelGeometry {
    std::vector<TrainingKernelGeometryBlock> blocks;
    /// Channel blocks carry the same Cartesian positions.
    bool shared_coordinates = true;
    // Shared per-pairtype distance tensor at unit lengthscale (negated,
    // matching the sign convention of buildCrossBlockGeometry). Stored
    // once when channel blocks share Cartesian positions. Their geometry
    // omits distance and WithSharedKernel reads this tensor. With distinct
    // channel positions this tensor belongs to the energy block; streamed
    // derivative blocks carry their own distance while being evaluated.
    std::vector<FieldMatrixd> shared_distance_neg_per_pt;
    Eigen::VectorXd uDdim;
    Index_t num_repetitive_indices = 0;
    Eigen::Index n = 0;  // training-cov dimension (== x.rows())
    bool valid = false;
    // Index from (block_n, block_m) to the position in .blocks. Built once
    // by prepareTrainingKernelGeometry and consumed by the gradient block
    // walk to look up cached geometry without linear scan.
    std::map<std::pair<Index_t, Index_t>, std::size_t> block_index_by_nm;
    // Number of pairtypes (== shared_distance_neg_per_pt.size() when valid).
    // Cached for the dK builders that need the per-pairtype derivative
    // tensors but receive only the shared distance + kernel.
    Index_t n_pairtypes = 0;
    std::size_t derivative_geometry_build_calls_for_testing = 0;
    mutable std::size_t gradient_live_geometry_builds_for_testing = 0;
    mutable std::size_t directional_geometry_blocks_for_testing = 0;
    // Per-rank owned-subset slices for the permuted distributed gradient
    // walk. At np=1 owned == full so .rows_cols == this->blocks; at np>1
    // each rank's subset is distinct. The transpose-shape slice
    // (.cols_rows) covers the calls in the permuted walk that swap row /
    // col arguments (e.g. (df_cols, ff_rows) for the (0, uDdim[n]) block).
    TrainingKernelGeometrySubset rows_cols;  // shape (owned_rows, owned_cols)
    TrainingKernelGeometrySubset cols_rows;  // shape (owned_cols, owned_rows)
    bool has_per_rank_subset = false;
    /// Streamed geometry: the per-block derivative tensors (three
    /// per-pair-type n_conf x n_conf fields for each of the (1+D)(2+D)/2
    /// blocks) are not cached; each consumer rebuilds a block's tensors
    /// from the stored per-dimension coordinate blocks as it walks the
    /// blocks. Chosen for distinct channel positions or when the cache
    /// would not fit the available memory
    /// (16_h2po4_anion: 15 GB at 225 rows and 22 dof, the OOM killer at
    /// 300); costs one geometry build per assembly instead of one per
    /// prepare.
    bool streamed = false;
    std::vector<FieldMatrixd> x_loc_by_dim;  ///< indexed by dimension value
    FactoredTrainingGeometry factors;        ///< streamed blocks come from here
    std::shared_ptr<LazyFactoredTrainingGeometry> lazy_factors;
    /// Pair-local tiles: the joint covariance and its hyperparameter
    /// contractions per configuration pair, the assembly and gradient of
    /// choice whenever it is valid.
    pairlocal::Geometry pair_local;
    void clear()
    {
        streamed = false;
        shared_coordinates = true;
        x_loc_by_dim.clear();
        factors = FactoredTrainingGeometry{};
        lazy_factors.reset();
        pair_local = pairlocal::Geometry{};
        blocks.clear();
        shared_distance_neg_per_pt.clear();
        uDdim.resize(0);
        num_repetitive_indices = 0;
        n = 0;
        valid = false;
        block_index_by_nm.clear();
        n_pairtypes = 0;
        derivative_geometry_build_calls_for_testing = 0;
        gradient_live_geometry_builds_for_testing = 0;
        directional_geometry_blocks_for_testing = 0;
        rows_cols.clear();
        cols_rows.clear();
        has_per_rank_subset = false;
    }
    [[nodiscard]] const TrainingKernelGeometryBlock* find(Index_t block_n,
                                                          Index_t block_m) const
    {
        auto it = block_index_by_nm.find({block_n, block_m});
        if (it == block_index_by_nm.end()) return nullptr;
        return &blocks[it->second];
    }
};

/// The derivative tensors of one geometry block: the cached copy, or, for a
/// streamed geometry, a rebuild into `scratch` from the stored coordinate
/// blocks. Returns nullptr when the block cannot be built.
[[nodiscard]] const SexpatCF::CrossBlockGeometry* resolveTrainingBlockGeometry(
    const SexpatCF& covariance, const TrainingKernelGeometry& geom,
    const TrainingKernelGeometryBlock& block,
    SexpatCF::CrossBlockGeometry& scratch);

/// Lower edge of the feasible kernel length-scale domain for the MAP
/// projection in optimize(). Two floors compose: a numerical collapse
/// guard relative to the data diameter, and an absolute caller-set
/// resolution floor (the dimer sets its finite-difference stencil
/// diameter on its self-owned GP). A length scale below the sampling
/// resolution fits sub-stencil noise as signal: the kernel degenerates
/// into a delta comb whose relaxation endpoints scatter into
/// EMD-distinct probes. The resolution floor guards against
/// sub-resolution collapse only: when the training data spans less
/// than the stencil (the two-row bootstrap), it is capped at the data
/// diameter so the projection never forbids fits at the scale of the
/// data itself. A chain-spacing floor (diameter/(n_images-1)) is
/// deliberately NOT part of this domain: forcing the NEB session GP
/// above chain spacing over-smooths the surrogate and moves the
/// converged saddle (Baker14 anchor: 2.36819 eV at free length scales,
/// 3.7772 eV with the chain bound; single-node A/B at 31b415ab).
[[nodiscard]] inline double lengthscaleProjectionFloor(double max_pair_distance,
                                                       double absolute_floor)
{
    double floor = std::max(1.0e-6, max_pair_distance * 1.0e-3);
    if (std::isfinite(absolute_floor) && absolute_floor > 0.0 &&
        std::isfinite(max_pair_distance) && max_pair_distance > 0.0) {
        floor = std::max(floor, std::min(absolute_floor, max_pair_distance));
    }
    return floor;
}

/**
 * @brief Gaussian Process Regression algorithm.
 */
/// Which statistic of the residual training energies is the constant prior
/// mean the posterior reverts to away from the data.
enum class PriorMeanStatistic { Mean, Maximum };

/// Cartesian action of the HS-SVD Hermite weights on \p directions.
/// Equal-and-opposite energy weights cancel; the result is within one
/// ulp of the cancelled weight scale of the exact residual.
[[nodiscard]] Eigen::MatrixXd hssvdHermiteCartesianAction(
    const Eigen::MatrixXd& jacobian, const Eigen::MatrixXd& residuals,
    const Eigen::MatrixXd& force_weights,
    const Eigen::VectorXd& energy_kernel_weights,
    const Eigen::VectorXd& force_kernel_weights,
    const Eigen::VectorXd& force_residual_dots, double energy_kernel_weight_sum,
    double force_kernel_residual_dot_sum, const Eigen::MatrixXd& directions);

class GaussianProcessRegression {
public:
    struct ProfileSplitTotals {
        std::size_t energy_calls = 0;
        double energy_covariance_seconds = 0.0;
        double energy_factor_seconds = 0.0;
        double energy_posterior_seconds = 0.0;
        std::size_t gradient_calls = 0;
        double gradient_alpha_seconds = 0.0;
        double gradient_inverse_seconds = 0.0;
        double gradient_const_seconds = 0.0;
        double gradient_sexpat_seconds = 0.0;
    };

    /// Result of a prior-free negative log marginal-likelihood fit.
    struct MarginalLikelihoodReport {
        double objective = std::numeric_limits<double>::quiet_NaN();
        double log_determinant = std::numeric_limits<double>::quiet_NaN();
        double quadratic = std::numeric_limits<double>::quiet_NaN();
        double signal_variance = std::numeric_limits<double>::quiet_NaN();
        double noise_variance = std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXd length_scales;
        /// Optimizer iterations summed over the first pass and the restart.
        int iterations = 0;
        int optimizer_restarts = 0;
    };

    /// Componentwise held-out force calibration in physical units.
    struct ForceCalibrationReport {
        std::size_t components = 0;
        double nominal_probability = std::numeric_limits<double>::quiet_NaN();
        double empirical_coverage = std::numeric_limits<double>::quiet_NaN();
        double calibrated_coverage = std::numeric_limits<double>::quiet_NaN();
        double posterior_variance_scale =
            std::numeric_limits<double>::quiet_NaN();
        double calibration_scale = std::numeric_limits<double>::quiet_NaN();
        double mean_standardized_residual =
            std::numeric_limits<double>::quiet_NaN();
        double rms_standardized_residual =
            std::numeric_limits<double>::quiet_NaN();
        double mean_log_predictive_density =
            std::numeric_limits<double>::quiet_NaN();
    };

    /// Closed-form GP leave-one-out residual calibration (Rasmussen &
    /// Williams 2006, sec. 5.4.2, eqs. 5.10--5.12).
    struct LeaveOneOutCalibrationReport {
        std::size_t components = 0;
        double nominal_probability = std::numeric_limits<double>::quiet_NaN();
        double empirical_coverage = std::numeric_limits<double>::quiet_NaN();
        double calibrated_coverage = std::numeric_limits<double>::quiet_NaN();
        double calibration_scale = std::numeric_limits<double>::quiet_NaN();
        double mean_standardized_residual =
            std::numeric_limits<double>::quiet_NaN();
        double rms_standardized_residual =
            std::numeric_limits<double>::quiet_NaN();
        double mean_log_predictive_density =
            std::numeric_limits<double>::quiet_NaN();
    };

    GaussianProcessRegression();
    explicit GaussianProcessRegression(
        std::shared_ptr<const linalg::MpiCommunicator> communication);
    virtual ~GaussianProcessRegression();

    [[nodiscard]] linalg::MpiContext mpiContext() const
    {
        return backend().mpi();
    }

    /// Solve the training covariance with RHS and result in factor order.
    /// Callers supplying derivative matrices use
    /// symmetricMatrixInTrainingFactorLayout.
    [[nodiscard]] Eigen::VectorXd solveTrainingCovarianceInFactorLayout(
        const Eigen::VectorXd& rhs) const;

    /**
     * @brief Initialize GPR class.
     *
     * @param conf_info Information about the configurations necessary for the
     * GPR model
     * @param parameters Structure of parameters
     */
    void initialize(const InputParameters& parameters,
                    const AtomsConfiguration& conf_info);
    [[nodiscard]] bool initialized() const noexcept
    {
        return initialized_;
    }

    void setConditionedHessian(const Eigen::VectorXd& point,
                               const Eigen::MatrixXd& hessian);
    void clearConditionedHessians() noexcept;
    [[nodiscard]] bool findConditionedHessian(
        const Eigen::VectorXd& point, Eigen::MatrixXd& hessian_out) const;

    /// Select a coherent GP model family.
    ///
    /// CHEMGP / GPRD_ZBL restore classic joint energy-force configurations as
    /// indivisible bundles (dense NLML, raw targets, classic Sexpat prior).
    /// GPRD_ZBL matches the published gpridge dimer path vendored in
    /// gprd_zbl; EXTENDED leaves independent knobs alone.
    void setModelProfile(GPModelProfile profile);

    /// @brief Apply profile defaults before the requested local GP windows.
    /// Both drivers use this order for the band and for a fresh dimer.
    void setSearchProfile(GPModelProfile profile, int curvature_rows,
                          int posterior_rows, int features,
                          double force_tol_fraction);
    [[nodiscard]] GPModelProfile getModelProfile() const noexcept
    {
        return model_profile_;
    }

    /// @brief Follow the GP fit of the published OTGPD method.
    ///
    /// Installs the GPRD_ZBL profile and fits raw targets with the constant
    /// kernel, the range-based seeds and priors, the log barrier below
    /// magnSigma2 = 2, no length-scale floor and no fallback after SCG.
    /// Call again after any later change of the fit options.
    void setOtgpdFit(bool enabled);
    [[nodiscard]] bool otgpdFit() const noexcept
    {
        return otgpd_fit_;
    }
    [[nodiscard]] bool getFitStepStop() const noexcept
    {
        return fit_step_stop_;
    }
    [[nodiscard]] double lastObjectiveFrameScaleForTesting() const noexcept
    {
        return last_objective_frame_scale_;
    }

    /// Fit an additive atomic-environment posterior to complete physical
    /// energy and Cartesian-gradient observations. Refits optimize the full
    /// atomic parameter vector; pair-length active-refit masks do not apply.
    void setAtomicEnvironmentModel(bool enabled);
    [[nodiscard]] bool atomicEnvironmentModelEnabled() const noexcept
    {
        return atomic_environment_model_;
    }
    [[nodiscard]] bool atomicEnvironmentPosteriorBuilt() const;
    [[nodiscard]] Eigen::Index atomicEnvironmentInducingCount() const;

    struct AtomicEnvironmentParameterState {
        bool enabled = false;
        std::vector<int> species;
        Eigen::VectorXd theta;
    };
    [[nodiscard]] AtomicEnvironmentParameterState
    atomicEnvironmentParameterState() const;
    /// Restore the atomic parameter domain and invalidate its conditioning.
    /// The caller rebuilds the posterior on the observations it retains.
    void restoreAtomicEnvironmentParameterState(
        const AtomicEnvironmentParameterState& state);

    /**
     * @brief Set up hyperparameters for GPR.
     * @param all_obs Structure of all observations
     * @param conf_info Structure of atoms configuration
     * @param update_sexpat_cf_param Set to "true" to update parameters of the
     * SexpAt covariance function
     * @param update_const_cf_param Set to "true" to update parameters of the
     * Constant covariance function
     * @param update_sqrt_prior_param Set to "true" to update parameters of the
     * SQRT prior
     */
    void setHyperparameters(const Observation& all_obs,
                            const AtomsConfiguration& conf_info,
                            const bool update_sexpat_cf_param = true,
                            const bool update_const_cf_param = true,
                            const bool update_sqrt_prior_param = true);

    /// Restrict one refit using a minimum-mode estimate and an oracle force.
    /// Uncertain predictions and measured force errors request the full fit.
    /// Error and marginal force RMS use the caller's convergence norm.
    bool configureModeRefit(
        const Observation& oracle, const Coord& mode, double force_tolerance,
        ConvergenceNormType force_norm = ConvergenceNormType::L2_NORM);
    /// Measurements shared by adjacent refit decisions on an unchanged
    /// posterior. The report belongs to the caller and retains no model cache.
    class RefitTrustReport {
    public:
        RefitTrustReport() = default;

    private:
        friend class GaussianProcessRegression;
        struct State;
        std::shared_ptr<const State> state_;
    };

    /// Select the active lengths using the lowest eigenvector of the
    /// Cartesian mean Hessian at the least trusted acquired observation.
    /// Every acquired row must satisfy the force uncertainty and error
    /// tolerances; any untrusted row requests a full fit. One Hessian is
    /// formed for a trusted batch, at its maximum uncertainty/error witness.
    /// The maximum-atom RMS is sqrt(max_a trace(Cov(F_a))).
    bool configureMinimumModeRefit(
        const Observation& oracle, double force_tolerance,
        ConvergenceNormType force_norm = ConvergenceNormType::L2_NORM,
        const RefitTrustReport* trust_report = nullptr);
    /// Agreement between measured rows and the current posterior.
    enum class MeasuredRowVerdict { Unmeasurable, Consistent, Contradicted };
    /// Compare every measured row with the posterior it was drawn against.
    /// A row contradicts the posterior when its force error exceeds the
    /// posterior force standard deviation at that row (both in the caller's
    /// convergence norm): the fitted hyperparameters are then refit. Rows the
    /// posterior explains within its own uncertainty leave the hyperparameters
    /// in place; conditioning on the rows is what reduces the uncertainty.
    /// Unmeasurable when no fitted, decomposed posterior exists or the rows
    /// carry no measured forces. ~evidence_nats~, when given, receives the
    /// contradiction evidence of the rows: the sum over rows with error e
    /// above spread sd of (e/sd)^2/2 - 1/2, in nats.
    /// variance_calibration scales the posterior force variance before
    /// the comparison: the dimer's own measured calibration of that
    /// variance, never below one, so a posterior its trials found
    /// overconfident is not contradicted by every row it predicts.
    MeasuredRowVerdict measuredRowsAgreeWithPosterior(
        const Observation& rows, ConvergenceNormType force_norm,
        double* max_force_error = nullptr, double* max_force_sd = nullptr,
        double* evidence_nats = nullptr, double variance_calibration = 1.0,
        RefitTrustReport* trust_report = nullptr);
    /// Fitted hyperparameters installed from outside the optimizer, e.g. a
    /// seed kernel handed over by the band that produced the training rows.
    void markHyperparametersFitted() noexcept
    {
        has_been_optimized_ = true;
    }
    /// Restrict the hyperparameter-optimization subset to the flagged rows
    /// of the next optimize() call; the posterior is still conditioned on
    /// every row. An empty pool or a size mismatch selects from all rows.
    void setOptimizationRowPool(std::vector<bool> pool)
    {
        optimization_row_pool_ = std::move(pool);
    }
    void clearOptimizationRowPool() noexcept
    {
        optimization_row_pool_.clear();
    }
    /// @brief Hold, for the next fit, the length scales a pooled subset does
    /// not resolve: its inverse-distance features of that pair type span
    /// less than one length scale. Returns the held mask slots. When
    /// @p resolved_none is not null it is set when the subset resolves no
    /// length scale; callers condition at the fitted theta when pooling hid
    /// resolving rows of an already-fitted model, otherwise the fit still runs.
    std::vector<std::size_t> holdLengthScalesUnresolvedBySubset(
        const Observation& subset, bool* resolved_none = nullptr);
    /// Keep these measured configurations in the hyperparameter subset.
    /// Matching rows take precedence over the history pool and FPS choices.
    /// A subset grows only when its required rows exceed the history size.
    void setOptimizationRequiredRows(Coord positions)
    {
        optimization_required_positions_ = std::move(positions);
    }
    void clearOptimizationRequiredRows() noexcept
    {
        optimization_required_positions_.resize(0, 0);
    }
    void clearModeRefitHint() noexcept
    {
        scg_opt_settings.active_parameters.clear();
        active_refit_lengths_.clear();
        active_refit_setup_skipped_ = false;
        residual_model_refit_ = false;
    }
    void setActivePosteriorRefits(bool enabled) noexcept
    {
        active_posterior_refits_ = enabled;
        clearModeRefitHint();
    }
    [[nodiscard]] bool activePosteriorRefitsEnabled() const noexcept
    {
        return active_posterior_refits_;
    }
    /// @brief Atomic environment descriptor used by
    /// `--gp-environment-residuals`.
    enum class EnvironmentResidualDescriptor { Soap, Ace };
    /// Compare pair, environment (SOAP or ACE) and pair+environment
    /// corrections on the same conditional observations. Selected only if NLML
    /// and geometry LOO improve.
    void setEnvironmentResiduals(bool enabled);
    [[nodiscard]] bool environmentResidualsEnabled() const noexcept
    {
        return environment_residuals_;
    }
    /// @brief Select the descriptor (SOAP or ACE) used when
    /// `setEnvironmentResiduals(true)` fits atomic environment corrections.
    void setEnvironmentResidualDescriptor(
        EnvironmentResidualDescriptor descriptor);
    [[nodiscard]] EnvironmentResidualDescriptor environmentResidualDescriptor()
        const noexcept
    {
        return environment_residual_descriptor_;
    }
    /// @brief Parse the environment residual descriptor name (`soap` or `ace`).
    [[nodiscard]] static EnvironmentResidualDescriptor
    environmentResidualDescriptorFromName(std::string_view name)
    {
        if (name == "soap") return EnvironmentResidualDescriptor::Soap;
        if (name == "ace") return EnvironmentResidualDescriptor::Ace;
        throw std::invalid_argument(
            "the environment residual descriptor must be soap or ace");
    }
    /// Compare an additive two-body correction, one squared-exponential per
    /// chemical pair type on the inverse distance summed over the pairs,
    /// alone and on top of the pair correction. Environment refinements
    /// share their declared chemical parent in this component. Selected
    /// only if NLML and geometry LOO improve.
    void setAdditivePairResiduals(bool enabled) noexcept
    {
        additive_pair_residuals_ = enabled;
        // The correction lives in the active refit, as for SOAP.
        if (enabled) active_posterior_refits_ = true;
    }
    [[nodiscard]] bool additivePairResidualsEnabled() const noexcept
    {
        return additive_pair_residuals_;
    }
    /// Descriptor chart of the pullback-metric correction kernel.
    enum class MetricKernelChart { Off, Soap, Ace, Morse };
    /// Add the Matern pullback kernel of a descriptor chart to the active
    /// correction candidates. Its zero-separation gradient covariance is the
    /// ridge-regularized pullback metric J^T J + lambda I of that chart. The
    /// candidate is compared alone and on top of the selected correction,
    /// and is selected only if NLML and geometry LOO improve. With `only`,
    /// the kernel alone is the correction whenever it conditions.
    void setMetricKernel(MetricKernelChart chart, bool only = false);
    /// The chart a driver option names: off, soap, ace or morse.
    [[nodiscard]] static MetricKernelChart metricKernelChartFromName(
        std::string_view name)
    {
        if (name == "off") return MetricKernelChart::Off;
        if (name == "soap") return MetricKernelChart::Soap;
        if (name == "ace") return MetricKernelChart::Ace;
        if (name == "morse") return MetricKernelChart::Morse;
        throw std::invalid_argument(
            "the metric kernel must be off, soap, ace or morse");
    }
    [[nodiscard]] MetricKernelChart metricKernelChart() const noexcept
    {
        return metric_kernel_chart_;
    }
    [[nodiscard]] bool metricKernelOnly() const noexcept
    {
        return metric_kernel_only_;
    }
    struct ActiveKernelEvidence {
        std::string kernel;
        double nlml;
        double geometry_loo;
        bool optimized;
        bool selected;
        double default_initial_map = std::numeric_limits<double>::quiet_NaN();
        double initial_map = std::numeric_limits<double>::quiet_NaN();
        double final_map = std::numeric_limits<double>::quiet_NaN();
        bool warm_start_used = false;
        std::size_t objective_evaluations = 0;
    };
    [[nodiscard]] const std::vector<ActiveKernelEvidence>&
    activeKernelEvidence() const noexcept
    {
        return active_kernel_evidence_;
    }
    /// MAP objective at the start of the last active correction fit.
    [[nodiscard]] double activeFitStartForTesting() const noexcept
    {
        return active_fit_start_for_testing_;
    }
    /// Anchors the last active correction fit conditioned its candidate
    /// objectives on (every anchor when the background has no more rows
    /// than its own fit subset).
    [[nodiscard]] Eigen::Index activeFitAnchorCountForTesting() const noexcept
    {
        return last_active_fit_anchor_count_;
    }
    /// Anchors used to condition the selected correction after its support
    /// expands beyond the hyperparameter fit subset.
    [[nodiscard]] Eigen::Index activeFitSupportCountForTesting() const noexcept
    {
        return last_active_fit_support_count_;
    }
    /// Configurations carrying the environment residual process in the last
    /// residual fit, and how many configurations that fit covered. Equal
    /// counts mean the fit was the exact model; a smaller inducing count
    /// means the residual prior was the Nystrom projection onto those
    /// configurations with each configuration's own block restored, so
    /// single-geometry variances stayed exact.
    [[nodiscard]] Eigen::Index residualInducingCount() const noexcept
    {
        return last_residual_inducing_count_;
    }
    [[nodiscard]] Eigen::Index residualConfigurationCount() const noexcept
    {
        return last_residual_configuration_count_;
    }
    [[nodiscard]] bool hasPendingActivePosteriorRefit() const noexcept
    {
        return !active_refit_lengths_.empty();
    }
    /// Model expansion for a measured error despite small force uncertainty.
    /// This does not certify the force or restrict fitting to active lengths.
    [[nodiscard]] bool hasPendingResidualModelRefit() const noexcept
    {
        return residual_model_refit_;
    }

    /**
     * @brief Set up default parameters.
     *
     * This function allocates memory for the private pointers and calls for \b
     * setUpDefault() method on each pointer.
     */
    void setUpDefault();

    /**
     * @brief Evaluate training covariance matrix (gp_cov + noise covariance).
     *
     * The function takes in matrix \e x that contains training input vectors to
     * GPR. Returns the noisy covariance matrix \e cov_matrix for observations
     * y, which is sum of noisless covariance matrix and diagonal term, for
     * example, from Gaussian noise.
     *
     * Every element ij of noisless covariance matrix contains covariance
     * between inputs i and j in \e x. The noisless covariance matrix is formed
     * with all covariance functions.
     *
     * This is essentially the application of the kernel function to the
     * training points
     *
     * @param x Training input vectors to GP
     * @param x_ind Per-row observation type or derivative-channel indices
     * @param cov_matrix Noisy covariance matrix for observations y
     * @param serial_per_rank Assemble a complete local matrix without a
     *                        collective reduction
     * @param include_constant Include the constant covariance component
     * @param include_noise Add observation noise to the diagonal
     */
    void evaluateTrainingCovarianceMatrix(const EigenMatrix& x,
                                          const Eigen::VectorXd& x_ind,
                                          EigenMatrix& cov_matrix,
                                          bool serial_per_rank = false,
                                          bool include_constant = true,
                                          bool include_noise = true);

    // Build the lengthscale-invariant geometric content of the per-block
    // training-cov assembly. Stored once; the inner hyperparameter sweep
    // re-evaluates K(theta) via evaluateTrainingCovarianceMatrixFromGeometry
    // by elementwise apply, no dist_at / per-pair derivative recompute.
    // @p reused: the geometry serves every objective evaluation of one
    // hyperparameter fit; it is then kept in memory whenever the absolute
    // budget allows, while a geometry applied once streams its blocks when
    // storing them would outweigh the kernel it assembles.
    // @p rank_local: the caller may be alone on its rank, so the call takes no
    // collective step. With several ranks the geometry then has no per-rank
    // subsets.
    [[nodiscard]] bool prepareTrainingKernelGeometry(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        TrainingKernelGeometry& out, bool reused = false,
        bool rank_local = false) const;
    /// The theta-independent block geometry of the rows a hyperparameter
    /// fit evaluates, built on the first objective evaluation of the fit
    /// and reused by the rest; nullptr when the rows have no geometry.
    /// Keyed on coordinates, observation channels, kernel geometry and
    /// execution layout; released when the fit ends.
    /// @p rank_local: the caller may be alone on its rank. It reads the entry
    /// that the ranks share and leaves it as it is, because the next
    /// collective caller has to find the same entry on every rank. Other rows
    /// go into an entry of the rank.
    [[nodiscard]] const TrainingKernelGeometry* fitGeometryFor(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        bool rank_local = false) const;
    void releaseFitGeometry() const noexcept;
    [[nodiscard]] std::size_t fitGeometryBuildsForTesting() const noexcept
    {
        return fit_geometry_builds_for_testing_;
    }

    // Algebraic dual of evaluateTrainingCovarianceMatrix: produces the same
    // n*n training covariance for the current hyperparameters, but reads
    // the per-block geometry blocks from @p geom instead of re-walking
    // dist_at. Caller must guarantee @p geom was built from the same x,
    // x_ind (the geometry is purely a function of those inputs). No
    // conditional fallback inside; if the geometry shape mismatches the
    // current model state the call returns false.
    [[nodiscard]] bool evaluateTrainingCovarianceMatrixFromGeometry(
        const TrainingKernelGeometry& geom, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
        bool serial_per_rank = false, bool include_constant = true,
        bool include_noise = true);

    /// Latent energy-gradient covariance for an independent active correction.
    /// The supplied log parameters use the correction's output units. Inactive
    /// length scales have zero inverse-square weight; background parameters,
    /// noise and cached posterior factors remain owned by the fitted GP.
    /// Optional derivatives contain the log amplitude followed by active log
    /// lengths in parameter order; inactive derivative matrices are not formed.
    [[nodiscard]] bool evaluateActiveCovarianceFromGeometry(
        const TrainingKernelGeometry& geom, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& theta, const std::vector<bool>& active_lengths,
        EigenMatrix& covariance, bool serial_per_rank = false,
        std::vector<EigenMatrix>* covariance_derivatives = nullptr);

    /// Select derivative outputs independently of the active covariance's
    /// metric. The output contains amplitude followed by requested lengths.
    [[nodiscard]] bool evaluateActiveCovarianceFromGeometry(
        const TrainingKernelGeometry& geom, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& theta, const std::vector<bool>& active_lengths,
        EigenMatrix& covariance, bool serial_per_rank,
        std::vector<EigenMatrix>* covariance_derivatives,
        const std::vector<Eigen::Index>& derivative_lengths);

    /// Frobenius products with latent active-kernel parameter derivatives.
    /// Returns amplitude followed by the requested log lengths. Block owners
    /// reduce scalar products without storing full derivative matrices.
    [[nodiscard]] bool contractActiveCovarianceDerivatives(
        const TrainingKernelGeometry& geom, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& theta, const std::vector<bool>& active_lengths,
        const EigenMatrix& weight,
        const std::vector<Eigen::Index>& derivative_lengths,
        Eigen::VectorXd& contractions, bool serial_per_rank = false);

    // Companion to evaluateEnergyAndGradient that reaches the same energy /
    // gradient values but routes the K assembly through the geometry
    // handle. Used by the SCG / ADAM driver in Optimize.cpp after a single
    // prepareTrainingKernelGeometry call per outer iteration.
    void evaluateEnergyAndGradientFromGeometry(
        const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, EnergyAndGradient& energy_and_gradient);

    // Exact Gaussian leave-one-out negative log predictive density in the
    // HS-SVD objective basis, with an analytic gradient through dK(theta).
    // This is a strictly proper predictive-score objective
    // (doi:10.1198/016214506000001437) and matches the LOO model-checking
    // algebra used by Vehtari et al. (doi:10.1007/s11222-016-9696-4).
    void evaluateLeaveOneOutEnergyAndGradientFromGeometry(
        const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, EnergyAndGradient& energy_and_gradient);

    // Neighborhood-local leave-one-out negative log predictive density
    // (HyperparameterObjectiveMode::LOCAL_LOO). Unlike
    // evaluateLeaveOneOutEnergyAndGradientFromGeometry (one joint HS-SVD
    // factorization of the FULL training kernel with every row held out
    // against the other n-1 via the Woodbury shortcut), each held-out
    // training geometry i is conditioned on ONLY its own kernel-metric
    // neighborhood (see auxiliary/Distance.h dist_at, R_support = 1 = the
    // SExpAt correlation length): a small dense Eigen LLT solve per
    // geometry, embarrassingly parallel across ranks, no HS-SVD dependency.
    // @p geom is accepted for call-site parity with the other
    // *FromGeometry entrypoints but unused: the small per-neighborhood
    // kernels are built directly from x / x_ind, not the full-training
    // geometry cache.
    void evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry(
        const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, EnergyAndGradient& energy_and_gradient);

    // Objective-value entrypoint for LOCAL_LOO. The hyperparameter gradient
    // differentiates this scalar on each neighborhood's own rows.
    [[nodiscard]] double evaluateLocalNeighborhoodLooEnergy(
        const Eigen::VectorXd& w, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y);

    // Single held-out geometry's local-LOO NLPD term, with no MPI
    // partitioning / reduction and no summation over the other
    // geometries. Exposed for testing: it lets a test compare ONE
    // geometry's term across two training sets that differ only by a
    // geometry outside that point's neighborhood (locality), or against
    // a hand-assembled dense reference (correctness).
    [[nodiscard]] double evaluateLocalNeighborhoodLooGeometryTermForTesting(
        const Eigen::VectorXd& w, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
        Eigen::Index geometry_index);

    double evaluateEnergy(const Eigen::VectorXd& w, const EigenMatrix& x,
                          const Eigen::VectorXd& x_ind,
                          const Eigen::VectorXd& y);

    /// Gradient at the theta whose factor and kernel `evaluateEnergy` just
    /// built. A mismatched theta returns false so the caller recomputes both.
    [[nodiscard]] bool evaluateGradientAfterEnergy(const Eigen::VectorXd& w,
                                                   const EigenMatrix& x,
                                                   const Eigen::VectorXd& x_ind,
                                                   const Eigen::VectorXd& y,
                                                   Eigen::VectorXd& gradient);

    double evaluateEnergyFromGeometry(const Eigen::VectorXd& w,
                                      const TrainingKernelGeometry& geom,
                                      const EigenMatrix& x,
                                      const Eigen::VectorXd& x_ind,
                                      const Eigen::VectorXd& y);

    [[nodiscard]] bool evaluateGradientAfterEnergyFromGeometry(
        const Eigen::VectorXd& w, const TrainingKernelGeometry& geom,
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, Eigen::VectorXd& gradient);

    [[nodiscard]] std::size_t trainingGeometryApplyCallsForTesting() const
    {
        return training_geometry_apply_calls_for_testing_;
    }

    /// Noisy training covariance, constant excluded, written directly in
    /// the factor's observation-tiled order: each pair-local tile entry and
    /// each diagonal term lands where permuteSymmetricMatrix would move it,
    /// with the same values. False when the rows have no pair-local
    /// geometry or no tiled permutation; @p cov_matrix is then unspecified.
    [[nodiscard]] bool evaluateTrainingCovarianceInFactorOrder(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        EigenMatrix& cov_matrix, bool include_noise = true);
    [[nodiscard]] bool evaluateTrainingCovarianceInFactorOrderFromGeometry(
        const TrainingKernelGeometry& geom, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, EigenMatrix& cov_matrix,
        bool include_noise = true);
    [[nodiscard]] std::size_t factorOrderAssembliesForTesting() const noexcept
    {
        return factor_order_assemblies_for_testing_;
    }
    /// Training-by-query cross-covariance written directly in the factor's
    /// row order: row r of the channel-major assembly lands at
    /// training_permutation_.inv_perm[r] with the same value. False when
    /// no permutation is active or the rows are not complete joint
    /// observations; @p cross is then unspecified.
    [[nodiscard]] bool evaluateTrainingCrossCovarianceInFactorOrder(
        const EigenMatrix& query, const Eigen::VectorXd& query_ind,
        EigenMatrix& cross) const;
    /// The cross-covariance in factor rows, placed when it can be and
    /// assembled channel-major and permuted otherwise.
    [[nodiscard]] EigenMatrix trainingCrossCovarianceInFactorRows(
        const EigenMatrix& query, const Eigen::VectorXd& query_ind,
        bool serial_per_rank) const;
    [[nodiscard]] std::size_t factorOrderCrossAssembliesForTesting()
        const noexcept
    {
        return factor_order_cross_assemblies_for_testing_;
    }

    /// Compute the cached objective-stationarity skip predicate:
    /// ||H^{-1} g_new||, where H is an observed-information Hessian at
    /// the reference theta and g_new is the augmented-set NLML gradient
    /// evaluated at that same theta. Laplace, slice/PSIS, and MAP/SCG
    /// Hessian caches can supply H. Returns +infinity when no usable
    /// Hessian cache is available.
    /// Predicted Newton shift ||H^-1 g_new|| at theta_reference. The
    /// optional outputs return the shift vector, the objective and its
    /// gradient at theta_reference, so a caller can take the step.
    /// Energy and gradient of the objective the hyperparameters are
    /// actually fitted on: the leave-one-out objectives (through the
    /// training-geometry handle) when they are selected, the marginal
    /// likelihood otherwise. The stationarity test that decides whether a
    /// refit can be skipped must read this gradient; reading the marginal
    /// likelihood's under a LOO fit reported a large shift at every outer
    /// iteration and forced a full SCG refit each time.
    void evaluateHyperparameterObjectiveEnergyAndGradient(
        const Eigen::VectorXd& w, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
        EnergyAndGradient& energy_and_gradient);

    [[nodiscard]] double computeObjectiveStationarityShiftNorm(
        const EigenMatrix& opt_R_matrix, const Eigen::VectorXd& opt_R_indices,
        const Eigen::VectorXd& opt_y, const Eigen::VectorXd& theta_reference,
        Eigen::VectorXd* shift_out = nullptr, double* energy_out = nullptr,
        Eigen::VectorXd* gradient_out = nullptr);
    /// How the last refresh set the hyperparameters: 0 held theta
    /// (stationary), 1 took the one Newton step, 2 ran the optimizer.
    [[nodiscard]] int lastRefitKind() const noexcept
    {
        return last_refit_kind_;
    }

    /// Last stationarity decision: predicted shift, its threshold, and
    /// which curvature model supplied it (0 none, 1 Laplace, 2 Hessian,
    /// 3 inverse Hessian, 4 BB scalar, 5 same-objective gradient probe,
    /// 6 exact NLML Hessian-vector product under nlml_hessian_vector).
    [[nodiscard]] double lastStationarityShift() const noexcept
    {
        return last_stationarity_shift_;
    }
    [[nodiscard]] double lastStationarityThreshold() const noexcept
    {
        return last_stationarity_threshold_;
    }
    [[nodiscard]] int lastStationarityModel() const noexcept
    {
        return last_stationarity_model_;
    }

    /// Refresh the full-data posterior at fixed theta when the cached
    /// objective-stationarity predictor says the MAP shift is smaller than
    /// the configured threshold. Returns false when the threshold is disabled,
    /// no Hessian cache is available, or the predicted shift is too large.
    [[nodiscard]] bool refreshFullDataPosteriorIfObjectiveStationary(
        const Observation& full_observation, double* shift_norm_out = nullptr);

    /// Compatibility wrapper for the Laplace skip-SCG API. Uses the current
    /// covariance-function parameter vector as the reference point.
    [[nodiscard]] double computeLaplaceSkipScgShiftNorm(
        const EigenMatrix& opt_R_matrix, const Eigen::VectorXd& opt_R_indices,
        const Eigen::VectorXd& opt_y);

    /**
     * @brief Evaluate covariance matrix between two input vectors.
     *
     * Function takes in Gaussian process GP and two matrixes TX and X that
     * contain input vectors to GP. Returns covariance matrix C. Every element
     * ij of C contains covariance between inputs i in TX and j in X. PREDCF is
     * an optional array specifying the indexes of covariance functions, which
     * are used for forming the matrix. If empty or not given, the matrix is
     * formed with all functions.
     *
     * @param x1 First input vector
     * @param x1_ind Observation type or derivative-channel indices for rows of
     * x1
     * @param x2 Second input vector
     * @param x2_ind Observation type or derivative-channel indices for rows of
     * x2
     * @param C Covariance matrix
     * @param serial_per_rank Assemble a complete local matrix without a
     *                        collective reduction
     */
    void evaluateCovarianceMatrix(const EigenMatrix& x1, const EigenMatrix& x2,
                                  const Eigen::VectorXd& x1_ind,
                                  const Eigen::VectorXd& x2_ind, EigenMatrix& C,
                                  bool serial_per_rank = false) const;

    /**
     * @brief Extract unique indices from the input vector.
     */
    void extractUniqueIndices(const Eigen::VectorXd& input_ind,
                              Eigen::VectorXd& output_ind) const;

    /**
     * @brief Evaluate the energy function (un-normalized negative marginal log
     * posterior) and its gradient.
     *
     * This function takes a Gaussian process structure GP together with a
     * matrix X of input vectors and a matrix Y of targets, and evaluates the
     * energy function E and its gradient G. Each row of X corresponds to one
     * input vector and each row of Y corresponds to one target vector.
     *
     * The energy is minus log posterior cost function:
     *  E = EDATA + EPRIOR = - log p(Y|X, th) - log p(th),
     * where th represents the parameters (lengthScale, magnSigma2...), X is
     * inputs and Y is observations (regression) or latent values (non-Gaussian
     * likelihood).
     * @param w Vector of combined parameters from covariance functions and
     * likelihood
     * @param x Training input vectors
     * @param x_ind Per-row observation type or derivative-channel indices
     * @param y Observed target values aligned with the rows of x
     * @param energy_and_gradient Output energy and parameter gradient
     */
    // i.e. gp_eg
    void evaluateEnergyAndGradient(const Eigen::VectorXd& w,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y,
                                   EnergyAndGradient& energy_and_gradient);

    /**
     * @brief Optimize paramaters of a Gaussian process
     *
     * This function optimizes the parameters of a GP structure given matrix X
     * of training inputs and vector Y of training targets.
     */
    void optimize(const Observation& observation);

    /// Fit by the Gaussian negative log marginal likelihood alone. The
    /// optimizer's MAP prior and barrier penalties are disabled; the positive
    /// parameter domain remains part of the covariance definition.
    [[nodiscard]] MarginalLikelihoodReport optimizeMarginalLikelihood(
        const Observation& observation);

    /// Append to a fitted posterior at fixed hyperparameters. The existing
    /// Cholesky factor must be appendable; otherwise this returns false
    /// without rebuilding or optimizing.
    [[nodiscard]] bool appendFixedHyperparameters(
        const Observation& full_observation);
    [[nodiscard]] Eigen::Index fullFitObservationCount() const noexcept
    {
        return full_fit_observations_.R.rows();
    }
    [[nodiscard]] Eigen::Index fullFitCoordinateCount() const noexcept
    {
        return full_fit_observations_.R.cols();
    }

    /// Compare held-out true Cartesian gradients with the posterior force
    /// marginal. The scale is sqrt(mean(z^2)) for
    /// z=(F_true-F_mean)/sd=(G_mean-G_true)/sd and is not clipped or
    /// regularized.
    [[nodiscard]] ForceCalibrationReport calibrateHeldOutForces(
        const Observation& held_out, double nominal_probability);

    /// Evaluate all training channels by closed-form leave-one-out prediction
    /// from the active posterior's inverse diagonal and weights.
    [[nodiscard]] LeaveOneOutCalibrationReport calibrateLeaveOneOut(
        double nominal_probability) const;

    enum class LikelihoodNoiseVarianceUpdate {
        Invalid,
        Unchanged,
        Updated,
        Rebuilt,
    };

    /**
     * @brief Set the likelihood noise variance in physical output units.
     *
     * LikGaussian stores the converted variance in standardized training-target
     * units. A changed value invalidates noise-dependent model state. When
     * @p full_observation is non-null, that state is rebuilt from the supplied
     * observations before this function returns.
     *
     * @param physical_sigma2 Positive finite variance in physical output units.
     * @param full_observation Optional full training observation for rebuilding
     *                         noise-dependent model state.
     * @return Invalid for a rejected value, Unchanged when both representations
     *         already match, Updated after invalidation without observations,
     *         or Rebuilt after an observation-backed rebuild.
     */
    [[nodiscard]] LikelihoodNoiseVarianceUpdate setLikelihoodNoiseVariance(
        double physical_sigma2, const Observation* full_observation = nullptr);

    [[nodiscard]] LikelihoodNoiseVarianceUpdate setLikelihoodNoiseVariance(
        double physical_sigma2, const Observation& full_observation)
    {
        return setLikelihoodNoiseVariance(physical_sigma2, &full_observation);
    }

    /**
     * @brief Return the model's own fitted/configured likelihood noise variance
     * in physical output sigma^2 units, separate from any external live floor.
     */
    [[nodiscard]] double fittedLikelihoodNoiseVariance() const noexcept;

    /**
     * @brief Return the active external live likelihood noise floor in physical
     * output sigma^2 units, or NaN when no external floor is active.
     */
    [[nodiscard]] double externalLikelihoodNoiseVarianceFloor() const noexcept
    {
        return external_likelihood_noise_floor_sigma2_;
    }

    /**
     * @brief Explicit effective likelihood noise variance in physical output
     * sigma^2 units: max(fitted, external_floor) when an external floor is
     * active, otherwise fitted.
     */
    [[nodiscard]] double effectiveLikelihoodNoiseVariance() const noexcept;

    /**
     * @brief Set or update the external live likelihood noise floor in physical
     * output sigma^2 units.
     *
     * Unlike applyLikelihoodNoiseVarianceFloor, this keeps fitted likelihood
     * noise separate from the external floor, so a decreasing floor lowers the
     * effective likelihood back toward max(fitted, new_floor), and a
     * non-finite or non-positive floor clears the external floor so the
     * effective likelihood returns to the fitted value.
     */
    [[nodiscard]] LikelihoodNoiseVarianceUpdate
    setExternalLikelihoodNoiseVarianceFloor(
        double floor_sigma2, const Observation* full_observation = nullptr);

    [[nodiscard]] LikelihoodNoiseVarianceUpdate
    setExternalLikelihoodNoiseVarianceFloor(double floor_sigma2,
                                            const Observation& full_observation)
    {
        return setExternalLikelihoodNoiseVarianceFloor(floor_sigma2,
                                                       &full_observation);
    }

    /**
     * @brief Raise the Gaussian likelihood noise variance to a floor.
     *
     * A valid likelihood variance above the floor is preserved. Its physical
     * mirror is synchronized through setLikelihoodNoiseVariance when needed.
     *
     * @param floor_sigma2 Minimum likelihood variance in physical output
     *                     sigma^2 units.
     * @param full_observation Full training observation used to rebuild
     *                         noise-dependent model state after a change.
     * @return true when this call rebuilt the model state; false when the floor
     *         was invalid or no likelihood/mirror change required a rebuild.
     */
    bool applyLikelihoodNoiseVarianceFloor(double floor_sigma2,
                                           const Observation& full_observation);

    /**
     * @brief Prior-mean targets for a virtual (conditioning-only)
     * observation at ~positions~.
     *
     * Fills the energy and gradient of the configured prior mean at the
     * query geometry (zeros when no prior mean is active), so a virtual
     * observation built from them carries an exactly-zero residual under
     * the model's prior-mean subtraction.
     */
    void evaluatePriorMeanTargets(const Eigen::VectorXd& positions,
                                  double& energy,
                                  Eigen::VectorXd& gradient) const;

    /**
     * @brief Alternative optimization via eigendecomposition + noise grid
     * search.
     *
     * Assembles the unit signal sexpat kernel without observation noise,
     * eigendecomposes it, then uses FactorizedLikelihood and
     * NoiseGridSearch. The analytical prefactor is the signal variance.
     * The installed observation noise is that prefactor times the
     * profiled noise to signal ratio.
     *
     * Only works for isotropic lengthscale (single lengthscale for all
     * pairtypes). For ARD, falls back to optimize().
     *
     * @param observation The full set of observed data.
     */
    void optimizeFactorized(const Observation& observation);

    /**
     * @brief Chemistry-constrained ARD refit: pairtype lengthscale
     * ratios fixed from descriptor spreads, global scale on a
     * warm-centered log grid, (prefactor, noise) exact per grid point
     * via the factorized likelihood. A handful of factorizations per
     * refit instead of an SCG trajectory; ratio churn between refits
     * is structurally impossible. Enabled by
     * setChemFactorizedHyperparameters(true); degenerate descriptor
     * scales fall back to the SCG core.
     */
    void optimizeChemistryFactorized(const Observation& observation);

    /// Rows to keep under a training-set cap of `count` configurations, in
    /// ascending order: the latest fps_options.latest_points, then greedy
    /// farthest-point sampling on fps_options.metric (EMD by default), the
    /// FPS-EMD selection of Goswami & Jonsson, ChemPhysChem 27 (2026),
    /// doi:10.1002/cphc.202500730. The same choice as the hyperparameter
    /// subset, applied to the observations themselves.
    [[nodiscard]] std::vector<int> farthestPointObservationRows(
        const Observation& observation, int count) const;

    /// @brief Certified greedy MAP-DPP observation selection on the fitted
    /// stationary energy kernel Gram matrix, conditioned on @p protected_rows.
    ///
    /// Computes the symmetric positive-semidefinite energy kernel matrix
    /// `K_ij = magn * exp(-0.5 * d_ij^2)` from the fitted covariance metric
    /// and selects up to @p count rows maximizing `log det(K_SS)` via
    /// `rgsafemath` certified rank-1 Schur updates, stopping early when the
    /// largest remaining Schur residual is `<= min_gain`. Returned row indices
    /// are sorted in ascending order. Returns an empty vector when the
    /// covariance parameters are unavailable or @p count <= 0.
    [[nodiscard]] std::vector<int> selectDppObservationRows(
        const Observation& observation, int count,
        const std::vector<char>& protected_rows = {}, double min_gain = 0.0,
        double* log_det_out = nullptr) const;

    /**
     * @brief Per-observation influence on the band posterior.
     *
     * Fills @p influence with, for each row of @p observation, the
     * largest shift its removal would produce in the posterior energy
     * or a Cartesian force at any point of @p band_positions, computed
     * exactly by the block downdate identity (derivation and verification
     * in scripts/derive_adaptive_pruning_influence.py). Values are in the
     * model's target units, so a caller prunes by comparing against the
     * likelihood noise. Returns false when the model cannot be
     * factored, in which case nothing may be pruned. With collective=true,
     * every process in the model's group participates in factor reuse; a
     * call that cannot reuse the training factor shares the covariance
     * blocks and the scored observations out across the processes, and
     * every process receives the values of a rank-local call.
     */
    [[nodiscard]] bool observationBandInfluence(const Observation& observation,
                                                const Coord& band_positions,
                                                Eigen::VectorXd& influence,
                                                bool collective = false);

    /// Nonzero entries of protected_rows exclude observations from scoring
    /// and give them infinite influence. A collective call excludes a row
    /// only when every process protects it. An empty mask scores every row.
    ///
    /// removal_norm, when supplied, receives for every scored observation J
    /// the kernel norm of the change its removal makes to the posterior
    /// mean, sqrt(alpha_J^T (P_JJ)^{-1} alpha_J) with P = C^{-1}. The
    /// reproducing property bounds the change at every geometry x by
    /// sqrt(k(x, x)) times that norm, on the band and away from it.
    [[nodiscard]] bool observationBandInfluence(
        const Observation& observation, const Coord& band_positions,
        Eigen::VectorXd& influence, bool collective,
        const std::vector<char>& protected_rows,
        Eigen::VectorXd* removal_norm = nullptr);

    /// Select up to `count` unprotected observations to drop sequentially
    /// under the exact leave-one-out posterior-mean kernel norm
    /// sqrt(alpha_J^T (P_JJ)^{-1} alpha_J), P = C^{-1}.
    ///
    /// Matches repeated calls to observationBandInfluence(..., &removal_norm)
    /// selecting the unprotected row with smallest removal_norm, without
    /// forming band-query cross-covariances (K_qt / W). When count > 1 and
    /// the training covariance submatrix is independent of n_obs (no
    /// count-dependent principled nugget), updates P and alpha after each
    /// eviction by the exact block Schur complement instead of re-assembling
    /// and re-factorizing C. Returned indices are original row indices in
    /// `observation`, in eviction order.
    [[nodiscard]] bool selectCeilingEvictions(
        const Observation& observation, Eigen::Index count,
        const std::vector<char>& protected_rows,
        std::vector<Eigen::Index>& evicted_rows, bool collective = false);

    inline void setChemFactorizedHyperparameters(bool enabled) noexcept
    {
        use_chem_factorized_hyper_ = enabled;
    }

    /**
     * @brief Physics collocation set for hyperparameter selection: the
     * live band (discrete IRC). When nonempty, the chem-factorized
     * grid rejects hyperparameters whose posterior energy profile
     * along these points oscillates (total variation beyond a
     * scale-free multiple of the profile range), a constrained
     * empirical-Bayes filter in the physics-informed-GP sense. Empty
     * clears the filter.
     */
    inline void setPhysicsCollocationPath(const Coord& path_points)
    {
        physics_collocation_path_ = path_points;
    }
    [[nodiscard]] inline bool getChemFactorizedHyperparameters() const noexcept
    {
        return use_chem_factorized_hyper_;
    }

    /**
     * @brief Calculate potential within GPR model.
     *
     * This auxiliary function calculates energy and gradient predictions for
     * given images \e R according to a GPR model.
     *
     * @param image1 Observation at image 1
     */
    void calculatePotential(Observation& image1);

    /**
     * @brief True when the fitted posterior supports certified nearest-even
     *        binary64 mean predictions through the adaptive SPD query ledger.
     */
    [[nodiscard]] bool canCertifyPosteriorMeanPrediction() const;

    /**
     * @brief Predict energy and gradient with certified nearest-even binary64
     *        rounding for every query channel `k_*^T K^{-1} y`.
     *
     * Uses the dense MAP Cholesky factor as the iterative preconditioner inside
     * `gpr::safemath::roundedSpdQueries` (uniform noise) or
     * `gpr::safemath::roundedSpdQueriesDiag` (heteroscedastic noise) after
     * proving a positive noise floor on the assembled training Gram matrix.
     * Writes `query.E` and `query.G` and increments the potential-call counter
     * only when every channel is certified; leaves `query` untouched and
     * returns `false` otherwise.
     */
    [[nodiscard]] bool tryPredictCertifiedPotential(
        Observation& query, safemath::AdaptiveQueryOptions options = {},
        safemath::AdaptiveQueryStats* stats = nullptr);

    struct PreparedHssvdHessianVector {
        Coord R;
        Eigen::MatrixXd Jtil;
        Eigen::RowVectorXd desc_grad;
        Eigen::MatrixXd residuals;
        Eigen::VectorXd energy_kernel_weights;
        Eigen::MatrixXd force_jacobian_weights;
        Eigen::VectorXd force_kernel_weights;
        Eigen::VectorXd force_residual_dots;
        Eigen::VectorXd length_scales;
        std::vector<priors::PriorHessianPair> descriptor_hessian_pairs;
        std::vector<priors::PriorHessianPair> prior_hessian_pairs;
        /// Hessian of the secant quadratic mean installed when this was
        /// prepared. Empty when that mean is off.
        Eigen::MatrixXd secant_quadratic_hessian;
        double energy_kernel_weight_sum = 0.0;
        double force_kernel_residual_dot_sum = 0.0;
        double y_scale = 1.0;
        bool valid = false;

        /// Extended-precision dual contraction data, populated only when
        /// opposite-sign dual weights cancel enough that intermediate double
        /// rounding degrades analytic symmetry or periodic-image agreement.
        struct ExtendedPrecision {
            Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> Jtil;
            Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>
                residuals;
            Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>
                force_jacobian_weights;
            Eigen::Matrix<long double, Eigen::Dynamic, 1> energy_kernel_weights;
            Eigen::Matrix<long double, Eigen::Dynamic, 1> force_kernel_weights;
            Eigen::Matrix<long double, Eigen::Dynamic, 1> force_residual_dots;
            long double energy_kernel_weight_sum = 0.0L;
            long double force_kernel_residual_dot_sum = 0.0L;
            bool active = false;
        };
        ExtendedPrecision extended;
    };

    /// Outcome of one mean-Hessian source. Unavailable means another source
    /// may answer. Refused means this source owns the product and declines
    /// it. Computed means the product was written.
    enum class MeanHessianProductStatus { Unavailable, Refused, Computed };

    [[nodiscard]] bool calculateMeanHessianVectorHssvd(
        const Coord& R, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector) const;
    /// Differentiate the physical posterior mean. The HS-SVD product is
    /// tried before the exact MAP preparation, which runs only when that
    /// product is unavailable. A prepared HS-SVD block that does not apply
    /// is a refusal, the same as the dense matrix, and is not replaced by
    /// the exact MAP kernel or the fourth-order Cartesian stencil. An exact
    /// MAP preparation that is empty or returns false is then a refusal and
    /// is not replaced by the stencil. A mean with no analytic contraction
    /// still uses the stencil.
    [[nodiscard]] bool calculateMeanHessianVectorDispatched(
        const Coord& R, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector);
    /// @brief True when an analytic (non-stencil) mean Hessian-vector operator
    /// is available at ~R~.
    [[nodiscard]] bool hasAnalyticMeanHessianAt(const Coord& R);
    enum class MixtureMeanHessianStatus { NotApplicable, Refused, Computed };
    /// Weighted sum of exact pair-kernel Hessian-vector products at the
    /// cached Laplace factors, including the block-assembled mean.
    /// NotApplicable when the predictive mean is not that mixture. Refused
    /// when the mixture is the mean and a factor contraction fails.
    [[nodiscard]] MixtureMeanHessianStatus
    calculateLaplaceMixtureMeanHessianVector(const Coord& R,
                                             const Eigen::VectorXd& direction,
                                             Eigen::VectorXd& hessian_vector);
    using MeanHessianAction =
        std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>;
    using MeanHessianPreparation =
        std::function<MeanHessianAction(const Eigen::VectorXd&)>;
    /// @brief Linear action of the physical posterior mean at one geometry.
    ///
    /// The operator is consumed while this fitted model remains unchanged.
    /// An exact kernel that returns no action, or an action that returns
    /// false, has refused. In a mean with one exact term and one generic
    /// term, refusal of the exact term is final. Outside an active
    /// posterior, a prepared HS-SVD product is the action before the exact
    /// MAP kernel is consulted. A prepared block that does not apply has
    /// refused; the exact kernel and the stencil are not substitutes.
    [[nodiscard]] MeanHessianAction prepareMeanHessian(const Coord& R);
    /// @brief Dense Hessian of the physical posterior mean at one geometry.
    ///
    /// The sources are tried in this order. An active posterior whose
    /// background and residual are both exact assembles their matrices, and
    /// a refusal is final. Otherwise, outside an atomic environment or an
    /// active posterior, a prepared HS-SVD block applied to the identity is
    /// the matrix, before any exact MAP kernel is consulted; a failed apply
    /// returns false and leaves the matrix empty, and the action columns and
    /// the stencil are not substitutes. When that block is not prepared, the
    /// MAP kernel assembles its matrix from its refusal-aware action. A
    /// refusal by an exact term is final. A generic term without an analytic
    /// contraction is not a refusal: the matrix is then the columns of
    /// prepareMeanHessian(R), whose generic miss uses the stencil of the
    /// mean gradient.
    [[nodiscard]] bool calculateMeanHessian(const Coord& R,
                                            Eigen::MatrixXd& hessian);
    /// Directional curvature v^T H_mu(R) v of the posterior mean. True when
    /// the contraction is analytic. Exactness is
    /// KernelOperator::meanCurvature. A pullback is Exact when its chart
    /// provides a directional Jacobian, a conditioned kernel reports its
    /// child (so conditioned geodesic heat is Exact), and a sum is Exact
    /// only when every summand is. That classification also admits an
    /// inverse-distance Sexpat mean, an exact active-posterior background
    /// and residual, and a spectral block. A mean that is not Exact, and an
    /// exact operator that refuses the query, returns false and leaves
    /// curvature NaN. The predicted-gradient stencil is not a substitute.
    [[nodiscard]] bool calculateExactDirectionalCurvature(
        const Coord& R, const Eigen::VectorXd& direction, double& curvature);
    /// The analytic part of prepareMeanHessian. Empty when this model's
    /// mean has no analytic Hessian contraction; the returned action never
    /// falls back to a stencil of the mean gradient. Unlike
    /// prepareMeanHessian it also contracts the Cholesky weights of an
    /// HS-SVD model whose stable basis was not built.
    [[nodiscard]] MeanHessianAction prepareAnalyticMeanHessian(const Coord& R);
    [[nodiscard]] bool prepareMeanHessianVectorHssvd(
        const Coord& R, PreparedHssvdHessianVector& prepared) const;
    [[nodiscard]] bool applyMeanHessianVectorHssvd(
        const PreparedHssvdHessianVector& prepared,
        const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector) const;
    [[nodiscard]] bool applyMeanHessianBlockHssvd(
        const PreparedHssvdHessianVector& prepared,
        const Eigen::MatrixXd& directions,
        Eigen::MatrixXd& hessian_block) const;

    /**
     * @brief Laplace-mixture-mean potential prediction (INLA, Rue et al. 2009).
     *
     * Equivalent to calculatePotential in API -- writes into image1.E and
     * image1.G -- but the predictive mean is the weighted-mixture mean over
     * the CCD grid centred at the current MAP hyperparameters. The posterior
     * factor state is keyed by the training-state stamp; query coordinates
     * do not enter that stamp.
     *
     * Falls back to the standard calculatePotential if any precondition
     * fails (Hessian non-PD, directional oracle refuses, training data
     * absent). Always safe to call.
     */
    void calculatePotentialLaplace(Observation& image1);

    /// Slice-sampling Laplace marginalisation (UncertaintyMode::
    /// LAPLACE_SLICE). Caches M = slice_laplace_opts_.n_samples
    /// posterior samples (theta_k, alpha_k = K(theta_k)^-1 y) on the
    /// first call after a training-data or theta_* change, then averages
    /// per-sample mean predictions across the cache. No new Cholesky on
    /// hot calls; per-call cost is O(M * n_train * n_query). Falls back
    /// to MAP if the slice burst fails (signature-invalid, NaN initial
    /// log-target, kernel state inconsistent). See Murray & Adams 2010
    /// NIPS, arxiv 1006.0868.
    void calculatePotentialLaplaceSlice(Observation& image1);

    /// Variance counterpart to calculatePotentialLaplaceSlice. Reports
    /// the between-sample variance of the per-sample mean predictions
    /// (Var_theta[mu(theta; x*)]); the within-sample variance is left
    /// for a follow-up since it requires K^-1 k_cross per sample per
    /// query (one extra triangular solve each, doubling per-predict
    /// cost). The between-sample variance is the dominant component
    /// when the hyperparameter posterior is broad (which is the only
    /// regime where LAPLACE differs meaningfully from MAP), so the
    /// approximation is fit-for-purpose for the variance-gated
    /// acquisition path.
    void calculateVarianceLaplaceSlice(Observation& image1);

    /// Select which predictive path consumers should use. Default MAP
    /// matches the pre-Laplace behaviour bit-for-bit; LAPLACE routes
    /// through calculatePotentialLaplace (CCD mixture), BMA is reserved
    /// for the reference path (not yet wired).
    void setUncertaintyMode(UncertaintyMode mode)
    {
        uncertainty_mode_ = mode;
    }
    UncertaintyMode getUncertaintyMode() const
    {
        return uncertainty_mode_;
    }

    /// Immutable quadrature of the shared hyperparameter distribution.
    /// Conditional GP factors belong to each recipient's observations.
    class HyperparameterPosterior {
        friend class GaussianProcessRegression;
        struct State;
        std::shared_ptr<const State> state_;

    public:
        [[nodiscard]] bool empty() const noexcept
        {
            return !state_;
        }
        [[nodiscard]] std::span<const Eigen::VectorXd> points() const noexcept;
        [[nodiscard]] std::span<const double> weights() const noexcept;
    };
    /// Materialize and retain the EB/Laplace hyperparameter distribution.
    /// Other uncertainty modes return an empty quadrature.
    [[nodiscard]] HyperparameterPosterior retainHyperparameterPosterior();
    /// Retain an existing, current quadrature without estimating a new one.
    [[nodiscard]] HyperparameterPosterior currentHyperparameterPosterior()
        const;
    /// Condition the quadrature on this model's rows without reweighting its
    /// hyperparameters by a likelihood already represented by the source.
    /// Requires the same parameter point, output units, noise and pair types.
    /// A charted kernel can restore its own quadrature but cannot transfer it
    /// to another model. Factors are built on the first integrated prediction.
    /// False leaves the current posterior unchanged.
    [[nodiscard]] bool conditionOnHyperparameterPosterior(
        const HyperparameterPosterior& posterior);

    /// Enable the alpha-K contraction for MAP mean prediction.
    void setUseAlphaKPredictMean(bool use) noexcept
    {
        use_alpha_k_predict_mean_ = use;
    }
    [[nodiscard]] bool getUseAlphaKPredictMean() const noexcept
    {
        return use_alpha_k_predict_mean_;
    }

    /// Enable the alpha-K contraction for Laplace-mixture mean prediction.
    void setUseAlphaKLaplaceMean(bool use) noexcept
    {
        use_alpha_k_laplace_mean_ = use;
    }
    [[nodiscard]] bool getUseAlphaKLaplaceMean() const noexcept
    {
        return use_alpha_k_laplace_mean_;
    }

    void setLaplaceSkipScgThreshold(double threshold) noexcept
    {
        laplace_skip_scg_threshold_ = threshold;
    }
    [[nodiscard]] double getLaplaceSkipScgThreshold() const noexcept
    {
        return laplace_skip_scg_threshold_;
    }

    void setObjectiveStationaritySkipThreshold(double threshold) noexcept
    {
        laplace_skip_scg_threshold_ = threshold;
    }
    [[nodiscard]] double getObjectiveStationaritySkipThreshold() const noexcept
    {
        return laplace_skip_scg_threshold_;
    }
    void setObjectiveStationaritySkipAuto(bool use) noexcept
    {
        objective_stationarity_skip_auto_ = use;
        // A refit diagnostic changes fit termination only when the caller
        // also selects the stationarity stopping rule.
        scg_opt_settings.stationarity_step_stop = use && fit_step_stop_;
    }
    /// Whether the auto stationarity mode also ends each fit at its scale.
    void setFitStepStop(bool use) noexcept
    {
        fit_step_stop_ = use;
        scg_opt_settings.stationarity_step_stop =
            objective_stationarity_skip_auto_ && use;
    }
    [[nodiscard]] bool getObjectiveStationaritySkipAuto() const noexcept
    {
        return objective_stationarity_skip_auto_;
    }
    [[nodiscard]] bool objectiveStationaritySkipMayBeActive() const noexcept
    {
        return objective_stationarity_skip_auto_ ||
               (laplace_skip_scg_threshold_ > 0.0 &&
                std::isfinite(laplace_skip_scg_threshold_));
    }
    [[nodiscard]] bool usesFullObservationForHyperparameterOptimization(
        const Observation& observation) const noexcept
    {
        return observation.R.rows() <= fps_options.history;
    }
    [[nodiscard]] double objectiveStationaritySkipThresholdForTesting(
        const Eigen::VectorXd& theta_reference) const noexcept
    {
        return objectiveStationaritySkipThreshold(theta_reference);
    }
    [[nodiscard]] bool hasObjectiveStationarityHessianForTesting()
        const noexcept
    {
        return objective_stationarity_hessian_valid_;
    }
    [[nodiscard]] bool hasObjectiveStationarityInverseHessianForTesting()
        const noexcept
    {
        return objective_stationarity_inverse_hessian_valid_;
    }
    void setObjectiveStationarityHessianCholForTesting(const Eigen::MatrixXd& U)
    {
        objective_stationarity_hessian_chol_U_ = U;
        objective_stationarity_hessian_valid_ =
            U.rows() > 0 && U.rows() == U.cols();
        objective_stationarity_inverse_hessian_.resize(0, 0);
        objective_stationarity_inverse_hessian_valid_ = false;
    }
    void setObjectiveStationarityInverseHessianForTesting(
        const Eigen::MatrixXd& H_inverse)
    {
        objective_stationarity_hessian_chol_U_.resize(0, 0);
        objective_stationarity_hessian_valid_ = false;
        objective_stationarity_inverse_hessian_ = H_inverse;
        objective_stationarity_inverse_hessian_valid_ =
            H_inverse.rows() > 0 && H_inverse.rows() == H_inverse.cols() &&
            H_inverse.allFinite();
    }
    void setObjectiveStationarityBbInverseScaleForTesting(
        Eigen::Index dimension, double inverse_scale)
    {
        objective_stationarity_bb_dimension_ = dimension;
        objective_stationarity_bb_inverse_scale_ = inverse_scale;
        objective_stationarity_bb_valid_ = dimension > 0 &&
                                           inverse_scale > 0.0 &&
                                           std::isfinite(inverse_scale);
    }
    void setSliceLaplaceHessianCholForTesting(const Eigen::MatrixXd& U);

    void setUseTrainingGeometryHandle(bool use) noexcept
    {
        use_training_geometry_handle_ = use;
    }
    [[nodiscard]] bool getUseTrainingGeometryHandle() const noexcept
    {
        return use_training_geometry_handle_;
    }

    void setProfilePredictMean(bool enabled) noexcept
    {
        profile_predict_mean_ = enabled;
    }
    [[nodiscard]] bool getProfilePredictMean() const noexcept
    {
        return profile_predict_mean_;
    }

    void setProfileEnergySplit(bool enabled) noexcept
    {
        profile_energy_split_ = enabled;
    }
    [[nodiscard]] bool getProfileEnergySplit() const noexcept
    {
        return profile_energy_split_;
    }

    void setProfileGradientSplit(bool enabled) noexcept
    {
        profile_gradient_split_ = enabled;
    }
    [[nodiscard]] bool getProfileGradientSplit() const noexcept
    {
        return profile_gradient_split_;
    }
    [[nodiscard]] const ProfileSplitTotals& profileSplitTotals() const noexcept
    {
        return profile_split_totals_;
    }
    void resetProfileSplitTotals() noexcept
    {
        profile_split_totals_ = {};
    }
    void logProfileSplitSummary();

    // Number of Hutchinson stochastic-trace probes (0 = exact dense-inverse
    // trace). Routed from the config system, not an environment variable.
    void setHutchinsonProbes(int num_probes) noexcept
    {
        hutch_num_probes_ = num_probes > 0 ? num_probes : 0;
    }
    [[nodiscard]] int getHutchinsonProbes() const noexcept
    {
        return hutch_num_probes_;
    }

    // Select the HS-SVD eigen-form solver backend (#87). Cholesky baselines
    // opt out explicitly; this is a runtime knob, not an envvar.
    void setHssvdBackend(bool enabled) noexcept
    {
        use_hssvd_backend_ = enabled;
    }
    [[nodiscard]] bool getHssvdBackend() const noexcept
    {
        return use_hssvd_backend_;
    }
    /**
     * @brief Opt-in rigid-motion nullspace deflation for free systems.
     *
     * Default false. When true, projects each free geometry's gradient block
     * onto the orthonormal complement of its rigid motions before Dense or
     * HS-SVD factorization and adds the exact closed-form decoupled noise
     * contribution back to the NLML objective and noise gradient. On free
     * 2-atom Lennard-Jones marginal-likelihood fits, removing the null rigid
     * modes eliminates ~4e-11 rounding drift at step 0 and shifts rgmin
     * SCG+L-BFGS iteration counts (e.g. 28 -> 33, or 38 -> 49 across
     * max_iter=15 restarts).
     */
    void setRigidNullDeflation(bool enabled);
    [[nodiscard]] bool rigidNullDeflationEnabled() const noexcept
    {
        return use_rigid_null_deflation_;
    }
    [[nodiscard]] const RigidDeflationDiagnostic& rigidDeflationDiagnostic()
        const noexcept
    {
        return rigid_deflation_diag_;
    }
    [[nodiscard]] bool hasReusableHssvdPosterior() const noexcept
    {
        return !active_posterior_ && hasMaterializedHssvdBackground();
    }
    void setHssvdObjectiveContractions(bool enabled) noexcept
    {
        use_hssvd_objective_contractions_ = enabled;
    }
    [[nodiscard]] bool getHssvdObjectiveContractions() const noexcept
    {
        return use_hssvd_objective_contractions_;
    }
    void setHssvdDualChopTolerance(double tol) noexcept
    {
        hssvd_dual_chop_tol_ = (tol > 0.0 && tol < 1.0) ? tol : 0.0;
    }
    [[nodiscard]] double getHssvdDualChopTolerance() const noexcept
    {
        return hssvd_dual_chop_tol_;
    }
    void setHssvdDualRandomizedSketch(int sketch_size) noexcept
    {
        hssvd_dual_randomized_sketch_ = sketch_size > 0 ? sketch_size : 0;
    }
    [[nodiscard]] int getHssvdDualRandomizedSketch() const noexcept
    {
        return hssvd_dual_randomized_sketch_;
    }
    void setHssvdDualLapackRrr(bool enabled) noexcept
    {
        hssvd_dual_lapack_rrr_ = enabled;
    }
    [[nodiscard]] bool getHssvdDualLapackRrr() const noexcept
    {
        return hssvd_dual_lapack_rrr_;
    }
    // laGP-style local active-set posterior for analytic HS-SVD dual HVPs
    // (Gramacy-Apley doi:10.1080/10618600.2014.914442; laGP software
    // doi:10.18637/jss.v072.i01). 0 disables the local active-set path.
    void setHssvdLocalActiveSetSize(int size) noexcept
    {
        hssvd_local_active_set_size_ = size > 0 ? size : 0;
    }
    [[nodiscard]] int getHssvdLocalActiveSetSize() const noexcept
    {
        return hssvd_local_active_set_size_;
    }
    // laGP-style local active-set posterior for chain covariance and IMSPE
    // admission. This is separate from the analytic HVP local model so
    // acquisition scoring can be localized without changing dimer rotation.
    void setHssvdLocalPosteriorActiveSetSize(int size) noexcept
    {
        hssvd_local_posterior_active_set_size_ = size > 0 ? size : 0;
    }
    [[nodiscard]] int getHssvdLocalPosteriorActiveSetSize() const noexcept
    {
        return hssvd_local_posterior_active_set_size_;
    }
    /// @brief Install the kernel used as the MAP mean expansion.
    ///
    /// Tests supply an exact operator the fitted covariance cannot express.
    /// A null pointer restores the Sexpat expansion.
    void setMapMeanKernelForTesting(
        std::shared_ptr<const KernelOperator> kernel);
    /// @brief Make an installed MAP test kernel take precedence over HS-SVD.
    void setMapMeanKernelOverridesHssvdForTesting(bool override) noexcept;
    /// @brief Replace the active posterior's Hessian actions for one test.
    ///
    /// The fitted mean stays in place. A true exact flag makes a false
    /// action a refusal of that call only.
    bool installActivePosteriorHessianActionsForTesting(
        MeanHessianPreparation background, bool background_exact,
        MeanHessianPreparation residual, bool residual_exact);
    void resetHssvdHessianVectorCallsForTesting() const noexcept
    {
        hssvd_hessian_vector_calls_for_testing_ = 0;
    }
    /// @brief Make the dense HS-SVD block apply fail for one test.
    ///
    /// The vector product is unchanged. The dense assembly treats the
    /// failed apply as a final refusal and does not build action columns.
    void setHssvdHessianBlockApplyFailsForTesting(bool fail) const noexcept;
    [[nodiscard]] std::size_t getHssvdHessianVectorCallsForTesting()
        const noexcept
    {
        return hssvd_hessian_vector_calls_for_testing_;
    }
    /// @brief Reset the count of exact MAP Hessian actions built by dispatch.
    void resetDispatchedMapMeanHessianActionsForTesting() const noexcept;
    /// @brief Count of exact MAP Hessian actions built by dispatch.
    [[nodiscard]] std::size_t getDispatchedMapMeanHessianActionsForTesting()
        const noexcept;

    // Disable output target standardization (y_scale_=1, y_mean_=0): the GP
    // trains on raw E/G targets. For the HS-SVD path, whose stable basis solves
    // at cond=1 regardless of target scale, normalization is unnecessary; this
    // exposes whether prediction cancellation (maximum absolute alpha) harms
    // the forces. Config-routed, not an envvar.
    void setDisableOutputNormalization(bool d) noexcept
    {
        disable_output_normalization_ = d;
    }
    /// The constant the GP reverts to away from its data. The mean of the
    /// residual energies lets a surrogate relaxation find lower energy in
    /// every direction the training rows never varied (a spectator bond
    /// compressed inside one length scale reverts toward a mean that sits
    /// below the images near the barrier); the maximum makes every such
    /// extrapolation uphill, so the band relaxes where the data supports it
    /// and the acquisition measures the boundary.
    void setPriorMeanStatistic(PriorMeanStatistic statistic) noexcept
    {
        prior_mean_statistic_ = statistic;
    }
    [[nodiscard]] PriorMeanStatistic priorMeanStatistic() const noexcept
    {
        return prior_mean_statistic_;
    }
    [[nodiscard]] bool getDisableOutputNormalization() const noexcept
    {
        return disable_output_normalization_;
    }
    /// Floor the output standardization scale at the energy the gradient
    /// data imply. A near-flat energy target has a collapsing standard
    /// deviation, and dividing the Cartesian gradient by it amplifies the
    /// standardized gradient targets without bound; the fixed standardized
    /// noise then stops regularizing them. The floor is
    /// sqrt(jitter) * rms(abs(G_row)) * rms(abs(R_row - mean R)), an energy
    /// built from the gradient scale (eV/A), the spread of the sampled
    /// geometries (A) and the model's own relative noise. It raises a
    /// collapsing scale only. Default off.
    void setOutputScaleFloor(bool enabled) noexcept
    {
        output_scale_floor_ = enabled;
    }
    [[nodiscard]] bool outputScaleFloor() const noexcept
    {
        return output_scale_floor_;
    }
    /// Use the same affine output coordinates as another GP.
    ///
    /// Local and global posteriors that share kernel parameters must also
    /// condition on the same residual target E - mean(E). Otherwise changing
    /// model ownership changes both the predicted energy and, through the
    /// posterior coefficients, its Cartesian gradient.
    void synchronizeOutputTransformFrom(
        const GaussianProcessRegression& source);
    /// Restore output coordinates alongside a kernel represented in them.
    void restoreOutputTransform(double mean, double scale, bool frozen_mean);
    /**
     * @brief Record the physical likelihood variance implied by the training
     * diagonal and the current output scale.
     *
     * A saved state stores the likelihood diagonal in training units. The
     * physical variance reported by getSigma2 is that diagonal times the
     * squared output scale. The training diagonal itself is left unchanged.
     */
    void restorePhysicalLikelihoodNoise() noexcept;
    [[nodiscard]] double outputMean() const noexcept
    {
        return y_mean_;
    }
    [[nodiscard]] double outputScale() const noexcept
    {
        return y_scale_;
    }
    /**
     * @brief Signal variance in physical output units.
     *
     * SexpatCF::getMagnSigma2() is the kernel amplitude in training units.
     * Posterior variances are reported in physical units, so a fraction of
     * the signal is output_scale^2 times that amplitude. An output scale of
     * exactly 1 returns the training amplitude unchanged. Returns 0 without
     * a kernel, or when the output scale does not convert units, since no
     * physical signal is defined then.
     */
    [[nodiscard]] double physicalSignalVariance() const noexcept
    {
        if (sexpat_cov_func == nullptr || !outputScaleConvertsUnits())
            return 0.0;
        return trainingToPhysicalNoiseVariance(
            sexpat_cov_func->getMagnSigma2());
    }
    [[nodiscard]] bool outputMeanFrozen() const noexcept
    {
        return y_mean_frozen_;
    }

    // Two-sided log-Gaussian length-scale prior (was env GPR_LS_PRIOR).
    /// The campaign's population prior on the log length scales per
    /// element pair (gpr/prior/PopulationPrior.h): a pair type the
    /// population has seen is anchored at its location with its width,
    /// both in the kernel's hierarchical prior and in the MAP anchor.
    void setPopulationPrior(priors::PopulationPrior prior)
    {
        population_prior_ = std::move(prior);
        population_prior_reported_ = false;
    }
    [[nodiscard]] const priors::PopulationPrior& populationPrior()
        const noexcept
    {
        return population_prior_;
    }
    /// Anchor the pair types the population has seen in the kernel's
    /// prior (log-Gaussian at the population's location and width);
    /// ~ls_k~ is the run's own scale per pair type and ~own_s2_log~ the
    /// run's own width (zero when it has none).
    void applyPopulationPrior(const AtomsConfiguration& conf_info,
                              const Eigen::VectorXd& ls_k, double own_s2_log);
    void setUseLsPrior(bool use) noexcept
    {
        use_ls_prior_ = use;
    }
    [[nodiscard]] bool getUseLsPrior() const noexcept
    {
        return use_ls_prior_;
    }
    /// Opt-in log-normal prior on magnSigma2 (PriorLogNormal). Off keeps
    /// the half-Student-t or half-Cauchy magnitude prior.
    void setUseLogNormalMagnPrior(bool use) noexcept
    {
        scg_opt_settings.map_use_lognormal_magn_prior = use;
        if (sexpat_cov_func) sexpat_cov_func->setUseLogNormalMagnPrior(use);
    }
    [[nodiscard]] bool useLogNormalMagnPrior() const noexcept
    {
        return sexpat_cov_func ? sexpat_cov_func->useLogNormalMagnPrior()
                               : scg_opt_settings.map_use_lognormal_magn_prior;
    }
    /// Floor each pair type's length-scale seed (and the MAP prior anchor
    /// rho0) at the covalent-bond descriptor scale 1/r_bond. The measured
    /// seed is the pair type's inverse-distance spread over the rows; a
    /// spectator pair that barely moves in the first rows gets a spread of
    /// 0.003 A^-1 where the fitted value is 0.1-0.3 (a static pair already
    /// falls back to the chemical scale, so the floor removes a cliff
    /// between "static" and "barely moving").
    void setLengthScaleSeedChemicalFloor(bool enabled) noexcept
    {
        ls_seed_chemical_floor_ = enabled;
    }
    [[nodiscard]] bool getLengthScaleSeedChemicalFloor() const noexcept
    {
        return ls_seed_chemical_floor_;
    }
    /// Hold the length scales in the fit of a single row, as every fit does
    /// for rows within one length scale of each other. The mean absorbs the
    /// energy of a single row, so the likelihood knows the amplitude only
    /// through its ratio to the squared length scale and favours a vanishing
    /// one. Free length scales follow it to their lower bound, and the
    /// posterior is the mean, without force and variance, away from the row.
    void setSingleRowHoldsLengthScales(bool enabled) noexcept
    {
        single_row_holds_length_scales_ = enabled;
    }
    [[nodiscard]] bool singleRowHoldsLengthScales() const noexcept
    {
        return single_row_holds_length_scales_;
    }

    // Marchildon-Zingg principled diagonal nugget (was env
    // GPR_PRINCIPLED_NUGGET).
    /// Robust rows: the Student-t degrees of freedom of the per-
    /// configuration observation model, fitted as a Gaussian scale
    /// mixture by one EM sweep per full-data rebuild (0 keeps the
    /// Gaussian likelihood).
    void setRobustNu(double nu) noexcept
    {
        robust_nu_ = std::isfinite(nu) && nu > 0.0 ? nu : 0.0;
    }
    [[nodiscard]] double robustNu() const noexcept
    {
        return robust_nu_;
    }
    /// E-step over the conditioned model: leave-one-geometry-out
    /// residuals of every training configuration, their squared
    /// Mahalanobis norm, and the extra noise the M-step registers with
    /// the likelihood. Returns true when any registered noise changed.
    bool updateRobustRowWeights(const Observation& full_observation);
    [[nodiscard]] const Eigen::VectorXd& robustResidualNormsForTesting()
        const noexcept
    {
        return robust_z2_;
    }
    [[nodiscard]] const Eigen::VectorXd& robustExtraNoiseForTesting()
        const noexcept
    {
        return robust_extra_;
    }
    /// Tied length scales. Pair types that refine a base type (environment
    /// sub-types of the element-and-role types) share the base type's
    /// length scale until likelihood evidence releases them. The quadratic
    /// gain screens a trial fit; accumulated realized gains must pay the
    /// Occam cost of one parameter, half the log of the row count. Accepted
    /// releases retain their independent scale within the pair-type layout.
    struct LengthScaleTies {
        std::vector<Index_t> parent;  ///< fine pair type -> base pair type
        std::vector<Index_t> leader;  ///< fine pair type -> leading member
        std::vector<bool> released;   ///< carries its own length scale
        /// Accumulated release evidence per fine type: Page's cumulative
        /// sum of the realized likelihood gains of a trial release less
        /// the Occam cost, floored at zero. A type is released when the
        /// sum reaches one Occam cost.
        std::vector<double> evidence;
        Index_t base_count = 0;
        bool valid = false;
        [[nodiscard]] Index_t count() const noexcept
        {
            return static_cast<Index_t>(parent.size());
        }
        bool operator==(const LengthScaleTies&) const = default;
    };
    /// Value snapshot of the learned parameter groups and their fit policy.
    /// It belongs to a chemical pair-type layout, independently of theta.
    struct LengthScaleFitState {
        bool operator==(const LengthScaleFitState&) const = default;

    private:
        friend class GaussianProcessRegression;
        LengthScaleTies ties;
        bool enabled = true;
    };
    [[nodiscard]] LengthScaleFitState lengthScaleFitState() const;
    void restoreLengthScaleFitState(const LengthScaleFitState& state);
    void configureLengthScaleTies(const AtomsConfiguration& configuration);
    [[nodiscard]] const LengthScaleTies& lengthScaleTies() const noexcept
    {
        return length_scale_ties_;
    }
    void setLengthScaleTies(bool enabled);
    /// Gives the tie member its own length scale, as the evidence screen
    /// does once it has accumulated enough.
    void releaseLengthScaleTieForTesting(Index_t member)
    {
        length_scale_ties_.released.at(static_cast<std::size_t>(member)) = true;
        refreshLengthScaleLeaders();
    }
    /// Curvature probes spent by the last length-scale tie screen, whether
    /// they were exact NLML Hessian-vector products (nlml_hessian_vector)
    /// rather than gradient differences, and the curvature the screen used
    /// for each candidate, in candidate order.
    [[nodiscard]] int lastTieScreenProbes() const noexcept
    {
        return last_tie_screen_probes_;
    }
    [[nodiscard]] bool lastTieScreenUsedHessianVector() const noexcept
    {
        return last_tie_screen_hessian_vector_;
    }
    [[nodiscard]] const std::vector<double>& lastTieScreenCurvatures()
        const noexcept
    {
        return last_tie_screen_curvatures_;
    }
    /// Whether the packed parameter vector of `length_count` log lengths is
    /// governed by ties.
    [[nodiscard]] bool lengthScaleTiesActive(
        Eigen::Index length_count) const noexcept
    {
        return use_length_scale_ties_ && length_scale_ties_.valid &&
               length_scale_ties_.count() == length_count;
    }
    /// Sets every tied member to its leader's log length (theta(1 + t)).
    void tieLengthScaleParameters(Eigen::VectorXd& theta) const;
    /// Pools a per-pair-type motion scale, sqrt of the summed feature
    /// variances of the type, over each tie group: every tied member takes
    /// the scale of the union of its group's pairs, the base type's own
    /// statistic, so a tied model seeds and anchors exactly as the base
    /// model does. Released types keep their own scale.
    void poolDescriptorScaleByTies(Eigen::VectorXd& scales) const;
    /// J^T g: each leader's gradient entry becomes the sum over its group,
    /// the derivative of the objective restricted to the tied subspace,
    /// and the held members' entries become zero.
    void reduceTiedLengthScaleGradient(Eigen::VectorXd& gradient) const;
    /// Recomputes the leaders from the released flags.
    void refreshLengthScaleLeaders();

    /// The pair-local tiles assemble the training covariance and contract
    /// its hyperparameter derivatives per configuration pair; off, the
    /// per-channel block geometry does both.
    void setPairLocalTiles(bool enabled) noexcept
    {
        use_pair_local_tiles_ = enabled;
    }
    [[nodiscard]] bool pairLocalTilesEnabled() const noexcept
    {
        return use_pair_local_tiles_;
    }
    /// Complete energy/gradient layouts assemble directional curvature from
    /// pair tiles, including a zero cutoff, with one owner per tile on
    /// distributed layouts. The switch follows the pair-local tiles unless
    /// set explicitly. Off, curvature rebuilds every channel-pair block.
    void setPairLocalDirectionalTiles(bool enabled) noexcept
    {
        use_pair_local_directional_tiles_ = enabled;
    }
    void setPrincipledNugget(bool use);
    /// Hold the principled nugget at its value for `observations` rows. The
    /// nugget otherwise changes with every row, which changes the whole
    /// diagonal, so no factor carrying it can be extended by a row. Frozen,
    /// a fixed-hyperparameter update appends (host and device) and equals a
    /// full factorization at that nugget.
    /// The value held is the one the current factor carries; without a
    /// factor, or without the principled nugget, nothing is frozen.
    void freezePrincipledNugget();
    void releasePrincipledNugget() noexcept
    {
        frozen_nugget_coefficient_ = -1.0;
    }
    [[nodiscard]] bool principledNuggetFrozen() const noexcept
    {
        return frozen_nugget_coefficient_ >= 0.0;
    }
    [[nodiscard]] bool getPrincipledNugget() const noexcept
    {
        return principled_nugget_;
    }

    // Condition-number cap for the principled nugget (was env GPR_KAPPA_MAX).
    // 0 (or <=1) selects detail::principledKappaMaxDefault() at the call site.
    void setKappaMax(double kappa_max) noexcept
    {
        kappa_max_ = kappa_max;
    }
    [[nodiscard]] double getKappaMax() const noexcept
    {
        return kappa_max_;
    }

    /// @brief Select the physical mean as one validated configuration.
    void setPhysicalPriorMeans(bool zbl, bool morse, const std::string& spec);

    void setUseZBLPriorMean(bool use)
    {
        setPhysicalPriorMeans(use, use_ff_prior_mean_, prior_mean_potential_);
    }
    [[nodiscard]] bool getUseZBLPriorMean() const noexcept
    {
        return use_zbl_prior_mean_;
    }

    /// Teng/Bao first-level Morse force-field prior mean. Default off.
    /// Mutually exclusive with ZBL at evaluation: Morse wins if both
    /// flags are set so the residual is not ZBL+Morse stacked.
    void setUseFFPriorMean(bool use)
    {
        setPhysicalPriorMeans(use_zbl_prior_mean_, use, prior_mean_potential_);
    }
    /// Quadratic mean carried by an accepted true-force secant. When a ZBL or
    /// Morse prior is already active the quadratic is the residual of that
    /// prior, and the two add: m(x) = m_prior(x) + q(x).
    void setSecantQuadraticPrior(const Eigen::VectorXd& position,
                                 const Eigen::VectorXd& gradient,
                                 const Eigen::MatrixXd& hessian,
                                 double reference_energy);
    void clearSecantQuadraticPrior() noexcept;
    struct SecantQuadraticPriorState {
        bool active = false;
        Eigen::VectorXd position;
        Eigen::VectorXd gradient;
        Eigen::MatrixXd hessian;
        double energy = 0.0;
    };
    [[nodiscard]] SecantQuadraticPriorState retainSecantQuadraticPrior() const;
    /// Reinstall a retained quadratic. The use counter is a running tally of
    /// what this model evaluated, not part of the quadratic, so it keeps
    /// every use made while another quadratic was installed.
    void restoreSecantQuadraticPrior(const SecantQuadraticPriorState& state);
    /// True when the ZBL or Morse prior mean is the one evaluation uses.
    [[nodiscard]] bool physicalPriorMeanActive() const noexcept
    {
        return priorMeanActive();
    }
    /// Exact energy and Cartesian gradient of that prior. False when neither
    /// prior is active.
    bool samplePhysicalPriorMean(const Eigen::VectorXd& position,
                                 double& energy,
                                 Eigen::VectorXd& gradient) const;
    [[nodiscard]] const Eigen::MatrixXd& secantQuadraticHessian() const;
    /// H_prior(x) v + H_q v, with either term absent when that mean is off.
    void addLayeredPriorHessianAction(const Eigen::VectorXd& position,
                                      const Eigen::VectorXd& direction,
                                      Eigen::VectorXd& action) const;
    [[nodiscard]] int secantQuadraticPriorUses() const noexcept
    {
        return secant_quadratic_prior_uses_;
    }
    [[nodiscard]] bool secantQuadraticPriorActive() const noexcept
    {
        return secant_quadratic_prior_active_;
    }
    [[nodiscard]] bool getUseFFPriorMean() const noexcept
    {
        return use_ff_prior_mean_;
    }

    /// @brief Residual prior mean from an rgpot potential spec.
    ///
    /// Empty restores the compiled default, which is no potential mean.
    /// The spec cannot be combined with the ZBL or Morse prior mean.
    void setPriorMeanPotential(const std::string& spec);
    [[nodiscard]] const std::string& priorMeanPotential() const noexcept
    {
        return prior_mean_potential_;
    }
    [[nodiscard]] std::uint64_t priorMeanEvaluations() const noexcept;
    [[nodiscard]] double priorMeanSeconds() const noexcept;

    void setLogTrainingGeometry(bool enabled) noexcept
    {
        log_training_geometry_ = enabled;
    }
    [[nodiscard]] bool getLogTrainingGeometry() const noexcept
    {
        return log_training_geometry_;
    }

    void setLogRankBlockCholesky(bool enabled) noexcept
    {
        log_rank_block_cholesky_ = false;
        if (enabled) {
            std::fprintf(stderr,
                         "warning: logRankBlockCholesky is deprecated and "
                         "ignored; rank-block Cholesky logging was removed\n");
        }
    }
    [[nodiscard]] bool getLogRankBlockCholesky() const noexcept
    {
        return log_rank_block_cholesky_;
    }

    void setScalapackBlockSize(int block_size) noexcept
    {
        scalapack_block_size_ = block_size;
        configureDistributedTrainingGrid();
    }
    [[nodiscard]] int getScalapackBlockSize() const noexcept
    {
        return scalapack_block_size_;
    }

    void setScalapackNprow(int nprow) noexcept
    {
        scalapack_nprow_ = nprow;
        configureDistributedTrainingGrid();
    }
    [[nodiscard]] int getScalapackNprow() const noexcept
    {
        return scalapack_nprow_;
    }

    void setCutlassPluginPath(std::string path)
    {
        cutlass_plugin_path_ = std::move(path);
    }
    [[nodiscard]] const std::string& getCutlassPluginPath() const noexcept
    {
        return cutlass_plugin_path_;
    }

    /// Switch the LAPLACE_SLICE arm between the doubling slice sampler
    /// (default, false) and the PSIS-Laplace sampler (Vehtari 2024,
    /// arXiv:1507.02646 v9).
    /// PSIS-Laplace replaces the slice's M*~5 Cholesky burst with K
    /// Cholesky decomps + a Pareto k_hat reliability check.
    void setUsePsisLaplace(bool use) noexcept
    {
        use_psis_laplace_ = use;
    }
    [[nodiscard]] bool getUsePsisLaplace() const noexcept
    {
        return use_psis_laplace_;
    }

    /// Switch the PSIS-Laplace sampler between random IS draws
    /// (default, false) and a deterministic axial CCD-style grid
    /// (true) of K = 1 + 2 p nodes placed at theta_MAP +/- sigma_j
    /// e_j on the principal axes of H^{-1}. Deterministic grid is
    /// np-reproducible; random IS retains MC variance per rank.
    /// Standard INLA Gaussian-mode quadrature (Rue 2009 sec 3.2,
    /// GPstuff INLA mode 0).
    void setUsePsisDeterministicGrid(bool use) noexcept
    {
        psis_laplace_opts_.deterministic_axial_grid = use;
    }
    [[nodiscard]] bool getUsePsisDeterministicGrid() const noexcept
    {
        return psis_laplace_opts_.deterministic_axial_grid;
    }

    /// Switch the LAPLACE_SLICE arm to the analytical INLA-Delta
    /// variance estimator (Rue 2009 sec 3.2; GPstuff INLA mode 0
    /// 'gaussian'). Replaces the per-call sampling/quadrature loop
    /// with the closed-form formula:
    ///   Var[mu(x*) | y] = Var_MAP(x*) + g(x*)^T H^{-1} g(x*),
    ///   g(x*)_j ~= k_cross^T dalpha/dtheta_j.
    /// SymPy proof D1-D7 in python/tests/test_sympy_inla_delta.py.
    /// Per-call cost O(p N n_q) (no per-call Cholesky); the slice/
    /// PSIS sampling burst is skipped entirely.
    void setUseDeltaMethod(bool use) noexcept
    {
        use_delta_method_ = use;
    }
    [[nodiscard]] bool getUseDeltaMethod() const noexcept
    {
        return use_delta_method_;
    }

    /// DELTA-method robustness knobs. The alpha-K Hessian Laplace
    /// correction
    ///   delta_var(x*)  =  g(x*)^T H^{-1} g(x*)
    /// where H is the NLML Hessian at theta_MAP, blows up when H is
    /// ill-conditioned (small min(diag(U_H)) at small training-set
    /// size). Observed 1e15-1e17 eV^2 on Baker-NEB 01_hcn outer iters
    /// 0 to 8 vs MAP variance of order 1 eV^2; the pure LAPLACE-SLICE
    /// arm without DELTA stays bounded. Two complementary guards
    /// applied inside calculateVarianceLaplaceSliceDelta:
    ///
    ///   delta_uh_min_diag : skip the correction (delta_var = 0)
    ///       when min(diag(U_H)) is below this floor. Default 1e-6.
    ///       Set <= 0 to disable.
    ///   delta_max_ratio   : cap per-query delta_var at this multiple
    ///       of max(magnSigma2, 1e-12). Default 100.0 (cap corrected
    ///       std dev at ~10x signal std dev). Set <= 0 to disable.
    ///
    /// Both default to active; bit-identical to the legacy DELTA path
    /// when both are set to 0.
    void setDeltaUHMinDiag(double v) noexcept
    {
        delta_uh_min_diag_ = v;
    }
    [[nodiscard]] double getDeltaUHMinDiag() const noexcept
    {
        return delta_uh_min_diag_;
    }
    void setDeltaMaxRatio(double v) noexcept
    {
        delta_max_ratio_ = v;
    }
    [[nodiscard]] double getDeltaMaxRatio() const noexcept
    {
        return delta_max_ratio_;
    }

    /// Random Fourier Features (RFF) layered predict path. Approximates
    /// the SE kernel with D_rff random cosine features, then solves
    /// Bayesian linear regression in the feature space. Per-call predict
    /// cost drops from O(N (D+1)) (cached MAP cross-cov + matvec) to
    /// O(D_rff D) (constant in N). Layered ON TOP of the LAPLACE_SLICE +
    /// INLA-Delta variance: the RFF mean replaces the cheap-mean MAP
    /// path; INLA-Delta still provides the calibrated variance for the
    /// gate. D_rff = 0 disables RFF (default; bit-identical to main).
    void buildRFFModel(const Observation& training_data, int D_rff);
    void calculatePotentialRFF(Observation& image);
    void calculateVarianceRFF(Observation& image);
    [[nodiscard]] int getRFFFeatures() const noexcept
    {
        return rff_features_;
    }
    [[nodiscard]] bool isRFFBuilt() const noexcept
    {
        return rff_model_.isBuilt();
    }

    /// Configure the layered RFF predict path. D_rff > 0 enables a fixed
    /// count and clears automatic selection. optimize() rebuilds the RFF
    /// model on the full observation after each successful SCG fit. 0
    /// disables (default; bit-identical when automatic selection is off).
    void setRFFFeaturesRequested(int D_rff)
    {
        if (D_rff < 0) {
            throw std::invalid_argument(
                "rff feature count must be non-negative");
        }
        rff_features_requested_ = D_rff;
        rff_auto_ = false;
        // 0 disables. When the exact factor is still the published
        // posterior, drop the layered feature model now so a Laplace-slice
        // mean matches a model that never requested features. When the
        // feature model replaced the exact solve it is the only posterior,
        // and the next full-data rebuild installs the exact one.
        if (D_rff == 0 && !rff_replaces_exact_) {
            rff_features_ = 0;
            rff_standardized_targets_ = false;
            rff_model_.clear();
        }
    }
    [[nodiscard]] int getRFFFeaturesRequested() const noexcept
    {
        return rff_features_requested_;
    }

    /// Opt-in choice of the feature count. A `force_tol_fraction` of 0
    /// derives the fraction from the gradient noise in the fit-split
    /// frame. Any other value must lie in [0, 1). The derived force
    /// tolerance is that noise's standard deviation. With the driver
    /// defaults (likelihood and standardized nugget at the 1e-4 gradient
    /// floor) it stays 0.01 eV/A while the fit-split energy scale is at
    /// most 1 eV, then grows with that scale. Selection refuses when the
    /// standard deviation is not strictly inside the 0.0514221 eV/A band
    /// tolerance, once the fit-split energy scale reaches 5.14221 eV. The
    /// default stays off, so a model that never calls this keeps the
    /// fixed-count path bit-identical.
    void enableRFFFeatureSelection(double force_tol_fraction = 0.0)
    {
        if (!std::isfinite(force_tol_fraction) || force_tol_fraction < 0.0 ||
            force_tol_fraction >= 1.0) {
            throw std::invalid_argument(
                "rff force tolerance fraction must be in [0, 1)");
        }
        rff_force_tol_fraction_ = force_tol_fraction;
        rff_features_requested_ = 0;
        rff_auto_ = true;
    }
    [[nodiscard]] bool rffFeatureSelectionAuto() const noexcept
    {
        return rff_auto_;
    }
    [[nodiscard]] double rffForceTolFraction() const noexcept
    {
        return rff_force_tol_fraction_;
    }
    /// Choose D on `observation` without installing it. The production
    /// cap is `kRFFValidationMemoryCapBytes`. A smaller cap is only a
    /// test of the refusal path.
    [[nodiscard]] RFFFeatureSelection selectRFFFeatures(
        const Observation& observation,
        std::uint64_t memory_cap_bytes = kRFFValidationMemoryCapBytes);
    [[nodiscard]] const RFFFeatureSelection& rffFeatureSelection()
        const noexcept
    {
        return rff_selection_;
    }

    /// Explicit mode selection. It outranks the optimization_alg string of
    /// any InputParameters applied later through initialize(), so a profile
    /// default cannot silently undo a run's configured mode.
    void setHyperparameterOptimizationMode(
        HyperparameterOptimizationMode mode) noexcept;
    friend PublicLayoutBytes libraryPublicLayout();
    friend PublicLayoutBytes consumerPublicLayout();
    /// Solver for HyperparameterOptimizationMode::RGMIN_OPT. Applies to
    /// the next mode selection as well as the live optimizer, so order
    /// of configuration does not matter.
    void setRgminMethod(rgmin_method_t m) noexcept;
    /// Posterior covariance conditioned on the training configurations
    /// nearest the query only (all channels of the `m` nearest in the
    /// pair-distance metric): the exact posterior of a GP that has seen a
    /// subset of the data, an upper bound in the Loewner order on the
    /// full posterior, at a cost in m rather than in the training size.
    /// Zero keeps the full solve. The subset factor is cached across the
    /// queries of one factor epoch that select the same configurations.
    void setVarianceSubsetConfigurations(int configurations) noexcept
    {
        variance_subset_configurations_ = std::max(0, configurations);
    }
    /// The configurations the subset posterior conditions on, chosen by
    /// the caller (the search footprint: every configuration the search
    /// measured and the seeds within their radius); empty falls back to
    /// the nearest-N rule above.
    /// The dimer supplies its search footprint as the subset.
    void setVarianceSubsetFootprint(bool enabled) noexcept
    {
        variance_subset_footprint_ = enabled;
    }
    [[nodiscard]] bool varianceSubsetFootprint() const noexcept
    {
        return variance_subset_footprint_;
    }
    void setVarianceSubsetConfigurationIds(std::vector<int> ids)
    {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        variance_subset_forced_ids_ = std::move(ids);
    }
    [[nodiscard]] const std::vector<int>& varianceSubsetConfigurationIds()
        const noexcept
    {
        return variance_subset_forced_ids_;
    }
    [[nodiscard]] std::size_t varianceSubsetQueriesForTesting() const noexcept
    {
        return variance_subset_queries_;
    }
    [[nodiscard]] std::size_t varianceSubsetFactorizationsForTesting()
        const noexcept
    {
        return variance_subset_factorizations_;
    }
    /// The anneal stage before the local MAP fit (AnnealStage.h): a box
    /// ensemble of `replicas` chains with `budget` work units, run on the
    /// first fit and on every `every`-th fit after it.
    /// `enabled` turns the stage on. A zero `budget` spends what the last
    /// local fit spent (at least one evaluation per independent, unpinned
    /// parameter plus one);
    /// a zero `every` runs the stage on the first full fit and then only
    /// on evidence against the surrogate (a measured force error at or
    /// above the force tolerance, or a local fit that did not converge);
    /// a positive `every` runs it on every such fit regardless. The box
    /// half-width is the length-scale prior's scale.
    /// A build without the anneal subproject refuses the stage instead of
    /// accepting the request and fitting without it.
    void setAnnealStage(bool enabled, std::size_t budget, std::size_t replicas,
                        std::size_t every, std::uint64_t seed)
    {
#ifndef USE_ANNEAL
        if (enabled)
            throw std::invalid_argument(
                "the anneal stage is not compiled into this build: configure "
                "with -Duse_anneal=enabled (the anneal subproject needs "
                "rgmin)");
#endif
        anneal_enabled_ = enabled;
        anneal_budget_ = budget;
        anneal_replicas_ = replicas == 0 ? 1 : replicas;
        anneal_every_ = every;
        anneal_seed_ = seed;
        anneal_fit_counter_ = 0;
        surrogate_contradicted_ = false;
    }
    /// Evidence against the surrogate at a measured point, the trigger of
    /// the next anneal stage under the evidence policy.
    void noteSurrogateContradiction() noexcept
    {
        surrogate_contradicted_ = true;
    }
    struct AnnealStageSummary {
        bool ran = false;
        bool failed = false;
        bool improved = false;
        double start_value = std::numeric_limits<double>::quiet_NaN();
        double value = std::numeric_limits<double>::quiet_NaN();
        std::size_t evaluations = 0;
        std::size_t gradients = 0;
        std::size_t hops = 0;
        /// Stages run by this model so far, and full fits seen (a fit
        /// call may hold more than one: a failed subset fit is retried on
        /// the full set).
        std::size_t runs = 0;
        std::size_t fits = 0;
        /// The budget and box half-width the last stage ran with.
        std::size_t budget = 0;
        double box_halfwidth = 0.0;
    };
    /// The last stage that ran, for diagnostics and tests.
    [[nodiscard]] const AnnealStageSummary& lastAnnealStage() const noexcept
    {
        return last_anneal_stage_;
    }
    /// Objective evaluations of the last hyperparameter fit.
    [[nodiscard]] std::size_t lastFitEvaluationsForTesting() const noexcept
    {
        return last_fit_evaluations_;
    }
    /// Fits the rgmin sessions opened with the previous fit's record.
    [[nodiscard]] std::size_t rgminWarmStartsForTesting() const noexcept;
    /// Curvature pairs the last rgmin fit transplanted from that record.
    [[nodiscard]] std::size_t rgminWarmPairsForTesting() const noexcept;
    /// Transplant the previous fit's record into the next fit (default
    /// true). The record is the accepted steps of the last converged fit
    /// as curvature pairs, taken only when the move they propose for the
    /// new gradient stays within the opening trust, and dropped when
    /// measured rows contradict the posterior
    /// (measuredRowsAgreeWithPosterior;
    /// funcmin::RgminOpt::setPersistentSession).
    void setRgminWarmStart(bool keep) noexcept
    {
        rgmin_warm_start_ = keep;
    }
    /// Drop the rgmin sessions' memory: the next fit starts cold. Called
    /// when the parameters move to another basin (an anneal stage).
    void forgetRgminSessions() noexcept;
    [[nodiscard]] HyperparameterOptimizationMode
    getHyperparameterOptimizationMode() const noexcept
    {
        return hyperparameter_optimization_mode_;
    }
    [[nodiscard]] const char* getHyperparameterOptimizerBackend()
        const noexcept;
    void setHyperparameterObjectiveMode(
        HyperparameterObjectiveMode mode) noexcept
    {
        hyperparameter_objective_mode_ = mode;
    }
    [[nodiscard]] HyperparameterObjectiveMode getHyperparameterObjectiveMode()
        const noexcept
    {
        return hyperparameter_objective_mode_;
    }
    /// True when the fitted objective is the Gaussian negative log marginal
    /// likelihood that evaluateNlmlHessianVector differentiates. False for
    /// leave-one-out objectives, for the residual diagonal correction, whose
    /// parameter-dependent shift the product omits, while HS-SVD's Q-form
    /// objective is active, for ScaLAPACK (the implementation requires a
    /// replicated inverse), and for subclasses that rescale the likelihood
    /// (Student-t).
    [[nodiscard]] virtual bool exactNlmlHessianVectorAvailable() const noexcept
    {
        return hyperparameter_objective_mode_ ==
                   HyperparameterObjectiveMode::NLML &&
               !use_correction_ &&
               !(use_hssvd_backend_ && use_hssvd_objective_contractions_ &&
                 hssvdObjectiveStampMatches() &&
                 !hssvd_objective_trace_via_cholesky_);
    }
    /// True when curvature_mode is nlml_hessian_vector. SCG curvature, the
    /// length-scale tie screen and the stationarity check then take their
    /// curvature from evaluateNlmlHessianVector. Where the product is not
    /// available or fails, each takes the finite_difference path instead:
    /// SCG's gradient probe, the tie screen's gradient differences and the
    /// stationarity check's gradient secant.
    [[nodiscard]] bool nlmlHessianVectorCurvatureRequested() const noexcept
    {
        return scg_opt_settings.curvature_mode ==
               ScgCurvatureMode::NLML_HESSIAN_VECTOR;
    }
    /// Times this model routed an nlml_hessian_vector request to the
    /// finite_difference path (a fit of an objective without the product,
    /// a tie screen or a stationarity check), each logged at report level 1.
    [[nodiscard]] int nlmlHessianVectorFallbacks() const noexcept
    {
        return nlml_hessian_vector_fallbacks_;
    }
    /// Counts and logs one such routing: `where` took the finite_difference
    /// path because of `why`.
    void noteNlmlHessianVectorFallback(const char* where, const char* why);

    /// Rows the hyperparameter optimizer fits on: the farthest-point
    /// subset of this many rows (plus the latest points) when the training
    /// set is larger, the full set otherwise. Nonpositive means every row.
    /// The canonical gprd value is 10, adaptively grown to 30 on detected
    /// instability; a 300-row band model then had its theta fitted on 10
    /// rows every outer iteration.
    void setOptimizationSubsetHistory(int rows) noexcept
    {
        fps_options.history = rows > 0 ? rows : std::numeric_limits<int>::max();
    }
    [[nodiscard]] int getOptimizationSubsetHistory() const noexcept
    {
        return fps_options.history;
    }
    /// @brief Number of latest configurations protected by FPS/DPP subset
    /// selection.
    [[nodiscard]] int getOptimizationLatestPoints() const noexcept
    {
        return fps_options.latest_points;
    }
    /// Policy for a subset fit that does not converge. True (default) refits
    /// on every retained row with every length scale active, which swaps the
    /// estimator for a different objective. False keeps the subset
    /// estimator: the feasible improvement (or the input theta) stands, and
    /// the all-rows fit runs only when the subset objective is not
    /// evaluable at either point, since the subset then carries no
    /// likelihood to optimize.
    void setSubsetFailureEscalation(bool enabled) noexcept
    {
        subset_failure_escalation_ = enabled;
    }
    [[nodiscard]] bool subsetFailureEscalation() const noexcept
    {
        return subset_failure_escalation_;
    }
    /// Largest distance, in log-hyperparameter units, the first step of a
    /// cold rgmin MAP fit may move the parameters
    /// (RgminOpt::setInitialLogMove). Zero leaves the first step to the solver.
    void setRgminInitialLogMove(double distance) noexcept
    {
        rgmin_initial_log_move_ = distance;
    }
    [[nodiscard]] double rgminInitialLogMove() const noexcept
    {
        return rgmin_initial_log_move_;
    }
    /// True (default) lowers the opening step of the whole cold session so
    /// its first trial moves at most the bound; false caps the first step
    /// only.
    void setRgminInitialLogMoveWholeSession(bool whole_session) noexcept
    {
        rgmin_initial_log_move_whole_session_ = whole_session;
    }
    /// Skip a hyperparameter fit whose objective the previous converged fit
    /// already minimized. The fitted theta depends on the fit subset and the
    /// start only: when an append leaves the selected rows unchanged and the
    /// model still holds the theta that fit returned, the fit has nothing to
    /// minimize and the new rows are conditioned at that theta. Default off.
    void setSkipUnchangedSubsetFit(bool enabled) noexcept
    {
        skip_unchanged_subset_fit_ = enabled;
    }
    [[nodiscard]] bool skipUnchangedSubsetFit() const noexcept
    {
        return skip_unchanged_subset_fit_;
    }
    /// Fits skipped because the subset and the theta were unchanged.
    [[nodiscard]] std::size_t unchangedSubsetFitSkipsForTesting() const noexcept
    {
        return unchanged_subset_fit_skips_;
    }
    /// Training configurations in the objective of the last hyperparameter
    /// fit (the farthest-point subset, or every row after an escalation).
    [[nodiscard]] std::size_t lastFitConfigurationsForTesting() const noexcept
    {
        return last_fit_configurations_;
    }
    /// True when the last ~optimize~ started from a theta outside the MAP
    /// amplitude barrier of the rows it fitted; such a fit cannot move and
    /// the caller should re-seed the hyperparameters.
    [[nodiscard]] bool lastWarmStartInfeasible() const noexcept
    {
        return last_warm_start_infeasible_;
    }
    /// The kernel hyperparameters as the optimizer sees them (log
    /// magnitude, log length scales); empty without a kernel.
    [[nodiscard]] Eigen::VectorXd fittedKernelParameters() const
    {
        return sexpat_cov_func != nullptr ? sexpat_cov_func->combineParameters()
                                          : Eigen::VectorXd();
    }

    void setHyperparameterActiveMaskForTesting(const std::vector<bool>& mask)
    {
        scg_opt_settings.active_parameters = mask;
    }
    void setScgMaxIterationsForTesting(Index_t max_iter) noexcept
    {
        scg_opt_settings.common.max_iter = max_iter;
    }
    /// Share the enclosing search deadline with every hyperparameter
    /// optimizer. A null limit removes the callback.
    void setWallClockLimit(std::shared_ptr<const WallClockLimit> limit)
    {
        wall_clock_limit_ = std::move(limit);
        scg_opt_settings.common.stop_requested =
            wall_clock_limit_
                ? std::function<bool()>([limit = wall_clock_limit_,
                                         execution = backend_context_] {
                      return optimizationDeadlineReached(limit, execution);
                  })
                : std::function<bool()>{};
    }
    /// Collective on the model's process group for distributed fitters.
    [[nodiscard]] bool wallClockLimitReached() const
    {
        return optimizationDeadlineReached(wall_clock_limit_, backend_context_);
    }
    void setResidualDiagonalCorrectionForTesting(bool use, double eps) noexcept
    {
        use_correction_ = use;
        correction_eps_ = eps;
    }
    /// Makes evaluateNlmlHessianVector fail while
    /// exactNlmlHessianVectorAvailable() stays true.
    void setNlmlHessianVectorFailureForTesting(bool fail) noexcept
    {
        fail_nlml_hessian_vector_for_testing_ = fail;
    }
    void setScgDampingLimitForTesting(double limit) noexcept
    {
        scg_opt_settings.lambda_limit = limit;
    }
    /// The fit's objective and step tolerances (the rgmin gradient
    /// tolerance is their minimum).
    void setFitTolerancesForTesting(double objective, double step) noexcept
    {
        scg_opt_settings.common.tolerance_func = objective;
        scg_opt_settings.common.tolerance_sol = step;
    }
    /// Backend of the hyperparameter objective and gradient. Auto takes
    /// the Krylov backend when its operation count, planned from the pivot
    /// residual of the last dense factor at this training order, the noise
    /// floor and the fit tolerances, undercuts the dense factor.
    enum class ObjectiveBackend { Auto, Dense, Krylov };
    /// Select the objective backend. Dense is the default; Auto and Krylov
    /// opt into approximate objectives on a dense training covariance.
    /// Krylov pivots its preconditioner to `rank`.
    void setObjectiveBackend(ObjectiveBackend backend, Eigen::Index rank = 0)
    {
        if (rank < 0)
            throw std::invalid_argument("Krylov rank must be nonnegative");
        objective_backend_override_ = backend;
        krylov_objective_.forced_rank = rank;
        krylov_objective_.plan = {};
        krylov_objective_.solver.reset();
        krylov_objective_.covariance.reset();
        last_objective_theta_.resize(0);
    }
    void setObjectiveBackendForTesting(ObjectiveBackend backend,
                                       Eigen::Index rank = 0)
    {
        setObjectiveBackend(backend, rank);
    }
    [[nodiscard]] ObjectiveBackend lastObjectiveBackend() const noexcept
    {
        return krylov_objective_.solver ? ObjectiveBackend::Krylov
                                        : ObjectiveBackend::Dense;
    }
    /// Krylov plan of the current training order: chosen, rank, flops of
    /// the plan and of the dense evaluation it was compared against.
    struct ObjectivePlan {
        Eigen::Index order = -1;
        bool krylov = false;
        Eigen::Index rank = 0;
        double krylov_flops = 0.0;
        double dense_flops = 0.0;
    };
    [[nodiscard]] ObjectivePlan objectivePlan() const noexcept
    {
        return krylov_objective_.plan;
    }
    [[nodiscard]] const linalg::linop::DenseResultCache&
    denseResultsForTesting() const noexcept
    {
        return dense_results_;
    }
    [[nodiscard]] std::size_t gradientReplicatedInverseEntriesForTesting()
        const noexcept
    {
        return gradient_replicated_inverse_entries_for_testing_;
    }
    /// The fit's step tolerance: a hyperparameter shift below it is one the
    /// optimizer itself treats as no move.
    [[nodiscard]] double fitStepTolerance() const noexcept
    {
        return scg_opt_settings.common.tolerance_sol;
    }
    [[nodiscard]] bool lastScgFallbackUsedForTesting() const noexcept
    {
        return last_scg_fallback_used_;
    }
    [[nodiscard]] bool scgStalledForTesting() const noexcept
    {
        return scg_stalled_;
    }
    /// A dimer search sets this so an L-BFGS recovery that does not lower
    /// the MAP objective is discarded and the SCG point is kept. A flat
    /// ridge otherwise moves the hyperparameters without a better fit.
    void setRequireScgFallbackImprovement(bool enabled) noexcept;
    [[nodiscard]] bool requiresScgFallbackImprovement() const noexcept;
    [[nodiscard]] bool lastScgHitIterationBudgetForTesting() const noexcept
    {
        return last_scg_exhausted_iteration_budget_;
    }
    [[nodiscard]] int lastFitIterations() const noexcept
    {
        return last_fit_iterations_;
    }
    /// Restarts of the last fit; only a marginal-likelihood fit restarts.
    [[nodiscard]] int lastFitRestarts() const noexcept
    {
        return last_fit_restarts_;
    }
    [[nodiscard]] const char* lastFitStopReason() const noexcept
    {
        return last_fit_stop_reason_;
    }

    /// Last raw marginal-likelihood objective of the current fit, before
    /// the MAP penalty. Non-finite when that evaluation was. NaN before
    /// the fit evaluates one.
    [[nodiscard]] double lastMarginalLikelihood() const noexcept
    {
        return last_marginal_likelihood_;
    }
    void resetLaplacePosteriorSignatureBuildsForTesting() const noexcept
    {
        laplace_posterior_signature_builds_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t laplacePosteriorSignatureBuildsForTesting()
        const noexcept
    {
        return laplace_posterior_signature_builds_for_testing_;
    }
    /// Multiplies the Cholesky factor of Laplace factor `index` by `scale`
    /// on the rank that owns it, building the posterior first. A scale far
    /// below 1 inflates the whitened cross covariance, so the stable
    /// variance of that factor is negative and is refused. Returns whether
    /// this rank owned and rescaled the factor.
    bool scaleLaplaceFactorForTesting(std::size_t index, double scale);
    void setForceFactorOwnerLaplaceMeanForTesting(bool value) noexcept
    {
        force_factor_owner_laplace_mean_for_testing_ = value;
    }
    /// Build the Laplace posterior if needed and mark every factor unusable,
    /// so that a mixture Hessian finds no factor to contract. False when no
    /// posterior can be built.
    [[nodiscard]] bool disableLaplaceFactorsForTesting();
    void resetLaplaceMeanBlockPartitionCallsForTesting() const noexcept
    {
        laplace_mean_block_partition_calls_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t laplaceMeanBlockPartitionCallsForTesting()
        const noexcept
    {
        return laplace_mean_block_partition_calls_for_testing_;
    }
    void resetIncrementalCholeskyCountersForTesting() const noexcept
    {
        incremental_cholesky_updates_for_testing_ = 0;
        full_cholesky_factorizations_for_testing_ = 0;
        serial_factor_reuses_for_testing_ = 0;
    }
    /// Drop any cached training covariance factor without altering fitted
    /// hyperparameters or output normalization, forcing the next conditioning
    /// call to build a full Cholesky factor.
    void invalidateTrainingFactorCache();
    [[nodiscard]] std::size_t incrementalCholeskyUpdatesForTesting()
        const noexcept
    {
        return incremental_cholesky_updates_for_testing_;
    }
    [[nodiscard]] std::size_t fullCholeskyFactorizationsForTesting()
        const noexcept
    {
        return full_cholesky_factorizations_for_testing_;
    }
    [[nodiscard]] std::size_t serialFactorReusesForTesting() const noexcept
    {
        return serial_factor_reuses_for_testing_;
    }
    /// True while the resident device posterior holds the training factor.
    /// The host C, L and a are then empty until a reader materializes them.
    [[nodiscard]] bool devicePosteriorLiveForTesting() const noexcept
    {
#ifdef GPR_LINALG_KOKKOS
        return hasDevicePosterior();
#else
        return false;
#endif
    }
    /// True while a Kokkos copy of the training factor is retained beside L.
    /// Host execution memory keeps the single Eigen factor and leaves this
    /// false. Device memory retains the copy.
    [[nodiscard]] bool residentTrainingFactorRetainedForTesting() const noexcept
    {
#ifdef GPR_LINALG_KOKKOS
        return static_cast<bool>(resident_training_factor_);
#else
        return false;
#endif
    }
    /// True when conditioning or an objective evaluation takes the device
    /// posterior, so host assembly counters and caches stay untouched.
    [[nodiscard]] bool devicePosteriorCapableForTesting() const
    {
#ifdef GPR_LINALG_KOKKOS
        return canUseDevicePosterior();
#else
        return false;
#endif
    }
    /// @brief Copy this model's active lower factor for diagnostics.
    /// Collective when the factor is distributed across MPI ranks.
    [[nodiscard]] EigenMatrix trainingLowerForTesting() const;

    /// @brief Return the training covariance, reconstructing it from the
    /// active factor when the backend keeps no dense host copy.
    /// Collective when the factor is distributed across MPI ranks.
    [[nodiscard]] EigenMatrix trainingCovarianceForTesting() const
    {
#ifdef GPR_LINALG_KOKKOS
        if (hasDevicePosterior()) {
            const EigenMatrix lower = trainingLowerForTesting();
            return lower * lower.transpose();
        }
#endif
        if (C.rows() > 0) return C;
        const EigenMatrix lower = trainingLowerForTesting();
        return lower * lower.transpose();
    }
    [[nodiscard]] std::size_t activeEnergyVarianceSolvesForTesting()
        const noexcept
    {
        return active_energy_variance_solves_for_testing_;
    }
    [[nodiscard]] std::size_t inverseDiagonalAppendsForTesting() const noexcept
    {
        return inverse_diagonal_appends_for_testing_;
    }
    [[nodiscard]] std::size_t bandInfluenceFactorReusesForTesting()
        const noexcept
    {
        return band_influence_factor_reuses_for_testing_;
    }
    [[nodiscard]] Eigen::VectorXd trainingInverseDiagonalForTesting() const
    {
        return unpermuteTrainingVector(trainingInverseDiagonalInFactorLayout());
    }
    [[nodiscard]] std::size_t inverseDiagonalBuildsForTesting() const noexcept
    {
        return inverse_diagonal_builds_for_testing_;
    }
    void resetHssvdAppendCountersForTesting() const noexcept
    {
        hssvd_append_updates_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t hssvdAppendUpdatesForTesting() const noexcept
    {
        return hssvd_append_updates_for_testing_;
    }
    void resetHssvdFactorizationCountersForTesting() const noexcept
    {
        hssvd_full_factorizations_for_testing_ = 0;
        distributed_hssvd_dual_kernel_factorizations_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t hssvdFullFactorizationsForTesting() const noexcept
    {
        return hssvd_full_factorizations_for_testing_;
    }
    void resetFullDataRebuildCountersForTesting() const noexcept
    {
        full_data_rebuilds_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t fullDataRebuildsForTesting() const noexcept
    {
        return full_data_rebuilds_for_testing_;
    }
    [[nodiscard]] Eigen::Index hssvdBasisObservationCountForTesting()
        const noexcept
    {
        return hssvd_basis_valid_ ? hssvd_basis_.numObs() : 0;
    }
#ifdef GPR_LINALG_SCALAPACK
    /// One-rank ScaLAPACK: the cached distributed Cholesky factor as a dense
    /// lower-triangular matrix (empty when absent or when nprocs > 1).
    [[nodiscard]] EigenMatrix wholeRankCachedCholeskyFactor() const;
#endif
    [[nodiscard]] const StableBasisND& hssvdBasisForTesting() const noexcept
    {
        return hssvd_basis_;
    }
    /// Design row and reduced coefficients of one HS-SVD energy prediction.
    /// The standardized energy is their dot product.
    [[nodiscard]] bool hssvdEnergyDesign(const FieldMatrixd& query,
                                         Eigen::VectorXd& design,
                                         Eigen::VectorXd& coeff) const;
    [[nodiscard]] double hssvdBasisConditionNumberForTesting() const noexcept
    {
        return hssvd_basis_valid_ ? hssvd_basis_.conditionNumber() : 0.0;
    }
    [[nodiscard]] double hssvdVarianceCalibrationFactorForTesting()
        const noexcept
    {
        return reportedVarianceCalibrationFactor();
    }
    void setHssvdVarianceCalibrationFactorForTesting(double factor) noexcept
    {
        hssvd_variance_calibration_factor_ = factor;
    }
    // Sets y_scale_ alone, without the validation of restoreOutputTransform
    // and without invalidating the factor, so a report can be asked for at a
    // scale no fit produces.
    void setOutputScaleForTesting(double scale) noexcept
    {
        y_scale_ = scale;
        publishVirtualObservationNoiseScale();
    }
    // Training-unit variance to physical units, y_scale^2 times the LOO
    // calibration. Non-finite or non-positive y_scale_ or calibration is
    // rejected with std::domain_error before modifying variance. A +inf entry
    // (uncertified) stays +inf: a factor that underflowed to 0 used to turn it
    // into NaN. When y_scale^2 times the calibration is not a finite normal
    // binary64, each entry is scaled as ((v y_scale) y_scale) calibration
    // instead, so a finite variance is not flushed to 0 by an underflowed
    // square; otherwise it is v times that factor, as before.
    void scaleTrainingVarianceToPhysical(
        Eigen::Ref<Eigen::VectorXd> variance) const;
    [[nodiscard]] double totalPosteriorNoiseVarianceForTesting() const noexcept
    {
        return totalPosteriorNoiseVariance();
    }
    /// The local projection before the PSD check, with a caller-supplied
    /// prior so the test can also exercise an inconsistent joint kernel.
    [[nodiscard]] bool hssvdLocalPosteriorCovarianceForTesting(
        const EigenMatrix& positions, const EigenMatrix& prior,
        EigenMatrix& K_post);
    [[nodiscard]] bool applyHssvdTrainingRowLatentVarianceForTesting(
        const EigenMatrix& positions, Eigen::VectorXd& variance,
        double total_sigma2) const
    {
        return applyHssvdTrainingRowLatentVariance(positions, variance,
                                                   total_sigma2);
    }
    void applyHssvdTrainingRowLatentCovarianceForTesting(
        const EigenMatrix& positions, EigenMatrix& covariance,
        double total_sigma2) const
    {
        applyHssvdTrainingRowLatentCovariance(positions, covariance,
                                              total_sigma2);
    }
    void setHssvdRetainedSpectrumForTesting(Eigen::MatrixXd psi,
                                            Eigen::VectorXd singular_values)
    {
        hssvd_basis_.setRetainedSpectrumForTesting(std::move(psi),
                                                   std::move(singular_values));
    }
    [[nodiscard]] double reportedVarianceCalibrationFactor() const noexcept
    {
        return hssvd_variance_calibration_factor_;
    }
    [[nodiscard]] bool hssvdObjectiveBasisValidForTesting() const
    {
        return ensureHssvdObjectiveTraceBasis();
    }
    [[nodiscard]] bool hssvdObjectiveTraceBasisMaterializedForTesting()
        const noexcept
    {
        return hssvd_objective_trace_basis_.size() > 0;
    }
    [[nodiscard]] Eigen::Index
    hssvdObjectivePendingReplicatedEntriesForTesting() const noexcept
    {
        return hssvd_objective_pending_covariance_.size();
    }
#ifdef GPR_LINALG_SCALAPACK
    [[nodiscard]] std::size_t
    hssvdObjectivePendingDistributedCapacityForTesting() const noexcept;
#endif
    [[nodiscard]] double hssvdObjectiveConditionNumberForTesting() const
    {
        return ensureHssvdObjectiveTraceBasis() ? 1.0 : 0.0;
    }
    [[nodiscard]] Eigen::Index hssvdObjectiveRankForTesting() const
    {
        return ensureHssvdObjectiveTraceBasis()
                   ? hssvd_objective_trace_basis_.cols()
                   : 0;
    }
    [[nodiscard]] double hssvdObjectiveTraceInvNoiseForTesting() const noexcept
    {
        return hssvd_objective_trace_inv_noise_;
    }
    [[nodiscard]] const StructuredPermutation& trainingPermutationForTesting()
        const noexcept
    {
        return training_permutation_;
    }
    [[nodiscard]] bool hssvdObjectiveUsesDirectInverseForTesting()
        const noexcept
    {
        return hssvd_objective_trace_direct_inverse_;
    }
    [[nodiscard]] bool hssvdObjectiveTraceViaCholeskyForTesting() const noexcept
    {
        return hssvd_objective_trace_via_cholesky_;
    }
    void resetLeaveOneOutObjectiveEvaluationsForTesting() const noexcept
    {
        leave_one_out_objective_evaluations_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t leaveOneOutObjectiveEvaluationsForTesting()
        const noexcept
    {
        return leave_one_out_objective_evaluations_for_testing_;
    }
    void resetLocalLooObjectiveEvaluationsForTesting() const noexcept
    {
        local_loo_objective_evaluations_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t localLooObjectiveEvaluationsForTesting()
        const noexcept
    {
        return local_loo_objective_evaluations_for_testing_;
    }
    [[nodiscard]] Eigen::Index hssvdDualForceWeightRowsForTesting()
        const noexcept
    {
        return hssvd_dual_force_jacobian_weights_.rows();
    }
    [[nodiscard]] Eigen::Index hssvdDualForceWeightColsForTesting()
        const noexcept
    {
        return hssvd_dual_force_jacobian_weights_.cols();
    }
    [[nodiscard]] bool hssvdDualAlphaKPreparedForTesting() const noexcept
    {
        return hssvd_dual_alpha_k_prepared_.valid;
    }
    void resetDistributedHssvdDualKernelAssemblyCallsForTesting() const noexcept
    {
        distributed_hssvd_dual_kernel_assemblies_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t
    distributedHssvdDualKernelAssemblyCallsForTesting() const noexcept
    {
        return distributed_hssvd_dual_kernel_assemblies_for_testing_;
    }
    void resetDistributedHssvdDualKernelFactorizationCallsForTesting()
        const noexcept
    {
        distributed_hssvd_dual_kernel_factorizations_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t
    distributedHssvdDualKernelFactorizationCallsForTesting() const noexcept
    {
        return distributed_hssvd_dual_kernel_factorizations_for_testing_;
    }
    /// Which posterior variance the model reports. Predictive is the
    /// classic get_variance.m definition (prior from the training covariance,
    /// so the likelihood nugget is included). Latent removes the likelihood
    /// diagonal and reports the variance of the latent function, the quantity
    /// an acquisition compares against the nugget; the stable-basis dual path
    /// always builds its prior from the kernel alone, so Latent makes every
    /// backend agree.
    enum class VarianceConvention { Predictive, Latent };
    /// Predict the mean through the inverse-distance descriptor form of the
    /// kernel on every backend. The descriptor form is a reparametrisation
    /// of the Sexpat kernel (their predictions agree to rounding), and its
    /// per-row cost is O(n_feat * dof) against the O((1+dof)^2 * n_pairs)
    /// Cartesian joint-block assembly.
    void setDescriptorPredictor(bool enabled) noexcept
    {
        descriptor_predictor_enabled_ = enabled;
    }
    void setVarianceConvention(VarianceConvention convention) noexcept
    {
        variance_convention_ = convention;
    }
    [[nodiscard]] VarianceConvention varianceConvention() const noexcept
    {
        return variance_convention_;
    }
    /// Name of the hyperparameter fit in force, for the run report.
    [[nodiscard]] const char* hyperparameterOptimizationModeName()
        const noexcept
    {
        switch (hyperparameter_optimization_mode_) {
            case HyperparameterOptimizationMode::INLA:
                return "inla";
            case HyperparameterOptimizationMode::MAP_LBFGS:
                return "map_lbfgs";
            case HyperparameterOptimizationMode::RGMIN_SCG:
                return "rgmin_scg";
            case HyperparameterOptimizationMode::RGMIN_OPT:
                return "rgmin";
            case HyperparameterOptimizationMode::SCG:
                return "scg";
        }
        return "unknown";
    }
    /// Newton (RFO) iterations taken by the most recent INLA mode search.
    [[nodiscard]] std::size_t lastInlaIterations() const noexcept
    {
        return last_inla_iterations_;
    }
    void calculateInlaModeLogBoundsForTesting(const Eigen::VectorXd& theta_seed,
                                              double min_lengthscale,
                                              const EigenMatrix& x,
                                              const Eigen::VectorXd& y,
                                              Eigen::VectorXd& lower,
                                              Eigen::VectorXd& upper) const
    {
        calculateInlaModeLogBounds(theta_seed, min_lengthscale,
                                   inlaMaxLogMagnSigma2(x, y, theta_seed),
                                   lower, upper);
    }
    [[nodiscard]] double inlaMinimumLengthScaleForTesting(double range_x) const
    {
        return inlaMinimumLengthScale(range_x);
    }
    [[nodiscard]] bool computeInlaPosteriorModeForTesting(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, Eigen::VectorXd& theta_mode,
        const TrainingKernelGeometry* training_geom)
    {
        return computeInlaPosteriorMode(x, x_ind, y, theta_mode, training_geom);
    }
    [[nodiscard]] bool hssvdDualKernelActiveForTesting() const noexcept
    {
        return hssvd_dual_kernel_;
    }
    [[nodiscard]] bool assembleHssvdDualFullCrossCovarianceForTesting(
        const EigenMatrix& positions, EigenMatrix& Kstar) const
    {
        return assembleHssvdDualFullCrossCovariance(positions, Kstar, nullptr);
    }
    /// @brief The whitened panel L^{-1} K(X, x*) and prior diagonal that the
    /// dense Cholesky marginal variance of @p positions reduces, built by the
    /// same assembly and triangular solve as calculateVariance.
    /// @return False without a dense training factor.
    [[nodiscard]] bool denseVariancePanelForTesting(
        const EigenMatrix& positions, EigenMatrix& whitened,
        Eigen::VectorXd& prior) const;
    /// @brief The dual-kernel cross covariance and prior diagonal that the
    /// HS-SVD variance routes contract; @p energy_only selects the energy
    /// columns the energy gate reads.
    [[nodiscard]] bool assembleHssvdDualCrossCovarianceForTesting(
        const EigenMatrix& positions, EigenMatrix& Kstar,
        Eigen::VectorXd& prior_diag, bool energy_only) const
    {
        return assembleHssvdDualCrossCovariance(positions, Kstar, &prior_diag,
                                                energy_only);
    }
    [[nodiscard]] bool assembleHssvdDualTrainingKernelForTesting(
        EigenMatrix& kernel) const
    {
        return assembleHssvdDualTrainingKernel(hssvd_train_qtil_,
                                               hssvd_train_jtil_, kernel);
    }
#ifdef GPR_LINALG_SCALAPACK
    [[nodiscard]] bool assembleHssvdDualDistributedTrainingKernelForTesting(
        EigenMatrix& kernel)
    {
        std::vector<double> kernel_dist;
        int desc[9];
        int nobs = 0;
        if (!assembleHssvdDualTrainingKernelDistributed(
                R_matrix, R_indices, kernel_dist, desc, nobs)) {
            return false;
        }
        EigenMatrix gathered = backend().distributed().gather(
            kernel_dist.data(), desc, nobs, nobs);
        kernel = hasTrainingPermutation() ? gpr::unpermuteSymmetricMatrix(
                                                gathered, training_permutation_)
                                          : std::move(gathered);
        return kernel.allFinite();
    }
#endif
    [[nodiscard]] Eigen::Index hssvdLastLocalActiveSetConfigCountForTesting()
        const noexcept
    {
        return hssvd_last_local_active_set_config_count_for_testing_;
    }
    [[nodiscard]] Eigen::Index
    hssvdLastLocalActiveSetObservationCountForTesting() const noexcept
    {
        return hssvd_last_local_active_set_observation_count_for_testing_;
    }
    [[nodiscard]] double hssvdLastLocalActiveSetConditionNumberForTesting()
        const noexcept
    {
        return hssvd_last_local_active_set_condition_for_testing_;
    }
    [[nodiscard]] Eigen::Index hssvdLastLocalPosteriorConfigCountForTesting()
        const noexcept
    {
        return hssvd_last_local_posterior_config_count_for_testing_;
    }
    [[nodiscard]] Eigen::Index
    hssvdLastLocalPosteriorObservationCountForTesting() const noexcept
    {
        return hssvd_last_local_posterior_observation_count_for_testing_;
    }
    [[nodiscard]] double hssvdLastLocalPosteriorConditionNumberForTesting()
        const noexcept
    {
        return hssvd_last_local_posterior_condition_for_testing_;
    }
    void resetDistributedTrainingCovarianceAssemblyCallsForTesting()
        const noexcept
    {
        distributed_training_covariance_assemblies_for_testing_ = 0;
    }
    [[nodiscard]] std::size_t
    distributedTrainingCovarianceAssemblyCallsForTesting() const noexcept
    {
        return distributed_training_covariance_assemblies_for_testing_;
    }

    /// Dispatched predict: routes to calculatePotential (MAP) or
    /// calculatePotentialLaplace based on uncertainty_mode_. This is what
    /// AtomicDimer / GPNEB should call; the explicit non-dispatched
    /// methods stay available for direct use (e.g. tests).
    void calculatePotentialDispatched(Observation& image1);

    /// One dispatched mean predict for B same-composition queries.
    /// Stacks the query rows, assembles one cross-covariance, writes
    /// each query's energy and gradient. Empty or mixed-D lists are a
    /// no-op. Sequential calculatePotentialDispatched on the same
    /// queries must match.
    void calculatePotentialBatch(std::vector<Observation*> queries);

    /// One dispatched variance predict for B same-composition queries.
    void calculateVarianceBatch(std::vector<Observation*> queries);

    /// Monotone generation of the fitted posterior. Both full-data fits and
    /// conditioning on new observations advance the generation.
    [[nodiscard]] std::uint64_t factorEpoch() const noexcept
    {
        return factor_epoch_;
    }
    [[nodiscard]] std::size_t varianceSolveCacheHitsForTesting() const noexcept
    {
        return variance_solve_cache_hits_for_testing_;
    }

    /// Laplace-mixture predictive variance (law of total variance over the
    /// CCD grid centred at theta*). Same shape contract as calculateVariance:
    /// writes per-test-point variance into image1.E (N_im scalars) and
    /// per-dim gradient variance into image1.G (N_im x D). Falls back to
    /// calculateVariance (MAP) if no Laplace fit can be built.
    void calculateVarianceLaplace(Observation& image1);

    /// Dispatched variance: calculateVariance (MAP) or
    /// calculateVarianceLaplace based on uncertainty_mode_. Dimer certificate
    /// consumers call this when both energy and force variance are required.
    void calculateVarianceDispatched(Observation& image1);

    /// Stable-basis posterior energy variance, consistent with the HS-SVD
    /// mean. var(x*) = k(x*,x*) - k*^T (K+sigma2 I)^{-1} k* via the eigen-form;
    /// inflates to magnSigma2 where x* leaves the training data, fixing the
    /// over-confidence of routing the mean through the stable basis while the
    /// variance still came from the Laplace/Cholesky path. Writes energy
    /// variance into image1.E (calculateVariance convention). Requires the
    /// serial factorize (A_train retained); callers fall back otherwise.
    void calculateVarianceHssvd(Observation& image1);

    /// Compute the latent joint posterior covariance of energy and gradient
    /// channels at query positions in physical output units. Channel order
    /// matches Observation: energies for every query, followed by each
    /// gradient column.
    void calculateObservationPosteriorCovariance(const EigenMatrix& positions,
                                                 EigenMatrix& K_post,
                                                 bool allow_hssvd_local = true);
    /// Physical Gaussian measurement variance, including jitter, in the joint
    /// energy-gradient channel order used for sequential conditioning.
    [[nodiscard]] Eigen::VectorXd calculateObservationNoiseDiagonal(
        const EigenMatrix& positions) const;
    /// Force-variance reduction from a complete energy-gradient query. Active
    /// residuals evaluate one target geometry at a time, preserving the full
    /// posterior and the background's joint query subset.
    [[nodiscard]] std::optional<JointObservationVarianceReduction>
    calculateObservationForceVarianceReduction(
        const EigenMatrix& positions, Eigen::Index candidate_query,
        const std::vector<Eigen::Index>& target_queries, double noise_variance,
        bool allow_hssvd_local = true);
    /// Posterior cross covariance of the joint channels of `left` against
    /// `right`, or its contraction with `mean_weights`; public for the tests
    /// of the subset-conditioned posterior.
    void calculateBackgroundObservationPosteriorCrossCovariance(
        const EigenMatrix& left, const EigenMatrix& right,
        EigenMatrix& covariance, const Eigen::VectorXd* mean_weights = nullptr);

    /// Latent variance of a linear energy-gradient observation in physical
    /// units. Weights use the joint channel order above. A configured variance
    /// subset matches the joint covariance; otherwise contraction precedes
    /// the global posterior solve. Reporting noise and calibration are absent.
    [[nodiscard]] double calculateObservationFunctionalVariance(
        const EigenMatrix& positions, const Eigen::VectorXd& weights);

    /// Condition the fitted full GP plus an independent active kernel on the
    /// appended rows of a cumulative observation history. The full-fit prefix
    /// must match exactly. Each call conditions on that suffix once, using the
    /// same frozen background. A null kernel gives sequential conditioning.
    /// Kernel outputs use physical energy-gradient covariance units.
    [[nodiscard]] bool conditionActivePosterior(
        const Observation& full_observation,
        std::shared_ptr<const KernelOperator> active_kernel = {});
    [[nodiscard]] bool hasActivePosterior() const noexcept
    {
        return static_cast<bool>(active_posterior_);
    }
    [[nodiscard]] Eigen::Index activePosteriorObservationCount() const noexcept;

    /// Optimize an independent correction on the appended observations using
    /// the conditional likelihood and the configured MAP priors. The fitted
    /// background and its output transform remain fixed. False requests a full
    /// refit when the correction cannot reach stationarity.
    [[nodiscard]] bool fitActivePosterior(
        const Observation& full_observation,
        const std::vector<bool>& active_lengths,
        bool compare_cartesian_residual = false);

    /// Condition the fixed active kernel on an extended observation suffix.
    /// Returns false when a full fit must replace the retained background.
    [[nodiscard]] bool refreshActivePosterior(
        const Observation& full_observation);

    /// Retain an immutable active correction and its full-fit observation
    /// prefix while this model is borrowed by another search phase.
    class ActivePosteriorRestorePoint {
        friend class GaussianProcessRegression;
        struct State;
        std::shared_ptr<const State> state_;
    };
    [[nodiscard]] ActivePosteriorRestorePoint retainActivePosterior() const;
    /// Recondition the retained correction after restoring its background
    /// parameters and output coordinates. False denotes an empty restore
    /// point; incompatible ownership, coordinates, or observations throw.
    [[nodiscard]] bool restoreActivePosterior(
        const ActivePosteriorRestorePoint& point,
        const Observation& full_observation);

    /// Own a fixed pair-kernel snapshot with zero metric weights for inactive
    /// lengths. Theta contains log signal variance in physical output units,
    /// followed by log descriptor lengths in the full pair-type order.
    [[nodiscard]] std::shared_ptr<const KernelOperator>
    makeActiveCovarianceOperator(const Eigen::VectorXd& theta,
                                 const std::vector<bool>& active_lengths) const;

    /// Has a full or conditional hyperparameter fit been accepted?
    /// Trust decisions require a fitted posterior with calibrated parameters.
    /// True when a full-data rebuild on ~observations~ configurations
    /// would append to the cached distributed factor instead of
    /// refactorizing: the factor is live, the design grows, and the
    /// kernel parameters are those it was built with.
    bool trainingFactorAppendable(Eigen::Index observations) const;
    /// Which path a fixed-hyperparameter refresh with one more observation
    /// would take, for a log line: the active correction, the device
    /// posterior and whether the factor can be appended to.
    [[nodiscard]] std::string conditioningPathSummary(
        Eigen::Index observations) const;
    /// Drop the active correction and condition the background posterior on
    /// every observation at the fitted hyperparameters. A caller that will
    /// append many rows (the dimer's soft-mode walk) then conditions each in
    /// O(n^2) instead of refitting an active set that grows with every row.
    void foldActivePosterior(const Observation& all_observations)
    {
        if (!active_posterior_) return;
        active_posterior_.reset();
        ++factor_epoch_;
        updateModelWithFullData(all_observations);
    }
    /// Rebuilds that appended to the cached distributed factor.
    [[nodiscard]] std::size_t distributedFactorAppendsForTesting()
        const noexcept
    {
        return distributed_factor_appends_for_testing_;
    }

    bool hasBeenOptimized() const
    {
        return has_been_optimized_;
    }

    /**
     * @brief Set the numerical diagonal jitter variance.
     *
     * The value must be finite. Zero adds nothing to the factor. A non-finite
     * value is rejected so it cannot be omitted by the positive-jitter test
     * and replaced by that zero-jitter posterior.
     */
    inline void setJitterSigma2(double value);

    /// Configured numerical diagonal jitter variance.
    [[nodiscard]] double getJitterSigma2() const noexcept
    {
        return jitter_sigma2;
    }

    /// Set the NEB chain image count so optimize() can apply
    /// image-count-adaptive length-scale controls where configured.
    inline void setChainImageCount(int n)
    {
        chain_image_count_ = n;
    }

    /// Absolute kernel length-scale floor for the MAP projection
    /// domain. Callers set it to the finest PES structure their
    /// sampling stencil resolves (the dimer sets its finite-difference
    /// stencil diameter); 0 disables the floor.
    inline void setLengthscaleFloor(double floor)
    {
        lengthscale_floor_ = floor;
    }
    [[nodiscard]] inline double getLengthscaleFloor() const noexcept
    {
        return lengthscale_floor_;
    }

    /**
     * @brief Set parameters of the GPR model.
     */
    inline void setParameters(const GPRSetup& parameters);

    [[nodiscard]] inline LikGaussian& getLikGaussian();
    [[nodiscard]] inline const LikGaussian& getLikGaussian() const;

    [[nodiscard]] inline SexpatCF& getSexpAtCovarianceFunction();
    [[nodiscard]] inline const SexpatCF& getSexpAtCovarianceFunction() const;

    /// Configure this regression as a fixed-chart local molecular GP. The
    /// ordinary dense joint energy-gradient posterior remains active, while
    /// feature paths specialized to inverse-distance Sexpat geometry are
    /// disabled. Local chart models inherit or set their scalar kernel
    /// parameters and condition without a separate hyperparameter optimizer.
    void setInternalCoordinateChart(
        std::shared_ptr<const geometry::InternalCoordinateChart> chart,
        double length_scale);

    /// Attach a fitted heat component and select its exact execution paths.
    /// The component retains its own reference geometry and pair metric.
    void setGeodesicHeatPrior(
        std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel);

    /// Fit the nonnegative amplitude of an additive geodesic heat covariance
    /// against the current noisy base GP by exact joint energy-gradient
    /// marginal likelihood, including its configured diagonal nugget. The
    /// base can be inverse-distance Sexpat or a chart pullback; a zero
    /// optimum retains that base covariance.
    [[nodiscard]] double fitGeodesicHeatPrior(const Coord& reference_path,
                                              const Observation& training_data);

    /// Remove the additive geodesic covariance and restore the configured
    /// base-kernel execution backend for hyperparameter fitting.
    void clearGeodesicHeatPrior();

    /// Match one isotropic intrinsic length to the fitted global kernel's
    /// mean force variance in a nonredundant molecular tangent space. Returns
    /// no value when the chart or projected force metric is not positive and
    /// finite.
    [[nodiscard]] std::optional<double> inferInternalCoordinateLengthScale(
        const geometry::InternalCoordinateChart& chart) const;

    /// Live physical output-noise variance of the fitted model (the value the
    /// resolution-limit admission threshold and RFF path consume).
    [[nodiscard]] double getSigma2() const noexcept
    {
        return sigma2;
    }

    /// @brief Curvature information floor in physical output units.
    ///
    /// d = l_min * sqrt(noise / signal) / 2. The posterior curvature
    /// recoverable from observations spaced d apart halves there, so a
    /// closer row adds no curvature information at the live noise and only
    /// degrades conditioning. noise is the physical variance from
    /// getSigma2(). The kernel stores its signal coefficient in training
    /// units, so the physical signal is that coefficient times the squared
    /// output scale. The scale itself has to be finite and positive, and
    /// its square has to be a finite positive value, or the floor is unset.
    /// outputVarianceScaleSquared maps an invalid scale to 1. This floor
    /// does not use that fallback, so an invalid scale leaves the floor
    /// unset for every caller. At scale 1 the training coefficient and the
    /// physical signal coincide.
    ///
    /// Returns a non-positive value when the model cannot state one.
    [[nodiscard]] double informationResolutionFloor() const noexcept
    {
        if (sexpat_cov_func == nullptr) return -1.0;
        const double magn = sexpat_cov_func->getMagnSigma2();
        const double noise = sigma2;
        const double scale = y_scale_;
        const double scale_squared = scale * scale;
        const double signal = std::isfinite(scale) && scale > 0.0 &&
                                      std::isfinite(scale_squared) &&
                                      scale_squared > 0.0
                                  ? magn * scale_squared
                                  : std::numeric_limits<double>::quiet_NaN();
        const auto& lengths = sexpat_cov_func->getLengthScaleRef();
        if (lengths.size() == 0 || !std::isfinite(signal) || !(signal > 0.0) ||
            !std::isfinite(noise) || !(noise > 0.0))
            return -1.0;
        const double l_min = lengths.minCoeff();
        if (!std::isfinite(l_min) || !(l_min > 0.0)) return -1.0;
        const double d = 0.5 * l_min * std::sqrt(noise / signal);
        return std::isfinite(d) ? d : -1.0;
    }

    /// Physical diagonal regularisation of the training covariance: the
    /// Gaussian likelihood variance plus the numerical jitter, both mapped
    /// to the physical output frame. The posterior variance of a trained row
    /// is bounded by this total, so a force-readiness ceiling built from
    /// getSigma2() alone sits below the variance a fully resolved band can
    /// reach whenever the jitter is not negligible.
    [[nodiscard]] double getPhysicalTotalDiagonalRegularization() const noexcept
    {
        const double likelihood =
            lik_gaussian != nullptr ? lik_gaussian->getSigma2() : 0.0;
        const double total =
            (std::isfinite(likelihood) && likelihood > 0.0 ? likelihood : 0.0) +
            (std::isfinite(jitter_sigma2) && jitter_sigma2 > 0.0 ? jitter_sigma2
                                                                 : 0.0);
        if (!(total > 0.0))
            return std::isfinite(sigma2) && sigma2 > 0.0 ? sigma2 : 0.0;
        return trainingToPhysicalNoiseVariance(total);
    }

    /// Training-diagonal Gaussian likelihood variance sigma_n^2.
    /// Output standardization stores the physical likelihood divided by
    /// the squared output scale on this diagonal. Reported energy variance
    /// and the joint observation covariance are multiplied by that squared
    /// scale, so the restricted-variance acquisition floor in those units is
    /// this value times the squared output scale. The SE signal scale is
    /// SexpatCF::getMagnSigma2().
    [[nodiscard]] double likelihoodNoiseVariance() const noexcept;

    [[nodiscard]] inline ConstantCF& getConstantCovarianceFunction();
    [[nodiscard]] inline const ConstantCF& getConstantCovarianceFunction()
        const;

    [[nodiscard]] inline Index_t getNumberOfPotentialCalls() const;

    /// Read-only accessors for training-state members consumed by downstream
    /// Laplace / TCOV-INLA helpers.
    [[nodiscard]] const EigenMatrix& getL() const
    {
#ifdef GPR_LINALG_KOKKOS
        materializeDeviceFactor();
#endif
        return L;
    }
    /// A usable training Cholesky factor exists for the
    /// linalg::forward_solve / back_solve consumers: either the dense
    /// member L matches the training rows, or (ScaLAPACK backend) the
    /// factor lives replicated-distributed in the DistributedState cache and
    /// is owned by this model.
    /// The scalapack cholesky() caches the factor and empties the dense
    /// member, and every triangular solve consults the cache first, so an
    /// empty dense L with a matching cache is fully functional; guards
    /// that compare getL().rows() against the training size bail on
    /// exactly that valid state.
    [[nodiscard]] bool hasTrainingCholeskyFactor(
        Eigen::Index expected_rows) const noexcept;
    /// Move this model's distributed training factor out of the process-wide
    /// ScaLAPACK solve slot while another GP owns it.
    bool parkTrainingCholeskyFactor();
    /// Reactivate a materialized posterior without rebuilding its joint
    /// energy-gradient covariance. Eigen factors and HS-SVD posteriors are
    /// already object-local; ScaLAPACK factors are restored into its solve
    /// slot.
    bool activateMaterializedPosterior();
    /// Associate the live ScaLAPACK factor with this GP after a materialize.
    void claimActiveTrainingCholeskyFactor();
    [[nodiscard]] const Eigen::VectorXd& getAlpha() const
    {
#ifdef GPR_LINALG_KOKKOS
        materializeDeviceAlpha();
#endif
        return a;
    }
    [[nodiscard]] const EigenMatrix& getRMatrix() const noexcept
    {
        return R_matrix;
    }
    [[nodiscard]] const Eigen::VectorXd& getRIndices() const noexcept
    {
        return R_indices;
    }
    [[nodiscard]] bool hasTrainingPermutation() const;
    [[nodiscard]] EigenMatrix rowsInTrainingFactorLayout(
        const EigenMatrix& input) const;
    [[nodiscard]] EigenMatrix symmetricMatrixInTrainingFactorLayout(
        const EigenMatrix& input) const;

protected:
    /**
     * @brief Calculate posterior mean prediction w.r.t energy.
     * This function mimics the following step from the MATLAB code:
     *   a = L'\(L\[E_all;G_all(:)]);
     */
    void calculatePosteriorMeanPrediction();
    void calculatePosteriorMeanPrediction(const Eigen::VectorXd& y);

    /**
     * @brief Posterior mean prediction w.r.t energy.
     * This function mimics the following step from the MATLAB code:
     *   b = L\[E_all;G_all(:)];
     */
    void calculateMeanPrediction(const Eigen::VectorXd& y);

    /**
     * @brief Evaluate the gradient of energy (GP_E) for Gaussian Process.
     *
     * This function takes a full GP parameter vector W, GP structure GP, a
     * matrix X of input vectors and a matrix Y of target vectors, and evaluates
     * the gradient G of the energy function (gp_e). Each row of X corresponds
     * to one input vector and each row of Y corresponds to one target vector.
     *
     * @param x Matrix of coordinates
     * @param x_ind Per-row observation type or derivative-channel indices
     * @param y Vector of energy and gradients
     * @param gradient Calculated new gradient
     */
    // i.e. gp_g
    virtual void evaluateGradient(const EigenMatrix& x,
                                  const Eigen::VectorXd& x_ind,
                                  const Eigen::VectorXd& y,
                                  Eigen::VectorXd& gradient);
    void evaluateGradientWithGeometry(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, Eigen::VectorXd& gradient,
        const TrainingKernelGeometry* training_geom);

    [[nodiscard]] Eigen::Index covarianceParameterCount() const;
    [[nodiscard]] bool currentThetaIncludesLikelihoodNoise() const noexcept;

    void prepareTrainingPermutation(const Eigen::VectorXd& x_ind);
    void prepareTrainingPermutationLocal(const Eigen::VectorXd& x_ind);
    [[nodiscard]] EigenMatrix permuteTrainingRows(
        const EigenMatrix& input) const;
    [[nodiscard]] Eigen::VectorXd permuteTrainingVector(
        const Eigen::VectorXd& input) const;
    /// Inverse of permuteTrainingVector: returns @p input mapped back to
    /// the caller training-row order. Identity when no permutation is
    /// active. Used by tests and by mixture-mean predict paths that need
    /// posterior alpha in the caller's index space.
    [[nodiscard]] Eigen::VectorXd unpermuteTrainingVector(
        const Eigen::VectorXd& input) const;
    /// First and second derivatives of the learned likelihood noise variance
    /// along @p direction: the rigid-block covariance derivatives of the
    /// rigid-null deflated objective, whose rigid block is noise alone.
    [[nodiscard]] std::pair<double, double> rigidNoiseDerivatives(
        const Eigen::VectorXd& direction) const;

    /**
     * @brief Evaluate the energy function (un-normalized negative log marginal
     * posterior)
     *
     * This function takes a Gaussian process structure GP together with a
     * matrix X of input vectors and a matrix Y of targets, and evaluates the
     * energy function E. Each row of X corresponds to one input vector and each
     * row of Y corresponds to one target vector.
     *
     * The energy is minus log posterior cost function:
     *  E = EDATA + EPRIOR = - log p(Y|X, th) - log p(th),
     * where th represents the parameters (lengthScale, magnSigma2...), X is
     * inputs and Y is observations (regression) or latent values (non-Gaussian
     * likelihood).
     *
     * Note that this implements Algo 2.1 of Rasmussen and Williams but the
     * variance is not computed, and the mean is not returned, so only the log
     * marginal liklihood is caclulated and used directly to predict.
     *
     * OPTIONS is optional parameter-value pair
     *  z - optional observed quantity in triplet (x_i,y_i,z_i)
     *  Some likelihoods may use this. For example, in case of Poisson
     * likelihood we have z_i=E_i, that is, expected value for ith case.
     *
     * @param x Matrix of coordinates
     * @param x_ind Per-row observation channel indices, aligned with x
     * @param y Vector of energy and gradients
     * @return Energy Calculated new energy
     */
    // i.e. gp_e
    // NOTE: train/predict split is a possible future refactor
    virtual double evaluateEnergy(const EigenMatrix& x,
                                  const Eigen::VectorXd& x_ind,
                                  const Eigen::VectorXd& y);

    /// Factor on the data-fit term of the hyperparameter gradient, applied as
    /// the square root on alpha so that alpha^T dK alpha and the likelihood
    /// noise term scale together. The Gaussian marginal likelihood is 1. A
    /// model whose energy weighs the data term differently overrides it, and
    /// the geometry, permutation and dense gradient routes stay shared.
    virtual double hyperparameterDataTermScale() const
    {
        return 1.0;
    }

    /// Rows and y^T C^{-1} y of the posterior weights just written. The
    /// Student-t gradient scale and variance prefactor read them, so a later
    /// update, append, retain or refit cannot keep an earlier training
    /// vector's weight.
    virtual void recordHyperparameterDataTerm(double /*rows*/,
                                              double /*quadratic*/)
    {
    }

    /// @brief Whether that quadratic form is the dense training-kernel solve.
    ///
    /// A truncated eigen-expansion is not y^T K^{-1} y. The Gaussian process
    /// ignores the recorded value. The Student-t prefactor does not.
    [[nodiscard]] virtual bool recordsDensePosteriorQuadratic() const noexcept
    {
        return false;
    }

    /// False when `evaluateEnergy(x, x_ind, y)` is not the Gaussian marginal
    /// likelihood, so the HS-SVD energy that reads only the geometry cannot
    /// stand in for it.
    virtual bool hyperparameterEnergyIsGaussian() const
    {
        return true;
    }

    /**
     * @brief Evaluate and decompose the covariance matrix using Cholesky
     * decomposition.
     */
    bool decomposeCovarianceMatrix(const EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind);

    /**
     * @brief Factor the fitted design at the current hyperparameters and
     * leave the posterior weights those of the fitted targets.
     *
     * A device posterior is conditioned on placeholder zero targets by
     * decomposeCovarianceMatrix; reading its weights before the fitted
     * targets are set would give a zero mean and a zero Hessian.
     */
    bool decomposeForFittedTargets();

public:
    /**
     * @brief Set GP parameters.
     * This function sets parameters in the covariance functions \e sexpat and
     * \e constant and in the Gaussian likelyhood \e lik_gaussian.
     * @param w Vector of combined parameters from covariance functions and
     * likelyhood. Used by callers (e.g. OCINEB) that snapshot then restore
     * theta around a sibling phase that would otherwise drift it.
     */
    void setParameters(const Eigen::VectorXd& w);
    /// Pack the current hyperparameters into the same flat vector layout
    /// consumed by ~setParameters~. The trailing log(sigma_n^2)
    /// likelihood-noise coordinate is included only when the active theta
    /// owns that coordinate. Inverse of ~setParameters~; suitable for
    /// snapshot / restore.
    [[nodiscard]] Eigen::VectorXd packInlaHyperparameters() const;

    /// Activate a hierarchical-Bayes Gaussian prior on this GP's
    /// SExp kernel log-parameters: ~log(theta) ~ N(mu_log, s2_log *
    /// I)~. The packed layout of ~mu_log~ matches
    /// ~packInlaHyperparameters()~ -- ~[log(magnSigma2),
    /// log(lengthScale[0]), ..., log(lengthScale[K-1])]~ plus an active
    /// trailing ~log(sigma_n^2)~ likelihood-noise coordinate when present.
    /// The next ~optimize~ call adds this prior's contribution to the SCG NLML
    /// objective; setting ~mu_log~ to the session GP's MAP turns the
    /// per-image SCG into a posterior shrinkage estimator that pulls
    /// noisy small-N per-image fits back toward the global anchor.
    /// Forward to the SExp covariance function; the constant kernel
    /// (which has no learnable hyperparameter) is unaffected.
    void setHierarchicalPrior(const Eigen::VectorXd& mu_log, double s2_log);

    /// Disable the hierarchical prior set via ~setHierarchicalPrior~.
    /// Restores the flat prior path on the SExp kernel.
    void clearHierarchicalPrior();

private:
    friend class tests::GaussianProcessRegressionTest;
    struct RemovalScores;
    [[nodiscard]] bool scoreObservationRemoval(
        const Observation& observation, const std::vector<char>& protected_rows,
        bool collective, RemovalScores& scores);
    [[nodiscard]] MeanHessianAction prepareMeanHessianAction(
        const Coord& R, bool analytic_only);
    void ensurePosteriorFactorForPrediction();
    /// The weights and the HS-SVD basis carry the operator they were solved
    /// for. A factor recorded for a different operator does not mark that
    /// posterior current.
    struct SerialFactorSignature;
    void captureSerialFactorSignature(SerialFactorSignature& signature) const;
    /// Kernel, noise, nugget, and geometry identity. Approximation mode is
    /// compared by serialFactorSignatureMatches.
    [[nodiscard]] bool serialFactorOperatorMatches(
        const SerialFactorSignature& signature) const;
    [[nodiscard]] bool serialFactorSignatureMatches(
        const SerialFactorSignature& signature) const;
    /// True when the installed weights were solved for the live operator.
    [[nodiscard]] bool predictiveWeightsSolvedForLiveOperator() const;
    /// `calculatePosteriorMeanPrediction` solved the representer weights
    /// against the resident factor. They validate that factor only when it
    /// is the live operator.
    void noteSolvedWeightsForResidentFactor();
    [[nodiscard]] bool livePredictiveOperatorFinite() const;
    /// True when the active approximation holds the weights prediction reads.
    [[nodiscard]] bool predictivePosteriorReady() const;
    void notePredictiveFactorSignature();
    void discardStalePredictiveFactor(bool keep_random_features);
    void reconcilePredictiveFactorWithHyperparameters();
    struct PredictiveReconcileGuard {
        GaussianProcessRegression& model;
        explicit PredictiveReconcileGuard(GaussianProcessRegression& model)
            : model(model)
        {
            ++model.predictive_reconcile_depth_;
        }
        ~PredictiveReconcileGuard()
        {
            --model.predictive_reconcile_depth_;
        }
        PredictiveReconcileGuard(const PredictiveReconcileGuard&) = delete;
        PredictiveReconcileGuard& operator=(const PredictiveReconcileGuard&) =
            delete;
    };
    [[nodiscard]] bool hasTrailingLikelihoodNoiseParameter(
        const Eigen::VectorXd& w) const;
    void appendLikelihoodNoiseGradient(
        const Eigen::VectorXd& alpha, const EigenMatrix& invC,
        const EigenMatrix& L_factor, bool use_solve_based_trace,
        FieldMatrixd& gdata, FieldMatrixd& gprior,
        const detail::RigidDeflationState* deflation_override = nullptr) const;

    /**
     * @brief Calculate gradient with respect to covariance function.
     *
     * @note Kdf, Kdf2, and D vectors are hoisted before the dimension loop
     *       and cleared per iteration, avoiding repeated vector construction.
     */
    template <typename CovFunc>
    void calculateGradientWithCovFunc(
        const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
        const Eigen::VectorXd& uDdim, const Eigen::VectorXd& b,
        [[maybe_unused]] const EigenMatrix& invC, CovFunc& cov_func,
        FieldMatrixd& gdata, FieldMatrixd& gprior, bool serial_per_rank = false,
        const TrainingKernelGeometry* training_geom = nullptr,
        const EigenMatrix* trace_factor = nullptr,
        const detail::RigidDeflationState* deflation_override = nullptr);

    /// Complete matrices are replicated; disjoint contributions require a sum.
    enum class CovarianceAssemblyOwnership { Complete, Disjoint };

    /**
     * @brief Apply covariance function and report ownership of its result.
     */
    template <typename CovFunc>
    CovarianceAssemblyOwnership applyCovarianceFunction(
        const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
        const Eigen::VectorXd& uDdim, CovFunc& sexpat_cov_func,
        EigenMatrix& Ktemp, bool do_reduce = true,
        bool serial_per_rank = false) const;

    /**
     * @brief Apply cross-covariance function between two sets of inputs.
     *
     * @note Uses const Eigen::Map on ind_Ddim/ind_Ddim2 instead of copying
     *       the index vectors, avoiding two heap allocations per call.
     */
    template <typename CovFunc>
    void applyCrossCovarianceFunction(
        const EigenMatrix& x1, const EigenMatrix& x2,
        const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
        const Eigen::VectorXd& ind_Ddim2, const Eigen::VectorXd& uDdim2,
        CovFunc& cov_func, EigenMatrix& Ktemp, bool do_reduce = true) const;

#ifdef GPR_LINALG_SCALAPACK
    enum class DistributedCovarianceStatus { Unsupported, Invalid, Assembled };

    /// Assemble owned lower blocks in factor layout, with noise and jitter.
    /// The constant covariance is applied by the factor's rank-one update.
    [[nodiscard]] DistributedCovarianceStatus
    assembleTrainingCovarianceDistributedFromGeometry(
        const TrainingKernelGeometry& geom, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, std::vector<double>& covariance,
        int* descriptor);

    bool decomposeCovarianceMatrixScalapack(const EigenMatrix& x,
                                            const Eigen::VectorXd& x_ind);

    void assembleCrossCovarianceDistributed(
        const EigenMatrix& x1, const EigenMatrix& x2,
        const Eigen::VectorXd& x1_ind, const Eigen::VectorXd& x2_ind,
        std::vector<double>& cov_dist, int* desc,
        linalg::BackendContext* workspace = nullptr, bool lower_only = false,
        bool include_constant = true);

    void calculateCholeskyPosteriorCovarianceDistributed(
        linalg::BackendContext& execution, const EigenMatrix& factor,
        const EigenMatrix& training_rows,
        const Eigen::VectorXd& training_indices, const EigenMatrix& query_rows,
        const Eigen::VectorXd& query_indices, const EigenMatrix& prior,
        EigenMatrix& posterior, bool diagonal_only);
#endif

public:
    /// Derivative tensors dC/dtheta_j of the composite joint covariance under
    /// a manifold chart, ordered as SexpatCF::combineParameters (log
    /// magnSigma2, then log lengthScale entries; only entry (0,0) enters the
    /// chart kernel).
    [[nodiscard]] bool assembleCompositeJointCovariance(
        const EigenMatrix& x, const Eigen::VectorXd& indices,
        SexpatCF& covariance, EigenMatrix& result) const;
    [[nodiscard]] bool assembleCompositeJointCrossCovariance(
        const EigenMatrix& left, const EigenMatrix& right,
        const Eigen::VectorXd& left_indices,
        const Eigen::VectorXd& right_indices, SexpatCF& covariance,
        EigenMatrix& result) const;
    /// Second directional derivative of the charted joint covariance along
    /// a hyperparameter direction p = (p_u, p_v, ...) in the
    /// combineParameters order (log magnitude, log length scale):
    /// C_pp = p_u^2 K + 2 p_u p_v K_v + p_v^2 K_vv, since the log-magnitude
    /// derivative of every block is the block itself.
    [[nodiscard]] bool assembleCompositeJointCovarianceSecondDerivative(
        const EigenMatrix& x, const Eigen::VectorXd& indices,
        SexpatCF& covariance, const Eigen::VectorXd& direction,
        EigenMatrix& second) const;

    [[nodiscard]] bool assembleCompositeJointCovarianceDerivatives(
        const EigenMatrix& x, const Eigen::VectorXd& indices,
        SexpatCF& covariance, std::vector<EigenMatrix>& derivatives) const;
    /**
     * @brief Accumulate local K(x1, x2)^T * weights contributions without
     * materializing the full cross-covariance matrix.
     *
     * This follows the same block ownership scheme as
     * applyCrossCovarianceFunction() but contracts each owned block directly
     * against the relevant segment of \e weights.
     *
     * Public so numerical-equivalence tests can call it via a helper free
     * function without friend gymnastics; those tests gate alpha-K changes on
     * bit-equivalence vs the dense KK^T * alpha reference.
     */
    template <typename CovFunc>
    void accumulateCrossCovarianceMatVecLocal(
        const EigenMatrix& x1, const EigenMatrix& x2,
        const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
        const Eigen::VectorXd& ind_Ddim2, const Eigen::VectorXd& uDdim2,
        CovFunc& cov_func, const Eigen::VectorXd& weights,
        Eigen::VectorXd& output, bool do_reduce = true,
        bool select_prediction_product = false) const;

    /**
     * @brief Assemble the directional first and second derivatives of the
     *        training covariance matrix for the optimized Sexpat parameters.
     *
     * Public + const so that out-of-class callers (e.g.
     * laplace::TCovSecondOrder) can request directional kernel
     * derivatives without needing friend access; promoted from private
     * for that purpose.
     */
    void assembleDirectionalCovarianceDerivatives(
        const EigenMatrix& x, const Eigen::VectorXd& ind_Ddim,
        const Eigen::VectorXd& uDdim, const Eigen::VectorXd& direction,
        EigenMatrix& first, EigenMatrix& second,
        bool serial_per_rank = false) const;

    [[nodiscard]] bool assembleDirectionalCovarianceDerivativesFromGeometry(
        const TrainingKernelGeometry& geom, const EigenMatrix& x,
        const Eigen::VectorXd& ind_Ddim, const Eigen::VectorXd& uDdim,
        const Eigen::VectorXd& direction, EigenMatrix& first,
        EigenMatrix& second, bool serial_per_rank = false) const;

    /// nullopt selects the per-channel representation. A returned false
    /// rejects invalid data; true supplies the owned bare kernel derivatives.
    [[nodiscard]] std::optional<bool> tryPairLocalDirectionalCovariance(
        const TrainingKernelGeometry& geom, const Eigen::VectorXd& indices,
        const Eigen::VectorXd& direction, EigenMatrix& first,
        EigenMatrix& second, int rank = 0, int ranks = 1) const;

    // Single held-out geometry's LOCAL_LOO NLPD term: builds the small
    // dense neighborhood kernel (K_JJ), the cross block (K_iJ), and the
    // raw prior block (K_ii), solves via Eigen::LLT, and returns the
    // diagonal-Gaussian NLPD of geometry i's own rows given the
    // neighborhood posterior. @p geom_dist is the n_geom x n_geom
    // kernel-metric distance matrix between ALL training geometries
    // (shared across every held-out i in one outer call, so it is built
    // once by the caller, not recomputed per i).
    [[nodiscard]] double evaluateLocalLooGeometryTerm(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        const Eigen::VectorXd& y, const gpr::FieldMatrixd& geom_dist,
        Eigen::Index i, Eigen::Index n_geom, Eigen::Index n_blocks,
        double total_sigma2, Eigen::VectorXd* parameter_gradient = nullptr);
    [[nodiscard]] double evaluateLocalNeighborhoodLooObjective(
        const Eigen::VectorXd& w, const EigenMatrix& x,
        const Eigen::VectorXd& x_ind, const Eigen::VectorXd& y,
        Eigen::VectorXd* gradient);

public:
    /// True after the most recent optimize() / optimizeFactorized() call
    /// failed to converge. Set by the SCG / Ceres / INLA paths and
    /// inspected by the dimer's monitorAndAdaptHyperparameters loop.
    [[nodiscard]] bool failedOptim() const noexcept
    {
        return failedOptimizer;
    }

    /// Lifetime count of refits that kept the input theta because the
    /// marginal likelihood there was non-finite. The stop reason names the
    /// same event.
    [[nodiscard]] std::size_t nonfiniteMarginalLikelihoodRejections()
        const noexcept;

    /// True after the most recent covariance factorization succeeded.
    /// Dest INLA lives in a free helper, so it cannot read the
    /// protected flag.
    [[nodiscard]] bool isDecomposedSuccessfully() const noexcept
    {
        return is_decomposed_succesfully;
    }

    /// The observations the current posterior is fitted on.
    [[nodiscard]] const Observation& fittedObservations() const noexcept
    {
        return full_fit_observations_;
    }

    /**
     * @brief Extract coordinates from \e x using value \e ind from \e
     * ind_Ddim.
     *
     * @note Exploits the contiguous block structure of ind_Ddim (blocks of
     *       N_im identical indices) to perform a single block copy from
     *       row ind*N_im instead of scanning all rows.  x_loc must be
     *       pre-sized to the correct number of rows.
     */
    void extractCoordinatesByIndex(const EigenMatrix& x,
                                   const Eigen::VectorXd& ind_Ddim,
                                   const Index_t ind,
                                   FieldMatrixd& x_loc) const;

    /**
     * @brief Assign \e field to \e matrix according to indices form \e
     * ind_Ddim1 and \e ind_Ddim2.
     *
     * This function performs the following operation (in MATLAB form):
     * \f[ matrix(ind_Ddim == row_val, ind_Ddim == col_val) = field; \f]
     *
     * \note \e matrix should be pre-allocated
     *
     * @param ind_Ddim1 Vector of dimensions used in rows
     * @param ind_Ddim2 Vector of dimensions used in columns
     * @param row_val Index of row
     * @param col_val Index of column
     * @param field Reference field
     * @param matrix Reference matrix
     * @param transpose_field True if the field should be transposed
     */
    void assignBlockToMatrix(const Eigen::VectorXd& ind_Ddim1,
                             const Eigen::VectorXd& ind_Ddim2,
                             const Index_t row_val, const Index_t col_val,
                             const FieldMatrixd& field, EigenMatrix& matrix,
                             bool transpose_field = false) const;

    /**
     * @brief Accumulate trace and quadratic-form contributions from one block.
     *
     * Adds the contribution of the logical block
     *   matrix(ind_Ddim1 == row_val, ind_Ddim2 == col_val) = field
     * to
     *   trace_accum += tr(invC * dK_block)
     *   quad_accum  += b^T dK_block b
     * without materializing the full dK matrix.
     *
     * Hutchinson option: when @c trace_probe_W and @c trace_probe_Z are
     * supplied (both N x m), the trace term is accumulated as the
     * un-normalized stochastic estimator
     *   sum_j (W_block.col(j))^T dK_block (Z_block.col(j))
     * instead of the exact tr(invC * dK_block). Summed over all blocks this
     * gives sum_j w_j^T dK z_j; the caller divides the per-hyperparameter
     * accumulator by m to obtain the Hutchinson estimate of tr(K^-1 dK) when
     * w_j = K^-1 z_j. The quadratic (alpha / alpha-K) term is identical in
     * both modes -- only the trace term changes -- so the estimator never
     * perturbs the data-fit gradient.
     */
    void accumulateBlockContribution(
        const Eigen::VectorXd& ind_Ddim1, const Eigen::VectorXd& ind_Ddim2,
        const Index_t row_val, const Index_t col_val, const FieldMatrixd& field,
        const EigenMatrix& invC, const Eigen::VectorXd& b, double& trace_accum,
        double& quad_accum, bool transpose_field = false,
        bool accumulate_quad = true, double diagonal_nugget = 0.0,
        EigenMatrix* trace_sink = nullptr);

    /// tr(K^{-1} A) through the training factor. A is in observation order.
    [[nodiscard]] double traceInverseProduct(
        const EigenMatrix& factor, const EigenMatrix& observation_order,
        const detail::RigidDeflationState* deflation_override = nullptr) const;

    /**
     * @brief Remove column from the dense matrix.
     * @param column_ind Column index
     * @param matrix Dense matrix
     */
    void removeColumn(const Index_t column_ind, EigenMatrix& matrix);

    /**
     * @brief Count number of the first repetitive indices in \e ind_Ddim .
     */
    inline Index_t getNumberOfRepetitiveIndices(
        const Eigen::VectorXd& ind_Ddim) const;

    /**
     * @brief Compute predictive variance for energy and gradient.
     * Corresponds to MATLAB get_variance.m
     */
    virtual void calculateVariance(Observation& image1);

    /// @brief Dimensionless factor on every predictive variance.
    ///
    /// The Gaussian process is 1, and callers skip the multiply so that
    /// posterior is unchanged. The Student-t process returns
    /// (2b + S) / (2a + n - 2) for the posterior it conditions on.
    [[nodiscard]] virtual double predictiveVarianceScale() const noexcept
    {
        return 1.0;
    }

    /// Energy-channel posterior variance from a cached factorization.
    ///
    /// Assembles only the energy (index-0) query block, so the cross-covariance
    /// is n_atoms columns rather than n_atoms*(D+1). That is the cheap Pmat
    /// the ActiveGP force() gate needs: if this returns false the caller must
    /// use calculateVariance (exact Amat). Distributed-only ScaLAPACK L is
    /// refused so the path never issues a collective to answer a point query.
    /// HS-SVD uses the cached basis and applies the same LOO calibration
    /// factor as calculateVarianceHssvd.
    [[nodiscard]] bool tryGateEnergyVariance(
        const Observation& query, Eigen::RowVectorXd& energy_variance);

    /// Two-sided certified Schur energy-variance intervals [lower, upper] from
    /// the exact-kernel HS-SVD MAP bordered factor. The noise is the one the
    /// trained factor inverts (condition-floored, as for the mean). A negative
    /// lower endpoint is clamped to zero when the upper endpoint is
    /// nonnegative. Returns false when the model lacks the exact kernel;
    /// throws std::domain_error when M cannot be certified positive definite
    /// or the upper endpoint is negative.
    [[nodiscard]] bool tryGateEnergyVarianceInterval(
        const Observation& query, Eigen::RowVectorXd& energy_variance_lower,
        Eigen::RowVectorXd& energy_variance_upper);

    /// Whether tryGateEnergyVarianceInterval can certify this model: an
    /// exact-kernel HS-SVD MAP posterior with no replacement path active.
    [[nodiscard]] bool canCertifyEnergyVarianceInterval() const;

    /// The noise the trained factor conditions on (likelihood variance plus
    /// jitter, condition-floored), the certificate gap
    /// eps_k - lambda_min_cert of the exact-kernel factor, and the noise the
    /// interval certifies. Returns false when the interval is unsupported;
    /// throws std::runtime_error when the factor cannot be built.
    [[nodiscard]] bool tryBorderedNoiseReport(BorderedNoiseReport& report);

    /**
     * @brief Hook called inside calculateVarianceLaplace at each CCD grid
     *        point, right after calculateMeanPrediction (so b := L^{-1} y is
     *        valid) and before calculateVariance(scratch_var). Purpose: let
     *        subclasses refresh any hyperparameter-dependent cached scalar
     *        that their override of calculateVariance consumes.
     *
     * Default: no-op. StudentTProcessRegression overrides this to recompute
     * tp_prefactor_ = (2 hp_b + S) / (2 hp_a + n - 2) per grid point so the
     * mixture variance reflects the TP's full hyperparameter posterior (the
     * MAP prefactor is stale at every off-centre CCD point).
     */
    virtual void refreshVariancePrefactor(const Eigen::VectorXd& /*y_train*/) {
    }
    virtual double localVariancePrefactor(
        const Eigen::VectorXd& /*y_train*/,
        const Eigen::VectorXd& /*b_local*/) const
    {
        return 1.0;
    }
    virtual double localVariancePrefactorFromQuadratic(
        const Eigen::VectorXd& /*y_train*/, double /*y_dot_alpha*/) const
    {
        return 1.0;
    }

    /**
     * @brief Evaluate the exact directional curvature p^T H p for the current
     *        GP objective state.
     *
     * Returns false when the current kernel parametrization cannot supply a
     * backend-local exact directional derivative path, in which case callers
     * should fall back to the finite-difference probe.
     */
    bool evaluateDirectionalCurvature(
        const Eigen::VectorXd& x_ind, const EigenMatrix& x,
        const Eigen::VectorXd& y, const Eigen::VectorXd& direction,
        double& curvature,
        const TrainingKernelGeometry* training_geom = nullptr);

    /**
     * @brief Evaluate the exact directional curvature p^T H p using an
     *        explicit KernelInverse operator for K^{-1} solves and traces.
     */
    bool evaluateDirectionalCurvatureWithInverse(
        const linalg::KernelInverse& kernel_inverse,
        const Eigen::VectorXd& x_ind, const EigenMatrix& x,
        const Eigen::VectorXd& y, const Eigen::VectorXd& direction,
        double& curvature,
        const TrainingKernelGeometry* training_geom = nullptr);

    /**
     * @brief Exact Hessian-vector product of the negative log marginal
     *        likelihood, including the covariance-function prior.
     *
     * H v = d/deps grad NLML(theta + eps v) at eps = 0. The data term is
     * contracted from the cached inverse, alpha = K^{-1} y, and the kernel
     * derivatives already used by the analytic gradient. beta = K^{-1}(D alpha)
     * is the only new triangular solve. The MAP penalty is not included.
     *
     * Returns false when exactNlmlHessianVectorAvailable() is false, for a
     * missing factor, an HS-SVD Q-form objective, or a failed derivative
     * assembly. The nlml_hessian_vector curvature mode then takes the
     * finite_difference path, logged and counted.
     */
    bool evaluateNlmlHessianVector(
        const Eigen::VectorXd& x_ind, const EigenMatrix& x,
        const Eigen::VectorXd& y, const Eigen::VectorXd& direction,
        Eigen::VectorXd& product,
        const TrainingKernelGeometry* training_geom = nullptr);

    /**
     * @brief Assemble the full p x p observed-information Hessian of the
     *        negative log marginal likelihood at the current hyperparameters.
     *
     * Uses the evaluateDirectionalCurvature oracle plus the polarisation
     * identity validated symbolically in
     * python/tests/test_sympy_laplace.py::test_polarisation_identity_recovers_off_diagonal:
     *
     *   H(i,i) = e_i^T H e_i                       (p direct calls)
     *   H(i,j) = ( (e_i+e_j)^T H (e_i+e_j)
     *            - e_i^T H e_i
     *            - e_j^T H e_j ) / 2               (p(p-1)/2 extra calls)
     *
     * Total: p(p+1)/2 directional oracle calls, each of which reuses the
     * cached Cholesky factor L and alpha. Symmetrised on the way out.
     *
     * @param x_ind   unique-index vector (same semantics as
     *                evaluateDirectionalCurvature).
     * @param x       training input matrix.
     * @param y       training targets.
     * @param n_hyperparameters  p -- length of the hyperparameter vector the
     *                           directional oracle is parameterised by (the
     *                           direction argument to
     *                           evaluateDirectionalCurvature has this
     *                           length).
     * @param H       [out] p x p observed Hessian. Resized to (p, p) on
     *                successful return.
     * @returns true if the oracle returned a finite curvature at every
     *          probe direction. false on any failure; H is left NaN.
     */
    bool assembleExactHessian(const Eigen::VectorXd& x_ind,
                              const EigenMatrix& x, const Eigen::VectorXd& y,
                              int n_hyperparameters, Eigen::MatrixXd& H);
    /// Assemble J^T H J directly from the columns of J, without probing
    /// directions excluded by the parameter constraints.
    bool assembleHessianInDirections(const Eigen::VectorXd& x_ind,
                                     const EigenMatrix& x,
                                     const Eigen::VectorXd& y,
                                     const Eigen::MatrixXd& directions,
                                     Eigen::MatrixXd& H);
    /// Observed information of the retained fitting density in its free
    /// log coordinates. Includes the selected MAP penalty and intrinsic
    /// kernel priors, on the actual fit rows and target scale. The columns
    /// of directions map these coordinates to packed kernel/noise parameters.
    /// Returns false without a supported interior fit snapshot. Uses a
    /// separate numerical workspace and preserves the live posterior factor.
    bool fittedHyperparameterInformation(Eigen::MatrixXd& information,
                                         Eigen::MatrixXd& directions);
    /// Keep a snapshot of the fitted density after each hyperparameter fit so
    /// fittedHyperparameterInformation can describe it. Off by default: a fit
    /// then copies no rows, targets or kernel and leaves the distance cache
    /// and the slice-Laplace state untouched.
    void setRetainFittedHyperparameterDensity(bool retain) noexcept;
    [[nodiscard]] bool retainsFittedHyperparameterDensity() const noexcept
    {
        return retain_fitted_hyperparameter_density_;
    }
    bool assembleExactHessianLocalDense(const Eigen::VectorXd& x_ind,
                                        const EigenMatrix& x,
                                        const Eigen::VectorXd& y,
                                        int n_hyperparameters,
                                        Eigen::MatrixXd& H);

    // NOTE(rg): should be private
    std::unique_ptr<SexpatCF> sexpat_cov_func;
    // NOTE(rg): should be protected
    void updateModelWithFullData(const Observation& full_observation);

    /**
     * @brief Update the internal atoms configuration.
     * Use this when the set of active/frozen atoms changes dynamically.
     */
    void updateConfiguration(const AtomsConfiguration& conf_info);

    /// Select explicit precision algebra for the direct Cholesky posterior.
    /// Posterior means materialize the inverse from the active factor at each
    /// use. Posterior variances solve against that factor and do not form it.
    /// The inverse is dense and is not retained across objective or posterior
    /// changes.
    void setUsePrecisionMatrix(bool use)
    {
        use_precision_ = use;
    }
    [[nodiscard]] bool usePrecisionMatrix() const noexcept
    {
        return use_precision_;
    }

    // Helper for testing
    const AtomsConfiguration& getAtomsConfig() const
    {
        return atoms_config;
    }

private:
    /// SVGD knobs (T, eps, conv_tol, init_f0). Default-constructed
    /// matches the canonical literals (T=30, eps=0.05, conv_tol=1e-3).
    laplace::SteinVariationalConfig svgd_config_{};

public:
    /// SVGD particle posterior predict + variance. Routed via
    /// calculatePotentialDispatched / calculateVarianceDispatched
    /// when --uncertainty-mode=svgd.
    void calculatePotentialSVGD(Observation& image1);
    void calculateVarianceSVGD(Observation& image1);

    /// Bayesian Model Averaging gold-standard reference predict and
    /// variance. Marginalises the predictive distribution over a 2D
    /// log10 grid (lengthScale x noise_var) weighted by the posterior
    /// p(theta_k | D) ~ exp(-NLML(theta_k)). Routed via
    /// calculatePotentialDispatched / calculateVarianceDispatched when
    /// --uncertainty-mode=bma. The grid is fitted from scratch on each
    /// call (no cache); per-call cost is n_grid noiseless Cholesky
    /// decompositions, intentionally heavier than LAPLACE since BMA is
    /// the validation reference for the LAPLACE mixture.
    void calculatePotentialBMA(Observation& image1);
    void calculateVarianceBMA(Observation& image1);

private:
    bool initialized_ = false;
    bool atomic_environment_model_ = false;
    std::unique_ptr<AtomicInducingPosterior> atomic_environment_posterior_;
    Eigen::VectorXd atomic_environment_parameters_;
    std::vector<int> atomic_environment_parameter_species_;
    double atomic_environment_cutoff_ = 4.0;
    double atomic_environment_likelihood_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();
    std::uint64_t atomic_environment_noise_revision_ = 0;
    bool atomic_environment_zbl_mean_ = false;
    bool atomic_environment_ff_mean_ = false;
    std::string atomic_environment_potential_mean_;
    PriorMeanStatistic atomic_environment_prior_mean_statistic_ =
        PriorMeanStatistic::Mean;
    void fitAtomicEnvironmentModel(const Observation& observations,
                                   bool optimize_parameters);
    void calculateAtomicEnvironmentPotential(Observation& image);
    void calculateAtomicEnvironmentVariance(Observation& image);
    void calculateAtomicEnvironmentCovariance(const EigenMatrix& positions,
                                              EigenMatrix& covariance);
    [[nodiscard]] double calculateAtomicEnvironmentFunctionalVariance(
        const EigenMatrix& positions, const Eigen::VectorXd& weights);

    struct ActivePosteriorState;
    std::shared_ptr<const ActivePosteriorState> active_posterior_;
    Observation full_fit_observations_;
    bool active_posterior_refits_ = false;
    bool environment_residuals_ = false;
    EnvironmentResidualDescriptor environment_residual_descriptor_ =
        EnvironmentResidualDescriptor::Soap;
    bool additive_pair_residuals_ = false;
    MetricKernelChart metric_kernel_chart_ = MetricKernelChart::Off;
    bool metric_kernel_only_ = false;
    std::vector<ActiveKernelEvidence> active_kernel_evidence_;
    double active_fit_start_for_testing_ =
        std::numeric_limits<double>::quiet_NaN();
    Eigen::Index last_active_fit_anchor_count_ = 0;
    Eigen::Index last_active_fit_support_count_ = 0;
    Eigen::Index last_residual_inducing_count_ = 0;
    Eigen::Index last_residual_configuration_count_ = 0;
    bool active_refit_setup_skipped_ = false;
    bool residual_model_refit_ = false;
    std::vector<bool> active_refit_lengths_;
    /// The MAP Sexpat mean as a kernel expansion over the full training set,
    /// or null when the fitted model is not that expansion. With
    /// cholesky_under_hssvd, an HS-SVD model whose stable basis was not
    /// built is expanded in its Cholesky weights.
    [[nodiscard]] std::shared_ptr<const KernelOperator> mapSexpatMeanKernel(
        Eigen::Index dof, Eigen::VectorXd& weights,
        bool cholesky_under_hssvd = false);
    [[nodiscard]] bool canConditionActivePosterior(
        const Observation& full_observation) const;
    bool measureModeRefitTrust(const Observation& oracle, double& force_sd,
                               double& force_error,
                               ConvergenceNormType force_norm);
    bool selectModeRefit(const Observation& oracle, const Coord& mode,
                         double force_tolerance, double force_sd,
                         double force_error);
    [[nodiscard]] std::shared_ptr<ActivePosteriorState> prepareActivePosterior(
        const Observation& full_observation);
    [[nodiscard]] bool reconditionActivePosterior(
        const Observation& full_observation,
        const ActivePosteriorState& retained);
    [[nodiscard]] std::vector<Eigen::Index> selectActiveFitAnchors(
        const Coord& added, const Coord& anchors,
        const std::vector<bool>& active_lengths) const;
    [[nodiscard]] bool fitActivePosteriorImpl(
        const Observation& full_observation,
        const std::vector<bool>& active_lengths,
        bool compare_cartesian_residual, bool select_components);
    void prepareActivePosteriorMeanExpansion(ActivePosteriorState& state);
    void resolveResidualHessianProbe(const ActivePosteriorState& state);
    [[nodiscard]] Eigen::VectorXd conditionalBackgroundMeanWeights(
        const EigenMatrix& positions, const Eigen::VectorXd& weights);
    void selectEnvironmentResidual(ActivePosteriorState& state);
    void selectAdditivePairResidual(ActivePosteriorState& state);
    void selectMetricKernel(ActivePosteriorState& state);
    void selectCartesianResidual(
        ActivePosteriorState& state,
        const std::shared_ptr<const KernelOperator>& pair_kernel,
        bool selected_component_only = false);
    void requireActivePosteriorBackground() const;
    void advanceActivePosteriorEpoch();
    void calculateBackgroundPotentialDispatched(Observation& observation);
    /// A diagonal-only result is one column of global marginal variances.
    void calculateBackgroundObservationPosteriorCovariance(
        const EigenMatrix& positions, EigenMatrix& covariance,
        bool allow_hssvd_local, bool diagonal_only = false);
    /// Reuse a subset query solve for its marginal and cross covariance.
    void calculateBackgroundObservationMarginalAndCrossCovariance(
        const EigenMatrix& left, const EigenMatrix& right,
        EigenMatrix& diagonal, EigenMatrix& cross);
    [[nodiscard]] bool calculateObservationPosteriorCovarianceSubset(
        const EigenMatrix& positions, const EigenMatrix& query_rows,
        const Eigen::VectorXd& query_indices, const EigenMatrix& prior,
        EigenMatrix& K_post, bool diagonal_only = false);
    /// Select the subset for `positions` and cache its factor; false when
    /// the subset is off or would be the whole training set.
    [[nodiscard]] bool prepareVarianceSubset(const EigenMatrix& positions);
    /// Cross covariance in the selected factor's observation order.
    [[nodiscard]] bool varianceSubsetCrossCovariance(
        const EigenMatrix& rows, const Eigen::VectorXd& indices,
        EigenMatrix& covariance);
    [[nodiscard]] double calculateBackgroundObservationFunctionalVariance(
        const EigenMatrix& positions, const Eigen::VectorXd& weights);
    void activePosteriorCovarianceBlocks(const EigenMatrix& positions,
                                         EigenMatrix& prior,
                                         EigenMatrix& cross);
    void calculateActivePosteriorMean(Observation& observation);
    void calculateActivePosteriorVariance(Observation& observation);
    void calculateActivePosteriorCovariance(const EigenMatrix& positions,
                                            EigenMatrix& covariance);
    [[nodiscard]] double calculateActivePosteriorFunctionalVariance(
        const EigenMatrix& positions, const Eigen::VectorXd& weights);

    /// @brief Keep robust and virtual-row noise fixed across the BMA grid.
    Eigen::VectorXd bmaNoiseExcess(const Coord& rows) const;

    /// @brief Assemble the training covariance without the swept noise.
    EigenMatrix bmaTrainingKernel(double length, const Eigen::VectorXd& excess);

    /// @brief Fit the MAP-centred grid shared by prediction and curvature.
    BayesianModelAveraging fitBmaGrid(const Eigen::VectorXd& excess);

    /// Run the BMA grid against the current MAP-centred kernel state and
    /// the training data; populates pred_out with both mean and variance
    /// vectors. Returns false if any precondition fails (no training
    /// data, missing kernel, empty y, malformed grid output) so the
    /// caller can fall back to MAP. Used by both calculatePotentialBMA
    /// and calculateVarianceBMA.
    bool runBMAGrid(Observation& image1, BMAPrediction& pred_out);

    /// Build a fresh LaplaceINLA fit centred on the current MAP
    /// hyperparameters into the caller-owned out parameter. Computes
    /// theta_star from the live kernel state, assembles the exact
    /// Hessian via assembleExactHessian, builds the CCD grid. Returns
    /// false if any precondition fails (missing kernel, non-PD Hessian,
    /// LaplaceINLA::buildGrid throws); caller falls back to MAP.
    /// No across-call state.
    bool fitLaplaceFromScratch(LaplaceINLA& out);
    [[nodiscard]] Eigen::MatrixXd hyperparameterDirections(
        Eigen::Index parameter_count) const;
    struct LaplacePosteriorStamp;
    struct LaplacePosteriorSignature;
    struct LaplacePosteriorFactor {
        double weight = 0.0;
        double phi = std::numeric_limits<double>::infinity();
        double y_dot_alpha = 0.0;
        int owner_rank = 0;
        bool owned = false;
        Eigen::VectorXd theta;
        Eigen::VectorXd alpha;
        mutable EigenMatrix L;
        bool valid = false;
    };

protected:
    struct LaplaceTrainingCovarianceGeometry {
        struct Block {
            Index_t row_value = 0;
            Index_t col_value = 0;
            Index_t mirror_row_value = 0;
            Index_t mirror_col_value = 0;
            bool has_transpose_mirror = false;
            SexpatCF::CrossBlockGeometry sexpat;
        };

        Eigen::VectorXd indices;
        Eigen::VectorXd unique_derivative_indices;
        Eigen::Index rows = 0;
        Index_t repetitive_block_size = 0;
        std::vector<Block> blocks;
        bool valid = false;
    };
    [[nodiscard]] bool buildLaplaceTrainingCovarianceGeometry(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        LaplaceTrainingCovarianceGeometry& geometry) const;
    [[nodiscard]] bool assembleLaplaceTrainingCovarianceFromGeometry(
        const LaplaceTrainingCovarianceGeometry& geometry,
        const Eigen::VectorXd& theta, EigenMatrix& cov_matrix) const;

private:
    struct LaplacePosteriorState;
    [[nodiscard]] LaplacePosteriorStamp currentLaplacePosteriorStamp() const;
    [[nodiscard]] LaplacePosteriorSignature currentLaplacePosteriorSignature(
        const LaplacePosteriorStamp& stamp) const;
    [[nodiscard]] LaplacePosteriorSignature currentLaplacePosteriorSignature()
        const;
    [[nodiscard]] bool ensureLaplacePosterior();
    [[nodiscard]] bool hyperparameterPosteriorCompatible(
        const HyperparameterPosterior& posterior) const;
    [[nodiscard]] bool buildHyperparameterPosterior(
        const HyperparameterPosterior& posterior,
        const LaplacePosteriorSignature& signature,
        LaplacePosteriorState& state);
    [[nodiscard]] bool buildLaplacePosteriorState(
        const LaplaceINLA& laplace, const LaplacePosteriorSignature& signature,
        LaplacePosteriorState& state);
    [[nodiscard]] bool buildRankOwnedPosteriorFactor(
        const LaplacePosteriorSignature& signature,
        LaplacePosteriorFactor& factor,
        const LaplaceTrainingCovarianceGeometry* geometry = nullptr);
    [[nodiscard]] bool buildUniformParticlePosteriorState(
        const std::vector<Eigen::VectorXd>& particles,
        const LaplacePosteriorSignature& signature,
        LaplacePosteriorState& state);
    [[nodiscard]] bool calculateRankOwnedMapPosteriorMoments(
        const Observation& query, Observation& mean_out,
        Observation* variance_out);
    [[nodiscard]] bool calculateLaplacePosteriorMoments(
        const LaplacePosteriorState& state, const Observation& query,
        Observation& mean_out, Observation* variance_out);
    [[nodiscard]] bool calculateLaplacePosteriorMean(
        const LaplacePosteriorState& state, const Observation& query,
        Observation& mean_out,
        std::vector<Eigen::VectorXd>* owned_factor_mean_vectors);
    [[nodiscard]] MixtureMeanHessianStatus
    calculateSvgdMixtureMeanHessianVector(const Coord& R,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& hessian_vector);
    [[nodiscard]] MixtureMeanHessianStatus calculateBmaMixtureMeanHessianVector(
        const Coord& R, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector);
    /// Pair-kernel Hessian of one mixture weight vector at the kernel's
    /// current hyperparameters. `alpha` is in training-row order.
    [[nodiscard]] bool kernelMixtureComponentHessian(
        const Eigen::VectorXd& alpha, const Eigen::VectorXd& position,
        const Eigen::VectorXd& direction, Eigen::VectorXd& action) const;
    [[nodiscard]] bool finishMixtureMeanHessian(
        Eigen::VectorXd sum, const Coord& R, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector) const;
    [[nodiscard]] MixtureMeanHessianStatus contractFactorMixtureMeanHessian(
        const LaplacePosteriorState& state, const Coord& R,
        const Eigen::VectorXd& direction, Eigen::VectorXd& hessian_vector);
    /// Derivative of the MAP mean that a failed mixture predict uses.
    /// NotApplicable when that mean already has its own exact arm, or when
    /// the kernel has no analytic Hessian. Refused when the contraction
    /// exists and is not finite.
    [[nodiscard]] MixtureMeanHessianStatus
    calculateMapFallbackMeanHessianVector(const Coord& R,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& hessian_vector);
    [[nodiscard]] bool calculateLaplaceObservationCovariance(
        const EigenMatrix& positions, EigenMatrix& covariance,
        const Eigen::VectorXd* weights = nullptr);
    [[nodiscard]] bool usesRankOwnedMixturePosterior() const noexcept;
    void refreshPosteriorWeights(const Eigen::VectorXd& y);

    /// Build a fresh SVGD particle posterior into the caller-owned out
    /// parameter. Requires a valid LaplaceINLA fit (passed by const ref)
    /// for the theta_star anchor and L_scale stretch matrix. The SVGD
    /// gradient oracle captures the current training data by value.
    /// Returns false on initFromCCD or fit failure. No across-call state.
    bool fitSVGDFromScratch(const LaplaceINLA& laplace,
                            laplace::SteinVariational& out);

public:
    /// Local-only counterpart to evaluateEnergyAndGradient: every linear
    /// algebra step uses Eigen LLT on the rank's local heap rather than
    /// the ScaLAPACK collective Cholesky. Required by callers that want
    /// to evaluate the GP NLML at many hyperparameter samples in
    /// parallel across MPI ranks (each rank holds a different theta);
    /// a collective inside that loop would either deadlock or feed
    /// different matrices into the same global call.
    ///
    /// Mutates rank-local kernel state via setParameters(w) the same
    /// way the distributed evaluator does; pair with ScopedKernelState
    /// at the call-site if the caller needs to restore (magn, ls,
    /// sigma2) after a sweep.
    ///
    /// Does NOT touch member L, b, a, or C (the distributed Cholesky
    /// state); writes only into the caller-supplied
    /// energy_and_gradient out parameter.
    void evaluateEnergyAndGradientLocal(const Eigen::VectorXd& w,
                                        const EigenMatrix& x,
                                        const Eigen::VectorXd& x_ind,
                                        const Eigen::VectorXd& y,
                                        EnergyAndGradient& energy_and_gradient);

private:
public:
    /// SVGD config getters/setters. Default-constructed
    /// SteinVariationalConfig matches the prior hardcoded literals
    /// (T=30, eps=0.05, conv_tol=1e-3) so existing callers stay
    /// bit-identical until they opt in.
    void setSVGDConfig(const laplace::SteinVariationalConfig& cfg) noexcept
    {
        svgd_config_ = cfg;
    }
    [[nodiscard]] const laplace::SteinVariationalConfig& getSVGDConfig()
        const noexcept
    {
        return svgd_config_;
    }

private:
    // Local-only mean / variance prediction at a per-CCD-grid-point
    // theta_k. Used by calculateVarianceLaplace to compute per-grid-point
    // contributions without going through ScaLAPACK collectives so the
    // K-grid loop can be tiled across MPI ranks. The helpers are const
    // w.r.t. GPR member L / a / b state; they take the local solve object
    // or alpha as input.
    void calculatePotentialLocal(Observation& image1,
                                 const Eigen::VectorXd& alpha_local);
    void calculateVarianceLocal(Observation& image1,
                                const EigenMatrix& L_local);
    bool calculateLaplaceGridMoments(const LaplaceINLA& laplace,
                                     const Observation& query,
                                     Observation& mean_out,
                                     Observation* variance_out);
    UncertaintyMode uncertainty_mode_ = UncertaintyMode::MAP;
    // INLA is the default hyperparameter optimiser. The posterior mode
    // is rgmin Newton/RFO (step_hess_fg) under set_box on the existing
    // log-box; the box is not squashed. SCG selects rgmin SCG via
    // setHyperparameterOptimizationMode / --hyperparameter-mode scg.
    // MAP_LBFGS selects rgmin L-BFGS. computeInlaPosteriorMode failure
    // falls back to the seed.
    HyperparameterOptimizationMode hyperparameter_optimization_mode_ =
        HyperparameterOptimizationMode::INLA;
    HyperparameterObjectiveMode hyperparameter_objective_mode_ =
        HyperparameterObjectiveMode::NLML;
    bool unregularized_marginal_likelihood_ = false;
    bool require_factor_append_ = false;
    GPModelProfile model_profile_ = GPModelProfile::EXTENDED;
    bool has_been_optimized_ = false;
    bool theta_includes_likelihood_noise_ = false;
    bool use_chem_factorized_hyper_ = false;
    Coord physics_collocation_path_;
    // Length-scale prior / principled-nugget conditioning knobs. Config-routed
    // (GPRSetup or applyConfigToGP), never env vars.
    bool use_ls_prior_ = false;
    priors::PopulationPrior population_prior_;
    bool population_prior_reported_ = false;
    bool ls_seed_chemical_floor_ = false;
    bool single_row_holds_length_scales_ = false;
    bool principled_nugget_ = false;
    bool otgpd_fit_ = false;
    bool use_pair_local_tiles_ =
        std::getenv("GPR_PAIR_LOCAL_TILES") == nullptr ||
        std::strcmp(std::getenv("GPR_PAIR_LOCAL_TILES"), "0") != 0;
    // Same gate as the pair-local geometry: a covering layout, cutoff 0
    // included, uses the directional tiles unless the geometry is disabled.
    bool use_pair_local_directional_tiles_ =
        std::getenv("GPR_PAIR_LOCAL_TILES") == nullptr ||
        std::strcmp(std::getenv("GPR_PAIR_LOCAL_TILES"), "0") != 0;
    LengthScaleTies length_scale_ties_;
    bool use_length_scale_ties_ = true;
    int last_tie_screen_probes_ = 0;
    bool last_tie_screen_hessian_vector_ = false;
    std::vector<double> last_tie_screen_curvatures_;
    int nlml_hessian_vector_fallbacks_ = 0;
    bool fail_nlml_hessian_vector_for_testing_ = false;
    // Only a tied objective may request group contractions. Release
    // screening requires every fine-coordinate derivative separately.
    bool tied_length_scale_gradient_ = false;
    template <class Inner>
    friend struct detail::TiedLengthScaleObjective;

public:
    /// Training covariance assemblies that took the pair-local tiles.
    mutable std::size_t pair_local_assemblies_for_testing_ = 0;
    mutable std::size_t pair_local_directional_tiles_for_testing_ = 0;
    mutable std::size_t pair_local_grouped_gradients_for_testing_ = 0;

private:
    double robust_nu_ = 0.0;
    Eigen::VectorXd robust_z2_;
    Eigen::VectorXd robust_extra_;
    double kappa_max_ = 0.0;
    /// Negative while the principled nugget follows the row count.
    double frozen_nugget_coefficient_ = -1.0;

    bool last_scg_exhausted_iteration_budget_ = false;
    std::shared_ptr<const WallClockLimit> wall_clock_limit_;
    static bool optimizationDeadlineReached(
        const std::shared_ptr<const WallClockLimit>& limit,
        const std::shared_ptr<linalg::BackendContext>& execution);
    struct ScgStallScope {
        std::size_t dim = 0;
        std::vector<bool> active_parameters;
        HyperparameterObjectiveMode objective_mode =
            HyperparameterObjectiveMode::NLML;
        GPModelProfile model_profile = GPModelProfile::EXTENDED;
        bool unregularized_marginal_likelihood = false;
        bool optimize_sigma2 = false;
        /// Output standardization changes the targets the objective sees
        /// without changing the parameter dimension.
        bool disable_output_normalization = false;
        /// A ZBL or Morse prior mean, or the secant quadratic, subtracts a
        /// configuration-dependent energy before the same parameter vector
        /// is fitted. Morse wins over ZBL at evaluation, so only the prior
        /// evaluation uses is recorded.
        bool zbl_prior_mean = false;
        bool ff_prior_mean = false;
        bool secant_quadratic_prior = false;
        /// Tied length scales share a coordinate until evidence releases
        /// them. The release set is the objective; the dimension is not.
        bool length_scale_ties = false;
        std::vector<bool> released_length_scales;
        /// Empty unless the residual mean is an rgpot potential.
        std::string potential_prior_mean;

        [[nodiscard]] bool operator==(const ScgStallScope&) const = default;
    };

    int last_fit_iterations_ = 0;
    int last_fit_restarts_ = 0;
    const char* last_fit_stop_reason_ = "unset";
    double last_marginal_likelihood_ = std::numeric_limits<double>::quiet_NaN();

    void rememberMarginalLikelihood(double value) noexcept
    {
        last_marginal_likelihood_ = value;
    }
    bool last_scg_fallback_used_ = false;
    /// SCG stopped on its step and objective-change test with the MAP
    /// gradient above tolerance once; subsequent fits on the same objective
    /// and parameter space start with L-BFGS. The scope includes output
    /// normalization, the ZBL prior mean, and which length-scale ties are
    /// released, because those change the objective without changing the
    /// parameter dimension.
    bool scg_stalled_ = false;
    ScgStallScope scg_stall_scope_;
    bool last_warm_start_infeasible_ = false;

    std::unique_ptr<LaplacePosteriorState> laplace_posterior_;
    HyperparameterPosterior pending_hyperparameter_posterior_;

    // Slice-sampling Laplace cache. Populated by ensureSliceLaplacePosterior
    // on the first calculatePotentialLaplaceSlice / calculateVarianceLaplace-
    // Slice call after a training-data or theta_* change; reused across all
    // subsequent predicts within the same outer dimer iter. Invalidated on
    // the same boundaries as laplace_posterior_ (LaplacePosteriorStamp
    // matches; see ensureSliceLaplacePosterior in the .cpp). Defined out
    // of line because it embeds LaplacePosteriorStamp by value.
    struct SliceLaplaceState;
    std::unique_ptr<SliceLaplaceState> slice_laplace_state_;
    struct FittedHyperparameterDensity;
    std::unique_ptr<FittedHyperparameterDensity> fitted_hyperparameter_density_;
    bool retain_fitted_hyperparameter_density_ = false;
    laplace::SliceSamplerOptions slice_laplace_opts_;
    laplace::PsisLaplaceOptions psis_laplace_opts_;
    // When true, ensureSliceLaplacePosterior routes to the PSIS-Laplace
    // sampler (Vehtari 2024 PSIS, arXiv:1507.02646 v9 + standard
    // Laplace proposal) instead of the doubling slice sampler. The
    // resulting SliceLaplaceState has the same shape (theta_samples,
    // alpha_samples, L_samples populated) plus the per-sample
    // importance weights in `sample_weights` and the Pareto k_hat
    // diagnostic in `k_hat`. Switched on via setUsePsisLaplace().
    // Default false: production stays on the validated slice path
    // until the PSIS bench shows a real wall + endpoint win.
    bool use_psis_laplace_ = false;
    bool use_delta_method_ = false;
    bool use_alpha_k_predict_mean_ = true;
    bool use_alpha_k_laplace_mean_ = true;
    double laplace_skip_scg_threshold_ = 0.0;
    bool objective_stationarity_skip_auto_ = false;
    bool fit_step_stop_ = false;
    bool use_training_geometry_handle_ = true;
    struct BaseKernelExecutionConfig {
        bool use_hssvd_backend = true;
        bool use_hssvd_objective_contractions = true;
        bool use_alpha_k_predict_mean = true;
        bool use_alpha_k_laplace_mean = true;
        bool use_training_geometry_handle = true;
        int rff_features_requested = 0;
        UncertaintyMode uncertainty_mode = UncertaintyMode::MAP;
        bool rff_auto = false;
        double rff_force_tol_fraction = 0.0;
    };
    std::optional<BaseKernelExecutionConfig> base_kernel_execution_config_;
    bool profile_predict_mean_ = false;
    bool profile_energy_split_ = false;
    bool profile_gradient_split_ = false;
    ProfileSplitTotals profile_split_totals_;
    bool log_training_geometry_ = false;
    bool log_rank_block_cholesky_ = false;
    Eigen::MatrixXd objective_stationarity_hessian_chol_U_;
    bool objective_stationarity_hessian_valid_ = false;
    Eigen::MatrixXd objective_stationarity_inverse_hessian_;
    bool objective_stationarity_inverse_hessian_valid_ = false;
    Eigen::Index objective_stationarity_bb_dimension_ = 0;
    double objective_stationarity_bb_inverse_scale_ = 0.0;
    bool objective_stationarity_bb_valid_ = false;
    int scalapack_block_size_ = 0;
    int scalapack_nprow_ = 0;
    void configureDistributedTrainingGrid() noexcept;
    std::string cutlass_plugin_path_;
    // Conditioning gate + magnitude cap on the DELTA variance
    // correction. See setDeltaUHMinDiag / setDeltaMaxRatio docstring.
    double delta_uh_min_diag_ = 1e-6;
    double delta_max_ratio_ = 100.0;
    [[nodiscard]] bool ensureSliceLaplacePosterior();
    [[nodiscard]] bool ensurePsisLaplacePosterior();
    [[nodiscard]] bool ensureLaplaceDeltaCache();
    void calculateVarianceLaplaceDelta(Observation& image1);
    [[nodiscard]] bool runSliceLaplacePredict(Observation& image1,
                                              bool want_variance);
    std::uint64_t laplace_model_revision_ = 0;
    mutable std::size_t laplace_posterior_signature_builds_for_testing_ = 0;
    bool force_factor_owner_laplace_mean_for_testing_ = false;
    mutable std::size_t laplace_mean_block_partition_calls_for_testing_ = 0;
    mutable std::size_t incremental_cholesky_updates_for_testing_ = 0;
    mutable std::size_t full_cholesky_factorizations_for_testing_ = 0;
    mutable std::size_t serial_factor_reuses_for_testing_ = 0;
    mutable std::size_t active_energy_variance_solves_for_testing_ = 0;
    std::uint64_t factor_epoch_ = 0;
    int predictive_reconcile_depth_ = 0;
    struct CachedVarianceSolve {
        std::uint64_t epoch = 0;
        double output_scale = 0.0;
        double calibration = 0.0;
        VarianceConvention convention = VarianceConvention::Predictive;
        UncertaintyMode mode = UncertaintyMode::MAP;
        bool active = false;
        bool hssvd = false;
        bool rff = false;
        bool precision = false;
        bool subset_footprint = false;
        int subset_configurations = 0;
        double sigma2 = 0.0;
        double predictive_scale = 1.0;
        std::uint64_t geometry_noise_revision = 0;
        std::vector<int> subset_ids;
        Eigen::MatrixXd positions;
        Eigen::MatrixXd energy;
        Eigen::MatrixXd gradient;
    };
    std::vector<CachedVarianceSolve> variance_solve_cache_;
    std::size_t variance_solve_cache_hits_for_testing_ = 0;
    [[nodiscard]] bool recallCachedVarianceSolve(Observation& query);
    void storeCachedVarianceSolve(const Observation& query);
    void invalidateObjectiveStationarityHessian() noexcept
    {
        objective_stationarity_hessian_chol_U_.resize(0, 0);
        objective_stationarity_hessian_valid_ = false;
        objective_stationarity_inverse_hessian_.resize(0, 0);
        objective_stationarity_inverse_hessian_valid_ = false;
    }
    [[nodiscard]] double objectiveStationaritySkipThreshold(
        const Eigen::VectorXd& theta_reference) const noexcept;
    [[nodiscard]] bool cacheObjectiveStationarityInverseHessian(
        const Eigen::MatrixXd& H_inverse,
        const Eigen::VectorXd& theta_reference);
    [[nodiscard]] bool cacheObjectiveStationarityHessian(
        const Eigen::VectorXd& opt_R_indices, const EigenMatrix& opt_R_matrix,
        const Eigen::VectorXd& opt_y, const Eigen::VectorXd& theta_reference);
    mutable std::size_t
        distributed_training_covariance_assemblies_for_testing_ = 0;
    mutable std::size_t training_geometry_apply_calls_for_testing_ = 0;
    mutable std::size_t factor_order_assemblies_for_testing_ = 0;
    mutable std::size_t factor_order_cross_assemblies_for_testing_ = 0;
    // Warm-start cache for the INLA mode finder. Saved at the exit of a
    // successful computeInlaPosteriorMode and reused as the dest Newton/RFO
    // seed on the next call. Dest rebuilds the Hessian each step; the
    // inverse-Hessian slot is the last exact H^{-1} when that factor exists.
    Eigen::VectorXd inla_warm_theta_;
    Eigen::MatrixXd inla_warm_inverse_hessian_;
    bool inla_warm_valid_ = false;

    // Transient Hutchinson stochastic-trace probes. When both non-null, the
    // hyperparameter-gradient trace term tr(K^-1 dK) is estimated by
    // accumulateBlockContribution as (1/m) sum_j w_j^T dK z_j, with z_j the
    // Rademacher probes (columns of *_Z) and w_j = K^-1 z_j (columns of *_W),
    // reusing the exact-path dK block traversal. nullptr => exact invC trace.
    // Set and cleared by calculateGradientWithCovFunc around the serial
    // gradient loop; read-only during the (possibly OpenMP-parallel) walk so
    // the bare pointers are safe to share. The number of probes m is
    // hutch_trace_W_->cols(); the caller divides the trace accumulator by m.
    const EigenMatrix* hutch_trace_W_ = nullptr;
    const EigenMatrix* hutch_trace_Z_ = nullptr;
    // Number of Rademacher probes for the Hutchinson stochastic-trace estimate
    // of tr(K^-1 dK) in the hyperparameter gradient. Set from the config
    // system (setHutchinsonProbes); 0 keeps the exact dense-inverse trace.
    int hutch_num_probes_ = 0;

    // HS-SVD eigen-form solver backend (#87): the training solve / log-det /
    // posterior variance are computed from the stable-basis eigendecomposition
    // K = Psi diag(S^2) Psi^T instead of the Cholesky-of-C + jitter ladder,
    // making the regularized GP linear algebra O(1)-conditioned regardless of
    // the nugget. Cholesky baselines opt out through setHssvdBackend(false).
    bool use_hssvd_backend_ = true;
    bool use_hssvd_objective_contractions_ = true;
    double hssvd_dual_chop_tol_ = 0.0;
    int hssvd_dual_randomized_sketch_ = 0;
    // Production default: the dual route eigendecomposes the
    // nobs x nobs kernel instead of the full N x N primal (30
    // percent of the np=1 NEB wall) at the same conditioning
    // quality; the d016 record and both CLI binaries use it.
    bool hssvd_dual_lapack_rrr_ = true;
    mutable std::size_t hssvd_hessian_vector_calls_for_testing_ = 0;
    Eigen::VectorXd hssvd_objective_alpha_;
    mutable EigenMatrix hssvd_objective_trace_basis_;
    mutable EigenMatrix hssvd_objective_trace_weighted_basis_;
    // The Cholesky objective needs no eigenbasis. Its covariance and row
    // layout are retained so diagnostics can materialize the same basis.
    mutable EigenMatrix hssvd_objective_pending_covariance_;
    void clearHssvdPendingCovariance() const;
    StructuredPermutation hssvd_objective_pending_permutation_;
    double hssvd_objective_pending_noise_ = 0.0;
    bool hssvd_objective_pending_lapack_rrr_ = false;
    bool ensureHssvdObjectiveTraceBasis() const;
    double hssvd_objective_trace_inv_noise_ = 0.0;
    bool hssvd_objective_trace_direct_inverse_ = false;
    bool hssvd_objective_basis_valid_ = false;
    // Identity stamp of the installed objective state: the combined
    // kernel hyperparameters (and noise) the basis was built at. A bare
    // validity bool lets any consumer pick up state another call path
    // installed at a DIFFERENT theta (the directional-curvature /
    // finite-difference probes evaluate at perturbed theta and must not
    // see the unperturbed basis). Consumers check the stamp against the
    // live parameters via hssvdObjectiveStampMatches(); installers write
    // it alongside basis_valid_.
    Eigen::VectorXd hssvd_objective_theta_stamp_;
    double hssvd_objective_sigma2_stamp_ =
        std::numeric_limits<double>::quiet_NaN();
    bool hssvdObjectiveStampMatches() const
    {
        if (!hssvd_objective_basis_valid_ || sexpat_cov_func == nullptr)
            return false;
        const Eigen::VectorXd theta = sexpat_cov_func->combineParameters();
        return hssvd_objective_theta_stamp_.size() == theta.size() &&
               hssvd_objective_theta_stamp_ == theta &&
               hssvd_objective_sigma2_stamp_ == sigma2;
    }
    void recordEnergyProfileSplit(double covariance_seconds,
                                  double factor_seconds,
                                  double posterior_seconds) noexcept;
    void recordGradientProfileSplit(double alpha_seconds,
                                    double inverse_seconds,
                                    double const_seconds,
                                    double sexpat_seconds) noexcept;
    void stampHssvdObjective()
    {
        hssvd_objective_theta_stamp_ =
            sexpat_cov_func != nullptr ? sexpat_cov_func->combineParameters()
                                       : Eigen::VectorXd();
        hssvd_objective_sigma2_stamp_ = sigma2;
    }
    // When the objective kept the canonical Cholesky factor of C cached, the
    // hyperparameter-gradient trace term tr(C^{-1} dK) runs on that factor
    // (the same reduction as the Cholesky backend) rather than the orthonormal
    // Q-form, so the gradient stays bit-consistent with the reference on
    // ill-conditioned C.
    bool hssvd_objective_trace_via_cholesky_ = false;
    mutable std::size_t leave_one_out_objective_evaluations_for_testing_ = 0;
    mutable std::size_t local_loo_objective_evaluations_for_testing_ = 0;
    const EigenMatrix* hssvd_trace_basis_ = nullptr;
    const EigenMatrix* hssvd_trace_weighted_basis_ = nullptr;
    double hssvd_trace_inv_noise_ = 0.0;
    bool hssvd_trace_direct_inverse_ = false;
    // Geometry handle the virtual evaluateEnergy(x, x_ind, y) routes through
    // when set, so the precomputed-geometry objective fast path stays behind
    // the overridable virtual energy. A subclass that overrides evaluateEnergy
    // (e.g. to inject a non-finite energy) therefore intercepts the geometry
    // path too, instead of being silently bypassed.
    const TrainingKernelGeometry* active_training_geom_ = nullptr;
    /// A geometry that several evaluations read, and what it was built from.
    struct FitGeometry {
        TrainingKernelGeometry geometry;
        EigenMatrix rows;
        Eigen::VectorXd indices;
        AtomsConfiguration conf;
        bool pair_local = false;
        double far_field_radius = 0.0;
        std::array<int, 4> grid{};  ///< Process grid of the per-rank subsets.
    };
    // The ranks build and release the first entry together. The second one
    // belongs to the rank-local evaluations of this rank.
    mutable FitGeometry fit_geometry_;
    mutable FitGeometry rank_fit_geometry_;
    mutable std::size_t fit_geometry_builds_for_testing_ = 0;
    const Eigen::VectorXd* active_training_w_ = nullptr;

    // When true, setHyperparameters leaves y_scale_=1, y_mean_=0 (raw targets).
    bool disable_output_normalization_ = false;
    bool output_scale_floor_ = false;
    // One setHyperparameters call after a failed fit. Not the public switch.
    bool output_scale_floor_once_ = false;
    bool collapsed_scale_recovery_active_ = false;
    PriorMeanStatistic prior_mean_statistic_ = PriorMeanStatistic::Mean;
    bool use_zbl_prior_mean_ = false;
    std::unique_ptr<priors::ZBLPriorMean> zbl_prior_mean_;
    bool use_ff_prior_mean_ = false;
    std::unique_ptr<priors::MorsePriorMean> ff_prior_mean_;
    std::string prior_mean_potential_;
    std::unique_ptr<priors::PotentialPriorMean> potential_prior_mean_;
    bool secant_quadratic_prior_active_ = false;
    Eigen::VectorXd secant_reference_position_;
    Eigen::VectorXd secant_reference_gradient_;
    Eigen::MatrixXd secant_hessian_;
    double secant_reference_energy_ = 0.0;
    mutable int secant_quadratic_prior_uses_ = 0;
    void applySecantQuadraticPrior(const Coord& positions,
                                   Eigen::Index energy_count,
                                   Eigen::VectorXd& targets) const;
    void addSecantQuadraticPrior(Observation& observation) const;
    void addPhysicalPriorToObservation(Observation& observation) const;
    std::uint64_t prior_evaluations_ = 0;
    double prior_seconds_ = 0.0;
    void configurePhysicalPriorMeans(const AtomsConfiguration& frame, bool zbl,
                                     bool morse, const std::string& spec);
    void dropFactorForPriorMeanChange();
    [[nodiscard]] bool zblPriorMeanActive() const noexcept
    {
        return use_zbl_prior_mean_ && zbl_prior_mean_ &&
               zbl_prior_mean_->active();
    }
    [[nodiscard]] bool ffPriorMeanActive() const noexcept
    {
        return use_ff_prior_mean_ && ff_prior_mean_ && ff_prior_mean_->active();
    }
    [[nodiscard]] bool potentialPriorMeanActive() const noexcept
    {
        return static_cast<bool>(potential_prior_mean_);
    }
    /// Potential, else Morse, else ZBL. The potential spec is refused when
    /// either of the other two is on, so an inactive potential leaves the
    /// Morse-then-ZBL choice unchanged.
    [[nodiscard]] bool priorMeanActive() const noexcept
    {
        return potentialPriorMeanActive() || ffPriorMeanActive() ||
               zblPriorMeanActive();
    }
    void subtractPriorMeanFromTargets(const Coord& positions,
                                      Eigen::Index energy_count,
                                      Eigen::VectorXd& targets) const;
    void addPriorMeanToObservation(Observation& observation) const;
    /// @brief Mean, unbiased variance and maximum of residual energies.
    ///
    /// Residuals are the observation energies after the active prior mean.
    /// The variance is the second moment about that mean, so a constant
    /// added to every energy changes the mean and leaves the variance at
    /// the rounding of the stored sample.
    void residualEnergyStatistics(const Observation& observation, double& mean,
                                  double& variance, double& maximum) const;
    void residualEnergyStatistics(const Observation& observation, double& mean,
                                  double& variance) const;
    StableBasisND hssvd_basis_;
    bool hssvd_basis_valid_ = false;
    // Descriptor standardization (mean, length scale per feature) used when the
    // basis was built; the cancellation-free predict at a query geometry must
    // standardize q the SAME way: q~ = (q - mean)/l. hssvd_feature_basis_ spans
    // the centred training descriptors in this standardized space; the
    // Cartesian-force chain rule scales the descriptor Jacobian by 1/l before
    // applying the affine-span projection.
    Eigen::RowVectorXd hssvd_mean_feat_;
    Eigen::VectorXd hssvd_l_feat_;
    Eigen::MatrixXd hssvd_feature_basis_;
    Eigen::MatrixXd hssvd_train_qtil_;
    std::vector<Eigen::MatrixXd> hssvd_train_jtil_;
    Eigen::VectorXd hssvd_dual_predict_weights_;
    // Per-training geometry contraction sum_c w_ic J_ic in standardized
    // descriptor coordinates for the HS-SVD dual Hessian-vector path.
    Eigen::MatrixXd hssvd_dual_force_jacobian_weights_;
    SexpatCF::PreparedAlphaK hssvd_dual_alpha_k_prepared_;
    struct AlphaKPredictCache {
        bool valid = false;
        Eigen::Index num_train_pts = 0;
        Eigen::Index dof = 0;
        int mpi_np = 1;
        int mpi_rank = 0;
        double far_field_radius = 0.0;
        AtomsConfiguration conf_info;
        Eigen::VectorXd theta;
        Eigen::VectorXd alpha;
        EigenMatrix x_train;
        std::vector<SexpatCF::PreparedAlphaK> chunks;
    };
    mutable AlphaKPredictCache alpha_k_predict_cache_;
    bool hssvd_dual_kernel_ = false;
    int hssvd_local_active_set_size_ = 0;
    int hssvd_local_posterior_active_set_size_ = 0;
    mutable Eigen::Index hssvd_last_local_active_set_config_count_for_testing_ =
        0;
    mutable Eigen::Index
        hssvd_last_local_active_set_observation_count_for_testing_ = 0;
    mutable double hssvd_last_local_active_set_condition_for_testing_ = 0.0;
    mutable Eigen::Index hssvd_last_local_posterior_config_count_for_testing_ =
        0;
    mutable Eigen::Index
        hssvd_last_local_posterior_observation_count_for_testing_ = 0;
    mutable double hssvd_last_local_posterior_condition_for_testing_ = 0.0;
    // Cancellation-free reduced posterior-mean coefficients p (length rank),
    // p_i = S_i^2/(S_i^2+sigma2) (Psi^T y), cached at refreshPosteriorWeights.
    // The HS-SVD posterior mean is predictEnergy(x*, p) (no large alpha
    // formed).
    Eigen::VectorXd hssvd_p_;
    // Leave-one-out variance calibration factor (>= 1.0), recomputed in
    // refreshPosteriorWeights alongside hssvd_p_ so it never goes stale
    // relative to the current basis/training targets. Multiplies the
    // REPORTED HS-SVD posterior variance (calculateVarianceHssvd) to correct
    // for a fitted amplitude that
    // understates the model's own leave-one-out prediction error; variance
    // TOLERANCES compared against that reported variance are never scaled by
    // it. See StableBasisND::computeVarianceCalibrationFactor.
    double hssvd_variance_calibration_factor_ = 1.0;
    mutable std::size_t hssvd_append_updates_for_testing_ = 0;
    mutable std::size_t hssvd_full_factorizations_for_testing_ = 0;
    mutable std::size_t distributed_hssvd_dual_kernel_assemblies_for_testing_ =
        0;
    mutable std::size_t
        distributed_hssvd_dual_kernel_factorizations_for_testing_ = 0;
    mutable std::size_t full_data_rebuilds_for_testing_ = 0;
    // Cancellation-free HS-SVD prediction of energy + Cartesian forces at the
    // query geometries in image1, using hssvd_basis_/hssvd_p_/standardization.
    void predictPotentialHssvd(Observation& image1);
    void predictPotentialHssvdDual(Observation& image1);
    void refreshHssvdDualForceJacobianWeights();
    /// Per-training sum_c w_ic Jtil_ic in standardized descriptor
    /// coordinates, contracted pairwise from `alpha_k` when it was prepared
    /// for the same training rows and weights.
    [[nodiscard]] Eigen::MatrixXd descriptorForceJacobianWeights(
        const SexpatCF::PreparedAlphaK& alpha_k,
        const std::vector<Eigen::MatrixXd>& train_jtil,
        const Eigen::VectorXd& predict_weights) const;
    /// Cross covariance of query configurations against every joint training
    /// row in the dual (descriptor) kernel. With energy_only the query side
    /// carries one column per configuration instead of (dof + 1).
    [[nodiscard]] bool assembleHssvdDualCrossCovariance(
        const EigenMatrix& positions, EigenMatrix& Kstar,
        Eigen::VectorXd* prior_diag, bool energy_only) const;
    [[nodiscard]] bool assembleHssvdDualFullCrossCovariance(
        const EigenMatrix& positions, EigenMatrix& Kstar,
        Eigen::VectorXd* prior_diag) const
    {
        return assembleHssvdDualCrossCovariance(positions, Kstar, prior_diag,
                                                /*energy_only=*/false);
    }
    /// Diagonal of K + eta2 I that the posterior conditions on, in training
    /// units: the Gaussian likelihood variance plus the jitter. The dense
    /// factor and the HS-SVD posterior weights invert this matrix, so every
    /// HS-SVD variance and covariance path inverts it too; a smaller eta2
    /// would give the moments of a different posterior than the mean.
    [[nodiscard]] double totalPosteriorNoiseVariance() const noexcept
    {
        return (lik_gaussian ? lik_gaussian->getSigma2() : 0.0) + jitter_sigma2;
    }
    /// Replace dual/full-prior residuals at queries that coincide with a
    /// training configuration by the HS-SVD model's latent train-row variance
    /// eta2 - eta2^2 diag((K_r+eta2 I)^{-1}). Dual prior minus rank-r
    /// projection leaves O(prior) force residual on observed rows and
    /// deadlocks joint force readiness once the band is fully observed.
    /// observation_noise, in the layout of VarEG_R, is the likelihood
    /// variance the caller's prior carries on top of the kernel (what
    /// priorFromKernelDiagonal adds to zero); a matched channel reports its
    /// latent variance plus that term, as the dense posterior does.
    /// Returns false when a matched channel is non-finite or negative
    /// beyond the rounding allowance.
    [[nodiscard]] bool applyHssvdTrainingRowLatentVariance(
        const EigenMatrix& query_positions, Eigen::VectorXd& VarEG_R,
        double total_sigma2, const Eigen::VectorXd* observation_noise = nullptr,
        std::vector<char>* replaced = nullptr) const;
    /// `replaced`, when given, is resized to the number of entries and set to
    /// 1 for each entry (diagonal entry for the covariance forms) this call
    /// wrote, so the Schur floor, which must run after it, skips them.
    void applyHssvdTrainingRowLatentCovariance(
        const EigenMatrix& query_positions, EigenMatrix& covariance,
        double total_sigma2, std::vector<char>* replaced = nullptr) const;
    void applyHssvdTrainingRowLatentCrossCovariance(
        const EigenMatrix& left, const EigenMatrix& right,
        EigenMatrix& covariance, double total_sigma2,
        std::vector<char>* replaced_diagonal = nullptr) const;
    [[nodiscard]] Eigen::VectorXi hssvdTrainingChannelsForQueries(
        const EigenMatrix& query_positions) const;
    [[nodiscard]] Eigen::VectorXi hssvdTrainingChannelsForQueries(
        const EigenMatrix& query_positions, const EigenMatrix& training_rows,
        const Eigen::VectorXd& indices) const;
    void calculateVarianceHssvdDual(Observation& image1);
    [[nodiscard]] bool hasMaterializedHssvdBackground() const noexcept;
    [[nodiscard]] bool canUseHssvdVariance() const noexcept;
    /// Conditional variance in the units used by integrated posterior arms.
    void calculateMapVarianceInTrainingUnits(Observation& image);
    bool refreshFullDataPosteriorHssvd();
    [[nodiscard]] MeanHessianProductStatus meanHessianProductHssvd(
        const Coord& R, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector) const;
    /// Prepared dual block: Unavailable when it is not prepared, Refused
    /// when it is prepared and does not apply, Computed when the product
    /// was written.
    [[nodiscard]] MeanHessianProductStatus calculateMeanHessianVectorHssvdDual(
        const Coord& R, const Eigen::VectorXd& direction,
        Eigen::VectorXd& hessian_vector) const;
    struct HssvdDualLocalModel {
        EigenMatrix train_x;
        Eigen::VectorXd train_indices;
        StableBasisND basis;
        Eigen::MatrixXd train_qtil;
        std::vector<Eigen::MatrixXd> train_jtil;
        Eigen::VectorXd predict_weights;
        Eigen::MatrixXd force_jacobian_weights;
        Eigen::Index config_count = 0;
        Eigen::Index observation_count = 0;
        double condition_number = 0.0;
    };
    void applyHssvdLocalTrainingRows(const HssvdDualLocalModel& model,
                                     const EigenMatrix& positions,
                                     const EigenMatrix& cross,
                                     EigenMatrix& covariance) const;
    [[nodiscard]] std::vector<int> selectHssvdLocalActiveSet(
        const Coord& R, int active_set_size) const;
    [[nodiscard]] std::vector<int> selectHssvdLocalActiveSetForPositions(
        const EigenMatrix& positions, int active_set_size) const;
    [[nodiscard]] bool buildHssvdDualLocalModelFromSelection(
        const std::vector<int>& selected, HssvdDualLocalModel& model) const;
    [[nodiscard]] bool buildHssvdDualLocalModel(
        const Coord& R, HssvdDualLocalModel& model) const;
    [[nodiscard]] bool projectLocalHssvdCovariance(
        const EigenMatrix& positions, const EigenMatrix& query_rows,
        const Eigen::VectorXd& query_indices, const EigenMatrix& prior,
        HssvdDualLocalModel& local_model, EigenMatrix& cross_covariance,
        EigenMatrix& K_post);
    [[nodiscard]] bool calculateObservationPosteriorCovarianceHssvdLocal(
        const EigenMatrix& positions, const EigenMatrix& query_rows,
        const Eigen::VectorXd& query_indices, const EigenMatrix& prior,
        EigenMatrix& K_post);
    [[nodiscard]] bool prepareMeanHessianVectorHssvdDualFromWeights(
        const Coord& R, const Eigen::MatrixXd& train_qtil,
        const std::vector<Eigen::MatrixXd>& train_jtil,
        const Eigen::VectorXd& predict_weights,
        const Eigen::MatrixXd& force_jacobian_weights,
        PreparedHssvdHessianVector& prepared) const;
    [[nodiscard]] bool applyMeanHessianBlockHssvdImpl(
        const PreparedHssvdHessianVector& prepared,
        const Eigen::MatrixXd& directions,
        Eigen::MatrixXd& hessian_block) const;
    // Build hssvd_basis_ from the training configs in x (R_matrix): extract the
    // unique positions (every (D+1)-th row, D = x.cols() Cartesian comps),
    // compute inverse-distance descriptors q + Jacobian dq/dx per config, map
    // SexpatCF -> StableBasis (standardized q gives unit descriptor shapes,
    // overall_scale = magnSigma2), and factorize the affine-span design. Sets
    // hssvd_basis_valid_. Returns false (and leaves it invalid) if the mapping
    // is unavailable so the caller falls back to the Cholesky path.
    bool factorizeStableBasisFromTraining(const EigenMatrix& x,
                                          const Eigen::VectorXd& x_ind);
    void clearHssvdBasisState();
    void configureExactCompositeKernel();
    void restoreBaseKernelExecutionConfig();
    /// Energy marginal of an active posterior: one batched triangular solve
    /// of the energy columns against the factors already in hand. False asks
    /// the caller for the joint operator.
    [[nodiscard]] bool tryActivePosteriorEnergyVariance(
        const EigenMatrix& positions, Eigen::VectorXd& energy_variance);
    /// True when `serial_factor_signature_` is exactly this permuted design.
    [[nodiscard]] bool reuseSerialFactorIfCurrent(
        const EigenMatrix& x_ordered, const Eigen::VectorXd& ind_ordered,
        const Eigen::VectorXd& constant_update);
    [[nodiscard]] bool assembleHssvdDualTrainingKernel(
        const Eigen::MatrixXd& qtil, const std::vector<Eigen::MatrixXd>& jtil,
        EigenMatrix& kernel) const;
#ifdef GPR_LINALG_SCALAPACK
    [[nodiscard]] bool assembleHssvdDualTrainingKernelDistributed(
        const EigenMatrix& x, const Eigen::VectorXd& x_ind,
        std::vector<double>& kernel_dist, int desc[9], int& nobs);
#endif
    // One-shot (per process) diagnostic: when use_hssvd_backend_, print the
    // conditioning of the stable basis owned by the active HS-SVD posterior.
    void maybeDiagnoseHssvd();
    mutable std::size_t inla_warm_start_hits_for_testing_ = 0;
    std::size_t last_inla_iterations_ = 0;
    int last_refit_kind_ = 2;
    // The mode search stopped because the gradient test passed.
    bool last_inla_met_gradient_tolerance_ = false;
    // The mode search used every Newton step without that test.
    bool last_inla_exhausted_step_cap_ = false;
    double last_stationarity_shift_ = std::numeric_limits<double>::quiet_NaN();
    double last_stationarity_threshold_ =
        std::numeric_limits<double>::quiet_NaN();
    int last_stationarity_model_ = 0;
    VarianceConvention variance_convention_ = VarianceConvention::Predictive;
    bool descriptor_predictor_enabled_ = true;
    /// Descriptor state (hssvd_train_qtil_/jtil_, feature scales) is valid for
    /// the current training rows and weights on a non-stable-basis backend.
    bool descriptor_predictor_ready_ = false;
    /// Physical dimension of a fitted complete Cartesian joint layout.
    Eigen::Index full_cartesian_training_dimension_ = -1;
    /// Inverse-distance descriptors of the unique training configurations in
    /// the joint layout x (energy rows first): per-pairtype scales from the
    /// Sexpat lengthscales, centred and scaled features, scaled Jacobians.
    [[nodiscard]] bool buildDualDescriptors(
        const EigenMatrix& x, Eigen::VectorXd& l_feat,
        Eigen::RowVectorXd& mean_feat, Eigen::MatrixXd& Q,
        std::vector<Eigen::MatrixXd>& jac) const;
    /// Cholesky/dense backends: install the descriptor state for R_matrix and
    /// take the posterior weights from alpha, so predictions run through
    /// predictPotentialHssvdDual.
    void prepareDescriptorPredictor();
    void refreshPosteriorWeightsImpl(const Eigen::VectorXd& y);
    /// Diagonal of the likelihood covariance for query rows in the joint
    /// (energy, gradient) layout produced by
    /// assembleMatrixOfRepetitiveCoordinates.
    [[nodiscard]] Eigen::VectorXd likelihoodDiagonal(const Coord& rows) const;
    /// Kernel self variances in joint [E; G] order, without a covariance
    /// matrix between distinct query configurations.
    [[nodiscard]] Eigen::VectorXd observationKernelDiagonal(
        const EigenMatrix& positions, bool include_constant = true) const;
    /// First training column without the constant, for differences in energy.
    [[nodiscard]] Eigen::VectorXd predictionEnergyReference();
    void evaluateSignalCrossCovariance(const EigenMatrix& x1,
                                       const EigenMatrix& x2,
                                       const Eigen::VectorXd& x1_ind,
                                       const Eigen::VectorXd& x2_ind,
                                       EigenMatrix& cross,
                                       bool serial_per_rank) const;
    [[nodiscard]] double kernelNuggetCoefficient(
        Eigen::Index observations) const;
    void applyKernelNugget(EigenMatrix& kernel,
                           Eigen::Index observations) const;
    void removeKernelNuggetFromDiagonal(const Coord& rows,
                                        Eigen::VectorXd& diagonal) const;
    /// prior_diag holds the kernel-only prior: add the likelihood diagonal
    /// under the Predictive convention.
    void priorFromKernelDiagonal(const Coord& rows,
                                 Eigen::VectorXd& prior_diag) const;
    /// prior_diag holds the training-covariance prior (kernel plus
    /// likelihood): remove the likelihood diagonal under Latent.
    void priorFromTrainingDiagonal(const Coord& rows,
                                   Eigen::VectorXd& prior_diag) const;
    std::optional<HyperparameterOptimizationMode> hyperparameter_mode_override_;
    mutable std::size_t inla_warm_start_misses_for_testing_ = 0;
    struct DistributedFactorState;
    std::unique_ptr<DistributedFactorState> scalapack_state_;
    /// Dense Cholesky cache. A later design that keeps these permuted rows
    /// as a prefix, with the same kernel, noise and jitter, extends L by a
    /// block bordering step (Woodbury / Schur, O(n^2 k)) instead of
    /// reassembling and refactorizing the whole covariance. The same design
    /// at the same theta reuses L.
    // The covariance column belongs to the factor. Recapturing the
    // operator signature for the predictive weights leaves it intact.
    Eigen::VectorXd serial_reference_column_;
    struct SerialFactorSignature {
        EigenMatrix rows;
        Eigen::VectorXd indices;
        Eigen::VectorXd constant;
        Eigen::VectorXd noise;
        Eigen::VectorXd theta;
        double jitter_sigma2 = 0.0;
        double nugget_coefficient = 0.0;
        /// Theta packs the active length. That length is the chart length
        /// while a chart is installed, so a chart-length edit already misses
        /// on theta. Attaching a chart at the same numeric length leaves
        /// theta unchanged; the flag and the chart pointer name that chart.
        /// A heat kernel is const, and a new weight replaces its pointer.
        /// The append border refuses every chart. A geodesic summand extends
        /// when the saved factor already includes that heat kernel.
        bool manifold_chart = false;
        bool geodesic_heat = false;
        std::shared_ptr<const geometry::InternalCoordinateChart> chart_identity;
        std::shared_ptr<const GeodesicHeatEnergyForceKernel> heat_identity;
        /// Kernel configuration read by the covariance. Compared with
        /// detail::sameSexpatGeometry, which includes the active type count.
        AtomsConfiguration kernel_geometry{};
        double far_field_radius = 0.0;
        /// Approximation installed for this identity. The Cholesky reuse
        /// check does not read these; prediction does, so an RFF or HS-SVD
        /// posterior is not replaced by a dense factor of a different mode.
        bool correction = false;
        bool rigid = false;
        bool rff = false;
        int rff_features = 0;
        bool hssvd = false;
        /// True only after the predictive weights for this identity are
        /// installed. An objective factorization records the operator and
        /// leaves this false, because its right hand side may not be the
        /// training targets.
        bool predictive = false;
        bool valid = false;
    } serial_factor_signature_;
    /// Operator the representer weights and the HS-SVD basis were solved
    /// for. decomposeCovarianceMatrix records a factor for the live operator
    /// and does not write this signature, so that factor validates only
    /// weights solved for the same operator.
    SerialFactorSignature solved_weights_signature_{};
    /// Theta of the last finite `evaluateEnergy(w, ...)`. Cleared by
    /// `setParameters`, so a gradient may reuse that factor only at this theta.
    Eigen::VectorXd last_objective_theta_;

    // A non-finite jitter is not a zero regulariser. The Cholesky diagonal
    // adds jitter only when it compares greater than zero, and that
    // comparison is false for NaN, so the factor would be the jitter-free
    // posterior.
    void requireFiniteJitter(double value) const
    {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("jitter_sigma2 must be finite");
        }
    }

    // Physical output-noise variance. LikGaussian stores the corresponding
    // variance in standardized GP training-target units.
    double sigma2;
    double jitter_sigma2;
    // Data-driven descriptor-space length-scale seed recorded by
    // setHyperparameters when it seeds the SExp length scale. The value is
    // the mean per-pairtype standard deviation of the inverse-distance
    // descriptors, with a covalent-radius fallback for degenerate samples.
    double seed_length_scale_ = 0.0;
    // Output-normalization transform (transform-at-the-GP-boundary; see
    // scripts/derive_gp_normalization.py). The GP trains on standardized
    // targets E~=(E-y_mean_)/y_scale_ and G~=G/y_scale_ (y_scale_ = sigma_E);
    // predictions are un-normalized as E = y_scale_*E~ + y_mean_,
    // grad = y_scale_*grad~, var = y_scale_^2*var~. Identity (0,1) until the
    // data defines a scale.
    double y_mean_ = 0.0;
    double y_scale_ = 1.0;
    // y_scale_ is exactly 1 when output normalization is disabled, and the
    // training and physical units then coincide. Any other value converts
    // between them only when it is finite and positive and its square is a
    // finite normal binary64.
    [[nodiscard]] bool outputScaleConvertsUnits() const noexcept
    {
        if (y_scale_ == 1.0) return true;
        if (!std::isfinite(y_scale_) || !(y_scale_ > 0.0)) return false;
        const double scale_squared = y_scale_ * y_scale_;
        return std::isfinite(scale_squared) &&
               scale_squared >= std::numeric_limits<double>::min();
    }
    [[nodiscard]] double checkedOutputVarianceScaleSquared() const
    {
        if (!outputScaleConvertsUnits())
            throw std::domain_error(
                "posterior covariance needs a finite positive output scale "
                "whose square is a normal binary64");
        return y_scale_ * y_scale_;
    }
    [[nodiscard]] double outputVarianceScaleSquared() const noexcept
    {
        if (!std::isfinite(y_scale_) || !(y_scale_ > 0.0)) return 1.0;
        const double scale_squared = y_scale_ * y_scale_;
        return std::isfinite(scale_squared) && scale_squared > 0.0
                   ? scale_squared
                   : 1.0;
    }
    /// The virtual derivative pin is a physical variance. The training
    /// diagonal is in output-scale units, the same units as the converted
    /// likelihood noise, so the pin is divided by y_scale^2 there.
    void publishVirtualObservationNoiseScale() noexcept
    {
        if (lik_gaussian)
            lik_gaussian->setTrainingOutputVarianceScale(
                outputVarianceScaleSquared());
    }
    [[nodiscard]] double physicalToTrainingNoiseVariance(
        double physical_variance) const noexcept
    {
        return physical_variance / outputVarianceScaleSquared();
    }
    [[nodiscard]] double trainingToPhysicalNoiseVariance(
        double training_variance) const noexcept
    {
        return training_variance * outputVarianceScaleSquared();
    }
    void invalidateLikelihoodNoiseDependentState();
    // setHyperparameters passes OnlyWhenScaleConvertsUnits and keeps the
    // outputScaleConvertsUnits() guard. restoreOutputTransform passes
    // EvenWhenScaleDoesNotConvertUnits, so a subnormal or overflowing
    // square divides as it does in updateModelWithFullData.
    enum class RestandardizeDivision {
        OnlyWhenScaleConvertsUnits,
        EvenWhenScaleDoesNotConvertUnits,
    };
    void restandardizeFittedTargets(RestandardizeDivision division);
    // Latch: the no-output-norm constant prior mean is computed on the first
    // data-bearing setHyperparameters and never overwritten. Incremental
    // target-dependent caches (HS-SVD rank-block appends) assume the output
    // transform is fixed between full rebuilds; see setHyperparameters.
    bool y_mean_frozen_ = false;

    // Standardize an assembled [E ; G] target vector in place: centre the
    // energy block by y_mean_ and scale the whole vector by 1/y_scale_ (so
    // the gradient block is G/y_scale_). Called after every
    // assembleVectorFromEnergyAndGradient so the kernel (magnSigma2=1,
    // l=sigma_E/sigma_G, constSigma2=0) sees calibrated targets.
    inline void standardizeTargets(Eigen::VectorXd& y,
                                   Eigen::Index energy_count) const
    {
        const Eigen::Index n =
            std::max<Eigen::Index>(0, std::min(energy_count, y.size()));
        if (n > 0) y.head(n).array() -= y_mean_;
        if (y_scale_ > 0.0 && y_scale_ != 1.0) y /= y_scale_;
    }
    // Number of NEB chain images, set by the driver. Some GP-NEB controls use
    // it to scale path-local criteria by the image count.
    int chain_image_count_ = 0;
    // Absolute kernel length-scale floor for the MAP projection domain;
    // 0 disables it. See setLengthscaleFloor.
    double lengthscale_floor_ = 0.0;
    uint8_t optimization_alg;
    uint8_t report_level;

    std::unique_ptr<LikGaussian> lik_gaussian;
    std::unique_ptr<ConstantCF> const_cov_fun;

    io::LogManager log_man;

    struct OptimizerState;
    std::unique_ptr<OptimizerState> optimizer_state_;
    std::shared_ptr<linalg::BackendContext> backend_context_;
    void selectHyperparameterOptimizer(
        HyperparameterOptimizationMode mode) noexcept;
    // RGMIN_LBFGS is 3 (rgmin.h). Stored as int so this header does not
    // include rgmin.h and the member exists in builds that do not link rgmin.
    int rgmin_method_ = 3;
    bool rgmin_method_set_ = false;
    int variance_subset_configurations_ = 0;
    std::uint64_t variance_subset_epoch_ = 0;
    std::vector<int> variance_subset_ids_;
    EigenMatrix variance_subset_rows_;
    Eigen::VectorXd variance_subset_indices_;
    std::shared_ptr<linalg::BackendContext> variance_subset_backend_;
    EigenMatrix variance_subset_factor_;
    std::size_t variance_subset_queries_ = 0;
    std::size_t variance_subset_factorizations_ = 0;
    std::vector<int> variance_subset_forced_ids_;
    bool variance_subset_footprint_ = false;
    bool anneal_enabled_ = false;
    bool surrogate_contradicted_ = false;
    std::size_t last_fit_evaluations_ = 0;
    /// Automatic anneal work basis under the local single-entry request policy.
    std::size_t last_fit_budget_evaluations_ = 0;
    std::size_t anneal_budget_ = 0;
    std::size_t anneal_replicas_ = 4;
    std::size_t anneal_every_ = 0;
    std::uint64_t anneal_seed_ = 0;
    std::size_t anneal_fit_counter_ = 0;
    AnnealStageSummary last_anneal_stage_;
    ScgOptimizationSettings scg_opt_settings;
    ModeRefitPolicy mode_refit_policy_;
    CeresOptimizationSettings ceres_opt_settings;

protected:
    [[nodiscard]] linalg::BackendContext& backend() const
    {
        return *backend_context_;
    }
    /// The training Gram through the operator layer's dense Cholesky
    /// backend, on the current factor L.
    [[nodiscard]] linalg::linop::DenseCholeskySolver trainingSolver() const
    {
        return {backend(), L, &dense_results_, resident_training_factor_};
    }
    void retainTrainingCholeskyFactor();
    void releaseTrainingKokkosFactor();
    void clearTrainingCholeskyFactor();
    bool is_training_cov_matrix_evaluated;
    bool is_decomposed_succesfully;
    static int chooseFarthestPointDeterministic(
        const std::vector<std::pair<int, double>>& candidate_distances,
        double tolerance = 1e-12);

private:
    // Set true on convergence failure inside optimize() /
    // optimizeFactorized() / optimizeLaplaceINLA(); read via the public
    // failedOptim() getter and by the SCG / FPS retry loop in
    // optimize(). Default-initialised to false so a fresh model reads
    // as "no prior failure".
    bool failedOptimizer = false;
    bool last_failed_fit_improved_ = false;
    [[nodiscard]] double gradientImpliedOutputScaleFloor(
        const Observation& observation) const;
    bool posteriorMissesObservedForces(const Observation& observation);
    void recoverCollapsedOutputScale(const Observation& observation);
    // RMS of the centered targets in the objective frame of the last fit.
    // Stays 1 when that frame does not rescale, which is every fit with
    // output standardization on, and when the fit stops before entering it.
    double last_objective_frame_scale_ = 1.0;
    // A scaled objective frame borrows C and L. That factor is not the
    // fitted posterior. Leaving the frame drops it, and the next full-data
    // rebuild publishes the posterior of the hyperparameters then installed.
    bool objective_frame_active_ = false;
    bool objective_frame_borrowed_factor_ = false;
    bool objective_factor_needs_refit_ = false;
    void noteObjectiveFrameBorrowedFactor() noexcept
    {
        if (objective_frame_active_) objective_frame_borrowed_factor_ = true;
    }
    void publishDroppedObjectivePosterior(const Observation& observation);
    // False when the objective of the last failed fit was non-finite at the
    // fitted theta and at the input theta; only tracked when
    // subset_failure_escalation_ is off.
    bool last_failed_fit_evaluable_ = true;
    bool subset_failure_escalation_ = true;
    double rgmin_initial_log_move_ = 1.0;
    bool rgmin_initial_log_move_whole_session_ = true;
    // On: a fit whose new rows the previous curvature still describes
    // transplants that record. Measured rows worth a nat or more drop it
    // (measuredRowsAgreeWithPosterior) and the next fit opens cold.
    bool rgmin_warm_start_ = true;
    std::size_t last_fit_configurations_ = 0;

    // The objective and result of the last converged subset fit. A later fit
    // on the same rows from the same theta under the same configuration
    // minimizes the same function from its own minimizer.
    struct ConvergedSubsetFit {
        bool valid = false;
        Observation subset;
        Eigen::VectorXd theta;
        double sigma2 = 0.0;
        std::vector<bool> entry_mask;
        HyperparameterOptimizationMode optimization_mode{};
        HyperparameterObjectiveMode objective_mode{};
        double lengthscale_floor = 0.0;
        double kappa_max = 0.0;
        bool principled_nugget = false;
        // Everything else that defines the minimized objective or the start.
        ScgOptimizationSettings settings;
        double prior_gaussian[3] = {0.0, 0.0, 0.0};
        double prior_sqrtt[3] = {0.0, 0.0, 0.0};
        bool optimize_sigma2 = false;
        double constant_sigma2 = 0.0;
        double jitter_sigma2 = 0.0;
        GPModelProfile model_profile{};
        bool hssvd_backend = false;
        AtomsConfiguration atoms_config;
        AtomsConfiguration kernel_configuration;
        double far_field_radius = 0.0;
    };
    // MAP gradient norm at the last fitted theta, evaluated only while the
    // unchanged-subset skip is enabled; NaN when not evaluated.
    double last_fit_gradient_norm_ = std::numeric_limits<double>::quiet_NaN();
    bool skip_unchanged_subset_fit_ = false;
    std::size_t unchanged_subset_fit_skips_ = 0;
    ConvergedSubsetFit converged_subset_fit_;
    [[nodiscard]] bool subsetFitUnchanged(
        const Observation& fit_observation) const;
    void recordConvergedSubsetFit(const Observation& fit_observation,
                                  const std::vector<bool>& entry_mask);

    Index_t num_of_potential_calls;

    // Corrected noise: catlearn-style diagonal regularization.
    // corr = (sum(K_diag))^2 * eps / (n^2 * eps - 1)
    bool use_correction_ = false;
    double correction_eps_ = 1e-10;

    AtomsConfiguration atoms_config;
    struct farthest_point_sampling_t {
        int history;
        int latest_points;
        DistanceMetricType metric;
    } fps_options;

    // Random Fourier Features (RFF) layered predict cache. Built once
    // per outer dimer iter via buildRFFModel after the MAP fit; the
    // per-call predict cost drops from O(N (D+1)) to O(D_rff D)
    // (constant in the training-set size). Used by
    // calculatePotentialRFF when the LAPLACE_SLICE arm is active and
    // rff_features_ > 0; INLA-Delta variance is unchanged.
    RFFModel rff_model_;
    int rff_features_ = 0;  // 0 = exact GP (default; bit-identical to main)
    int rff_features_requested_ = 0;  // user-requested D_rff; rebuild trigger
    // Opt-in held-out choice of D. Off by default; the fixed-count path
    // does not read these.
    bool rff_auto_ = false;
    double rff_force_tol_fraction_ = 0.0;
    // The feature model trains in standardized output coordinates, both
    // for a fixed count and for automatic selection. calculatePotentialRFF
    // and calculateVarianceRFF put the output transform back when this is
    // set. It stays false until a model is built.
    bool rff_standardized_targets_ = false;
    RFFFeatureSelection rff_selection_;
    void rffObservationNoise(double& energy_noise,
                             double& gradient_noise) const;
    [[nodiscard]] Observation rffResidualObservation(
        const Observation& training_data) const;
    [[nodiscard]] Observation rffStandardizedResidual(
        const Observation& training_data, double& energy_noise,
        double& gradient_noise) const;
    void rffUnstandardizePrediction(Observation& prediction) const;
    void buildValidatedRFFModel(const Observation& training_data, int features);
    void logRFFFeatureSelection(const RFFFeatureSelection& report);
    // Set in updateModelWithFullData when the design crosses the RFF
    // cutoff (n_design >= 2*D_rff): the exact dual-kernel eigensolve is
    // replaced by the RFF Bayesian-linear-regression model, which then
    // supplies BOTH the predict mean and variance (the dispatchers
    // intercept on this flag). False below the cutoff, so small-rank
    // systems keep the exact path bit-identical -- the artifact-free
    // guarantee the cutoff buys. Reset every
    // updateModelWithFullData so a system that drops back below the
    // cutoff reverts to exact.
    bool rff_replaces_exact_ = false;

protected:
    bool use_precision_ = false;
    mutable linalg::linop::DenseResultCache dense_results_;
    // Always present. A non-Kokkos build leaves both pointers empty; the
    // method definitions live in DevicePosterior.cpp under GPR_LINALG_KOKKOS.
    std::shared_ptr<const linalg::KokkosFactor> resident_training_factor_;
    std::shared_ptr<linalg::KokkosMolecularPosterior> device_posterior_;
    bool device_targets_placeholder_ = false;
    /// Training rows at which a device allocation failed. A design this
    /// large or larger is conditioned on the host for the rest of the run.
    Eigen::Index device_row_limit_ = std::numeric_limits<Eigen::Index>::max();
    [[nodiscard]] bool canUseDevicePosterior() const;
    [[nodiscard]] bool hasDevicePosterior() const noexcept;
    std::optional<double> conditionDevicePosterior(
        const EigenMatrix& rows, const Eigen::VectorXd& indices,
        const Eigen::VectorXd& targets, bool placeholder_targets = false);
    bool devicePosteriorGradient(Eigen::VectorXd& gradient);
    bool predictDevicePosterior(Observation& image, bool variance);
    void refreshDeviceVarianceCalibration();
    void materializeDeviceFactor() const;
    void materializeDeviceAlpha() const;
    std::size_t gradient_replicated_inverse_entries_for_testing_ = 0;
    struct KrylovObjectiveState {
        ObjectivePlan plan;
        Eigen::Index forced_rank = 0;
        std::shared_ptr<const EigenMatrix> covariance;
        std::shared_ptr<linalg::linop::KrylovCovarianceSolver> solver;
        Eigen::VectorXd theta;
        Eigen::VectorXd y;
    };
    KrylovObjectiveState krylov_objective_;
    ObjectiveBackend objective_backend_override_ = ObjectiveBackend::Dense;
    /// Update the plan from the dense factor just formed at this order.
    void planObjectiveBackend(const EigenMatrix& x, const Eigen::VectorXd& y);
    [[nodiscard]] std::optional<Eigen::VectorXd> krylovAddedDiagonal(
        const EigenMatrix& x);
    /// The objective's data term through the Krylov backend, or nothing
    /// when the plan or the budget hands it to the dense factor.
    [[nodiscard]] std::optional<double> evaluateKrylovObjective(
        const Eigen::VectorXd& constant_update, const EigenMatrix& x,
        const Eigen::VectorXd& y);
    /// Gradient at the Krylov objective's parameters: its weights for the
    /// quadratic terms and its probes for every trace.
    void evaluateKrylovGradient(const EigenMatrix& x,
                                const Eigen::VectorXd& x_ind,
                                Eigen::VectorXd& gradient,
                                const TrainingKernelGeometry* training_geom);
    /// Kernel, constant and likelihood parameters the objective was
    /// evaluated at, to tie a gradient call to it.
    [[nodiscard]] Eigen::VectorXd objectiveParameterStamp() const;
    EigenMatrix C;  // Auxiliary matrix
    mutable EigenMatrix
        L;              // Low-triangle matrix of a decomposed covariance matrix
    Eigen::VectorXd b;  // Auxiliary vector
    mutable Eigen::VectorXd a;  // Posterior mean prediction w.r.t energy
    EigenMatrix R_matrix;  // Matrix of coordinates assembled from gpr::Coord
    Eigen::VectorXd R_indices;  // Vector of indices that correspond to
                                // repetitive rows in R_matrix
    StructuredPermutation training_permutation_;
    bool has_training_permutation_ = false;
    Eigen::VectorXd
        energy_and_gradient;  // Vector of combined energy and gradients
    // --- Members for Dynamic History Sizing ---
    std::deque<Eigen::VectorXd> hyperparameter_history_;

    // --- Tunable parameters for the heuristic ---
    const bool use_hod = true;  // hyperparameter oscillation detection
    // How many past steps to look at.
    const int monitoring_window_ = 5;
    // If >this% of updates are oscillations, increase history.
    const double flip_threshold_ = 0.8;
    // How much to increase history by.
    const int history_increment_ = 2;
    // A sane upper limit to prevent performance issues.
    const int max_history_ = 30;
    std::vector<bool> optimization_row_pool_;
    Coord optimization_required_positions_;
    Observation selectOptimizationSubset(
        const Observation& full_observation) const;
    /// Rows selectOptimizationSubset would keep, in ascending order: the
    /// same latest-points-plus-FPS choice, without copying the observation.
    std::vector<int> selectOptimizationSubsetRows(
        const Observation& full_observation) const;
    /// Same latest-points-plus-FPS choice as the hyperparameter subset.
    /// `fit_subset` keeps required rows and the caller pool; a training-set
    /// cap selects from every row.
    std::vector<int> selectFarthestPointRows(
        const Observation& full_observation, int count, bool fit_subset) const;
    void captureFittedHyperparameterDensity(
        const Coord& positions, const Eigen::VectorXd& targets,
        const Eigen::VectorXd& theta,
        const funcmin::MapObjectiveConfig& penalty, double target_scale,
        bool use_ties);
    struct OptimizationObjectiveFrame {
        double target_scale = 1.0;
        double saved_likelihood_sigma2 = 0.0;
        double saved_jitter_sigma2 = 0.0;
        double saved_const_sigma2 = 0.0;
        bool has_const_covariance = false;
        // Output-noise variance, and the Sexpat signal variance and length
        // scales, at entry. leave() writes them back when the frame scaled
        // the targets. The output-noise member is this saved value, not the
        // likelihood. A normal exit still installs the caller's unscaled
        // theta afterwards.
        double saved_sigma2 = 0.0;
        bool saved_kernel = false;
        double saved_magn_sigma2 = 0.0;
        FieldMatrixd saved_length_scales;
        std::optional<PriorBase> saved_magnitude_prior;
    };
    OptimizationObjectiveFrame enterOptimizationObjectiveFrame(
        Eigen::VectorXd& targets, Eigen::Index energy_count,
        Eigen::VectorXd* theta);
    void leaveOptimizationObjectiveFrame(
        const OptimizationObjectiveFrame& frame,
        Eigen::VectorXd* theta) noexcept;
    /// Restores the frame on every exit, including an exception from the
    /// objective. Explicit leave() disarms it so the saved state is restored
    /// once, with the theta pointer the caller passes. When the frame scaled
    /// the targets, that restore includes the output-noise variance saved at
    /// entry and the Sexpat signal variance and length scales saved at entry.
    class OptimizationObjectiveFrameGuard {
    public:
        explicit OptimizationObjectiveFrameGuard(
            GaussianProcessRegression& model);
        OptimizationObjectiveFrameGuard(
            const OptimizationObjectiveFrameGuard&) = delete;
        OptimizationObjectiveFrameGuard& operator=(
            const OptimizationObjectiveFrameGuard&) = delete;
        ~OptimizationObjectiveFrameGuard();

        void enter(Eigen::VectorXd& targets, Eigen::Index energy_count,
                   Eigen::VectorXd* theta);
        void leave(Eigen::VectorXd* theta);
        [[nodiscard]] const OptimizationObjectiveFrame& frame() const;

    private:
        void restore() noexcept;

        GaussianProcessRegression* model_ = nullptr;
        OptimizationObjectiveFrame frame_{};
        Eigen::VectorXd* theta_ = nullptr;
        bool active_ = false;
    };
    Eigen::VectorXd performHyperparameterOptimization(
        const Observation& opt_observation);
    /**
     * @brief Per-pairtype motion scale rho0_k = sqrt(sum_f var(1/r_f)).
     * Each pair feature is centered across configurations before summing its
     * variance within InverseDistanceDescriptor::featurePairtypes groups.
     * Units are inverse Angstrom. These scales seed SExpAt and anchor the
     * MAP length-scale prior (MapObjectiveConfig::lengthscale_rho0).
     * @return true when every group has positive finite motion. Static groups
     * retain zero in ls_k, so callers can supply chemical scales per group.
     * Empty input leaves ls_k unchanged; invalid features clear it.
     */
    static bool computePairtypeDescriptorScale(
        const Coord& R, const AtomsConfiguration& conf_info,
        Eigen::VectorXd& ls_k);
    [[nodiscard]] bool canUseTrainingGeometryObjective() const noexcept;
    void optimizeLaplaceINLA(const Observation& observation);
    [[nodiscard]] double inlaMaxLogMagnSigma2(
        const EigenMatrix& x, const Eigen::VectorXd& y,
        const Eigen::VectorXd& theta_seed) const;
    void calculateInlaModeLogBounds(const Eigen::VectorXd& theta_seed,
                                    double min_lengthscale,
                                    double max_log_magn_sigma2,
                                    Eigen::VectorXd& lower,
                                    Eigen::VectorXd& upper) const;
    // Lower edge of the INLA length-scale box. Without the covalent floor
    // this is a thousandth of the descriptor diameter, which is shorter
    // than one band step and the mode sits on it. With the floor it is at
    // least the smallest 1/r_bond of the active pair types.
    [[nodiscard]] double inlaMinimumLengthScale(double range_x) const;
    bool computeInlaPosteriorMode(const EigenMatrix& x,
                                  const Eigen::VectorXd& x_ind,
                                  const Eigen::VectorXd& y,
                                  Eigen::VectorXd& theta_mode,
                                  const TrainingKernelGeometry* training_geom);
    double evaluateEnergyLocalOnly(const Eigen::VectorXd& w,
                                   const EigenMatrix& x,
                                   const Eigen::VectorXd& x_ind,
                                   const Eigen::VectorXd& y);
    bool monitorAndAdaptHyperparameters(const Eigen::VectorXd& new_parameters);
    /// Rebuilds that appended to the cached distributed factor. Declared
    /// last: a member added between the distributed factor signature and
    /// the likelihood scalars made AtomicDimerTest.InitialRotationsFit
    /// TheMeasuredCartesianResidual free a wild pointer (layout-sensitive
    /// corruption under investigation, see the ticket).
    std::size_t distributed_factor_appends_for_testing_ = 0;
    /// Lazily materialized inverse diagonal in factor order, invalidated by
    /// every full rebuild. The unit-calibration bound needs only diag(L).
    mutable Eigen::VectorXd training_inverse_diagonal_;
    std::size_t inverse_diagonal_appends_for_testing_ = 0;
    void extendTrainingInverseDiagonal(Eigen::Index old_order,
                                       Eigen::Index new_order);
    std::size_t band_influence_factor_reuses_for_testing_ = 0;
    mutable std::size_t inverse_diagonal_builds_for_testing_ = 0;
    [[nodiscard]] const Eigen::VectorXd& trainingInverseDiagonalInFactorLayout()
        const;
    [[nodiscard]] Eigen::VectorXd trainingCholeskyDiagonal() const;
    [[nodiscard]] virtual bool supportsRigidNullDeflation() const noexcept
    {
        return true;
    }
    [[nodiscard]] Eigen::Index activeFactorOrder(
        Eigen::Index full_rows) const noexcept
    {
        return rigid_deflation_.activeOrderFor(full_rows);
    }
    bool tryDeflateFactorSignalCovariance(
        const EigenMatrix& x_ordered, const Eigen::VectorXd& ind_ordered,
        const Eigen::VectorXd& noise_ordered, double extra_uniform_noise,
        EigenMatrix& signal_cov, const Eigen::VectorXd& constant_update,
        Eigen::VectorXd& factor_constant, bool factor_order = true);
    bool use_rigid_null_deflation_ = false;
    bool serial_factor_rigid_deflation_enabled_ = false;
    detail::RigidDeflationState rigid_deflation_;
    RigidDeflationDiagnostic rigid_deflation_diag_;

    [[nodiscard]] double effectiveFromFitted(double fitted) const noexcept;
    [[nodiscard]] LikelihoodNoiseVarianceUpdate
    synchronizeEffectiveLikelihoodNoise(double fitted_physical,
                                        const Observation* full_observation);
    double fitted_likelihood_sigma2_ = std::numeric_limits<double>::quiet_NaN();
    double external_likelihood_noise_floor_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();
    double last_effective_training_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();
};

} /* namespace gpr */

#include "GaussianProcessRegression.inl"

#endif /* GPR_ML_GAUSSIANPROCESSREGRESSION_H_ */
