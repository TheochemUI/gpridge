// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file Session.h
 * @brief ActiveLearningSession: shared GP + training data across
 *        GP-NEB and GP-Dimer phases.
 *
 * A long-lived owner of:
 *   - one growing ~gpr::Observation training_obs~ buffer
 *   - one ~gpr::GaussianProcessRegression~ instance
 *   - the ~gp_setup~ callback used to initialise the GP from a
 *     reactant frame
 *
 * Designed so the caller (typically a controller like
 * ~OCINEBController~) owns the session across NEB and Dimer phases.
 * Each phase reads/writes the same ~training_obs~ and the same ~gp~;
 * no copies, no parallel buffers, no duplicate oracle evaluations.
 *
 * Forward compatibility note: a future hierarchical per-image GP
 * (~theta_i ~ N(theta_global, tau^2)~) swaps the ~gp~ field for a
 * ~HierarchicalGP~ container without touching call sites in
 * ~gpNEB~ or ~AtomicDimer~. The Session is the single swap point.
 *
 * @see GPNEB, AtomicDimer
 */

#ifndef GPR_NEB_SESSION_H_
#define GPR_NEB_SESSION_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "EndpointSymmetry.h"
#include "ObservationArchive.h"
#include "OieOracleConsensus.h"
#include "gpr/auxiliary/Distance.h"
#include "gpr/auxiliary/InternalCoordinates.h"
#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/optimization/SecantCurvature.h"
#include "gpr/policy/TrainingPolicy.h"
#include "structures/Structures.h"

namespace gpr {
namespace neb {

/// Whether an acquisition still needs a ledger entry when admitted to a model.
enum class ObservationRetention { RecordAcquisition, AlreadyRecorded };

namespace detail {
inline void appendObservationRow(gpr::Observation& obs,
                                 const Eigen::VectorXd& positions,
                                 double energy, const Eigen::VectorXd& gradient)
{
    const Eigen::Index D = positions.size();
    const Eigen::Index n0 = obs.R.rows();
    if (gradient.size() != D ||
        (n0 > 0 &&
         (obs.R.cols() != D || obs.E.rows() != n0 || obs.E.cols() != 1 ||
          obs.G.rows() != n0 || obs.G.cols() != D))) {
        throw std::invalid_argument(
            "observation row requires a gradient aligned with positions");
    }
    if (n0 == 0) {
        obs.R.resize(1, D);
        obs.E.resize(1, 1);
        obs.G.resize(1, D);
    } else {
        obs.R.conservativeResize(n0 + 1, D);
        obs.E.conservativeResize(n0 + 1, 1);
        obs.G.conservativeResize(n0 + 1, D);
    }
    const Eigen::Index k = obs.R.rows() - 1;
    for (Eigen::Index j = 0; j < D; ++j)
        obs.R(k, j) = positions(j);
    obs.E(k, 0) = energy;
    for (Eigen::Index j = 0; j < D; ++j)
        obs.G(k, j) = gradient(j);
}

/// Insert a row at position ~k~, shifting the rows from ~k~ down by one.
inline void insertObservationRow(gpr::Observation& obs, Eigen::Index k,
                                 const Eigen::VectorXd& positions,
                                 double energy, const Eigen::VectorXd& gradient)
{
    appendObservationRow(obs, positions, energy, gradient);
    for (Eigen::Index r = obs.R.rows() - 1; r > k; --r) {
        obs.R.row(r).swap(obs.R.row(r - 1));
        obs.E.row(r).swap(obs.E.row(r - 1));
        obs.G.row(r).swap(obs.G.row(r - 1));
    }
}

/// True when two configurations coincide to ~1e-6 in the coordinate
/// norm -- far below any meaningful geometric step, far above the
/// floating-point noise of a restart re-evaluating a stored point.
/// Duplicate (energy, gradient) rows are pure redundancy for a
/// gradient-enhanced GP and make its covariance rank-deficient, so
/// the per-image training set drops them.
inline bool positionsCoincide(const Eigen::VectorXd& a,
                              const Eigen::VectorXd& b)
{
    if (a.size() != b.size()) return false;
    return (a - b).squaredNorm() <= 1e-12;
}

/// Index of the row in ~obs~ whose position coincides with ~pos~
/// (see ~positionsCoincide~), or -1.
inline int findPositionRow(const gpr::Observation& obs,
                           const Eigen::VectorXd& pos)
{
    for (Eigen::Index r = 0; r < obs.R.rows(); ++r) {
        const Eigen::VectorXd row = obs.R.row(r).transpose();
        if (positionsCoincide(pos, row)) return static_cast<int>(r);
    }
    return -1;
}

/// True when ~obs~ already holds a row whose position coincides with
/// ~pos~ (see ~positionsCoincide~).
inline bool hasPosition(const gpr::Observation& obs, const Eigen::VectorXd& pos)
{
    for (Eigen::Index r = 0; r < obs.R.rows(); ++r) {
        const Eigen::VectorXd row = obs.R.row(r).transpose();
        if (positionsCoincide(row, pos)) return true;
    }
    return false;
}

inline int findPositionIndex(const gpr::Observation& obs,
                             const Eigen::VectorXd& pos)
{
    for (Eigen::Index r = 0; r < obs.R.rows(); ++r) {
        const Eigen::VectorXd row = obs.R.row(r).transpose();
        if (positionsCoincide(row, pos)) return static_cast<int>(r);
    }
    return -1;
}
}  // namespace detail

/// Global parameters inherited by an image model in addition to theta.
/// Fixed covariance and likelihood terms use the training-output units;
/// the output transform determines their physical interpretation.
struct SharedParameterState {
    gpr::GaussianProcessRegression::LengthScaleFitState length_scales;
    double output_mean = 0.0;
    double output_scale = 1.0;
    double likelihood_variance = 0.0;
    double constant_variance = 0.0;
    bool output_mean_frozen = false;
    gpr::UncertaintyMode uncertainty_mode = gpr::UncertaintyMode::MAP;
    std::uint64_t hyperparameter_observation_revision = 0;
    std::uint64_t atomic_posterior_revision = 0;

    [[nodiscard]] bool operator==(const SharedParameterState&) const = default;
};

/// Shared GP + training data state for an active-learning saddle
/// search session. Caller-owned, passed by pointer to ~gpNEB~ and
/// ~AtomicDimer~ entry points.
///
/// Two GP tiers live here:
///
///   - ~gp~ + ~training_obs~ :: the *global* GP, owning every oracle
///     call from every phase (NEB explore, NEB CI, Dimer MMF). Used
///     for hyperparameter optimisation and for prediction when the
///     local GP at a given image lacks data.
///
///   - ~image_models[i]~ :: per-image *local* GP slot. Each image i
///     owns the subset of oracle calls evaluated while it was the
///     worst image (NEB picker) or while it was the CI image (OCINEB
///     burst). Local GPs inherit global theta; compatible EB and Laplace
///     models also share its hyperparameter distribution. The image GP
///     answers ~predictAtImage~ when the slot has at least
///     ~min_per_image_n_train~ direct oracle rows; otherwise the call
///     falls back to the global GP.
/// Stencils measured while certifying a force-stopped band. The map
/// lives in the search, not in the process: its key does not name the
/// potential.
struct ForceStopStencilCache;

struct ActiveLearningSession {
    struct IndexedObservation {
        int image_index = -1;
        Eigen::VectorXd positions;
        double energy = std::numeric_limits<double>::quiet_NaN();
        Eigen::VectorXd gradient;
        bool certificate_row = false;
    };

    struct SurrogateFingerprint {
        int owner = -1;
        std::uint64_t revision = 0;

        [[nodiscard]] static SurrogateFingerprint global(std::uint64_t revision)
        {
            return {-1, revision};
        }

        [[nodiscard]] static SurrogateFingerprint image(int image_idx,
                                                        std::uint64_t revision)
        {
            return {image_idx, revision};
        }

        [[nodiscard]] bool operator==(
            const SurrogateFingerprint& other) const noexcept
        {
            return owner == other.owner && revision == other.revision;
        }

        [[nodiscard]] bool operator!=(
            const SurrogateFingerprint& other) const noexcept
        {
            return !(*this == other);
        }
    };

    [[nodiscard]] static int selectMmfModelOwner(bool dimer_use_global_gp,
                                                 bool image_model_eligible,
                                                 int image_idx)
    {
        return !dimer_use_global_gp && image_model_eligible && image_idx >= 0
                   ? image_idx
                   : -1;
    }

    /// Growing training data. Appended by every oracle call from
    /// every phase (NEB explore, NEB CI, Dimer MMF).
    gpr::Observation training_obs;

    /// Configure true-gradient secants independently of GP row retention.
    /// Changing the method rebuilds the global stream and every per-image
    /// stream from the measurements already consumed. Rows retained before
    /// any secant existed have no image index, so they enter the global
    /// stream only.
    void setSecantHessianConfig(const optim::SecantHessianConfig& config)
    {
        // A BFGS seed carries only positive curvature and could replace the
        // negative mode required by the session's subsequent saddle search.
        if (config.seed_curvature &&
            config.method == optim::SecantHessianMethod::BFGS)
            throw std::invalid_argument(
                "saddle secant curvature seed does not support the BFGS "
                "method");
        std::vector<SecantReplaySample> replay;
        replay.swap(secant_replay_);
        secant_config_ = config;
        global_secant_ = optim::SecantHessian(config.method);
        image_secants_.clear();
        secant_force_samples_.clear();
        secant_counts_ = {};
        secant_pairs_checked_ = 0;
        if (!config.quadratic_prior_mean) gp.clearSecantQuadraticPrior();
        // Keep the log while the features are off so a later enable can
        // restore the per-image warm-start seeds.
        if (!config.enabled()) {
            secant_replay_.swap(replay);
            return;
        }
        if (!replay.empty()) {
            for (const SecantReplaySample& sample: replay)
                observeSecant(sample.image_idx, sample.position,
                              sample.gradient, sample.energy, sample.accounting,
                              sample.training_row);
            return;
        }
        for (Eigen::Index row = 0; row < training_obs.R.rows(); ++row) {
            if (row >= training_obs.E.rows() || training_obs.E.cols() < 1 ||
                row >= training_obs.G.rows() ||
                training_obs.G.cols() != training_obs.R.cols())
                throw std::logic_error(
                    "secant replay is missing a retained true force");
            observeSecant(-1, training_obs.R.row(row).transpose(),
                          training_obs.G.row(row).transpose(),
                          training_obs.E(row, 0),
                          optim::SecantAccounting::Count);
        }
    }

    /// Compare the fitted GP Hessian action with the latest true-force
    /// secant. A disagreement buys one forward force probe. `measure`
    /// evaluates that probe and retains it, and returns false when the oracle
    /// budget or the oracle itself did not deliver it; that probe is not
    /// counted.
    template <class Measure>
    bool purchaseSecantConsistencyProbe(Measure&& measure)
    {
        if (!secant_config_.consistency_check) return false;
        if (!global_secant_.available() ||
            global_secant_.pairs() <= secant_pairs_checked_)
            return false;
        const double length = global_secant_.lastDirection().norm();
        if (!(length > 0.0) || !std::isfinite(length))
            throw std::runtime_error(
                "secant consistency requested but the latest step is "
                "degenerate");
        const Eigen::VectorXd direction =
            global_secant_.lastDirection() / length;
        gpr::Coord at_reference(1, direction.size());
        at_reference.row(0) = global_secant_.referencePosition().transpose();
        Eigen::VectorXd posterior_action;
        // A frozen-environment switch marks the previous factor stale.
        if (kernel_requires_refit_) return false;
        if (!gp.isDecomposedSuccessfully() && !gp.hasActivePosterior())
            return false;
        if (!gp.calculateMeanHessianVectorDispatched(at_reference, direction,
                                                     posterior_action))
            return false;
        const optim::SecantConsistency consistency = global_secant_.consistency(
            posterior_action, secant_config_.consistency_relative_tolerance);
        if (!consistency.available)
            throw std::runtime_error(
                "secant consistency requested but comparison is invalid");
        secant_pairs_checked_ = global_secant_.pairs();
        if (consistency.trusted) return false;
        ++secant_counts_.consistency_rejections;
        if (secant_counts_.hvp_calls != 0) return false;
        if (!(secant_config_.finite_difference_step > 0.0) ||
            !std::isfinite(secant_config_.finite_difference_step))
            throw std::invalid_argument(
                "secant finite-difference step must be positive");
        const Eigen::VectorXd probe =
            global_secant_.referencePosition() +
            secant_config_.finite_difference_step * consistency.direction;
        if (!std::forward<Measure>(measure)(probe)) return false;
        ++secant_counts_.hvp_calls;
        return true;
    }

    [[nodiscard]] const optim::SecantHessian& globalSecantHessian()
        const noexcept
    {
        return global_secant_;
    }

    [[nodiscard]] const optim::SecantHessian* imageSecantHessian(
        int image_idx) const noexcept
    {
        if (image_idx < 0 ||
            image_idx >= static_cast<int>(image_secants_.size()))
            return nullptr;
        return &image_secants_[static_cast<std::size_t>(image_idx)];
    }

    /// True-force secant only. Training retention is unchanged.
    void noteTrueForceSecant(int image_idx, const Eigen::VectorXd& positions,
                             double energy, const Eigen::VectorXd& gradient)
    {
        observeSecant(image_idx, positions, gradient, energy,
                      optim::SecantAccounting::Count,
                      /*training_row=*/false);
    }

    /// Samples kept so reconfigure can rebuild per-image secant seeds.
    [[nodiscard]] std::size_t secantReplaySize() const noexcept
    {
        return secant_replay_.size();
    }

    /// Replay samples that record an admitted training row.
    [[nodiscard]] std::size_t secantReplayTrainingRows() const noexcept
    {
        std::size_t count = 0;
        for (const SecantReplaySample& sample: secant_replay_)
            if (sample.training_row) ++count;
        return count;
    }

    /// True when an admitted-row sample still holds ~position~.
    [[nodiscard]] bool secantReplayHoldsTrainingRow(
        const Eigen::VectorXd& position) const
    {
        for (const SecantReplaySample& sample: secant_replay_) {
            if (!sample.training_row) continue;
            if (detail::positionsCoincide(sample.position, position))
                return true;
        }
        return false;
    }

    [[nodiscard]] optim::SecantCurvatureCounts secantCounts() const
    {
        optim::SecantCurvatureCounts counts = secant_counts_;
        counts.quadratic_mean_uses += gp.secantQuadraticPriorUses();
        return counts;
    }

    /// A dimer that owns its surrogate passes its full counts. A dimer
    /// leasing this session's GP passes the ledger only; the shared GP's
    /// quadratic-mean uses are already on `gp`.
    void addSecantCounts(const optim::SecantCurvatureCounts& extra)
    {
        secant_counts_.pairs_accepted += extra.pairs_accepted;
        secant_counts_.pairs_rejected += extra.pairs_rejected;
        secant_counts_.hvp_calls += extra.hvp_calls;
        secant_counts_.consistency_rejections += extra.consistency_rejections;
        secant_counts_.quadratic_mean_uses += extra.quadratic_mean_uses;
    }

    /// Conditioning-only virtual observations (Riihimaki-Vehtari style
    /// conjugate constraints). Each row sits at an internal-trust clip
    /// point with targets equal to the prior mean there, so the fitted
    /// residual is exactly zero: the posterior is pinned toward the
    /// prior at geometries the trust certifier has declared
    /// unpredictable. Rows enter covariance conditioning and
    /// prediction only -- hyperparameter optimisation (SCG) and seed
    /// derivation see ~training_obs~ alone, so theta is calibrated
    /// against real oracle data. A row retires as soon as a real
    /// observation lands within its retire radius.
    gpr::Observation virtual_obs;
    /// Per-row coordinate-norm retire radii, aligned with ~virtual_obs~.
    std::vector<double> virtual_retire_radii;
    /// Extra heteroscedastic noise sigma^2 on virtual derivative rows,
    /// in physical units (eV^2, and (eV/A)^2 on forces). A standardized
    /// surrogate divides the pin by the squared output scale before it
    /// enters the training diagonal, the same conversion as the
    /// likelihood noise. A raw-target fit leaves the number as given.
    /// Soft pins: large against the learned data noise (~1e-3) so a
    /// pin biases the posterior toward the prior without forcing an
    /// interpolation constraint through it; hard pins bend the
    /// posterior violently between nearby data and the pin (measured:
    /// max_gp_F 27 -> 175 on 17_claisen when pinned at shared noise).
    double virtual_obs_noise_sigma2 = 0.04;

    /// CI already active when the current GP-NEB outer began. OCINEB uses
    /// this so force-only Helped after same-outer CI activation restores
    /// the pre-burst geometry instead of locking a high false TS.
    bool ci_active_at_outer_start = false;
    /// Consecutive outers that began with CI active. Force-only Helped
    /// restores unless this is >= 1 (CI already active at outer start) and
    /// the converged mode has negative curvature.
    int ci_stable_outer_count = 0;

    /// The climbing-image walk has stopped improving while its true force
    /// is still above the final tolerance: a curvature-cap limit cycle
    /// that the band stall ended, or a fixed point whose granted MMF
    /// burst the adaptive bar would otherwise refuse. The next OCINEB
    /// hook keeps the flag until the dimer lease is taken, or until the
    /// certified handoff declines it. A closed information gate does not
    /// clear it. A walk that is still descending does not set it, and
    /// the 0.1 eV/A handoff bar is unchanged for that walk.
    bool stagnation_handoff = false;

    /// Latest max per-image chain energy variance from the GP-NEB
    /// outer loop's acquisition probe. NaN until the first probe. The
    /// OCINEB hook compares it against the likelihood noise floor to
    /// decide whether the OIE can still supply admissible information.
    double last_max_chain_energy_variance =
        std::numeric_limits<double>::quiet_NaN();

    /// Per-image true-PES evidence at a live chain geometry. Certificates own
    /// their exact energy and gradient independently of the GP training
    /// transaction, so model rollback cannot erase convergence evidence.
    std::vector<IndexedObservation> current_chain_certificates;

    /// Global GP instance. Initialised lazily via ~initialise()~ from
    /// ~gp_setup~. Owns hyperparameter optimisation and the dense
    /// distributed Cholesky used for chain-wide variance probes.
    gpr::GaussianProcessRegression gp;

    /// Per-image local model slot. The slot owns both its observations and the
    /// factor materialization state, so every mutation invalidates through the
    /// same object that hands out model leases.
    struct ImageModel {
        void setGP(std::unique_ptr<gpr::GaussianProcessRegression> next_gp)
        {
            gp_ = std::move(next_gp);
            ++surrogate_revision_;
            invalidateMaterialization();
        }

        [[nodiscard]] gpr::GaussianProcessRegression* gp()
        {
            return gp_.get();
        }

        [[nodiscard]] const gpr::GaussianProcessRegression* gp() const
        {
            return gp_.get();
        }

        [[nodiscard]] const gpr::Observation& observations() const
        {
            return observations_;
        }

        void updateConfiguration(const gpr::AtomsConfiguration& configuration)
        {
            if (gp_) gp_->updateConfiguration(configuration);
            ++surrogate_revision_;
            ++geometry_prior_revision_;
            invalidateMaterialization();
        }

        void setInternalCoordinateChart(
            std::shared_ptr<const gpr::geometry::InternalCoordinateChart> chart,
            double length_scale)
        {
            if (!chart || !chart->valid() || !(length_scale > 0.0) ||
                !std::isfinite(length_scale)) {
                throw std::invalid_argument(
                    "image GP requires a valid internal-coordinate chart");
            }
            if (internal_coordinate_chart_ == chart &&
                internal_coordinate_length_scale_ == length_scale) {
                return;
            }
            internal_coordinate_chart_ = std::move(chart);
            internal_coordinate_length_scale_ = length_scale;
            ++geometry_prior_revision_;
            ++surrogate_revision_;
            invalidateMaterialization();
        }

        void clearInternalCoordinateChart()
        {
            if (!internal_coordinate_chart_) return;
            internal_coordinate_chart_.reset();
            internal_coordinate_length_scale_ =
                std::numeric_limits<double>::quiet_NaN();
            if (gp_) {
                gp_->getSexpAtCovarianceFunction().clearManifoldChart();
            }
            ++geometry_prior_revision_;
            ++surrogate_revision_;
            invalidateMaterialization();
        }

        [[nodiscard]] const std::shared_ptr<
            const gpr::geometry::InternalCoordinateChart>&
        internalCoordinateChart() const noexcept
        {
            return internal_coordinate_chart_;
        }

        [[nodiscard]] double internalCoordinateLengthScale() const noexcept
        {
            return internal_coordinate_length_scale_;
        }

        void setGeodesicReferencePath(gpr::Coord reference_path)
        {
            if (reference_path.rows() <= 0 || reference_path.cols() <= 0 ||
                !reference_path.allFinite()) {
                throw std::invalid_argument(
                    "image GP requires a finite geodesic reference path");
            }
            if (geodesic_reference_path_.rows() == reference_path.rows() &&
                geodesic_reference_path_.cols() == reference_path.cols() &&
                (geodesic_reference_path_.array() == reference_path.array())
                    .all()) {
                return;
            }
            geodesic_reference_path_ = std::move(reference_path);
            if (gp_) {
                gp_->getSexpAtCovarianceFunction().clearGeodesicHeatKernel();
            }
            ++geometry_prior_revision_;
            ++surrogate_revision_;
            invalidateMaterialization();
        }

        void clearGeodesicReferencePath()
        {
            if (!hasGeodesicReferencePath()) return;
            geodesic_reference_path_.resize(0, 0);
            if (gp_) {
                gp_->getSexpAtCovarianceFunction().clearGeodesicHeatKernel();
            }
            ++geometry_prior_revision_;
            ++surrogate_revision_;
            invalidateMaterialization();
        }

        [[nodiscard]] bool hasGeodesicReferencePath() const noexcept
        {
            return geodesic_reference_path_.size() > 0;
        }

        [[nodiscard]] const gpr::Coord& geodesicReferencePath() const noexcept
        {
            return geodesic_reference_path_;
        }

        /// Monotonic version of the local conditioning data. It advances
        /// only when the observations available to this image change, so
        /// callers can distinguish a genuinely refreshed local model from
        /// unrelated growth of the global training set.
        [[nodiscard]] std::uint64_t observationRevision() const noexcept
        {
            return observation_revision_;
        }

        /// Monotonic version of every input that defines this image's GP.
        /// Local observations, inherited global hyperparameters, and the
        /// live likelihood-noise floor all affect predictions consumed by
        /// MMF, even when the local row set itself is unchanged.
        [[nodiscard]] std::uint64_t surrogateRevision() const noexcept
        {
            return surrogate_revision_;
        }

        std::uint64_t synchronizeSurrogateRevision(
            const Eigen::VectorXd& theta_global,
            double likelihood_noise_floor_sigma2,
            const SharedParameterState& shared_state = {}) const
        {
            if (!surrogate_inputs_initialized_ ||
                surrogate_shared_state_ != shared_state ||
                !surrogateInputsMatch(
                    surrogate_theta_, surrogate_noise_floor_sigma2_,
                    theta_global, likelihood_noise_floor_sigma2)) {
                ++surrogate_revision_;
                surrogate_theta_ = theta_global;
                surrogate_noise_floor_sigma2_ = likelihood_noise_floor_sigma2;
                surrogate_shared_state_ = shared_state;
                surrogate_inputs_initialized_ = true;
            }
            return surrogate_revision_;
        }

        /// Rows of the global ~training_obs~ currently selected into
        /// ~observations~ -- the EMD k-nearest neighbourhood of this
        /// image's position. Ascending-sorted so a caller can compare
        /// it against a freshly computed selection to decide whether
        /// the neighbourhood membership turned over.
        [[nodiscard]] const std::vector<int>& selectedIndices() const
        {
            return selected_indices_;
        }

        /// Global ~training_obs~ rows this image was oracled at
        /// directly -- its own search / climb trajectory. Append-only;
        /// unlike ~selected_indices_~ it survives ~replaceNeighborhood~
        /// so the trajectory-aware neighbourhood union can always
        /// re-include it.
        [[nodiscard]] const std::vector<int>& directIndices() const
        {
            return direct_indices_;
        }

        [[nodiscard]] bool hasEnoughRows(int n_min) const
        {
            return observations_.E.rows() >= n_min;
        }

        [[nodiscard]] int directObservationCount() const
        {
            return direct_observation_count_;
        }

        /// Number of distinct direct-image rows retained after position
        /// deduplication. Repeated oracle calls at the same geometry do not
        /// make the local GP eligible because they do not add independent
        /// conditioning information.
        [[nodiscard]] bool hasEnoughDirectRows(int n_min) const
        {
            return direct_observation_count_ >= n_min;
        }

        void appendObservation(const Eigen::VectorXd& positions, double energy,
                               const Eigen::VectorXd& gradient,
                               int global_row_index)
        {
            if (positions.size() == 0 || gradient.size() != positions.size() ||
                !positions.allFinite() || !gradient.allFinite() ||
                !std::isfinite(energy) ||
                (observations_.R.rows() > 0 &&
                 observations_.R.cols() != positions.size()))
                return;
            // Drop a row that repeats a configuration already held: a
            // dimer burst restarting from a stored stop point
            // re-oracles the same geometry every phase, and a
            // duplicate row leaves the per-image covariance
            // rank-deficient -> non-finite Cholesky factor -> NaN
            // curvature handed back to the dimer.
            if (detail::hasPosition(observations_, positions)) return;
            // Row k of the local set is selected_indices_[k]; archived
            // rows ride behind the selected ones. A row bound to a global
            // index therefore joins the selected rows, ahead of the
            // archive, or every later refresh would write it over an
            // archived row.
            if (global_row_index >= 0) {
                detail::insertObservationRow(
                    observations_,
                    static_cast<Eigen::Index>(selected_indices_.size()),
                    positions, energy, gradient);
                selected_indices_.push_back(global_row_index);
                direct_indices_.push_back(global_row_index);
            } else {
                detail::appendObservationRow(observations_, positions, energy,
                                             gradient);
            }
            ++direct_observation_count_;
            recordObservationMutation();
        }

        /// A selected global row retains its identity when repeated oracle
        /// draws update its targets. Invalidate this image's posterior only
        /// when the selected observation changes.
        void refreshSelectedObservation(int global_row,
                                        const gpr::Observation& global)
        {
            const auto found = std::find(selected_indices_.begin(),
                                         selected_indices_.end(), global_row);
            if (found == selected_indices_.end()) return;
            const auto row = static_cast<Eigen::Index>(
                std::distance(selected_indices_.begin(), found));
            if (global_row < 0 || row < 0 || row >= observations_.R.rows() ||
                row >= observations_.E.rows() || observations_.E.cols() != 1 ||
                row >= observations_.G.rows() ||
                observations_.G.cols() != observations_.R.cols() ||
                global_row >= global.R.rows() ||
                global_row >= global.E.rows() || global.E.cols() != 1 ||
                global_row >= global.G.rows() ||
                global.G.cols() != global.R.cols() ||
                global.R.cols() != observations_.R.cols()) {
                throw std::logic_error(
                    "selected observation is outside the stored rows");
            }
            const bool unchanged =
                (observations_.R.row(row).array() ==
                 global.R.row(global_row).array())
                    .all() &&
                observations_.E(row, 0) == global.E(global_row, 0) &&
                (observations_.G.row(row).array() ==
                 global.G.row(global_row).array())
                    .all();
            if (unchanged) return;
            observations_.R.row(row) = global.R.row(global_row);
            observations_.E.row(row) = global.E.row(global_row);
            observations_.G.row(row) = global.G.row(global_row);
            recordObservationMutation();
        }

        /// A global training row was removed: drop references to it and
        /// shift every index above it down by one, in the same order the
        /// removals happened. Removing a selected row changes the local
        /// conditioning data; shifting unrelated global indices does not.
        void compactAfterRowRemoval(int removed_row)
        {
            const auto selected =
                std::find(selected_indices_.begin(), selected_indices_.end(),
                          removed_row);
            const bool selected_observation_removed =
                selected != selected_indices_.end();
            if (selected_observation_removed) {
                // Row k is selected_indices_[k]; archived rows ride behind.
                const auto position = static_cast<Eigen::Index>(
                    std::distance(selected_indices_.begin(), selected));
                if (position >= observations_.R.rows()) {
                    throw std::logic_error(
                        "image local set is shorter than its selected rows");
                }
                observations_.eraseRow(position);
            }
            auto compact = [removed_row](std::vector<int>& indices) {
                std::size_t w = 0;
                for (std::size_t r = 0; r < indices.size(); ++r) {
                    if (indices[r] == removed_row) continue;
                    indices[w++] =
                        indices[r] > removed_row ? indices[r] - 1 : indices[r];
                }
                indices.resize(w);
            };
            const std::size_t direct_before = direct_indices_.size();
            compact(selected_indices_);
            compact(direct_indices_);
            if (direct_indices_.size() < direct_before &&
                direct_observation_count_ > 0) {
                --direct_observation_count_;
            }
            if (selected_observation_removed) {
                recordObservationMutation();
            }
        }

        /// Rewrite global-row indices after a policy prune. ~old_to_new~
        /// maps a previous training row to its row in ~global~, or -1 when
        /// that row was dropped. Selected rows follow that order and take
        /// their targets from ~global~. Rows that ride behind the selected
        /// prefix are not global rows; a prune leaves them, and their
        /// stored energies and gradients, in place. A behind row whose
        /// energy or gradient is not stored is left out. An image that
        /// already has a posterior rebuilds its factor on that set.
        void remapGlobalRows(const std::vector<int>& old_to_new,
                             const gpr::Observation& global)
        {
            const std::vector<int> previous_selected = selected_indices_;
            const std::size_t direct_before = direct_indices_.size();
            // Written at each index vector. A lambda here is outlined as
            // its own dynamic symbol once this function grows.
            {
                std::vector<int> next;
                next.reserve(selected_indices_.size());
                for (const int old_index: selected_indices_) {
                    if (old_index < 0 || static_cast<std::size_t>(old_index) >=
                                             old_to_new.size())
                        continue;
                    const int mapped =
                        old_to_new[static_cast<std::size_t>(old_index)];
                    if (mapped >= 0) next.push_back(mapped);
                }
                selected_indices_.swap(next);
            }
            {
                std::vector<int> next;
                next.reserve(direct_indices_.size());
                for (const int old_index: direct_indices_) {
                    if (old_index < 0 || static_cast<std::size_t>(old_index) >=
                                             old_to_new.size())
                        continue;
                    const int mapped =
                        old_to_new[static_cast<std::size_t>(old_index)];
                    if (mapped >= 0) next.push_back(mapped);
                }
                direct_indices_.swap(next);
            }
            if (direct_indices_.size() < direct_before) {
                const int removed =
                    static_cast<int>(direct_before - direct_indices_.size());
                direct_observation_count_ =
                    std::max(0, direct_observation_count_ - removed);
            }
            if (selected_indices_ == previous_selected) return;
            // Row k is selected_indices_[k]. Archived rows ride behind
            // that prefix. They are not rows of ~global~, so the prune
            // keeps them and the energy and gradient stored on them.
            const Eigen::Index prefix =
                static_cast<Eigen::Index>(previous_selected.size());
            const Eigen::Index stored = observations_.R.rows();
            gpr::Observation behind;
            if (prefix < stored) {
                const Eigen::Index n_behind = stored - prefix;
                behind.R = observations_.R.bottomRows(n_behind);
                if (observations_.E.rows() == stored &&
                    observations_.E.cols() > 0) {
                    behind.E = observations_.E.bottomRows(n_behind);
                } else if (observations_.E.rows() == 1 &&
                           observations_.E.cols() == stored) {
                    behind.E = observations_.E.rightCols(n_behind);
                }
                if (observations_.G.rows() == stored)
                    behind.G = observations_.G.bottomRows(n_behind);
            }
            gpr::Observation local;
            for (const int row: selected_indices_) {
                if (row < 0 || row >= global.R.rows()) continue;
                const double energy =
                    (row < global.E.rows() && global.E.cols() > 0)
                        ? global.E(row, 0)
                        : 0.0;
                Eigen::VectorXd gradient(global.R.cols());
                if (row < global.G.rows() && global.G.cols() == global.R.cols())
                    gradient = global.G.row(row).transpose();
                else
                    gradient.setZero();
                detail::appendObservationRow(
                    local, global.R.row(row).transpose(), energy, gradient);
            }
            for (Eigen::Index r = 0; r < behind.R.rows(); ++r) {
                const bool energy_column =
                    behind.E.rows() == behind.R.rows() && behind.E.cols() > 0;
                const bool energy_row = !energy_column &&
                                        behind.E.rows() == 1 &&
                                        r < behind.E.cols();
                if (!energy_column && !energy_row) continue;
                if (r >= behind.G.rows() ||
                    behind.G.cols() != behind.R.cols()) {
                    continue;
                }
                const double energy =
                    energy_column ? behind.E(r, 0) : behind.E(0, r);
                const Eigen::VectorXd gradient = behind.G.row(r).transpose();
                detail::appendObservationRow(local, behind.R.row(r).transpose(),
                                             energy, gradient);
            }
            observations_ = std::move(local);
            recordObservationMutation();
            if (gp_ && observations_.R.rows() > 0 && gp_->hasBeenOptimized()) {
                const Eigen::VectorXd theta = gp_->packInlaHyperparameters();
                if (theta.size() > 0) gp_->setParameters(theta);
                gp_->updateModelWithFullData(observations_);
            }
        }

        /// Per-image adaptive pruning at this image's own band point.
        /// After the global-to-single handover each image GP conditions
        /// on its own selected rows, so the influence question is
        /// local: can this row move THIS image's posterior energy by
        /// one likelihood sigma. One removal per event, the same
        /// exactness argument as the session-level pruner. The removal
        /// is local only -- the global training row survives -- so
        /// selected/direct index maps drop the entry without shifting,
        /// and the handover eligibility counter is untouched: pruning
        /// an information-free row must not retract a model that
        /// already earned activation.
        int pruneAdaptiveAtPoint(const Eigen::VectorXd& band_point)
        {
            const Eigen::Index min_rows = 4;
            if (!gp_ || observations_.R.rows() <= min_rows) return 0;
            if (selected_indices_.size() !=
                static_cast<std::size_t>(observations_.R.rows())) {
                return 0;
            }
            gpr::Coord point(1, band_point.size());
            point.row(0) = band_point.transpose();
            Eigen::VectorXd influence;
            if (!gp_->observationBandInfluence(observations_, point,
                                               influence)) {
                return 0;
            }
            if (influence.size() != observations_.R.rows()) return 0;
            const double noise_sigma =
                std::sqrt(std::max(gp_->getLikGaussian().getSigma2(), 0.0));
            if (!(noise_sigma > 0.0) || !std::isfinite(noise_sigma)) return 0;
            Eigen::Index r_min = -1;
            double v_min = std::numeric_limits<double>::infinity();
            for (Eigen::Index r = 0; r < influence.size(); ++r) {
                if (influence(r) < v_min) {
                    v_min = influence(r);
                    r_min = r;
                }
            }
            if (r_min < 0 || !(v_min < noise_sigma)) return 0;
            const int global_row =
                selected_indices_[static_cast<std::size_t>(r_min)];
            observations_.eraseRow(r_min);
            selected_indices_.erase(selected_indices_.begin() + r_min);
            const auto direct_it = std::find(direct_indices_.begin(),
                                             direct_indices_.end(), global_row);
            if (direct_it != direct_indices_.end()) {
                direct_indices_.erase(direct_it);
            }
            recordObservationMutation();
            return 1;
        }

        void replaceNeighborhood(gpr::Observation observations,
                                 std::vector<int> selected_indices,
                                 std::vector<uint64_t> archived_keys = {})
        {
            observations_ = std::move(observations);
            selected_indices_ = std::move(selected_indices);
            archived_keys_ = std::move(archived_keys);
            recordObservationMutation();
        }

        /// Archive-pool row indices folded into the neighborhood
        /// beyond the active training rows (empty without an archive).
        [[nodiscard]] const std::vector<uint64_t>& archivedKeys() const noexcept
        {
            return archived_keys_;
        }

        [[nodiscard]] bool materializedFor(
            const Eigen::VectorXd& theta_global,
            double likelihood_noise_floor_sigma2,
            const SharedParameterState& shared_state = {}) const
        {
            if (materialized_revision_ != observation_revision_) return false;
            if (materialized_shared_state_ != shared_state) return false;
            if (materialized_geometry_prior_revision_ !=
                geometry_prior_revision_) {
                return false;
            }
            return surrogateInputsMatch(
                materialized_theta_, materialized_noise_floor_sigma2_,
                theta_global, likelihood_noise_floor_sigma2);
        }

        void recordMaterialized(const Eigen::VectorXd& theta_global,
                                double likelihood_noise_floor_sigma2,
                                const SharedParameterState& shared_state = {})
        {
            const double effective_noise_sigma2 =
                gp_ ? gp_->getSigma2() : likelihood_noise_floor_sigma2;
            (void)synchronizeSurrogateRevision(
                theta_global, effective_noise_sigma2, shared_state);
            materialized_revision_ = observation_revision_;
            materialized_geometry_prior_revision_ = geometry_prior_revision_;
            materialized_theta_ = theta_global;
            materialized_noise_floor_sigma2_ = likelihood_noise_floor_sigma2;
            materialized_shared_state_ = shared_state;
        }

    private:
        [[nodiscard]] static bool surrogateInputsMatch(
            const Eigen::VectorXd& lhs_theta, double lhs_noise_floor_sigma2,
            const Eigen::VectorXd& rhs_theta, double rhs_noise_floor_sigma2)
        {
            if (lhs_theta.size() != rhs_theta.size()) return false;
            // Log parameters can represent zero variance or infinite lengths.
            // Reuse requires identical values, including matching infinities.
            if (lhs_theta.size() > 0 &&
                !(lhs_theta.array() == rhs_theta.array()).all()) {
                return false;
            }
            const bool lhs_floor_enabled =
                std::isfinite(lhs_noise_floor_sigma2) &&
                lhs_noise_floor_sigma2 > 0.0;
            const bool rhs_floor_enabled =
                std::isfinite(rhs_noise_floor_sigma2) &&
                rhs_noise_floor_sigma2 > 0.0;
            if (lhs_floor_enabled != rhs_floor_enabled) return false;
            return !lhs_floor_enabled ||
                   lhs_noise_floor_sigma2 == rhs_noise_floor_sigma2;
        }

        void recordObservationMutation()
        {
            ++observation_revision_;
            ++surrogate_revision_;
            invalidateMaterialization();
        }

        void invalidateMaterialization()
        {
            materialized_revision_ = std::numeric_limits<std::uint64_t>::max();
            materialized_geometry_prior_revision_ =
                std::numeric_limits<std::uint64_t>::max();
            materialized_theta_.resize(0);
            materialized_noise_floor_sigma2_ =
                std::numeric_limits<double>::quiet_NaN();
        }

        gpr::Observation observations_;
        std::unique_ptr<gpr::GaussianProcessRegression> gp_;
        std::shared_ptr<const gpr::geometry::InternalCoordinateChart>
            internal_coordinate_chart_;
        double internal_coordinate_length_scale_ =
            std::numeric_limits<double>::quiet_NaN();
        gpr::Coord geodesic_reference_path_;
        std::vector<int> selected_indices_;
        std::vector<uint64_t> archived_keys_;
        std::vector<int> direct_indices_;
        int direct_observation_count_ = 0;
        std::uint64_t observation_revision_ = 0;
        mutable std::uint64_t surrogate_revision_ = 0;
        std::uint64_t geometry_prior_revision_ = 0;
        mutable bool surrogate_inputs_initialized_ = false;
        mutable Eigen::VectorXd surrogate_theta_;
        mutable SharedParameterState surrogate_shared_state_;
        mutable double surrogate_noise_floor_sigma2_ =
            std::numeric_limits<double>::quiet_NaN();
        std::uint64_t materialized_revision_ =
            std::numeric_limits<std::uint64_t>::max();
        std::uint64_t materialized_geometry_prior_revision_ =
            std::numeric_limits<std::uint64_t>::max();
        Eigen::VectorXd materialized_theta_;
        SharedParameterState materialized_shared_state_;
        double materialized_noise_floor_sigma2_ =
            std::numeric_limits<double>::quiet_NaN();
    };

    /// Per-image local GPs. One slot per path image; endpoints are
    /// present for index alignment but are only used when explicitly
    /// sampled.
    std::vector<ImageModel> image_models;

    [[nodiscard]] SharedParameterState sharedParameterState() const
    {
        if (!initialised) return {};
        return {gp.lengthScaleFitState(),
                gp.outputMean(),
                gp.outputScale(),
                gp.likelihoodNoiseVariance(),
                gp.getConstantCovarianceFunction().getConstSigma2(),
                gp.outputMeanFrozen(),
                gp.getUncertaintyMode(),
                integratesHyperparameters(gp) ? training_revision_ : 0,
                gp.atomicEnvironmentModelEnabled() ? gp.factorEpoch() : 0};
    }

    [[nodiscard]] static bool integratesHyperparameters(
        const gpr::GaussianProcessRegression& model)
    {
        const auto mode = model.getUncertaintyMode();
        return mode == gpr::UncertaintyMode::EB ||
               mode == gpr::UncertaintyMode::LAPLACE;
    }

    [[nodiscard]] bool sharesGlobalHyperparameters(
        const gpr::GaussianProcessRegression& model) const
    {
        return integratesHyperparameters(gp) &&
               integratesHyperparameters(model) &&
               !gp.getSexpAtCovarianceFunction().usesManifoldChart() &&
               !model.getSexpAtCovarianceFunction().usesManifoldChart();
    }

    [[nodiscard]] std::uint64_t imageModelSurrogateRevision(int image_idx) const
    {
        if (image_idx < 0 ||
            image_idx >= static_cast<int>(image_models.size())) {
            return 0;
        }
        const double effective_noise_sigma2 = effectiveModelNoiseVariance(
            image_models[image_idx].gp(), likelihoodNoiseFloorSigma2());
        return image_models[image_idx].synchronizeSurrogateRevision(
            gp.packInlaHyperparameters(), effective_noise_sigma2,
            sharedParameterState());
    }

    [[nodiscard]] std::uint64_t trainingRevision() const noexcept
    {
        return training_revision_;
    }

    [[nodiscard]] std::uint64_t globalModelSurrogateRevision() const
    {
        const Eigen::VectorXd theta = gp.packInlaHyperparameters();
        const auto shared_state = sharedParameterState();
        const double effective_noise_sigma2 =
            effectiveModelNoiseVariance(&gp, likelihoodNoiseFloorSigma2());
        if (!global_surrogate_inputs_initialized_ ||
            global_surrogate_training_revision_ != training_revision_ ||
            global_surrogate_shared_state_ != shared_state ||
            !surrogateInputsMatch(global_surrogate_theta_,
                                  global_surrogate_noise_sigma2_, theta,
                                  effective_noise_sigma2)) {
            ++global_surrogate_revision_;
            global_surrogate_training_revision_ = training_revision_;
            global_surrogate_theta_ = theta;
            global_surrogate_noise_sigma2_ = effective_noise_sigma2;
            global_surrogate_shared_state_ = shared_state;
            global_surrogate_inputs_initialized_ = true;
        }
        return global_surrogate_revision_;
    }

    [[nodiscard]] SurrogateFingerprint surrogateFingerprint(int owner) const
    {
        if (!gp.atomicEnvironmentModelEnabled() && owner >= 0 &&
            owner < static_cast<int>(image_models.size())) {
            return SurrogateFingerprint::image(
                owner, imageModelSurrogateRevision(owner));
        }
        return SurrogateFingerprint::global(globalModelSurrogateRevision());
    }

    [[nodiscard]] int mmfModelOwner(int image_idx,
                                    bool dimer_use_global_gp) const
    {
        const bool image_model_eligible =
            imageModelEligibleForPrediction(image_idx);
        if (image_model_eligible &&
            image_models[image_idx].internalCoordinateChart()) {
            return image_idx;
        }
        return selectMmfModelOwner(dimer_use_global_gp, image_model_eligible,
                                   image_idx);
    }

    [[nodiscard]] SurrogateFingerprint mmfSurrogateFingerprint(
        int image_idx, bool dimer_use_global_gp) const
    {
        return surrogateFingerprint(
            mmfModelOwner(image_idx, dimer_use_global_gp));
    }

    /// Fallback threshold: ~predictAtImage(i, ...)~ routes through the
    /// global ~gp~ until image i's geometric neighbourhood has this
    /// many distinct oracle observations. Once reached, the local GP
    /// takes over for image-resolved predictions.
    int min_per_image_n_train = 3;

    /// Neighbourhood size for the per-image local GP: image i's local
    /// training set is the ~per_image_knn~ observations of the global
    /// ~training_obs~ nearest (EMD) to image i's current position,
    /// recomputed every outer iteration. Keying the local set on
    /// geometry rather than on the picker index keeps the per-image
    /// surrogate tracking the moving chain: an image picks up its
    /// chain neighbours' oracle calls, and a converged image is no
    /// longer conditioned on the scattered positions it has left.
    int per_image_knn = 10;

    /// Variance of the hierarchical-Bayes prior on the per-image
    /// log-kernel-parameters: ~log(theta_i) ~ N(log(theta_global),
    /// per_image_prior_s2_log * I)~. Default 0.1 corresponds to
    /// roughly ~30% drift around the global MAP per parameter (in
    /// linear lengthscale / magnSigma2). Without this prior, per-image
    /// SCG on 3-10 rows is unregularised and drifts to noisy local
    /// optima; the resulting inflated per-image variance stalls the
    /// NEB acquisition picker in Phase 1. Tighter values pull
    /// per-image theta_i closer to the global anchor.
    double per_image_prior_s2_log = 0.1;

    /// Atoms configuration cached from ~gp_setup~. Required by
    /// ~setHyperparameters~ and the EMD distance metric.
    gpr::AtomsConfiguration atoms_config;

    /// Input parameters cached from ~gp_setup~. Per-image local GPs
    /// are clones of the global setup and do not re-enter the caller's
    /// setup callback.
    gpr::InputParameters input_parameters;

    /// Callback that builds the (parameters, atoms_config) pair the
    /// GP needs to ~initialize()~. Same shape as
    /// ~GPNEBConfig::gp_setup~. Populated by the caller (typically
    /// from a loaded ~.con~ frame).
    std::function<void(gpr::InputParameters&, gpr::AtomsConfiguration&)>
        gp_setup;

    /// Optional absolute saddle-energy limit supplied by the caller and shared
    /// with the OCINEB burst. Infinity disables it. Sampled path energies do
    /// not supply an upper bound on the continuous path maximum.
    double path_energy_ceiling = std::numeric_limits<double>::infinity();

    /// True once ~initialise()~ has populated ~gp~ + ~atoms_config~
    /// from ~gp_setup~. Idempotent across calls.
    bool initialised = false;

    /// Set a live RMS floor for the Gaussian likelihood noise. The
    /// session squares valid positive values into sigma^2 during
    /// ~refitGP~; null, non-finite, and non-positive values disable
    /// the floor.
    void setLikelihoodNoiseFloorRms(const double* noise_rms) noexcept
    {
        likelihood_noise_floor_rms_ = noise_rms;
    }

    /// SCG refit cadence: full hyperparameter refits run every this
    /// many training-set appends, for every model profile. Default 5
    /// is the Baker-measured value; ActiveGP makes the knob explicit.
    /// Zero means refit on every refresh.
    void setRefitTrainingRevisions(std::uint64_t revisions) noexcept
    {
        refit_training_revisions_ = revisions;
    }
    [[nodiscard]] std::uint64_t refitTrainingRevisions() const noexcept
    {
        return refit_training_revisions_;
    }

    /// Monotone surface epoch. Bumps when the factorized posterior
    /// changes (refit or materialize). Mix into a consumer cache key
    /// so a frozen GprMeanPotential cannot relax on a stale PES.
    [[nodiscard]] std::uint64_t surfaceEpoch() const noexcept
    {
        return gp.factorEpoch();
    }

#ifdef USE_READCON_DB
    /// Non-owning archive hook: every real training append is also
    /// persisted, so adaptive pruning never destroys sampled data and
    /// per-image models can re-select archived rows later.
    ///
    /// \p adopt_existing loads every finite row already in the archive
    /// into ~training_obs~ without appending it again. A restarted
    /// search uses the default: those rows are completed oracle
    /// evaluations, the model trains on all of them, and acquisition
    /// does not request the same geometries. Later acquisitions still
    /// append. Pass false when the rows belong to a different oracle
    /// surface (an adaptive surface transition); that session reads
    /// back only the rows it appends itself.
    void setObservationArchive(ObservationArchive* archive,
                               bool adopt_existing = true)
    {
        observation_archive_ = archive;
        archive_pool_.clear();
        if (!archive) {
            archive_first_row_ = 0;
            archive_pool_snapshot_ = 0;
            return;
        }
        if (!adopt_existing) {
            archive_first_row_ = archive->size();
            archive_pool_snapshot_ = archive_first_row_;
            return;
        }
        const auto rows = archive->fetchAll();
        const Eigen::Index preexisting = training_obs.R.rows();
        const bool saved_dedup = resolution_dedup_enabled_;
        resolution_dedup_enabled_ = false;
        for (const auto& row: rows) {
            if (row.positions.size() == 0 ||
                row.gradient.size() != row.positions.size() ||
                !row.positions.allFinite() || !row.gradient.allFinite() ||
                !std::isfinite(row.energy)) {
                continue;
            }
            const int existing =
                detail::findPositionRow(training_obs, row.positions);
            if (existing >= 0 && existing < preexisting) continue;
            appendObservation(row.positions, row.energy, row.gradient,
                              ObservationRetention::AlreadyRecorded);
        }
        resolution_dedup_enabled_ = saved_dedup;
        // The adopted rows are this session's corpus, including after a
        // later prune. Snapshot 0 forces the next re-selection to read
        // them back; new rows keep appending after them.
        archive_first_row_ = 0;
        archive_pool_snapshot_ = 0;
    }
    [[nodiscard]] ObservationArchive* observationArchive() const noexcept
    {
        return observation_archive_;
    }
#endif

    /// Reduce the rank-owned noise floor into the shared value the
    /// materialise paths read. This call is collective: every rank must
    /// reach it, so it belongs at a point in the outer loop that no
    /// rank-local branch can skip -- after an oracle batch, never inside a
    /// per-image or owned-image block.
    void refreshLikelihoodNoiseFloor()
    {
        likelihood_noise_floor_sigma2_ = detail::allreduceFinitePositiveMaximum(
            localLikelihoodNoiseFloorSigma2());
    }

    /// Idempotent: build ~gp~ + ~atoms_config~ from ~gp_setup~. After
    /// this the GP is ready for ~setHyperparameters~ + ~optimize~ but
    /// holds no training data yet.
    void initialise()
    {
        if (initialised) return;
        if (!gp_setup) return;
        gp_setup(input_parameters, atoms_config);
        gp.initialize(input_parameters, atoms_config);
        initialised = true;
    }

    /// Install a warm-start kernel after the search has applied its model
    /// profile and pair cutoff. initialise() leaves the GP on the profile
    /// default, so the saved kernel would not match yet. False when this
    /// search had no seed or the seed hook refused to install the kernel.
    bool applySeededModel()
    {
        if (!after_initialise_) return false;
        const bool installed =
            after_initialise_(gp, atoms_config, training_obs);
        after_initialise_ = nullptr;
        return installed;
    }

    using AfterInitialise =
        std::function<bool(GaussianProcessRegression&,
                           const AtomsConfiguration&, const Observation&)>;

    /// Runs from applySeededModel(), after the search profile and the pair
    /// cutoff are on the GP. A warm start installs saved hyperparameters here.
    void setAfterInitialise(AfterInitialise hook)
    {
        after_initialise_ = std::move(hook);
    }

    /// Rows loaded from a seed file. Not an oracle-call count.
    [[nodiscard]] int priorObservations() const noexcept
    {
        return prior_observations_;
    }

    void notePriorObservations(int count) noexcept
    {
        prior_observations_ = count;
    }

    /// Isotropic stand-in for a saved kernel. The signal variance is the
    /// saved training amplitude times the squared output scale, in the
    /// local band's physical energy units. The length scale is the
    /// geometric mean of the positive saved length scales. The local band
    /// has one length scale, so this is the kernel it can install.
    struct LocalKernelSeed {
        bool present = false;
        double signal_variance = 1.0;
        double length_scale = 1.0;
    };

    void noteLocalKernelSeed(double signal_variance,
                             double length_scale) noexcept
    {
        if (!(std::isfinite(signal_variance) && signal_variance > 0.0 &&
              std::isfinite(length_scale) && length_scale > 0.0))
            return;
        local_kernel_seed_.present = true;
        local_kernel_seed_.signal_variance = signal_variance;
        local_kernel_seed_.length_scale = length_scale;
    }

    [[nodiscard]] const LocalKernelSeed& localKernelSeed() const noexcept
    {
        return local_kernel_seed_;
    }

    /// applySeededModel() installed hyperparameters for the rows held now.
    /// Later appends still request a refit.
    void noteExternalHyperparameterFit() noexcept
    {
        gp_model_ready_ = training_obs.R.rows() > 0;
        fitted_training_revision_ = training_revision_;
        conditioned_training_revision_ = training_revision_;
        kernel_requires_refit_ = false;
    }

    /// Select one frozen environment over every image, retaining physical
    /// observations and invalidating models that depend on its pair features.
    bool updateFrozenEnvironment(const gpr::Coord& band)
    {
        if (!initialised) initialise();
        if (!initialised || (atoms_config.atoms_froz_active.type.size() == 0 &&
                             atoms_config.atoms_froz_inactive.type.size() == 0))
            return false;
        auto selected = atoms_config;
        aux::ProblemSetUp setup;
        const bool active_set_changed = setup.activateFrozenAtoms(
            band, input_parameters.actdist_fro.value, selected);
        // Selection also removes inactive clones of moving atoms. That
        // bookkeeping change does not alter GP features, but it must persist
        // so the clone cannot re-enter a later nearest-neighbour selection.
        atoms_config = std::move(selected);
        if (!active_set_changed) return false;
        parkActiveModelBeforeSwitch(-1);
        gp.updateConfiguration(atoms_config);
        for (auto& model: image_models)
            model.updateConfiguration(atoms_config);
        gp_model_ready_ = false;
        kernel_requires_refit_ = true;
        ++global_surrogate_revision_;
        markActiveModel(-1);
        return true;
    }

    /// Allocate per-image local GPs sized to the NEB chain. Each
    /// local GP gets the same kernel setup as the global ~gp~ (same
    /// ~gp_setup~ -> identical kernel functions / atoms config) but
    /// starts with an empty training set. Idempotent: redundant calls
    /// with the same ~n_images~ are no-ops; resizing to a different
    /// chain length blows away the previous per-image state.
    void initializePerImage(int n_images)
    {
        if (!initialised) initialise();
        if (!gp_setup) return;
        bool changed = false;
        if (static_cast<int>(image_models.size()) != n_images) {
            if (n_images < 0)
                throw std::invalid_argument(
                    "per-image session requires a non-negative image count");
            image_models.clear();
            image_models.resize(n_images);
            changed = true;
        }
        gpr::Observation seed_obs;
        for (auto& model: image_models) {
            // The compact atomic posterior is shared by every image. Slots
            // retain their measured rows without owning duplicate posteriors.
            if (gp.atomicEnvironmentModelEnabled()) {
                if (model.gp()) {
                    model.setGP({});
                    changed = true;
                }
                model.clearInternalCoordinateChart();
                model.clearGeodesicReferencePath();
                continue;
            }
            if (model.gp()) continue;
            auto local = std::make_unique<gpr::GaussianProcessRegression>();
            local->initialize(input_parameters, atoms_config);
            local->setHyperparameters(seed_obs, atoms_config, true, true, true);
            model.setGP(std::move(local));
            changed = true;
        }
        if (changed) markActiveModel(-1);
    }

    /// Retain band support and acquired corrections within a row budget.
    /// The reactant and the product reserve their nearest rows first, then
    /// the remaining slots stride evenly across the interior images. Recent
    /// acquisitions take only slots still under the ceiling. A ceiling of
    /// one row keeps the product image; zero leaves the set unbounded.
    /// Among the other rows the one whose removal changes the posterior
    /// mean least in the kernel norm is dropped first; the observation
    /// archive is intact.
    /// @brief Enforce an active-row ceiling via exact leave-one-out kernel
    /// norm downdates, falling back to certified greedy MAP-DPP and then
    /// band-distance pruning while keeping band anchors and recent rows.
    int boundActiveSetToBand(const gpr::Coord& band_positions,
                             Eigen::Index max_rows)
    {
        return boundActiveSetImpl(band_positions, max_rows,
                                  /*prefer_dpp=*/false, 0.0);
    }

    /// @brief Enforce an active-row ceiling directly with certified greedy
    /// MAP-DPP diversity selection on the fitted energy kernel Gram matrix,
    /// conditioned on the band anchors and recent window.
    int boundActiveSetToBandDpp(const gpr::Coord& band_positions,
                                Eigen::Index max_rows, double min_gain = 0.0)
    {
        return boundActiveSetImpl(band_positions, max_rows,
                                  /*prefer_dpp=*/true, min_gain);
    }

    int boundActiveSetImpl(const gpr::Coord& band_positions,
                           Eigen::Index max_rows, bool prefer_dpp,
                           double dpp_min_gain)
    {
        const Eigen::Index rows = training_obs.R.rows();
        if (!initialised || max_rows <= 0 ||
            (!prefer_dpp && rows <= max_rows) ||
            (prefer_dpp && rows <= max_rows && !(dpp_min_gain > 0.0)))
            return 0;
        const Eigen::Index dimensions = training_obs.R.cols();
        if (dimensions <= 0 || band_positions.cols() != dimensions ||
            band_positions.rows() == 0)
            return 0;

        gpr::FieldMatrixd distances;
        const auto& covariance = gp.getSexpAtCovarianceFunction();
        const auto& scales = covariance.getLengthScaleRef();
        if (scales.size() > 0 && scales.allFinite() &&
            scales.minCoeff() > 0.0) {
            covariance.correlationDistances(band_positions, training_obs.R,
                                            atoms_config, distances);
        } else {
            aux::Distance metric;
            metric.dist_emd(band_positions, training_obs.R, atoms_config,
                            distances);
        }
        if (distances.rows() != band_positions.rows() ||
            distances.cols() != rows)
            return 0;

        std::vector<char> protected_row(static_cast<std::size_t>(rows), 0);
        Eigen::Index protected_count = 0;
        const Eigen::Index n_images = distances.rows();
        const Eigen::Index image_slots = max_rows < 2
                                             ? static_cast<Eigen::Index>(1)
                                             : std::min(max_rows, n_images);
        for (Eigen::Index image = 0;
             image < n_images && protected_count < max_rows; ++image) {
            bool select = false;
            if (max_rows < 2) {
                select = image + 1 == n_images;
            } else if (image == 0 || image + 1 == n_images) {
                select = true;
            } else if (image_slots >= 3 && n_images >= 3) {
                const Eigen::Index divisor = image_slots - 1;
                for (Eigen::Index slot = 1; slot + 1 < image_slots; ++slot) {
                    if ((slot * (n_images - 1)) / divisor == image) {
                        select = true;
                        break;
                    }
                }
            }
            if (!select) continue;
            Eigen::Index nearest = 0;
            const double distance = distances.row(image).minCoeff(&nearest);
            if (!std::isfinite(distance) ||
                protected_row[static_cast<std::size_t>(nearest)])
                continue;
            protected_row[static_cast<std::size_t>(nearest)] = 1;
            ++protected_count;
        }
        if (max_rows >= 2 && protected_count < max_rows) {
            const Eigen::Index recent_cap =
                std::max<Eigen::Index>(1, max_rows / 2);
            const Eigen::Index recent =
                std::min(rows, std::min(n_images, recent_cap));
            Eigen::Index marked = 0;
            const Eigen::Index take =
                std::min(max_rows - protected_count, recent);
            const Eigen::Index window_begin = rows - recent;
            for (Eigen::Index row = rows - 1;
                 row >= window_begin && marked < take; --row) {
                if (protected_row[static_cast<std::size_t>(row)]) continue;
                protected_row[static_cast<std::size_t>(row)] = 1;
                ++protected_count;
                ++marked;
            }
        }

        const Eigen::Index removed = std::max<Eigen::Index>(0, rows - max_rows);
        std::vector<Eigen::Index> distance_column(
            static_cast<std::size_t>(rows));
        for (Eigen::Index row = 0; row < rows; ++row)
            distance_column[static_cast<std::size_t>(row)] = row;
        Eigen::Index dropped_total = 0;
        const auto erase_row = [&](Eigen::Index row) {
            training_obs.eraseRow(row);
            if (static_cast<std::size_t>(row) < training_multiplicity.size())
                training_multiplicity.erase(training_multiplicity.begin() +
                                            row);
            for (auto& model: image_models)
                model.compactAfterRowRemoval(static_cast<int>(row));
            protected_row.erase(protected_row.begin() + row);
            distance_column.erase(distance_column.begin() + row);
            ++dropped_total;
        };
        // The row whose removal changes the posterior mean least in the
        // kernel norm goes first. That norm bounds the change at every
        // geometry, so a measured row far from the band that still holds
        // the band out of the region it left is kept, and a row its
        // neighbours reproduce is dropped. One removal changes what every
        // remaining row is worth, so selectCeilingEvictions updates the
        // precision matrix and weights via the exact block Schur complement
        // between removals (without forming unused band-query cross-blocks).
        Eigen::Index pending = removed;
        if (!prefer_dpp && pending > 0 && gp_model_ready_ &&
            gp.hasBeenOptimized()) {
            std::vector<Eigen::Index> evicted;
            if (gp.selectCeilingEvictions(training_obs, pending, protected_row,
                                          evicted, /*collective=*/true) &&
                !evicted.empty()) {
                std::sort(evicted.begin(), evicted.end(), std::greater<>());
                for (const Eigen::Index row: evicted)
                    erase_row(row);
                pending = std::max<Eigen::Index>(
                    0, pending - static_cast<Eigen::Index>(evicted.size()));
            }
        }
        // Certified greedy MAP-DPP on the fitted energy kernel Gram matrix
        // handles direct diversity pruning (prefer_dpp) and rank-deficient
        // fallback when leave-one-out downdates stop early.
        if ((prefer_dpp || pending > 0) && gp_model_ready_ &&
            gp.hasBeenOptimized()) {
            const Eigen::Index current_rows = training_obs.R.rows();
            const std::vector<int> kept = gp.selectDppObservationRows(
                training_obs, static_cast<int>(max_rows), protected_row,
                prefer_dpp ? dpp_min_gain : 0.0);
            if (!kept.empty()) {
                std::vector<char> keep_mask(
                    static_cast<std::size_t>(current_rows), 0);
                for (const int idx: kept) {
                    if (idx >= 0 && idx < current_rows)
                        keep_mask[static_cast<std::size_t>(idx)] = 1;
                }
                std::vector<std::pair<double, Eigen::Index>> candidates;
                for (Eigen::Index row = 0; row < current_rows; ++row) {
                    if (keep_mask[static_cast<std::size_t>(row)] ||
                        protected_row[static_cast<std::size_t>(row)])
                        continue;
                    double distance =
                        distances
                            .col(distance_column[static_cast<std::size_t>(row)])
                            .minCoeff();
                    if (!std::isfinite(distance))
                        distance = std::numeric_limits<double>::infinity();
                    candidates.emplace_back(distance, row);
                }
                std::stable_sort(candidates.begin(), candidates.end(),
                                 [](const auto& left, const auto& right) {
                                     return left.first > right.first;
                                 });
                const std::size_t drop_limit =
                    prefer_dpp ? candidates.size()
                               : std::min(candidates.size(),
                                          static_cast<std::size_t>(pending));
                std::vector<Eigen::Index> removed_rows;
                removed_rows.reserve(drop_limit);
                for (std::size_t i = 0; i < drop_limit; ++i)
                    removed_rows.push_back(candidates[i].second);
                std::sort(removed_rows.begin(), removed_rows.end(),
                          std::greater<>());
                for (const Eigen::Index row: removed_rows)
                    erase_row(row);
                pending = std::max<Eigen::Index>(
                    0, training_obs.R.rows() - max_rows);
            }
        }
        if (pending > 0) {
            // Without a fitted model, or if the fitted downdate and DPP cannot
            // score every remaining row, drop the rows farthest from the band
            // in the prediction metric so the ceiling still holds.
            std::vector<std::pair<double, Eigen::Index>> candidates;
            const Eigen::Index current_rows = training_obs.R.rows();
            for (Eigen::Index row = 0; row < current_rows; ++row) {
                if (protected_row[static_cast<std::size_t>(row)]) continue;
                double distance =
                    distances
                        .col(distance_column[static_cast<std::size_t>(row)])
                        .minCoeff();
                if (!std::isfinite(distance))
                    distance = std::numeric_limits<double>::infinity();
                candidates.emplace_back(distance, row);
            }
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const auto& left, const auto& right) {
                                 return left.first > right.first;
                             });
            std::vector<Eigen::Index> removed_rows;
            for (std::size_t i = 0; i < candidates.size() &&
                                    static_cast<Eigen::Index>(i) < pending;
                 ++i)
                removed_rows.push_back(candidates[i].second);
            std::sort(removed_rows.begin(), removed_rows.end(),
                      std::greater<>());
            for (const Eigen::Index row: removed_rows)
                erase_row(row);
            pending -= static_cast<Eigen::Index>(removed_rows.size());
        }
        if (dropped_total == 0) return 0;
        discardPrunedSecantReplay();
        recordTrainingMutation();
        return static_cast<int>(dropped_total);
    }

    /// Spacing below which a new row carries no information the model can
    /// use, taken from the model's own state rather than set as a number.
    ///
    /// This is GaussianProcessRegression::informationResolutionFloor. The
    /// band and the dimer share that floor, so a training row and a dimer
    /// probe are admitted on the same physical length. An invalid output
    /// scale leaves the floor unset. It does not fall back to a unit scale.
    ///
    /// Returns a non-positive value when the session or the model cannot
    /// state one yet, in which case the caller admits the row.
    [[nodiscard]] double observationResolutionFloor() const
    {
        if (!initialised) return -1.0;
        return gp.informationResolutionFloor();
    }

    /// Nearest training row to `positions`, in the metric the floor is
    /// stated in.
    ///
    /// EMD, not a Cartesian norm. The floor above is the dimer's, and the
    /// dimer compares it against dist_emd; the archive's own neighbourhood
    /// selection uses dist_emd too. A Cartesian norm would be a different
    /// metric wearing the same threshold, and it would also call two
    /// configurations far apart when they differ only by relabelling
    /// equivalent atoms.
    [[nodiscard]] double nearestTrainingDistance(
        const Eigen::VectorXd& positions) const
    {
        if (training_obs.R.rows() == 0)
            return std::numeric_limits<double>::infinity();
        gpr::Coord query(1, positions.size());
        query.row(0) = positions.transpose();
        aux::Distance distance;
        gpr::FieldMatrixd d;
        distance.dist_emd(query, training_obs.R, atoms_config, d);
        if (d.size() == 0) return std::numeric_limits<double>::infinity();
        return d.minCoeff();
    }

    /// Append one observation row to ~training_obs~. Mirrors the
    /// internal ~appendObservation~ helper in ~GPNEB.cpp~; lives here
    /// so the controller can use it directly without leaking that
    /// helper. Every distinct oracle acquisition is a joint energy-and-force
    /// observation and is retained in full.
    void appendObservation(const Eigen::VectorXd& positions, double energy,
                           const Eigen::VectorXd& gradient,
                           ObservationRetention retention =
                               ObservationRetention::RecordAcquisition,
                           optim::SecantAccounting secant_accounting =
                               optim::SecantAccounting::Count)
    {
        if (positions.size() == 0 || gradient.size() != positions.size() ||
            !positions.allFinite() || !gradient.allFinite() ||
            !std::isfinite(energy) ||
            (training_obs.R.rows() > 0 &&
             training_obs.R.cols() != positions.size()))
            return;
#ifdef USE_READCON_DB
        // Every acquisition reaches the ledger, merged draws included.
        if (observation_archive_ &&
            retention == ObservationRetention::RecordAcquisition)
            (void)observation_archive_->append(positions, energy, gradient);
#else
        (void)retention;
#endif
        const int row =
            admitObservation(positions, energy, gradient, secant_accounting);
        if (row >= 0) appendSymmetryImage(row, positions, energy, gradient);
    }

    /// Exchange symmetry of the band's endpoints. While it is set, every
    /// admitted oracle row also enters at its symmetry image, which is an
    /// exact observation of the same potential (see ~EndpointSymmetry~).
    /// The image is not an acquisition: it never reaches the observation
    /// archive, and an archived row regenerates it on adoption. Rows already
    /// in the training set enter at their images when it is set, unless the
    /// image is already a row. An empty symmetry clears it.
    void setEndpointSymmetry(EndpointSymmetry symmetry)
    {
        endpoint_symmetry_ = std::move(symmetry);
        if (endpoint_symmetry_.empty()) return;
        const Eigen::Index measured = training_obs.R.rows();
        for (Eigen::Index r = 0; r < measured; ++r) {
            const Eigen::VectorXd x = training_obs.R.row(r).transpose();
            const int existing = detail::findPositionRow(
                training_obs, endpoint_symmetry_.mapPositions(x));
            if (existing >= 0 && existing != static_cast<int>(r)) continue;
            if (r >= training_obs.E.rows() || training_obs.E.cols() != 1 ||
                r >= training_obs.G.rows() ||
                training_obs.G.cols() != training_obs.R.cols()) {
                throw std::logic_error(
                    "endpoint symmetry is missing a retained gradient");
            }
            appendSymmetryImage(static_cast<int>(r), x, training_obs.E(r, 0),
                                training_obs.G.row(r).transpose());
        }
    }

    [[nodiscard]] const EndpointSymmetry& endpointSymmetry() const noexcept
    {
        return endpoint_symmetry_;
    }

    /// Symmetry-image rows admitted, and those refused because a training
    /// row already lay within the model's resolution of the image, or within
    /// the operation's own (~EndpointSymmetry::resolution~).
    [[nodiscard]] long symmetryRowsAdmitted() const noexcept
    {
        return symmetry_rows_admitted_;
    }
    [[nodiscard]] long symmetryRowsRejected() const noexcept
    {
        return symmetry_rows_rejected_;
    }

    /// Admit rows only when they are farther apart than the model can
    /// resolve. Off by default: it declines data, and what that costs in
    /// acquisitions wants measuring before it is anyone's default.
    void setResolutionDedup(bool on) noexcept
    {
        resolution_dedup_enabled_ = on;
    }

    /// True when ~appendObservation~ would refuse a row at @p positions
    /// under the resolution gate: a training row already lies closer than
    /// the model's own resolution floor, so a measurement there is
    /// informationless and the posterior at @p positions is the data.
    /// Certificates that demand "current oracle data" at an image must
    /// accept this state as observed, or they wait forever for a row the
    /// session will never store.
    [[nodiscard]] bool withinTrainingResolution(
        const Eigen::VectorXd& positions) const
    {
        if (!resolution_dedup_enabled_ || training_obs.R.rows() == 0) {
            return false;
        }
        const double floor_d = observationResolutionFloor();
        return floor_d > 0.0 && nearestTrainingDistance(positions) < floor_d;
    }

    [[nodiscard]] long resolutionDedupRejected() const noexcept
    {
        return resolution_dedup_rejected_;
    }

    bool resolution_dedup_enabled_ = false;
    long resolution_dedup_rejected_ = 0;
    EndpointSymmetry endpoint_symmetry_;
    long symmetry_rows_admitted_ = 0;
    long symmetry_rows_rejected_ = 0;

    /// The row holding @p positions after a merge or an append, or -1 when
    /// the resolution gate refused it.
    int admitObservation(const Eigen::VectorXd& positions, double energy,
                         const Eigen::VectorXd& gradient,
                         optim::SecantAccounting secant_accounting =
                             optim::SecantAccounting::Count)
    {
        if (positions.size() == 0 || gradient.size() != positions.size() ||
            !positions.allFinite() || !gradient.allFinite() ||
            !std::isfinite(energy) ||
            (training_obs.R.rows() > 0 &&
             training_obs.R.cols() != positions.size()))
            return -1;
        const int existing = detail::findPositionRow(training_obs, positions);
        if (existing >= 0) {
            // The geometry is already a training row. This draw updates
            // that row; it is another true-force note, not a second seed.
            observeSecant(-1, positions, gradient, energy, secant_accounting,
                          /*training_row=*/false);
            mergeRepeatedObservation(existing, energy, gradient);
            return existing;
        }
        // Admission at the model's own resolution. Without this the only
        // test is an exact position match, so a band that shifts by a
        // hair between outer iterations contributes a full new row every
        // time and the training set grows without bound -- which is what
        // makes the run cost grow, the kernel order being the row count
        // times (1 + 3 natoms).
        if (resolution_dedup_enabled_) {
            const double floor_d = observationResolutionFloor();
            if (floor_d > 0.0 && training_obs.R.rows() > 0 &&
                nearestTrainingDistance(positions) < floor_d) {
                // Declined rows never enter ~training_obs~, so they must
                // not be exempt from the replay cap.
                observeSecant(-1, positions, gradient, energy,
                              secant_accounting, /*training_row=*/false);
                ++resolution_dedup_rejected_;
                return -1;
            }
        }
        detail::appendObservationRow(training_obs, positions, energy, gradient);
        syncTrainingMultiplicity();
        retireVirtualObservationsNear(positions);
        recordTrainingMutation();
        observeSecant(-1, positions, gradient, energy, secant_accounting,
                      /*training_row=*/true);
        return static_cast<int>(training_obs.R.rows()) - 1;
    }

    /// Enter the symmetry image of the row at @p source_row. A repeated image
    /// merges like a repeated draw, which keeps it the image of the source
    /// row's count-weighted target. The image of a geometry the symmetry
    /// fixes lands on its source to rounding. A derived row inside the
    /// model's resolution of a training row adds nothing, including when
    /// measured-row dedup is off. The symmetry operation's own resolution
    /// applies as well.
    void appendSymmetryImage(int source_row, const Eigen::VectorXd& positions,
                             double energy, const Eigen::VectorXd& gradient)
    {
        if (endpoint_symmetry_.empty()) return;
        if (positions.size() == 0 || gradient.size() != positions.size() ||
            !positions.allFinite() || !gradient.allFinite() ||
            !std::isfinite(energy)) {
            ++symmetry_rows_rejected_;
            return;
        }
        const Eigen::VectorXd image =
            endpoint_symmetry_.mapPositions(positions);
        const Eigen::VectorXd image_gradient =
            endpoint_symmetry_.mapGradient(gradient);
        if (image.size() != positions.size() ||
            image_gradient.size() != gradient.size() || !image.allFinite() ||
            !image_gradient.allFinite()) {
            ++symmetry_rows_rejected_;
            return;
        }
        const int existing = detail::findPositionRow(training_obs, image);
        if (existing == source_row) {
            ++symmetry_rows_rejected_;
            return;
        }
        if (existing >= 0) {
            mergeRepeatedObservation(existing, energy, image_gradient);
            return;
        }
        const double floor_d = observationResolutionFloor();
        const double nearest = nearestTrainingDistance(image);
        if ((floor_d > 0.0 && nearest < floor_d) ||
            nearest <= endpoint_symmetry_.resolution()) {
            ++symmetry_rows_rejected_;
            return;
        }
        detail::appendObservationRow(training_obs, image, energy,
                                     image_gradient);
        syncTrainingMultiplicity();
        retireVirtualObservationsNear(image);
        recordTrainingMutation();
        ++symmetry_rows_admitted_;
    }

    /// Keep ~training_multiplicity~ aligned with ~training_obs~: new
    /// rows enter with multiplicity one, suffix truncation drops the
    /// tail. Interior removals are handled at their removal site.
    void syncTrainingMultiplicity()
    {
        training_multiplicity.resize(static_cast<size_t>(training_obs.R.rows()),
                                     1);
    }

    /// Rows of ~training_obs~ were replaced outside append and prune.
    /// The fitted factor no longer matches, so the next refit rebuilds it.
    void noteExternalTrainingEdit() noexcept
    {
        recordTrainingMutation();
    }

    void markCurrentTrainingRevisionRetainedByPolicy(
        const policy::TrainingPolicy* policy) noexcept
    {
        policy_retained_owner_ = policy;
        policy_retained_training_revision_ = training_revision_;
    }

    /// Apply ~policy.retain_training_rows~. An identity list does nothing.
    /// Any other list rebuilds the training set, the multiplicity, every
    /// image index map, and the factor at the current hyperparameters.
    /// The fitted revision is left alone: theta was not re-optimised.
    bool retainTrainingRowsForPolicy(const policy::TrainingPolicy& policy)
    {
        const int n = static_cast<int>(training_obs.R.rows());
        if (n == 0) {
            markCurrentTrainingRevisionRetainedByPolicy(&policy);
            return false;
        }
        std::vector<Eigen::VectorXd> rows;
        rows.reserve(static_cast<std::size_t>(n));
        for (Eigen::Index row = 0; row < training_obs.R.rows(); ++row)
            rows.emplace_back(training_obs.R.row(row).transpose());
        const std::vector<int> keep =
            policy::consensusRetainTrainingRows(policy, rows);
        const std::vector<int> accepted =
            policy::canonicalizeRetainedIndices(keep, n);
        if (policy::indexListIsIdentity(accepted, n)) {
            markCurrentTrainingRevisionRetainedByPolicy(&policy);
            return false;
        }

        std::vector<int> old_to_new(static_cast<std::size_t>(n), -1);
        gpr::Observation next;
        std::vector<int> next_multiplicity;
        next_multiplicity.reserve(accepted.size());
        for (std::size_t pos = 0; pos < accepted.size(); ++pos) {
            const int index = accepted[pos];
            old_to_new[static_cast<std::size_t>(index)] = static_cast<int>(pos);
            const Eigen::Index row = index;
            const double energy =
                (row < training_obs.E.rows() && training_obs.E.cols() > 0)
                    ? training_obs.E(row, 0)
                    : 0.0;
            Eigen::VectorXd gradient(training_obs.R.cols());
            if (row < training_obs.G.rows() &&
                training_obs.G.cols() == training_obs.R.cols())
                gradient = training_obs.G.row(row).transpose();
            else
                gradient.setZero();
            detail::appendObservationRow(
                next, training_obs.R.row(row).transpose(), energy, gradient);
            const int count =
                static_cast<std::size_t>(index) < training_multiplicity.size()
                    ? training_multiplicity[static_cast<std::size_t>(index)]
                    : 1;
            next_multiplicity.push_back(count);
        }
        if (policy::indexListIsIdentity(accepted, n)) {
            markCurrentTrainingRevisionRetainedByPolicy(&policy);
            return false;
        }

        training_obs = std::move(next);
        training_multiplicity = std::move(next_multiplicity);
        discardPrunedSecantReplay();
        for (auto& model: image_models)
            model.remapGlobalRows(old_to_new, training_obs);
        recordTrainingMutation();
        markCurrentTrainingRevisionRetainedByPolicy(&policy);
        acquired_evidence_nats_ = 0.0;
        if (training_obs.R.rows() == 0) {
            gp_model_ready_ = false;
            kernel_requires_refit_ = true;
            return true;
        }
        if (initialised && gp_model_ready_) {
            parkActiveModelBeforeSwitch(-1);
            gp.invalidateTrainingFactorCache();
            conditionGPOnTrainingData();
        }
        return true;
    }

    /// Repeated-observation count per training row (>= 1), aligned
    /// with ~training_obs~ rows.
    std::vector<int> training_multiplicity;

    /// Pin the posterior toward the prior at ~positions~ with a
    /// conditioning-only virtual observation (targets = prior mean and
    /// prior gradient there, residual zero under the model's own
    /// prior-mean subtraction). Skipped when a real or virtual row
    /// already sits within ~retire_radius~ (coordinate norm): a real
    /// row means the model has genuine information there; a virtual
    /// one means the pin already exists. Bounded at
    /// ~kMaxVirtualObservations~ rows, oldest replaced first. Returns
    /// true when a row was inserted; the caller re-conditions via
    /// ~refreshCovarianceCache~.
    bool addVirtualObservation(const Eigen::VectorXd& positions,
                               double retire_radius)
    {
        if (!(retire_radius > 0.0) || !std::isfinite(retire_radius))
            return false;
        if (positions.size() == 0 || !positions.allFinite()) return false;
        if ((training_obs.R.rows() > 0 &&
             training_obs.R.cols() != positions.size()) ||
            (virtual_obs.R.rows() > 0 &&
             virtual_obs.R.cols() != positions.size()))
            return false;
        for (Eigen::Index r = 0; r < training_obs.R.rows(); ++r) {
            if ((training_obs.R.row(r).transpose() - positions).norm() <
                retire_radius)
                return false;
        }
        for (Eigen::Index r = 0; r < virtual_obs.R.rows(); ++r) {
            if ((virtual_obs.R.row(r).transpose() - positions).norm() <
                retire_radius)
                return false;
        }
        double prior_energy = 0.0;
        Eigen::VectorXd prior_gradient;
        gp.evaluatePriorMeanTargets(positions, prior_energy, prior_gradient);
        if (prior_gradient.size() != positions.size() ||
            !prior_gradient.allFinite() || !std::isfinite(prior_energy))
            return false;
        if (virtual_obs.R.rows() >=
            static_cast<Eigen::Index>(kMaxVirtualObservations)) {
            virtual_obs.eraseRow(0);
            virtual_retire_radii.erase(virtual_retire_radii.begin());
        }
        detail::appendObservationRow(virtual_obs, positions, prior_energy,
                                     prior_gradient);
        virtual_retire_radii.push_back(retire_radius);
        syncVirtualNoiseTag();
        return true;
    }

    /// Drop every virtual row whose retire radius covers ~positions~.
    /// Called on each real append: a genuine measurement supersedes
    /// the prior pin in its neighbourhood.
    void retireVirtualObservationsNear(const Eigen::VectorXd& positions)
    {
        if (virtual_obs.R.rows() > 0 &&
            (positions.size() != virtual_obs.R.cols() ||
             !positions.allFinite()))
            return;
        bool changed = false;
        for (Eigen::Index r = virtual_obs.R.rows() - 1; r >= 0; --r) {
            const double d =
                (virtual_obs.R.row(r).transpose() - positions).norm();
            if (d < virtual_retire_radii[static_cast<std::size_t>(r)]) {
                virtual_obs.eraseRow(r);
                virtual_retire_radii.erase(virtual_retire_radii.begin() +
                                           static_cast<std::ptrdiff_t>(r));
                changed = true;
            }
        }
        if (changed) syncVirtualNoiseTag();
    }

    /// Push the current virtual-geometry set and its noise into the
    /// likelihood so every subsequent covariance assembly tags the
    /// matching rows. Real-only assemblies contain no matching
    /// geometry and stay bit-identical.
    void syncVirtualNoiseTag()
    {
        gp.getLikGaussian().setVirtualGeometryNoise(virtual_obs.R,
                                                    virtual_obs_noise_sigma2);
    }

    /// ~training_obs~ with the virtual rows appended, for covariance
    /// conditioning and prediction. Hyperparameter fitting keeps using
    /// ~training_obs~ directly.
    [[nodiscard]] gpr::Observation composedTrainingObs() const
    {
        gpr::Observation composed = training_obs;
        for (Eigen::Index r = 0; r < virtual_obs.R.rows(); ++r) {
            if (r >= virtual_obs.E.rows() || virtual_obs.E.cols() != 1 ||
                r >= virtual_obs.G.rows() ||
                virtual_obs.G.cols() != virtual_obs.R.cols()) {
                throw std::logic_error(
                    "virtual observation is missing a retained gradient");
            }
            detail::appendObservationRow(
                composed, virtual_obs.R.row(r).transpose(), virtual_obs.E(r, 0),
                virtual_obs.G.row(r).transpose());
        }
        return composed;
    }

    /// Dual-update overload: append to the global ~training_obs~ AND
    /// to image ~image_idx~'s local training set. The per-image set
    /// drives ~predictAtImage(image_idx, ...)~ once its direct row
    /// count crosses the ~min_per_image_n_train~ threshold; below
    /// threshold those calls fall through to the global ~gp~.
    /// Out-of-range ~image_idx~ (or per-image storage uninitialised)
    /// just degenerates to a global-only append, matching the
    /// single-argument overload.
    void appendObservation(int image_idx, const Eigen::VectorXd& positions,
                           double energy, const Eigen::VectorXd& gradient,
                           ObservationRetention retention =
                               ObservationRetention::RecordAcquisition,
                           optim::SecantAccounting secant_accounting =
                               optim::SecantAccounting::Count)
    {
        if (positions.size() == 0 || gradient.size() != positions.size() ||
            !positions.allFinite() || !gradient.allFinite() ||
            !std::isfinite(energy) ||
            (training_obs.R.rows() > 0 &&
             training_obs.R.cols() != positions.size()))
            return;
#ifdef USE_READCON_DB
        if (observation_archive_ &&
            retention == ObservationRetention::RecordAcquisition)
            (void)observation_archive_->append(positions, energy, gradient);
#else
        (void)retention;
#endif
        int global_row_index =
            detail::findPositionIndex(training_obs, positions);
        const bool appended = global_row_index < 0;
        // A merged draw keeps the admitting sample's image index. The new
        // image is a true-force note and stays under the non-training cap.
        if (appended) {
            global_row_index = static_cast<int>(training_obs.R.rows());
            detail::appendObservationRow(training_obs, positions, energy,
                                         gradient);
            syncTrainingMultiplicity();
            retireVirtualObservationsNear(positions);
            recordTrainingMutation();
            observeSecant(image_idx, positions, gradient, energy,
                          secant_accounting, /*training_row=*/true);
        } else {
            observeSecant(image_idx, positions, gradient, energy,
                          secant_accounting, /*training_row=*/false);
            mergeRepeatedObservation(global_row_index, energy, gradient);
        }
        appendSymmetryImage(global_row_index, positions, energy, gradient);
        (void)attachImageObservation(image_idx, global_row_index);
    }

    /// Bind an acquired canonical row to an image without treating its reuse
    /// as another draw from the oracle. Image targets use the canonical mean.
    [[nodiscard]] bool attachImageObservation(int image_idx,
                                              int global_row_index)
    {
        if (image_idx < 0 ||
            image_idx >= static_cast<int>(image_models.size()) ||
            global_row_index < 0 || global_row_index >= training_obs.R.rows())
            return false;
        image_models[image_idx].appendObservation(
            training_obs.R.row(global_row_index).transpose(),
            training_obs.E(global_row_index, 0),
            training_obs.G.row(global_row_index).transpose(), global_row_index);
        return true;
    }

    /// Append a force-quality observation at the live chain geometry and bind
    /// its certificate to that image and position. The row is durable because
    /// path certificates must survive restart and covariance refresh.
    void appendCurrentChainObservation(
        int image_idx, const Eigen::VectorXd& positions, double energy,
        const Eigen::VectorXd& gradient,
        ObservationRetention retention =
            ObservationRetention::RecordAcquisition,
        optim::SecantAccounting secant_accounting =
            optim::SecantAccounting::Count)
    {
        appendObservation(image_idx, positions, energy, gradient, retention,
                          secant_accounting);
        if (detail::hasPosition(training_obs, positions)) {
            recordCurrentChainCertificate(image_idx, positions, energy,
                                          gradient);
        }
    }

    void recordCurrentChainCertificate(int image_idx,
                                       const Eigen::VectorXd& positions)
    {
        if (image_idx < 0) return;
        const auto slot = static_cast<std::size_t>(image_idx);
        if (current_chain_certificates.size() <= slot) {
            current_chain_certificates.resize(slot + 1);
        }
        auto& certificate = current_chain_certificates[slot];
        if (certificate.image_index == image_idx &&
            detail::positionsCoincide(certificate.positions, positions)) {
            return;
        }
        certificate = IndexedObservation{};
        certificate.image_index = image_idx;
        certificate.positions = positions;
        certificate.certificate_row = true;
    }

    void recordCurrentChainCertificate(int image_idx,
                                       const Eigen::VectorXd& positions,
                                       double energy,
                                       const Eigen::VectorXd& gradient)
    {
        recordCurrentChainCertificate(image_idx, positions);
        if (image_idx < 0 || !std::isfinite(energy) ||
            gradient.size() != positions.size() || !gradient.allFinite()) {
            return;
        }
        auto& certificate =
            current_chain_certificates[static_cast<std::size_t>(image_idx)];
        certificate.energy = energy;
        certificate.gradient = gradient;
    }

    [[nodiscard]] bool currentChainCertificateMatchesGeometry(
        int image_idx, const Eigen::VectorXd& positions) const
    {
        if (image_idx < 0) return false;
        const auto slot = static_cast<std::size_t>(image_idx);
        if (slot >= current_chain_certificates.size()) return false;
        const auto& certificate = current_chain_certificates[slot];
        return certificate.image_index == image_idx &&
               detail::positionsCoincide(certificate.positions, positions);
    }

    [[nodiscard]] std::optional<IndexedObservation> currentChainObservation(
        int image_idx, const Eigen::VectorXd& positions) const
    {
        if (!currentChainCertificateMatchesGeometry(image_idx, positions)) {
            return std::nullopt;
        }
        const auto& certificate =
            current_chain_certificates[static_cast<std::size_t>(image_idx)];
        if (std::isfinite(certificate.energy) &&
            certificate.gradient.size() == positions.size() &&
            certificate.gradient.allFinite()) {
            return certificate;
        }
        const int row = detail::findPositionIndex(training_obs, positions);
        if (row < 0 || row >= training_obs.E.rows() ||
            row >= training_obs.G.rows() || training_obs.E.cols() <= 0 ||
            training_obs.G.cols() != positions.size() ||
            !std::isfinite(training_obs.E(row, 0)) ||
            !training_obs.G.row(row).allFinite()) {
            return std::nullopt;
        }
        return IndexedObservation{image_idx, positions, training_obs.E(row, 0),
                                  training_obs.G.row(row).transpose(), true};
    }

    [[nodiscard]] bool hasCurrentChainCertificate(
        int image_idx, const Eigen::VectorXd& positions) const
    {
        return currentChainObservation(image_idx, positions).has_value();
    }

    /// Rebuild image ~i~'s local training set as the trajectory-aware
    /// union of two index sets over the global ~training_obs~:
    ///
    ///   - ~emd_indices~ :: the EMD k-nearest observations to image
    ///     ~i~'s current position. Tracks the moving chain so an image
    ///     picks up its neighbours' oracle calls.
    ///   - ~model.directIndices()~ :: every row image ~i~ was oracled
    ///     at directly -- its own search / climb trajectory.
    ///
    /// The EMD set alone is a recent spatial cluster: for a climbing
    /// image it is the last few uphill steps, and a GP fit on that
    /// extrapolates the ascent without bound. Unioning the image's own
    /// oracle history keeps the trajectory that bounds the climb.
    /// Recomputed every outer iteration; a no-op when the union
    /// already matches the slot's selection, otherwise the row set
    /// changed and the cached per-image factor is invalidated so the
    /// next predict refits.
    /// \p image_position, when given, additionally re-selects archived
    /// rows: acquisitions the global pruner removed from
    /// ~training_obs~ but which sit EMD-nearer to this image than its
    /// farthest kept training row come back from the readcon-db
    /// corpus. The double-GP sets are disjoint views; the archive is
    /// what makes that divergence non-destructive.
    void setImageNeighborhood(int i, const std::vector<int>& emd_indices,
                              const Eigen::VectorXd* image_position = nullptr)
    {
        if (i < 0 || i >= static_cast<int>(image_models.size())) return;
        ImageModel& model = image_models[i];

        const int n_train = static_cast<int>(training_obs.R.rows());
        std::vector<int> indices;
        indices.reserve(emd_indices.size() + model.directIndices().size());
        for (int src: emd_indices) {
            if (src >= 0 && src < n_train) indices.push_back(src);
        }
        for (int src: model.directIndices()) {
            if (src >= 0 && src < n_train) indices.push_back(src);
        }
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()),
                      indices.end());

        // Position-dedup: distinct global rows can still sit at the
        // same configuration (a dimer burst re-oracling a stored stop
        // point). Keep one row per distinct geometry so the per-image
        // covariance stays full rank.
        const Eigen::Index D = training_obs.R.cols();
        std::vector<int> kept;
        kept.reserve(indices.size());
        for (int src: indices) {
            const Eigen::VectorXd pos = training_obs.R.row(src).transpose();
            bool dup = false;
            for (int k: kept) {
                const Eigen::VectorXd kpos = training_obs.R.row(k).transpose();
                if (detail::positionsCoincide(pos, kpos)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) kept.push_back(src);
        }

        const std::vector<uint64_t> archived =
            selectArchivedNeighbors(kept, image_position, D);

        if (model.selectedIndices() == kept &&
            model.archivedKeys() == archived) {
            return;
        }

        const Eigen::Index n_sel = static_cast<Eigen::Index>(kept.size());
        const Eigen::Index n_arch = static_cast<Eigen::Index>(archived.size());
        gpr::Observation neigh;
        if (n_sel + n_arch > 0 && D > 0) {
            neigh.R.resize(n_sel + n_arch, D);
            neigh.E.resize(n_sel + n_arch, 1);
            neigh.G.resize(n_sel + n_arch, D);
            for (Eigen::Index r = 0; r < n_sel; ++r) {
                const int src = kept[static_cast<size_t>(r)];
                neigh.R.row(r) = training_obs.R.row(src);
                neigh.E(r, 0) = training_obs.E(src, 0);
                neigh.G.row(r) = training_obs.G.row(src);
            }
#ifdef USE_READCON_DB
            for (Eigen::Index r = 0; r < n_arch; ++r) {
                const auto& row = archive_pool_[static_cast<size_t>(
                    archived[static_cast<size_t>(r)])];
                neigh.R.row(n_sel + r) = row.positions.transpose();
                neigh.E(n_sel + r, 0) = row.energy;
                neigh.G.row(n_sel + r) = row.gradient.transpose();
            }
#endif
        }
        model.replaceNeighborhood(std::move(neigh), std::move(kept), archived);
    }

    /// Archived-row candidates for one image: rows in the corpus that
    /// no longer coincide with any active training row and whose EMD
    /// to the image position is within the admission radius (the
    /// image's farthest kept training row; unbounded while no rows
    /// are kept). At most ~per_image_knn~ rows, nearest first.
    [[nodiscard]] std::vector<uint64_t> selectArchivedNeighbors(
        const std::vector<int>& kept, const Eigen::VectorXd* image_position,
        Eigen::Index D)
    {
        std::vector<uint64_t> archived;
#ifdef USE_READCON_DB
        if (!observation_archive_ || !image_position ||
            image_position->size() != D || D <= 0) {
            return archived;
        }
        refreshArchivePool();
        if (archive_pool_.empty()) return archived;

        aux::Distance distance;
        gpr::Coord query(1, D);
        for (Eigen::Index c = 0; c < D; ++c) {
            query(0, c) = (*image_position)(c);
        }

        double radius = std::numeric_limits<double>::infinity();
        if (!kept.empty()) {
            gpr::Coord kept_r(static_cast<Eigen::Index>(kept.size()), D);
            for (Eigen::Index r = 0; r < static_cast<Eigen::Index>(kept.size());
                 ++r) {
                kept_r.row(r) =
                    training_obs.R.row(kept[static_cast<size_t>(r)]);
            }
            gpr::FieldMatrixd kept_dist;
            distance.dist_emd(query, kept_r, atoms_config, kept_dist);
            radius = kept_dist.maxCoeff();
        }

        gpr::Coord pool_r(static_cast<Eigen::Index>(archive_pool_.size()), D);
        for (Eigen::Index r = 0;
             r < static_cast<Eigen::Index>(archive_pool_.size()); ++r) {
            if (archive_pool_[static_cast<size_t>(r)].positions.size() != D) {
                return archived;  // composition mismatch: archive unusable
            }
            pool_r.row(r) =
                archive_pool_[static_cast<size_t>(r)].positions.transpose();
        }
        gpr::FieldMatrixd pool_dist;
        distance.dist_emd(query, pool_r, atoms_config, pool_dist);

        std::vector<uint64_t> order(archive_pool_.size());
        for (size_t k = 0; k < order.size(); ++k)
            order[k] = k;
        std::sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
            return pool_dist(static_cast<Eigen::Index>(a)) <
                   pool_dist(static_cast<Eigen::Index>(b));
        });

        const int n_train = static_cast<int>(training_obs.R.rows());
        for (const uint64_t k: order) {
            if (static_cast<int>(archived.size()) >= per_image_knn) break;
            const double d = pool_dist(static_cast<Eigen::Index>(k));
            if (!std::isfinite(d) || d > radius) break;
            const Eigen::VectorXd& pos =
                archive_pool_[static_cast<size_t>(k)].positions;
            bool active = false;
            for (int src = 0; src < n_train; ++src) {
                const Eigen::VectorXd row = training_obs.R.row(src).transpose();
                if (detail::positionsCoincide(pos, row)) {
                    active = true;
                    break;
                }
            }
            if (active) continue;
            bool dup = false;
            for (const uint64_t chosen: archived) {
                if (detail::positionsCoincide(
                        pos,
                        archive_pool_[static_cast<size_t>(chosen)].positions)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) archived.push_back(k);
        }
        std::sort(archived.begin(), archived.end());
#else
        (void)kept;
        (void)image_position;
        (void)D;
#endif
        return archived;
    }

#ifdef USE_READCON_DB
    /// Snapshot the corpus into ~archive_pool_~ when its committed
    /// count moved. fetchAll drains the upstream writer first, so the
    /// snapshot is complete at the call.
    void refreshArchivePool()
    {
        if (!observation_archive_) return;
        const uint64_t size = observation_archive_->size();
        if (size == archive_pool_snapshot_) return;
        archive_pool_ = observation_archive_->fetchFrom(archive_first_row_);
        archive_pool_snapshot_ = size;
    }
#endif

    /// Anchor image ~i~'s local GP to a nonredundant molecular tangent chart.
    /// The intrinsic scalar length is inherited by matching the fitted global
    /// GP's tangent force variance. An unavailable global metric clears a
    /// stale chart and leaves prediction on the ordinary global fallback.
    bool setImageInternalCoordinateChart(
        int i,
        std::shared_ptr<const gpr::geometry::InternalCoordinateChart> chart)
    {
        if (i < 0 || i >= static_cast<int>(image_models.size()) || !chart) {
            return false;
        }
        const std::optional<double> length_scale =
            gp.inferInternalCoordinateLengthScale(*chart);
        if (!length_scale) {
            image_models[i].clearInternalCoordinateChart();
            return false;
        }
        image_models[i].setInternalCoordinateChart(std::move(chart),
                                                   *length_scale);
        return true;
    }

    /// Anchor the GLOBAL Sexpat energy-force tensor on a nonredundant
    /// molecular tangent chart. The isotropic intrinsic length is matched
    /// to the current global force variance. A missing metric or an invalid
    /// chart leaves Cartesian Sexpat in place; a heat prior composes with it.
    bool setGlobalInternalCoordinateChart(
        std::shared_ptr<const gpr::geometry::InternalCoordinateChart> chart)
    {
        if (!chart || !chart->valid()) {
            clearGlobalInternalCoordinateChart();
            return false;
        }
        if (global_internal_coordinate_chart_ == chart &&
            gp.getSexpAtCovarianceFunction().manifoldChart() == chart) {
            return true;
        }
        const std::optional<double> length_scale =
            gp.inferInternalCoordinateLengthScale(*chart);
        if (!length_scale) {
            clearGlobalInternalCoordinateChart();
            return false;
        }
        kernel_requires_refit_ = true;
        global_internal_coordinate_chart_ = std::move(chart);
        global_internal_coordinate_length_scale_ = *length_scale;
        parkActiveModelBeforeSwitch(-1);
        gp.setInternalCoordinateChart(global_internal_coordinate_chart_,
                                      global_internal_coordinate_length_scale_);
        if (training_obs.R.rows() > 0) {
            if (virtual_obs.R.rows() > 0) {
                materializeWithNoiseFloor(gp, composedTrainingObs(),
                                          likelihoodNoiseFloorSigma2());
            } else {
                materializeWithNoiseFloor(gp, training_obs,
                                          likelihoodNoiseFloorSigma2());
            }
            conditioned_training_revision_ = training_revision_;
        }
        ++global_surrogate_revision_;
        markActiveModel(-1);
        return true;
    }

    void clearGlobalInternalCoordinateChart()
    {
        const bool had_chart =
            static_cast<bool>(global_internal_coordinate_chart_);
        bool gp_uses_chart = false;
        if (initialised) {
            gp_uses_chart =
                gp.getSexpAtCovarianceFunction().usesManifoldChart();
            if (gp_uses_chart) {
                gp.getSexpAtCovarianceFunction().clearManifoldChart();
            }
        }
        global_internal_coordinate_chart_.reset();
        global_internal_coordinate_length_scale_ =
            std::numeric_limits<double>::quiet_NaN();
        if (had_chart || gp_uses_chart) {
            kernel_requires_refit_ = true;
            if (initialised && training_obs.R.rows() > 0) {
                if (virtual_obs.R.rows() > 0) {
                    materializeWithNoiseFloor(gp, composedTrainingObs(),
                                              likelihoodNoiseFloorSigma2());
                } else {
                    materializeWithNoiseFloor(gp, training_obs,
                                              likelihoodNoiseFloorSigma2());
                }
            }
            ++global_surrogate_revision_;
        }
    }

    [[nodiscard]] const std::shared_ptr<
        const gpr::geometry::InternalCoordinateChart>&
    globalInternalCoordinateChart() const noexcept
    {
        return global_internal_coordinate_chart_;
    }

    [[nodiscard]] double globalInternalCoordinateLengthScale() const noexcept
    {
        return global_internal_coordinate_length_scale_;
    }

    /// Supply the GLOBAL GP with a band reference path for the soft
    /// geodesic heat prior, without touching per-image local models.
    /// The additive amplitude is evidence-fitted at each ~refitGP~ (a
    /// zero optimum retains the base covariance; see
    /// docs/orgmode/explanation/theory/soft_geodesic_heat_kernel.org and
    /// scripts/derive_soft_geodesic_energy_force_gp.py).
    bool setBandGeodesicReferencePath(const gpr::Coord& reference_path)
    {
        if (gp.atomicEnvironmentModelEnabled()) return false;
        if (reference_path.rows() <= 0 || reference_path.cols() <= 0 ||
            !reference_path.allFinite()) {
            return false;
        }
        if (atoms_config.positions.cols() > 0 &&
            reference_path.cols() != atoms_config.positions.cols()) {
            return false;
        }
        setGlobalGeodesicReferencePath(reference_path);
        return true;
    }

    /// Supply image ~i~'s local GP with the live whole-band geometry used to
    /// construct its soft geodesic heat covariance. The path amplitude is
    /// fitted from this image's joint energy-gradient observations at refit.
    bool setImageGeodesicReferencePath(int i, const gpr::Coord& reference_path)
    {
        if (gp.atomicEnvironmentModelEnabled()) return false;
        if (i < 0 || i >= static_cast<int>(image_models.size()) ||
            reference_path.rows() <= 0 || reference_path.cols() <= 0 ||
            !reference_path.allFinite()) {
            return false;
        }
        if (atoms_config.positions.cols() > 0 &&
            reference_path.cols() != atoms_config.positions.cols()) {
            return false;
        }
        setGlobalGeodesicReferencePath(reference_path);
        image_models[i].setGeodesicReferencePath(reference_path);
        return true;
    }

    /// Refit image ~i~'s local GP on its current training data, with
    /// theta inherited from the global ~gp~. Compatible EB and Laplace
    /// models share its parameter measure and condition on local rows.
    /// Distinct conditioning sets can give different boundary predictions.
    /// Returns false when no valid local posterior can be materialized.
    bool refitImageGP(int i)
    {
        if (gp.atomicEnvironmentModelEnabled()) return false;
        if (i < 0 || i >= static_cast<int>(image_models.size())) return false;
        ImageModel& model = image_models[i];
        gpr::GaussianProcessRegression* local_gp = model.gp();
        if (!local_gp) return false;
        const gpr::Observation& local_obs = model.observations();
        if (local_obs.R.rows() == 0) return false;
        gpr::GaussianProcessRegression::HyperparameterPosterior
            shared_posterior;
        if (sharesGlobalHyperparameters(*local_gp)) {
            ensureSingletonForGlobal();
            shared_posterior = gp.retainHyperparameterPosterior();
            if (shared_posterior.empty()) return false;
        }
        // No per-image SCG. The local set is a geometric
        // neighbourhood of an image that may have been oracled many
        // times at nearly the same geometry, so it carries
        // near-duplicate rows. A per-image hyperparameter search on
        // that ill-conditioned covariance drives theta_i to extremes
        // and the per-image variance blows up -- the chain barrier
        // then runs away. The local GP instead inherits the global
        // MAP theta and only conditions on its local rows. Integrated
        // uncertainty uses the global weights without counting this
        // subset's likelihood a second time.
        const Eigen::VectorXd theta_global = gp.packInlaHyperparameters();
        const auto shared_state = sharedParameterState();
        const double noise_floor_sigma2 = likelihoodNoiseFloorSigma2();
        parkActiveModelBeforeSwitch(i);
        local_gp->restoreLengthScaleFitState(shared_state.length_scales);
        local_gp->setHyperparameters(local_obs, atoms_config, true, true, true);
        local_gp->synchronizeOutputTransformFrom(gp);
        auto& local_covariance = local_gp->getSexpAtCovarianceFunction();
        const auto& global_covariance = gp.getSexpAtCovarianceFunction();
        local_covariance.getAtomisticLengthScaleRef() =
            global_covariance.getAtomisticLengthScaleRef();
        local_covariance.setMagnSigma2(global_covariance.getMagnSigma2());
        local_gp->getConstantCovarianceFunction().setConstSigma2(
            gp.getConstantCovarianceFunction().getConstSigma2());
        if (model.internalCoordinateChart()) {
            local_gp->setInternalCoordinateChart(
                model.internalCoordinateChart(),
                model.internalCoordinateLengthScale());
        }
        // Pack this model's parameter domain: the global pair metric can
        // have several lengths while a local chart has exactly one.
        Eigen::VectorXd local_parameters = local_covariance.combineParameters();
        const double global_fitted_physical =
            gp.fittedLikelihoodNoiseVariance();
        if (theta_global.size() >
            global_covariance.getLengthScaleRef().size() + 1) {
            const Eigen::Index count = local_parameters.size();
            local_parameters.conservativeResize(count + 1);
            const double scale = gp.outputScale();
            const double scale_sq =
                (std::isfinite(scale) && scale > 0.0) ? (scale * scale) : 1.0;
            const double fitted_training =
                (std::isfinite(global_fitted_physical) &&
                 global_fitted_physical > 0.0)
                    ? (global_fitted_physical / scale_sq)
                    : gp.likelihoodNoiseVariance();
            local_parameters(count) = std::log(fitted_training);
        }
        local_gp->setParameters(local_parameters);
        // Fixed likelihood noise belongs to the shared model even when its
        // variance is absent from the optimized parameter vector. Keep the
        // inherited fitted likelihood separate from the external floor.
        if (std::isfinite(global_fitted_physical) &&
            global_fitted_physical > 0.0) {
            (void)local_gp->setLikelihoodNoiseVariance(global_fitted_physical);
        } else {
            (void)local_gp->setLikelihoodNoiseVariance(
                gp.outputScale() * gp.outputScale() *
                gp.likelihoodNoiseVariance());
        }
        if (model.hasGeodesicReferencePath()) {
            (void)local_gp->setExternalLikelihoodNoiseVarianceFloor(
                noise_floor_sigma2, local_obs);
            (void)local_gp->fitGeodesicHeatPrior(model.geodesicReferencePath(),
                                                 local_obs);
        } else {
            materializeWithNoiseFloor(*local_gp, local_obs, noise_floor_sigma2);
        }
        local_gp->claimActiveTrainingCholeskyFactor();
        if (!local_gp->activateMaterializedPosterior()) return false;
        if (!shared_posterior.empty() &&
            !local_gp->conditionOnHyperparameterPosterior(shared_posterior))
            return false;
        model.recordMaterialized(theta_global, noise_floor_sigma2,
                                 shared_state);
        markActiveModel(i);
        return true;
    }

    /// Ensure the global ~gp~ owns the singleton. Cheap when already active
    /// with a usable posterior; refactorises the global K when the recorded
    /// owner has lost the process-wide factor or when switching from a
    /// per-image owner. Call before any ~gp.calculate*~ or any ~gp~ predict
    /// that needs the cached factor.
    void ensureSingletonForGlobal()
    {
        if (training_obs.R.rows() == 0) return;
        // Factor ownership does not identify the observations it conditions.
        // Appended or corrected canonical rows change the shared posterior
        // even while theta and the process-wide factor owner remain fixed.
        if (gp_model_ready_ &&
            conditioned_training_revision_ != training_revision_) {
            conditionGPOnTrainingData();
            return;
        }
        const double noise_floor_sigma2 = likelihoodNoiseFloorSigma2();
        const gpr::Observation* conditioned = &training_obs;
        gpr::Observation composed_storage;
        if (virtual_obs.R.rows() > 0) {
            composed_storage = composedTrainingObs();
            conditioned = &composed_storage;
        }
        if (activeModelIs(-1)) {
            (void)gp.setExternalLikelihoodNoiseVarianceFloor(noise_floor_sigma2,
                                                             *conditioned);
            if (!gp.activateMaterializedPosterior()) {
                materializeWithNoiseFloor(gp, *conditioned, noise_floor_sigma2);
            }
            markActiveModel(-1);
            return;
        }
        parkActiveModelBeforeSwitch(-1);
        const auto floor_update = gp.setExternalLikelihoodNoiseVarianceFloor(
            noise_floor_sigma2, *conditioned);
        if (floor_update != gpr::GaussianProcessRegression::
                                LikelihoodNoiseVarianceUpdate::Rebuilt &&
            gp.activateMaterializedPosterior()) {
            markActiveModel(-1);
            return;
        }
        materializeWithNoiseFloor(gp, *conditioned, noise_floor_sigma2);
        markActiveModel(-1);
    }

    /// Ensure image ~i~'s local GP owns the singleton, refitting on
    /// demand. Cheap when already active; otherwise re-syncs theta
    /// from the global and refactorises the per-image K. Call before
    /// any ~image_models[i].gp()->calculate*~ predict.
    [[nodiscard]] bool ensureSingletonForImage(int i)
    {
        if (gp.atomicEnvironmentModelEnabled()) return false;
        if (i < 0 || i >= static_cast<int>(image_models.size())) return false;
        ImageModel& model = image_models[i];
        gpr::GaussianProcessRegression* local_gp = model.gp();
        if (!local_gp) return false;
        const gpr::Observation& local_obs = model.observations();
        if (local_obs.R.rows() == 0) return false;
        const Eigen::VectorXd theta_global = gp.packInlaHyperparameters();
        const double noise_floor_sigma2 = likelihoodNoiseFloorSigma2();
        if (model.materializedFor(theta_global, noise_floor_sigma2,
                                  sharedParameterState())) {
            if (activeModelIs(i)) {
                if (!local_gp->activateMaterializedPosterior()) {
                    if (sharesGlobalHyperparameters(*local_gp))
                        return refitImageGP(i);
                    local_gp->updateModelWithFullData(local_obs);
                    local_gp->claimActiveTrainingCholeskyFactor();
                    if (!local_gp->activateMaterializedPosterior()) {
                        return false;
                    }
                    markActiveModel(i);
                }
                return true;
            }
            parkActiveModelBeforeSwitch(i);
            if (local_gp->activateMaterializedPosterior()) {
                markActiveModel(i);
                return true;
            }
            if (sharesGlobalHyperparameters(*local_gp)) return refitImageGP(i);
            local_gp->updateModelWithFullData(local_obs);
            local_gp->claimActiveTrainingCholeskyFactor();
            if (!local_gp->activateMaterializedPosterior()) return false;
            markActiveModel(i);
            return true;
        }
        return refitImageGP(i);
    }

    void markModelMaterialized(int owner, const Eigen::VectorXd& theta,
                               const SharedParameterState& shared_state)
    {
        const double noise_floor_sigma2 = likelihoodNoiseFloorSigma2();
        if (owner >= 0 && owner < static_cast<int>(image_models.size())) {
            ImageModel& model = image_models[owner];
            if (model.gp() && model.observations().R.rows() > 0) {
                (void)model.gp()->setExternalLikelihoodNoiseVarianceFloor(
                    noise_floor_sigma2, model.observations());
            }
            model.recordMaterialized(theta, noise_floor_sigma2, shared_state);
        } else if (owner < 0 && training_obs.R.rows() > 0) {
            if (virtual_obs.R.rows() > 0) {
                const gpr::Observation composed = composedTrainingObs();
                (void)gp.setExternalLikelihoodNoiseVarianceFloor(
                    noise_floor_sigma2, composed);
            } else {
                (void)gp.setExternalLikelihoodNoiseVarianceFloor(
                    noise_floor_sigma2, training_obs);
            }
            conditioned_training_revision_ = training_revision_;
        }
        markActiveModel(owner);
    }

    /// Scoped handle to a materialized model. Construction ensures
    /// that the referenced GP owns the active factor for the requested
    /// observation set.
    class ModelLease {
    public:
        ModelLease(ActiveLearningSession& session, int owner)
            : session_(&session), owner_(owner)
        {
            if (owner_ < 0) {
                session_->ensureSingletonForGlobal();
                gp_ = &session_->gp;
                observations_ = &session_->training_obs;
                return;
            }
            if (!session_->ensureSingletonForImage(owner_)) {
                owner_ = -1;
                session_->ensureSingletonForGlobal();
                gp_ = &session_->gp;
                observations_ = &session_->training_obs;
                return;
            }
            ImageModel& model = session_->image_models[owner_];
            gp_ = model.gp();
            observations_ = &model.observations();
        }

        ModelLease(const ModelLease&) = delete;
        ModelLease& operator=(const ModelLease&) = delete;
        ModelLease(ModelLease&&) = default;
        ModelLease& operator=(ModelLease&&) = default;

        [[nodiscard]] gpr::GaussianProcessRegression& gp() const
        {
            return *gp_;
        }

        [[nodiscard]] const gpr::Observation& observations() const
        {
            return *observations_;
        }

        [[nodiscard]] int owner() const
        {
            return owner_;
        }

        class ScopedParameterRestore {
        public:
            explicit ScopedParameterRestore(ModelLease& lease)
                : lease_(&lease),
                  theta_(lease.gp().packInlaHyperparameters()),
                  atomic_parameters_(
                      lease.gp().atomicEnvironmentParameterState()),
                  global_theta_(lease.session_->gp.packInlaHyperparameters()),
                  fit_state_(lease.gp().lengthScaleFitState()),
                  global_shared_state_(lease.session_->sharedParameterState()),
                  global_training_revision_(lease.session_->trainingRevision()),
                  output_mean_(lease.gp().outputMean()),
                  output_scale_(lease.gp().outputScale()),
                  output_mean_frozen_(lease.gp().outputMeanFrozen()),
                  hyperparameter_posterior_(
                      lease.gp().retainHyperparameterPosterior()),
                  active_posterior_(lease.gp().retainActivePosterior()),
                  secant_quadratic_prior_(
                      lease.gp().retainSecantQuadraticPrior())
            {
                if (theta_.size() > 0) {
                    const double fitted_noise =
                        lease.gp().fittedLikelihoodNoiseVariance();
                    physical_noise_ =
                        (std::isfinite(fitted_noise) && fitted_noise > 0.0)
                            ? fitted_noise
                            : (output_scale_ * output_scale_ *
                               lease.gp().likelihoodNoiseVariance());
                    external_floor_ =
                        lease.gp().externalLikelihoodNoiseVarianceFloor();
                    constant_variance_ = lease.gp()
                                             .getConstantCovarianceFunction()
                                             .getConstSigma2();
                    heat_kernel_ = lease.gp()
                                       .getSexpAtCovarianceFunction()
                                       .geodesicHeatKernel();
                }
            }

            ScopedParameterRestore(const ScopedParameterRestore&) = delete;
            ScopedParameterRestore& operator=(const ScopedParameterRestore&) =
                delete;
            ScopedParameterRestore(ScopedParameterRestore&&) = delete;
            ScopedParameterRestore& operator=(ScopedParameterRestore&&) =
                delete;

            ~ScopedParameterRestore() noexcept
            {
                try {
                    restore();
                } catch (...) {
                    std::terminate();
                }
            }

            void restore()
            {
                if (!lease_) return;
                if (lease_->observations().R.rows() > 0) {
                    // Kernel amplitudes and likelihood noise share the
                    // output coordinates of the fitted model. Fixed kernel
                    // components are absent from the optimized theta vector.
                    if (theta_.size() > 0) {
                        auto& gp = lease_->gp();
                        gp.restoreLengthScaleFitState(fit_state_);
                        gp.restoreOutputTransform(output_mean_, output_scale_,
                                                  output_mean_frozen_);
                        gp.setParameters(theta_);
                        (void)gp.setLikelihoodNoiseVariance(physical_noise_);
                        (void)gp.setExternalLikelihoodNoiseVarianceFloor(
                            external_floor_);
                        gp.getConstantCovarianceFunction().setConstSigma2(
                            constant_variance_);
                        gp.getSexpAtCovarianceFunction().setGeodesicHeatKernel(
                            heat_kernel_);
                    }
                    lease_->gp().restoreAtomicEnvironmentParameterState(
                        atomic_parameters_);
                    lease_->gp().restoreSecantQuadraticPrior(
                        secant_quadratic_prior_);
                    if (!lease_->gp().restoreActivePosterior(
                            active_posterior_, lease_->observations())) {
                        if (lease_->owner_ < 0 &&
                            lease_->session_->virtual_obs.R.rows() > 0) {
                            lease_->gp().updateModelWithFullData(
                                lease_->session_->composedTrainingObs());
                        } else {
                            lease_->gp().updateModelWithFullData(
                                lease_->observations());
                        }
                    }
                    // A local model restores the parameter domain it entered
                    // with. A global refit makes that local model stale.
                    lease_->session_->markModelMaterialized(
                        lease_->owner_, global_theta_, global_shared_state_);
                    if (!hyperparameter_posterior_.empty() &&
                        (lease_->owner_ >= 0 ||
                         lease_->session_->trainingRevision() ==
                             global_training_revision_) &&
                        !lease_->gp().conditionOnHyperparameterPosterior(
                            hyperparameter_posterior_)) {
                        throw std::logic_error(
                            "Image handback changes the shared parameter "
                            "domain");
                    }
                }
                lease_ = nullptr;
            }

        private:
            ModelLease* lease_;
            Eigen::VectorXd theta_;
            gpr::GaussianProcessRegression::AtomicEnvironmentParameterState
                atomic_parameters_;
            Eigen::VectorXd global_theta_;
            gpr::GaussianProcessRegression::LengthScaleFitState fit_state_;
            SharedParameterState global_shared_state_;
            std::uint64_t global_training_revision_;
            double output_mean_;
            double output_scale_;
            bool output_mean_frozen_;
            double physical_noise_ = 0.0;
            double external_floor_ = std::numeric_limits<double>::quiet_NaN();
            double constant_variance_ = 0.0;
            std::shared_ptr<const gpr::GeodesicHeatEnergyForceKernel>
                heat_kernel_;
            gpr::GaussianProcessRegression::HyperparameterPosterior
                hyperparameter_posterior_;
            gpr::GaussianProcessRegression::ActivePosteriorRestorePoint
                active_posterior_;
            gpr::GaussianProcessRegression::SecantQuadraticPriorState
                secant_quadratic_prior_;
        };

        [[nodiscard]] ScopedParameterRestore scopedParameterRestore() &
        {
            return ScopedParameterRestore(*this);
        }

    private:
        ActiveLearningSession* session_;
        int owner_;
        gpr::GaussianProcessRegression* gp_ = nullptr;
        const gpr::Observation* observations_ = nullptr;
    };

    [[nodiscard]] ModelLease acquireGlobalModel()
    {
        return ModelLease(*this, -1);
    }

    [[nodiscard]] ModelLease acquireImageModel(int i)
    {
        return ModelLease(*this, i);
    }

    [[nodiscard]] bool imageModelEligibleForPrediction(int i) const
    {
        return !gp.atomicEnvironmentModelEnabled() && i >= 0 &&
               i < static_cast<int>(image_models.size()) &&
               image_models[i].gp() &&
               image_models[i].hasEnoughRows(min_per_image_n_train);
    }

    /// Per-image predict with global fallback. Returns the predicted
    /// (energy, gradient) in ~probe~. If image ~i~'s local set has at
    /// least ~min_per_image_n_train~ neighbourhood rows the call goes
    /// through the local GP; otherwise it routes through the global
    /// ~gp~.
    void predictAtImage(int i, gpr::Observation& probe)
    {
        withImageChartFallback(i, [&](gpr::GaussianProcessRegression& gp) {
            gp.calculatePotentialDispatched(probe);
        });
    }

    /// Per-image joint energy-and-gradient variance with global fallback.
    /// The returned Observation carries every channel used by acquisition.
    void observationVarianceAtImage(int i, gpr::Observation& probe)
    {
        withImageChartFallback(i, [&](gpr::GaussianProcessRegression& gp) {
            gp.calculateVarianceDispatched(probe);
        });
    }

    /// Run ~use~ on image ~i~'s model, or on the global model when the image
    /// has too few rows of its own. A chart is built from the primitives that
    /// are defined along the path when it is attached; a training row or a
    /// probe that puts three atoms of a dihedral on a line leaves that
    /// primitive undefined, and the chart no longer describes the region the
    /// model covers. The image then drops its chart and the call runs again on
    /// the Cartesian pair kernel. Only an undefined primitive is recovered;
    /// any other error, and any error on an image without a chart, passes on
    /// unchanged.
    template <typename Use>
    void withImageChartFallback(int i, Use&& use)
    {
        if (imageModelEligibleForPrediction(i)) {
            withImageModel(i, std::forward<Use>(use));
            return;
        }
        auto model = acquireGlobalModel();
        use(model.gp());
    }

    /// Run ~use~ on image ~i~'s model, dropping a chart that is undefined at
    /// a row or probe and running again on the Cartesian pair kernel.
    template <typename Use>
    void withImageModel(int i, Use&& use)
    {
        try {
            auto model = acquireImageModel(i);
            use(model.gp());
            return;
        } catch (const gpr::geometry::UndefinedInternalCoordinate&) {
            if (!image_models[i].internalCoordinateChart()) throw;
            image_models[i].clearInternalCoordinateChart();
        }
        auto model = acquireImageModel(i);
        use(model.gp());
    }

    /// A row was removed from ~training_obs~ (rollback of speculative
    /// rows): compact every per-image model's index views in step.
    void compactAfterRowRemoval(int removed_row)
    {
        for (auto& model: image_models) {
            model.compactAfterRowRemoval(removed_row);
        }
    }

    /// Remove speculative suffix rows from the global training buffer
    /// and compact every per-image view that references those rows.
    bool rollbackTrainingObservations(Eigen::Index row_count)
    {
        if (row_count < 0) return false;
        const Eigen::Index current = training_obs.R.rows();
        if (row_count >= current) return false;
        for (Eigen::Index r = current; r > row_count; --r) {
            compactAfterRowRemoval(static_cast<int>(r - 1));
        }
        training_obs.R.conservativeResize(row_count, training_obs.R.cols());
        training_obs.E.conservativeResize(row_count, training_obs.E.cols());
        training_obs.G.conservativeResize(row_count, training_obs.G.cols());
        if (training_multiplicity.size() > static_cast<size_t>(row_count)) {
            training_multiplicity.resize(static_cast<size_t>(row_count));
        }
        discardPrunedSecantReplay();
        gp_model_ready_ = false;
        if (initialised) gp.invalidateTrainingFactorCache();
        recordTrainingMutation();
        markActiveModel(-1);
        return true;
    }

    void appendIndexedObservations(
        const std::vector<IndexedObservation>& observations)
    {
        for (const auto& observation: observations) {
            appendObservation(observation.image_index, observation.positions,
                              observation.energy, observation.gradient);
        }
        if (!observations.empty()) refreshCovarianceCache();
    }

    bool rollbackTrainingObservationsRetaining(
        Eigen::Index row_count,
        const std::vector<IndexedObservation>& retained_observations)
    {
        const bool rolled_back = rollbackTrainingObservations(row_count);
        if (!retained_observations.empty()) {
            appendIndexedObservations(retained_observations);
        } else if (rolled_back) {
            refreshCovarianceCache();
        }
        return rolled_back;
    }

    /// Adaptive pruning: drop training observations whose removal moves
    /// the posterior energy and every Cartesian force at every band
    /// point by less than the likelihood noise. The influence is the
    /// exact block downdate
    /// (see ~GaussianProcessRegression::observationBandInfluence~ and
    /// scripts/derive_adaptive_pruning_influence.py), so the threshold
    /// is a unit comparison against noise rather than a tuned constant:
    /// a row that cannot move any band prediction by one sigma carries
    /// no information the band posterior uses, while it still costs
    /// O(n^3) in every later refit.
    ///
    /// Per-image models hold global row indices, so every removal is
    /// mirrored through ~ImageModel::compactAfterRowRemoval~, which
    /// drops references to the removed row and shifts the rest down.
    /// Removals run highest index first so earlier compactions never
    /// disturb the indices still to be removed. Returns the number of
    /// pruned observations.
    int pruneTrainingObservationsAdaptive(const gpr::Coord& band_positions)
    {
        return pruneLeastInfluentialRow(band_positions, /*ignore_noise=*/false);
    }

    /// Prune down to a row budget, least influential first.
    ///
    /// The threshold prune below removes a row only when it moves the band
    /// by less than one likelihood sigma. On these runs that never holds:
    /// no [prune] line appears in any campaign log while the training set
    /// climbs past 150 observations. Nothing is redundant by that test, so
    /// nothing is dropped, and the set grows without bound.
    ///
    /// That is what makes an outer iteration cost grow: the kernel order is
    /// the observation count times (1 + 3 natoms), the append is two O(m^3)
    /// steps, and summing that over a run is quartic in the outer count.
    /// A budget converts it to linear.
    ///
    /// Influence is recomputed between removals for the reason the
    /// threshold prune states: deleting a row changes what every other row
    /// is worth, so a batch decided against one stale vector collapses
    /// correlated groups. That costs an influence evaluation per removal,
    /// which is cheap beside the factorisation it saves.
    ///
    /// @return rows removed.
    int pruneTrainingObservationsToBudget(const gpr::Coord& band_positions,
                                          Eigen::Index max_rows)
    {
        if (!initialised || max_rows <= 0) return 0;
        int removed = 0;
        while (training_obs.R.rows() > max_rows) {
            const int dropped = pruneLeastInfluentialRow(band_positions,
                                                         /*ignore_noise=*/true);
            if (dropped == 0) break;  // floor reached, or no influence
            removed += dropped;
        }
        if (removed > 0) recordTrainingMutation();
        return removed;
    }

    /// Remove the single least influential row. `ignore_noise` drops it
    /// regardless of the one-sigma test, which is what a budget needs: the
    /// question there is not whether the row is redundant but whether it is
    /// the least useful of the ones that no longer fit.
    int pruneLeastInfluentialRow(const gpr::Coord& band_positions,
                                 bool ignore_noise)
    {
        if (!initialised || training_obs.R.rows() == 0) return 0;
        // Keep enough rows that the posterior stays determined; the
        // floor is the joint block size, not a tuning knob.
        const Eigen::Index min_rows = 4;
        if (training_obs.R.rows() <= min_rows) return 0;

        // Influence belongs to the retained observations, including acquired
        // rows. Activate their distributed factor so pruning can stream its
        // solves without replicating a full covariance on every rank.
        ensureSingletonForGlobal();
        // Rows the band stands on are the support of the region it may
        // relax in: an image may step only while it stays within one
        // kernel correlation length of some training row (the ARD metric
        // r^2 = sum ((1/r_ij - 1/r_ij')/l_ij)^2, r <= 1). Every row within
        // that length of a current band image is kept; pruning it shrank
        // the support the next step needs, and a point acquired past the
        // boundary was dropped in the same outer (irc 11_trans_butadiene
        // ocineb: one call per outer for 999 outers).
        std::vector<char> protected_row(
            static_cast<std::size_t>(training_obs.R.rows()), 0);
        if (band_positions.rows() > 0 &&
            band_positions.cols() == training_obs.R.cols()) {
            gpr::FieldMatrixd kernel_distance_matrix;
            gp.getSexpAtCovarianceFunction().correlationDistances(
                band_positions, training_obs.R, atoms_config,
                kernel_distance_matrix);
            for (Eigen::Index b = 0; b < kernel_distance_matrix.rows(); ++b) {
                for (Eigen::Index r = 0; r < kernel_distance_matrix.cols();
                     ++r) {
                    const double d = kernel_distance_matrix(b, r);
                    if (std::isfinite(d) && d <= 1.0 &&
                        r < static_cast<Eigen::Index>(protected_row.size())) {
                        protected_row[static_cast<std::size_t>(r)] = 1;
                    }
                }
            }
        }
        const Eigen::Index recent =
            std::min(band_positions.rows(), training_obs.R.rows());
        for (Eigen::Index r = training_obs.R.rows() - recent;
             r < training_obs.R.rows(); ++r)
            protected_row[static_cast<std::size_t>(r)] = 1;
        Eigen::VectorXd influence;
        if (!gp.observationBandInfluence(training_obs, band_positions,
                                         influence, /*collective=*/true,
                                         protected_row)) {
            return 0;
        }
        if (influence.size() != training_obs.R.rows()) return 0;
        const double noise_sigma =
            std::sqrt(std::max(gp.getLikGaussian().getSigma2(), 0.0));
        if (!(noise_sigma > 0.0) || !std::isfinite(noise_sigma)) return 0;

        // The single-row downdate behind the influence score is exact for
        // ONE deletion: removing a row changes every remaining row's
        // influence (a near-duplicate of a deleted row becomes essential),
        // so batch deletion against a stale influence vector collapses
        // correlated groups. Remove only the minimum-influence row per
        // prune event; the cadence gate in the caller bounds the rate.
        int pruned = 0;
        Eigen::Index r_min = -1;
        double v_min = std::numeric_limits<double>::infinity();
        for (Eigen::Index r = 0; r < influence.size(); ++r) {
            if (protected_row[static_cast<std::size_t>(r)]) continue;
            if (influence(r) < v_min) {
                v_min = influence(r);
                r_min = r;
            }
        }
        if (r_min >= 0 && (ignore_noise || v_min < noise_sigma)) {
            training_obs.eraseRow(r_min);
            if (static_cast<size_t>(r_min) < training_multiplicity.size()) {
                training_multiplicity.erase(training_multiplicity.begin() +
                                            r_min);
            }
            for (auto& model: image_models) {
                model.compactAfterRowRemoval(static_cast<int>(r_min));
            }
            ++pruned;
        }
        if (pruned > 0) {
            discardPrunedSecantReplay();
            recordTrainingMutation();
            // Row removal changes the design, not the evidence for theta:
            // rebuild the posterior on the surviving rows at the CURRENT
            // hyperparameters. Running SCG here would also break the
            // acquisition bootstrap, which relies on the outer-0
            // activation seeing the unfitted prior variance.
            parkActiveModelBeforeSwitch(-1);
            if (virtual_obs.R.rows() > 0) {
                materializeWithNoiseFloor(gp, composedTrainingObs(),
                                          likelihoodNoiseFloorSigma2());
            } else {
                materializeWithNoiseFloor(gp, training_obs,
                                          likelihoodNoiseFloorSigma2());
            }
            conditioned_training_revision_ = training_revision_;
            markActiveModel(-1);
        }
        return pruned;
    }

    /// Per-image adaptive pruning across every activated single-image
    /// GP: each model prunes against its own band point only. The
    /// global set stays as the double-GP concept demands -- the global
    /// model hands over to the single-image ones, and each of those
    /// conditions on an adaptively pruned local set.
    int pruneImageModelsAdaptive(const gpr::Coord& band_positions)
    {
        if (!initialised) return 0;
        int pruned = 0;
        const Eigen::Index rows = band_positions.rows();
        for (std::size_t i = 0; i < image_models.size(); ++i) {
            if (static_cast<Eigen::Index>(i) >= rows) break;
            auto& model = image_models[i];
            if (!model.gp()) continue;
            const Eigen::VectorXd point =
                band_positions.row(static_cast<Eigen::Index>(i)).transpose();
            pruned += model.pruneAdaptiveAtPoint(point);
        }
        return pruned;
    }

    /// Convenience: refit hyperparameters then optimize.
    /// ~reinit_seeds~ controls whether ~setHyperparameters~ re-derives
    /// seeds from data statistics (cold) or warm-starts from the
    /// previous fit. See ~GPNEB.cpp~ for the cold/warm rationale.
    /// Returns false when a training policy keeps the hyperparameters
    /// and only the factor is updated.
    bool refitGP(bool reinit_seeds)
    {
        syncSecantQuadraticPrior();
        bool pruned_now = false;
        if (policy_context_ != nullptr && policy_context_->policy != nullptr &&
            (policy_retained_owner_ != policy_context_->policy ||
             policy_retained_training_revision_ != training_revision_)) {
            pruned_now = retainTrainingRowsForPolicy(*policy_context_->policy);
        }
        if (policy_context_ != nullptr && policy_context_->policy != nullptr) {
            policy::SearchState state;
            state.kind = policy_context_->kind;
            state.iteration = policy_context_->iteration;
            state.oracle_calls = policy_context_->oracle_calls;
            state.training_size = static_cast<int>(training_obs.R.rows());
            state.hyperparameter_refits =
                policy_context_->hyperparameter_refits;
            state.engine_would_retrain = true;
            state.engine_would_rebuild_factor = true;
            state.gp = &gp;
            const policy::TrainingPolicy* policy = policy_context_->policy;
            if (!policy::consensusShouldRetrainHyperparameters(*policy,
                                                               state)) {
                const bool rebuild =
                    policy::consensusShouldRebuildFactor(*policy, state);
                gp.clearModeRefitHint();
                if (!initialised) initialise();
                if (!rebuild && gp_model_ready_ &&
                    gp.trainingFactorAppendable(training_obs.R.rows())) {
                    parkActiveModelBeforeSwitch(-1);
                    gp.updateModelWithFullData(virtual_obs.R.rows() > 0
                                                   ? composedTrainingObs()
                                                   : training_obs);
                    conditioned_training_revision_ = training_revision_;
                    markActiveModel(-1);
                } else if (!pruned_now || !gp_model_ready_) {
                    if (rebuild && gp_model_ready_) {
                        parkActiveModelBeforeSwitch(-1);
                        gp.invalidateTrainingFactorCache();
                    }
                    conditionGPOnTrainingData();
                } else if (rebuild && gp_model_ready_) {
                    // retainTrainingRowsForPolicy already invalidated and
                    // rebuilt the factor on the pruned rows.
                }
                fitted_training_revision_ = training_revision_;
                conditioned_training_revision_ = training_revision_;
                kernel_requires_refit_ = false;
                gp_model_ready_ = training_obs.R.rows() > 0;
                return false;
            }
        }
        if (!initialised) initialise();
        parkActiveModelBeforeSwitch(-1);
        // Coordinate updates retain the other component in the likelihood.
        // The heat amplitude is re-estimated on the supplied path after the
        // base parameters have been optimized.
        if (global_geodesic_reference_path_.size() == 0)
            gp.clearGeodesicHeatPrior();
        if (global_internal_coordinate_chart_) {
            gp.setInternalCoordinateChart(
                global_internal_coordinate_chart_,
                global_internal_coordinate_length_scale_);
        }
        gp.setHyperparameters(training_obs, atoms_config, reinit_seeds,
                              reinit_seeds, reinit_seeds);
        const double noise_floor_sigma2 = likelihoodNoiseFloorSigma2();
        // Install the explicit external floor before optimizing theta so that
        // hyperparameter optimization and posterior materialization both act
        // against the same effective likelihood max(fitted, floor).
        const auto floor_update =
            gp.setExternalLikelihoodNoiseVarianceFloor(noise_floor_sigma2);
        const bool floor_changed =
            floor_update == gpr::GaussianProcessRegression::
                                LikelihoodNoiseVarianceUpdate::Updated ||
            floor_update == gpr::GaussianProcessRegression::
                                LikelihoodNoiseVarianceUpdate::Rebuilt;
        if (!gp.atomicEnvironmentModelEnabled() &&
            global_internal_coordinate_chart_) {
            // The charted likelihood uses its analytic parameter gradient.
            // The pair-distance stationarity shortcut does not represent
            // this covariance and cannot certify its parameter fit.
            gp.optimize(training_obs);
            materializeWithNoiseFloor(gp, training_obs, noise_floor_sigma2);
        } else {
            // The objective's stationarity test runs first: a stationary
            // optimum holds theta, a moved one takes its Newton step at one
            // evaluation, and the optimizer runs only when neither applies.
            // Per-append SCG at 30 evaluations was the wall of every slow
            // cell (Birkholz 11_grignard: 394 s of a 448 s outer).
            const bool held_or_stepped =
                !reinit_seeds && !floor_changed &&
                gp.refreshFullDataPosteriorIfObjectiveStationary(training_obs);
            if (!held_or_stepped) gp.optimize(training_obs);
            materializeWithNoiseFloor(gp, training_obs, noise_floor_sigma2);
        }
        if (!gp.atomicEnvironmentModelEnabled() &&
            global_internal_coordinate_chart_) {
            global_internal_coordinate_length_scale_ =
                gp.getSexpAtCovarianceFunction().getLengthScaleRef()(0, 0);
        }
        if (!gp.atomicEnvironmentModelEnabled() &&
            global_geodesic_reference_path_.size() > 0) {
            (void)gp.fitGeodesicHeatPrior(global_geodesic_reference_path_,
                                          training_obs);
        }
        if (virtual_obs.R.rows() > 0) {
            materializeWithNoiseFloor(gp, composedTrainingObs(),
                                      likelihoodNoiseFloorSigma2());
        }
        gp_model_ready_ = true;
        fitted_training_revision_ = training_revision_;
        conditioned_training_revision_ = training_revision_;
        kernel_requires_refit_ = false;
        acquired_evidence_nats_ = 0.0;
        markActiveModel(-1);
        return true;
    }

    /// RAII guard binding a TrainingPolicy and SearchKind to an
    /// ActiveLearningSession for the duration of a search phase and
    /// restoring any enclosing PolicyContext on scope exit.
    class PolicyScope {
    public:
        PolicyScope(ActiveLearningSession* session,
                    const policy::TrainingPolicy* policy,
                    policy::SearchKind kind = policy::SearchKind::Neb)
        {
            if (session == nullptr || policy == nullptr) return;
            session_ = session;
            previous_ = std::move(session_->policy_context_);
            auto ctx = std::make_shared<policy::PolicyContext>();
            ctx->policy = policy;
            ctx->kind = kind;
            session_->policy_context_ = std::move(ctx);
        }

        ~PolicyScope() noexcept
        {
            if (session_ != nullptr) {
                session_->policy_context_ = std::move(previous_);
            }
        }

        PolicyScope(const PolicyScope&) = delete;
        PolicyScope& operator=(const PolicyScope&) = delete;

        PolicyScope(PolicyScope&& other) noexcept
            : session_(other.session_), previous_(std::move(other.previous_))
        {
            other.session_ = nullptr;
        }

        PolicyScope& operator=(PolicyScope&&) = delete;

        void publishProgress(int iteration, int oracle_calls, int refits,
                             int training_size) noexcept
        {
            if (session_ != nullptr) {
                session_->publishPolicyProgress(iteration, oracle_calls, refits,
                                                training_size);
            }
        }

    private:
        ActiveLearningSession* session_ = nullptr;
        std::shared_ptr<policy::PolicyContext> previous_;
    };

    [[nodiscard]] const policy::PolicyContext* activePolicyContext()
        const noexcept
    {
        return policy_context_.get();
    }

    void publishPolicyProgress(int iteration, int oracle_calls, int refits,
                               int training_size) noexcept
    {
        policy::publishPolicyProgress(policy_context_.get(), iteration,
                                      oracle_calls, refits, training_size);
    }

    /// A covariance refresh can condition the current theta on new rows, but
    /// only ~refitGP~ calibrates theta against those rows. This predicate keeps
    /// the two states distinct for phases that append data between outer-loop
    /// refits.
    [[nodiscard]] bool hyperparametersNeedRefit() const noexcept
    {
        return training_obs.R.rows() > 0 &&
               (!gp_model_ready_ || kernel_requires_refit_ ||
                fitted_training_revision_ != training_revision_);
    }

    /// Warm-refit only when the training set changed since the fitted theta.
    /// Returns true when a refit was performed.
    bool refitGPIfTrainingChanged(bool reinit_seeds)
    {
        if (!hyperparametersNeedRefit()) return false;
        refitGP(reinit_seeds);
        return true;
    }

    /// True when the next ~refreshCovarianceCache~ would run a full
    /// hyperparameter refit rather than a fixed-theta rematerialize.
    ///
    /// Pruning is only free at such a point. A refit rebuilds the
    /// factorization from scratch anyway, so dropping rows costs
    /// nothing extra there; dropping them between refits instead
    /// turns the next rematerialize from a suffix append into a full
    /// O(n^3) rebuild, because the training matrix is no longer an
    /// extension of the one the cached factor was built on.
    [[nodiscard]] bool wouldRefitAtNextRefresh() const noexcept
    {
        if (!initialised || training_obs.R.rows() == 0) return false;
        if (!hyperparametersNeedRefit()) return false;
        if (kernel_requires_refit_) return true;
        const bool never_fitted = fitted_training_revision_ ==
                                  std::numeric_limits<std::uint64_t>::max();
        if (never_fitted) return true;
        const std::uint64_t growth =
            training_revision_ - fitted_training_revision_;
        return growth >= refit_training_revisions_;
    }

    /// Rebuild ~gp~'s internal model state (R_matrix, R_indices,
    /// energy_and_gradient, distributed Cholesky factor, posterior
    /// weights) from the current ~training_obs~ WITHOUT re-running
    /// hyperparameter optimisation. Use after a sibling phase (e.g.
    /// OCINEB MMF burst) mutates ~training_obs~ between outer-iter
    /// retrains: the burst's internal AtomicDimer GP factorises a
    /// different-sized covariance into the singleton
    /// ~DistributedState~ cache, so ~gp~'s distributed L is stale by
    /// the time the next NEB iter probes variance / runs a solve.
    /// ~updateModelWithFullData~ reassembles R_matrix and calls
    /// ~decomposeCovarianceMatrix~, which repopulates the singleton
    /// cache with ~gp~'s factor at the new training size. Cheaper
    /// than ~refitGP~ (no SCG NLML evaluations); the next outer
    /// iter's natural retrain handles hyperparameter updates.
    void refreshCovarianceCache()
    {
        if (!initialised) return;
        if (training_obs.R.rows() == 0) return;
        // SCG runs on the training-revision cadence for every model
        // profile. Measured on the Baker contract
        // boards: per-append SCG random-walks the sloppy NLML
        // magnitude/lengthscale valley (09/17 barrier flips with 2-3x
        // mag2 swings between consecutive outers), an uncapped
        // stationarity trigger degenerates to per-append on descending
        // runs (06 and 20 timed out on its objective-evaluation cost),
        // and even a stationarity SKIP at cadence points costs one
        // objective evaluation each -- enough to push a borderline cell
        // (03, 127 s) over the 130 s cap for a marginal quiet-stretch
        // saving. Plain cadence graded best (21/24).
        if (hyperparametersNeedRefit()) {
            const bool never_fitted = fitted_training_revision_ ==
                                      std::numeric_limits<std::uint64_t>::max();
            const std::uint64_t growth =
                never_fitted ? refit_training_revisions_
                             : (training_revision_ - fitted_training_revision_);
            if (kernel_requires_refit_ || never_fitted ||
                growth >= refit_training_revisions_) {
                // The first fit takes its seeds from the rows. Without them
                // the signal variance starts at its configured value, and
                // zero, the value of a configuration that sets none, is a
                // fixed point of the fit: that prior answers every geometry
                // with the mean, no force and no variance. A single row
                // keeps the seeded length scales, for its fit ends in the
                // same prior when they are free.
                const bool first_fit = never_fitted && !gp_model_ready_;
                if (first_fit) gp.setSingleRowHoldsLengthScales(true);
                refitGP(/*reinit_seeds=*/first_fit);
                return;
            }
        }
        if (policy_context_ != nullptr && policy_context_->policy != nullptr) {
            bool pruned_now = false;
            if (policy_retained_owner_ != policy_context_->policy ||
                policy_retained_training_revision_ != training_revision_) {
                pruned_now =
                    retainTrainingRowsForPolicy(*policy_context_->policy);
            }
            if (training_obs.R.rows() == 0) return;
            policy::SearchState state;
            state.kind = policy_context_->kind;
            state.iteration = policy_context_->iteration;
            state.oracle_calls = policy_context_->oracle_calls;
            state.training_size = static_cast<int>(training_obs.R.rows());
            state.hyperparameter_refits =
                policy_context_->hyperparameter_refits;
            state.engine_would_retrain = false;
            state.engine_would_rebuild_factor =
                !pruned_now &&
                !gp.trainingFactorAppendable(training_obs.R.rows());
            state.gp = &gp;
            const policy::TrainingPolicy* policy = policy_context_->policy;
            if (policy::consensusShouldRetrainHyperparameters(*policy, state)) {
                refitGP(/*reinit_seeds=*/false);
                return;
            }
            const bool rebuild =
                policy::consensusShouldRebuildFactor(*policy, state);
            if (pruned_now && gp_model_ready_) return;
            if (rebuild && gp_model_ready_) {
                parkActiveModelBeforeSwitch(-1);
                gp.invalidateTrainingFactorCache();
            }
        }
        conditionGPOnTrainingData();
    }

    /// Condition acquired rows when their forces agree with the proposing
    /// posterior. The caller appends them to training_obs without conditioning
    /// the GP first, so the comparison uses predictions made without the rows.
    /// Exceeding the row ceiling requires pruning and a full refit.
    bool conditionGPOnConsistentRows(
        const gpr::Observation& acquired, ConvergenceNormType force_norm,
        Eigen::Index max_rows = 0,
        double force_tolerance = std::numeric_limits<double>::infinity(),
        gpr::GaussianProcessRegression::RefitTrustReport* trust_report =
            nullptr)
    {
        if (trust_report) *trust_report = {};
        if (!initialised || !gp_model_ready_ || kernel_requires_refit_ ||
            (max_rows > 0 && training_obs.R.rows() > max_rows) ||
            !gp.hasBeenOptimized() || !(force_tolerance > 0.0))
            return false;
        double force_error = 0.0, force_sd = 0.0, evidence = 0.0;
        if (gp.measuredRowsAgreeWithPosterior(acquired, force_norm,
                                              &force_error, &force_sd,
                                              &evidence, 1.0, trust_report) !=
            gpr::GaussianProcessRegression::MeasuredRowVerdict::Consistent)
            return false;
        if (evidence_refit_trigger_) {
            // The refit decision weighs the rows by what they say about the
            // kernel: the contradiction evidence accumulated since the last
            // fit. A broad posterior that explains its rows carries no
            // evidence against theta, so its spread alone requests no fit.
            if (acquired_evidence_nats_ + evidence >= 1.0) return false;
        } else if (std::max(force_error, force_sd) >= force_tolerance) {
            // Statistical agreement with a broad posterior cannot certify
            // the force resolution. Unresolved rows retain the kernel-refit
            // policy.
            return false;
        }
        gp.clearModeRefitHint();
        conditionGPOnTrainingData();
        if (!gp.isDecomposedSuccessfully()) return false;
        // The batch counts against theta only once it is conditioned: a
        // failed conditioning requests a refit, and a retried batch must not
        // be counted twice.
        if (evidence_refit_trigger_) acquired_evidence_nats_ += evidence;
        return true;
    }

    /// Switch the refit decision of ~conditionGPOnConsistentRows~ from the
    /// force-resolution test to the accumulated contradiction evidence.
    void setEvidenceRefitTrigger(bool enabled) noexcept
    {
        evidence_refit_trigger_ = enabled;
    }
    [[nodiscard]] bool evidenceRefitTrigger() const noexcept
    {
        return evidence_refit_trigger_;
    }
    /// Contradiction evidence (nats) of the rows conditioned since the last
    /// hyperparameter fit.
    [[nodiscard]] double acquiredEvidenceNats() const noexcept
    {
        return acquired_evidence_nats_;
    }
    /// Add a batch's evidence to the running sum. True when the sum reaches
    /// one nat, the amount a refit can learn about theta; the sum then
    /// restarts at the next fit and is left unchanged here.
    bool acquiredEvidenceRequestsRefit(double batch_nats) noexcept
    {
        const double total = acquired_evidence_nats_ + batch_nats;
        if (total >= 1.0) return true;
        acquired_evidence_nats_ = total;
        return false;
    }

    /// Assimilate a statistically consistent measurement, then require its
    /// conditioned force error and uncertainty to resolve the physical scale.
    /// A broad predictive distribution can narrow when the measured row is
    /// added; broad uncertainty alone is not evidence against the kernel.
    /// False requests a refit and may leave the new rows conditioned.
    bool conditionGPOnResolvedRows(const gpr::Observation& acquired,
                                   ConvergenceNormType force_norm,
                                   Eigen::Index max_rows,
                                   double force_tolerance)
    {
        if (!(std::isfinite(force_tolerance) && force_tolerance > 0.0) ||
            !conditionGPOnConsistentRows(acquired, force_norm, max_rows))
            return false;
        double force_error = 0.0, force_sd = 0.0;
        const auto verdict = gp.measuredRowsAgreeWithPosterior(
            acquired, force_norm, &force_error, &force_sd);
        return verdict == gpr::GaussianProcessRegression::MeasuredRowVerdict::
                              Consistent &&
               std::max(force_error, force_sd) < force_tolerance;
    }

    /// Condition every retained observation at the fitted kernel parameters.
    /// The fitted training revision remains unchanged so a continued search
    /// can distinguish posterior conditioning from hyperparameter fitting.
    void conditionGPOnTrainingData()
    {
        syncSecantQuadraticPrior();
        if (!initialised || training_obs.R.rows() == 0) return;
        // Refactorizing the same measured rows does not change p(theta | D).
        // Preserve its existing measure while rebuilding conditional factors;
        // changed observations or parameter state require a new measure.
        const auto posterior =
            conditioned_training_revision_ == training_revision_ &&
                    virtual_obs.R.rows() == 0
                ? gp.currentHyperparameterPosterior()
                : gpr::GaussianProcessRegression::HyperparameterPosterior{};
        if (!gp_model_ready_) {
            gp.setHyperparameters(training_obs, atoms_config, true, true, true);
        }
        parkActiveModelBeforeSwitch(-1);
        if (virtual_obs.R.rows() > 0) {
            materializeWithNoiseFloor(gp, composedTrainingObs(),
                                      likelihoodNoiseFloorSigma2());
        } else {
            materializeWithNoiseFloor(gp, training_obs,
                                      likelihoodNoiseFloorSigma2());
        }
        gp_model_ready_ = true;
        conditioned_training_revision_ = training_revision_;
        if (!posterior.empty())
            (void)gp.conditionOnHyperparameterPosterior(posterior);
        markActiveModel(-1);
    }

private:
    void trimSecantReplayToCap()
    {
        // The cap applies to true-force notes that never entered
        // ~training_obs~. A training-row sample is the reconfigure seed
        // for that retained row, image index included, so dropping it
        // would rebuild from a suffix and skip the training_obs fallback.
        std::size_t non_training = 0;
        for (const SecantReplaySample& sample: secant_replay_)
            if (!sample.training_row) ++non_training;
        if (non_training <= kMaxSecantReplaySamples) return;
        const std::size_t drop = non_training - kMaxSecantReplaySamples;
        std::vector<SecantReplaySample> kept;
        kept.reserve(secant_replay_.size() - drop);
        std::size_t dropped = 0;
        for (SecantReplaySample& sample: secant_replay_) {
            if (!sample.training_row && dropped < drop) {
                ++dropped;
                continue;
            }
            kept.push_back(std::move(sample));
        }
        secant_replay_.swap(kept);
    }

    // Drop replay samples whose training geometry has been pruned. A
    // true-force note that never entered ~training_obs~ stays, subject
    // to the cap, because the training set is not its ledger.
    void discardPrunedSecantReplay()
    {
        if (secant_replay_.empty()) return;
        std::vector<SecantReplaySample> kept;
        kept.reserve(secant_replay_.size());
        for (SecantReplaySample& sample: secant_replay_) {
            if (!sample.training_row ||
                detail::findPositionRow(training_obs, sample.position) >= 0)
                kept.push_back(std::move(sample));
        }
        if (kept.size() != secant_replay_.size()) secant_replay_.swap(kept);
    }

    void observeSecant(int image_idx, const Eigen::VectorXd& positions,
                       const Eigen::VectorXd& gradient, double energy,
                       optim::SecantAccounting accounting,
                       bool training_row = true)
    {
        if (!std::isfinite(energy) || gradient.size() != positions.size() ||
            !positions.allFinite() || !gradient.allFinite()) {
            return;
        }
        // Keep the measurement even while the features are off. Re-enable
        // replays this log, and the training rows alone have no image index.
        secant_replay_.push_back(SecantReplaySample{
            image_idx, positions, gradient, energy, accounting, training_row});
        // Training-row samples are outside the cap, so only a
        // non-training note can make the log too long.
        if (!training_row) trimSecantReplayToCap();
        if (!secant_config_.enabled()) return;
        // The global secant is the chronological true-force stream. The
        // quadratic mean refits it, residualized when a physical prior is
        // active, and the consistency probe reads the same stream. Its pair
        // counts are the session's: one per measurement. An image secant is
        // that image's own stream of the same measurements, which seeds its
        // climbing direction, so it never counts them a second time.
        optim::recordSecantObservation(global_secant_, positions, gradient,
                                       energy, secant_counts_, accounting);
        rememberSecantForceSample(positions, gradient, energy);
        if (image_idx >= 0) {
            const auto slot = static_cast<std::size_t>(image_idx);
            while (image_secants_.size() <= slot)
                image_secants_.emplace_back(secant_config_.method);
            optim::recordSecantObservation(
                image_secants_[slot], positions, gradient, energy,
                secant_counts_, optim::SecantAccounting::AlreadyCounted);
        }
    }

    void syncSecantQuadraticPrior()
    {
        if (!secant_config_.quadratic_prior_mean) return;
        if (!global_secant_.available() ||
            !global_secant_.hasReferenceEnergy()) {
            gp.clearSecantQuadraticPrior();
            return;
        }
        if (gp.physicalPriorMeanActive()) {
            if (secant_force_samples_.empty())
                throw std::logic_error(
                    "secant quadratic mean has no true-force stream to "
                    "residualize");
            const optim::SecantHessian residual = optim::secantFittedToResidual(
                secant_config_.method, secant_force_samples_,
                [&](const Eigen::VectorXd& position, double& energy,
                    Eigen::VectorXd& gradient) {
                    if (!gp.samplePhysicalPriorMean(position, energy, gradient))
                        throw std::logic_error(
                            "secant quadratic mean lost its physical prior");
                });
            if (!residual.available() || !residual.hasReferenceEnergy()) {
                gp.clearSecantQuadraticPrior();
                return;
            }
            gp.setSecantQuadraticPrior(
                residual.referencePosition(), residual.referenceGradient(),
                residual.hessian(), residual.referenceEnergy());
            return;
        }
        gp.setSecantQuadraticPrior(global_secant_.referencePosition(),
                                   global_secant_.referenceGradient(),
                                   global_secant_.hessian(),
                                   global_secant_.referenceEnergy());
    }

    void rememberSecantForceSample(const Eigen::VectorXd& position,
                                   const Eigen::VectorXd& gradient,
                                   double energy)
    {
        if (!secant_config_.quadratic_prior_mean) return;
        optim::SecantForceSample sample;
        sample.position = position;
        sample.gradient = gradient;
        sample.energy = energy;
        secant_force_samples_.push_back(std::move(sample));
    }

    // The posterior action excludes only the quadratic installed on the GP.
    // That installed model is residualized when a physical prior is active,
    // and is still the authoritative trained model without one.
    [[nodiscard]] Eigen::VectorXd secantQuadraticHessianAction(
        const Eigen::VectorXd& direction) const
    {
        if (!gp.secantQuadraticPriorActive())
            return Eigen::VectorXd::Zero(direction.size());
        return gp.secantQuadraticHessian() * direction;
    }

    // One consumed true-force geometry, including the image that owned it.
    // Training rows do not store that index, so reconfigure replays this log
    // rather than the merged training matrix.
    struct SecantReplaySample {
        int image_idx = -1;
        Eigen::VectorXd position;
        Eigen::VectorXd gradient;
        double energy = 0.0;
        optim::SecantAccounting accounting = optim::SecantAccounting::Count;
        // False for a true-force note that did not append a training row.
        bool training_row = true;
    };

    optim::SecantHessianConfig secant_config_;
    optim::SecantHessian global_secant_;
    std::vector<optim::SecantForceSample> secant_force_samples_;
    std::vector<optim::SecantHessian> image_secants_;
    // Cap on true-force notes that never entered ~training_obs~.
    // Training-row samples are exempt: they carry the image index the
    // training matrix does not, and ~discardPrunedSecantReplay~ drops
    // one whose geometry has left the retained rows.
    static constexpr std::size_t kMaxSecantReplaySamples = 256;
    std::vector<SecantReplaySample> secant_replay_;
    optim::SecantCurvatureCounts secant_counts_;
    std::size_t secant_pairs_checked_ = 0;

    void mergeRepeatedObservation(int row, double energy,
                                  const Eigen::VectorXd& gradient)
    {
        if (row < 0 || row >= training_obs.R.rows() ||
            training_obs.E.cols() < 1 ||
            training_obs.G.rows() != training_obs.R.rows() ||
            training_obs.G.cols() != training_obs.R.cols() ||
            gradient.size() != training_obs.R.cols() ||
            !std::isfinite(energy) || !gradient.allFinite()) {
            return;
        }
        // One covariance row represents all repeated draws at its geometry.
        // Every image selecting that row uses the same count-weighted target.
        syncTrainingMultiplicity();
        auto& count = training_multiplicity[static_cast<std::size_t>(row)];
        const double weight = static_cast<double>(count);
        training_obs.E(row, 0) =
            (weight * training_obs.E(row, 0) + energy) / (weight + 1.0);
        training_obs.G.row(row) =
            (weight * training_obs.G.row(row) + gradient.transpose()) /
            (weight + 1.0);
        ++count;
        recordTrainingMutation();
        for (auto& model: image_models)
            model.refreshSelectedObservation(row, training_obs);
    }

    // SCG frequency cap: full refits are considered only every this
    // many training-set appends, regardless of model profile.
    std::uint64_t refit_training_revisions_ = 5;

    // Bound on live virtual observations. Each pin suppresses one
    // extrapolation fantasy; the band has at most nimages-2 interior
    // images, and stale pins retire on nearby real data, so a small
    // FIFO suffices.
    static constexpr std::size_t kMaxVirtualObservations = 8;

    const double* likelihood_noise_floor_rms_ = nullptr;
#ifdef USE_READCON_DB
    ObservationArchive* observation_archive_ = nullptr;
    /// Size-keyed snapshot of the corpus for per-image re-selection.
    std::vector<ObservationArchive::ArchivedRow> archive_pool_;
    uint64_t archive_pool_snapshot_ = 0;
    /// Re-selection starts at this archive index. Zero after the
    /// existing rows have been adopted into ~training_obs~.
    uint64_t archive_first_row_ = 0;
#endif
    bool gp_model_ready_ = false;
    // A changed coordinate map needs its own fit even at unchanged data.
    bool kernel_requires_refit_ = false;
    // Refit on accumulated contradiction evidence instead of force
    // resolution; the sum is cleared by every hyperparameter fit.
    bool evidence_refit_trigger_ = false;
    double acquired_evidence_nats_ = 0.0;
    std::uint64_t training_revision_ = 0;
    std::uint64_t conditioned_training_revision_ =
        std::numeric_limits<std::uint64_t>::max();
    std::uint64_t fitted_training_revision_ =
        std::numeric_limits<std::uint64_t>::max();
    std::uint64_t policy_retained_training_revision_ =
        std::numeric_limits<std::uint64_t>::max();
    const policy::TrainingPolicy* policy_retained_owner_ = nullptr;
    std::shared_ptr<policy::PolicyContext> policy_context_;
    mutable std::uint64_t global_surrogate_revision_ = 0;
    mutable std::uint64_t global_surrogate_training_revision_ =
        std::numeric_limits<std::uint64_t>::max();
    mutable bool global_surrogate_inputs_initialized_ = false;
    mutable Eigen::VectorXd global_surrogate_theta_;
    mutable SharedParameterState global_surrogate_shared_state_;
    mutable double global_surrogate_noise_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();
    gpr::Coord global_geodesic_reference_path_;
    std::shared_ptr<const gpr::geometry::InternalCoordinateChart>
        global_internal_coordinate_chart_;
    double global_internal_coordinate_length_scale_ =
        std::numeric_limits<double>::quiet_NaN();

    void setGlobalGeodesicReferencePath(const gpr::Coord& reference_path)
    {
        if (global_geodesic_reference_path_.rows() == reference_path.rows() &&
            global_geodesic_reference_path_.cols() == reference_path.cols() &&
            (global_geodesic_reference_path_.array() == reference_path.array())
                .all()) {
            return;
        }
        global_geodesic_reference_path_ = reference_path;
    }

    void recordTrainingMutation() noexcept
    {
        ++training_revision_;
    }

    static void materializeWithNoiseFloor(gpr::GaussianProcessRegression& model,
                                          const gpr::Observation& observations,
                                          double noise_floor_sigma2)
    {
        const auto floor_update = model.setExternalLikelihoodNoiseVarianceFloor(
            noise_floor_sigma2, observations);
        if (floor_update != gpr::GaussianProcessRegression::
                                LikelihoodNoiseVarianceUpdate::Rebuilt &&
            !model.refreshActivePosterior(observations)) {
            model.updateModelWithFullData(observations);
        }
    }

    [[nodiscard]] static double effectiveModelNoiseVariance(
        const gpr::GaussianProcessRegression* model, double floor_sigma2)
    {
        const double fitted_sigma2 =
            model != nullptr ? model->fittedLikelihoodNoiseVariance()
                             : std::numeric_limits<double>::quiet_NaN();
        const bool fitted_valid =
            std::isfinite(fitted_sigma2) && fitted_sigma2 > 0.0;
        const bool floor_valid =
            std::isfinite(floor_sigma2) && floor_sigma2 > 0.0;
        if (!floor_valid) return fitted_sigma2;
        if (!fitted_valid) return floor_sigma2;
        return std::max(fitted_sigma2, floor_sigma2);
    }

    [[nodiscard]] static bool surrogateInputsMatch(
        const Eigen::VectorXd& lhs_theta, double lhs_noise_sigma2,
        const Eigen::VectorXd& rhs_theta, double rhs_noise_sigma2)
    {
        if (lhs_theta.size() != rhs_theta.size()) return false;
        if (lhs_theta.size() > 0 &&
            !(lhs_theta.array() == rhs_theta.array()).all()) {
            return false;
        }
        const bool lhs_noise_valid =
            std::isfinite(lhs_noise_sigma2) && lhs_noise_sigma2 > 0.0;
        const bool rhs_noise_valid =
            std::isfinite(rhs_noise_sigma2) && rhs_noise_sigma2 > 0.0;
        if (lhs_noise_valid != rhs_noise_valid) return false;
        return !lhs_noise_valid || lhs_noise_sigma2 == rhs_noise_sigma2;
    }

    /// Rank-local view of the floor. Oracle evaluations are rank-owned, so
    /// this differs across ranks until ~refreshLikelihoodNoiseFloor~ reduces
    /// it; never read it directly from a materialise path.
    [[nodiscard]] double localLikelihoodNoiseFloorSigma2() const noexcept
    {
        if (likelihood_noise_floor_rms_ != nullptr) {
            const double rms = *likelihood_noise_floor_rms_;
            if (std::isfinite(rms) && rms > 0.0) return rms * rms;
        }
        // A deterministic oracle reports no noise, and a learned
        // likelihood noise then falls without bound: the resolution
        // floor d = l sqrt(noise / signal) / 2, with signal the physical
        // signal variance, collapses with it, every acquisition is
        // admitted, and the training set grows until the factorisation
        // dominates the run. The profile's own sigma2 is
        // the floor that survives: it is set from the force criterion
        // (see the GPRD_ZBL block in main_neb.cpp), so learning may raise
        // the noise above it but not lower it beneath the resolution the
        // problem asks for.
        const double profile_sigma2 = input_parameters.gp_sigma2.value;
        if (std::isfinite(profile_sigma2) && profile_sigma2 > 0.0)
            return profile_sigma2;
        return std::numeric_limits<double>::quiet_NaN();
    }

    /// Consensus floor, read-only. The reduction that produces it lives in
    /// ~refreshLikelihoodNoiseFloor~, which the caller runs where every rank
    /// participates. Keeping this accessor collective-free is a correctness
    /// requirement, not an optimisation: it is reached from
    /// ~ensureSingletonForImage~ and ~ensureSingletonForGlobal~, both of which
    /// return early on rank-local state (a missing per-image GP, an empty
    /// local observation set). A collective behind those returns desynchronises
    /// the rank collective sequence, and a later unrelated Allreduce then pairs
    /// mismatched counts and aborts with MPI_ERR_TRUNCATE.
    [[nodiscard]] double likelihoodNoiseFloorSigma2() const noexcept
    {
        return likelihood_noise_floor_sigma2_;
    }

    double likelihood_noise_floor_sigma2_ =
        std::numeric_limits<double>::quiet_NaN();

    AfterInitialise after_initialise_;
    int prior_observations_ = 0;
    LocalKernelSeed local_kernel_seed_{};

    int active_model_owner_ = -1;

    [[nodiscard]] bool activeModelIs(int owner) const noexcept
    {
        return active_model_owner_ == owner;
    }

    void markActiveModel(int owner) noexcept
    {
        active_model_owner_ = owner;
        if (owner >= 0 && owner < static_cast<int>(image_models.size())) {
            if (image_models[owner].gp()) {
                image_models[owner].gp()->claimActiveTrainingCholeskyFactor();
            }
        } else if (owner < 0) {
            gp.claimActiveTrainingCholeskyFactor();
        }
    }

    void parkActiveModelBeforeSwitch(int next_owner)
    {
        if (active_model_owner_ == next_owner) return;
        if (active_model_owner_ >= 0 &&
            active_model_owner_ < static_cast<int>(image_models.size())) {
            if (auto* active_gp = image_models[active_model_owner_].gp()) {
                (void)active_gp->parkTrainingCholeskyFactor();
            }
            return;
        }
        if (active_model_owner_ < 0) {
            (void)gp.parkTrainingCholeskyFactor();
        }
    }

public:
    /// Force-stop stencils measured by this search. A second search holds
    /// another cache, so a different potential at the same geometry is
    /// measured again.
    std::shared_ptr<ForceStopStencilCache> force_stop_stencil_cache;
};

}  // namespace neb
}  // namespace gpr

#endif  // GPR_NEB_SESSION_H_
