// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "BandStall.h"
#include "GPNEB.h"
#include "SubstrateFactor.h"
#include "VibrationalIndexGate.h"

#include "../auxiliary/ForceNorm.h"
#include "../auxiliary/PairDistanceDomain.h"
#include "../numerics/DecisionBand.h"
#include "../ml/PhaseTimers.h"
#include "IDPP.h"
#include "OCINEBController.h"
#include "OieOracleConsensus.h"
#include "gpr/potentials/OracleBatch.h"
#include "oie/AcquisitionPolicy.h"
#ifdef USE_RGMIN
#include "RgFireEngine.h"
#include "RgLbfgsEngine.h"
#endif
#include "RgsaddleBandEngine.h"
#include "RgsaddleClient.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#endif

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <deque>
#include <memory>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <tuple>
#include <utility>
#include <vector>

#include "../auxiliary/Distance.h"
#include "../auxiliary/MinImage.h"
#include "../auxiliary/MlflowFileStore.h"
#include "../auxiliary/PairCutoff.h"
#include "../dimer/Dimer.h"
#include "../optimization/SpectralTrustRegion.h"
#include "LocalGP.h"
#include "PairSplineModel.h"
#include "gpr/bo/ExpectedImprovement.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "gpr/ml/ObservationAcquisition.h"
#include "gpr/ml/ScaleFreeTrustRegion.h"
#include "gpr/ml/TrustRadius.h"
#include "gpr/ml/gp/StableBasis.h"
#include "gpr/optimization/LBFGS.h"
#include "structures/Structures.h"

namespace gpr {
namespace neb {

namespace {

// Optional quiet path for batch farms: when GPNEBConfig::verbose is false,
// diagnostic streams discard bytes without changing control flow.
class NebNullBuf final : public std::streambuf {
protected:
    int overflow(int ch) override
    {
        return traits_type::not_eof(ch);
    }
};

thread_local bool g_neb_log_verbose = true;

struct NebVerboseGuard {
    bool previous;
    explicit NebVerboseGuard(bool verbose) : previous(g_neb_log_verbose)
    {
        g_neb_log_verbose = verbose;
    }
    ~NebVerboseGuard()
    {
        g_neb_log_verbose = previous;
    }
};

std::ostream& neb_log()
{
    static NebNullBuf null_buf;
    static std::ostream null_stream(&null_buf);
    return g_neb_log_verbose ? std::cout : null_stream;
}

double adaptiveSo3CovalentRadius(int atomic_number)
{
    switch (atomic_number) {
        case 1:
            return 0.31;
        case 5:
            return 0.84;
        case 6:
            return 0.76;
        case 7:
            return 0.71;
        case 8:
            return 0.66;
        case 9:
            return 0.57;
        case 14:
            return 1.11;
        case 15:
            return 1.07;
        case 16:
            return 1.05;
        case 17:
            return 1.02;
        default:
            return 0.75;
    }
}

Eigen::Vector3d adaptiveSo3PositionAt(const Eigen::VectorXd& positions,
                                      int atom_index)
{
    return positions.segment<3>(3 * atom_index);
}

bool adaptiveSo3Bonded(const Eigen::VectorXd& positions,
                       const std::vector<int>& atomic_numbers, int i, int j)
{
    const double cutoff =
        1.28 *
        (adaptiveSo3CovalentRadius(atomic_numbers[static_cast<size_t>(i)]) +
         adaptiveSo3CovalentRadius(atomic_numbers[static_cast<size_t>(j)]));
    return (adaptiveSo3PositionAt(positions, i) -
            adaptiveSo3PositionAt(positions, j))
               .norm() <= cutoff;
}

bool frameHasNearLinearBondedTriplet(const Eigen::VectorXd& positions,
                                     const std::vector<int>& atomic_numbers,
                                     double min_angle_degrees)
{
    const int n_atoms = static_cast<int>(atomic_numbers.size());
    if (n_atoms < 3) return false;
    if (positions.size() != static_cast<Eigen::Index>(3 * n_atoms))
        return false;
    if (!positions.allFinite()) return false;
    if (!(min_angle_degrees > 0.0) || !std::isfinite(min_angle_degrees))
        return false;

    const double radians_to_degrees = 180.0 / std::acos(-1.0);
    for (int j = 0; j < n_atoms; ++j) {
        for (int i = 0; i < n_atoms; ++i) {
            if (i == j || !adaptiveSo3Bonded(positions, atomic_numbers, i, j))
                continue;
            for (int k = i + 1; k < n_atoms; ++k) {
                if (k == j ||
                    !adaptiveSo3Bonded(positions, atomic_numbers, k, j))
                    continue;
                const Eigen::Vector3d u = adaptiveSo3PositionAt(positions, i) -
                                          adaptiveSo3PositionAt(positions, j);
                const Eigen::Vector3d v = adaptiveSo3PositionAt(positions, k) -
                                          adaptiveSo3PositionAt(positions, j);
                const double denom = u.norm() * v.norm();
                if (!(denom > 0.0) || !std::isfinite(denom)) continue;
                const double cos_angle =
                    std::clamp(u.dot(v) / denom, -1.0, 1.0);
                const double angle_degrees =
                    std::acos(cos_angle) * radians_to_degrees;
                if (angle_degrees >= min_angle_degrees) return true;
            }
        }
    }
    return false;
}

}  // namespace

AdaptiveSo3Policy::AdaptiveSo3Policy(bool path_geometry_so3_sensitive)
    : path_geometry_so3_sensitive_(path_geometry_so3_sensitive)
{
}

bool AdaptiveSo3Policy::shouldUse(
    const NEBOracleEvaluationContext& context) const
{
    if (context.minimum_mode_search) return true;
    // TPE/PS-BAX posterior targets require force quality; exploratory
    // variance and first-unobserved targets do not. Keep those cheap probes
    // raw and reserve SO(3) averaging for posterior force acquisitions.
    if (context.posterior_acquisition && context.force_quality) return true;
    if (context.force_quality && context.rejected_position) return true;
    if (!path_geometry_so3_sensitive_) return false;
    if (!context.force_quality) return false;
    return context.current_chain_certificate || context.force_stencil;
}

bool AdaptiveSo3Policy::shouldUse(const NEBOracleEvaluationContext& context,
                                  double force_noise_rms,
                                  double force_tolerance) const
{
    const bool geometry_sensitive_certificate =
        path_geometry_so3_sensitive_ && context.force_quality &&
        (context.current_chain_certificate || context.force_stencil);
    if (geometry_sensitive_certificate) return true;

    const bool force_sensitive_evaluation =
        context.minimum_mode_search || context.posterior_acquisition ||
        (context.force_quality &&
         (context.rejected_position || context.current_chain_certificate ||
          context.force_stencil));
    if (!force_sensitive_evaluation) return false;

    const bool valid_force_tolerance =
        std::isfinite(force_tolerance) && force_tolerance > 0.0;
    if (!valid_force_tolerance) return shouldUse(context);
    if (!std::isfinite(force_noise_rms) || force_noise_rms <= 0.0) return true;
    return force_noise_rms > force_tolerance;
}

bool AdaptiveSo3Policy::endpointPathHasNearLinearBondedTriplet(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::vector<int>& atomic_numbers, double min_angle_degrees)
{
    return frameHasNearLinearBondedTriplet(reactant_positions, atomic_numbers,
                                           min_angle_degrees) ||
           frameHasNearLinearBondedTriplet(product_positions, atomic_numbers,
                                           min_angle_degrees);
}

double forceComponentRmsForNorm(double component_rms,
                                Eigen::Index degrees_of_freedom,
                                ConvergenceNormType norm) noexcept
{
    if (!(std::isfinite(component_rms) && component_rms >= 0.0) ||
        degrees_of_freedom <= 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    switch (norm) {
        case ConvergenceNormType::L2_NORM:
            return std::sqrt(static_cast<double>(degrees_of_freedom)) *
                   component_rms;
        case ConvergenceNormType::MAX_FORCE_ON_ATOM:
            return std::sqrt(static_cast<double>(
                       std::min<Eigen::Index>(degrees_of_freedom, 3))) *
                   component_rms;
        case ConvergenceNormType::LINF_NORM:
        default:
            return component_rms;
    }
}

OracleForceProgressTracker::OracleForceProgressTracker(int n_images)
    : previous_force_norm_(static_cast<std::size_t>(std::max(0, n_images)),
                           std::numeric_limits<double>::quiet_NaN())
{
}

std::optional<NEBOracleOptimizationOutcome> OracleForceProgressTracker::observe(
    int image_index, double force_norm)
{
    if (image_index < 0 ||
        image_index >= static_cast<int>(previous_force_norm_.size()) ||
        !(std::isfinite(force_norm) && force_norm >= 0.0)) {
        return std::nullopt;
    }
    double& previous =
        previous_force_norm_[static_cast<std::size_t>(image_index)];
    const double force_before = previous;
    previous = force_norm;
    if (!(std::isfinite(force_before) && force_before >= 0.0)) {
        return std::nullopt;
    }
    NEBOracleOptimizationOutcome outcome;
    outcome.image_index = image_index;
    outcome.force_before = force_before;
    outcome.force_after = force_norm;
    outcome.comparable_true_pes_forces = true;
    return outcome;
}

AdaptiveSo3SessionPolicy::AdaptiveSo3SessionPolicy(
    bool path_geometry_so3_sensitive, double component_force_tolerance,
    Eigen::Index degrees_of_freedom, ConvergenceNormType convergence_norm)
    : probe_policy_(path_geometry_so3_sensitive),
      component_force_tolerance_(component_force_tolerance),
      degrees_of_freedom_(degrees_of_freedom),
      convergence_norm_(convergence_norm)
{
}

void AdaptiveSo3SessionPolicy::setEvaluationContext(
    const NEBOracleEvaluationContext& context) noexcept
{
    current_context_image_.store(context.image_index,
                                 std::memory_order_release);
    if (averaged_session_.load(std::memory_order_acquire)) {
        evaluation_mode_.store(AdaptiveSo3EvaluationMode::Averaged,
                               std::memory_order_release);
        return;
    }
    if (progress_state_.load(std::memory_order_acquire) !=
        ProgressState::Probeable) {
        evaluation_mode_.store(AdaptiveSo3EvaluationMode::Raw,
                               std::memory_order_release);
        return;
    }
    evaluation_mode_.store(probe_policy_.shouldUse(context)
                               ? AdaptiveSo3EvaluationMode::ScatterProbe
                               : AdaptiveSo3EvaluationMode::Raw,
                           std::memory_order_release);
}

AdaptiveSo3EvaluationMode AdaptiveSo3SessionPolicy::evaluationMode()
    const noexcept
{
    return evaluation_mode_.load(std::memory_order_acquire);
}

void AdaptiveSo3SessionPolicy::observeForceComponentRms(
    double component_rms) noexcept
{
    if (evaluationMode() != AdaptiveSo3EvaluationMode::ScatterProbe ||
        averaged_session_.load(std::memory_order_acquire) ||
        !(std::isfinite(component_force_tolerance_) &&
          component_force_tolerance_ > 0.0)) {
        return;
    }
    const double force_noise = forceComponentRmsForNorm(
        component_rms, degrees_of_freedom_, convergence_norm_);
    if (!(std::isfinite(force_noise) &&
          force_noise > component_force_tolerance_)) {
        return;
    }
    trigger_force_noise_.store(force_noise, std::memory_order_release);
    const int image_index =
        current_context_image_.load(std::memory_order_acquire);
    if (image_index < 0) return;
    trigger_image_.store(image_index, std::memory_order_release);
    progress_state_.store(ProgressState::AwaitingOutcome,
                          std::memory_order_release);
    restart_requested_.store(false, std::memory_order_release);
    evaluation_mode_.store(AdaptiveSo3EvaluationMode::Raw,
                           std::memory_order_release);
}

void AdaptiveSo3SessionPolicy::observeOptimizationOutcome(
    const NEBOracleOptimizationOutcome& outcome) noexcept
{
    if (averaged_session_.load(std::memory_order_acquire)) return;

    const ProgressState state = progress_state_.load(std::memory_order_acquire);
    if (state == ProgressState::Probeable) return;

    const bool same_image =
        outcome.image_index >= 0 &&
        outcome.image_index == trigger_image_.load(std::memory_order_acquire);
    const double force_noise =
        trigger_force_noise_.load(std::memory_order_acquire);
    const double force_progress = outcome.force_before - outcome.force_after;
    const bool resolved_force_progress =
        same_image && outcome.comparable_true_pes_forces &&
        std::isfinite(force_progress) && force_progress > 0.0 &&
        (!(std::isfinite(force_noise) && force_noise > 0.0) ||
         force_progress > force_noise);
    const bool productive = outcome.converged ||
                            outcome.certified_lower_saddle ||
                            resolved_force_progress;
    if (productive) {
        progress_state_.store(ProgressState::RawLease,
                              std::memory_order_release);
        restart_requested_.store(false, std::memory_order_release);
        evaluation_mode_.store(AdaptiveSo3EvaluationMode::Raw,
                               std::memory_order_release);
        return;
    }

    if (!same_image || !outcome.comparable_true_pes_forces) return;
    if (state == ProgressState::RawLease) {
        progress_state_.store(ProgressState::Probeable,
                              std::memory_order_release);
        restart_requested_.store(false, std::memory_order_release);
        evaluation_mode_.store(AdaptiveSo3EvaluationMode::ScatterProbe,
                               std::memory_order_release);
        trigger_image_.store(-1, std::memory_order_release);
        return;
    }
    restart_requested_.store(true, std::memory_order_release);
}

bool AdaptiveSo3SessionPolicy::restartRequested() const noexcept
{
    return restart_requested_.load(std::memory_order_acquire);
}

double AdaptiveSo3SessionPolicy::triggerForceNoise() const noexcept
{
    return trigger_force_noise_.load(std::memory_order_acquire);
}

void AdaptiveSo3SessionPolicy::beginAveragedSession() noexcept
{
    averaged_session_.store(true, std::memory_order_release);
    progress_state_.store(ProgressState::Probeable, std::memory_order_release);
    evaluation_mode_.store(AdaptiveSo3EvaluationMode::Averaged,
                           std::memory_order_release);
    restart_requested_.store(false, std::memory_order_release);
    current_context_image_.store(-1, std::memory_order_release);
    trigger_image_.store(-1, std::memory_order_release);
}

bool AdaptiveSo3SessionPolicy::averagedSession() const noexcept
{
    return averaged_session_.load(std::memory_order_acquire);
}

bool oracleContextRequestsAdaptiveSo3(const NEBOracleEvaluationContext& context)
{
    return AdaptiveSo3Policy(true).shouldUse(context);
}

namespace detail {

std::vector<Eigen::Index> selectLocalPolishDofs(
    const Eigen::VectorXd& initial, const Eigen::VectorXd& final_state,
    double fraction, double radius)
{
    std::vector<Eigen::Index> dofs;
    if (initial.size() != final_state.size() || initial.size() == 0)
        return dofs;
    const Eigen::Index per = (initial.size() % 3 == 0) ? 3 : 1;
    const Eigen::Index groups = initial.size() / per;
    const Eigen::VectorXd delta = final_state - initial;
    std::vector<double> motion(static_cast<std::size_t>(groups), 0.0);
    double largest = 0.0;
    for (Eigen::Index g = 0; g < groups; ++g) {
        motion[static_cast<std::size_t>(g)] =
            delta.segment(g * per, per).norm();
        largest = std::max(largest, motion[static_cast<std::size_t>(g)]);
    }
    std::vector<char> picked(static_cast<std::size_t>(groups), 0);
    if (largest > 0.0 && std::isfinite(largest)) {
        const double floor = std::clamp(fraction, 0.0, 1.0) * largest;
        for (Eigen::Index g = 0; g < groups; ++g)
            picked[static_cast<std::size_t>(g)] =
                motion[static_cast<std::size_t>(g)] >= floor &&
                motion[static_cast<std::size_t>(g)] > 0.0;
    } else {
        // A band without endpoint motion polishes every coordinate.
        std::fill(picked.begin(), picked.end(), 1);
    }
    if (radius > 0.0 && per == 3) {
        std::vector<char> grown = picked;
        for (Eigen::Index g = 0; g < groups; ++g) {
            if (!picked[static_cast<std::size_t>(g)]) continue;
            for (Eigen::Index h = 0; h < groups; ++h) {
                if (grown[static_cast<std::size_t>(h)]) continue;
                const double distance =
                    (initial.segment(g * 3, 3) - initial.segment(h * 3, 3))
                        .norm();
                if (distance <= radius) grown[static_cast<std::size_t>(h)] = 1;
            }
        }
        picked.swap(grown);
    }
    for (Eigen::Index g = 0; g < groups; ++g) {
        if (!picked[static_cast<std::size_t>(g)]) continue;
        for (Eigen::Index k = 0; k < per; ++k)
            dofs.push_back(g * per + k);
    }
    return dofs;
}

/// Resident set size of this process in MB (Linux /proc; 0 elsewhere), for
/// the outer-iteration log: where a long run's memory goes.
inline double residentSetMegabytes()
{
    std::ifstream statm("/proc/self/statm");
    long pages = 0, resident = 0;
    if (!(statm >> pages >> resident)) return 0.0;
    const long page = sysconf(_SC_PAGESIZE);
    return static_cast<double>(resident) * static_cast<double>(page) /
           (1024.0 * 1024.0);
}

OieFixedImageLease resolveOieFixedImageLease(const GPNEBConfig& config,
                                             const NEBPath& path,
                                             int ci_image_idx, int outer_iter)
{
    OieFixedImageLease lease;
    if (config.oie_fixed_image_lease) {
        lease = config.oie_fixed_image_lease(path, ci_image_idx, outer_iter);
    } else if (config.oie_fixed_image) {
        lease.image_index =
            config.oie_fixed_image(path, ci_image_idx, outer_iter);
    }
    if (lease.image_index <= 0 || lease.image_index >= path.numImages() - 1) {
        return {};
    }
    return lease;
}

OieFixedImageLease arbitrateOieRecoveryBandOwnership(
    OieFixedImageLease local_recovery_lease, int ci_idx,
    int adjacent_recovery_ci_idx, int adjacent_recovery_target_idx)
{
    const bool adjacent_recovery_owns_band =
        ci_idx > 0 && adjacent_recovery_ci_idx == ci_idx &&
        (adjacent_recovery_target_idx == ci_idx - 1 ||
         adjacent_recovery_target_idx == ci_idx + 1);
    return adjacent_recovery_owns_band ? OieFixedImageLease{}
                                       : local_recovery_lease;
}

void OieRecoveryStencilAnchor::clear()
{
    owner_image_ = -1;
    positions_.clear();
    committed_handoff_pending_ = false;
    release_after_restore_ = false;
}

bool OieRecoveryStencilAnchor::update(const NEBPath& path,
                                      const OieFixedImageLease& lease)
{
    const bool valid_lease = lease.model_growth_required &&
                             lease.image_index > 0 &&
                             lease.image_index < path.numImages() - 1;
    if (!valid_lease) {
        if (active() &&
            (committed_handoff_pending_ || release_after_restore_)) {
            const bool changed = !release_after_restore_;
            committed_handoff_pending_ = false;
            release_after_restore_ = true;
            return changed;
        }
        const bool changed = active();
        clear();
        return changed;
    }
    if (owner_image_ == lease.image_index && positions_.size() == 3) {
        return false;
    }

    std::vector<Eigen::VectorXd> positions;
    positions.reserve(3);
    for (int image = lease.image_index - 1; image <= lease.image_index + 1;
         ++image) {
        const Eigen::VectorXd& image_positions = path.image(image).positions;
        if (image_positions.size() == 0 || !image_positions.allFinite()) {
            const bool changed = active();
            clear();
            return changed;
        }
        positions.push_back(image_positions);
    }
    owner_image_ = lease.image_index;
    positions_ = std::move(positions);
    committed_handoff_pending_ = false;
    release_after_restore_ = false;
    return true;
}

bool OieRecoveryStencilAnchor::reanchor(const NEBPath& path,
                                        const OieFixedImageLease& lease)
{
    clear();
    const bool changed = update(path, lease);
    committed_handoff_pending_ = active();
    return changed;
}

bool OieRecoveryStencilAnchor::restore(NEBPath& path)
{
    if (!active() || positions_.size() != 3 || owner_image_ <= 0 ||
        owner_image_ >= path.numImages() - 1) {
        if (release_after_restore_) clear();
        return false;
    }
    for (int image = owner_image_ - 1; image <= owner_image_ + 1; ++image) {
        const Eigen::VectorXd& anchored =
            positions_[static_cast<std::size_t>(image - owner_image_ + 1)];
        if (anchored.size() != path.image(image).positions.size()) {
            if (release_after_restore_) clear();
            return false;
        }
    }
    for (int image = owner_image_ - 1; image <= owner_image_ + 1; ++image) {
        path.image(image).positions =
            positions_[static_cast<std::size_t>(image - owner_image_ + 1)];
        if (image > 0 && image < path.numImages() - 1) {
            path.image(image).evaluated = false;
        }
    }
    if (release_after_restore_) clear();
    return true;
}

void OieRecoveryStencilAnchor::applyActiveImageMask(
    std::vector<char>& active_images, int n_images) const
{
    if (!active() || n_images <= 2 || owner_image_ >= n_images - 1) return;
    if (active_images.empty()) {
        active_images.assign(static_cast<std::size_t>(n_images), 1);
    }
    if (active_images.size() != static_cast<std::size_t>(n_images)) return;
    for (int image = owner_image_ - 1; image <= owner_image_ + 1; ++image) {
        if (image > 0 && image < n_images - 1) {
            active_images[static_cast<std::size_t>(image)] = 0;
        }
    }
}

bool OieRecoveryGrowthTrial::improvesForce() const noexcept
{
    return std::isfinite(source_force) && std::isfinite(trial_force) &&
           trial_force < source_force;
}

std::optional<OieRecoveryGrowthTrial> makeOieRecoveryGrowthTrial(
    const NEBPath& path, int image_index, const Eigen::VectorXd& positions,
    double energy, const Eigen::VectorXd& gradient)
{
    if (image_index <= 0 || image_index >= path.numImages() - 1 ||
        positions.size() != path.image(image_index).positions.size() ||
        gradient.size() != positions.size() || !positions.allFinite() ||
        !gradient.allFinite() || !std::isfinite(energy) ||
        positionsCoincide(positions, path.image(image_index).positions)) {
        return std::nullopt;
    }

    NEBPath source = path;
    source.computeNEBForces();
    NEBPath candidate = path;
    candidate.image(image_index).positions = positions;
    candidate.image(image_index).energy = energy;
    candidate.image(image_index).gradient = gradient;
    candidate.image(image_index).evaluated = true;
    candidate.computeNEBForces();

    const double source_force = source.nebForceMagnitude(image_index);
    const double trial_force = candidate.nebForceMagnitude(image_index);
    if (!std::isfinite(source_force) || !std::isfinite(trial_force)) {
        return std::nullopt;
    }

    OieRecoveryGrowthTrial trial;
    trial.image_index = image_index;
    trial.source_stencil_positions.reserve(3);
    for (int image = image_index - 1; image <= image_index + 1; ++image) {
        trial.source_stencil_positions.push_back(path.image(image).positions);
    }
    trial.positions = positions;
    trial.energy = energy;
    trial.gradient = gradient;
    trial.source_force_vector = source.nebForce(image_index);
    trial.trial_force_vector = candidate.nebForce(image_index);
    trial.source_force = source_force;
    trial.trial_force = trial_force;
    return trial;
}

bool commitOieRecoveryGrowthTrial(NEBPath& path,
                                  const OieRecoveryGrowthTrial& trial)
{
    if (!trial.improvesForce() || trial.image_index <= 0 ||
        trial.image_index >= path.numImages() - 1 ||
        trial.source_stencil_positions.size() != 3 ||
        trial.positions.size() !=
            path.image(trial.image_index).positions.size() ||
        trial.gradient.size() != trial.positions.size()) {
        return false;
    }
    for (int image = trial.image_index - 1; image <= trial.image_index + 1;
         ++image) {
        if (!positionsCoincide(
                path.image(image).positions,
                trial.source_stencil_positions[static_cast<std::size_t>(
                    image - trial.image_index + 1)])) {
            return false;
        }
    }

    NEBPath source = path;
    source.computeNEBForces();
    NEBPath candidate = path;
    candidate.image(trial.image_index).positions = trial.positions;
    candidate.image(trial.image_index).energy = trial.energy;
    candidate.image(trial.image_index).gradient = trial.gradient;
    candidate.image(trial.image_index).evaluated = true;
    candidate.computeNEBForces();
    if (!(candidate.nebForceMagnitude(trial.image_index) <
          source.nebForceMagnitude(trial.image_index))) {
        return false;
    }

    path.image(trial.image_index).positions = trial.positions;
    path.image(trial.image_index).energy = trial.energy;
    path.image(trial.image_index).gradient = trial.gradient;
    path.image(trial.image_index).evaluated = true;
    path.computeNEBForces();
    return true;
}

int resolveOieFixedImage(const GPNEBConfig& config, const NEBPath& path,
                         int ci_image_idx, int outer_iter)
{
    return resolveOieFixedImageLease(config, path, ci_image_idx, outer_iter)
        .image_index;
}

int resolveOieLocalRecoveryImage(int fixed_image, int ci_candidate_idx,
                                 bool ci_candidate_posterior_confident)
{
    return fixed_image > 0 && fixed_image == ci_candidate_idx &&
                   ci_candidate_posterior_confident
               ? fixed_image
               : -1;
}

bool oieLocalRecoveryOwnsReplaceableWork(
    int n_images, int local_recovery_image,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current)
{
    if (local_recovery_image <= 0 || local_recovery_image >= n_images - 1) {
        return false;
    }
    const auto has_current_data =
        [local_recovery_image](const std::vector<char>& mask) {
            return local_recovery_image < static_cast<int>(mask.size()) &&
                   mask[static_cast<std::size_t>(local_recovery_image)] != 0;
        };
    return has_current_data(image_evaluated) ||
           has_current_data(image_observed_current);
}

bool oieLocalRecoverySuppressesReplaceableWork(
    bool local_recovery_owns_replaceable_work,
    bool allow_replaceable_acquisition)
{
    return local_recovery_owns_replaceable_work &&
           !allow_replaceable_acquisition;
}

bool shouldAcquireOieOwnerModelGrowth(bool model_growth_required)
{
    return model_growth_required;
}

int selectOieRecoveryCandidateCertificateImage(
    int n_images, int recovery_owner, bool model_growth_required,
    int candidate_image, bool candidate_handover_certified)
{
    const auto interior = [n_images](int image) {
        return image > 0 && image < n_images - 1;
    };
    return model_growth_required && interior(recovery_owner) &&
                   interior(candidate_image) &&
                   candidate_image != recovery_owner &&
                   !candidate_handover_certified
               ? candidate_image
               : -1;
}

bool shouldDeferOieFixedPointRecovery(bool local_recovery_owns_replaceable_work,
                                      bool oracle_target_selected)
{
    return local_recovery_owns_replaceable_work && !oracle_target_selected;
}

void OieFixedPointHistory::observeTraining(Eigen::Index row_count,
                                           std::uint64_t revision)
{
    if (row_count != row_count_ || revision != revision_) {
        resolutions.clear();
        mmf_grants.clear();
    }
    row_count_ = row_count;
    revision_ = revision;
}

bool posteriorVarianceExceedsTolerance(double max_variance, double threshold)
{
    return threshold > 0.0 && std::isfinite(threshold) && max_variance > 0.0 &&
           std::isfinite(max_variance) && max_variance > threshold;
}

bool posteriorVarianceConverged(double max_variance, double threshold)
{
    if (!(threshold > 0.0) || !std::isfinite(threshold)) return true;
    return max_variance >= 0.0 && std::isfinite(max_variance) &&
           max_variance <= threshold;
}

/// Is the band's posterior resolved, judged so that the answer does not
/// depend on how many images the band has?
///
/// The absolute test above compares the worst image's variance against
/// unc_convergence * magnSigma2. That ratio is scale-free, which is
/// right, but the BAR IS FIXED while the design density is not: the
/// initial design places a point at every image, so a longer band starts
/// denser, its posterior variance is smaller everywhere, and the same bar
/// is cleared by a model that has learned no more. Measured on
/// baker_14_vinyl_alcohol at nimages 18, that stalls acquisition after
/// about five points and reports a barrier of 3.9125 against a classical
/// 2.96286; the same configuration acquiring normally reaches 2.95314.
///
/// The companion test asks a density-free question instead -- is the
/// worst image much worse than the typical one? A band that is genuinely
/// resolved is uniformly resolved, so its spread is small whatever its
/// length, while a band with one badly-known region shows that region
/// however many images surround it.
///
/// Both must hold. Requiring both can only make the gate acquire MORE
/// than the absolute test alone, so a configuration that works today
/// cannot be made worse by it.
bool posteriorVarianceResolvedAcrossBand(double max_variance,
                                         double median_variance,
                                         double threshold, double spread_factor)
{
    if (!posteriorVarianceConverged(max_variance, threshold)) return false;
    if (!(spread_factor > 0.0) || !std::isfinite(spread_factor)) return true;
    if (!(median_variance > 0.0) || !std::isfinite(median_variance)) {
        // No usable typical value: the absolute test is all there is.
        return true;
    }
    return max_variance <= spread_factor * median_variance;
}

/// Median of the per-image posterior variances, as the "typical image"
/// the spread test needs. Median rather than mean because one badly-known
/// image is exactly the case being detected and must not move the
/// reference it is compared against.
double medianPositive(std::vector<double> values)
{
    values.erase(std::remove_if(
                     values.begin(), values.end(),
                     [](double v) { return !(v > 0.0) || !std::isfinite(v); }),
                 values.end());
    if (values.empty()) return -1.0;
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    return values[mid];
}

OieBandPosteriorReadiness assessOieBandPosteriorReadiness(
    const std::vector<ObservationVariance>& per_image_variance,
    double energy_variance_threshold, double force_tolerance,
    double likelihood_noise_variance,
    const std::vector<char>& image_observed_current)
{
    OieBandPosteriorReadiness readiness;
    readiness.per_image_deficit.assign(per_image_variance.size(), 0.0);
    if (per_image_variance.size() <= 2) return readiness;

    const bool assess_energy = energy_variance_threshold > 0.0 &&
                               std::isfinite(energy_variance_threshold);
    const double force_tolerance_variance =
        force_tolerance > 0.0 && std::isfinite(force_tolerance)
            ? force_tolerance * force_tolerance
            : 0.0;
    const double noise_variance =
        likelihood_noise_variance > 0.0 &&
                std::isfinite(likelihood_noise_variance)
            ? likelihood_noise_variance
            : 0.0;

    double best_unobserved_deficit = 1.0;
    for (std::size_t i = 1; i + 1 < per_image_variance.size(); ++i) {
        const ObservationVariance& variance = per_image_variance[i];
        const bool observed =
            i < image_observed_current.size() && image_observed_current[i] != 0;
        const double energy_variance =
            sanitizePosteriorVariance(variance.energy);
        const double energy_ratio =
            assess_energy ? energy_variance / energy_variance_threshold : 0.0;
        readiness.max_energy_ratio =
            std::max(readiness.max_energy_ratio, energy_ratio);

        // The trace sums the posterior force variance over every
        // coordinate of the image, so its ceiling is the per-coordinate
        // bound times the coordinate count: the force is resolved when
        // its posterior standard deviation per coordinate sits under the
        // convergence force (or the oracle noise, whichever is larger).
        // A ceiling of tol^2 alone against the trace is a factor of the
        // coordinate count too strict, and with a fixed nugget the band
        // measured one image per outer until every image was known to a
        // fraction of the tolerance (irc 25_hcnh2: 401 calls, CI at 0.02).
        const double force_variance =
            observationGradientVarianceTrace(variance);
        const double force_variance_ceiling =
            static_cast<double>(variance.gradient.size()) *
            std::max(force_tolerance_variance, noise_variance);
        const double force_ratio = force_variance_ceiling > 0.0
                                       ? force_variance / force_variance_ceiling
                                       : 0.0;
        readiness.max_force_ratio =
            std::max(readiness.max_force_ratio, force_ratio);

        const double deficit = std::max(energy_ratio, force_ratio);
        readiness.per_image_deficit[i] = deficit;
        // Joint training rows exhaust local information. Residual variance on
        // those rows (LOO calibration, dual prior remainder) is diagnostic
        // only: it must not block readiness or re-select the same geometry.
        if (observed) continue;

        readiness.energy_resolved =
            readiness.energy_resolved && energy_ratio <= 1.0;
        readiness.force_resolved =
            readiness.force_resolved && force_ratio <= 1.0;
        if (deficit > best_unobserved_deficit) {
            best_unobserved_deficit = deficit;
            readiness.acquisition_image = static_cast<int>(i);
        }
    }
    return readiness;
}

int selectOieInnerProposalAcquisitionImage(
    const OieBandPosteriorReadiness& readiness) noexcept
{
    return !readiness.resolved() && readiness.acquisition_image > 0
               ? readiness.acquisition_image
               : -1;
}

double effectivePosteriorVarianceThreshold(
    const GPNEBConfig& config, std::optional<double> signal_variance)
{
    const double base = config.unc_convergence;
    if (!(base > 0.0) || !std::isfinite(base)) return base;
    if (!signal_variance.has_value()) return base;
    const double signal = *signal_variance;
    if (!(signal > 0.0) || !std::isfinite(signal)) return base;
    return base * signal;
}

double effectiveModelNoiseTolerance(const GPNEBConfig& config)
{
    const double requested_tol = config.conv_tol;
    if (!(std::isfinite(requested_tol) && requested_tol >= 0.0)) {
        return requested_tol;
    }
    double noise_floor = 0.0;
    if (config.oracle_force_noise_rms &&
        std::isfinite(*config.oracle_force_noise_rms) &&
        *config.oracle_force_noise_rms > 0.0) {
        noise_floor = *config.oracle_force_noise_rms;
    }
    // The requested force criterion and force RMS are independent resolution
    // scales, so their Gaussian convolution is a quadrature smear. Energy RMS
    // remains in the likelihood covariance and is not converted with a
    // numerical optimizer displacement.
    return noise_floor > 0.0 ? std::hypot(requested_tol, noise_floor)
                             : requested_tol;
}

double forwardBarrierEnergy(const NEBPath& path, int saddle_image)
{
    return path.image(saddle_image).energy - path.image(0).energy;
}

void throwIfOracleSessionRestartRequested(
    const std::function<bool()>& restart_requested)
{
    bool requested = restart_requested && restart_requested();
#ifdef GPR_HAVE_MPI
    int mpi_up = 0;
    MPI_Initialized(&mpi_up);
    if (mpi_up) {
        const int local = requested ? 1 : 0;
        int global = 0;
        MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        requested = global != 0;
    }
#endif
    if (requested) throw OracleSessionRestartRequested{};
}

bool publishOracleSessionPathCheckpoint(const GPNEBConfig& config,
                                        const NEBPath& path,
                                        int focal_image_index)
{
    if (!config.oracle_session_path_checkpoint || path.numImages() < 2) {
        return false;
    }
    const Eigen::Index coordinates = path.image(0).positions.size();
    if (coordinates <= 0) return false;
    NEBOracleSessionCheckpoint checkpoint;
    checkpoint.positions.resize(path.numImages(), coordinates);
    for (int i = 0; i < path.numImages(); ++i) {
        if (path.image(i).positions.size() != coordinates ||
            !path.image(i).positions.allFinite()) {
            return false;
        }
        checkpoint.positions.row(i) = path.image(i).positions.transpose();
    }
    if (focal_image_index <= 0 || focal_image_index >= path.numImages() - 1) {
        focal_image_index = climbingStopImage(path);
    }
    checkpoint.focal_image_index = focal_image_index;
    config.oracle_session_path_checkpoint(checkpoint);
    return true;
}

bool modelNoiseRaisesConvergenceTolerance(const GPNEBConfig& config)
{
    const double tol = effectiveModelNoiseTolerance(config);
    return std::isfinite(config.conv_tol) && std::isfinite(tol) &&
           tol > config.conv_tol;
}

const double* oracleEnergyNoiseRmsPtr(const GPNEBConfig& config) noexcept
{
    return config.oracle_energy_noise_rms != nullptr
               ? config.oracle_energy_noise_rms
               : config.oracle_noise_rms;
}

GPNEBConvergenceStatus convergenceStatusForCurrentTolerance(
    const GPNEBConfig& config)
{
    return modelNoiseRaisesConvergenceTolerance(config)
               ? GPNEBConvergenceStatus::ModelNoiseFloor
               : GPNEBConvergenceStatus::ForceTolerance;
}

// Median EMD pairwise distance over the training set, the anchor for the
// scale-free trust radius. dist_emd builds the full n x n EMD matrix between
// the training rows and themselves; the strict-upper-triangle median is the
// system-size-adaptive spread the radius scales with. EMD is positively
// homogeneous of degree 1 in the coordinate differences, so the median EMD
// scales linearly with the system, mirroring the Euclidean property the
// ScaleFreeTrustRegion derivation relies on. Returns 0 when fewer than two
// rows or the backend yields no usable pairwise entry.
double emdMedianPairwiseDistance(const gpr::Coord& R_train,
                                 const gpr::AtomsConfiguration& atoms_config)
{
    const Eigen::Index n = R_train.rows();
    if (n < 2) return 0.0;
    gpr::FieldMatrixd pair;
    aux::Distance distance;
    distance.dist_emd(R_train, R_train, atoms_config, pair);
    if (pair.rows() != n || pair.cols() != n) return 0.0;
    std::vector<double> vals;
    vals.reserve(static_cast<std::size_t>(n) * (n - 1) / 2);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i + 1; j < n; ++j) {
            const double d = pair(i, j);
            if (std::isfinite(d) && d > 0.0) vals.push_back(d);
        }
    }
    if (vals.empty()) return 0.0;
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double median = vals[mid];
    if (vals.size() % 2 == 0) {
        const double lo = *std::max_element(vals.begin(), vals.begin() + mid);
        median = 0.5 * (lo + median);
    }
    return median;
}

double sanitizePosteriorVariance(double variance)
{
    // Preserve +Inf as maximally uncertain. A raw NaN stays NaN so
    // posteriorVarianceConverged rejects it. Negative finite artifacts
    // and -Inf clamp to 0.
    if (std::isnan(variance)) return variance;
    if (std::isinf(variance) && variance > 0.0) return variance;
    return variance > 0.0 ? variance : 0.0;
}

bool posteriorVarianceWithinNoiseFloor(double variance, double noise_variance)
{
    if (!(noise_variance > 0.0) || !std::isfinite(noise_variance)) {
        return true;
    }
    if (variance < 0.0 && std::isfinite(variance)) {
        variance = 0.0;
    }
    // A variance one last bit above the likelihood floor is still the
    // floor. Acquiring it does not change a certificate.
    return variance >= 0.0 && std::isfinite(variance) &&
           gpr::numerics::withinThreshold(variance, noise_variance);
}

bool chainPosteriorVarianceWithinNoiseFloor(
    const std::vector<double>& posterior_energy_variance, int n_images,
    double noise_variance)
{
    if (!(noise_variance > 0.0) || !std::isfinite(noise_variance)) {
        return true;
    }
    if (n_images <= 2) return true;
    if (static_cast<int>(posterior_energy_variance.size()) < n_images) {
        return false;
    }
    for (int i = 1; i < n_images - 1; ++i) {
        if (!posteriorVarianceWithinNoiseFloor(posterior_energy_variance[i],
                                               noise_variance)) {
            return false;
        }
    }
    return true;
}

double oieTerminalSweepReferenceForce(double pre_oracle_relaxed_force,
                                      double post_oracle_force,
                                      bool has_true_force_eval)
{
    return has_true_force_eval && std::isfinite(post_oracle_force)
               ? post_oracle_force
               : pre_oracle_relaxed_force;
}

bool oieCiPosteriorForceCertificate(bool ci_active, double current_ci_force,
                                    double ci_variance, double conv_tol,
                                    double variance_threshold)
{
    return ci_active && std::isfinite(conv_tol) && conv_tol >= 0.0 &&
           std::isfinite(current_ci_force) && current_ci_force < conv_tol &&
           posteriorVarianceConverged(ci_variance, variance_threshold);
}

double imspeRelativeGain(double selected_score, double chain_trace)
{
    if (!(selected_score >= 0.0) || !std::isfinite(selected_score)) {
        return std::numeric_limits<double>::infinity();
    }
    if (!(chain_trace > 0.0) || !std::isfinite(chain_trace)) {
        return std::numeric_limits<double>::infinity();
    }
    return selected_score / chain_trace;
}

double oracleBatchForceResolution(const gpr::Observation& acquired,
                                  ConvergenceNormType force_norm,
                                  double force_tolerance)
{
    if (acquired.R.rows() == 0 || acquired.G.rows() != acquired.R.rows() ||
        acquired.G.cols() != acquired.R.cols() ||
        !(std::isfinite(force_tolerance) && force_tolerance > 0.0))
        return std::numeric_limits<double>::quiet_NaN();
    double resolution = std::numeric_limits<double>::infinity();
    for (Eigen::Index row = 0; row < acquired.G.rows(); ++row) {
        const double force = gpr::forceNorm(acquired.G.row(row), force_norm);
        if (!std::isfinite(force))
            return std::numeric_limits<double>::quiet_NaN();
        // The smallest row budget prevents one large force from masking
        // an unresolved force on another configuration in the batch.
        resolution = std::min(resolution, std::max(force, force_tolerance));
    }
    return resolution;
}

bool shouldUseFixedThetaRefreshFromImspe(
    const GPNEBConfig& config, AcquisitionType acquisition,
    double selected_score, double chain_trace, bool reinit_hyperparams,
    bool frozen_sweep, bool rejected_proposal, bool oracle_updates_current_path)
{
    if (!(config.imspe_refit_skip_relative_tol > 0.0) ||
        !std::isfinite(config.imspe_refit_skip_relative_tol)) {
        return false;
    }
    if (acquisition != AcquisitionType::IMSPE) return false;
    if (reinit_hyperparams || frozen_sweep || rejected_proposal) return false;
    if (!oracle_updates_current_path) return false;
    const double relative_gain = imspeRelativeGain(selected_score, chain_trace);
    return std::isfinite(relative_gain) &&
           relative_gain < config.imspe_refit_skip_relative_tol;
}

bool shouldUseFixedThetaRefreshAfterAcquisition(
    const GPNEBConfig& config, AcquisitionType acquisition,
    double selected_imspe_score, double imspe_chain_trace,
    bool reinit_hyperparams, bool frozen_sweep, bool rejected_proposal,
    bool oracle_updates_current_path)
{
    if (reinit_hyperparams || frozen_sweep || rejected_proposal ||
        !oracle_updates_current_path) {
        return false;
    }
    if (acquisition == AcquisitionType::TPE) return true;
    return shouldUseFixedThetaRefreshFromImspe(
        config, acquisition, selected_imspe_score, imspe_chain_trace,
        reinit_hyperparams, frozen_sweep, rejected_proposal,
        oracle_updates_current_path);
}

bool shouldUseFixedThetaRefreshForOracleBatch(
    const GPNEBConfig& config, AcquisitionType acquisition,
    std::size_t oracle_batch_size, double selected_imspe_score,
    double imspe_chain_trace, bool reinit_hyperparams, bool frozen_sweep,
    bool rejected_proposal, bool oracle_updates_current_path,
    bool model_boundary_evidence, bool recovery_model_growth)
{
    if (oracle_batch_size == 0) return false;
    if (model_boundary_evidence) return false;
    if (recovery_model_growth) {
        return oracle_batch_size == 1 && !frozen_sweep;
    }
    if (oracle_batch_size > 1 && acquisition != AcquisitionType::TPE) {
        return false;
    }
    return shouldUseFixedThetaRefreshAfterAcquisition(
        config, acquisition, selected_imspe_score, imspe_chain_trace,
        reinit_hyperparams, frozen_sweep, rejected_proposal,
        oracle_updates_current_path);
}

bool shouldRunOciMmfHookOnCurrentTrueCi(
    bool ci_active, int hook_ci_idx, int oracle_idx,
    bool oracle_updates_current_path, int n_images, bool hook_ci_evaluated,
    int max_force_idx, double ci_force, double max_band_force, double conv_tol,
    double max_chain_energy_variance, double posterior_variance_threshold,
    double inner_unc_relative, bool controller_requests_handoff,
    bool adjacent_mep_certificate_failed)
{
    if (!ci_active) return false;
    if (hook_ci_idx <= 0 || hook_ci_idx >= n_images - 1) return false;
    if (adjacent_mep_certificate_failed) return false;
    // The climbing image's true force is already the final tolerance. The
    // band returns that geometry; another dimer burst would buy forces the
    // search has finished with.
    if (std::isfinite(ci_force) && std::isfinite(conv_tol) && conv_tol > 0.0 &&
        ci_force < conv_tol)
        return false;
    if (controller_requests_handoff) return true;
    const bool oracle_in_ci_stencil =
        oracle_idx >= hook_ci_idx - 1 && oracle_idx <= hook_ci_idx + 1;
    const bool current_true_ci_stencil =
        oracle_updates_current_path && oracle_in_ci_stencil;
    // Acquisition-idle freeze: the picker returned no target while true force
    // remains above problem tolerance. Check this before the evaluated-flag
    // gate because freeze loops can clear image.evaluated while still carrying
    // a residual force; the dimer re-oracles the CI geometry. Do not fire
    // while acquisition is still active.
    const bool acquisition_idle = (oracle_idx < 0);
    if (acquisition_idle && std::isfinite(max_band_force) &&
        std::isfinite(conv_tol) && conv_tol > 0.0 &&
        max_band_force > conv_tol) {
        return true;
    }
    const bool acquisition_exhausted = detail::isBandInformationExhaustedForMmf(
        max_chain_energy_variance, /*likelihood_noise_variance=*/0.0,
        posterior_variance_threshold, inner_unc_relative);
    if (acquisition_exhausted && std::isfinite(max_band_force) &&
        std::isfinite(conv_tol) && conv_tol > 0.0 &&
        max_band_force > conv_tol) {
        return true;
    }
    // Classical OCI: burst when the force residual lives on the CI stencil.
    const bool max_force_in_ci_stencil =
        max_force_idx >= hook_ci_idx - 1 && max_force_idx <= hook_ci_idx + 1;
    if (max_force_in_ci_stencil &&
        (hook_ci_evaluated || current_true_ci_stencil)) {
        return true;
    }
    if (!hook_ci_evaluated) return false;
    // CI-quiet / band-loud (Henkelman CI-NEB + eOn OCINEB): a true saddle has
    // vanishing projected force on the climbing image; residual force on other
    // images is a spring/band defect. Refining the CI with the dimer targets
    // the geometrically relevant image instead of a spring-dominated neighbor.
    if (std::isfinite(ci_force) && std::isfinite(max_band_force) &&
        std::isfinite(conv_tol) && conv_tol > 0.0 && ci_force < conv_tol &&
        max_band_force > conv_tol) {
        return true;
    }
    const bool relative_ci_residual =
        std::isfinite(ci_force) && std::isfinite(max_band_force) &&
        std::isfinite(conv_tol) && conv_tol > 0.0 &&
        std::isfinite(inner_unc_relative) && inner_unc_relative > 0.0 &&
        ci_force > conv_tol && max_band_force > conv_tol &&
        ci_force <= inner_unc_relative * max_band_force;
    if (relative_ci_residual) {
        return true;
    }
    // OIE-quiet CI residual while whole-band max force is off-CI: open the
    // controller so its adaptive threshold, quiet-stall state, and reject
    // backoff can arbitrate MMF handoff.
    if (std::isfinite(ci_force) && std::isfinite(conv_tol) && conv_tol > 0.0 &&
        ci_force > conv_tol &&
        isOieAcquisitionQuietForMmf(max_chain_energy_variance,
                                    posterior_variance_threshold)) {
        return true;
    }
    return false;
}

bool shouldPrioritizeCurrentCiOracleForOciMmfHandoff(
    bool controller_requests_handoff, bool ci_active, int ci_idx, int n_images,
    double ci_force, double conv_tol, double max_chain_energy_variance,
    double posterior_variance_threshold)
{
    if (!controller_requests_handoff) return false;
    if (!ci_active) return false;
    if (ci_idx <= 0 || ci_idx >= n_images - 1) return false;
    if (!(std::isfinite(conv_tol) && conv_tol > 0.0 &&
          std::isfinite(ci_force) && ci_force > conv_tol)) {
        return false;
    }
    (void)max_chain_energy_variance;
    (void)posterior_variance_threshold;
    return true;
}

ObservationVariance jointObservationVariance(const gpr::Observation& variance,
                                             Eigen::Index row)
{
    ObservationVariance result;
    if (row < 0) return result;
    // E is one row of per-image energies; G is one row per image.
    if (variance.E.rows() > 0 && row < variance.E.cols()) {
        result.energy = sanitizePosteriorVariance(variance.E(0, row));
        if (std::isnan(result.energy)) result.energy = 0.0;
    }
    if (row < variance.G.rows() && variance.G.cols() > 0) {
        result.gradient.resize(variance.G.cols());
        for (Eigen::Index j = 0; j < variance.G.cols(); ++j) {
            result.gradient(j) = sanitizePosteriorVariance(variance.G(row, j));
            if (std::isnan(result.gradient(j))) result.gradient(j) = 0.0;
        }
    }
    return result;
}

std::vector<ObservationVariance> evaluateOieGlobalVariances(
    const std::vector<char>& prediction_required,
    const std::vector<char>& force_certification_required,
    const std::function<void(const std::vector<char>&,
                             std::vector<ObservationVariance>&)>& evaluate)
{
    if (prediction_required.size() != force_certification_required.size())
        throw std::invalid_argument(
            "global variance query masks differ in size");
    std::vector<char> required = prediction_required;
    for (std::size_t i = 0; i < required.size(); ++i)
        required[i] = required[i] || force_certification_required[i];
    std::vector<ObservationVariance> result;
    evaluate(required, result);
    return result;
}

ObservationVariance jointForceCertificationVariance(
    const ObservationVariance& reported_variance,
    double reported_variance_calibration)
{
    ObservationVariance result = reported_variance;
    if (reported_variance_calibration > 1.0 &&
        std::isfinite(reported_variance_calibration)) {
        result.gradient /= reported_variance_calibration;
    }
    return result;
}

double observationGradientVarianceTrace(const ObservationVariance& variance)
{
    const double trace = variance.gradient.sum();
    return sanitizePosteriorVariance(trace);
}

double measuredVarianceCalibration(double force_error,
                                   double reported_force_variance,
                                   Eigen::Index dof, double noise_variance)
{
    // The maximum-likelihood scale of a Gaussian whose one observed
    // standardized residual is z: z^2, so the reported variance times the
    // factor reproduces the measured squared error. The likelihood noise
    // enters the reported variance once per coordinate because the
    // measurement carries it too. Floored at one: an error inside the
    // reported spread leaves the surrogate's own variance in force.
    if (!std::isfinite(force_error) || !std::isfinite(reported_force_variance))
        return 1.0;
    const double noise = std::isfinite(noise_variance) && noise_variance > 0.0
                             ? noise_variance
                             : 0.0;
    const double reported =
        reported_force_variance +
        static_cast<double>(std::max<Eigen::Index>(dof, 0)) * noise;
    if (!(reported > 0.0)) return 1.0;
    return std::max(1.0, force_error * force_error / reported);
}

bool driftAdvanceOutsidePosterior(double force_error,
                                  double reported_force_variance,
                                  Eigen::Index dof, double noise_variance)
{
    if (!std::isfinite(force_error) || !(force_error > 0.0)) return false;
    if (measuredVarianceCalibration(force_error, reported_force_variance, dof,
                                    noise_variance) > 1.0) {
        return true;
    }
    if (!std::isfinite(reported_force_variance)) return false;
    const double noise = std::isfinite(noise_variance) && noise_variance > 0.0
                             ? noise_variance
                             : 0.0;
    const double reported =
        reported_force_variance +
        static_cast<double>(std::max<Eigen::Index>(dof, 0)) * noise;
    return !(reported > 0.0);
}

bool keptDriftOutsidePosterior(bool kept_advance, bool measured_on_band,
                               double force_error,
                               double reported_force_variance, Eigen::Index dof,
                               double noise_variance)
{
    return kept_advance && measured_on_band &&
           driftAdvanceOutsidePosterior(force_error, reported_force_variance,
                                        dof, noise_variance);
}

double gradientFidelityTrustRadius(const GPNEBConfig& config, double radius,
                                   double fidelity)
{
    if (!std::isfinite(fidelity)) return radius;
    const double cap = std::max(
        config.trust_adaptive_floor,
        config.trust_adaptive_A /
            std::sqrt(std::max(1.0, static_cast<double>(config.n_atoms))));
    ScaleFreeTrustConfig measured;
    measured.tau = 1.0;
    measured.shrink_factor = 0.25;
    measured.radius_ceiling = cap;
    ScaleFreeTrustRegion trust(measured);
    trust.initFromTrainingSpread(radius);
    return trust.updateRadiusFromRhoValue(1.0 - fidelity);
}

bool allInteriorImagesObserved(const NEBPath& path, const gpr::Observation& obs,
                               int climbing_image)
{
    if (path.numImages() <= 2 || climbing_image == 0 ||
        climbing_image >= path.numImages() - 1) {
        return false;
    }
    const int begin = climbing_image > 0 ? std::max(1, climbing_image - 1) : 1;
    const int end = climbing_image > 0
                        ? std::min(path.numImages() - 1, climbing_image + 2)
                        : path.numImages() - 1;
    for (int i = begin; i < end; ++i) {
        if (!hasPosition(obs, path.image(i).positions)) return false;
    }
    return true;
}

bool ciActivationForceGateReady(const GPNEBConfig& config, bool ci_active,
                                int outer, double band_force, double f0);

bool shouldActivateClimbingImage(const GPNEBConfig& config, bool ci_active,
                                 int outer, double band_force, double f0,
                                 double ci_candidate_variance)
{
    // Adaptive activation uses the current mixed exact/GP whole-band force.
    // The threshold is the eOn-style maximum of the absolute and relative
    // gates. Candidate variance can request an oracle through
    // shouldEvaluateClimbingImageCandidate; it does not block a
    // force-certified activation.
    (void)ci_candidate_variance;
    return ciActivationForceGateReady(config, ci_active, outer, band_force, f0);
}

bool ciActivationForceGateReady(const GPNEBConfig& config, bool ci_active,
                                int outer, double band_force, double f0)
{
    (void)outer;
    if (!config.climbing_image || ci_active || band_force <= 0.0 ||
        !std::isfinite(band_force)) {
        return false;
    }
    // eOn gate: max of the absolute tolerance and the relative fraction of
    // the initial force baseline. The absolute arm stands alone so an
    // unset baseline (no oracle rows yet, or a baseline refresh race)
    // cannot indefinitely refuse activation of a relaxed band.
    double threshold = 0.0;
    if (config.ci_activation_tol > 0.0 &&
        std::isfinite(config.ci_activation_tol)) {
        threshold = std::max(threshold, config.ci_activation_tol);
    }
    if (config.ci_activation_factor > 0.0 &&
        std::isfinite(config.ci_activation_factor) && f0 > 0.0 &&
        std::isfinite(f0)) {
        threshold = std::max(threshold, config.ci_activation_factor * f0);
    }
    return threshold > 0.0 && band_force < threshold;
}

bool shouldEvaluateClimbingImageCandidate(const GPNEBConfig& config,
                                          bool ci_active, int outer,
                                          double band_force, double f0,
                                          double ci_candidate_variance,
                                          std::optional<double> signal_variance)
{
    const double threshold =
        effectivePosteriorVarianceThreshold(config, signal_variance);
    return ciActivationForceGateReady(config, ci_active, outer, band_force,
                                      f0) &&
           posteriorVarianceExceedsTolerance(ci_candidate_variance, threshold);
}

bool shouldSampleCurrentChainForCiActivation(const GPNEBConfig& config,
                                             bool ci_active, int outer,
                                             double band_force, double f0)
{
    (void)outer;
    if (!config.climbing_image || ci_active) {
        return false;
    }
    if (f0 <= 0.0 || !std::isfinite(f0)) return true;
    if (band_force <= 0.0 || !std::isfinite(band_force)) return true;
    return false;
}

int selectCurrentChainPriorityForOieOracle(
    bool ci_active, int ci_idx, bool ci_activation_needs_oracle,
    int ci_candidate_idx, double ci_certificate_deficit,
    double chain_certificate_deficit, bool saddle_handoff_needs_ci_oracle,
    bool ci_candidate_handover_needs_oracle, bool ci_convergence_needs_oracle,
    int chain_certificate_idx, bool accepted_drift_pending)
{
    if (ci_activation_needs_oracle) return ci_candidate_idx;
    // Serve the binding oracle certificate. Ordinary OIE progress uses the
    // predicted saddle's uncertainty deficit; saddle handoff uses the local
    // CI-neighborhood certificate because the dimer consumes the local true
    // force stencil.
    if (!ci_active) return -1;
    // A posterior-confident peak at another image invalidates forces computed
    // with the installed climbing marker. Confirm that peak on the true PES
    // before ranking force or uncertainty deficits on the current topology.
    if (ci_candidate_handover_needs_oracle) return ci_candidate_idx;
    // A posterior-confident CI inside the live convergence tolerance needs an
    // exact force certificate before replaceable acquisition can continue.
    if (ci_convergence_needs_oracle) return ci_idx;
    const bool ci_unmet =
        std::isfinite(ci_certificate_deficit) && ci_certificate_deficit > 1.0;
    if (!std::isfinite(chain_certificate_deficit)) {
        chain_certificate_deficit = 0.0;
    }
    const bool chain_unmet = chain_certificate_deficit > 1.0;
    // The saddle handoff feeds the climbing image itself (the marker) to the
    // dimer, so it oracles the marker only when the local saddle certificate
    // is at least as binding as the chain certificate.
    if (saddle_handoff_needs_ci_oracle) {
        if (!chain_unmet ||
            (std::isfinite(ci_certificate_deficit) &&
             ci_certificate_deficit >= chain_certificate_deficit)) {
            return ci_idx;
        }
        return chain_certificate_idx;
    }
    // Other CI-progress branches oracle the GP-predicted saddle image because
    // confirming that prediction on the true PES advances the climbing image
    // toward the saddle.
    if (ci_unmet &&
        (!chain_unmet || ci_certificate_deficit >= chain_certificate_deficit)) {
        return ci_candidate_idx;
    }
    if (chain_unmet) return chain_certificate_idx;
    // Accepted path motion carries current-geometry evidence. Once both
    // uncertainty certificates are met, measure that frontier before replaying
    // the already-certified saddle candidate.
    if (accepted_drift_pending) return -1;
    // Confirmation: when both uncertainty certificates are met, still oracle
    // the climbing-image candidate so the true-PES saddle is bound before
    // posterior exploration may move the acquisition elsewhere.
    if (!ci_unmet && !chain_unmet) return ci_candidate_idx;
    return -1;
}

double oieSaddleCertificateDeficit(
    int saddle_candidate_idx, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance, double conv_tol,
    double variance_threshold)
{
    (void)conv_tol;
    if (saddle_candidate_idx <= 0 ||
        saddle_candidate_idx >= path.numImages() - 1) {
        return 0.0;
    }

    double deficit = 0.0;
    if (variance_threshold > 0.0 && std::isfinite(variance_threshold) &&
        saddle_candidate_idx <
            static_cast<int>(posterior_energy_variance.size())) {
        const double variance = posterior_energy_variance[saddle_candidate_idx];
        if (variance >= 0.0 && std::isfinite(variance)) {
            deficit = std::max(deficit, variance / variance_threshold);
        }
    }
    return deficit;
}

double oieSaddleForceConfirmationDeficit(int saddle_candidate_idx,
                                         const NEBPath& path, double conv_tol)
{
    if (saddle_candidate_idx <= 0 ||
        saddle_candidate_idx >= path.numImages() - 1 || !(conv_tol > 0.0) ||
        !std::isfinite(conv_tol)) {
        return 0.0;
    }
    const double force = path.nebForceMagnitude(saddle_candidate_idx);
    if (!(force >= 0.0) || !std::isfinite(force)) return 0.0;
    return force / conv_tol;
}

bool shouldRequestOieSaddleForceConfirmation(
    const double predicted_force, const double convergence_force_tolerance)
{
    return predicted_force >= 0.0 && std::isfinite(predicted_force) &&
           convergence_force_tolerance > 0.0 &&
           std::isfinite(convergence_force_tolerance) &&
           predicted_force <= convergence_force_tolerance;
}

/// Lower confidence bound on the climbing image's force magnitude.
///
/// The certification trigger asks whether the climbing image may
/// already be converged, and asking that of the posterior MEAN makes
/// the model's own error at that image self-sustaining: a surrogate
/// reading high there never requests the measurement that would
/// correct it, so it keeps reading high, and the certificate it gates
/// can never hold. Measured on the Baker board, the mean ran about
/// 2.5x the true force at the climbing image and the band settled at
/// twice tolerance with no oracle call spent there for tens of outers.
///
/// The bound asks instead whether convergence is PLAUSIBLE under the
/// posterior, which a pessimistic mean with honest variance still
/// admits. It only ever makes the trigger fire more often, so it buys
/// ground truth rather than relaxing a check -- the certificate it
/// feeds still demands a measured strict band maximum.
double oieSaddleForceLowerConfidenceBound(double predicted_force,
                                          double gradient_variance_trace,
                                          double kappa)
{
    if (!std::isfinite(predicted_force) || predicted_force < 0.0) {
        return predicted_force;
    }
    if (!(kappa > 0.0) || !std::isfinite(kappa) ||
        !(gradient_variance_trace > 0.0) ||
        !std::isfinite(gradient_variance_trace)) {
        return predicted_force;
    }
    // The trace sums the per-degree-of-freedom gradient variances, so
    // its square root is the scale of the force uncertainty vector and
    // is commensurable with a force norm.
    return std::max(
        0.0, predicted_force - kappa * std::sqrt(gradient_variance_trace));
}

double oieSaddleNeighborhoodCertificateDeficit(
    int saddle_center_idx, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance, double conv_tol,
    double variance_threshold)
{
    return selectCurrentOieChainCertificateTarget(
               /*saddle_handoff_needs_ci_oracle=*/true, saddle_center_idx,
               /*climbing_image_converged_only=*/true, path,
               posterior_energy_variance, conv_tol, variance_threshold)
        .deficit;
}

OieChainCertificateTarget selectCurrentOieChainCertificateTarget(
    bool saddle_handoff_needs_ci_oracle, int ci_idx,
    bool climbing_image_converged_only, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double force_tolerance, double variance_threshold,
    int adjacent_recovery_target_idx, double adjacent_recovery_deficit)
{
    OieChainCertificateTarget target;
    auto consider = [&](double deficit, int image_index) {
        if (image_index <= 0 || image_index >= path.numImages() - 1 ||
            !(deficit >= 0.0) || !std::isfinite(deficit)) {
            return;
        }
        if (deficit > target.deficit) {
            target.deficit = deficit;
            target.image_index = image_index;
        }
    };
    auto considerForceResidual = [&](double force, int image_index) {
        if (!(force_tolerance > 0.0) || !std::isfinite(force_tolerance)) {
            return;
        }
        if (force >= 0.0 && std::isfinite(force)) {
            consider(force / force_tolerance, image_index);
        }
    };
    auto considerForce = [&](int image_index) {
        considerForceResidual(path.nebForceMagnitude(image_index), image_index);
    };
    auto considerCiOnlyForce = [&](int image_index) {
        double force = std::numeric_limits<double>::quiet_NaN();
        if (image_index == ci_idx) {
            const Eigen::VectorXd& ci_force = path.nebForce(image_index);
            if (ci_force.size() > 0) {
                force = path.saddleForce(image_index);
            }
        } else {
            force = ciPerpendicularForceResidual(path, image_index);
        }
        considerForceResidual(force, image_index);
    };
    auto considerVariance = [&](int image_index) {
        if (!(variance_threshold > 0.0) || !std::isfinite(variance_threshold) ||
            image_index < 0 ||
            image_index >= static_cast<int>(posterior_energy_variance.size())) {
            return;
        }
        const double variance = posterior_energy_variance[image_index];
        if (variance >= 0.0 && std::isfinite(variance)) {
            consider(variance / variance_threshold, image_index);
        }
    };

    if (saddle_handoff_needs_ci_oracle) {
        if (ci_idx <= 0 || ci_idx >= path.numImages() - 1) return target;
        const int lo = std::max(1, ci_idx - 1);
        const int hi = std::min(path.numImages() - 2, ci_idx + 1);
        for (int i = lo; i <= hi; ++i) {
            if (climbing_image_converged_only) {
                considerCiOnlyForce(i);
            } else {
                considerForce(i);
            }
            considerVariance(i);
        }
        if (climbing_image_converged_only) return target;
    }

    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (!climbing_image_converged_only && i != ci_idx) {
            considerForce(i);
        }
        considerVariance(i);
    }
    consider(adjacent_recovery_deficit, adjacent_recovery_target_idx);
    return target;
}

bool shouldExpandOciHandoffStencil(bool ci_active,
                                   bool saddle_handoff_needs_ci_oracle,
                                   double local_certificate_deficit)
{
    return ci_active && saddle_handoff_needs_ci_oracle &&
           std::isfinite(local_certificate_deficit) &&
           local_certificate_deficit > 1.0;
}

namespace {

template <typename HasCurrentData>
std::vector<int> selectOciHandoffStencilTargets(
    int ci_idx, int n_images, HasCurrentData&& has_current_data)
{
    std::vector<int> targets;
    if (ci_idx <= 0 || ci_idx >= n_images - 1) return targets;
    auto add_if_missing = [&](int idx) {
        if (idx <= 0 || idx >= n_images - 1) return;
        if (has_current_data(idx)) return;
        targets.push_back(idx);
    };
    add_if_missing(ci_idx);
    add_if_missing(ci_idx - 1);
    add_if_missing(ci_idx + 1);
    return targets;
}

}  // namespace

std::vector<int> selectOciHandoffStencilOracleTargets(
    int ci_idx, int n_images, const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current)
{
    auto has_true_current_data = [&](int idx) {
        const bool evaluated = idx >= 0 &&
                               idx < static_cast<int>(image_evaluated.size()) &&
                               image_evaluated[idx] != 0;
        const bool observed =
            idx >= 0 && idx < static_cast<int>(image_observed_current.size()) &&
            image_observed_current[idx] != 0;
        return evaluated || observed;
    };
    return selectOciHandoffStencilTargets(ci_idx, n_images,
                                          has_true_current_data);
}

std::vector<int> selectOciHandoffCertificateOracleTargets(
    int ci_idx, const NEBPath& path, const ActiveLearningSession& session)
{
    return selectOciHandoffStencilTargets(
        ci_idx, path.numImages(), [&](int image_idx) {
            return session.hasCurrentChainCertificate(
                image_idx, path.image(image_idx).positions);
        });
}

std::vector<int> selectOieActivationTripletOracleTargets(
    int ci_candidate_idx, int n_images,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current,
    const std::vector<double>& posterior_energy_variance)
{
    std::vector<int> targets;
    const int triplet_center_idx = ci_candidate_idx;
    if (triplet_center_idx <= 1 || triplet_center_idx >= n_images - 2) {
        return targets;
    }
    auto has_true_current_data = [&](int idx) {
        const bool evaluated = idx >= 0 &&
                               idx < static_cast<int>(image_evaluated.size()) &&
                               image_evaluated[idx] != 0;
        const bool observed =
            idx >= 0 && idx < static_cast<int>(image_observed_current.size()) &&
            image_observed_current[idx] != 0;
        return evaluated || observed;
    };
    if (!has_true_current_data(triplet_center_idx)) {
        targets.push_back(triplet_center_idx);
        return targets;
    }

    const int neighbor_indices[2] = {triplet_center_idx - 1,
                                     triplet_center_idx + 1};
    std::vector<std::pair<int, double>> missing_neighbors;
    for (const int idx: neighbor_indices) {
        if (idx <= 0 || idx >= n_images - 1) continue;
        if (has_true_current_data(idx)) continue;
        const double variance =
            idx < static_cast<int>(posterior_energy_variance.size())
                ? posterior_energy_variance[idx]
                : -std::numeric_limits<double>::infinity();
        missing_neighbors.push_back({idx, variance});
    }
    std::sort(missing_neighbors.begin(), missing_neighbors.end(),
              [](const auto& lhs, const auto& rhs) {
                  const bool lhs_finite = std::isfinite(lhs.second);
                  const bool rhs_finite = std::isfinite(rhs.second);
                  if (lhs_finite != rhs_finite) return lhs_finite;
                  if (lhs.second != rhs.second) return lhs.second > rhs.second;
                  return lhs.first < rhs.first;
              });
    if (!missing_neighbors.empty()) {
        targets.push_back(missing_neighbors.front().first);
    }
    return targets;
}

bool shouldRetainOieRestartSnapshot(bool ci_active, const char* inner_exit,
                                    int accepted_inner_steps,
                                    double relaxed_gp_force,
                                    bool measured_reparam_restart_protected)
{
    if (measured_reparam_restart_protected) return false;
    if (inner_exit == nullptr) return false;
    if (std::strcmp(inner_exit, "converged") == 0) return true;
    if (!ci_active) return false;
    if (accepted_inner_steps <= 0) return false;
    if (!std::isfinite(relaxed_gp_force)) return false;
    return std::strcmp(inner_exit, "trust_cert") == 0 ||
           std::strcmp(inner_exit, "drift") == 0 ||
           std::strcmp(inner_exit, "itercap") == 0 ||
           std::strcmp(inner_exit, "cycle") == 0 ||
           std::strcmp(inner_exit, "ei") == 0;
}

bool shouldProtectMeasuredProposalRestart(bool candidate_applied,
                                          bool improved_before_refit,
                                          bool improved_after_refit) noexcept
{
    return candidate_applied && (improved_before_refit || improved_after_refit);
}

bool shouldScheduleOiePathMotionReparam(const GPNEBConfig& config,
                                        bool path_moved)
{
    return config.oie_hook_reparam && path_moved;
}

bool shouldScheduleOieHookReparam(const GPNEBConfig& config,
                                  bool hook_moved_chain)
{
    return shouldScheduleOiePathMotionReparam(config, hook_moved_chain);
}

bool shouldQueueOieHookReparamCandidate(
    bool proposal_moves_band, bool all_candidate_images_observed) noexcept
{
    return proposal_moves_band && all_candidate_images_observed;
}

bool gpInnerIterationAllowed(int inner_iteration, int configured_limit)
{
    return gpr::iterationAllowedByLimit(inner_iteration, configured_limit);
}

bool oieAttemptWallBudgetExhausted(double elapsed_seconds,
                                   double longest_outer_seconds,
                                   double budget_seconds) noexcept
{
    if (!(budget_seconds > 0.0) || !std::isfinite(budget_seconds)) return false;
    if (!std::isfinite(elapsed_seconds)) return true;
    if (!std::isfinite(longest_outer_seconds)) return true;
    return std::max(0.0, elapsed_seconds) +
               std::max(0.0, longest_outer_seconds) >=
           budget_seconds;
}

bool shouldStopOieInnerAtCoordinateResolution(
    const Eigen::VectorXd& accepted_positions,
    const Eigen::VectorXd& proposed_positions) noexcept
{
    return positionsCoincide(accepted_positions, proposed_positions);
}

bool shouldBypassOieInnerForHandoff(const OieInnerHandoffPrecheck& state,
                                    int accepted_inner_steps)
{
    if (accepted_inner_steps != 0) return false;
    if (!state.handoff_data_ready) return false;
    if (!state.current_chain_certificate) return false;
    if (state.rejected_seed_replay) return false;
    if (!state.planned_current_chain_or_ci) return false;
    if (std::isfinite(state.ci_force) &&
        std::isfinite(state.handoff_force_threshold) &&
        state.handoff_force_threshold > 0.0 &&
        state.ci_force > state.handoff_force_threshold) {
        return false;
    }
    if (state.current_saddle_stencil_certificate) return true;
    return state.soft_quiet_blocked_after_reject ||
           state.trusted_recovery_active ||
           state.trusted_retry_progress_pending ||
           state.oie_quiet_handoff_stalled;
}

OieLowerBarrierAction selectOieLowerBarrierAction(
    bool have_best_climb_positions, int best_climb_ci_idx,
    double best_climb_barrier, double best_climb_force, double current_barrier,
    const OieLowerBarrierEvidence& current_evidence, double posterior_spread)
{
    const auto keep_current = OieLowerBarrierAction::KeepCurrent;
    if (!have_best_climb_positions || best_climb_ci_idx <= 0) {
        return keep_current;
    }
    if (!std::isfinite(best_climb_barrier) || !std::isfinite(current_barrier)) {
        return keep_current;
    }
    if (std::isfinite(posterior_spread) && posterior_spread >= 0.0 &&
        current_barrier - best_climb_barrier >
            std::sqrt(2.0) * posterior_spread) {
        return OieLowerBarrierAction::RestoreCertifiedBest;
    }
    if (!(best_climb_barrier > current_barrier)) {
        return keep_current;
    }
    if (!(std::isfinite(best_climb_force) && best_climb_force > 0.0)) {
        return keep_current;
    }
    if (current_evidence.independentlyCertified()) return keep_current;
    if (current_evidence.true_pes_local_max &&
        !current_evidence.adjacent_mep_checked) {
        return OieLowerBarrierAction::CompleteCurrentCertificate;
    }
    return OieLowerBarrierAction::RestoreCertifiedBest;
}

bool shouldAcceptOieCiOnlyConvergence(bool pending_band_action_active,
                                      bool ci_active,
                                      bool climbing_image_converged_only,
                                      bool ci_force_is_measured,
                                      bool saddle_energy_ok,
                                      bool below_path_ceiling, double ci_force,
                                      double model_noise_tol)
{
    if (pending_band_action_active) return false;
    if (!ci_active || !climbing_image_converged_only) return false;
    if (!ci_force_is_measured) return false;
    if (!saddle_energy_ok || !below_path_ceiling) return false;
    if (!std::isfinite(ci_force) || !std::isfinite(model_noise_tol) ||
        !(model_noise_tol > 0.0) || !(ci_force < model_noise_tol)) {
        return false;
    }
    return true;
}

double oieContinuationMerit(bool ci_active, bool climbing_image_converged_only,
                            const NEBPath& path)
{
    const double missing = std::numeric_limits<double>::quiet_NaN();
    if (!ci_active || !climbing_image_converged_only) return missing;
    const int index = selectOieClimbingImageIndex(ci_active, path);
    if (index <= 0 || index >= path.numImages() - 1) return missing;
    const auto& image = path.image(index);
    if (!image.evaluated || image.gradient.size() == 0 ||
        image.gradient.size() != image.positions.size() ||
        !image.gradient.allFinite())
        return missing;
    return path.saddleForce(index);
}

double oieContinuationReward(double best_merit_at_pull,
                             double merit_now) noexcept
{
    if (!(std::isfinite(best_merit_at_pull) && best_merit_at_pull > 0.0) ||
        !(std::isfinite(merit_now) && merit_now >= 0.0))
        return std::numeric_limits<double>::quiet_NaN();
    return std::max(best_merit_at_pull - merit_now, 0.0) / best_merit_at_pull;
}

double sampleOieContinuationReward(const OieContinuationArm& arm,
                                   std::mt19937_64& rng)
{
    // Fractional evidence for a bounded reward, with a uniform Beta prior.
    // Every finite history retains positive density throughout (0, 1).
    std::gamma_distribution<double> success(1.0 + arm.reward_sum, 1.0);
    std::gamma_distribution<double> failure(
        1.0 + static_cast<double>(arm.pulls) - arm.reward_sum, 1.0);
    const double x = success(rng);
    const double y = failure(rng);
    return x / (x + y);
}

bool OieContinuationRewards::begin(bool restore, double measured_merit) noexcept
{
    if (pending()) return false;
    selected_ = restore ? 1 : 0;
    reference_ = std::isfinite(best_) ? best_ : measured_merit;
    return true;
}

void OieContinuationRewards::observe(double measured_merit) noexcept
{
    if (!(std::isfinite(measured_merit) && measured_merit >= 0.0)) return;
    if (measured_merit > 0.0) best_ = std::min(best_, measured_merit);
    if (!pending()) return;
    const double reward = oieContinuationReward(reference_, measured_merit);
    if (std::isfinite(reward)) {
        auto& selected = selected_ == 1 ? restore_ : continue_;
        ++selected.pulls;
        selected.reward_sum += reward;
        selected.reward_sum_sq += reward * reward;
    }
    selected_ = -1;
    reference_ = std::numeric_limits<double>::quiet_NaN();
}

const char* oieLowerBarrierActionName(OieLowerBarrierAction action) noexcept
{
    switch (action) {
        case OieLowerBarrierAction::KeepCurrent:
            return "keep_current";
        case OieLowerBarrierAction::CompleteCurrentCertificate:
            return "complete_certificate";
        case OieLowerBarrierAction::RestoreCertifiedBest:
            return "restore_best";
    }
    return "unknown";
}

bool shouldUseOieBestClimbRestart(
    bool ci_active, bool have_best_climb_positions, double best_climb_force,
    double latest_restart_force, int best_climb_ci_idx,
    double best_climb_barrier, int latest_climb_ci_idx,
    double latest_climb_barrier)
{
    if (!(ci_active && have_best_climb_positions &&
          std::isfinite(best_climb_force) && best_climb_force > 0.0)) {
        return false;
    }
    // Energy-certified indices (ci_idx > 0) come from
    // hasTruePesSaddleEnergyCertificate at snapshot time. An uncertified
    // latest path must not displace a certified best climb: Baker 01 lost a
    // ~2.17 eV certified pass to a lower-force uncertified shoulder that
    // later force-quieted at 0.53 eV.
    const bool best_certified = best_climb_ci_idx > 0;
    const bool latest_certified = latest_climb_ci_idx > 0;
    if (best_certified && !latest_certified) {
        return true;
    }
    if (std::isfinite(latest_restart_force) && latest_restart_force > 0.0 &&
        latest_restart_force < best_climb_force) {
        return false;
    }
    const bool latest_is_lower_barrier_branch =
        latest_certified && best_certified &&
        latest_climb_ci_idx != best_climb_ci_idx &&
        std::isfinite(latest_climb_barrier) &&
        std::isfinite(best_climb_barrier) &&
        latest_climb_barrier < best_climb_barrier;
    if (latest_is_lower_barrier_branch) {
        return false;
    }
    return true;
}

bool shouldPreferLatestOieClimbRestart(bool ci_active,
                                       bool have_latest_climb_positions,
                                       bool latest_climb_from_drift)
{
    return ci_active && have_latest_climb_positions && latest_climb_from_drift;
}

OieRelaxationRestartSource selectOieRelaxationRestartSource(
    bool frozen_sweep, bool use_best_climb, bool use_best_path,
    bool use_latest_climb, bool use_latest_equal)
{
    if (frozen_sweep) return OieRelaxationRestartSource::CurrentPath;
    if (use_best_climb) return OieRelaxationRestartSource::BestClimb;
    if (use_best_path) return OieRelaxationRestartSource::BestPath;
    if (use_latest_climb) return OieRelaxationRestartSource::LatestClimb;
    if (use_latest_equal) return OieRelaxationRestartSource::LatestEqual;
    return OieRelaxationRestartSource::CurrentPath;
}

double oieRestartReferenceForce(bool ci_active, bool have_best_climb_positions,
                                double best_path_force, double best_climb_force)
{
    if (ci_active && have_best_climb_positions && best_climb_force > 0.0 &&
        std::isfinite(best_climb_force)) {
        return best_climb_force;
    }
    return best_path_force;
}

bool shouldRetainOieHookRestartSnapshot(bool ci_active, bool hook_ran,
                                        bool hook_converged)
{
    return ci_active && hook_ran && !hook_converged;
}

bool shouldPromoteOieHookRestartSnapshot(bool hook_ran, bool hook_converged,
                                         bool hook_left_chain_moved)
{
    return hook_ran && !hook_converged && hook_left_chain_moved;
}

bool shouldRestoreRejectedOieHookConvergence(bool hook_converged,
                                             bool hook_certified)
{
    return hook_converged && !hook_certified;
}

bool shouldRetainRejectedOieHookSaddleForRethread(bool hook_converged,
                                                  bool hook_certified,
                                                  bool saddle_energy_ok,
                                                  bool adjacent_mep_ok)
{
    return hook_converged && !hook_certified && saddle_energy_ok &&
           !adjacent_mep_ok;
}

bool shouldSkipOieInnerAfterRejectedHookConvergence(bool hook_converged,
                                                    bool hook_certified)
{
    return hook_converged && !hook_certified;
}

bool shouldSkipOieInnerAfterRejectedHookAttempt(bool hook_ran,
                                                bool hook_added_training,
                                                bool hook_converged,
                                                bool hook_certified,
                                                bool hook_moved_chain)
{
    if (!hook_ran || !hook_added_training) return false;
    if (hook_certified || hook_moved_chain) return false;
    return hook_converged ? !hook_certified : true;
}

bool shouldRetainOieBestClimbSnapshot(bool ci_active, double candidate_force,
                                      double best_climb_force,
                                      bool true_saddle_energy_certificate,
                                      double /*candidate_barrier*/,
                                      double /*best_climb_barrier*/)
{
    return ci_active && true_saddle_energy_certificate &&
           std::isfinite(candidate_force) && candidate_force > 0.0 &&
           candidate_force < best_climb_force;
}

bool isOieCurrentCiForceAnchor(bool ci_active, bool oracle_updates_current_path,
                               int oracle_idx, int ci_idx, int max_force_idx)
{
    return ci_active && oracle_updates_current_path && oracle_idx == ci_idx &&
           max_force_idx == ci_idx;
}

double oieClimbMeritForce(bool ci_active, bool oracle_updates_current_path,
                          int oracle_idx, int ci_idx, double ci_force,
                          double whole_band_force, int whole_band_force_idx,
                          bool convergence_uses_ci_only)
{
    if (!(ci_active && oracle_updates_current_path && oracle_idx == ci_idx)) {
        return std::numeric_limits<double>::infinity();
    }
    if (convergence_uses_ci_only) {
        return (std::isfinite(ci_force) && ci_force > 0.0)
                   ? ci_force
                   : std::numeric_limits<double>::infinity();
    }
    if (whole_band_force_idx != ci_idx) {
        return std::numeric_limits<double>::infinity();
    }
    return (std::isfinite(whole_band_force) && whole_band_force > 0.0)
               ? whole_band_force
               : std::numeric_limits<double>::infinity();
}

bool shouldUseCiOnlyClimbMerit(bool /*mmf_handoff_snapshot*/,
                               bool convergence_uses_ci_only)
{
    return convergence_uses_ci_only;
}

bool isTruePesSaddleEnergyCandidate(double saddle_energy,
                                    double reactant_energy,
                                    double product_energy)
{
    if (!std::isfinite(saddle_energy) || !std::isfinite(reactant_energy) ||
        !std::isfinite(product_energy)) {
        return false;
    }
    const double saddle_ulp_above =
        std::nextafter(saddle_energy, std::numeric_limits<double>::infinity());
    return saddle_ulp_above >= reactant_energy &&
           saddle_ulp_above >= product_energy;
}

bool hasTruePesSaddleEnergyCertificate(const NEBPath& path, int saddle_index,
                                       double force_quiet_tol,
                                       bool force_quiet_adjacent)
{
    if (saddle_index <= 0 || saddle_index >= path.numImages() - 1) {
        return false;
    }
    const auto& saddle = path.image(saddle_index);
    if (!saddle.evaluated) return false;
    if (!isTruePesSaddleEnergyCandidate(
            saddle.energy, path.image(0).energy,
            path.image(path.numImages() - 1).energy)) {
        return false;
    }
    (void)force_quiet_adjacent;
    // Strict local maximum on the band: both adjacent images, when they
    // carry true energies, must sit strictly below the candidate. A flat
    // product-adjacent basin (Baker 03 H2CO dual-channel bar~0.02 with
    // model-noise floor accept; Baker 19 similar) otherwise certifies a
    // near-endpoint plateau as a "saddle" because ULP-above-endpoints is
    // nearly vacuous there.
    //
    // High-force neighbors still refute with energy: skipping them allowed
    // Baker 01 to drop from a ~2.17 eV pass to a force-quiet 0.53 eV
    // shoulder while the ridge neighbors remained high-energy / high-force
    // and were ignored. After an MMF move that lowers only the CI, the band
    // must re-relax (or reparam) until neighbors sit below the refined
    // saddle; that is the correct NEB ordering, not a certificate hole.
    // A dimer/MMF hook carries a second-order saddle certificate and can use
    // force-quiet adjacent refutations here; the separate adjacent
    // perpendicular-force certificate checks that the path runs through it.
    for (const int adj: {saddle_index - 1, saddle_index + 1}) {
        if (adj <= 0 || adj >= path.numImages() - 1) continue;
        const auto& neigh = path.image(adj);
        if (!neigh.evaluated || !std::isfinite(neigh.energy)) continue;
        if (!(neigh.energy < saddle.energy)) return false;
    }
    // A higher evaluated image refutes the candidate only while its true
    // force is at or below force_quiet_tol. Above that tolerance the
    // energy is an upper bound on the MEP nearby. The tolerance is
    // eV/Angstrom, compared with the maximum atomic force.
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (i == saddle_index) continue;
        const auto& image = path.image(i);
        if (!image.evaluated || !std::isfinite(image.energy)) continue;
        if (!(image.energy > saddle.energy)) continue;
        const double atomic_force = path.forceMagnitude(image.gradient);
        if (std::isfinite(force_quiet_tol) && force_quiet_tol >= 0.0 &&
            std::isfinite(atomic_force) && atomic_force <= force_quiet_tol) {
            return false;
        }
    }
    return true;
}

/// Confidence a rival image must reach, in posterior standard
/// deviations of the energy difference, before it takes the climbing
/// marker from the incumbent.
///
/// The question the marker asks is which image is the higher saddle,
/// and both energies carry uncertainty: the GP posterior variance at
/// that geometry, plus the oracle's own energy noise where the energy
/// is an observation. Comparing the two means alone answers a question
/// the data cannot settle, and the marker then swaps on noise.
///
/// Writing the difference as a posterior variable,
/// \f$\Delta \sim \mathcal{N}(\mu, \sigma^2)\f$ with
/// \f$\mu = E_{\mathrm{rival}} - E_{\mathrm{incumbent}}\f$ and
/// \f$\sigma^2\f$ the sum of the two variances, the marker moves when
/// \f$\mu > k\sigma\f$, which is
/// \f$P(\Delta > 0) > \Phi(k)\f$: one standard deviation is about
/// 0.84, two about 0.98. The threshold is a probability rather than an
/// energy, so it does not need rescaling per system or per potential.
///
/// Zero restores the strict comparison.
double g_ci_reassign_confidence = 0.0;
double g_ci_energy_noise_variance = 0.0;

void setClimbingImageReassignConfidence(double confidence,
                                        double energy_noise_sigma) noexcept
{
    g_ci_reassign_confidence = confidence > 0.0 ? confidence : 0.0;
    const double s = energy_noise_sigma > 0.0 ? energy_noise_sigma : 0.0;
    g_ci_energy_noise_variance = s * s;
}

/// Variance of one image's energy.
///
/// A measured energy carries the oracle's noise and nothing else:
/// adding the model's uncertainty on top would count the same
/// ignorance twice and inflate the difference's spread, which makes the
/// marker refuse every handover rather than only the ones the data
/// cannot support. A predicted energy carries the posterior variance,
/// and an image the loop has not scored yet carries no information
/// rather than certainty.
double climbingEnergyVariance(const Image& image) noexcept
{
    if (image.evaluated) return g_ci_energy_noise_variance;
    if (std::isfinite(image.posterior_variance) &&
        image.posterior_variance > 0.0) {
        return image.posterior_variance;
    }
    return 0.0;
}

int activeClimbingMarkerIndex(const NEBPath& path)
{
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (path.image(i).is_climbing) return i;
    }
    return -1;
}

int highestEvaluatedInteriorImageIndex(const NEBPath& path)
{
    int best = -1;
    double best_e = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const auto& image = path.image(i);
        if (!image.evaluated || !std::isfinite(image.energy)) continue;
        if (best < 0 || image.energy > best_e) {
            best = i;
            best_e = image.energy;
        }
    }
    return best;
}

bool anyEvaluatedInterior(const NEBPath& path)
{
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (path.image(i).evaluated) return true;
    }
    return false;
}

bool hasUnevaluatedInterior(const NEBPath& path)
{
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (!path.image(i).evaluated) return true;
    }
    return false;
}

void assignClimbingImageFromEvaluatedEnergies(NEBPath& path)
{
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).is_climbing = false;
    }
    const int climb = highestEvaluatedInteriorImageIndex(path);
    if (climb > 0 && climb < path.numImages() - 1) {
        path.image(climb).is_climbing = true;
    }
}

bool oieActivationCandidateTripletEvaluated(const NEBPath& path, int candidate)
{
    if (candidate <= 1 || candidate >= path.numImages() - 2) return false;
    return path.image(candidate - 1).evaluated &&
           path.image(candidate).evaluated &&
           path.image(candidate + 1).evaluated;
}

struct OieClimbingArmEvidence {
    int index = -1;
    bool current_exact = false;
    double mean = std::numeric_limits<double>::quiet_NaN();
    double variance = std::numeric_limits<double>::infinity();
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();

    [[nodiscard]] bool valid() const
    {
        return index > 0 && std::isfinite(mean);
    }
};

double oieSelectorVariance(const Image& image,
                           const std::vector<double>& posterior_variance,
                           int index)
{
    if (image.evaluated) return 0.0;
    if (index >= 0 && index < static_cast<int>(posterior_variance.size())) {
        const double variance = posterior_variance[index];
        if (variance >= 0.0 && std::isfinite(variance)) return variance;
    }
    return std::numeric_limits<double>::infinity();
}

OieClimbingArmEvidence oieClimbingArmEvidence(
    const NEBPath& path, const std::vector<double>& posterior_energy_variance,
    int index, double confidence_width)
{
    OieClimbingArmEvidence evidence;
    if (index <= 0 || index >= path.numImages() - 1) return evidence;
    const auto& image = path.image(index);
    if (!std::isfinite(image.energy)) return evidence;

    evidence.index = index;
    evidence.current_exact = image.evaluated;
    evidence.mean = image.energy;
    const double variance =
        oieSelectorVariance(image, posterior_energy_variance, index);
    evidence.variance = variance;
    const double width =
        (confidence_width > 0.0 && std::isfinite(confidence_width))
            ? confidence_width
            : 0.0;
    if (!std::isfinite(variance)) {
        evidence.lower = -std::numeric_limits<double>::infinity();
        evidence.upper = std::numeric_limits<double>::infinity();
        return evidence;
    }
    const double sigma = std::sqrt(std::max(0.0, variance));
    evidence.lower = evidence.mean - width * sigma;
    evidence.upper = evidence.mean + width * sigma;
    return evidence;
}

double oieSelectorSwitchTolerance(double lhs, double rhs)
{
    if (!std::isfinite(lhs) || !std::isfinite(rhs))
        return std::numeric_limits<double>::infinity();
    const double scale = std::max({1.0, std::abs(lhs), std::abs(rhs)});
    return std::numeric_limits<double>::epsilon() * scale;
}

bool oieCandidateVarianceCertified(const OieClimbingArmEvidence& evidence,
                                   double variance_ceiling)
{
    if (!(variance_ceiling > 0.0) || !std::isfinite(variance_ceiling)) {
        return true;
    }
    if (!evidence.current_exact) return false;
    return evidence.variance >= 0.0 && std::isfinite(evidence.variance) &&
           evidence.variance <= variance_ceiling;
}

Eigen::VectorXd ciPerpendicularForceVector(const NEBPath& path, int image_idx)
{
    if (image_idx <= 0 || image_idx >= path.numImages() - 1) {
        return {};
    }
    const auto& image = path.image(image_idx);
    if (!image.evaluated || image.gradient.size() == 0) {
        return {};
    }
    Eigen::VectorXd tangent = path.tangentAt(image_idx);
    const double tangent_norm = tangent.norm();
    Eigen::VectorXd perpendicular_force = -image.gradient;
    if (tangent_norm > 0.0) {
        tangent /= tangent_norm;
        perpendicular_force -= perpendicular_force.dot(tangent) * tangent;
    }
    return perpendicular_force;
}

double ciPerpendicularForceResidual(const NEBPath& path, int image_idx)
{
    const Eigen::VectorXd perpendicular_force =
        ciPerpendicularForceVector(path, image_idx);
    if (perpendicular_force.size() == 0 || !perpendicular_force.allFinite()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return perpendicular_force.lpNorm<Eigen::Infinity>();
}

bool bandPathCertificateHolds(const NEBPath& path, double band_force_scale)
{
    if (!(std::isfinite(band_force_scale) && band_force_scale > 0.0)) {
        return true;
    }
    const int ci = climbingStopImage(path);
    if (ci <= 0 || ci >= path.numImages() - 1) return true;
    double worst = 0.0;
    for (const int j: {ci - 1, ci + 1}) {
        if (j <= 0 || j >= path.numImages() - 1) continue;
        // Read the residual off the stored gradient rather than through
        // ciPerpendicularForceResidual: that helper gates on Image::evaluated,
        // which the inner relaxation clears, so a returned band reports NaN and
        // the certificate would pass vacuously on exactly the bands it exists
        // to refuse.
        const auto& image = path.image(j);
        if (image.gradient.size() == 0 || !image.gradient.allFinite()) continue;
        Eigen::VectorXd tangent = path.tangentAt(j);
        Eigen::VectorXd force = -image.gradient;
        const double tangent_norm = tangent.norm();
        if (tangent_norm > 0.0 && tangent.size() == force.size()) {
            tangent /= tangent_norm;
            force -= force.dot(tangent) * tangent;
        }
        const double residual = force.lpNorm<Eigen::Infinity>();
        if (std::isfinite(residual)) worst = std::max(worst, residual);
    }
    return worst <= band_force_scale;
}

double chordTangentPerpendicularLeak(const NEBPath& path, int image_idx,
                                     double tangential_force)
{
    if (image_idx <= 0 || image_idx >= path.numImages() - 1 ||
        !std::isfinite(tangential_force)) {
        return 0.0;
    }
    const Eigen::VectorXd forward =
        path.image(image_idx + 1).positions - path.image(image_idx).positions;
    const Eigen::VectorXd backward =
        path.image(image_idx).positions - path.image(image_idx - 1).positions;
    const double nf = forward.norm();
    const double nb = backward.norm();
    if (!(nf > 0.0) || !(nb > 0.0) || forward.size() != backward.size()) {
        return 0.0;
    }
    // Turning angle phi between consecutive chords. For a C^3 curve with arc
    // spacing h, phi = kappa*h + O(h^3) and the angle between the chord and
    // the true tangent at the image is kappa*h/2 + O(h^2)
    // (scripts/derive_chord_tangent_bound.py); the identity is exact on a
    // circular arc. A force parallel to the true tangent projects onto the
    // chord as |F| cos(phi/2) along and |F| sin(phi/2) across, so the across
    // component equals the MEASURED along-chord component times tan(phi/2).
    // Using the along-chord component (not |F|) keeps an off-path image from
    // inflating its own allowance: its extra perpendicular force does not
    // enter the tangential projection.
    const double cos_phi =
        std::clamp(forward.dot(backward) / (nf * nb), -1.0, 1.0);
    const double phi = std::acos(cos_phi);
    return std::abs(tangential_force) * std::tan(0.5 * phi);
}

BandDiscretizationCertificate bandDiscretizationCertificateReport(
    const NEBPath& path, double force_tol, bool bound_leak)
{
    BandDiscretizationCertificate out;
    if (!(std::isfinite(force_tol) && force_tol > 0.0)) {
        out.holds = true;
        return out;
    }
    const int ci = climbingStopImage(path);
    if (ci <= 0 || ci >= path.numImages() - 1) {
        out.holds = true;
        return out;
    }
    out.holds = true;
    for (const int j: {ci - 1, ci + 1}) {
        if (j <= 0 || j >= path.numImages() - 1) continue;
        const auto& image = path.image(j);
        if (image.gradient.size() == 0 || !image.gradient.allFinite()) continue;
        Eigen::VectorXd tangent = path.tangentAt(j);
        Eigen::VectorXd force = -image.gradient;
        const double tangent_norm = tangent.norm();
        double tangential_force = 0.0;
        if (tangent_norm > 0.0 && tangent.size() == force.size()) {
            tangent /= tangent_norm;
            tangential_force = force.dot(tangent);
            force -= tangential_force * tangent;
        }
        // The search stops on path.forceMagnitude (max per-atom force when
        // the coordinates are atomic). The residual and the leak have to
        // be that same norm: |F·tau| is the full-vector projection, and on
        // a many-atom band it is several times the per-atom force, so a
        // leak built from it hides a neighbour whose own perpendicular
        // force is above the tolerance the climbing image just met.
        // The leak itself is |F_along| tan(phi/2), so it moves with the
        // slope left at the neighbour when the climb stops. A tighter
        // stopping force can raise it. The decision is this neighbour's
        // residual minus its own leak, not the larger leak on one
        // neighbour against the larger residual on the other, and not
        // the leak against the tolerance.
        const auto norm = path.convergenceForceNorm(force.size());
        const double residual = gpr::forceNorm(force, norm);
        const double along =
            gpr::forceNorm(tangential_force * tangent, norm);
        if (!std::isfinite(residual) || !std::isfinite(along)) continue;
        out.evaluated = true;
        // An image on the MEP carries a true force parallel to the true
        // tangent. Seen through the chord tangent that force leaks
        // tan(phi/2) of its along-chord part into the perpendicular
        // residual, in whatever norm measured both. Anything above the
        // leak plus the convergence tolerance is a perpendicular force
        // the discretization cannot explain. The leak itself is O(h) in
        // the image spacing. Bounding the leak by the tolerance is
        // optional: a neighbour 2 eV below its climbing image carries a
        // large along-chord force and a turning angle near pi/2, and
        // leak + tol would then admit any perpendicular force.
        const double leak = chordTangentPerpendicularLeak(path, j, along);
        // The residual must be explained by the band's own geometry. The
        // leak itself is bounded only on request: the reference CI-NEB is an
        // eight-image band with the same leak at its climbing-image
        // neighbours, and a certificate stricter than the reference bought
        // refinements on every sharp ridge (01_hcn: leak 0.15 at 0.07 A
        // spacing after four of them) without changing the barrier.
        const bool image_ok =
            residual <= leak + force_tol && (!bound_leak || leak <= force_tol);
        const double unexplained = residual - leak;
        if (out.worst_image < 0 ||
            unexplained > out.residual_max - out.leak_max) {
            out.worst_image = j;
            out.leak_max = leak;
            out.residual_max = residual;
        }
        if (!image_ok) out.holds = false;
    }
    return out;
}

bool bandDiscretizationCertificateHolds(const NEBPath& path, double force_tol,
                                        bool bound_leak)
{
    return bandDiscretizationCertificateReport(path, force_tol, bound_leak)
        .holds;
}

std::vector<double> chordLeakSpringRestLengths(const NEBPath& path,
                                               double force_tol)
{
    std::vector<double> rest;
    const int n = path.numImages();
    if (n < 3 || !(force_tol > 0.0) || !std::isfinite(force_tol)) return rest;
    std::vector<double> d(static_cast<std::size_t>(n - 1), 0.0);
    double total_length = 0.0;
    for (int i = 0; i + 1 < n; ++i) {
        d[static_cast<std::size_t>(i)] =
            (path.image(i + 1).positions - path.image(i).positions).norm();
        if (!(d[static_cast<std::size_t>(i)] > 0.0)) return rest;
        total_length += d[static_cast<std::size_t>(i)];
    }
    if (!(total_length > 0.0)) return rest;
    // Image monitor m_j = 2 leak_j / h_j with h_j the mean adjacent
    // spacing: the leak per unit spacing, |F_along| times the path
    // curvature to leading order.
    std::vector<double> m(static_cast<std::size_t>(n), 0.0);
    bool any = false;
    for (int j = 1; j + 1 < n; ++j) {
        const auto& image = path.image(j);
        if (image.gradient.size() != image.positions.size() ||
            !image.gradient.allFinite())
            continue;
        Eigen::VectorXd tangent = path.tangentAt(j);
        const double tangent_norm = tangent.norm();
        if (!(tangent_norm > 0.0)) continue;
        const double tangential_force =
            -image.gradient.dot(tangent) / tangent_norm;
        const double leak =
            chordTangentPerpendicularLeak(path, j, tangential_force);
        const double h = 0.5 * (d[static_cast<std::size_t>(j - 1)] +
                                d[static_cast<std::size_t>(j)]);
        if (!std::isfinite(leak) || !(h > 0.0)) continue;
        m[static_cast<std::size_t>(j)] = 2.0 * leak / h;
        any = true;
    }
    if (!any) return rest;
    m[0] = m[1];
    m[static_cast<std::size_t>(n - 1)] = m[static_cast<std::size_t>(n - 2)];
    const double monitor_floor = 2.0 * force_tol / total_length;
    std::vector<double> weight(static_cast<std::size_t>(n - 1), 0.0);
    double weight_sum = 0.0;
    for (int i = 0; i + 1 < n; ++i) {
        const double monitor =
            std::max({m[static_cast<std::size_t>(i)],
                      m[static_cast<std::size_t>(i + 1)], monitor_floor});
        weight[static_cast<std::size_t>(i)] = 1.0 / monitor;
        weight_sum += weight[static_cast<std::size_t>(i)];
    }
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) return rest;
    rest.resize(static_cast<std::size_t>(n - 1));
    for (int i = 0; i + 1 < n; ++i) {
        rest[static_cast<std::size_t>(i)] =
            total_length * weight[static_cast<std::size_t>(i)] / weight_sum;
    }
    return rest;
}

EigenMatrix resamplePathByRestLengths(const NEBPath& path, int n_images_total,
                                      const std::vector<double>& rest_lengths)
{
    const int n = path.numImages();
    const Eigen::Index dof = n > 0 ? path.image(0).positions.size() : 0;
    EigenMatrix out(std::max(n_images_total, 0), dof);
    if (n < 2 || n_images_total < 2 || dof == 0) return out;
    // Cumulative arc length of the polyline and cumulative rest fractions.
    std::vector<double> s(static_cast<std::size_t>(n), 0.0);
    for (int i = 1; i < n; ++i)
        s[static_cast<std::size_t>(i)] =
            s[static_cast<std::size_t>(i - 1)] +
            (path.image(i).positions - path.image(i - 1).positions).norm();
    std::vector<double> c(static_cast<std::size_t>(n), 0.0);
    const bool use_rest =
        static_cast<int>(rest_lengths.size()) == n - 1 &&
        std::all_of(rest_lengths.begin(), rest_lengths.end(),
                    [](double r) { return std::isfinite(r) && r > 0.0; });
    if (use_rest) {
        double total = 0.0;
        for (double r: rest_lengths)
            total += r;
        for (int i = 1; i < n; ++i)
            c[static_cast<std::size_t>(i)] =
                c[static_cast<std::size_t>(i - 1)] +
                rest_lengths[static_cast<std::size_t>(i - 1)] / total;
    } else {
        for (int i = 0; i < n; ++i)
            c[static_cast<std::size_t>(i)] =
                static_cast<double>(i) / static_cast<double>(n - 1);
    }
    c[static_cast<std::size_t>(n - 1)] = 1.0;
    const double L = s[static_cast<std::size_t>(n - 1)];
    for (int k = 0; k < n_images_total; ++k) {
        // Fraction of the new image: the cumulative rest fraction
        // interpolated linearly in the coarse image index.
        const double u = static_cast<double>(k) /
                         static_cast<double>(n_images_total - 1) *
                         static_cast<double>(n - 1);
        const int j = std::min(static_cast<int>(std::floor(u)), n - 2);
        const double t = u - static_cast<double>(j);
        const double frac = c[static_cast<std::size_t>(j)] +
                            t * (c[static_cast<std::size_t>(j + 1)] -
                                 c[static_cast<std::size_t>(j)]);
        const double target = frac * L;
        int m = 0;
        while (m < n - 2 && s[static_cast<std::size_t>(m + 1)] < target)
            ++m;
        const double denom =
            s[static_cast<std::size_t>(m + 1)] - s[static_cast<std::size_t>(m)];
        const double alpha =
            denom > std::numeric_limits<double>::min()
                ? (target - s[static_cast<std::size_t>(m)]) / denom
                : 0.0;
        out.row(k) =
            (path.image(m).positions +
             alpha * (path.image(m + 1).positions - path.image(m).positions))
                .transpose();
    }
    out.row(0) = path.image(0).positions.transpose();
    out.row(n_images_total - 1) = path.image(n - 1).positions.transpose();
    return out;
}

int ridgeSubdivisionsForLeak(double leak, double force_tol)
{
    if (!(force_tol > 0.0) || !std::isfinite(leak) || !(leak > force_tol))
        return 1;
    const double pieces = std::ceil(std::sqrt(leak / force_tol));
    return static_cast<int>(std::clamp(pieces, 1.0, 8.0));
}

EigenMatrix insertMidpointsAroundClimbingImage(
    const NEBPath& path, std::vector<double>* rest_lengths, int subdivisions)
{
    const int n = path.numImages();
    const int ci = climbingStopImage(path);
    const int m = std::max(1, subdivisions);
    if (n < 3 || ci <= 0 || ci >= n - 1) return EigenMatrix();
    const Eigen::Index dof = path.image(0).positions.size();
    const int added = 2 * (m - 1) + 2;
    EigenMatrix out(n + added, dof);
    int row = 0;
    for (int i = 0; i < n; ++i) {
        out.row(row++) = path.image(i).positions.transpose();
        if (i == ci - 1 || i == ci) {
            // `m` points at the fractions k/(m+1) cut the segment into
            // m + 1 pieces; m = 1 is the midpoint.
            for (int k = 1; k <= m; ++k) {
                const double t = static_cast<double>(k) / (m + 1.0);
                out.row(row++) = ((1.0 - t) * path.image(i).positions +
                                  t * path.image(i + 1).positions)
                                     .transpose();
            }
        }
    }
    if (rest_lengths) {
        rest_lengths->assign(static_cast<std::size_t>(n + added - 1), 0.0);
        for (int i = 0; i + 1 < n + added; ++i)
            (*rest_lengths)[static_cast<std::size_t>(i)] =
                (out.row(i + 1) - out.row(i)).norm();
    }
    return out;
}

int selectLargestFailingCiAdjacentPerpendicularForce(const NEBPath& path,
                                                     int ci_idx,
                                                     double force_tol)
{
    if (ci_idx <= 0 || ci_idx >= path.numImages() - 1 ||
        !(std::isfinite(force_tol) && force_tol > 0.0)) {
        return -1;
    }
    int selected = -1;
    double selected_residual = force_tol;
    for (int image_idx: {ci_idx - 1, ci_idx + 1}) {
        const double residual = ciPerpendicularForceResidual(path, image_idx);
        if (!std::isfinite(residual) || residual < force_tol) continue;
        if (selected < 0 || residual > selected_residual) {
            selected = image_idx;
            selected_residual = residual;
        }
    }
    return selected;
}

int selectLargestFailingBandPerpendicularForce(const NEBPath& path, int ci_idx,
                                               double force_tol)
{
    // The accept certificate is band-wide (bandPerpendicularForceConverged),
    // so the recovery target search must cover the same set: every interior
    // image except the climbing image itself. A CI-adjacent-only search
    // leaves a non-adjacent violator unserviced and the certified accept
    // unreachable (02_hcch: adjacents pass after their trials commit, one
    // far image stays above tol, and the outer loop cycles at a fixed
    // point instead of converging).
    if (ci_idx <= 0 || ci_idx >= path.numImages() - 1 ||
        !(std::isfinite(force_tol) && force_tol > 0.0)) {
        return -1;
    }
    int selected = -1;
    double selected_residual = force_tol;
    for (int image_idx = 1; image_idx < path.numImages() - 1; ++image_idx) {
        if (image_idx == ci_idx) continue;
        const double residual = ciPerpendicularForceResidual(path, image_idx);
        if (!std::isfinite(residual) || residual < force_tol) continue;
        if (selected < 0 || residual > selected_residual) {
            selected = image_idx;
            selected_residual = residual;
        }
    }
    return selected;
}

int selectOieAdjacentMepRecoveryTarget(bool ci_active,
                                       bool local_recovery_owner,
                                       const NEBPath& path, int ci_idx,
                                       double energy_force_tol,
                                       double mep_force_tol)
{
    if (!ci_active ||
        !hasTruePesSaddleEnergyCertificate(path, ci_idx, energy_force_tol)) {
        return -1;
    }
    const int target =
        selectLargestFailingBandPerpendicularForce(path, ci_idx, mep_force_tol);
    if (target < 0) return -1;

    // Recovery ownership uses the saddle convergence norm. The climbing
    // reflection preserves L2 but can redistribute force between atoms.
    const double ci_residual = path.saddleForce(ci_idx);
    if (local_recovery_owner && ci_residual >= mep_force_tol) return -1;
    const double adjacent_residual = ciPerpendicularForceResidual(path, target);
    return std::isfinite(adjacent_residual) && adjacent_residual > ci_residual
               ? target
               : -1;
}

bool ciAdjacentPerpendicularForceConverged(const NEBPath& path, int ci_idx,
                                           double conv_tol)
{
    // MEP certificate for CI-only convergence: the climbing image sitting at a
    // true-PES saddle is necessary but not sufficient -- the produced path must
    // run THROUGH that saddle. A dimer/MMF burst can drag the climbing image to
    // a genuine but off-path saddle (Baker 21: band at the 0.29 rotation path,
    // burst refines image 11 onto a 5.38 saddle, CI force < tol, band true
    // force 63). On the MEP the PERPENDICULAR true force vanishes at every
    // image; the parallel (spring-balanced) component is excluded, so this does
    // not re-introduce the image-count-dependent whole-band spring stranding
    // (01_hcn).
    //
    // Evaluated CI-adjacent images may refute the path certificate with a
    // large perpendicular true force. Missing adjacent true gradients carry no
    // refuting evidence; the saddle energy and MMF second-order certificates
    // carry the acceptance when the OIE stencil has not sampled the neighbors.
    for (int j = ci_idx - 1; j <= ci_idx + 1; j += 2) {
        const double residual = ciPerpendicularForceResidual(path, j);
        if (std::isfinite(residual) && !(residual < conv_tol)) return false;
    }
    return true;
}

bool hasOieHookConvergenceCertificate(const NEBPath& path, int saddle_index,
                                      double energy_force_tol,
                                      double mep_force_tol, bool climbing_only)
{
    if (!hasTruePesSaddleEnergyCertificate(
            path, saddle_index, energy_force_tol,
            /*force_quiet_adjacent=*/!climbing_only)) {
        return false;
    }
    const double force_tol =
        (std::isfinite(mep_force_tol) && mep_force_tol > 0.0)
            ? mep_force_tol
            : energy_force_tol;
    if (climbing_only) {
        const auto& image = path.image(saddle_index);
        if (image.positions.size() == 0 ||
            image.gradient.size() != image.positions.size() ||
            !image.gradient.allFinite()) {
            return false;
        }
        const double force = path.saddleForce(saddle_index);
        return std::isfinite(force) && force < force_tol;
    }
    return ciAdjacentPerpendicularForceConverged(path, saddle_index, force_tol);
}

std::string oieHookConvergenceRejectionDiagnostic(const NEBPath& path,
                                                  int saddle_index,
                                                  double energy_force_tol,
                                                  double mep_force_tol,
                                                  bool climbing_only)
{
    struct Residual {
        bool present = false;
        double value = std::numeric_limits<double>::quiet_NaN();
    };

    const bool saddle_energy_ok = hasTruePesSaddleEnergyCertificate(
        path, saddle_index, energy_force_tol,
        /*force_quiet_adjacent=*/!climbing_only);
    const double force_tol =
        (std::isfinite(mep_force_tol) && mep_force_tol > 0.0)
            ? mep_force_tol
            : energy_force_tol;
    auto residual_at = [&](int image_idx) {
        Residual residual;
        residual.value = ciPerpendicularForceResidual(path, image_idx);
        residual.present = std::isfinite(residual.value);
        return residual;
    };
    const Residual left = residual_at(saddle_index - 1);
    const Residual right = residual_at(saddle_index + 1);
    bool adj_perp_ok = true;
    for (const Residual& residual: {left, right}) {
        if (residual.present && !(residual.value < force_tol)) {
            adj_perp_ok = false;
        }
    }
    std::ostringstream os;
    os << "saddle_index=" << saddle_index
       << " saddle_energy_ok=" << (saddle_energy_ok ? 1 : 0)
       << " adj_perp_ok=" << (adj_perp_ok ? 1 : 0)
       << " adj_perp_required=" << (climbing_only ? 0 : 1)
       << " energy_tol=" << energy_force_tol << " mep_tol=" << force_tol;
    auto write_residual = [&](const char* label, const Residual& residual) {
        os << ' ' << label << '=';
        if (residual.present) {
            os << residual.value;
        } else {
            os << "missing";
        }
    };
    write_residual("left_perp_linf", left);
    write_residual("right_perp_linf", right);
    // Name the band-wide blocker: the accept demands every interior image
    // under mep_tol, and a reject with quiet adjacents is otherwise
    // unreadable from this line alone.
    int worst_idx = -1;
    double worst_residual = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (i == saddle_index) continue;
        const double residual = ciPerpendicularForceResidual(path, i);
        if (std::isfinite(residual) && residual > worst_residual) {
            worst_idx = i;
            worst_residual = residual;
        }
    }
    os << " band_worst_idx=" << worst_idx << " band_worst_perp_linf=";
    if (worst_idx >= 0) {
        os << worst_residual;
    } else {
        os << "missing";
    }
    return os.str();
}

bool shouldAcceptOieHookConvergence(bool hook_converged, const NEBPath& path,
                                    int saddle_index, double energy_force_tol,
                                    double mep_force_tol, bool climbing_only)
{
    return hook_converged && hasOieHookConvergenceCertificate(
                                 path, saddle_index, energy_force_tol,
                                 mep_force_tol, climbing_only);
}

bool bandPerpendicularForceConverged(const NEBPath& path, double force_tol)
{
    // Whole-band MEP certificate: every interior image must sit under
    // force_tol, not only the climbing-image stencil. A CI-local
    // stencil can pass on a flat ridge while a neighbor bead remains
    // above the true crossing. Every interior image must carry finite
    // true-PES data; the caller evaluates missing interiors first.
    if (!(std::isfinite(force_tol) && force_tol > 0.0)) return false;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (!path.image(i).evaluated) return false;
        const double residual = ciPerpendicularForceResidual(path, i);
        if (!std::isfinite(residual) || residual >= force_tol) return false;
    }
    return true;
}

bool oieHookChemistryQuietAtTolerance(bool hook_converged,
                                      bool saddle_energy_ok, double ci_force,
                                      double effective_force_tol)
{
    return hook_converged && saddle_energy_ok && std::isfinite(ci_force) &&
           std::isfinite(effective_force_tol) && effective_force_tol >= 0.0 &&
           ci_force < effective_force_tol;
}

bool outerConvergenceCertifiedByTolerance(const GPNEBConfig& config,
                                          const NEBPath& path, bool ci_active,
                                          double convergence_force)
{
    // OIE and GP-OIE start from zero interior gradients. That placeholder
    // is not an oracle, so outer 0 cannot certify until an interior image
    // has been evaluated.
    if ((config.mode == NEBMode::OIE || config.mode == NEBMode::GP_OIE) &&
        !anyEvaluatedInterior(path)) {
        return false;
    }
    if (!std::isfinite(convergence_force)) return false;
    if (std::isfinite(config.conv_tol) && config.conv_tol >= 0.0 &&
        convergence_force < config.conv_tol) {
        return true;
    }

    const double model_noise_tol = effectiveModelNoiseTolerance(config);
    if (!(std::isfinite(model_noise_tol) &&
          convergence_force < model_noise_tol)) {
        return false;
    }

    if (config.climbing_image_converged_only && ci_active &&
        modelNoiseRaisesConvergenceTolerance(config)) {
        // A climbing marker names the bead whose force was inverted.
        // Without one, the certificate stays on the highest-energy image.
        const int ci_idx = climbingStopImage(path);
        if (ci_idx <= 0 || ci_idx >= path.numImages() - 1) return false;
        return hasTruePesSaddleEnergyCertificate(path, ci_idx, config.conv_tol);
    }
    return true;
}

/// Saddle-bracket eligibility for the best-path snapshot: the band's
/// evaluated TRUE energies must place an interior maximum above both
/// endpoints. Force alone favours minima (any stationary point has low
/// force), so a band sagged into a valley would otherwise become the
/// permanent restart anchor -- the band-level analogue of the force-only
/// burst-acceptance bug. Requires at least one evaluated interior image;
/// a fully GP-predicted band carries no true-PES evidence either way and
/// is not eligible (the initial interpolation seeds the anchor instead).
bool bandBracketsSaddle(const NEBPath& path)
{
    const int n = path.numImages();
    if (n < 3) return false;
    const double e0 = path.image(0).energy;
    const double en = path.image(n - 1).energy;
    if (!std::isfinite(e0) || !std::isfinite(en)) return false;
    double imax = -std::numeric_limits<double>::infinity();
    bool any_evaluated = false;
    for (int i = 1; i < n - 1; ++i) {
        const auto& img = path.image(i);
        if (!img.evaluated || !std::isfinite(img.energy)) continue;
        any_evaluated = true;
        imax = std::max(imax, img.energy);
    }
    return any_evaluated && imax > std::max(e0, en);
}

int selectOieClimbingImageCandidateIndex(bool ci_active, const NEBPath& path,
                                         double reassign_confidence)
{
    // Activation follows the GP mean maximum. Active reassignment follows the
    // highest current exact energy and retains the marker when no exact
    // interior row exists at the current geometry.
    const int fallback = path.highestLocalMaximumImageIndex();
    if (!ci_active) return fallback;
    const int evaluated = highestEvaluatedInteriorImageIndex(path);
    const int active_marker = activeClimbingMarkerIndex(path);
    if (evaluated > 0) {
        // A band with two comparable maxima flips the marker between them
        // on every acquisition when the test is a strict comparison: each
        // new exact energy makes one side momentarily higher, the climb
        // restarts there, and the previous side overtakes on the next
        // outer. The band cannot converge because it is never climbing the
        // same barrier twice running.
        //
        // The incumbent is kept unless a rival beats it by more than the
        // margin, which is the tolerance the climb is being converged to:
        // below that the two are not distinguishable as the higher saddle,
        // and picking either one and staying is what lets the search
        // finish. Above it the rival is genuinely higher and takes over.
        if (active_marker > 0 && active_marker != evaluated &&
            reassign_confidence > 0.0) {
            const auto& incumbent = path.image(active_marker);
            const auto& rival = path.image(evaluated);
            if (incumbent.evaluated && std::isfinite(incumbent.energy) &&
                std::isfinite(rival.energy)) {
                const double mean = rival.energy - incumbent.energy;
                const double var = climbingEnergyVariance(incumbent) +
                                   climbingEnergyVariance(rival);
                // No uncertainty on either side leaves the strict
                // comparison, which is the right answer when the two
                // energies are exact and distinct.
                const double sigma = var > 0.0 ? std::sqrt(var) : 0.0;
                if (mean <= reassign_confidence * sigma) {
                    return active_marker;
                }
            }
        }
        return evaluated;
    }
    return active_marker > 0 ? active_marker : fallback;
}

int selectOieClimbingImageCandidateIndex(bool ci_active, const NEBPath& path)
{
    return selectOieClimbingImageCandidateIndex(ci_active, path,
                                                g_ci_reassign_confidence);
}

int selectOieClimbingImageIndex(bool ci_active, const NEBPath& path)
{
    return selectOieClimbingImageIndex(ci_active, path, std::vector<double>{},
                                       /*confidence_width=*/0.0);
}

int selectOieClimbingImageIndex(
    bool ci_active, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width)
{
    return selectOieClimbingImageIndex(
        ci_active, path, posterior_energy_variance, confidence_width,
        /*variance_ceiling=*/std::numeric_limits<double>::infinity());
}

int selectOieClimbingImageIndex(
    bool ci_active, const NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling)
{
    // Consumers use the installed marker as the climbing image. Explicit
    // refresh functions own reassignment, including posterior handover and
    // L-BFGS history reset, so an unrelated acquisition cannot make force,
    // convergence, and MMF consumers disagree about which image climbs.
    (void)posterior_energy_variance;
    (void)confidence_width;
    (void)variance_ceiling;
    const int active_marker = activeClimbingMarkerIndex(path);
    if (ci_active && active_marker > 0) return active_marker;
    return selectOieClimbingImageCandidateIndex(ci_active, path);
}

void refreshOieClimbingImageMarker(bool ci_active, NEBPath& path)
{
    if (!ci_active) return;
    const int ci_idx = selectOieClimbingImageCandidateIndex(ci_active, path);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).is_climbing = false;
    }
    if (ci_idx > 0 && ci_idx < path.numImages() - 1) {
        path.image(ci_idx).is_climbing = true;
    }
}

void refreshOieClimbingImageMarker(
    bool ci_active, NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width)
{
    refreshOieClimbingImageMarker(
        ci_active, path, posterior_energy_variance, confidence_width,
        /*variance_ceiling=*/std::numeric_limits<double>::infinity());
}

void refreshOieClimbingImageMarker(
    bool ci_active, NEBPath& path,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling)
{
    if (!ci_active) return;
    const int previous_ci_idx = activeClimbingMarkerIndex(path);
    const int candidate_idx =
        selectOieClimbingImageCandidateIndex(ci_active, path);
    refreshOieClimbingImageMarkerFromPosteriorCandidate(
        ci_active, path, candidate_idx, posterior_energy_variance,
        confidence_width, variance_ceiling, previous_ci_idx);
}

void refreshOieClimbingImageMarkerFromPosteriorCandidate(
    bool ci_active, NEBPath& path, int posterior_candidate_idx,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling, int previous_ci_idx)
{
    if (!ci_active) return;

    for (int i = 1; i < path.numImages() - 1; ++i) {
        const double variance =
            i < static_cast<int>(posterior_energy_variance.size())
                ? posterior_energy_variance[static_cast<std::size_t>(i)]
                : std::numeric_limits<double>::infinity();
        path.image(i).posterior_variance =
            variance >= 0.0 && std::isfinite(variance)
                ? variance
                : std::numeric_limits<double>::infinity();
    }

    int selected = previous_ci_idx;
    if (selected <= 0 || selected >= path.numImages() - 1) {
        selected = activeClimbingMarkerIndex(path);
    }
    if (selected <= 0 || selected >= path.numImages() - 1) {
        selected = selectOieClimbingImageIndex(
            ci_active, path, posterior_energy_variance, confidence_width,
            variance_ceiling);
    } else if (posterior_candidate_idx != selected &&
               posterior_candidate_idx > 0 &&
               posterior_candidate_idx < path.numImages() - 1) {
        const auto& candidate = path.image(posterior_candidate_idx);
        const bool within_variance_ceiling = posteriorVarianceConverged(
            candidate.posterior_variance, variance_ceiling);
        if (candidate.evaluated && within_variance_ceiling &&
            ciPosteriorConfident(path, posterior_candidate_idx,
                                 confidence_width)) {
            selected = posterior_candidate_idx;
        }
    }

    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).is_climbing = false;
    }
    if (selected > 0 && selected < path.numImages() - 1) {
        path.image(selected).is_climbing = true;
    }
    path.computeNEBForces();
}

OieClimbingImageMarkerRefreshState refreshOieClimbingImageMarkerAndResetHistory(
    bool ci_active, NEBPath& path, BandRelaxationEngine& optimizer)
{
    return refreshOieClimbingImageMarkerAndResetHistory(
        ci_active, path, optimizer, /*protected_ci_idx=*/-1);
}

OieClimbingImageMarkerRefreshState refreshOieClimbingImageMarkerAndResetHistory(
    bool ci_active, NEBPath& path, BandRelaxationEngine& optimizer,
    int protected_ci_idx)
{
    OieClimbingImageMarkerRefreshState state;
    state.previous_ci_idx = activeClimbingMarkerIndex(path);
    if (ci_active && protected_ci_idx > 0 &&
        protected_ci_idx < path.numImages() - 1) {
        for (int i = 0; i < path.numImages(); ++i) {
            path.image(i).is_climbing = i == protected_ci_idx;
        }
    } else {
        refreshOieClimbingImageMarker(ci_active, path);
    }
    state.current_ci_idx = activeClimbingMarkerIndex(path);
    state.changed = state.previous_ci_idx != state.current_ci_idx;
    if (state.changed) {
        optimizer.reset();
    }
    return state;
}

bool restoreOiePathPositions(NEBPath& path,
                             const std::vector<Eigen::VectorXd>& positions,
                             bool preserve_climbing_marker)
{
    if (positions.size() != static_cast<size_t>(path.numImages())) {
        return false;
    }
    for (int i = 0; i < path.numImages(); ++i) {
        if (positions[i].size() != path.image(i).positions.size()) {
            return false;
        }
    }
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const bool keep_marker =
            preserve_climbing_marker && path.image(i).is_climbing;
        path.image(i).positions = positions[i];
        path.image(i).evaluated = false;
        path.image(i).is_climbing = keep_marker;
    }
    return true;
}

bool restoreOieMeasuredClimb(NEBPath& path,
                             const std::vector<Eigen::VectorXd>& positions,
                             int climbing_index, double energy,
                             const Eigen::VectorXd& gradient)
{
    if (climbing_index <= 0 || climbing_index >= path.numImages() - 1 ||
        !std::isfinite(energy) ||
        gradient.size() != path.image(climbing_index).positions.size() ||
        !gradient.allFinite()) {
        return false;
    }
    for (const auto& position: positions) {
        if (!position.allFinite()) return false;
    }
    if (!restoreOiePathPositions(path, positions,
                                 /*preserve_climbing_marker=*/false)) {
        return false;
    }
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).is_climbing = i == climbing_index;
    }
    auto& climb = path.image(climbing_index);
    climb.energy = energy;
    climb.gradient = gradient;
    climb.evaluated = true;
    return true;
}

double updateInitialForceBaseline(double current_baseline, double oracle_force,
                                  bool ci_active)
{
    if (ci_active) return current_baseline;
    if (current_baseline > 0.0 && std::isfinite(current_baseline)) {
        return current_baseline;
    }
    if (oracle_force > 0.0 && std::isfinite(oracle_force)) {
        return oracle_force;
    }
    return current_baseline;
}

double oieActivationOracleForce(bool oracle_updates_current_path,
                                double oracle_target_force,
                                bool current_ci_oracle_updates_path,
                                double current_ci_oracle_force)
{
    if (current_ci_oracle_updates_path && current_ci_oracle_force > 0.0 &&
        std::isfinite(current_ci_oracle_force)) {
        return current_ci_oracle_force;
    }
    if (oracle_updates_current_path && oracle_target_force > 0.0 &&
        std::isfinite(oracle_target_force)) {
        return oracle_target_force;
    }
    return std::numeric_limits<double>::infinity();
}

double oieCurrentTrueForceCertificate(
    const NEBPath& path, const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current)
{
    double max_force = 0.0;
    bool has_true_current_force = false;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const bool evaluated = i < static_cast<int>(image_evaluated.size()) &&
                               image_evaluated[i] != 0;
        const bool observed_current =
            i < static_cast<int>(image_observed_current.size()) &&
            image_observed_current[i] != 0;
        if (!evaluated && !observed_current) continue;
        const double force = path.nebForceMagnitude(i);
        if (!std::isfinite(force) || force < 0.0) continue;
        has_true_current_force = true;
        max_force = std::max(max_force, force);
    }
    return has_true_current_force ? max_force
                                  : std::numeric_limits<double>::infinity();
}

OieBandForceSummary summarizeOieBandForces(const NEBPath& path)
{
    OieBandForceSummary summary;
    summary.interior_images = std::max(0, path.numImages() - 2);
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const double norm = path.nebForceMagnitude(i);
        const double force = std::isfinite(norm)
                                 ? norm
                                 : std::numeric_limits<double>::infinity();
        summary.max_neb_force = std::max(summary.max_neb_force, force);
        if (!path.image(i).evaluated) continue;
        if (summary.measured_images++ == 0)
            summary.max_measured_neb_force = force;
        else
            summary.max_measured_neb_force =
                std::max(summary.max_measured_neb_force, force);
    }
    return summary;
}

bool shouldFlagGpMinTrap(double max_gp_force, double oracle_force,
                         double conv_tol, double inner_conv_tol,
                         const char* inner_exit)
{
    const bool has_force_tolerance = std::isfinite(conv_tol) && conv_tol > 0.0;
    const bool gp_force_fixed = has_force_tolerance &&
                                std::isfinite(max_gp_force) &&
                                max_gp_force >= 0.0 && max_gp_force < conv_tol;
    const bool trust_fixed =
        inner_exit != nullptr && std::strcmp(inner_exit, "trust_cert") == 0;
    // Surrogate chaos trap (Baker 16 class): true CI force is already at
    // the problem tolerance (chemically “quiet”) while the GP force is
    // still above that same tolerance; the global GP is a bad OCI lease
    // (fresh local GP recovers). Both thresholds are the problem’s force
    // tolerance, not a free multiplicative factor.
    const bool surrogate_chaos =
        inner_exit != nullptr &&
        (std::strcmp(inner_exit, "drift") == 0 ||
         std::strcmp(inner_exit, "itercap") == 0 ||
         std::strcmp(inner_exit, "cycle") == 0) &&
        std::isfinite(max_gp_force) && std::isfinite(oracle_force) &&
        has_force_tolerance && oracle_force <= conv_tol &&
        max_gp_force > conv_tol;
    const bool oracle_mismatch_exceeds_inner_resolution =
        conv_tol >= 0.0 && inner_conv_tol > 0.0 &&
        std::isfinite(oracle_force) && std::isfinite(conv_tol) &&
        std::isfinite(inner_conv_tol) &&
        (oracle_force - conv_tol) > inner_conv_tol;
    if (surrogate_chaos) return true;
    return has_force_tolerance && std::isfinite(oracle_force) &&
           (gp_force_fixed || trust_fixed) &&
           oracle_mismatch_exceeds_inner_resolution;
}

bool shouldFlagMmfHandoffTrap(double gp_force, double oracle_force,
                              double handoff_threshold)
{
    return std::isfinite(gp_force) && std::isfinite(oracle_force) &&
           std::isfinite(handoff_threshold) && handoff_threshold > 0.0 &&
           gp_force <= handoff_threshold && oracle_force > handoff_threshold;
}

bool shouldInvalidateOieClimbRestartSnapshot(
    bool ci_active, bool oracle_updates_current_path, int oracle_idx,
    int ci_idx, double gp_force, double oracle_force, double conv_tol,
    double inner_conv_tol, const char* inner_exit)
{
    return ci_active && oracle_updates_current_path && oracle_idx == ci_idx &&
           shouldFlagGpMinTrap(gp_force, oracle_force, conv_tol, inner_conv_tol,
                               inner_exit);
}

std::optional<double> oieBbForceStepLength(
    const Eigen::VectorXd& previous_position,
    const Eigen::VectorXd& previous_force,
    const Eigen::VectorXd& current_position,
    const Eigen::VectorXd& current_force)
{
    if (previous_position.size() == 0 ||
        previous_position.size() != current_position.size() ||
        previous_force.size() != current_force.size() ||
        previous_force.size() != current_position.size()) {
        return std::nullopt;
    }
    if (!previous_position.allFinite() || !current_position.allFinite() ||
        !previous_force.allFinite() || !current_force.allFinite()) {
        return std::nullopt;
    }

    const Eigen::VectorXd s = current_position - previous_position;
    const Eigen::VectorXd dforce = current_force - previous_force;
    const double numerator = s.squaredNorm();
    const double denominator = -s.dot(dforce);
    if (!(numerator > 0.0) || !std::isfinite(numerator) ||
        !(denominator > 0.0) || !std::isfinite(denominator)) {
        return std::nullopt;
    }

    const double alpha = numerator / denominator;
    if (!(alpha > 0.0) || !std::isfinite(alpha)) return std::nullopt;
    return alpha;
}

MeasuredBandRecoveryState::MeasuredBandRecoveryState(int n_images)
    : inverse_curvature_(static_cast<std::size_t>(std::max(0, n_images)),
                         std::numeric_limits<double>::quiet_NaN())
{
}

bool MeasuredBandRecoveryState::observeAcceptedStep(
    int image_index, const Eigen::VectorXd& previous_position,
    const Eigen::VectorXd& previous_force,
    const Eigen::VectorXd& current_position,
    const Eigen::VectorXd& current_force)
{
    if (image_index < 0 ||
        image_index >= static_cast<int>(inverse_curvature_.size())) {
        return false;
    }
    const auto alpha = oieBbForceStepLength(previous_position, previous_force,
                                            current_position, current_force);
    if (!alpha) return false;
    inverse_curvature_[static_cast<std::size_t>(image_index)] = *alpha;
    return true;
}

double MeasuredBandRecoveryState::inverseCurvature(
    int image_index, double fallback) const noexcept
{
    if (image_index < 0 ||
        image_index >= static_cast<int>(inverse_curvature_.size())) {
        return fallback;
    }
    const double learned =
        inverse_curvature_[static_cast<std::size_t>(image_index)];
    return learned > 0.0 && std::isfinite(learned) ? learned : fallback;
}

void MeasuredBandRecoveryState::reset() noexcept
{
    std::fill(inverse_curvature_.begin(), inverse_curvature_.end(),
              std::numeric_limits<double>::quiet_NaN());
}

std::optional<double> measuredSecantBacktrackFraction(
    const Eigen::VectorXd& source_position, const Eigen::VectorXd& source_force,
    const Eigen::VectorXd& trial_position, const Eigen::VectorXd& trial_force)
{
    if (source_position.size() == 0 ||
        source_position.size() != trial_position.size() ||
        source_force.size() != trial_force.size() ||
        source_force.size() != source_position.size()) {
        return std::nullopt;
    }
    if (!source_position.allFinite() || !trial_position.allFinite() ||
        !source_force.allFinite() || !trial_force.allFinite()) {
        return std::nullopt;
    }

    const Eigen::VectorXd step = trial_position - source_position;
    const double source_directional_force = step.dot(source_force);
    const double directional_curvature = -step.dot(trial_force - source_force);
    if (!(step.squaredNorm() > 0.0) || !(source_directional_force > 0.0) ||
        !(directional_curvature > source_directional_force) ||
        !std::isfinite(source_directional_force) ||
        !std::isfinite(directional_curvature)) {
        return std::nullopt;
    }

    const double fraction = source_directional_force / directional_curvature;
    if (!(fraction > 0.0 && fraction < 1.0) || !std::isfinite(fraction)) {
        return std::nullopt;
    }
    return fraction;
}

MeasuredResidualStepAssessment assessMeasuredResidualStep(
    const Eigen::VectorXd& source_position, const Eigen::VectorXd& source_force,
    double source_residual, const Eigen::VectorXd& trial_position,
    const Eigen::VectorXd& trial_force, double trial_residual,
    bool trial_certificate)
{
    MeasuredResidualStepAssessment assessment;
    if (trial_certificate && std::isfinite(source_residual) &&
        std::isfinite(trial_residual) && source_residual >= 0.0 &&
        trial_residual < source_residual) {
        assessment.action = MeasuredResidualStepAction::Accept;
        return assessment;
    }

    assessment.backtrack_fraction = measuredSecantBacktrackFraction(
        source_position, source_force, trial_position, trial_force);
    if (assessment.backtrack_fraction) {
        assessment.action = MeasuredResidualStepAction::Backtrack;
    }
    return assessment;
}

bool AdjacentMepRecoveryState::arm(const NEBPath& path, int ci_idx,
                                   int target_idx, double force_tol)
{
    if (ci_idx <= 0 || ci_idx >= path.numImages() - 1 ||
        (target_idx != ci_idx - 1 && target_idx != ci_idx + 1) ||
        target_idx <= 0 || target_idx >= path.numImages() - 1 ||
        !(std::isfinite(force_tol) && force_tol > 0.0)) {
        clear();
        return false;
    }
    if (target_idx_ == target_idx && hasPendingTrial() &&
        activeFor(path, ci_idx)) {
        force_tol_ = force_tol;
        return true;
    }
    const bool retains_measured_curvature =
        ci_idx_ == ci_idx && target_idx_ == target_idx;
    const auto measured_inverse_curvature =
        retains_measured_curvature ? measured_inverse_curvature_ : std::nullopt;
    clear();
    const Image& source = path.image(target_idx);
    Eigen::VectorXd source_force = ciPerpendicularForceVector(path, target_idx);
    const double source_residual =
        source_force.size() > 0 && source_force.allFinite()
            ? source_force.lpNorm<Eigen::Infinity>()
            : std::numeric_limits<double>::quiet_NaN();
    if (!source.evaluated || source.positions.size() == 0 ||
        source_force.size() != source.positions.size() ||
        !std::isfinite(source_residual) || source_residual < force_tol) {
        return false;
    }

    ci_idx_ = ci_idx;
    target_idx_ = target_idx;
    force_tol_ = force_tol;
    source_residual_ = source_residual;
    ci_position_ = path.image(ci_idx).positions;
    source_path_images_.reserve(static_cast<std::size_t>(path.numImages()));
    for (int i = 0; i < path.numImages(); ++i) {
        source_path_images_.push_back(path.image(i));
    }
    source_image_ = source;
    source_tangent_ = path.tangentAt(target_idx);
    if (source_tangent_.size() == source.positions.size() &&
        source_tangent_.allFinite()) {
        const double tangent_norm = source_tangent_.norm();
        if (tangent_norm > 0.0) source_tangent_ /= tangent_norm;
    } else {
        source_tangent_.resize(0);
    }
    source_perpendicular_force_ = std::move(source_force);
    measured_inverse_curvature_ = measured_inverse_curvature;
    return true;
}

void AdjacentMepRecoveryState::clear() noexcept
{
    ci_idx_ = -1;
    target_idx_ = -1;
    force_tol_ = 0.0;
    source_residual_ = std::numeric_limits<double>::quiet_NaN();
    ci_position_.resize(0);
    source_path_images_.clear();
    source_image_ = Image{};
    source_tangent_.resize(0);
    source_perpendicular_force_.resize(0);
    pending_trial_position_.resize(0);
    measured_inverse_curvature_.reset();
}

bool AdjacentMepRecoveryState::activeFor(const NEBPath& path, int ci_idx) const
{
    return ci_idx_ == ci_idx && ci_idx > 0 && ci_idx < path.numImages() - 1 &&
           target_idx_ > 0 && target_idx_ < path.numImages() - 1 &&
           positionsCoincide(ci_position_, path.image(ci_idx).positions) &&
           positionsCoincide(source_image_.positions,
                             path.image(target_idx_).positions);
}

double AdjacentMepRecoveryState::deficit() const noexcept
{
    if (!(force_tol_ > 0.0) || !std::isfinite(force_tol_) ||
        !std::isfinite(source_residual_)) {
        return 0.0;
    }
    return source_residual_ / force_tol_;
}

bool AdjacentMepRecoveryState::stageTrial(const NEBPath& path)
{
    if (target_idx_ <= 0 || target_idx_ >= path.numImages() - 1) {
        return false;
    }
    const Eigen::VectorXd& positions = path.image(target_idx_).positions;
    if (positions.size() != source_image_.positions.size() ||
        !positions.allFinite() ||
        positionsCoincide(positions, source_image_.positions)) {
        return false;
    }
    pending_trial_position_ = positions;
    return true;
}

bool AdjacentMepRecoveryState::setPendingTrialPosition(
    Eigen::VectorXd positions)
{
    if (positions.size() != source_image_.positions.size() ||
        !positions.allFinite() ||
        positionsCoincide(positions, source_image_.positions)) {
        return false;
    }
    pending_trial_position_ = std::move(positions);
    return true;
}

bool AdjacentMepRecoveryState::backtrackPendingTrial(double fraction)
{
    if (!hasPendingTrial() || !(fraction > 0.0 && fraction < 1.0) ||
        !std::isfinite(fraction)) {
        return false;
    }
    return setPendingTrialPosition(
        source_image_.positions +
        fraction * (pending_trial_position_ - source_image_.positions));
}

bool AdjacentMepRecoveryState::restoreTargetSource(NEBPath& path) const
{
    if (target_idx_ <= 0 || target_idx_ >= path.numImages() - 1 ||
        source_image_.positions.size() == 0 ||
        source_image_.positions.size() !=
            path.image(target_idx_).positions.size()) {
        return false;
    }
    Image& target = path.image(target_idx_);
    target.positions = source_image_.positions;
    target.energy = source_image_.energy;
    target.gradient = source_image_.gradient;
    target.evaluated = source_image_.evaluated;
    return true;
}
bool AdjacentMepRecoveryState::restoreSource(NEBPath& path) const
{
    if (target_idx_ <= 0 || target_idx_ >= path.numImages() - 1 ||
        source_image_.positions.size() == 0 ||
        source_path_images_.size() !=
            static_cast<std::size_t>(path.numImages())) {
        return false;
    }
    for (int i = 0; i < path.numImages(); ++i) {
        if (source_path_images_[static_cast<std::size_t>(i)].positions.size() !=
            path.image(i).positions.size()) {
            return false;
        }
    }
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i) = source_path_images_[static_cast<std::size_t>(i)];
    }
    Image& target = path.image(target_idx_);
    target.positions = source_image_.positions;
    target.energy = source_image_.energy;
    target.gradient = source_image_.gradient;
    target.evaluated = source_image_.evaluated;
    path.computeNEBForces();
    return true;
}

AdjacentMepTrialAssessment AdjacentMepRecoveryState::assessPendingTrial(
    const NEBPath& source_path, double trial_energy,
    const Eigen::VectorXd& trial_gradient, double energy_force_tol) const
{
    AdjacentMepTrialAssessment assessment;
    if (!hasPendingTrial() || ci_idx_ <= 0 ||
        ci_idx_ >= source_path.numImages() - 1 || target_idx_ <= 0 ||
        target_idx_ >= source_path.numImages() - 1 ||
        trial_gradient.size() != pending_trial_position_.size() ||
        !std::isfinite(trial_energy) || !trial_gradient.allFinite()) {
        return assessment;
    }

    NEBPath trial_path = source_path;
    Image& trial = trial_path.image(target_idx_);
    trial.positions = pending_trial_position_;
    trial.energy = trial_energy;
    trial.gradient = trial_gradient;
    trial.evaluated = true;
    assessment.perpendicular_force =
        ciPerpendicularForceVector(trial_path, target_idx_);
    if (assessment.perpendicular_force.size() > 0 &&
        assessment.perpendicular_force.allFinite()) {
        assessment.residual =
            assessment.perpendicular_force.lpNorm<Eigen::Infinity>();
    }
    assessment.saddle_energy_certificate = hasTruePesSaddleEnergyCertificate(
        trial_path, ci_idx_, energy_force_tol);
    assessment.step = assessMeasuredResidualStep(
        source_image_.positions, source_perpendicular_force_, source_residual_,
        pending_trial_position_, assessment.perpendicular_force,
        assessment.residual, assessment.saddle_energy_certificate);
    return assessment;
}

AdjacentMepTrialAssessment AdjacentMepRecoveryState::observePendingTrial(
    const NEBPath& source_path, double trial_energy,
    const Eigen::VectorXd& trial_gradient, double energy_force_tol)
{
    AdjacentMepTrialAssessment assessment = assessPendingTrial(
        source_path, trial_energy, trial_gradient, energy_force_tol);
    retainMeasuredInverseCurvature(trial_gradient);
    return assessment;
}

void AdjacentMepRecoveryState::retainMeasuredInverseCurvature(
    const Eigen::VectorXd& trial_gradient)
{
    if (source_tangent_.size() != trial_gradient.size() ||
        !trial_gradient.allFinite()) {
        return;
    }
    Eigen::VectorXd trial_perpendicular_force = -trial_gradient;
    trial_perpendicular_force -=
        trial_perpendicular_force.dot(source_tangent_) * source_tangent_;
    const auto measured_inverse_curvature = oieBbForceStepLength(
        source_image_.positions, source_perpendicular_force_,
        pending_trial_position_, trial_perpendicular_force);
    if (measured_inverse_curvature) {
        measured_inverse_curvature_ = measured_inverse_curvature;
    }
}

bool AdjacentMepRecoveryState::commitPendingTrial(
    NEBPath& path, double trial_energy, const Eigen::VectorXd& trial_gradient)
{
    if (!hasPendingTrial() || target_idx_ <= 0 ||
        target_idx_ >= path.numImages() - 1 ||
        trial_gradient.size() != pending_trial_position_.size() ||
        !std::isfinite(trial_energy) || !trial_gradient.allFinite()) {
        return false;
    }
    Image& target = path.image(target_idx_);
    target.positions = pending_trial_position_;
    target.energy = trial_energy;
    target.gradient = trial_gradient;
    target.evaluated = true;
    path.computeNEBForces();
    retainMeasuredInverseCurvature(trial_gradient);
    return true;
}

/// A measured climbing-image step for the tolerance edge. The surrogate
/// band cannot converge a climbing image whose measured force is above
/// tolerance when the surrogate's own force error at that point exceeds
/// the remaining residual: its relaxation walks the image within the
/// model's error, measured (17_claisen: 20 outers at 0.056-0.066 eV/A
/// against 0.0514, the surrogate climbing force at 0.14). The step is
/// the trust-region minimizer of the modified quadratic model on the
/// surrogate Hessian's spectrum with the measured gradient as the force,
/// the lowest curvature reversed; the caller holds the image through the
/// next surrogate relaxation and measures it there.
bool applyOieMeasuredClimbingImageStep(
    NEBPath& path, int image_idx, ActiveLearningSession& session,
    NEBOracle& oracle, int& oracle_calls, bool project_rotations,
    double conv_tol, double max_radius, double& radius,
    bool surrogate_measured_non_descent, int outer, bool verbose,
    const std::array<double, 9>& cell,
    const geometry::ElementPairContactFloor& contact_floor,
    bool* marginal_progress)
{
    if (marginal_progress != nullptr) *marginal_progress = false;
    if (image_idx <= 0 || image_idx >= path.numImages() - 1) return false;
    Image& image = path.image(image_idx);
    if (!std::isfinite(radius) || radius < 0.0) return false;
    const Eigen::Index dof = image.positions.size();
    if (!image.evaluated || image.gradient.size() != dof || dof % 3 != 0 ||
        !image.gradient.allFinite() || !image.positions.allFinite() ||
        !(std::isfinite(conv_tol) && conv_tol >= 0.0))
        return false;
    const double true_force = path.forceMagnitude(image.gradient);
    if (!(true_force > conv_tol)) return false;
    auto model = session.acquireGlobalModel();
    gpr::Observation probe;
    probe.R.resize(1, dof);
    probe.R.row(0) = image.positions.transpose();
    model.gp().calculatePotentialDispatched(probe);
    if (probe.G.rows() < 1 || probe.G.cols() != dof ||
        !probe.G.row(0).allFinite())
        return false;
    const Eigen::VectorXd model_error_vector =
        probe.G.row(0).transpose() - image.gradient;
    const double model_error = path.forceMagnitude(model_error_vector);
    // A step the oracle measured worse than its origin was rejected and
    // halved the radius (the trust-region contraction); a step measured
    // better, or a new best climb, restores the full radius. Below the
    // coordinate resolution there is no step left to take.
    if (!(radius > 0.0) || radius * radius <= 1.0e-12) return false;
    // A surrogate walk from this point that the oracle measured as
    // non-descent is the same evidence as a model error above the
    // residual: the model cannot converge the image from here on its own.
    if (!surrogate_measured_non_descent &&
        !(model_error > true_force - conv_tol))
        return false;
    // The physical subspace: the complement of the rigid motions.
    const Eigen::MatrixXd rigid =
        dimer::rigid_motion_basis(probe.R, project_rotations);
    Eigen::MatrixXd Q;
    if (rigid.cols() > 0 && rigid.cols() < dof) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(rigid);
        const Eigen::MatrixXd full = qr.householderQ();
        Q = full.rightCols(dof - rigid.cols());
    } else if (rigid.cols() == 0) {
        Q = Eigen::MatrixXd::Identity(dof, dof);
    } else {
        return false;
    }
    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
    const bool have_prepared =
        model.gp().prepareMeanHessianVectorHssvd(probe.R, prepared);
    Eigen::MatrixXd HQ;
    bool have_block = have_prepared &&
                      model.gp().applyMeanHessianBlockHssvd(prepared, Q, HQ) &&
                      HQ.rows() == dof && HQ.cols() == Q.cols() &&
                      HQ.allFinite();
    if (!have_block) {
        HQ.resize(dof, Q.cols());
        for (Eigen::Index c = 0; c < Q.cols(); ++c) {
            Eigen::VectorXd hv;
            const Eigen::VectorXd q = Q.col(c);
            const bool ok =
                have_prepared
                    ? model.gp().applyMeanHessianVectorHssvd(prepared, q, hv)
                    : model.gp().calculateMeanHessianVectorDispatched(probe.R,
                                                                      q, hv);
            if (!ok || hv.size() != dof || !hv.allFinite()) return false;
            HQ.col(c) = hv;
        }
    }
    Eigen::MatrixXd Hsub = Q.transpose() * HQ;
    Hsub = (0.5 * (Hsub + Hsub.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hsub);
    if (es.info() != Eigen::Success || es.eigenvalues().size() == 0 ||
        !(es.eigenvalues()(0) < 0.0))
        return false;
    const gpr::optim::SpectralTrustRegionStep solved =
        gpr::optim::spectralTrustRegionStep(
            es.eigenvalues(), Eigen::MatrixXd(Q * es.eigenvectors()), 0,
            Eigen::VectorXd(-image.gradient), radius, {});
    if (!solved.valid) return false;
    // The step and its measurement are one action. A stepped image left
    // for the next outer's acquisition was restored to its measured
    // geometry by the drift bookkeeping and refused by three acquisition
    // gates in turn; measured here, the row enters the session and the
    // image carries its true force into the next convergence check.
    const Eigen::VectorXd stepped = contact_floor.limitStep(
        image.positions, Eigen::VectorXd(image.positions + solved.step), cell);
    const double stepped_length = (stepped - image.positions).norm();
    if (stepped_length * stepped_length <= 1.0e-12 ||
        contact_floor.violated(stepped, cell)) {
        radius = 0.0;
        return false;
    }
    double energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd gradient;
    try {
        std::tie(energy, gradient) = evaluateOieOraclePosition(stepped, oracle);
    } catch (const OracleSessionRestartRequested&) {
        throw;
    } catch (const std::exception& error) {
        if (verbose) {
            std::cout << "[oie-measured-step] outer=" << outer
                      << " image=" << image_idx
                      << " oracle refused the stepped geometry: "
                      << error.what() << std::endl;
        }
        return false;
    }
    ++oracle_calls;
    if (!std::isfinite(energy) || gradient.size() != dof ||
        !gradient.allFinite())
        return false;
    const double stepped_force = path.forceMagnitude(gradient);
    // The row is information either way; the image moves only when the
    // oracle measured the step as progress.
    session.appendObservation(image_idx, stepped, energy, gradient);
    session.refreshCovarianceCache();
    const bool accepted = stepped_force < true_force;
    // The step is aimed at the zero of the force, so the model predicts the
    // whole residual is removed. A step that removes less than a tenth of the
    // force above tolerance shows the model has no predictive power at this
    // length: only the shrinking radius made the force fall. Restoring the
    // full radius then repeats the same sequence of rejected halvings from
    // a point that has not moved.
    const bool marginal = accepted && (true_force - stepped_force) <
                                          0.1 * (true_force - conv_tol);
    if (marginal_progress != nullptr) *marginal_progress = marginal;
    if (accepted) {
        image.positions = stepped;
        image.energy = energy;
        image.gradient = gradient;
        image.evaluated = true;
        path.computeNEBForces();
        radius = marginal ? 0.0 : max_radius;
    } else {
        // The trust-region contraction; the halvings end at the coordinate
        // resolution, and a new best climb restores the radius.
        radius = 0.5 * std::min(radius, stepped_length);
    }
    if (verbose) {
        std::cout << "[oie-measured-step] outer=" << outer
                  << " image=" << image_idx << " true_force=" << true_force
                  << " model_error=" << model_error << " tolerance=" << conv_tol
                  << " length=" << stepped_length
                  << " proposed_length=" << solved.length
                  << " sigma=" << solved.sigma
                  << " lowest_curvature=" << es.eigenvalues()(0)
                  << " flat=" << solved.flat
                  << " stepped_force=" << stepped_force
                  << (accepted ? " accepted" : " rejected")
                  << " next_radius=" << radius << std::endl;
    }
    return accepted;
}

bool applyOieBbForceCorrection(NEBPath& path, int image_idx,
                               const Eigen::VectorXd& previous_position,
                               const Eigen::VectorXd& previous_force,
                               const Eigen::VectorXd& current_force,
                               double conv_tol, double max_step)
{
    if (image_idx <= 0 || image_idx >= path.numImages() - 1) return false;
    Image& image = path.image(image_idx);
    if (current_force.size() != image.positions.size()) return false;
    if (!(std::isfinite(conv_tol) && conv_tol >= 0.0)) return false;
    if (!(std::isfinite(max_step) && max_step > 0.0)) return false;
    if (!current_force.allFinite()) return false;
    const double force_norm = current_force.norm();
    if (!(std::isfinite(force_norm) && force_norm > conv_tol)) return false;

    const auto alpha = oieBbForceStepLength(previous_position, previous_force,
                                            image.positions, current_force);
    if (!alpha) return false;
    Eigen::VectorXd step = *alpha * current_force;
    if (!step.allFinite()) return false;
    step = limitBandMotion(step, image.positions.size(), max_step);
    if (step.size() != image.positions.size() || step.squaredNorm() == 0.0) {
        return false;
    }

    image.positions += step;
    image.evaluated = false;
    return true;
}

bool shouldApplyOieTrueForceBbCorrection(
    bool ci_active, bool current_ci_oracle_updates_path, int current_ci_idx,
    int previous_ci_idx, double current_ci_force, double previous_ci_force,
    bool true_saddle_energy_certificate)
{
    if (!ci_active || !current_ci_oracle_updates_path) return false;
    if (!true_saddle_energy_certificate) return false;
    if (current_ci_idx <= 0 || previous_ci_idx <= 0 ||
        current_ci_idx != previous_ci_idx) {
        return false;
    }
    if (!(std::isfinite(current_ci_force) && current_ci_force >= 0.0 &&
          std::isfinite(previous_ci_force) && previous_ci_force >= 0.0)) {
        return false;
    }
    return current_ci_force >
           std::nextafter(previous_ci_force,
                          std::numeric_limits<double>::infinity());
}

double oieGpInnerTolerance(const GPNEBConfig& config,
                           double smallest_oracle_force, bool ci_active)
{
    // The inner GP relaxation is a surrogate fixed-point solve; the outer
    // convergence certificate is still the true oracle force. Keep the
    // surrogate tolerance strictly below the oracle tolerance so a
    // GP-stationary climbing image must be refined before the true-force
    // certificate can pass. The configured divisor supplies that separation,
    // including the climbing-image-only branch.
    const double margin_divisor =
        (config.gp_tol_divisor > 1.0 && std::isfinite(config.gp_tol_divisor))
            ? config.gp_tol_divisor
            : 10.0;
    const double floor_tol =
        (config.conv_tol > 0.0 && std::isfinite(config.conv_tol))
            ? config.conv_tol / margin_divisor
            : ((config.inner_conv_tol > 0.0 &&
                std::isfinite(config.inner_conv_tol))
                   ? config.inner_conv_tol
                   : 0.0);
    // CI-only acceptance is on the true PES at conv_tol. Chase GP to the
    // same oracle threshold so the inner loop exits to a true-force check
    // rather than burning itercap when CI GP plateaus between floor_tol and
    // conv_tol (Baker 18: ci_gp~0.05–0.13, floor=conv/10, exit=itercap every
    // outer while max_gp_F stays O(1)).
    if (ci_active && config.climbing_image_converged_only) {
        return (config.conv_tol > 0.0 && std::isfinite(config.conv_tol))
                   ? config.conv_tol
                   : floor_tol;
    }
    if (!(config.gp_tol_divisor > 0.0) ||
        !std::isfinite(smallest_oracle_force) ||
        !(smallest_oracle_force > 0.0) || !(config.conv_tol > 0.0)) {
        return floor_tol;
    }

    const double ratio =
        std::clamp(smallest_oracle_force / config.conv_tol, 1.0, 10.0);
    const double t = 1.0 - (ratio - 1.0) / 9.0;
    const double divisor = 2.0 + t * (config.gp_tol_divisor - 2.0);
    if (!(divisor > 0.0) || !std::isfinite(divisor)) return floor_tol;
    return std::max(floor_tol, smallest_oracle_force / divisor);
}

double oieGpForceErrorTolerance(const GPNEBConfig& config,
                                double inner_tolerance, double oracle_force,
                                double predicted_force, double force_error)
{
    if (!(config.conv_tol > 0.0) || !std::isfinite(config.conv_tol) ||
        !std::isfinite(oracle_force) || !std::isfinite(predicted_force) ||
        !std::isfinite(force_error) || force_error < 0.0 ||
        oracle_force <= config.conv_tol ||
        !(predicted_force < config.conv_tol)) {
        return inner_tolerance;
    }
    const double divisor =
        config.gp_tol_divisor > 1.0 && std::isfinite(config.gp_tol_divisor)
            ? config.gp_tol_divisor
            : 10.0;
    // The measured residual consumes part of the true-force tolerance:
    // ||F_true|| <= ||F_GP|| + ||F_true - F_GP||. This local error budget
    // tightens a false surrogate convergence; the outer oracle still
    // certifies every candidate. The configured floor bounds inner work.
    return std::min(inner_tolerance, std::max(config.conv_tol / divisor,
                                              config.conv_tol - force_error));
}

void OieMeasuredForceMargin::observe(int image_index, double oracle_force,
                                     double force_error)
{
    image_index_ = image_index;
    oracle_force_ = oracle_force;
    force_error_ = force_error;
}

double OieMeasuredForceMargin::tolerance(const GPNEBConfig& config,
                                         int image_index,
                                         double inner_tolerance,
                                         double predicted_force) const
{
    if (image_index != image_index_) return inner_tolerance;
    // A measured force within one stopping tolerance of convergence can
    // cross the threshold during relaxation even when its initial GP force
    // is outside it. Retain its error through that crossing. Further away,
    // retain the residual only if its interval reaches the threshold.
    if (oracle_force_ - config.conv_tol > config.conv_tol &&
        oracle_force_ - force_error_ > config.conv_tol)
        return inner_tolerance;
    return oieGpForceErrorTolerance(config, inner_tolerance, oracle_force_,
                                    predicted_force, force_error_);
}

double oieGpRelaxationForce(const GPNEBConfig& config, bool ci_active,
                            double chain_force, double ci_force,
                            bool ci_saddle_energy_certified)
{
    // Measured energy certificates belong to outer acceptance. Surrogate
    // relaxation precedes that measurement and follows the active phase.
    (void)ci_saddle_energy_certified;
    if (ci_active && config.climbing_image_converged_only) {
        return ci_force;
    }
    return chain_force;
}

bool oieGpInnerForceConverged(bool climbing_only_phase, double relaxation_force,
                              double chain_force, double relaxation_tolerance,
                              double chain_tolerance)
{
    return relaxation_force < relaxation_tolerance &&
           (climbing_only_phase || chain_force < chain_tolerance);
}

OieRelaxableForceMeasure measureOieRelaxableForces(const NEBPath& path,
                                                   int ci_image_idx,
                                                   int fixed_image_idx)
{
    OieRelaxableForceMeasure measure;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (i == fixed_image_idx) continue;
        const double force = path.forceMagnitude(path.nebForce(i));
        if (!std::isfinite(force)) {
            measure.max_force = std::numeric_limits<double>::infinity();
        } else {
            measure.max_force = std::max(measure.max_force, force);
        }
        // The climbing reflection can redistribute forces between atoms.
        // Saddle stationarity uses the physical gradient in the same norm
        // as the true-surface convergence check.
        if (i == ci_image_idx) {
            measure.climbing_force =
                path.image(i).is_climbing ? path.saddleForce(i) : force;
        }
    }
    if (ci_image_idx == fixed_image_idx) {
        measure.climbing_force = measure.max_force;
    }
    return measure;
}

bool isImageWithinTrainingTrust(const Eigen::VectorXd& positions,
                                const gpr::Observation& training_obs,
                                const gpr::TrustRadius& trust,
                                double trust_threshold)
{
    if (!(trust_threshold >= 0.0) || training_obs.R.rows() == 0 ||
        training_obs.R.cols() != positions.size()) {
        return false;
    }
    const double distance = trust.distanceToTraining(positions);
    return gpr::numerics::withinThreshold(distance, trust_threshold);
}

bool imageWithinSurrogateTrust(const Eigen::VectorXd& positions,
                               const gpr::AtomsConfiguration& atoms_config,
                               const gpr::Observation& global_observations,
                               const gpr::SexpatCF& global_kernel,
                               const gpr::Observation& trust_observations,
                               const gpr::TrustRadius& trust,
                               std::optional<double> measured_radius)
{
    if (measured_radius &&
        !isImageWithinTrainingTrust(positions, trust_observations, trust,
                                    *measured_radius))
        return false;
    return imageWithinPredictionKernelSupport(
        positions, atoms_config, global_observations, global_kernel);
}

bool clipImageToOuterTrust(Eigen::VectorXd& positions,
                           const gpr::Observation& training_obs,
                           const gpr::TrustRadius& trust,
                           double trust_threshold)
{
    if (!(trust_threshold > 0.0) || training_obs.R.rows() == 0 ||
        training_obs.R.cols() != positions.size()) {
        return false;
    }
    const double dist = trust.distanceToTraining(positions);
    if (!std::isfinite(dist) ||
        gpr::numerics::withinThreshold(dist, trust_threshold)) return false;

    const std::vector<int> nearest = trust.kNearestIndices(positions, 1);
    if (nearest.empty()) return false;

    const Eigen::VectorXd nearest_position =
        training_obs.R.row(nearest.front()).transpose();
    Eigen::VectorXd projected;
    if (!trust.projectLineToTrustBoundary(nearest_position, positions,
                                          trust_threshold, projected)) {
        return false;
    }
    positions = projected;
    return true;
}

ProposalAcquisitionTarget prepareOieBoundaryAcquisition(
    ProposalAcquisitionTarget target, const gpr::Observation& training_obs,
    const gpr::TrustRadius& trust, double trust_threshold)
{
    if (!target || !target.positions.allFinite()) return {};
    (void)clipImageToOuterTrust(target.positions, training_obs, trust,
                                trust_threshold);
    if (!isImageWithinTrainingTrust(target.positions, training_obs, trust,
                                    trust_threshold) ||
        hasPosition(training_obs, target.positions)) {
        return {};
    }
    return target;
}

bool imageWithinPredictionKernelSupport(
    const Eigen::VectorXd& positions,
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::Observation& global_observations,
    const gpr::FieldMatrixd& global_length_scale,
    const gpr::Observation* local_observations,
    const gpr::FieldMatrixd* local_length_scale)
{
    const bool use_local = local_observations && local_length_scale;
    const gpr::Observation& observations =
        use_local ? *local_observations : global_observations;
    const gpr::FieldMatrixd& length_scale =
        use_local ? *local_length_scale : global_length_scale;
    if (length_scale.size() == 0) return true;
    if (observations.R.rows() == 0 ||
        observations.R.cols() != positions.size()) {
        return false;
    }

    gpr::Coord probe_row(1, positions.size());
    probe_row.row(0) = positions.transpose();
    aux::Distance kernel_distance;
    gpr::FieldMatrixd kernel_distance_matrix;
    kernel_distance.dist_at(probe_row, observations.R, atoms_config,
                            length_scale, kernel_distance_matrix);
    for (Eigen::Index c = 0; c < kernel_distance_matrix.cols(); ++c) {
        // Correlation distance 1 is the support boundary. A last-bit
        // step past it is still inside: leaving opens a kernel-drift
        // acquisition.
        if (gpr::numerics::withinThreshold(kernel_distance_matrix(0, c),
                                           1.0)) {
            return true;
        }
    }
    return false;
}

bool imageWithinPredictionKernelSupport(
    const Eigen::VectorXd& positions,
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::Observation& global_observations,
    const gpr::SexpatCF& global_kernel,
    const gpr::Observation* local_observations,
    const gpr::SexpatCF* local_kernel)
{
    const bool use_local = local_observations && local_kernel;
    const auto& observations =
        use_local ? *local_observations : global_observations;
    const auto& kernel = use_local ? *local_kernel : global_kernel;
    if (kernel.getLengthScaleRef().size() == 0) return true;
    if (observations.R.rows() == 0 ||
        observations.R.cols() != positions.size()) {
        return false;
    }
    const gpr::Coord probe = positions.transpose();
    gpr::FieldMatrixd distances;
    kernel.correlationDistances(probe, observations.R, atoms_config, distances);
    for (Eigen::Index j = 0; j < distances.cols(); ++j) {
        if (gpr::numerics::withinThreshold(distances(0, j), 1.0)) {
            return true;
        }
    }
    return false;
}

namespace {

bool validPoolingVariance(double variance)
{
    return variance >= 0.0 && std::isfinite(variance);
}

bool finiteGradient(const Eigen::VectorXd& gradient)
{
    return gradient.size() > 0 && gradient.allFinite();
}

double productGaussianMean(double global_value, double global_variance,
                           double local_value, double local_variance)
{
    if (global_variance <= local_variance) {
        const double ratio = global_variance / local_variance;
        return (global_value + local_value * ratio) / (1.0 + ratio);
    }
    const double ratio = local_variance / global_variance;
    return (global_value * ratio + local_value) / (1.0 + ratio);
}

Eigen::VectorXd productGaussianMean(const Eigen::VectorXd& global_value,
                                    double global_variance,
                                    const Eigen::VectorXd& local_value,
                                    double local_variance)
{
    if (global_variance <= local_variance) {
        const double ratio = global_variance / local_variance;
        return (global_value + local_value * ratio) / (1.0 + ratio);
    }
    const double ratio = local_variance / global_variance;
    return (global_value * ratio + local_value) / (1.0 + ratio);
}

double productGaussianVariance(double global_variance, double local_variance)
{
    if (global_variance <= local_variance) {
        return global_variance / (1.0 + global_variance / local_variance);
    }
    return local_variance / (1.0 + local_variance / global_variance);
}

}  // namespace

bool precisionPoolEnergyGradient(double global_energy,
                                 const Eigen::VectorXd& global_gradient,
                                 double global_variance, double local_energy,
                                 const Eigen::VectorXd& local_gradient,
                                 double local_variance, double& pooled_energy,
                                 Eigen::VectorXd& pooled_gradient)
{
    const bool global_ok = std::isfinite(global_energy) &&
                           finiteGradient(global_gradient) &&
                           validPoolingVariance(global_variance);
    const bool local_ok = std::isfinite(local_energy) &&
                          finiteGradient(local_gradient) &&
                          validPoolingVariance(local_variance);

    if (global_ok && local_ok) {
        if (global_variance == 0.0 && local_variance == 0.0) {
            if (global_energy != local_energy ||
                global_gradient.size() != local_gradient.size() ||
                !global_gradient.isApprox(local_gradient, 0.0)) {
                return false;
            }
            pooled_energy = global_energy;
            pooled_gradient = global_gradient;
            return true;
        }
        if (global_variance == 0.0) {
            pooled_energy = global_energy;
            pooled_gradient = global_gradient;
        } else if (local_variance == 0.0) {
            pooled_energy = local_energy;
            pooled_gradient = local_gradient;
        } else {
            pooled_energy = productGaussianMean(global_energy, global_variance,
                                                local_energy, local_variance);
            if (global_gradient.size() == local_gradient.size()) {
                pooled_gradient =
                    productGaussianMean(global_gradient, global_variance,
                                        local_gradient, local_variance);
            } else if (global_variance <= local_variance) {
                pooled_gradient = global_gradient;
            } else {
                pooled_gradient = local_gradient;
            }
        }
        return std::isfinite(pooled_energy) && pooled_gradient.allFinite();
    }

    if (global_ok) {
        pooled_energy = global_energy;
        pooled_gradient = global_gradient;
        return true;
    }
    if (local_ok) {
        pooled_energy = local_energy;
        pooled_gradient = local_gradient;
        return true;
    }
    return false;
}

bool precisionPoolVariance(double global_variance, double local_variance,
                           double& pooled_variance)
{
    const bool global_ok = validPoolingVariance(global_variance);
    const bool local_ok = validPoolingVariance(local_variance);
    if (global_ok && local_ok) {
        pooled_variance =
            (global_variance == 0.0 || local_variance == 0.0)
                ? 0.0
                : productGaussianVariance(global_variance, local_variance);
        return pooled_variance >= 0.0 && std::isfinite(pooled_variance);
    }
    if (global_ok) {
        pooled_variance = global_variance;
        return true;
    }
    if (local_ok) {
        pooled_variance = local_variance;
        return true;
    }
    return false;
}

bool acceptTrustCertifiedProposal(
    GlobalLBFGSObjective& objective, const Eigen::VectorXd& accepted_positions,
    const std::function<bool()>& trust_at_current, int max_bisections,
    Eigen::VectorXd* rejected_positions,
    const std::function<bool(Eigen::VectorXd&)>& project_to_trust,
    const std::function<double()>& certified_step)
{
    if (rejected_positions) rejected_positions->resize(0);
    const Eigen::VectorXd proposed_positions = objective.positions();
    auto certified = [&]() {
        // Inner-loop certification guards against extrapolation by
        // checking that every chain image is inside the per-image GP
        // training envelope.
        return objective.stepAdmissible(accepted_positions,
                                        objective.positions()) &&
               (!trust_at_current || trust_at_current());
    };
    if (certified()) {
        if (shouldStopOieInnerAtCoordinateResolution(accepted_positions,
                                                     proposed_positions)) {
            if (rejected_positions) *rejected_positions = proposed_positions;
            objective.setPositions(accepted_positions);
            (void)objective.refresh(false);
            return false;
        }
        return true;
    }
    auto recordRejectedPositions = [&](const Eigen::VectorXd& positions) {
        if (rejected_positions && rejected_positions->size() == 0) {
            *rejected_positions = positions;
        }
    };
    if (accepted_positions.size() != proposed_positions.size()) {
        recordRejectedPositions(proposed_positions);
        if (accepted_positions.size() == proposed_positions.size()) {
            objective.setPositions(accepted_positions);
        }
        (void)objective.refresh(false);
        return false;
    }

    objective.setPositions(accepted_positions);
    (void)objective.refresh(false);
    if (!certified()) {
        recordRejectedPositions(accepted_positions);
        return false;
    }

    Eigen::VectorXd best_positions = accepted_positions;
    bool have_certified_step = false;
    if (certified_step) {
        // Closed-form maximal certified step (TrustRadius::
        // certifiedLineStep, min over interior images): a single
        // Lipschitz-bound evaluation replaces the bisection below, at the
        // cost of being conservative (it may accept less than the true
        // trust-boundary alpha).
        const double alpha = std::clamp(certified_step(), 0.0, 1.0);
        if (alpha > 0.0) {
            const Eigen::VectorXd trial_positions =
                accepted_positions +
                alpha * (proposed_positions - accepted_positions);
            objective.setPositions(trial_positions);
            const bool trial_certified =
                objective.refresh(false) && certified();
            if (trial_certified && !shouldStopOieInnerAtCoordinateResolution(
                                       accepted_positions, trial_positions)) {
                best_positions = trial_positions;
                have_certified_step = true;
            } else if (!trial_certified) {
                recordRejectedPositions(trial_positions);
            }
        }
    } else {
        double lo = 0.0;
        double hi = 1.0;
        const int n_bisect = std::max(0, max_bisections);
        for (int iter = 0; iter < n_bisect; ++iter) {
            const double alpha = 0.5 * (lo + hi);
            const Eigen::VectorXd trial_positions =
                accepted_positions +
                alpha * (proposed_positions - accepted_positions);
            objective.setPositions(trial_positions);
            if (!objective.refresh(false)) {
                recordRejectedPositions(trial_positions);
                hi = alpha;
                continue;
            }
            if (!certified()) {
                recordRejectedPositions(trial_positions);
                hi = alpha;
                continue;
            }
            lo = alpha;
            best_positions = trial_positions;
            have_certified_step =
                alpha > 0.0 && !shouldStopOieInnerAtCoordinateResolution(
                                   accepted_positions, trial_positions);
        }
    }
    if (have_certified_step) {
        objective.setPositions(best_positions);
        (void)objective.refresh(false);
        return true;
    }
    if (project_to_trust) {
        Eigen::VectorXd projected_positions = proposed_positions;
        if (project_to_trust(projected_positions) &&
            projected_positions.size() == proposed_positions.size() &&
            !shouldStopOieInnerAtCoordinateResolution(accepted_positions,
                                                      projected_positions)) {
            objective.setPositions(projected_positions);
            if (objective.refresh(false) && certified()) {
                return true;
            }
            recordRejectedPositions(projected_positions);
        }
    }
    recordRejectedPositions(proposed_positions);
    objective.setPositions(accepted_positions);
    (void)objective.refresh(false);
    return false;
}

bool acceptPosteriorCertifiedProposal(
    GlobalLBFGSObjective& objective, const Eigen::VectorXd& accepted_positions,
    const std::function<bool()>& posterior_resolved_at_current,
    Eigen::VectorXd* rejected_positions)
{
    return acceptTrustCertifiedProposal(
        objective, accepted_positions, posterior_resolved_at_current,
        std::numeric_limits<double>::digits, rejected_positions);
}

bool shouldProbeRejectedProposalVariance(bool step_certified, bool drift_break)
{
    return !step_certified && !drift_break;
}

bool shouldLatchRejectedProposalAcquisition(bool step_certified, bool)
{
    return !step_certified;
}

int selectAcceptedDriftCurrentChainPriority(bool step_certified,
                                            bool drift_break, int drift_image,
                                            int n_images) noexcept
{
    if (!step_certified || !drift_break) return -1;
    if (drift_image <= 0 || drift_image >= n_images - 1) return -1;
    return drift_image;
}

bool isAcceptedDriftCurrentChainPriorityPending(
    int drift_image, int n_images, const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current) noexcept
{
    if (drift_image <= 0 || drift_image >= n_images - 1) return false;
    const auto contains = [drift_image](const std::vector<char>& mask) {
        return drift_image < static_cast<int>(mask.size()) &&
               mask[static_cast<std::size_t>(drift_image)] != 0;
    };
    return !contains(image_evaluated) && !contains(image_observed_current);
}

bool cumulativeTrustTravelExceeded(
    const std::vector<double>& accumulated_travel,
    const std::vector<double>& proposed_step_travel, double trust_threshold)
{
    if (!(trust_threshold > 0.0) || !std::isfinite(trust_threshold))
        return false;
    const std::size_t count =
        std::min(accumulated_travel.size(), proposed_step_travel.size());
    for (std::size_t i = 0; i < count; ++i) {
        const double accumulated = accumulated_travel[i];
        const double step = proposed_step_travel[i];
        if (!(accumulated >= 0.0) || !std::isfinite(accumulated) ||
            !(step >= 0.0) || !std::isfinite(step)) {
            continue;
        }
        const double total = accumulated + step;
        if (!std::isfinite(total) ||
            gpr::numerics::exceedsThreshold(total, trust_threshold)) return true;
    }
    return false;
}

int selectUnobservedAcquisitionIndex(
    const std::vector<double>& scores, const std::vector<char>& eligible,
    const std::vector<Eigen::VectorXd>& positions,
    const gpr::Observation& training_obs, int current_idx)
{
    const int n = static_cast<int>(
        std::min({scores.size(), eligible.size(), positions.size()}));
    if (current_idx > 0 && current_idx < n && eligible[current_idx] &&
        !hasPosition(training_obs, positions[current_idx])) {
        return current_idx;
    }

    int best_idx = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < n; ++i) {
        if (!eligible[i]) continue;
        if (!std::isfinite(scores[i])) continue;
        if (positions[i].size() == 0) continue;
        if (hasPosition(training_obs, positions[i])) continue;
        if (gpr::numerics::clearlyGreater(scores[i], best_score)) {
            best_score = scores[i];
            best_idx = i;
        }
    }
    return best_idx > 0 ? best_idx : current_idx;
}

double expectedImprovementScore(double mu, double mu_best, double sigma)
{
    return gpr::bo::expectedImprovementScore(mu, mu_best, sigma);
}

int selectExpectedImprovementImage(const std::vector<double>& energies,
                                   const std::vector<double>& energy_variances,
                                   const std::vector<char>& eligible)
{
    const int n = static_cast<int>(
        std::min({energies.size(), energy_variances.size(), eligible.size()}));
    double mu_best = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < n; ++i) {
        if (gpr::numerics::clearlyGreater(energies[i], mu_best)) {
            mu_best = energies[i];
        }
    }
    int best_idx = -1;
    double best_score = 0.0;
    for (int i = 1; i < n; ++i) {
        if (!eligible[i]) continue;
        const double sigma = std::sqrt(std::max(0.0, energy_variances[i]));
        const double score =
            expectedImprovementScore(energies[i], mu_best, sigma);
        if (gpr::numerics::clearlyGreater(score, best_score)) {
            best_score = score;
            best_idx = i;
        }
    }
    return best_idx;
}

bool shouldStopOieInnerForExpectedImprovement(int accepted_inner_steps,
                                              int ei_image, double ei_score,
                                              double energy_variance_threshold)
{
    if (!(energy_variance_threshold >= 0.0)) return false;
    const double certified_ei_ceiling =
        std::sqrt(energy_variance_threshold / (2.0 * M_PI));
    return accepted_inner_steps > 0 && ei_image > 0 &&
           gpr::numerics::exceedsThreshold(ei_score, certified_ei_ceiling);
}

ProposalAcquisitionTarget selectRejectedProposalAcquisitionTarget(
    const Eigen::VectorXd& proposal_positions, Eigen::Index image_dof,
    const std::vector<double>& scores, const std::vector<char>& eligible,
    const gpr::Observation& training_obs, int current_idx)
{
    ProposalAcquisitionTarget target;
    if (image_dof <= 0 || proposal_positions.size() == 0) return target;
    if (proposal_positions.size() % image_dof != 0) return target;

    const int n_interior =
        static_cast<int>(proposal_positions.size() / image_dof);
    const int n = static_cast<int>(std::min(scores.size(), eligible.size()));
    auto proposalAt = [&](int image_idx) -> Eigen::VectorXd {
        if (image_idx <= 0 || image_idx > n_interior) {
            return Eigen::VectorXd();
        }
        const Eigen::Index offset =
            static_cast<Eigen::Index>(image_idx - 1) * image_dof;
        return proposal_positions.segment(offset, image_dof);
    };
    auto unobservedProposalAt = [&](int image_idx) {
        if (image_idx <= 0 || image_idx >= n) return Eigen::VectorXd();
        if (!eligible[image_idx]) return Eigen::VectorXd();
        Eigen::VectorXd positions = proposalAt(image_idx);
        if (positions.size() == 0) return Eigen::VectorXd();
        if (hasPosition(training_obs, positions)) return Eigen::VectorXd();
        return positions;
    };

    Eigen::VectorXd current_positions = unobservedProposalAt(current_idx);
    if (current_positions.size() > 0) {
        target.image_index = current_idx;
        target.positions = std::move(current_positions);
        return target;
    }

    double best_score = -std::numeric_limits<double>::infinity();
    for (int i = 1; i <= n_interior && i < n; ++i) {
        if (!std::isfinite(scores[i])) continue;
        Eigen::VectorXd positions = unobservedProposalAt(i);
        if (positions.size() == 0) continue;
        if (gpr::numerics::clearlyGreater(scores[i], best_score)) {
            best_score = scores[i];
            target.image_index = i;
            target.positions = std::move(positions);
        }
    }
    return target;
}

ProposalAcquisitionTarget selectRestrictedVarianceAcquisitionTarget(
    const Eigen::VectorXd& proposal_positions, Eigen::Index image_dof,
    const std::vector<double>& posterior_energy_variance, double noise_variance,
    const gpr::Observation& training_obs)
{
    ProposalAcquisitionTarget target;
    if (image_dof <= 0 || proposal_positions.size() == 0) return target;
    if (proposal_positions.size() % image_dof != 0) return target;

    const int n_interior =
        static_cast<int>(proposal_positions.size() / image_dof);
    const int n_var = static_cast<int>(posterior_energy_variance.size());
    double best_rank = -1.0;
    for (int i = 1; i <= n_interior && i < n_var; ++i) {
        const double variance = posterior_energy_variance[i];
        if (posteriorVarianceWithinNoiseFloor(variance, noise_variance)) {
            continue;
        }
        const Eigen::Index offset =
            static_cast<Eigen::Index>(i - 1) * image_dof;
        Eigen::VectorXd positions =
            proposal_positions.segment(offset, image_dof);
        if (positions.size() == 0 || hasPosition(training_obs, positions)) {
            continue;
        }
        const double rank = std::isfinite(variance)
                                ? variance
                                : std::numeric_limits<double>::infinity();
        if (gpr::numerics::clearlyGreater(rank, best_rank)) {
            best_rank = rank;
            target.image_index = i;
            target.positions = std::move(positions);
        }
    }
    return target;
}

bool OiePendingBandAction::stage(const AcquisitionType acquisition,
                                 const Eigen::VectorXd& source_positions,
                                 const Eigen::VectorXd& trial_positions,
                                 const Eigen::Index image_dof)
{
    clear();
    if (acquisition != AcquisitionType::PSBAX || image_dof <= 0 ||
        source_positions.size() == 0 ||
        source_positions.size() != trial_positions.size() ||
        source_positions.size() % image_dof != 0 ||
        !source_positions.allFinite() || !trial_positions.allFinite() ||
        positionsCoincide(source_positions, trial_positions)) {
        return false;
    }
    source_positions_ = source_positions;
    trial_positions_ = trial_positions;
    image_dof_ = image_dof;
    return true;
}

void OiePendingBandAction::clear()
{
    source_positions_.resize(0);
    trial_positions_.resize(0);
    image_dof_ = 0;
}

bool OiePendingBandAction::active() const noexcept
{
    return image_dof_ > 0 && source_positions_.size() > 0 &&
           source_positions_.size() == trial_positions_.size() &&
           source_positions_.size() % image_dof_ == 0;
}

bool OiePendingBandAction::sourceMatches(const Eigen::VectorXd& positions) const
{
    return active() && positionsCoincide(source_positions_, positions);
}

const Eigen::VectorXd& OiePendingBandAction::sourcePositions() const noexcept
{
    return source_positions_;
}

const Eigen::VectorXd& OiePendingBandAction::trialPositions() const noexcept
{
    return trial_positions_;
}

Eigen::Index OiePendingBandAction::imageDof() const noexcept
{
    return image_dof_;
}

OieBandActionAcquisition selectOieBandActionAcquisition(
    const Eigen::VectorXd& action_positions, const Eigen::Index image_dof,
    const EigenMatrix& posterior_covariance,
    const gpr::Observation& training_obs, const double noise_variance)
{
    OieBandActionAcquisition result;
    if (image_dof <= 0 || action_positions.size() == 0 ||
        action_positions.size() % image_dof != 0 ||
        !action_positions.allFinite()) {
        return result;
    }
    const Eigen::Index query_count = action_positions.size() / image_dof;
    const Eigen::Index expected_channels = query_count * (image_dof + 1);
    if (posterior_covariance.rows() != expected_channels ||
        posterior_covariance.cols() != expected_channels ||
        !posterior_covariance.allFinite()) {
        return result;
    }

    std::vector<Eigen::Index> target_queries(
        static_cast<std::size_t>(query_count));
    std::iota(target_queries.begin(), target_queries.end(), Eigen::Index{0});
    double best_reduction = -std::numeric_limits<double>::infinity();
    for (Eigen::Index query = 0; query < query_count; ++query) {
        const Eigen::VectorXd positions =
            action_positions.segment(query * image_dof, image_dof);
        if (hasPosition(training_obs, positions)) continue;
        const auto reduction = gpr::jointObservationForceVarianceReduction(
            posterior_covariance, query_count, image_dof, query, target_queries,
            noise_variance);
        if (!reduction || !std::isfinite(reduction->variance_reduction) ||
            reduction->variance_reduction < 0.0 ||
            reduction->variance_reduction <= best_reduction) {
            continue;
        }
        best_reduction = reduction->variance_reduction;
        result.target.image_index = static_cast<int>(query + 1);
        result.target.positions = positions;
        result.force_variance_reduction = reduction->variance_reduction;
        result.target_force_variance = reduction->target_variance;
    }
    return result;
}

OieInnerProposalDecision decideOieInnerProposal(
    const OieBandPosteriorReadiness& readiness,
    const Eigen::VectorXd& proposal_positions, Eigen::Index image_dof,
    const gpr::Observation& training_obs)
{
    OieInnerProposalDecision decision;
    if (readiness.resolved()) return decision;

    decision.accept = false;
    if (readiness.acquisition_image <= 0) return decision;

    const std::vector<char> eligible(readiness.per_image_deficit.size(), 1);
    decision.acquisition = selectRejectedProposalAcquisitionTarget(
        proposal_positions, image_dof, readiness.per_image_deficit, eligible,
        training_obs, readiness.acquisition_image);
    return decision;
}

bool usesClassicOieRelaxation(AcquisitionType acquisition) noexcept
{
    return acquisition == AcquisitionType::MaxVariance;
}

bool shouldSkipOieInnerForPendingAcquisition(
    const ProposalAcquisitionTarget& pending_acquisition,
    bool candidate_applied, int current_band_acquisition_image,
    bool force_posterior_unresolved, bool activation_stencil_pending)
{
    return static_cast<bool>(pending_acquisition) || candidate_applied ||
           current_band_acquisition_image > 0 || force_posterior_unresolved ||
           activation_stencil_pending;
}

bool shouldPreemptOieInnerForPosteriorAction(
    AcquisitionType acquisition, bool ci_active, bool force_posterior_resolved,
    const ProposalAcquisitionTarget& posterior_action) noexcept
{
    return acquisition == AcquisitionType::PSBAX && ci_active &&
           !force_posterior_resolved && static_cast<bool>(posterior_action);
}

bool shouldSkipOieInnerForUnresolvedForcePosterior(
    bool force_resolved, int current_band_acquisition_image) noexcept
{
    // When acquisition_image > 0 the pending-acquisition path already skips
    // for a joint current-chain row. Assess only leaves force_resolved false
    // when an unobserved interior still exceeds the joint ceiling; if that
    // target is missing, skip so the planner can still route PS-BAX / recovery
    // without deterministic GP motion on an uncertified field.
    return !force_resolved && current_band_acquisition_image <= 0;
}

namespace {

double reparametrizationSupportScore(
    int image_index, const Eigen::VectorXd& positions,
    const std::vector<ReparametrizationSupportMetric>& support_metrics)
{
    double score =
        support_metrics.empty() ? std::numeric_limits<double>::infinity() : 0.0;
    for (const auto& metric: support_metrics) {
        double ratio = std::numeric_limits<double>::infinity();
        if (metric.limit >= 0.0 && std::isfinite(metric.limit) &&
            metric.evaluate) {
            const double value = metric.evaluate(image_index, positions);
            if (value >= 0.0 && std::isfinite(value)) {
                if (metric.limit > 0.0) {
                    ratio = value / metric.limit;
                } else if (value == 0.0) {
                    ratio = 0.0;
                }
            }
        }
        score = std::max(score, ratio);
        if (!std::isfinite(score)) break;
    }
    return score;
}

}  // namespace

ProposalAcquisitionTarget selectUnobservedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    const std::vector<ReparametrizationSupportMetric>& support_metrics,
    const ReparametrizationObservationPredicate& is_observed)
{
    ProposalAcquisitionTarget target;
    if (proposed_positions.size() <= 2) return target;

    double largest_score = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 1; i + 1 < proposed_positions.size(); ++i) {
        const Eigen::VectorXd& positions = proposed_positions[i];
        if (positions.size() == 0) continue;
        if (is_observed && is_observed(static_cast<int>(i), positions)) {
            continue;
        }

        const double score = reparametrizationSupportScore(
            static_cast<int>(i), positions, support_metrics);
        if (!target || !std::isfinite(score) || score > largest_score) {
            target.image_index = static_cast<int>(i);
            target.positions = positions;
            largest_score = score;
            if (!std::isfinite(score)) break;
        }
    }
    return target;
}

ProposalAcquisitionTarget selectUnobservedBandProposalTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions, int preferred_image,
    const std::vector<ReparametrizationSupportMetric>& support_metrics,
    const ReparametrizationObservationPredicate& is_observed)
{
    ProposalAcquisitionTarget preferred;
    if (preferred_image > 0 &&
        preferred_image + 1 < static_cast<int>(proposed_positions.size())) {
        const Eigen::VectorXd& positions =
            proposed_positions[static_cast<std::size_t>(preferred_image)];
        if (positions.size() > 0 &&
            !(is_observed && is_observed(preferred_image, positions))) {
            preferred.image_index = preferred_image;
            preferred.positions = positions;
            return preferred;
        }
    }
    return selectUnobservedReparametrizationTarget(
        proposed_positions, support_metrics, is_observed);
}

ProposalAcquisitionTarget selectUnsupportedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    const std::vector<ReparametrizationSupportMetric>& support_metrics)
{
    ProposalAcquisitionTarget target;
    if (proposed_positions.size() <= 2) return target;

    double largest_relative_violation =
        -std::numeric_limits<double>::infinity();
    for (std::size_t i = 1; i + 1 < proposed_positions.size(); ++i) {
        const Eigen::VectorXd& positions = proposed_positions[i];
        if (positions.size() == 0) continue;

        const double relative_violation = reparametrizationSupportScore(
            static_cast<int>(i), positions, support_metrics);
        if (relative_violation <= 1.0) continue;

        if (!target || !std::isfinite(relative_violation) ||
            relative_violation > largest_relative_violation) {
            target.image_index = static_cast<int>(i);
            target.positions = positions;
            largest_relative_violation = relative_violation;
            if (!std::isfinite(relative_violation)) break;
        }
    }
    return target;
}

bool hasMeasuredReparametrizationNeed(const NEBPath& path, int protected_image)
{
    if (path.numImages() <= 2) return false;

    NEBPath measured = path;
    for (int i = 0; i < measured.numImages(); ++i) {
        const Image& image = measured.image(i);
        if (!std::isfinite(image.energy) || !image.positions.allFinite()) {
            return false;
        }
        if (i > 0 && i < measured.numImages() - 1 &&
            (!image.evaluated ||
             image.gradient.size() != image.positions.size() ||
             !image.gradient.allFinite())) {
            return false;
        }
    }
    measured.computeNEBForces();

    double max_parallel_spring = 0.0;
    double max_perpendicular_force = 0.0;
    bool has_unprotected_image = false;
    for (int i = 1; i < measured.numImages() - 1; ++i) {
        if (i == protected_image || measured.image(i).is_climbing) continue;
        const Eigen::VectorXd tangent = measured.tangentAt(i);
        const Eigen::VectorXd& force = measured.nebForce(i);
        if (tangent.size() != force.size() || !tangent.allFinite() ||
            !force.allFinite()) {
            return false;
        }
        const double parallel = force.dot(tangent);
        max_parallel_spring = std::max(max_parallel_spring, std::abs(parallel));
        max_perpendicular_force = std::max(max_perpendicular_force,
                                           (force - parallel * tangent).norm());
        has_unprotected_image = true;
    }
    return has_unprotected_image &&
           max_parallel_spring > max_perpendicular_force;
}

bool shouldLaunchFixedPointReparametrization(
    const NEBPath& path, const std::vector<Eigen::VectorXd>& proposed_positions,
    const std::vector<ReparametrizationSupportMetric>& support_metrics,
    int protected_image)
{
    if (!hasMeasuredReparametrizationNeed(path, protected_image) ||
        proposed_positions.size() !=
            static_cast<std::size_t>(path.numImages())) {
        return false;
    }

    bool proposal_moves_band = false;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const Eigen::VectorXd& proposed =
            proposed_positions[static_cast<std::size_t>(i)];
        if (proposed.size() != path.image(i).positions.size() ||
            !proposed.allFinite()) {
            return false;
        }
        proposal_moves_band =
            proposal_moves_band ||
            !positionsCoincide(path.image(i).positions, proposed);
    }
    return proposal_moves_band && !selectUnsupportedReparametrizationTarget(
                                      proposed_positions, support_metrics);
}

ProposalAcquisitionTarget selectUnsupportedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    double trust_threshold,
    const ReparametrizationTrustDistance& distance_to_training)
{
    return selectUnsupportedReparametrizationTarget(
        proposed_positions, {{trust_threshold, distance_to_training}});
}

ProposalAcquisitionTarget selectUnsupportedReparametrizationTarget(
    const std::vector<Eigen::VectorXd>& proposed_positions,
    const gpr::Observation& training_obs, const gpr::TrustRadius& trust,
    double trust_threshold)
{
    return selectUnsupportedReparametrizationTarget(
        proposed_positions, trust_threshold,
        [&](int, const Eigen::VectorXd& positions) {
            if (hasPosition(training_obs, positions)) return 0.0;
            if (training_obs.R.rows() == 0 ||
                training_obs.R.cols() != positions.size()) {
                return std::numeric_limits<double>::infinity();
            }
            return trust.distanceToTraining(positions);
        });
}

int findRestorableObservationRow(const gpr::Observation& obs,
                                 const Image& image)
{
    const int observed_row = detail::findPositionIndex(obs, image.positions);
    if (observed_row < 0 || observed_row >= obs.E.rows() ||
        observed_row >= obs.G.rows() || obs.E.cols() <= 0 ||
        obs.G.cols() != image.positions.size()) {
        return -1;
    }
    return observed_row;
}

bool refreshOieImage(Image& image, const gpr::Observation& observations,
                     bool preserve_evaluated,
                     const std::function<void(Image&)>& predict)
{
    if (preserve_evaluated && image.evaluated) return true;
    if (preserve_evaluated &&
        restoreObservedImageIfPresent(observations, image))
        return true;
    predict(image);
    image.evaluated = false;
    return std::isfinite(image.energy) && image.gradient.allFinite();
}

bool restoreObservedImageIfPresent(const gpr::Observation& obs, Image& image)
{
    const int observed_row = findRestorableObservationRow(obs, image);
    if (observed_row < 0) return false;
    image.energy = obs.E(observed_row, 0);
    image.gradient = obs.G.row(observed_row).transpose();
    image.evaluated = true;
    return true;
}

bool restoreObservedImagesAndRefreshForces(
    const gpr::Observation& obs, NEBPath& path,
    std::vector<char>& image_observed_current,
    std::vector<char>& image_evaluated)
{
    const int n_images = path.numImages();
    image_observed_current.assign(n_images, 0);
    image_evaluated.assign(n_images, 0);

    bool restored_any = false;
    for (int i = 0; i < n_images; ++i) {
        if (restoreObservedImageIfPresent(obs, path.image(i))) {
            image_observed_current[i] = 1;
            restored_any = true;
        }
        image_evaluated[i] = path.image(i).evaluated ? 1 : 0;
    }
    if (restored_any) {
        path.computeNEBForces();
    }
    return restored_any;
}

/// Measured evidence against a handover. Each measured image predicts the
/// energy of the stationary point its climb leads to: its measured energy
/// plus the change the surrogate's quadratic model gives for the climbing
/// step from it (oieClimbingStepEnergyChange). A candidate whose predicted
/// saddle energy does not exceed the measured incumbent's is no evidence of
/// a higher saddle on the path: a measured energy advantage at a point off
/// the MEP is perpendicular excess its climb gives back, and two images on
/// one flat ridge predict the same saddle, where the incumbent's
/// measurement keeps the marker. Without a measured pair, or without a
/// prediction, the measured energies decide.
bool measuredClimbRefutesHandover(const NEBPath& path, int candidate_idx,
                                  int incumbent_idx,
                                  const OieClimbingEnergyChange& climb_change)
{
    const int n = path.numImages();
    if (!climb_change || candidate_idx <= 0 || candidate_idx >= n - 1 ||
        incumbent_idx <= 0 || incumbent_idx >= n - 1 ||
        candidate_idx == incumbent_idx) {
        return false;
    }
    const Image& candidate = path.image(candidate_idx);
    const Image& incumbent = path.image(incumbent_idx);
    if (!candidate.evaluated || !incumbent.evaluated ||
        !std::isfinite(candidate.energy) || !std::isfinite(incumbent.energy)) {
        return false;
    }
    const double candidate_change = climb_change(path, candidate_idx);
    const double incumbent_change = climb_change(path, incumbent_idx);
    if (!std::isfinite(candidate_change) || !std::isfinite(incumbent_change)) {
        return false;
    }
    return candidate.energy + candidate_change <=
           incumbent.energy + incumbent_change;
}

double oieClimbingStepEnergyChange(const NEBPath& path, int image_idx,
                                   ActiveLearningSession& session,
                                   bool project_rotations, double radius)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (image_idx <= 0 || image_idx >= path.numImages() - 1) return nan;
    const Image& image = path.image(image_idx);
    const Eigen::Index dof = image.positions.size();
    if (!image.evaluated || dof == 0 || dof % 3 != 0 ||
        image.gradient.size() != dof || !image.gradient.allFinite() ||
        !image.positions.allFinite() ||
        !(std::isfinite(radius) && radius > 0.0))
        return nan;
    gpr::Observation probe;
    probe.R.resize(1, dof);
    probe.R.row(0) = image.positions.transpose();
    // The physical subspace: the complement of the rigid motions.
    const Eigen::MatrixXd rigid =
        dimer::rigid_motion_basis(probe.R, project_rotations);
    Eigen::MatrixXd Q;
    if (rigid.cols() > 0 && rigid.cols() < dof) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(rigid);
        const Eigen::MatrixXd full = qr.householderQ();
        Q = full.rightCols(dof - rigid.cols());
    } else if (rigid.cols() == 0) {
        Q = Eigen::MatrixXd::Identity(dof, dof);
    } else {
        return nan;
    }
    auto model = session.acquireGlobalModel();
    gpr::GaussianProcessRegression::PreparedHssvdHessianVector prepared;
    const bool have_prepared =
        model.gp().prepareMeanHessianVectorHssvd(probe.R, prepared);
    Eigen::MatrixXd HQ;
    const bool have_block =
        have_prepared &&
        model.gp().applyMeanHessianBlockHssvd(prepared, Q, HQ) &&
        HQ.rows() == dof && HQ.cols() == Q.cols() && HQ.allFinite();
    if (!have_block) {
        HQ.resize(dof, Q.cols());
        for (Eigen::Index c = 0; c < Q.cols(); ++c) {
            Eigen::VectorXd hv;
            const Eigen::VectorXd q = Q.col(c);
            const bool ok =
                have_prepared
                    ? model.gp().applyMeanHessianVectorHssvd(prepared, q, hv)
                    : model.gp().calculateMeanHessianVectorDispatched(probe.R,
                                                                      q, hv);
            if (!ok || hv.size() != dof || !hv.allFinite()) return nan;
            HQ.col(c) = hv;
        }
    }
    Eigen::MatrixXd Hsub = Q.transpose() * HQ;
    Hsub = (0.5 * (Hsub + Hsub.transpose())).eval();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Hsub);
    if (es.info() != Eigen::Success || es.eigenvalues().size() == 0 ||
        !(es.eigenvalues()(0) < 0.0))
        return nan;
    // The climbing step of applyOieMeasuredClimbingImageStep, and the change
    // the unmodified quadratic model gives along it.
    const gpr::optim::SpectralTrustRegionStep solved =
        gpr::optim::spectralTrustRegionStep(
            es.eigenvalues(), Eigen::MatrixXd(Q * es.eigenvectors()), 0,
            Eigen::VectorXd(-image.gradient), radius, {});
    if (!solved.valid || solved.step.size() != dof) return nan;
    const Eigen::VectorXd reduced = Q.transpose() * solved.step;
    return image.gradient.dot(solved.step) +
           0.5 * solved.step.dot(HQ * reduced);
}

bool hasTrueClimbingImageHandoverCertificate(
    const NEBPath& path, int candidate_idx, int incumbent_idx,
    const OieClimbingEnergyChange& climb_change)
{
    if (candidate_idx <= 0 || candidate_idx >= path.numImages() - 1) {
        return false;
    }
    const auto& candidate = path.image(candidate_idx);
    const auto& left = path.image(candidate_idx - 1);
    const auto& right = path.image(candidate_idx + 1);
    if (!candidate.evaluated || !left.evaluated || !right.evaluated ||
        !std::isfinite(candidate.energy) || !std::isfinite(left.energy) ||
        !std::isfinite(right.energy)) {
        return false;
    }
    // Measured energy ordering identifies the peak that must climb. Its
    // perpendicular force belongs to relaxation and terminal convergence,
    // except through the saddle energy its climb predicts.
    return candidate.energy > left.energy && candidate.energy > right.energy &&
           isTruePesSaddleEnergyCandidate(
               candidate.energy, path.image(0).energy,
               path.image(path.numImages() - 1).energy) &&
           !measuredClimbRefutesHandover(path, candidate_idx, incumbent_idx,
                                         climb_change);
}

void refreshOieClimbingImageAfterRefit(
    const GPNEBConfig& config, NEBPath& path, bool ci_active,
    int posterior_candidate_idx, int previous_ci_idx, int protected_ci_idx,
    const std::vector<double>& posterior_energy_variance,
    double variance_ceiling, const OieClimbingEnergyChange& climb_change)
{
    const int candidate_after_refit =
        protected_ci_idx > 0 ? protected_ci_idx
        : previous_ci_idx > 0 && posterior_candidate_idx != previous_ci_idx &&
                !hasTrueClimbingImageHandoverCertificate(
                    path, posterior_candidate_idx, previous_ci_idx,
                    climb_change)
            ? previous_ci_idx
            : posterior_candidate_idx;
    refreshOieClimbingImageMarkerFromPosteriorCandidate(
        ci_active, path, candidate_after_refit, posterior_energy_variance,
        config.ucb_kappa, variance_ceiling,
        protected_ci_idx > 0 ? protected_ci_idx : previous_ci_idx);
}

OieCurrentObservationState restoreOieCurrentObservationsAndMarker(
    const gpr::Observation& obs, NEBPath& path, bool ci_active,
    int posterior_candidate_idx, int certified_ci_idx,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling,
    std::vector<char>& image_observed_current,
    std::vector<char>& image_evaluated, bool require_true_handover_certificate,
    int protected_ci_idx, const OieClimbingEnergyChange& climb_change)
{
    OieCurrentObservationState state;
    state.restored_current_observations = restoreObservedImagesAndRefreshForces(
        obs, path, image_observed_current, image_evaluated);
    if (ci_active) {
        int refresh_candidate_idx = posterior_candidate_idx;
        int refresh_previous_idx = certified_ci_idx;
        const bool retain_protected_ci =
            protected_ci_idx > 0 && protected_ci_idx < path.numImages() - 1;
        const bool candidate_changes_marker =
            certified_ci_idx > 0 && posterior_candidate_idx != certified_ci_idx;
        if (retain_protected_ci) {
            refresh_candidate_idx = protected_ci_idx;
            refresh_previous_idx = protected_ci_idx;
        } else if (require_true_handover_certificate &&
                   candidate_changes_marker &&
                   !hasTrueClimbingImageHandoverCertificate(
                       path, posterior_candidate_idx, certified_ci_idx,
                       climb_change)) {
            refresh_candidate_idx = certified_ci_idx;
        }
        refreshOieClimbingImageMarkerFromPosteriorCandidate(
            ci_active, path, refresh_candidate_idx, posterior_energy_variance,
            confidence_width, variance_ceiling, refresh_previous_idx);
        path.computeNEBForces();
    }
    state.ci_idx =
        selectOieClimbingImageIndex(ci_active, path, posterior_energy_variance,
                                    confidence_width, variance_ceiling);
    return state;
}

bool oieClimbingImageActivationCertificate(bool band_force_gate_ready,
                                           bool saddle_exists) noexcept
{
    // Canonical activation: the band is roughly relaxed (eOn force gate)
    // and the surrogate shows an interior maximum. Activation is cheap and
    // self-correcting (the climbing marker reassigns every outer), so the
    // rigor lives on the ACCEPT path (force tolerance, mountain-pass,
    // band-maximum, path ceiling, adjacent-perpendicular MEP certificate).
    // Peak-confidence, triplet-at-current-geometry, and band-variance
    // conjuncts starve activation on a moving band: a physically converged
    // system (CI true force under tolerance, barrier in the reference
    // range) sat unactivated for whole runs while the candidate index
    // alternated between two competing peaks and the triplet rows went
    // stale each refit.
    return band_force_gate_ready && saddle_exists;
}

OieClimbingImageActivationState updateOieClimbingImageActivation(
    const GPNEBConfig& config, NEBPath& path, bool ci_active,
    const std::vector<double>& posterior_energy_variance,
    double confidence_width, double variance_ceiling, int certified_ci_idx,
    bool band_force_gate_ready)
{
    OieClimbingImageActivationState state;
    state.ci_active = ci_active;
    for (int i = 0; i < path.numImages(); ++i) {
        if (i < static_cast<int>(posterior_energy_variance.size())) {
            path.image(i).posterior_variance = posterior_energy_variance[i];
        }
    }
    const bool retain_certified_ci = ci_active && certified_ci_idx > 0 &&
                                     certified_ci_idx < path.numImages() - 1 &&
                                     path.image(certified_ci_idx).evaluated &&
                                     path.image(certified_ci_idx).is_climbing;
    if (retain_certified_ci) {
        state.ci_idx = certified_ci_idx;
        path.computeNEBForces();
        return state;
    }
    const int activation_candidate_idx = selectOieClimbingImageIndex(
        /*ci_active=*/false, path, posterior_energy_variance, confidence_width,
        variance_ceiling);
    const bool posterior_peak_confident = detail::ciPosteriorConfident(
        path, activation_candidate_idx, confidence_width);
    const bool local_triplet_evaluated =
        oieActivationCandidateTripletEvaluated(path, activation_candidate_idx);
    bool saddle_exists = false;
    if (!ci_active && config.climbing_image && activation_candidate_idx > 0) {
        std::vector<double> energies(static_cast<std::size_t>(path.numImages()),
                                     0.0);
        for (int i = 0; i < path.numImages(); ++i)
            energies[static_cast<std::size_t>(i)] = path.image(i).energy;
        saddle_exists = oie::saddleExists(energies);
    }
    double max_band_posterior_variance = 0.0;
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (i >= static_cast<int>(posterior_energy_variance.size()) ||
            !std::isfinite(posterior_energy_variance[i]) ||
            posterior_energy_variance[i] < 0.0) {
            max_band_posterior_variance =
                std::numeric_limits<double>::infinity();
            break;
        }
        max_band_posterior_variance =
            std::max(max_band_posterior_variance, posterior_energy_variance[i]);
    }
    // Resolved means resolved at any band length: the absolute bar, plus a
    // spread test the design density cannot flatter. See
    // posteriorVarianceResolvedAcrossBand.
    std::vector<double> per_image_var;
    per_image_var.reserve(static_cast<std::size_t>(path.numImages()));
    for (int i = 0; i < path.numImages(); ++i) {
        per_image_var.push_back(path.image(i).posterior_variance);
    }
    const bool band_posterior_resolved = posteriorVarianceResolvedAcrossBand(
        max_band_posterior_variance, medianPositive(per_image_var),
        variance_ceiling, config.variance_spread_factor);
    const bool activation_certified = oieClimbingImageActivationCertificate(
        band_force_gate_ready, saddle_exists);
    if (!ci_active && config.climbing_image && !activation_certified) {
        neb_log() << "[oie-activation] cand=" << activation_candidate_idx
                  << " force_gate=" << band_force_gate_ready
                  << " peak_conf=" << posterior_peak_confident
                  << " triplet=" << local_triplet_evaluated
                  << " saddle=" << saddle_exists
                  << " band_res=" << band_posterior_resolved
                  << " max_band_var=" << max_band_posterior_variance
                  << " ceiling=" << variance_ceiling << std::endl;
    }
    if (activation_certified) {
        state.ci_active = true;
        refreshOieClimbingImageMarker(state.ci_active, path,
                                      posterior_energy_variance,
                                      confidence_width, variance_ceiling);
        path.computeNEBForces();
    }
    state.ci_idx = selectOieClimbingImageIndex(
        state.ci_active, path, posterior_energy_variance, confidence_width,
        variance_ceiling);
    return state;
}

bool posteriorCertifiesCurrentImage(bool ci_active, int ci_idx, int image_idx,
                                    double neb_force, double variance,
                                    double variance_threshold, double conv_tol)
{
    if (ci_active && image_idx == ci_idx) return false;
    if (!(std::isfinite(conv_tol) && conv_tol >= 0.0)) return false;
    if (!(std::isfinite(neb_force) && neb_force < conv_tol)) return false;
    if (!(variance_threshold > 0.0 && std::isfinite(variance_threshold))) {
        return false;
    }
    return posteriorVarianceConverged(variance, variance_threshold);
}

bool shouldStartTerminalSweep(double relaxed_gp_force, double max_chain_var,
                              double uncertainty_threshold,
                              bool has_true_force_eval,
                              double max_true_force_eval, double conv_tol,
                              bool ci_force_confident,
                              bool ci_only_convergence_active)
{
    if (!(std::isfinite(conv_tol) && conv_tol >= 0.0)) return false;
    const bool relaxed_force_ok =
        std::isfinite(relaxed_gp_force) && relaxed_gp_force < conv_tol;
    if (!ci_force_confident && !relaxed_force_ok) {
        return false;
    }
    // A local posterior certificate at the saddle can arm the full-band sweep
    // while non-CI images carry large forces or variances when whole-band
    // convergence semantics apply. CI-only convergence uses its own true-PES
    // saddle and adjacent-perpendicular certificates.
    if (ci_force_confident && ci_only_convergence_active) return false;
    if (ci_force_confident) return true;
    if (!ci_force_confident &&
        !posteriorVarianceConverged(max_chain_var, uncertainty_threshold)) {
        return false;
    }
    if (!has_true_force_eval) return true;
    return std::isfinite(max_true_force_eval) && max_true_force_eval < conv_tol;
}

const char* oieOracleSelectionArmName(OieOracleSelectionArm arm) noexcept
{
    switch (arm) {
        case OieOracleSelectionArm::None:
            return "none";
        case OieOracleSelectionArm::ActivationPriority:
            return "activation";
        case OieOracleSelectionArm::RejectedProposal:
            return "rejected";
        case OieOracleSelectionArm::CurrentChainPriority:
            return "current_chain";
        case OieOracleSelectionArm::CertificateDeficit:
            return "certificate_deficit";
        case OieOracleSelectionArm::AcceptedDrift:
            return "accepted_drift";
        case OieOracleSelectionArm::PredictionKernelDrift:
            return "prediction_kernel_drift";
        case OieOracleSelectionArm::FrozenSweep:
            return "frozen_sweep";
        case OieOracleSelectionArm::CurrentClimbingImage:
            return "current_ci";
        case OieOracleSelectionArm::Variance:
            return "variance";
        case OieOracleSelectionArm::FirstUnobserved:
            return "first_unobserved";
        case OieOracleSelectionArm::RecoveryModelGrowth:
            return "recovery_growth";
        case OieOracleSelectionArm::TPE:
            return "tpe";
        case OieOracleSelectionArm::PSBAX:
            return "psbax";
        case OieOracleSelectionArm::ExpectedImprovement:
            return "ei";
    }
    return "unknown";
}

bool oieSelectionArmUsesPosteriorAcquisition(OieOracleSelectionArm arm) noexcept
{
    switch (arm) {
        case OieOracleSelectionArm::Variance:
        case OieOracleSelectionArm::FirstUnobserved:
        case OieOracleSelectionArm::TPE:
        case OieOracleSelectionArm::PSBAX:
        case OieOracleSelectionArm::ExpectedImprovement:
            return true;
        case OieOracleSelectionArm::None:
        case OieOracleSelectionArm::ActivationPriority:
        case OieOracleSelectionArm::RejectedProposal:
        case OieOracleSelectionArm::CurrentChainPriority:
        case OieOracleSelectionArm::CertificateDeficit:
        case OieOracleSelectionArm::AcceptedDrift:
        case OieOracleSelectionArm::PredictionKernelDrift:
        case OieOracleSelectionArm::FrozenSweep:
        case OieOracleSelectionArm::CurrentClimbingImage:
        case OieOracleSelectionArm::RecoveryModelGrowth:
            return false;
    }
    return false;
}

namespace {

bool oieSelectionArmRequestsForceQuality(OieOracleSelectionArm arm)
{
    switch (arm) {
        case OieOracleSelectionArm::ActivationPriority:
        case OieOracleSelectionArm::RejectedProposal:
        case OieOracleSelectionArm::CurrentChainPriority:
        case OieOracleSelectionArm::CertificateDeficit:
        case OieOracleSelectionArm::AcceptedDrift:
        case OieOracleSelectionArm::PredictionKernelDrift:
        case OieOracleSelectionArm::FrozenSweep:
        case OieOracleSelectionArm::CurrentClimbingImage:
        case OieOracleSelectionArm::RecoveryModelGrowth:
        case OieOracleSelectionArm::TPE:
        case OieOracleSelectionArm::PSBAX:
        case OieOracleSelectionArm::ExpectedImprovement:
            return true;
        case OieOracleSelectionArm::None:
        case OieOracleSelectionArm::Variance:
        case OieOracleSelectionArm::FirstUnobserved:
            return false;
    }
    return false;
}

bool isPosteriorAcquisitionArm(OieOracleSelectionArm arm)
{
    return arm == OieOracleSelectionArm::TPE ||
           arm == OieOracleSelectionArm::PSBAX ||
           arm == OieOracleSelectionArm::ExpectedImprovement;
}

bool isPosteriorAcquisitionReplaceableArm(OieOracleSelectionArm arm)
{
    return arm == OieOracleSelectionArm::Variance ||
           arm == OieOracleSelectionArm::FirstUnobserved ||
           arm == OieOracleSelectionArm::CertificateDeficit;
}

bool isPosteriorActionReplaceableArm(OieOracleSelectionArm arm)
{
    // A fully observed current band can leave the planner idle while its force
    // posterior remains unresolved. PS-BAX may replace that idle decision with
    // a trust-certified off-path action geometry.
    return arm == OieOracleSelectionArm::None ||
           isPosteriorAcquisitionReplaceableArm(arm) ||
           arm == OieOracleSelectionArm::PredictionKernelDrift;
}

}  // namespace

bool OieOracleTargetDecision::selectedByRejectedProposal() const
{
    return arm == OieOracleSelectionArm::RejectedProposal;
}

bool OieOracleTargetDecision::selectedByPosteriorAcquisition() const
{
    return isPosteriorAcquisitionArm(arm);
}

bool OieOracleTargetDecision::replaceableByPosteriorAcquisition() const
{
    return isPosteriorAcquisitionReplaceableArm(arm);
}

bool OieOracleTargetDecision::replaceableByPosteriorActionAcquisition() const
{
    return isPosteriorActionReplaceableArm(arm);
}

OieOracleTargetPlanner::OieOracleTargetPlanner(
    int n_images, bool frozen_sweep, bool ci_active, int ci_idx,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current,
    const std::vector<char>& image_posterior_certified_current,
    const std::vector<double>& per_image_var, double acquisition_noise_floor,
    int local_recovery_image, bool allow_replaceable_acquisition,
    bool climbing_image_converged_only,
    std::vector<char> image_acquisition_unavailable)
    : n_images_(n_images),
      frozen_sweep_(frozen_sweep),
      ci_active_(ci_active),
      ci_idx_(ci_idx),
      image_evaluated_(image_evaluated),
      image_observed_current_(image_observed_current),
      image_posterior_certified_current_(image_posterior_certified_current),
      per_image_var_(per_image_var),
      acquisition_noise_floor_(acquisition_noise_floor),
      local_recovery_image_(local_recovery_image),
      allow_replaceable_acquisition_(allow_replaceable_acquisition),
      climbing_image_converged_only_(climbing_image_converged_only),
      image_acquisition_unavailable_(std::move(image_acquisition_unavailable))
{
}

bool OieOracleTargetPlanner::isInterior(int idx) const
{
    return idx > 0 && idx < n_images_ - 1;
}

bool OieOracleTargetPlanner::isCurrentAcquisitionAvailable(int idx) const
{
    return isInterior(idx) &&
           (idx >= static_cast<int>(image_acquisition_unavailable_.size()) ||
            !image_acquisition_unavailable_[idx]);
}

bool OieOracleTargetPlanner::isEvaluated(int idx) const
{
    return idx >= 0 && idx < static_cast<int>(image_evaluated_.size()) &&
           image_evaluated_[idx] != 0;
}

bool OieOracleTargetPlanner::isObservedCurrent(int idx) const
{
    return idx >= 0 && idx < static_cast<int>(image_observed_current_.size()) &&
           image_observed_current_[idx] != 0;
}

bool OieOracleTargetPlanner::isPosteriorCertified(int idx) const
{
    return idx >= 0 &&
           idx < static_cast<int>(image_posterior_certified_current_.size()) &&
           image_posterior_certified_current_[idx] != 0 &&
           !(ci_active_ && idx == ci_idx_);
}

bool OieOracleTargetPlanner::hasTrueCurrentOracleData(int idx) const
{
    return isEvaluated(idx) || isObservedCurrent(idx);
}

bool OieOracleTargetPlanner::hasCurrentOracleData(int idx) const
{
    return hasTrueCurrentOracleData(idx) || isPosteriorCertified(idx);
}

bool OieOracleTargetPlanner::clearsNoiseFloor(int idx) const
{
    if (!(acquisition_noise_floor_ > 0.0)) return true;
    if (idx < 0 || idx >= static_cast<int>(per_image_var_.size())) return true;
    const double variance = per_image_var_[idx];
    return gpr::numerics::exceedsThreshold(variance, acquisition_noise_floor_);
}

int OieOracleTargetPlanner::firstUnobservedInterior() const
{
    for (int i = 1; i < n_images_ - 1; ++i) {
        if (isCurrentAcquisitionAvailable(i) && !hasCurrentOracleData(i) &&
            clearsNoiseFloor(i))
            return i;
    }
    return -1;
}

int OieOracleTargetPlanner::bestVarianceTarget(int max_var_idx) const
{
    if (isCurrentAcquisitionAvailable(max_var_idx) &&
        !hasCurrentOracleData(max_var_idx) && clearsNoiseFloor(max_var_idx)) {
        return max_var_idx;
    }
    double best = -std::numeric_limits<double>::infinity();
    int best_idx = -1;
    for (int i = 1; i < n_images_ - 1; ++i) {
        if (!isCurrentAcquisitionAvailable(i) || hasCurrentOracleData(i))
            continue;
        if (!clearsNoiseFloor(i)) continue;
        const double variance = i < static_cast<int>(per_image_var_.size())
                                    ? per_image_var_[i]
                                    : -std::numeric_limits<double>::infinity();
        if (gpr::numerics::clearlyGreater(variance, best)) {
            best = variance;
            best_idx = i;
        }
    }
    return isInterior(best_idx) ? best_idx : firstUnobservedInterior();
}

OieOracleTargetDecision OieOracleTargetPlanner::decision(
    int image_index, OieOracleSelectionArm arm) const
{
    OieOracleTargetDecision out;
    out.image_index = isInterior(image_index) ? image_index : -1;
    out.arm = out.image_index >= 0 ? arm : OieOracleSelectionArm::None;
    out.requires_force_quality = oieSelectionArmRequestsForceQuality(out.arm);
    return out;
}

OieOracleTargetDecision OieOracleTargetPlanner::selectPriorityTarget(
    const ProposalAcquisitionTarget& rejected_proposal_acquisition,
    bool variance_exceeded, int max_var_idx, int current_chain_priority_idx,
    OieAcceptedDriftTarget accepted_drift, bool current_chain_required,
    const ProposalAcquisitionTarget& pending_band_action) const
{
    const int variance_target = bestVarianceTarget(max_var_idx);

    // Certificate arms are subject to the same noise-floor information
    // gate as the exploration arms: a target whose predictive variance
    // sits at the likelihood floor has a determined outcome and cannot
    // change any certificate, so re-measuring it is informationless. A
    // quasi-periodic outer map (band alternating between two geometries
    // that drift below exact-match resolution) otherwise re-fires the
    // current-chain arm every outer forever while the variance arm
    // starves.
    // The activation stencil is exempt from the noise-floor gate: while it
    // is pending the inner relaxation is skipped, so refusing the purchase
    // leaves nothing else to change and the outer map is the identity
    // (measured on the HEAD Baker board: 1000 outers at arm=none, 0 oracle
    // calls). Each activation purchase either stores a row at the stencil
    // member or is refused by the session's resolution gate, and the
    // observation mask counts both as observed, so the pending set shrinks
    // by one per outer: the arm fires at most three times per candidate.
    // A prediction-kernel boundary outranks the certificate arms. The held
    // image needs data at its current point or its boundary query to extend
    // the region where the motion policy permits surrogate relaxation.
    // Ordinary geometric drift retains its lower acquisition priority.
    if (accepted_drift.kind == OieAcceptedDriftKind::PredictionKernelBoundary &&
        isInterior(accepted_drift.image_index)) {
        if (isCurrentAcquisitionAvailable(accepted_drift.image_index) &&
            !hasTrueCurrentOracleData(accepted_drift.image_index)) {
            return decision(accepted_drift.image_index,
                            OieOracleSelectionArm::PredictionKernelDrift);
        }
        // A measured current image can still have an unmeasured proposal
        // beyond its kernel support. That proposal restores room to relax.
        if (rejected_proposal_acquisition &&
            rejected_proposal_acquisition.image_index ==
                accepted_drift.image_index) {
            return decision(accepted_drift.image_index,
                            OieOracleSelectionArm::RejectedProposal);
        }
    }

    // A supported band needs a resolved posterior to activate its CI.
    if (!ci_active_ && variance_exceeded &&
        isCurrentAcquisitionAvailable(variance_target)) {
        return decision(variance_target, OieOracleSelectionArm::Variance);
    }

    const bool activation_priority =
        !ci_active_ &&
        isCurrentAcquisitionAvailable(current_chain_priority_idx) &&
        !hasTrueCurrentOracleData(current_chain_priority_idx);
    if (activation_priority) {
        return decision(current_chain_priority_idx,
                        OieOracleSelectionArm::ActivationPriority);
    }

    if (current_chain_required &&
        isCurrentAcquisitionAvailable(current_chain_priority_idx) &&
        !hasTrueCurrentOracleData(current_chain_priority_idx) &&
        clearsNoiseFloor(current_chain_priority_idx)) {
        if (climbing_image_converged_only_ && ci_active_ &&
            current_chain_priority_idx == ci_idx_) {
            return decision(ci_idx_,
                            OieOracleSelectionArm::CurrentClimbingImage);
        }
        return decision(current_chain_priority_idx,
                        OieOracleSelectionArm::CurrentChainPriority);
    }

    // A fixed whole-band action owns its own off-path information campaign.
    // It remains an action-level PS-BAX query before and after CI activation;
    // current-chain activation and convergence certificates retain priority.
    if (!frozen_sweep_ && pending_band_action &&
        isInterior(pending_band_action.image_index) &&
        pending_band_action.positions.allFinite()) {
        return decision(pending_band_action.image_index,
                        OieOracleSelectionArm::PSBAX);
    }

    if (rejected_proposal_acquisition &&
        isInterior(rejected_proposal_acquisition.image_index)) {
        return decision(rejected_proposal_acquisition.image_index,
                        OieOracleSelectionArm::RejectedProposal);
    }

    if (frozen_sweep_) {
        if (ci_active_ && isCurrentAcquisitionAvailable(ci_idx_) &&
            !hasTrueCurrentOracleData(ci_idx_)) {
            return decision(ci_idx_,
                            OieOracleSelectionArm::CurrentClimbingImage);
        }
        double best = -std::numeric_limits<double>::infinity();
        int best_idx = -1;
        for (int i = 1; i < n_images_ - 1; ++i) {
            if (!isCurrentAcquisitionAvailable(i) ||
                hasTrueCurrentOracleData(i))
                continue;
            const double variance =
                i < static_cast<int>(per_image_var_.size())
                    ? per_image_var_[i]
                    : -std::numeric_limits<double>::infinity();
            if (gpr::numerics::clearlyGreater(variance, best)) {
                best = variance;
                best_idx = i;
            }
        }
        if (isInterior(best_idx)) {
            return decision(best_idx, OieOracleSelectionArm::FrozenSweep);
        }
        for (int i = 1; i < n_images_ - 1; ++i) {
            if (isCurrentAcquisitionAvailable(i) &&
                !hasTrueCurrentOracleData(i)) {
                return decision(i, OieOracleSelectionArm::FrozenSweep);
            }
        }
        return decision(-1, OieOracleSelectionArm::None);
    }

    // A confident fixed-image recovery owns the local saddle until its MMF
    // hook consumes the current certificate. Unrelated posterior sampling can
    // change the fitted saddle identity before that hook runs. Missing
    // current-chain data and rejected proposals retain their higher priority.
    if (oieLocalRecoverySuppressesReplaceableWork(
            oieLocalRecoveryOwnsReplaceableWork(
                n_images_, local_recovery_image_, image_evaluated_,
                image_observed_current_),
            allow_replaceable_acquisition_)) {
        return decision(-1, OieOracleSelectionArm::None);
    }

    // A geometric frontier blocks the surrogate solve independently of its
    // variance. Ordinary CI samples cannot release a distant frontier;
    // measurements owned by activation or convergence retain priority.
    if (climbing_image_converged_only_ && ci_active_ &&
        !current_chain_required &&
        accepted_drift.kind == OieAcceptedDriftKind::GeometricTrustBoundary &&
        isCurrentAcquisitionAvailable(accepted_drift.image_index) &&
        !hasTrueCurrentOracleData(accepted_drift.image_index)) {
        return decision(accepted_drift.image_index,
                        OieOracleSelectionArm::AcceptedDrift);
    }

    // The convergence target needs its measured force before ordinary
    // uncertainty elsewhere can decide which data the supported band needs.
    // A current CI measurement releases this priority to the band certificate.
    if (climbing_image_converged_only_ && ci_active_ &&
        isCurrentAcquisitionAvailable(ci_idx_)) {
        if (!hasTrueCurrentOracleData(ci_idx_)) {
            return decision(ci_idx_,
                            OieOracleSelectionArm::CurrentClimbingImage);
        }
        if (isCurrentAcquisitionAvailable(current_chain_priority_idx) &&
            !hasTrueCurrentOracleData(current_chain_priority_idx) &&
            clearsNoiseFloor(current_chain_priority_idx)) {
            return decision(current_chain_priority_idx,
                            OieOracleSelectionArm::CertificateDeficit);
        }
    }

    if (variance_exceeded && isCurrentAcquisitionAvailable(variance_target)) {
        return decision(variance_target, OieOracleSelectionArm::Variance);
    }

    // A geometric trust-boundary stop is a distance-to-data bound: the band
    // cannot move past the frontier image until an oracle row exists there,
    // and no other observation changes that distance. The posterior-variance
    // floor therefore does not gate it (ioykF 04_ch3o: 295 of 419 inner
    // exits were drift stops, the frontier failed the floor, and the
    // climbing image was re-evaluated 267 times within 0.03 A of rows it
    // already had). A drift of any other kind keeps the floor.
    if (isCurrentAcquisitionAvailable(accepted_drift.image_index) &&
        !hasTrueCurrentOracleData(accepted_drift.image_index) &&
        (accepted_drift.kind == OieAcceptedDriftKind::GeometricTrustBoundary ||
         clearsNoiseFloor(accepted_drift.image_index))) {
        // Kernel-boundary drift targets are consumed at the dedicated
        // top-ranked kernel arm; any drift reaching here takes the
        // fallback arm.
        return decision(accepted_drift.image_index,
                        OieOracleSelectionArm::AcceptedDrift);
    }

    // Ordinary force/variance deficits are useful fallback evidence, but they
    // do not certify an action that consumes the row immediately. Posterior
    // policies may replace this target with a higher-value information query.
    if (isCurrentAcquisitionAvailable(current_chain_priority_idx) &&
        !hasTrueCurrentOracleData(current_chain_priority_idx) &&
        clearsNoiseFloor(current_chain_priority_idx)) {
        return decision(current_chain_priority_idx,
                        OieOracleSelectionArm::CertificateDeficit);
    }

    const bool ci_needs_current_data = ci_active_ &&
                                       isCurrentAcquisitionAvailable(ci_idx_) &&
                                       !hasTrueCurrentOracleData(ci_idx_);
    if (ci_needs_current_data) {
        return decision(ci_idx_, OieOracleSelectionArm::CurrentClimbingImage);
    }
    if (isCurrentAcquisitionAvailable(variance_target)) {
        return decision(variance_target, OieOracleSelectionArm::Variance);
    }
    return decision(firstUnobservedInterior(),
                    OieOracleSelectionArm::FirstUnobserved);
}

OieOracleTargetDecision
OieOracleTargetPlanner::selectPosteriorAcquisitionTarget(
    const OieOracleTargetDecision& fallback, int image_index,
    OieOracleSelectionArm arm) const
{
    if (!isPosteriorAcquisitionArm(arm)) return fallback;
    if (frozen_sweep_ || fallback.selectedByRejectedProposal() ||
        !isPosteriorAcquisitionReplaceableArm(fallback.arm) ||
        !isCurrentAcquisitionAvailable(image_index) ||
        hasTrueCurrentOracleData(image_index)) {
        return fallback;
    }
    return decision(image_index, arm);
}

OieOracleTargetDecision OieOracleTargetPlanner::selectPosteriorActionTarget(
    const OieOracleTargetDecision& fallback,
    const ProposalAcquisitionTarget& target,
    const bool target_within_training_trust, double posterior_force_variance,
    double force_noise_floor, OieOracleSelectionArm arm) const
{
    if (!isPosteriorAcquisitionArm(arm)) return fallback;
    if (frozen_sweep_ || !ci_active_ || fallback.selectedByRejectedProposal() ||
        !isPosteriorActionReplaceableArm(fallback.arm) || !target ||
        !target_within_training_trust || !isInterior(target.image_index) ||
        !target.positions.allFinite() ||
        !std::isfinite(posterior_force_variance) ||
        posterior_force_variance <= std::max(0.0, force_noise_floor)) {
        return fallback;
    }
    return decision(target.image_index, arm);
}

OieOracleTargetDecision
OieOracleTargetPlanner::selectRequiredCurrentChainMeasurementTarget(
    const OieOracleTargetDecision& fallback, int image_index,
    OieAcceptedDriftTarget blocking_drift) const
{
    if (!isCurrentAcquisitionAvailable(image_index)) return fallback;
    if (climbing_image_converged_only_ && ci_active_ &&
        blocking_drift.kind == OieAcceptedDriftKind::GeometricTrustBoundary &&
        isInterior(blocking_drift.image_index) &&
        fallback.image_index == blocking_drift.image_index &&
        fallback.arm == OieOracleSelectionArm::AcceptedDrift) {
        return fallback;
    }
    if (blocking_drift.kind == OieAcceptedDriftKind::PredictionKernelBoundary &&
        isInterior(blocking_drift.image_index) &&
        fallback.image_index == blocking_drift.image_index &&
        (fallback.arm == OieOracleSelectionArm::PredictionKernelDrift ||
         fallback.selectedByRejectedProposal())) {
        return fallback;
    }
    if (climbing_image_converged_only_ && ci_active_ &&
        fallback.arm == OieOracleSelectionArm::CurrentClimbingImage &&
        fallback.image_index == ci_idx_ && !hasTrueCurrentOracleData(ci_idx_)) {
        return fallback;
    }
    return decision(image_index, OieOracleSelectionArm::CurrentChainPriority);
}

OieOracleTargetDecision OieOracleTargetPlanner::selectExpectedImprovementTarget(
    const OieOracleTargetDecision& fallback, int image_index) const
{
    if (!isCurrentAcquisitionAvailable(image_index) ||
        hasTrueCurrentOracleData(image_index)) {
        return fallback;
    }
    const bool replaceable =
        fallback.arm == OieOracleSelectionArm::None ||
        isPosteriorAcquisitionReplaceableArm(fallback.arm) ||
        fallback.arm == OieOracleSelectionArm::AcceptedDrift ||
        fallback.arm == OieOracleSelectionArm::CurrentChainPriority;
    if (frozen_sweep_ || !replaceable) {
        return fallback;
    }
    return decision(image_index, OieOracleSelectionArm::ExpectedImprovement);
}

OieOracleTargetDecision OieOracleTargetPlanner::selectSurrogateRepairTarget(
    const OieOracleTargetDecision& fallback, const char* inner_exit,
    const OieBandPosteriorReadiness& readiness, bool measurement_owned) const
{
    const int target = readiness.acquisition_image;
    if (measurement_owned || frozen_sweep_ || !ci_active_ ||
        !climbing_image_converged_only_ || readiness.resolved() ||
        fallback.arm != OieOracleSelectionArm::CurrentClimbingImage ||
        fallback.image_index != ci_idx_ ||
        !isCurrentAcquisitionAvailable(target) || target == ci_idx_ ||
        hasTrueCurrentOracleData(target) || inner_exit == nullptr ||
        oieLocalRecoverySuppressesReplaceableWork(
            oieLocalRecoveryOwnsReplaceableWork(
                n_images_, local_recovery_image_, image_evaluated_,
                image_observed_current_),
            allow_replaceable_acquisition_)) {
        return fallback;
    }
    const bool exhausted = std::strcmp(inner_exit, "condition") == 0 ||
                           std::strcmp(inner_exit, "itercap") == 0 ||
                           std::strcmp(inner_exit, "cycle") == 0 ||
                           std::strcmp(inner_exit, "stationary") == 0 ||
                           std::strcmp(inner_exit, "optimizer_stop") == 0;
    if (!exhausted) return fallback;
    // The joint force deficit already includes its likelihood floor. An
    // energy-only noise gate cannot decide whether this row resolves force.
    return decision(target, OieOracleSelectionArm::CurrentChainPriority);
}

OieOracleTargetDecision OieOracleTargetPlanner::selectRecoveryModelGrowthTarget(
    const OieOracleTargetDecision& fallback, int image_index) const
{
    // Recovery growth is the MMF joint-[E,F] evidence campaign. It must
    // replace idle/replaceable arms AND rejected path-coincident thrash:
    // rejected re-oracles already-trained geometries and freezes ntrain while
    // recovery_proposal stays proposed (Baker 04: F stuck 0.178 after a
    // recovery trial reject, ntrain frozen at 138, arm=rejected forever).
    const bool replaceable =
        fallback.arm == OieOracleSelectionArm::None ||
        isPosteriorAcquisitionReplaceableArm(fallback.arm) ||
        fallback.selectedByRejectedProposal();
    if (frozen_sweep_ || !replaceable || !isInterior(image_index)) {
        return fallback;
    }
    return decision(image_index, OieOracleSelectionArm::RecoveryModelGrowth);
}

OieOracleTargetDecision
OieOracleTargetPlanner::selectForceResidualRemeasureTarget(
    const OieOracleTargetDecision& fallback, int max_force_image,
    double max_band_force, double force_tolerance) const
{
    if (frozen_sweep_ || !isCurrentAcquisitionAvailable(max_force_image))
        return fallback;
    if (!shouldPreferForceResidualRemeasure(fallback, max_band_force,
                                            force_tolerance)) {
        return fallback;
    }
    // Residual already known on the current max-force geometry: do not
    // re-oracle the same row every outer (that blocked acquisition_idle OCI).
    // Clear rejected thrash only when the thrash target itself is already a
    // current true row (or is the residual image). Fixed-point / rejected
    // targets that still need measurement must be preserved.
    //
    // Never clear RecoveryModelGrowth here: that arm is the MMF recovery
    // off-path growth campaign. Clearing it while residual force is open
    // freezes exhausted-recovery OCI (Baker 01 under trust-only residual:
    // 952 identical outers at F=1.78, recovery_proposal=proposed but
    // arm=none, final extractable F stuck at dimer handback 0.109718).
    if (hasTrueCurrentOracleData(max_force_image)) {
        if (fallback.selectedByRejectedProposal()) {
            const int thrash_idx = fallback.image_index;
            if (thrash_idx < 0 || thrash_idx == max_force_image ||
                hasTrueCurrentOracleData(thrash_idx)) {
                return decision(-1, OieOracleSelectionArm::None);
            }
            return fallback;
        }
        return fallback;
    }
    // Missing current-chain true force at the residual image: measure it once.
    return selectRequiredCurrentChainMeasurementTarget(fallback,
                                                       max_force_image);
}

bool protectUnmeasuredOffBandProposal(
    OffBandResidualGuard& guard, bool selected_by_rejected,
    bool proposal_has_positions, bool coincides_with_band,
    bool proposal_in_training, const Eigen::VectorXd& proposal,
    double residual_force, double force_tolerance)
{
    if (!(std::isfinite(residual_force) && std::isfinite(force_tolerance) &&
          residual_force > force_tolerance)) {
        guard.armed = false;
        return false;
    }
    if (!selected_by_rejected || !proposal_has_positions ||
        coincides_with_band || proposal_in_training) {
        return false;
    }
    if (!guard.armed) {
        guard.armed = true;
        guard.positions = proposal;
        return true;
    }
    return positionsCoincide(guard.positions, proposal);
}

bool keepProposalWithoutRemeasure(bool proposal_has_positions,
                                  bool proposal_in_training,
                                  int remeasure_image) noexcept
{
    return proposal_has_positions && !proposal_in_training &&
           remeasure_image < 0;
}

bool releaseTrainedPendingAcquisition(ProposalAcquisitionTarget& acquisition,
                                      const gpr::Observation& training,
                                      bool residual_force_open)
{
    if (!residual_force_open || !acquisition ||
        acquisition.positions.size() == 0 ||
        !hasPosition(training, acquisition.positions)) {
        return false;
    }
    acquisition.clear();
    return true;
}

bool shouldPreferForceResidualRemeasure(const OieOracleTargetDecision& decision,
                                        double max_band_force,
                                        double force_tolerance) noexcept
{
    if (!(force_tolerance > 0.0) || !std::isfinite(force_tolerance) ||
        !std::isfinite(max_band_force) || !(max_band_force > force_tolerance)) {
        return false;
    }
    // Idle picker, rejected-proposal thrash, or recovery-growth off-path rows
    // while true force is still above problem tolerance.
    if (decision.image_index < 0) return true;
    return decision.selectedByRejectedProposal() ||
           decision.arm == OieOracleSelectionArm::RecoveryModelGrowth;
}

int selectOieOracleTarget(
    int n_images, bool frozen_sweep, bool ci_active, int ci_idx,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current,
    const std::vector<double>& per_image_var,
    const ProposalAcquisitionTarget& rejected_proposal_acquisition,
    bool variance_exceeded, int max_var_idx, int current_chain_priority_idx,
    bool* selected_by_rejected_proposal)
{
    const std::vector<char> no_posterior_certificate;
    return selectOieOracleTarget(
        n_images, frozen_sweep, ci_active, ci_idx, image_evaluated,
        image_observed_current, no_posterior_certificate, per_image_var,
        rejected_proposal_acquisition, variance_exceeded, max_var_idx,
        current_chain_priority_idx, selected_by_rejected_proposal);
}

int selectOieOracleTarget(
    int n_images, bool frozen_sweep, bool ci_active, int ci_idx,
    const std::vector<char>& image_evaluated,
    const std::vector<char>& image_observed_current,
    const std::vector<char>& image_posterior_certified_current,
    const std::vector<double>& per_image_var,
    const ProposalAcquisitionTarget& rejected_proposal_acquisition,
    bool variance_exceeded, int max_var_idx, int current_chain_priority_idx,
    bool* selected_by_rejected_proposal)
{
    const OieOracleTargetPlanner planner(
        n_images, frozen_sweep, ci_active, ci_idx, image_evaluated,
        image_observed_current, image_posterior_certified_current,
        per_image_var);
    const OieOracleTargetDecision decision = planner.selectPriorityTarget(
        rejected_proposal_acquisition, variance_exceeded, max_var_idx,
        current_chain_priority_idx);
    if (selected_by_rejected_proposal) {
        *selected_by_rejected_proposal = decision.selectedByRejectedProposal();
    }
    return decision.image_index;
}

double maxBandMotion(const Eigen::VectorXd& step, Eigen::Index image_dof)
{
    if (step.size() == 0) return 0.0;
    if (image_dof <= 0) return step.norm();

    double max_motion = 0.0;
    for (Eigen::Index offset = 0; offset < step.size(); offset += image_dof) {
        const Eigen::Index count = std::min(image_dof, step.size() - offset);
        const Eigen::VectorXd image_step = step.segment(offset, count);
        if (count >= 3 && count % 3 == 0) {
            for (Eigen::Index atom = 0; atom < count; atom += 3) {
                max_motion =
                    std::max(max_motion, image_step.segment(atom, 3).norm());
            }
        } else {
            max_motion = std::max(max_motion, image_step.norm());
        }
    }
    return max_motion;
}

Eigen::VectorXd limitBandMotion(const Eigen::VectorXd& step,
                                Eigen::Index image_dof, double max_move)
{
    if (!(max_move > 0.0) || !std::isfinite(max_move)) {
        return Eigen::VectorXd::Zero(step.size());
    }
    const double max_motion = maxBandMotion(step, image_dof);
    if (max_motion > max_move && max_motion > 0.0) {
        return step * (max_move / max_motion);
    }
    return step;
}

Eigen::VectorXd GlobalLBFGSObjective::difference(const Eigen::VectorXd& a,
                                                 const Eigen::VectorXd& b) const
{
    return a - b;
}

Eigen::VectorXd GlobalLBFGSObjective::stepPositions(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& step) const
{
    return positions + step;
}

double GlobalLBFGSObjective::maxMotion(const Eigen::VectorXd& step) const
{
    return maxBandMotion(step, imageDof());
}

Eigen::VectorXd GlobalLBFGSObjective::limitMotion(const Eigen::VectorXd& step,
                                                  double max_move) const
{
    return limitBandMotion(step, imageDof(), max_move);
}

NEBBandObjective::NEBBandObjective(NEBPath& path, std::function<bool()> refresh,
                                   NEBBandObjectiveGeodesicOptions geodesic,
                                   int fixed_image_index,
                                   std::vector<char> active_images)
    : path_(path),
      refresh_(std::move(refresh)),
      geodesic_(std::move(geodesic)),
      fixed_image_index_(fixed_image_index),
      active_images_(std::move(active_images))
{
    if ((geodesic_.n_atoms > 1 || hasFrozenContacts()) &&
        geodesic_.min_distance_ratio_limit > 0.0 &&
        geodesic_.min_distance_ratio_limit < 1.0) {
        const auto endpoint_distance = [&](const Eigen::VectorXd& moving) {
            if (!hasFrozenContacts())
                return geometry::minimumPairDistance(moving, geodesic_.cell);
            Eigen::VectorXd positions(moving.size() +
                                      geodesic_.frozen_positions.size());
            positions << moving, geodesic_.frozen_positions;
            return geometry::minimumPairDistance(positions, geodesic_.cell,
                                                 geodesic_.n_atoms);
        };
        const double endpoint_floor =
            geodesic_.min_distance_ratio_limit *
            std::min(endpoint_distance(path_.image(0).positions),
                     endpoint_distance(
                         path_.image(path_.numImages() - 1).positions));
        std::vector<int> floor_numbers;
        if (static_cast<int>(geodesic_.atomic_numbers.size()) ==
            geodesic_.n_atoms) {
            floor_numbers = geodesic_.atomic_numbers;
            // The fixed atoms follow the moving ones, so the floor's
            // moving_count marks the boundary and frozen-frozen pairs stay
            // out of it.
            if (hasFrozenContacts())
                floor_numbers.insert(floor_numbers.end(),
                                     geodesic_.frozen_atomic_numbers.begin(),
                                     geodesic_.frozen_atomic_numbers.end());
        }
        contact_floor_ =
            geometry::ElementPairContactFloor(endpoint_floor, floor_numbers);
        // The endpoints are geometries the potential treats as ordinary; a
        // pair type they hold inside its covalent onset (a Lennard-Jones
        // solid under a chemical label) takes its floor from them.
        const auto endpoint_frame = [&](const Eigen::VectorXd& moving) {
            if (!hasFrozenContacts()) return moving;
            Eigen::VectorXd positions(moving.size() +
                                      geodesic_.frozen_positions.size());
            positions << moving, geodesic_.frozen_positions;
            return positions;
        };
        contact_floor_.calibrateToGeometries(
            {endpoint_frame(path_.image(0).positions),
             endpoint_frame(path_.image(path_.numImages() - 1).positions)},
            geodesic_.cell, geodesic_.n_atoms);
    }
}

bool NEBBandObjective::hasFrozenContacts() const noexcept
{
    return !geodesic_.frozen_atomic_numbers.empty() &&
           geodesic_.frozen_positions.size() ==
               3 * static_cast<Eigen::Index>(
                       geodesic_.frozen_atomic_numbers.size()) &&
           static_cast<int>(geodesic_.atomic_numbers.size()) ==
               geodesic_.n_atoms;
}

void NEBBandObjective::setActiveImages(std::vector<char> active_images)
{
    active_images_ = std::move(active_images);
}

ProposalAcquisitionTarget holdOieUnsupportedImages(
    NEBBandObjective& objective, const Eigen::VectorXd& accepted_positions,
    const std::vector<char>& blocked_images)
{
    const Eigen::Index dof = objective.imageDof();
    if (dof <= 0 || accepted_positions.size() != objective.positions().size() ||
        blocked_images.size() !=
            static_cast<std::size_t>(accepted_positions.size() / dof + 2)) {
        throw std::invalid_argument("invalid OIE image hold geometry");
    }
    std::vector<char> relaxable = objective.activeImages();
    if (relaxable.empty()) relaxable.assign(blocked_images.size(), 1);
    Eigen::VectorXd held_positions = objective.positions();
    ProposalAcquisitionTarget boundary;
    for (std::size_t i = 0; i < blocked_images.size() && i < relaxable.size();
         ++i) {
        if (!blocked_images[i]) continue;
        if (i > 0 && i + 1 < blocked_images.size()) {
            const Eigen::Index offset = static_cast<Eigen::Index>(i - 1) * dof;
            if (!boundary && relaxable[i] &&
                (held_positions.segment(offset, dof).array() !=
                 accepted_positions.segment(offset, dof).array())
                    .any()) {
                boundary.image_index = static_cast<int>(i);
                boundary.positions = held_positions.segment(offset, dof);
            }
            held_positions.segment(offset, dof) =
                accepted_positions.segment(offset, dof);
        }
        relaxable[i] = 0;
    }
    // Rollback uses the original motion mask; a held image cannot move.
    objective.setPositions(held_positions);
    objective.setActiveImages(std::move(relaxable));
    return boundary;
}

bool NEBBandObjective::imageIsActive(int image_idx) const
{
    if (image_idx == fixed_image_index_) return false;
    if (active_images_.empty()) return true;
    return image_idx >= 0 &&
           image_idx < static_cast<int>(active_images_.size()) &&
           active_images_[static_cast<std::size_t>(image_idx)] != 0;
}

Eigen::VectorXd NEBBandObjective::positions() const
{
    const int n_interior = path_.numImages() - 2;
    if (n_interior <= 0) return Eigen::VectorXd();
    const Eigen::Index per = path_.image(1).positions.size();
    Eigen::VectorXd r(static_cast<Eigen::Index>(n_interior) * per);
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        r.segment(static_cast<Eigen::Index>(i - 1) * per, per) =
            path_.image(i).positions;
    }
    return r;
}

Eigen::VectorXd NEBBandObjective::force() const
{
    const int n_interior = path_.numImages() - 2;
    if (n_interior <= 0) return Eigen::VectorXd();
    const Eigen::Index per = path_.image(1).positions.size();
    Eigen::VectorXd f(static_cast<Eigen::Index>(n_interior) * per);
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        f.segment(static_cast<Eigen::Index>(i - 1) * per, per) =
            path_.nebForce(i);
        path_.maskFixedForce(
            f.segment(static_cast<Eigen::Index>(i - 1) * per, per));
    }
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        if (!imageIsActive(i)) {
            f.segment(static_cast<Eigen::Index>(i - 1) * per, per).setZero();
        }
    }
    // The NEB force combines perpendicular PES force with tangential spring
    // force. Internal coordinates constrain and retract trial steps in
    // stepPositions(); force-space preconditioning would alter NEB fixed
    // points and mix the two components.
    return f;
}

void NEBBandObjective::setPositions(const Eigen::VectorXd& positions)
{
    const int n_interior = path_.numImages() - 2;
    if (n_interior <= 0) return;
    const Eigen::Index per = path_.image(1).positions.size();
    const Eigen::VectorXd canonical_positions =
        detail::broadcastRootVector(positions);
    if (canonical_positions.size() !=
        static_cast<Eigen::Index>(n_interior) * per) {
        return;
    }
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        if (!imageIsActive(i)) continue;
        path_.image(i).positions = canonical_positions.segment(
            static_cast<Eigen::Index>(i - 1) * per, per);
        path_.pinFixedAtoms(path_.image(i).positions);
        path_.image(i).evaluated = false;
    }
    clean_ = false;
}

bool NEBBandObjective::stepAdmissible(const Eigen::VectorXd& from,
                                      const Eigen::VectorXd& to) const
{
    const Eigen::Index per = imageDof();
    if (!from.allFinite() || !to.allFinite() || per <= 0 ||
        from.size() != (path_.numImages() - 2) * per ||
        to.size() != from.size())
        return false;
    if (!contact_floor_.active()) return true;
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        const Eigen::Index offset = static_cast<Eigen::Index>(i - 1) * per;
        auto ratio = [&](const Eigen::VectorXd& positions) {
            if (hasFrozenContacts()) {
                Eigen::VectorXd frame(per + geodesic_.frozen_positions.size());
                frame << positions.segment(offset, per),
                    geodesic_.frozen_positions;
                return contact_floor_.minimumRatio(frame, geodesic_.cell,
                                                   per / 3);
            }
            return contact_floor_.minimumRatio(positions.segment(offset, per),
                                               geodesic_.cell);
        };
        // minimumRatio is capped at one. A feasible image stays feasible;
        // a compressed seed can separate its atoms but cannot compress more.
        if (ratio(to) < ratio(from)) return false;
    }
    return true;
}

double NEBBandObjective::merit() const
{
    double sum = 0.0;
    bool any = false;
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        if (!imageIsActive(i)) continue;
        const double e = path_.image(i).energy;
        if (!std::isfinite(e)) return std::numeric_limits<double>::quiet_NaN();
        sum += e;
        any = true;
    }
    return any ? sum : std::numeric_limits<double>::quiet_NaN();
}

Eigen::VectorXd NEBBandObjective::projectPerpendicular(
    const Eigen::VectorXd& v) const
{
    const int n_interior = path_.numImages() - 2;
    if (n_interior <= 0) return v;
    const Eigen::Index per = path_.image(1).positions.size();
    if (v.size() != static_cast<Eigen::Index>(n_interior) * per) return v;
    Eigen::VectorXd out = v;
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        if (!imageIsActive(i)) continue;
        Eigen::VectorXd tau = path_.tangentAt(i);
        const double nt = tau.norm();
        if (!(nt > 0.0) || tau.size() != per) continue;
        tau /= nt;
        auto seg = out.segment(static_cast<Eigen::Index>(i - 1) * per, per);
        seg -= tau.dot(seg) * tau;
    }
    return out;
}

void NEBBandObjective::respace()
{
    if (path_.numImages() < 3) return;
    (void)path_.reparametrizeByArcLength();
    for (int i = 1; i < path_.numImages() - 1; ++i) {
        path_.image(i).evaluated = false;
    }
    clean_ = false;
}

bool NEBBandObjective::refresh(bool finite_difference_step)
{
    if (!finite_difference_step && clean_) return true;
    const bool ok = refresh_ ? refresh_() : (path_.computeNEBForces(), true);
    if (ok && !finite_difference_step) clean_ = true;
    return ok;
}

Eigen::Index NEBBandObjective::imageDof() const
{
    if (path_.numImages() <= 2) return 0;
    return path_.image(1).positions.size();
}

Eigen::VectorXd internalTrustFromPathSpacing(
    const NEBPath& path,
    const gpr::geometry::InternalCoordinateSet& internal_coordinates)
{
    const int n_images = path.numImages();
    if (n_images < 2) return Eigen::VectorXd();
    std::vector<Eigen::VectorXd> q(static_cast<std::size_t>(n_images));
    Eigen::Index n_primitives = -1;
    try {
        for (int i = 0; i < n_images; ++i) {
            q[static_cast<std::size_t>(i)] =
                internal_coordinates.values(path.image(i).positions);
            if (n_primitives < 0)
                n_primitives = q[static_cast<std::size_t>(i)].size();
            if (q[static_cast<std::size_t>(i)].size() != n_primitives)
                return Eigen::VectorXd();
        }
    } catch (const std::invalid_argument&) {
        return Eigen::VectorXd();
    } catch (const std::runtime_error&) {
        return Eigen::VectorXd();
    }
    if (n_primitives <= 0) return Eigen::VectorXd();
    Eigen::VectorXd trust = Eigen::VectorXd::Zero(n_primitives);
    std::vector<double> spacing(static_cast<std::size_t>(n_images - 1));
    for (Eigen::Index k = 0; k < n_primitives; ++k) {
        bool finite = true;
        for (int i = 0; i + 1 < n_images; ++i) {
            const double dq = std::abs(q[static_cast<std::size_t>(i + 1)](k) -
                                       q[static_cast<std::size_t>(i)](k));
            if (!std::isfinite(dq)) {
                finite = false;
                break;
            }
            spacing[static_cast<std::size_t>(i)] = dq;
        }
        if (!finite) continue;
        auto mid = spacing.begin() + spacing.size() / 2;
        std::nth_element(spacing.begin(), mid, spacing.end());
        trust(k) = *mid;
    }
    // Kind-median floor: a spectator primitive with a tiny-but-nonzero
    // median spacing otherwise annihilates the whole step (the scale test
    // divides by its radius; Baker 20 accepted 300 zero-length steps per
    // outer and deadlocked with the acquisition seeing no new geometry).
    // Each primitive's radius is floored at the median radius of its own
    // KIND (bond/angle/dihedral), so spectators inherit the traversal
    // scale of their kind while staying unit-consistent. Kinds the band
    // does not traverse at all keep zero radii and stay unconstrained.
    const auto& prims = internal_coordinates.primitives();
    if (static_cast<Eigen::Index>(prims.size()) == n_primitives) {
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<double> kind_radii;
            for (Eigen::Index k = 0; k < n_primitives; ++k) {
                if (static_cast<int>(prims[static_cast<std::size_t>(k)].kind) ==
                        kind &&
                    trust(k) > 0.0) {
                    kind_radii.push_back(trust(k));
                }
            }
            if (kind_radii.empty()) continue;
            auto mid = kind_radii.begin() + kind_radii.size() / 2;
            std::nth_element(kind_radii.begin(), mid, kind_radii.end());
            const double kind_median = *mid;
            for (Eigen::Index k = 0; k < n_primitives; ++k) {
                if (static_cast<int>(prims[static_cast<std::size_t>(k)].kind) ==
                        kind &&
                    trust(k) > 0.0 && trust(k) < kind_median) {
                    trust(k) = kind_median;
                }
            }
        }
    }
    return trust;
}

Eigen::VectorXd NEBBandObjective::stepPositions(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& step) const
{
    Eigen::VectorXd physical_step;
    const Eigen::VectorXd* effective_step = &step;
    const Eigen::Index image_dof = imageDof();
    if (path_.molecularRigidMotion() && positions.size() == step.size() &&
        image_dof > 0 && positions.size() % image_dof == 0) {
        physical_step = step;
        for (Eigen::Index offset = 0; offset < positions.size();
             offset += image_dof) {
            path_.projectPhysicalVector(
                positions.segment(offset, image_dof),
                physical_step.segment(offset, image_dof));
        }
        effective_step = &physical_step;
    }
    const auto preserve_inactive_images = [&](Eigen::VectorXd trial) {
        const Eigen::Index per = imageDof();
        if (per > 0 && trial.size() == positions.size()) {
            for (int i = 1; i < path_.numImages() - 1; ++i) {
                const Eigen::Index offset =
                    static_cast<Eigen::Index>(i - 1) * per;
                if (imageIsActive(i)) {
                    if (contact_floor_.active() && hasFrozenContacts()) {
                        // The fixed atoms ride along unchanged in both
                        // geometries, so they bound the moving ones and
                        // never move themselves.
                        const Eigen::Index n_frozen =
                            geodesic_.frozen_positions.size();
                        Eigen::VectorXd from(per + n_frozen);
                        Eigen::VectorXd to(per + n_frozen);
                        from << positions.segment(offset, per),
                            geodesic_.frozen_positions;
                        to << trial.segment(offset, per),
                            geodesic_.frozen_positions;
                        trial.segment(offset, per) =
                            contact_floor_
                                .limitStep(from, to, geodesic_.cell, per / 3)
                                .head(per);
                    } else if (contact_floor_.active()) {
                        trial.segment(offset, per) = contact_floor_.limitStep(
                            positions.segment(offset, per),
                            trial.segment(offset, per), geodesic_.cell);
                    }
                    if (path_.molecularRigidMotion()) {
                        trial.segment(offset, per) =
                            path_.alignMolecularGeometry(
                                positions.segment(offset, per),
                                trial.segment(offset, per));
                    }
                    path_.pinFixedAtoms(trial.segment(offset, per));
                    continue;
                }
                trial.segment(offset, per) = positions.segment(offset, per);
            }
        }
        return trial;
    };
    // Internal-coordinate constrained step (Sella
    // restricted_step.MaxInternalStep
    // + retraction). Limits the per-image step so the largest linearised
    // internal-coordinate change (bond/angle) stays within an internal trust
    // radius, then retracts the (possibly scaled) step back onto the
    // internal-coordinate manifold. This keeps the band/dimer relaxation from
    // stepping into broken geometries that the GP then learns (the silylene
    // force blow-up / sub-reactant collapses). The trust radii are the band's
    // own per-primitive inter-image spacings (internalTrustFromPathSpacing),
    // so the constraint is parameter-free and unit-consistent per primitive.
    const bool derived_trust =
        geodesic_.internal_trust_per_primitive.size() > 0 &&
        geodesic_.internal_trust_per_primitive.maxCoeff() > 0.0;
    const bool constrained_step =
        derived_trust && geodesic_.internal_coordinates != nullptr;

    const bool min_distance_capped = geodesic_.min_distance_ratio_limit > 0.0 &&
                                     geodesic_.min_distance_ratio_limit < 1.0 &&
                                     geodesic_.n_atoms > 1;

    if (!geodesic_.enabled && !constrained_step && !min_distance_capped) {
        return preserve_inactive_images(positions + *effective_step);
    }
    if (positions.size() != step.size())
        return preserve_inactive_images(positions + step);
    const Eigen::Index per = imageDof();
    if (per <= 0 || per != static_cast<Eigen::Index>(3 * geodesic_.n_atoms) ||
        positions.size() % per != 0) {
        return preserve_inactive_images(positions + *effective_step);
    }

    Eigen::VectorXd trial(positions.size());
    try {
        for (Eigen::Index offset = 0; offset < positions.size();
             offset += per) {
            const Eigen::VectorXd p = positions.segment(offset, per);
            Eigen::VectorXd s = effective_step->segment(offset, per);
            if (min_distance_capped) {
                // Minimum-distance step limit (Eq. 5.3): cap every atom's
                // displacement at 0.5 * (1 - r_limit) * d_min so one step
                // cannot close any interatomic contact below
                // r_limit * d_min. This is the anti-clash brake the
                // feature-space trust radius cannot provide: a wall
                // geometry oracled once poisons the amplitude fit for the
                // rest of the run.
                const double d_min =
                    geometry::minimumPairDistance(p, geodesic_.cell);
                if (std::isfinite(d_min) && d_min > 0.0) {
                    const double cap =
                        0.5 * (1.0 - geodesic_.min_distance_ratio_limit) *
                        d_min;
                    double max_disp = 0.0;
                    for (int a = 0; a < geodesic_.n_atoms; ++a) {
                        max_disp =
                            std::max(max_disp, s.segment(3 * a, 3).norm());
                    }
                    if (max_disp > cap && cap > 0.0) s *= cap / max_disp;
                }
            }
            if (constrained_step) {
                // MaxInternalStep trust region: scale the Cartesian step so
                // no linearised internal-coordinate change exceeds its trust
                // radius. Scalar env radius applies across primitives; the
                // derived radii test each primitive against its own
                // inter-image spacing.
                const Eigen::MatrixXd B =
                    geodesic_.internal_coordinates->jacobian(p);
                if (B.cols() == s.size() && B.rows() > 0) {
                    const Eigen::VectorXd ds_int = B * s;
                    double worst_ratio = 1.0;
                    for (Eigen::Index k = 0; k < ds_int.size(); ++k) {
                        const double radius =
                            k < geodesic_.internal_trust_per_primitive.size()
                                ? geodesic_.internal_trust_per_primitive(k)
                                : 0.0;
                        if (!(radius > 0.0)) continue;
                        const double change = std::abs(ds_int(k));
                        if (std::isfinite(change) &&
                            change / radius > worst_ratio)
                            worst_ratio = change / radius;
                    }
                    if (worst_ratio > 1.0) s /= worst_ratio;
                }
            }
            if (!geodesic_.enabled && !constrained_step) {
                // Min-distance cap only: plain Cartesian step, no
                // geodesic retraction semantics were requested.
                trial.segment(offset, per) = p + s;
            } else if (geodesic_.internal_coordinates) {
                trial.segment(offset, per) =
                    geodesic_.internal_coordinates->retractLinearized(p, s);
            } else {
                const std::array<double, 9>* geodesic_cell =
                    gpr::geometry::cellIsMicLattice(geodesic_.cell.data())
                        ? &geodesic_.cell
                        : nullptr;
                trial.segment(offset, per) =
                    NEBPath::inverseDistanceGeodesicStep(geodesic_.n_atoms,
                                                         geodesic_.moving_atoms,
                                                         p, s, geodesic_cell);
            }
        }
    } catch (const std::invalid_argument&) {
        return preserve_inactive_images(positions + *effective_step);
    } catch (const std::runtime_error&) {
        return preserve_inactive_images(positions + *effective_step);
    }
    return preserve_inactive_images(
        trial.allFinite() ? trial : positions + *effective_step);
}

GlobalLBFGSOptimizer::GlobalLBFGSOptimizer(GlobalLBFGSOptions options)
    : options_(options)
{
}

void emitMaxMoveTrustRegionWarning(double max_move, bool& warned)
{
    // 0.2 A is the eOn default and the practical upper bound where
    // the L-BFGS quadratic model still holds. One-shot per
    // (optimizer, max_move) pair.
    if (max_move > 0.2 && !warned) {
        std::cerr << "[gpneb] WARNING: max_move=" << max_move
                  << " exceeds 0.2 A" << std::endl;
        warned = true;
    }
}

void GlobalLBFGSOptimizer::warnIfMaxMoveExceedsTrustRegion(double max_move)
{
    emitMaxMoveTrustRegionWarning(max_move, max_move_warned_);
}

void GlobalLBFGSOptimizer::clearHistory()
{
    s_history_.clear();
    y_history_.clear();
    rho_history_.clear();
}

void GlobalLBFGSOptimizer::reset()
{
    clearHistory();
    iteration_ = 0;
    r_prev_.resize(0);
    f_prev_.resize(0);
    last_curvature_dot_ = 0.0;
    sketched_h0_.reset();
}

void GlobalLBFGSOptimizer::rebuildSketchedH0(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& hvp,
    int n_dof)
{
    if (options_.sketch_h0_rank <= 0 || n_dof <= 0) return;
    const int k = std::min(options_.sketch_h0_rank, n_dof);
    if (!sketched_h0_ || sketched_h0_->n_dof() != n_dof ||
        sketched_h0_->sketch_rank() != k) {
        sketched_h0_ = std::make_unique<gpr::optim::SketchedHessianH0>(
            n_dof, k, options_.sketch_seed != 0 ? options_.sketch_seed : 1ULL);
    }
    sketched_h0_->rebuild(hvp);
}

bool GlobalLBFGSOptimizer::update(const GlobalLBFGSObjective& objective,
                                  const Eigen::VectorXd& r1,
                                  const Eigen::VectorXd& r0,
                                  const Eigen::VectorXd& f1,
                                  const Eigen::VectorXd& f0)
{
    Eigen::VectorXd s0 = objective.difference(r1, r0);
    Eigen::VectorXd y0 = f0 - f1;
    gpr::optim::excludeNonPositiveCurvatureBlock(
        s0, y0, curvature_exclude_offset_, curvature_exclude_len_);
    last_curvature_dot_ = s0.dot(y0);
    // A nonfinite or degenerate secant cannot define rho. getStep applies
    // the same block policy before rejecting a nonpositive full pair.
    if (!std::isfinite(last_curvature_dot_) ||
        std::abs(last_curvature_dot_) < 1e-30) {
        return false;
    }

    s_history_.push_back(s0);
    y_history_.push_back(y0);
    rho_history_.push_back(1.0 / last_curvature_dot_);

    const int memory = std::max(
        1, std::min(options_.memory,
                    static_cast<int>(std::max<Eigen::Index>(1, s0.size()))));
    while (static_cast<int>(s_history_.size()) > memory) {
        s_history_.pop_front();
        y_history_.pop_front();
        rho_history_.pop_front();
    }
    return true;
}

Eigen::VectorXd GlobalLBFGSOptimizer::getStep(
    GlobalLBFGSObjective& objective, double max_move,
    const Eigen::VectorXd& force, const Eigen::VectorXd& positions,
    std::optional<double> initial_inverse_curvature)
{
    double H0 = options_.inverse_curvature;
    if (!(H0 > 0.0) || !std::isfinite(H0)) H0 = 0.01;
    const bool use_measured_curvature =
        iteration_ == 0 && initial_inverse_curvature.has_value() &&
        std::isfinite(*initial_inverse_curvature) &&
        *initial_inverse_curvature > 0.0;
    if (use_measured_curvature) H0 = *initial_inverse_curvature;

    if (iteration_ > 0 && r_prev_.size() == positions.size() &&
        f_prev_.size() == force.size()) {
        Eigen::VectorXd dr = objective.difference(positions, r_prev_);
        Eigen::VectorXd df = f_prev_ - force;
        gpr::optim::excludeNonPositiveCurvatureBlock(
            dr, df, curvature_exclude_offset_, curvature_exclude_len_);
        const double denom = dr.dot(df);
        const double df_norm2 = df.squaredNorm();
        // A non-positive force secant gives a non-positive inverse-Hessian
        // scale. The reference eOn L-BFGS discards that curvature model and
        // takes a bounded force step, preserving descent orientation without
        // introducing a second displacement scale.
        if (!(denom > 0.0) || !std::isfinite(denom) || !(df_norm2 > 0.0) ||
            !std::isfinite(df_norm2)) {
            clearHistory();
            return objective.limitMotion(1000.0 * force, max_move);
        }
        if (options_.auto_scale) {
            H0 = gpr::optim::barzilaiBorweinInverseScale(dr, df, H0);
        }
    }

    if (iteration_ == 0 && !use_measured_curvature && options_.auto_scale &&
        options_.finite_difference > 0.0) {
        const double force_norm = force.norm();
        if (force_norm > 0.0 && std::isfinite(force_norm)) {
            const Eigen::VectorXd unit = force / force_norm;
            objective.setPositions(objective.stepPositions(
                positions, options_.finite_difference * unit));
            if (!objective.refresh(true)) {
                objective.setPositions(positions);
                (void)objective.refresh(false);
                return objective.limitMotion(H0 * force, max_move);
            }
            const Eigen::VectorXd gradient_delta = -objective.force() + force;
            const double C =
                gradient_delta.dot(unit) / options_.finite_difference;
            objective.setPositions(positions);
            if (!objective.refresh(false)) {
                return objective.limitMotion(H0 * force, max_move);
            }
            H0 = (std::abs(C) < 1e-300) ? -1.0 : 1.0 / C;
            if (!(H0 > 0.0) || !std::isfinite(H0)) {
                clearHistory();
                return objective.limitMotion(1000.0 * force, max_move);
            }
        }
    }

    // Shared Nocedal two-loop recursion -- one kernel, one DRY home.
    // The dimer rotation + translation call into the same
    // gpr::optim::twoLoopRecursion via LBFGS::execute.
    //
    // Sketched L-BFGS (Gower-Richtarik 2015 sketch-and-project view):
    // when sketch_history > 0 and < |s_history_|, uniformly sub-sample
    // sketch_history pairs from the history and call the kernel on
    // the sketched deques. Equivalent to a {0,1}-sketch matrix
    // selecting which curvature pairs participate in the H_k apply.
    // The sketch RNG (splitmix64) is seeded once from sketch_seed on
    // the first call. When sketch_history == 0 or >= history size,
    // this is a no-op and the standard full-history L-BFGS runs.
    const int k_sketch = options_.sketch_history;
    Eigen::VectorXd z;
    if (k_sketch > 0 && k_sketch < static_cast<int>(s_history_.size())) {
        if (sketch_rng_state_ == 0) {
            sketch_rng_state_ =
                options_.sketch_seed != 0 ? options_.sketch_seed : 1ULL;
        }
        const std::size_t m = s_history_.size();
        std::vector<std::size_t> idx(m);
        std::iota(idx.begin(), idx.end(), std::size_t{0});
        // Fisher-Yates partial shuffle using splitmix64.
        for (std::size_t i = 0; i < static_cast<std::size_t>(k_sketch); ++i) {
            sketch_rng_state_ += 0x9E3779B97F4A7C15ULL;
            uint64_t z64 = sketch_rng_state_;
            z64 = (z64 ^ (z64 >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z64 = (z64 ^ (z64 >> 27)) * 0x94D049BB133111EBULL;
            z64 = z64 ^ (z64 >> 31);
            const std::size_t pick = i + (z64 % (m - i));
            std::swap(idx[i], idx[pick]);
        }
        // Sketched pairs must remain in original (chronological) order
        // so the two-loop's most-recent-first / oldest-first iteration
        // semantics stay correct after sub-sampling.
        std::sort(idx.begin(), idx.begin() + k_sketch);
        std::deque<Eigen::VectorXd> s_sk, y_sk;
        std::deque<double> rho_sk;
        for (int i = 0; i < k_sketch; ++i) {
            s_sk.push_back(s_history_[idx[i]]);
            y_sk.push_back(y_history_[idx[i]]);
            rho_sk.push_back(rho_history_[idx[i]]);
        }
        z = gpr::optim::twoLoopRecursion(s_sk, y_sk, rho_sk, force, H0);
    } else {
        // Sketched-Nystrom H0 if a SketchedHessianH0 has data for the current
        // rebuild epoch; otherwise use scalar H0 = gamma * I.
        if (sketched_h0_ && sketched_h0_->ready()) {
            auto apply_h0 = [this,
                             H0](const Eigen::VectorXd& v) -> Eigen::VectorXd {
                return sketched_h0_->apply(v, H0);
            };
            z = gpr::optim::twoLoopRecursion(s_history_, y_history_,
                                             rho_history_, force, apply_h0);
        } else {
            z = gpr::optim::twoLoopRecursion(s_history_, y_history_,
                                             rho_history_, force, H0);
        }
    }

    const Eigen::VectorXd proposed = -z;
    // max_move bounds the region where the quasi-Newton model is trusted.
    // The reference eOn distance reset discards a model whose proposal
    // reaches that boundary and retries with the scalar H0 force step.
    const double proposed_motion = objective.maxMotion(proposed);
    if (options_.distance_reset && max_move > 0.0 && std::isfinite(max_move) &&
        std::isfinite(proposed_motion) && proposed_motion >= max_move) {
        clearHistory();
        return objective.limitMotion(H0 * force, max_move);
    }

    const double proposed_norm = proposed.norm();
    const double force_norm = force.norm();
    if (proposed_norm > 0.0 && force_norm > 0.0 && options_.angle_reset) {
        double cos_angle = proposed.dot(force) / (proposed_norm * force_norm);
        cos_angle = std::clamp(cos_angle, -1.0, 1.0);
        constexpr double pi = 3.14159265358979323846;
        const double angle = std::acos(cos_angle) * 180.0 / pi;
        if (angle > 90.0) {
            clearHistory();
            return objective.limitMotion(H0 * force, max_move);
        }
    }

    return objective.limitMotion(proposed, max_move);
}

bool GlobalLBFGSOptimizer::step(GlobalLBFGSObjective& objective,
                                double max_move,
                                std::optional<double> initial_inverse_curvature)
{
    warnIfMaxMoveExceedsTrustRegion(max_move);
    if (!objective.refresh(false)) return false;
    const Eigen::VectorXd r = objective.positions();
    const Eigen::VectorXd f = objective.force();
    if (r.size() == 0 || f.size() != r.size()) return false;

    if (iteration_ > 0 && r_prev_.size() == r.size() &&
        f_prev_.size() == f.size()) {
        (void)update(objective, r, r_prev_, f, f_prev_);
    }

    const Eigen::VectorXd dr =
        getStep(objective, max_move, f, r, initial_inverse_curvature);
    objective.setPositions(objective.stepPositions(r, dr));
    r_prev_ = r;
    f_prev_ = f;
    ++iteration_;
    return true;
}

std::vector<int> pathAwareTopologyImageIndices(const NEBPath& path)
{
    const int n = path.numImages();
    std::vector<int> out;
    if (n <= 0) return out;
    out.reserve(static_cast<std::size_t>(n));
    std::vector<char> seen(static_cast<std::size_t>(n), 0);
    const auto push = [&](int i) {
        if (i < 0 || i >= n) return;
        char& flag = seen[static_cast<std::size_t>(i)];
        if (flag != 0) return;
        flag = 1;
        out.push_back(i);
    };
    push(0);
    if (n >= 2) push(n - 1);
    for (int i = 0; i < n; ++i) {
        if (path.image(i).is_climbing) push(i);
    }
    for (int i = 0; i < n; ++i)
        push(i);
    return out;
}

std::shared_ptr<const gpr::geometry::InternalCoordinateSet>
makeMolecularInternalCoordinatesForPath(const NEBPath& path,
                                        const GPNEBConfig& config)
{
    if (!(config.n_atoms > 0 && path.numImages() > 0)) {
        return {};
    }
    const Eigen::Index dof = path.image(0).positions.size();
    if (dof != static_cast<Eigen::Index>(3 * config.n_atoms)) {
        return {};
    }

    const auto kind = config.use_relative_neighborhood_graph
                          ? gpr::geometry::BondGraphKind::RelativeNeighborhood
                          : gpr::geometry::BondGraphKind::Gabriel;
    try {
        std::vector<Eigen::VectorXd> geometries;
        geometries.reserve(static_cast<std::size_t>(path.numImages()));
        for (const int i: pathAwareTopologyImageIndices(path)) {
            if (path.image(i).positions.size() != dof ||
                !path.image(i).positions.allFinite()) {
                return {};
            }
            geometries.push_back(path.image(i).positions);
        }
        // Path-union: endpoints, CI, and current images. A forming or
        // breaking pair that is a Gabriel (or RNG) edge at either
        // endpoint stays in the redundant set so the SVD chart rank
        // does not jump at the TS.
        const std::array<double, 9> lattice =
            gpr::geometry::micLattice(config.cell);
        const auto union_bonds = gpr::geometry::unionBondGraph(
            config.n_atoms, geometries, config.moving_atoms, kind, lattice);
        return std::make_shared<gpr::geometry::InternalCoordinateSet>(
            config.n_atoms, config.moving_atoms,
            gpr::geometry::resolveCollinearAngles(
                gpr::geometry::primitiveTopologyFromBondGraph(config.n_atoms,
                                                              union_bonds),
                geometries, lattice),
            lattice);
    } catch (const std::invalid_argument&) {
        return {};
    }
}

std::shared_ptr<const gpr::geometry::InternalCoordinateSet>
makeGeodesicInternalCoordinatesForPath(const NEBPath& path,
                                       const GPNEBConfig& config)
{
    if (!config.sidpp_geodesic || !config.geodesic_retraction) return {};
    return makeMolecularInternalCoordinatesForPath(path, config);
}

std::shared_ptr<const gpr::geometry::InternalCoordinateChart>
makeImageInternalCoordinateChart(
    std::shared_ptr<const gpr::geometry::InternalCoordinateSet> internals,
    const Eigen::VectorXd& positions)
{
    if (!internals || positions.size() <= 0 || !positions.allFinite()) {
        return {};
    }
    try {
        auto chart = std::make_shared<gpr::geometry::InternalCoordinateChart>(
            std::move(internals), positions);
        if (!chart->valid()) return {};
        return chart;
    } catch (const std::invalid_argument&) {
        return {};
    }
}

bool attachImageManifoldChart(
    ActiveLearningSession& session, int i,
    const std::shared_ptr<const gpr::geometry::InternalCoordinateSet>&
        internals,
    const Eigen::VectorXd& positions)
{
    if (i < 0 || i >= static_cast<int>(session.image_models.size())) {
        return false;
    }
    const auto& existing = session.image_models[i].internalCoordinateChart();
    std::shared_ptr<const gpr::geometry::InternalCoordinateChart> chart;
    if (existing && internals && existing->valid() &&
        existing->internalCoordinates().hasSameDefinition(*internals) &&
        existing->anchor().size() == positions.size() &&
        existing->anchor().isApprox(positions, 0.0)) {
        chart = existing;
    } else {
        chart = makeImageInternalCoordinateChart(internals, positions);
    }
    if (!session.setImageInternalCoordinateChart(i, std::move(chart))) {
        session.image_models[i].clearInternalCoordinateChart();
        return false;
    }
    return true;
}

bool attachGlobalManifoldChart(
    ActiveLearningSession& session,
    const std::shared_ptr<const gpr::geometry::InternalCoordinateSet>&
        internals,
    const Eigen::VectorXd& positions)
{
    const auto& existing = session.globalInternalCoordinateChart();
    std::shared_ptr<const gpr::geometry::InternalCoordinateChart> chart;
    if (existing && internals && existing->valid() &&
        existing->internalCoordinates().hasSameDefinition(*internals) &&
        existing->anchor().size() == positions.size() &&
        existing->anchor().isApprox(positions, 0.0)) {
        chart = existing;
    } else {
        chart = makeImageInternalCoordinateChart(internals, positions);
    }
    return session.setGlobalInternalCoordinateChart(std::move(chart));
}

bool attachGlobalManifoldChart(
    gpr::GaussianProcessRegression& gp, const gpr::Observation* training_obs,
    const std::shared_ptr<const gpr::geometry::InternalCoordinateSet>&
        internals,
    const Eigen::VectorXd& positions)
{
    auto& covariance = gp.getSexpAtCovarianceFunction();
    const bool had_chart = covariance.usesManifoldChart();
    auto rematerialize = [&]() {
        if (training_obs && training_obs->R.rows() > 0) {
            gp.updateModelWithFullData(*training_obs);
        }
    };
    auto chart = makeImageInternalCoordinateChart(internals, positions);
    if (!chart) {
        if (had_chart) {
            covariance.clearManifoldChart();
            rematerialize();
        }
        return false;
    }
    const std::optional<double> length_scale =
        gp.inferInternalCoordinateLengthScale(*chart);
    if (!length_scale) {
        if (had_chart) {
            covariance.clearManifoldChart();
            rematerialize();
        }
        return false;
    }
    gp.setInternalCoordinateChart(std::move(chart), *length_scale);
    rematerialize();
    return true;
}

void attachClassicGlobalManifoldChart(const GPNEBConfig& config,
                                      const NEBPath& path,
                                      ActiveLearningSession* session,
                                      gpr::GaussianProcessRegression& gp,
                                      const gpr::Observation& training_obs)
{
    if (config.atomic_environments || !config.attach_manifold_chart ||
        !usesClassicJointEnergyForcePrior(config.model_profile) ||
        path.numImages() <= 0) {
        return;
    }
    const auto internals =
        makeMolecularInternalCoordinatesForPath(path, config);
    const Eigen::VectorXd& anchor = path.image(path.numImages() / 2).positions;
    if (session) {
        (void)attachGlobalManifoldChart(*session, internals, anchor);
    } else {
        (void)attachGlobalManifoldChart(gp, &training_obs, internals, anchor);
    }
}

const char* measuredNebStepStatusName(MeasuredNebStepStatus status) noexcept
{
    switch (status) {
        case MeasuredNebStepStatus::NotRequested:
            return "not_requested";
        case MeasuredNebStepStatus::Proposed:
            return "proposed";
        case MeasuredNebStepStatus::InvalidPath:
            return "invalid_path";
        case MeasuredNebStepStatus::InvalidSelection:
            return "invalid_selection";
        case MeasuredNebStepStatus::InvalidImageState:
            return "invalid_image_state";
        case MeasuredNebStepStatus::InvalidPosteriorSample:
            return "invalid_posterior_sample";
        case MeasuredNebStepStatus::MissingMeasurement:
            return "missing_measurement";
        case MeasuredNebStepStatus::NonFiniteForce:
            return "nonfinite_force";
        case MeasuredNebStepStatus::Stationary:
            return "stationary";
        case MeasuredNebStepStatus::OptimizerRejected:
            return "optimizer_rejected";
    }
    return "unknown";
}

std::vector<Eigen::VectorXd> proposePsBaxSampledNebStep(
    const NEBPath& path, const Eigen::VectorXd& interior_observation_sample,
    const GPNEBConfig& config, MeasuredNebStepStatus* status)
{
    const int n_interior = path.numImages() - 2;
    const Eigen::Index image_dof =
        path.numImages() > 0 ? path.image(0).positions.size() : 0;
    const Eigen::Index expected_channels =
        static_cast<Eigen::Index>(n_interior) * (image_dof + 1);
    if (n_interior <= 0 || image_dof <= 0 ||
        interior_observation_sample.size() != expected_channels ||
        !interior_observation_sample.allFinite()) {
        if (status) *status = MeasuredNebStepStatus::InvalidPosteriorSample;
        return {};
    }

    NEBPath sampled_path = path;
    for (int image = 1; image < sampled_path.numImages() - 1; ++image) {
        const Eigen::Index interior = image - 1;
        auto& sampled_image = sampled_path.image(image);
        sampled_image.energy = interior_observation_sample(interior);
        sampled_image.gradient.resize(image_dof);
        for (Eigen::Index dimension = 0; dimension < image_dof; ++dimension) {
            sampled_image.gradient(dimension) = interior_observation_sample(
                n_interior + dimension * n_interior + interior);
        }
        sampled_image.evaluated = true;
    }
    return proposeMeasuredNebStep(sampled_path, config, -1, status);
}

PsBaxActionProposal proposePsBaxActionAcquisition(
    const NEBPath& path, gpr::GaussianProcessRegression& gp,
    const gpr::Observation& training_obs, const GPNEBConfig& config,
    std::uint64_t posterior_seed, const PsBaxTrustProjector& project_to_trust,
    const PsBaxTrustCertificate& is_trust_certified)
{
    PsBaxActionProposal result;
    const int n_images = path.numImages();
    if (n_images <= 2) {
        result.status = MeasuredNebStepStatus::InvalidPath;
        return result;
    }

    const int n_interior = n_images - 2;
    const Eigen::Index image_dof = path.image(0).positions.size();
    if (image_dof <= 0) {
        result.status = MeasuredNebStepStatus::InvalidImageState;
        return result;
    }

    EigenMatrix chain_positions(n_interior, image_dof);
    Eigen::VectorXd posterior_mean(n_interior * (image_dof + 1));
    for (int image = 1; image < n_images - 1; ++image) {
        const Eigen::Index interior = image - 1;
        const auto& state = path.image(image);
        if (state.gradient.size() != image_dof ||
            !std::isfinite(state.energy) || !state.positions.allFinite() ||
            !state.gradient.allFinite()) {
            result.status = MeasuredNebStepStatus::InvalidImageState;
            return result;
        }
        chain_positions.row(interior) = state.positions.transpose();
        posterior_mean(interior) = state.energy;
        for (Eigen::Index dimension = 0; dimension < image_dof; ++dimension) {
            posterior_mean(n_interior + dimension * n_interior + interior) =
                state.gradient(dimension);
        }
    }

    EigenMatrix posterior_covariance;
    gp.calculateObservationPosteriorCovariance(chain_positions,
                                               posterior_covariance);
    const Eigen::VectorXd posterior_sample =
        oie::drawPosteriorObservationSample(
            posterior_mean, posterior_covariance, posterior_seed);
    std::vector<Eigen::VectorXd> action_positions = proposePsBaxSampledNebStep(
        path, posterior_sample, config, &result.status);
    if (action_positions.size() != static_cast<std::size_t>(n_images)) {
        return result;
    }

    Eigen::VectorXd flattened_action(n_interior * image_dof);
    for (int image = 1; image < n_images - 1; ++image) {
        const Eigen::VectorXd& positions =
            action_positions[static_cast<std::size_t>(image)];
        if (positions.size() != image_dof || !positions.allFinite()) {
            result.status = MeasuredNebStepStatus::InvalidImageState;
            return result;
        }
        flattened_action.segment(
            static_cast<Eigen::Index>(image - 1) * image_dof, image_dof) =
            positions;
    }

    if (project_to_trust) {
        result.trust_projected = project_to_trust(flattened_action);
    }
    result.trust_certified =
        is_trust_certified && is_trust_certified(flattened_action);
    if (!result.trust_certified) return result;

    EigenMatrix action_query(n_interior, image_dof);
    for (int image = 1; image < n_images - 1; ++image) {
        const Eigen::Index offset =
            static_cast<Eigen::Index>(image - 1) * image_dof;
        action_positions[static_cast<std::size_t>(image)] =
            flattened_action.segment(offset, image_dof);
        action_query.row(image - 1) =
            flattened_action.segment(offset, image_dof).transpose();
    }

    EigenMatrix action_covariance;
    gp.calculateObservationPosteriorCovariance(action_query, action_covariance);
    const Eigen::Index action_channels = n_interior * (image_dof + 1);
    if (action_covariance.rows() != action_channels ||
        action_covariance.cols() != action_channels ||
        !action_covariance.allFinite()) {
        return result;
    }

    const double force_noise_floor =
        static_cast<double>(image_dof) * std::max(0.0, gp.getSigma2());
    double best_force_variance = force_noise_floor;
    for (int image = 1; image < n_images - 1; ++image) {
        const Eigen::Index interior = image - 1;
        double force_variance = 0.0;
        for (Eigen::Index dimension = 0; dimension < image_dof; ++dimension) {
            const Eigen::Index channel =
                n_interior + dimension * n_interior + interior;
            force_variance +=
                std::max(0.0, action_covariance(channel, channel));
        }
        const Eigen::VectorXd& positions =
            action_positions[static_cast<std::size_t>(image)];
        if (gpr::numerics::clearlyGreater(force_variance,
                                           best_force_variance) &&
            !hasPosition(training_obs, positions)) {
            best_force_variance = force_variance;
            result.target.image_index = image;
            result.target.positions = positions;
            result.force_variance = force_variance;
        }
    }
    return result;
}

std::vector<Eigen::VectorXd> proposeMeasuredNebStep(
    const NEBPath& path, const GPNEBConfig& config, int selected_image,
    MeasuredNebStepStatus* status)
{
    const auto fail = [status](MeasuredNebStepStatus reason) {
        if (status) *status = reason;
        return std::vector<Eigen::VectorXd>{};
    };
    if (path.numImages() <= 2) {
        return fail(MeasuredNebStepStatus::InvalidPath);
    }
    const bool targeted =
        selected_image > 0 && selected_image < path.numImages() - 1;
    if (selected_image >= 0 && !targeted) {
        return fail(MeasuredNebStepStatus::InvalidSelection);
    }
    for (int i = 0; i < path.numImages(); ++i) {
        const auto& image = path.image(i);
        if (!std::isfinite(image.energy) || !image.positions.allFinite()) {
            return fail(MeasuredNebStepStatus::InvalidImageState);
        }
        if (i > 0 && i < path.numImages() - 1 &&
            (image.gradient.size() != image.positions.size() ||
             !image.gradient.allFinite())) {
            return fail(MeasuredNebStepStatus::InvalidImageState);
        }
        if (i > 0 && i < path.numImages() - 1 && !targeted &&
            !image.evaluated) {
            return fail(MeasuredNebStepStatus::MissingMeasurement);
        }
    }
    if (targeted) {
        for (int i = selected_image - 1; i <= selected_image + 1; ++i) {
            if (i > 0 && i < path.numImages() - 1 && !path.image(i).evaluated) {
                return fail(MeasuredNebStepStatus::MissingMeasurement);
            }
        }
    }

    NEBPath candidate = path;
    candidate.computeNEBForces();
    bool has_finite_force = false;
    for (int i = 1; i < candidate.numImages() - 1; ++i) {
        const Eigen::VectorXd& force = candidate.nebForce(i);
        if (!force.allFinite()) {
            return fail(MeasuredNebStepStatus::NonFiniteForce);
        }
        if (!targeted || i == selected_image) {
            has_finite_force = has_finite_force || force.squaredNorm() > 0.0;
        }
    }
    if (!has_finite_force) return fail(MeasuredNebStepStatus::Stationary);

    GlobalLBFGSOptions options;
    options.memory = config.lbfgs_memory;
    options.inverse_curvature = config.lbfgs_inverse_curvature;
    options.finite_difference = 0.0;
    options.auto_scale = false;
    options.angle_reset = config.lbfgs_angle_reset;
    options.distance_reset = config.lbfgs_distance_reset;

    NEBBandObjectiveGeodesicOptions geodesic;
    geodesic.enabled = config.sidpp_geodesic && config.geodesic_retraction;
    geodesic.n_atoms = config.n_atoms;
    geodesic.moving_atoms = config.moving_atoms;
    geodesic.internal_coordinates =
        makeGeodesicInternalCoordinatesForPath(candidate, config);
    if (geodesic.internal_coordinates) {
        geodesic.internal_trust_per_primitive = internalTrustFromPathSpacing(
            candidate, *geodesic.internal_coordinates);
    }
    geodesic.min_distance_ratio_limit = config.trust_ratio_at_limit;
    geodesic.atomic_numbers = config.atomic_numbers;
    geodesic.frozen_positions = config.frozen_positions;
    geodesic.frozen_atomic_numbers = config.frozen_atomic_numbers;
    geodesic.cell = config.cell;

    std::vector<char> active_images;
    if (targeted) {
        active_images.assign(static_cast<std::size_t>(candidate.numImages()),
                             0);
        active_images[static_cast<std::size_t>(selected_image)] = 1;
    }
    NEBBandObjective objective(
        candidate,
        [&candidate]() {
            candidate.computeNEBForces();
            return true;
        },
        std::move(geodesic), /*fixed_image_index=*/-1,
        std::move(active_images));
    GlobalLBFGSOptimizer optimizer(options);
    if (!optimizer.step(objective, config.lbfgs_max_move)) {
        return fail(MeasuredNebStepStatus::OptimizerRejected);
    }

    std::vector<Eigen::VectorXd> proposed(candidate.numImages());
    bool has_resolved_displacement = false;
    for (int i = 0; i < candidate.numImages(); ++i) {
        proposed[i] = candidate.image(i).positions;
        if (i > 0 && i < candidate.numImages() - 1 &&
            (!targeted || i == selected_image)) {
            has_resolved_displacement =
                has_resolved_displacement ||
                !positionsCoincide(path.image(i).positions, proposed[i]);
        }
    }
    if (!has_resolved_displacement) {
        if (config.sidpp_geodesic) {
            // Path spacing is a geometric preconditioner, not a physical
            // constraint. A collapsed chart cannot supply a new training
            // point. The measured Cartesian action retains displacement
            // and contact limits and requires the caller's trust and oracle
            // validation before the band can accept it.
            GPNEBConfig cartesian_config = config;
            cartesian_config.sidpp_geodesic = false;
            return proposeMeasuredNebStep(path, cartesian_config,
                                          selected_image, status);
        }
        return fail(MeasuredNebStepStatus::OptimizerRejected);
    }
    if (status) *status = MeasuredNebStepStatus::Proposed;
    return proposed;
}

std::vector<Eigen::VectorXd> proposeCertifiedMeasuredNebStep(
    const NEBPath& path, const gpr::Observation& observations,
    const GPNEBConfig& config, int selected_image,
    MeasuredNebStepStatus* status)
{
    if (selected_image <= 0 || selected_image >= path.numImages() - 1) {
        if (status) *status = MeasuredNebStepStatus::InvalidSelection;
        return {};
    }
    NEBPath measured_path = path;
    for (int image = selected_image - 1; image <= selected_image + 1; ++image) {
        if (image > 0 && image < measured_path.numImages() - 1 &&
            !restoreObservedImageIfPresent(observations,
                                           measured_path.image(image))) {
            if (status) *status = MeasuredNebStepStatus::MissingMeasurement;
            return {};
        }
    }
    measured_path.computeNEBForces();
    return proposeMeasuredNebStep(measured_path, config, selected_image,
                                  status);
}

std::vector<Eigen::VectorXd> proposeCertifiedMeasuredNebStep(
    const NEBPath& path, const ActiveLearningSession& session,
    const GPNEBConfig& config, int selected_image,
    MeasuredNebStepStatus* status)
{
    if (selected_image <= 0 || selected_image >= path.numImages() - 1) {
        if (status) *status = MeasuredNebStepStatus::InvalidSelection;
        return {};
    }
    NEBPath measured_path = path;
    for (int image = selected_image - 1; image <= selected_image + 1; ++image) {
        if (image <= 0 || image >= measured_path.numImages() - 1) continue;
        const auto observation = session.currentChainObservation(
            image, measured_path.image(image).positions);
        if (!observation) {
            if (status) *status = MeasuredNebStepStatus::MissingMeasurement;
            return {};
        }
        measured_path.image(image).energy = observation->energy;
        measured_path.image(image).gradient = observation->gradient;
        measured_path.image(image).evaluated = true;
    }
    measured_path.computeNEBForces();
    return proposeMeasuredNebStep(measured_path, config, selected_image,
                                  status);
}

std::vector<Eigen::VectorXd> oieRecoveryGrowthCandidates(
    const Eigen::VectorXd& source, const Eigen::VectorXd& measured_proposal,
    const gpr::Observation& local_observations)
{
    if (source.size() == 0 || measured_proposal.size() != source.size() ||
        !source.allFinite() || !measured_proposal.allFinite() ||
        positionsCoincide(source, measured_proposal) ||
        (local_observations.R.rows() > 0 &&
         local_observations.R.cols() != source.size())) {
        return {};
    }

    std::vector<Eigen::VectorXd> candidates;
    const auto append_distinct = [&](const Eigen::VectorXd& candidate) {
        if (candidate.size() != source.size() || !candidate.allFinite() ||
            positionsCoincide(candidate, source)) {
            return;
        }
        const bool duplicate =
            std::any_of(candidates.begin(), candidates.end(),
                        [&](const Eigen::VectorXd& existing) {
                            return positionsCoincide(existing, candidate);
                        });
        if (!duplicate) candidates.push_back(candidate);
    };

    const Eigen::VectorXd measured_step = measured_proposal - source;
    const double step_norm = measured_step.norm();
    if (!(step_norm > 0.0) || !std::isfinite(step_norm)) return {};

    append_distinct(measured_proposal);
    append_distinct(source - measured_step);
    for (Eigen::Index row = 0; row < local_observations.R.rows(); ++row) {
        const Eigen::VectorXd observed =
            local_observations.R.row(row).transpose();
        if (!observed.allFinite() || positionsCoincide(observed, source)) {
            continue;
        }
        const Eigen::VectorXd trajectory = observed - source;
        const double trajectory_norm = trajectory.norm();
        if (!(trajectory_norm > 0.0) || !std::isfinite(trajectory_norm)) {
            continue;
        }
        const Eigen::VectorXd direction = trajectory / trajectory_norm;
        append_distinct(observed + step_norm * direction);
        append_distinct(source - step_norm * direction);
    }
    return candidates;
}

int selectOieRecoveryGrowthCandidate(const std::vector<char>& admissible,
                                     const std::vector<double>& variances,
                                     const std::vector<double>& trust_distances,
                                     int measured_step_index,
                                     int secant_backtrack_index)
{
    if (admissible.size() != variances.size() ||
        admissible.size() != trust_distances.size()) {
        return -1;
    }
    const auto selectable = [&](int index) {
        return index >= 0 && index < static_cast<int>(admissible.size()) &&
               admissible[static_cast<std::size_t>(index)] != 0;
    };
    if (selectable(secant_backtrack_index)) return secant_backtrack_index;
    if (selectable(measured_step_index)) return measured_step_index;

    int selected = -1;
    double best_variance = -std::numeric_limits<double>::infinity();
    double best_trust_distance = -std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < admissible.size(); ++index) {
        if (!admissible[index] || !std::isfinite(variances[index]) ||
            !std::isfinite(trust_distances[index])) {
            continue;
        }
        if (selected < 0 || variances[index] > best_variance ||
            (variances[index] == best_variance &&
             trust_distances[index] > best_trust_distance)) {
            selected = static_cast<int>(index);
            best_variance = variances[index];
            best_trust_distance = trust_distances[index];
        }
    }
    return selected;
}

std::vector<Eigen::VectorXd> isolateBandProposalImage(
    const NEBPath& source,
    const std::vector<Eigen::VectorXd>& proposed_positions, int selected_image)
{
    if (selected_image <= 0 || selected_image >= source.numImages() - 1 ||
        proposed_positions.size() !=
            static_cast<std::size_t>(source.numImages()) ||
        proposed_positions[static_cast<std::size_t>(selected_image)].size() !=
            source.image(selected_image).positions.size()) {
        return {};
    }
    std::vector<Eigen::VectorXd> candidate(source.numImages());
    for (int i = 0; i < source.numImages(); ++i) {
        candidate[static_cast<std::size_t>(i)] = source.image(i).positions;
    }
    candidate[static_cast<std::size_t>(selected_image)] =
        proposed_positions[static_cast<std::size_t>(selected_image)];
    return candidate;
}

namespace {

std::vector<double> measuredBandForceNorms(const NEBPath& source)
{
    if (source.numImages() <= 2) return {};
    for (int i = 0; i < source.numImages(); ++i) {
        const auto& image = source.image(i);
        if (!std::isfinite(image.energy) || !image.positions.allFinite()) {
            return {};
        }
        if (i > 0 && i < source.numImages() - 1 &&
            (!image.evaluated ||
             image.gradient.size() != image.positions.size() ||
             !image.gradient.allFinite())) {
            return {};
        }
    }

    NEBPath measured = source;
    measured.computeNEBForces();
    std::vector<double> force_norms;
    force_norms.reserve(static_cast<std::size_t>(measured.numImages() - 2));
    for (int i = 1; i < measured.numImages() - 1; ++i) {
        const double force = measured.nebForceMagnitude(i);
        if (!std::isfinite(force)) return {};
        force_norms.push_back(force);
    }
    return force_norms;
}

}  // namespace

std::vector<double> measuredBandForceProfile(const NEBPath& source,
                                             int climbing_image)
{
    if (climbing_image >= 0) {
        if (climbing_image == 0 || climbing_image >= source.numImages() - 1) {
            return {};
        }
        const auto& image = source.image(climbing_image);
        if (!image.is_climbing || !image.evaluated ||
            !std::isfinite(image.energy) || image.positions.size() == 0 ||
            !image.positions.allFinite() ||
            image.gradient.size() != image.positions.size() ||
            !image.gradient.allFinite()) {
            return {};
        }
        const double force = source.saddleForce(climbing_image);
        if (!std::isfinite(force)) return {};
        return {force};
    }
    std::vector<double> profile = measuredBandForceNorms(source);
    std::sort(profile.begin(), profile.end(), std::greater<double>());
    return profile;
}

MeasuredResidualStepAssessment assessMeasuredClimbingStep(
    const NEBPath& source, const NEBPath& candidate, int climbing_image)
{
    if (climbing_image <= 0 || climbing_image >= source.numImages() - 1 ||
        source.numImages() != candidate.numImages() ||
        measuredBandForceProfile(source, climbing_image).empty() ||
        measuredBandForceProfile(candidate, climbing_image).empty()) {
        return {};
    }
    for (int i = 0; i < source.numImages(); ++i) {
        if (source.image(i).positions.size() !=
                candidate.image(i).positions.size() ||
            (i != climbing_image &&
             !positionsCoincide(source.image(i).positions,
                                candidate.image(i).positions))) {
            return {};
        }
    }
    const auto& source_image = source.image(climbing_image);
    const auto& candidate_image = candidate.image(climbing_image);
    if (positionsCoincide(source_image.positions, candidate_image.positions)) {
        return {};
    }
    MeasuredResidualStepAssessment assessment;
    const double source_residual = source_image.gradient.norm();
    const double candidate_residual = candidate_image.gradient.norm();
    if (std::isfinite(source_residual) && std::isfinite(candidate_residual) &&
        candidate_residual < source_residual) {
        assessment.action = MeasuredResidualStepAction::Accept;
        return assessment;
    }

    // A climbing reflection preserves the full force norm. The physical
    // force secant measures the residual along the actual proposed motion;
    // an interior affine minimum supplies another measured trial.
    const Eigen::VectorXd difference =
        candidate_image.gradient - source_image.gradient;
    const double numerator = -source_image.gradient.dot(difference);
    const double denominator = difference.squaredNorm();
    if (std::isfinite(numerator) && std::isfinite(denominator) &&
        numerator > 0.0 && numerator < denominator) {
        const double fraction = numerator / denominator;
        if (fraction > 0.0 && fraction < 1.0) {
            assessment.action = MeasuredResidualStepAction::Backtrack;
            assessment.backtrack_fraction = fraction;
        }
    }
    return assessment;
}

MeasuredBandProposalAssessment assessMeasuredBandProposal(
    const NEBPath& source, const NEBPath& candidate)
{
    MeasuredBandProposalAssessment assessment;
    if (source.numImages() <= 2 ||
        source.numImages() != candidate.numImages()) {
        return assessment;
    }

    const std::vector<double> source_profile = measuredBandForceProfile(source);
    const std::vector<double> candidate_profile =
        measuredBandForceProfile(candidate);
    if (source_profile.empty() ||
        source_profile.size() != candidate_profile.size()) {
        return assessment;
    }

    const Eigen::Index image_dof = source.image(0).positions.size();
    const Eigen::Index interior_count = source.numImages() - 2;
    if (image_dof <= 0) return assessment;
    for (int i = 0; i < source.numImages(); ++i) {
        if (source.image(i).positions.size() != image_dof ||
            candidate.image(i).positions.size() != image_dof) {
            return assessment;
        }
    }

    NEBPath measured_source = source;
    NEBPath measured_candidate = candidate;
    measured_source.computeNEBForces();
    measured_candidate.computeNEBForces();
    Eigen::VectorXd source_positions(interior_count * image_dof);
    Eigen::VectorXd source_forces(interior_count * image_dof);
    Eigen::VectorXd candidate_positions(interior_count * image_dof);
    Eigen::VectorXd candidate_forces(interior_count * image_dof);
    for (Eigen::Index interior = 0; interior < interior_count; ++interior) {
        const int image = static_cast<int>(interior) + 1;
        const Eigen::Index offset = interior * image_dof;
        source_positions.segment(offset, image_dof) =
            measured_source.image(image).positions;
        source_forces.segment(offset, image_dof) =
            measured_source.nebForce(image);
        candidate_positions.segment(offset, image_dof) =
            measured_candidate.image(image).positions;
        candidate_forces.segment(offset, image_dof) =
            measured_candidate.nebForce(image);
    }

    assessment.fully_measured = true;
    assessment.accept =
        shouldAcceptMeasuredBandCandidate(candidate_profile, source_profile);
    assessment.inverse_curvature = oieBbForceStepLength(
        source_positions, source_forces, candidate_positions, candidate_forces);
    return assessment;
}

int selectMeasuredBandForceTarget(const NEBPath& source)
{
    const std::vector<double> force_norms = measuredBandForceNorms(source);
    if (force_norms.empty()) return -1;
    return static_cast<int>(std::distance(
               force_norms.begin(),
               std::max_element(force_norms.begin(), force_norms.end()))) +
           1;
}

bool commitMeasuredBandCandidate(NEBPath& accepted_path,
                                 const NEBPath& measured_candidate,
                                 int climbing_image)
{
    if (accepted_path.numImages() != measured_candidate.numImages() ||
        measuredBandForceProfile(measured_candidate, climbing_image).empty()) {
        return false;
    }

    if (climbing_image > 0) {
        if (!accepted_path.image(climbing_image).is_climbing) return false;
        for (int i = 0; i < accepted_path.numImages(); ++i) {
            if (i != climbing_image &&
                !positionsCoincide(accepted_path.image(i).positions,
                                   measured_candidate.image(i).positions)) {
                return false;
            }
        }
        accepted_path.image(climbing_image) =
            measured_candidate.image(climbing_image);
        accepted_path.computeNEBForces();
        return true;
    }
    accepted_path = measured_candidate;
    accepted_path.computeNEBForces();
    return true;
}

bool shouldAcceptMeasuredBandCandidate(double candidate_max_force,
                                       double anchor_max_force) noexcept
{
    return std::isfinite(candidate_max_force) &&
           candidate_max_force < anchor_max_force;
}

bool shouldAcceptMeasuredBandCandidate(
    const std::vector<double>& candidate_force_profile,
    const std::vector<double>& anchor_force_profile) noexcept
{
    if (candidate_force_profile.empty() ||
        candidate_force_profile.size() != anchor_force_profile.size()) {
        return false;
    }
    for (std::size_t i = 0; i < candidate_force_profile.size(); ++i) {
        const double candidate = candidate_force_profile[i];
        const double anchor = anchor_force_profile[i];
        if (!std::isfinite(candidate) || std::isnan(anchor)) return false;
        if (candidate < anchor) return true;
        if (candidate > anchor) return false;
    }
    return false;
}

}  // namespace detail

namespace {

// Helper: evaluate a set of images in parallel across MPI ranks to avoid
// rank replication. Returns a vector of results (E, G) for all requested
// images on all ranks.
struct EvalResult {
    double energy;
    Eigen::VectorXd gradient;
};

class ScopedOracleEvaluationContext {
public:
    ScopedOracleEvaluationContext(
        const std::function<void(const NEBOracleEvaluationContext&)>& hook,
        const NEBOracleEvaluationContext& context)
        : hook_(hook)
    {
        if (hook_) hook_(context);
    }

    ~ScopedOracleEvaluationContext()
    {
        if (hook_) hook_(NEBOracleEvaluationContext{});
    }

    ScopedOracleEvaluationContext(const ScopedOracleEvaluationContext&) =
        delete;
    ScopedOracleEvaluationContext& operator=(
        const ScopedOracleEvaluationContext&) = delete;

private:
    const std::function<void(const NEBOracleEvaluationContext&)>& hook_;
};

/// One oracle step: every point in @p points evaluated once, the
/// points shared out over the ranks by pot::OracleBatchLayout (point i
/// to rank i % nprocs, or contiguous chunks of @p batch_chunk points),
/// each rank's points in one call through @p batch_oracle when it is
/// given and no per-point @p context_hook is installed, point by point
/// through @p oracle otherwise. A refusal on one rank reaches every rank
/// before the values are exchanged, so no rank waits in a collective for
/// a rank that left through an exception, and every rank returns the
/// owners' energies and gradients bit for bit at every rank count.
/// When @p accepted is null, any refusal throws on every rank and the
/// value collective does not run. When @p accepted is set, a refused
/// point stays unaccepted and the points that returned are kept.
std::vector<EvalResult> parallelEvaluate(
    const std::vector<Eigen::VectorXd>& points, const NEBOracle& oracle,
    const std::vector<NEBOracleEvaluationContext>* contexts = nullptr,
    const std::function<void(const NEBOracleEvaluationContext&)>& context_hook =
        {},
    const std::function<bool()>& session_restart_requested = {},
    const NEBBatchOracle* batch_oracle = nullptr, Eigen::Index batch_chunk = 0,
    std::vector<char>* accepted = nullptr, std::string* refusal_out = nullptr)
{
    const auto n_pts = static_cast<Eigen::Index>(points.size());
    std::vector<EvalResult> results(static_cast<std::size_t>(n_pts));
    if (n_pts == 0) return results;
    const auto D = static_cast<Eigen::Index>(points[0].size());

    const pot::OracleBatchLayout layout =
        pot::OracleBatchLayout::world(batch_chunk);
    const bool batched = batch_oracle && *batch_oracle && !context_hook;

    std::vector<double> energies(static_cast<std::size_t>(n_pts), 0.0);
    Eigen::MatrixXd gradients = Eigen::MatrixXd::Zero(n_pts, D);
    const auto store = [&](Eigen::Index i, double energy,
                           const Eigen::VectorXd& gradient) {
        if (gradient.size() != D) {
            throw std::runtime_error(
                "oracle gradient dimension differs from its position");
        }
        // A non-finite value is a failed measurement like a raised error:
        // it becomes the batch's refusal, and the caller rejects the trial.
        if (!std::isfinite(energy) || !gradient.allFinite()) {
            throw std::runtime_error(
                "oracle returned a non-finite energy or force");
        }
        energies[static_cast<std::size_t>(i)] = energy;
        gradients.row(i) = gradient.transpose();
    };
    const auto context_of = [&](Eigen::Index i) {
        return contexts && i < static_cast<Eigen::Index>(contexts->size())
                   ? (*contexts)[static_cast<std::size_t>(i)]
                   : NEBOracleEvaluationContext{};
    };

    // 1. Each rank records its own refusal. All ranks agree on failure
    // before sharing values, so a throwing owner cannot strand its peers.
    // A caller that passes `accepted` keeps every geometry this rank
    // evaluated. One refused point does not drop the rest of its group,
    // and the mask says which rows are real after the union.
    pot::OracleBatchStatus status = pot::OracleBatchStatus::Ok;
    std::string refusal;
    std::vector<char> accepted_local(static_cast<std::size_t>(n_pts), 0);
    const auto note_failure = [&](const std::string& message) {
        status = pot::OracleBatchStatus::Failed;
        if (refusal.empty()) refusal = message;
    };
    const auto accept_point = [&](Eigen::Index i) {
        accepted_local[static_cast<std::size_t>(i)] = 1;
    };
    for (const auto& group: pot::ownedOracleGroups(n_pts, layout)) {
        if (status == pot::OracleBatchStatus::Restart) break;
        if (accepted == nullptr && status != pot::OracleBatchStatus::Ok) break;
        try {
            if (batched) {
                std::vector<Eigen::VectorXd> owned;
                owned.reserve(group.size());
                for (const Eigen::Index i: group)
                    owned.push_back(points[i]);
                const auto rows = (*batch_oracle)(owned);
                if (rows.size() != group.size()) {
                    throw std::runtime_error(
                        "batch oracle returned a different number of rows "
                        "than points");
                }
                for (std::size_t k = 0; k < group.size(); ++k) {
                    store(group[k], rows[k].first, rows[k].second);
                    accept_point(group[k]);
                }
            } else if (accepted == nullptr) {
                for (const Eigen::Index i: group) {
                    const ScopedOracleEvaluationContext context_scope(
                        context_hook, context_of(i));
                    const auto [e, g] = oracle(points[i]);
                    store(i, e, g);
                    accept_point(i);
                }
            } else {
                for (const Eigen::Index i: group) {
                    try {
                        const ScopedOracleEvaluationContext context_scope(
                            context_hook, context_of(i));
                        const auto [e, g] = oracle(points[i]);
                        store(i, e, g);
                        accept_point(i);
                    } catch (const OracleSessionRestartRequested&) {
                        status = pot::OracleBatchStatus::Restart;
                        break;
                    } catch (const std::exception& error) {
                        note_failure(error.what());
                    } catch (...) {
                        note_failure("oracle raised a non-standard exception");
                    }
                }
            }
        } catch (const OracleSessionRestartRequested&) {
            status = pot::OracleBatchStatus::Restart;
        } catch (const std::exception& error) {
            note_failure(error.what());
        } catch (...) {
            note_failure("oracle raised a non-standard exception");
        }
    }

    const auto outcome = pot::agreeOracleBatchStatus(status, refusal, layout);
    if (outcome.status == pot::OracleBatchStatus::Restart)
        throw OracleSessionRestartRequested{};
    if (accepted == nullptr && outcome.status != pot::OracleBatchStatus::Ok) {
        throw std::runtime_error(
            outcome.message.empty()
                ? "oracle refused a geometry on another rank"
                : outcome.message);
    }

    // 2. Union of the owners' values; a rank that evaluated nothing holds
    // positive zeros, so the bitwise union preserves each owner's values.
    // The partial path shares the mask in the same step. A refused point
    // stays zero and unaccepted on every rank. Callers that throw on any
    // failure never reach here with a failed batch, and they do not pay
    // for the mask collective.
    if (accepted != nullptr)
        pot::allreduceOwnedOracleMask(accepted_local, layout);
    pot::allreduceOwnedOracleValues(energies, gradients, layout,
                                    &gpr::PhaseTimers::communication_seconds);
    if (accepted != nullptr) {
        *accepted = std::move(accepted_local);
        if (refusal_out != nullptr) *refusal_out = outcome.message;
    }
    for (Eigen::Index i = 0; i < n_pts; ++i) {
        results[static_cast<std::size_t>(i)].energy =
            energies[static_cast<std::size_t>(i)];
        results[static_cast<std::size_t>(i)].gradient =
            gradients.row(i).transpose();
    }
    detail::throwIfOracleSessionRestartRequested(session_restart_requested);
    return results;
}

// Append one (positions, energy, gradient) triple to a growing
// Observation. Each row of obs.R holds positions for one image; obs.E
// is shaped (n_obs, 1) and obs.G is shaped (n_obs, D). Layout matches
// AtomicDimer's all_obs accumulation pattern (gpr::field::appendRows).
void appendObservation(gpr::Observation& obs, const Eigen::VectorXd& positions,
                       double energy, const Eigen::VectorXd& gradient)
{
    const Eigen::Index D = positions.size();
    const Eigen::Index n0 = obs.R.rows();
    if (n0 == 0) {
        obs.R.resize(1, D);
        obs.E.resize(1, 1);
        obs.G.resize(1, D);
    } else {
        // Append one row in place. Mirror of gpr::field::appendRows
        // semantics for the (R, E, G) triple; row-major storage keeps
        // the existing rows contiguous after the resize.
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

/**
 * parallelEvaluate for trial geometries, through its accepted-mask mode: a
 * refused point (a raised oracle error or a non-finite value) stays
 * unmeasured and the others are kept. measured[i] is 1 for each point the
 * oracle measured; a refused point's result holds NaN, and failure receives
 * the agreed refusal. A session restart still propagates. Collective, as
 * parallelEvaluate.
 */
std::vector<EvalResult> evaluateTrialPoints(
    const std::vector<Eigen::VectorXd>& points, const NEBOracle& oracle,
    const std::vector<NEBOracleEvaluationContext>* contexts,
    const std::function<void(const NEBOracleEvaluationContext&)>& context_hook,
    const std::function<bool()>& session_restart_requested,
    const NEBBatchOracle* batch_oracle, Eigen::Index batch_chunk,
    std::vector<char>& measured, std::string& failure)
{
    measured.assign(points.size(), 0);
    auto results = parallelEvaluate(points, oracle, contexts, context_hook,
                                    session_restart_requested, batch_oracle,
                                    batch_chunk, &measured, &failure);
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (measured[i]) continue;
        results[i].energy = std::numeric_limits<double>::quiet_NaN();
        results[i].gradient = Eigen::VectorXd::Constant(
            points[i].size(), std::numeric_limits<double>::quiet_NaN());
    }
    if (failure.empty() &&
        std::find(measured.begin(), measured.end(), 0) != measured.end())
        failure = "oracle refused a geometry";
    return results;
}

/// Consecutive failed oracle measurements at trial geometries; past
/// kMaxConsecutiveOracleFailures the search stops with an error.
class OracleFailureBudget {
public:
    void measured() noexcept
    {
        consecutive_ = 0;
    }
    void failed(const char* where, const std::string& what)
    {
        ++consecutive_;
        if (consecutive_ > kMaxConsecutiveOracleFailures)
            throw std::runtime_error(
                std::string("the oracle failed at ") +
                std::to_string(consecutive_) + " consecutive " + where +
                " evaluations, past the bound of " +
                std::to_string(kMaxConsecutiveOracleFailures) +
                "; last: " + what);
    }

private:
    int consecutive_ = 0;
};

}  // namespace

std::pair<double, Eigen::VectorXd> detail::evaluateOieOraclePosition(
    const Eigen::VectorXd& positions, const NEBOracle& oracle)
{
    const auto measured =
        parallelEvaluate({detail::broadcastRootVector(positions)}, oracle);
    return {measured.front().energy, measured.front().gradient};
}

// Wire layered-chain knobs from a GPNEBConfig onto a constructed
// GaussianProcessRegression: hyperparameter mode/objective, uncertainty
// mode, HS-SVD, ZBL/nugget/kappa, ScaLAPACK, theta-shift skip, PSIS /
// INLA-Delta, and RFF. gprn uses the same GP layering as gprd.
// The kernel's pair cutoff. A requested cutoff is kept. Without one, a
// periodic band cuts at the radius inside which each pair has a single
// nearest image: past it the minimum-image displacement turns
// discontinuously, and so do the inverse-distance features and every force
// the gradient-enhanced GP predicts from them. Molecules keep unbounded
// features.
static double bandPairCutoff(const GPNEBConfig& config)
{
    return config.pair_cutoff > 0.0
               ? config.pair_cutoff
               : gpr::geometry::uniqueImageRadius(config.cell);
}

void applyConfigToGP(const GPNEBConfig& config,
                     gpr::GaussianProcessRegression& gp)
{
    const double pair_cutoff = bandPairCutoff(config);
    const gpr::PairCutoff validate_cutoff(pair_cutoff,
                                          config.pair_cutoff_width);
    if (gp.getAtomsConfig().pair_cutoff != pair_cutoff ||
        gp.getAtomsConfig().pair_cutoff_width != config.pair_cutoff_width) {
        auto atoms = gp.getAtomsConfig();
        atoms.pair_cutoff = pair_cutoff;
        atoms.pair_cutoff_width = config.pair_cutoff_width;
        gp.updateConfiguration(atoms);
    }
    // Covering energy/gradient layouts reuse pair derivatives in curvature
    // assembly, including an open boundary. The cutoff selected above is
    // left as it is. A configuration-pair tile has one owner across MPI
    // ranks; a layout that does not cover falls back to the channel blocks.
    gp.setPairLocalDirectionalTiles(true);
    const bool objective_requires_hssvd = config.hyperparameter_objective ==
                                          gpr::HyperparameterObjectiveMode::LOO;
#ifdef USE_RGMIN
    if (config.rgmin_method_set) gp.setRgminMethod(config.rgmin_method);
#endif
    gp.setHyperparameterOptimizationMode(config.hyperparameter_mode);
    gp.setHyperparameterObjectiveMode(config.hyperparameter_objective);
    gp.setUncertaintyMode(config.uncertainty_mode);
    gp.setVarianceConvention(config.variance_convention);
    gp.setHutchinsonProbes(config.hutch_num_probes);
    gp.setHssvdBackend(config.use_hssvd_solver || objective_requires_hssvd);
    gp.setHssvdObjectiveContractions(config.use_hssvd_objective_contractions ||
                                     objective_requires_hssvd);
    gp.setHssvdDualChopTolerance(config.hssvd_dual_chop_tol);
    gp.setHssvdDualRandomizedSketch(config.hssvd_dual_randomized_sketch);
    gp.setHssvdDualLapackRrr(config.hssvd_dual_lapack_rrr);
    gp.setHssvdLocalActiveSetSize(config.hssvd_local_active_set_size);
    gp.setHssvdLocalPosteriorActiveSetSize(
        config.hssvd_local_posterior_active_set_size);
    gp.setDisableOutputNormalization(config.disable_output_normalization);
    gp.setOutputScaleFloor(config.output_scale_floor);
    gp.setUseZBLPriorMean(config.use_zbl_prior_mean);
    gp.setUseFFPriorMean(config.use_ff_prior_mean);
    gp.setUseLsPrior(config.use_ls_prior);
    gp.setUseLogNormalMagnPrior(config.use_lognormal_magn_prior);
    if (!config.gp_population_prior.empty()) {
        std::ifstream table(config.gp_population_prior);
        gpr::priors::PopulationPrior population;
        if (!table || !population.read(table))
            throw std::runtime_error("population prior table unreadable: " +
                                     config.gp_population_prior);
        gp.setPopulationPrior(std::move(population));
    }
    gp.setLengthScaleSeedChemicalFloor(config.ls_seed_chemical_floor);
    gp.setPrincipledNugget(config.principled_nugget);
    gp.setSubsetFailureEscalation(config.subset_failure_escalation);
    gp.setRgminInitialLogMove(config.rgmin_initial_log_move);
    gp.setRgminInitialLogMoveWholeSession(
        config.rgmin_initial_log_move_whole_session);
#ifdef USE_RGMIN
    gp.setRgminWarmStart(config.rgmin_warm_start);
#endif
    gp.setSkipUnchangedSubsetFit(config.skip_unchanged_subset_fit);
    gp.setKappaMax(config.kappa_max);
    if (gpr::linalg::distributedFactorization() != config.linalg_mode)
        gpr::linalg::configureDistributedFactorization(config.linalg_mode);
    if (config.scalapack_block_size > 0)
        gp.setScalapackBlockSize(config.scalapack_block_size);
    if (config.scalapack_nprow > 0)
        gp.setScalapackNprow(config.scalapack_nprow);
    if (config.theta_shift_skip_tol > 0.0)
        gp.setObjectiveStationaritySkipThreshold(config.theta_shift_skip_tol);
    gp.setObjectiveStationaritySkipAuto(config.theta_shift_skip_auto);
    gp.setOptimizationSubsetHistory(config.gp_fps_history);
    gp.setVarianceSubsetConfigurations(config.gp_variance_subset);
    gp.setAnnealStage(
        config.gp_anneal_stage,
        static_cast<std::size_t>(std::max(0, config.gp_anneal_budget)),
        static_cast<std::size_t>(std::max(1, config.gp_anneal_replicas)),
        static_cast<std::size_t>(std::max(0, config.gp_anneal_every)),
        static_cast<std::uint64_t>(config.seed));
    if (config.uncertainty_mode == gpr::UncertaintyMode::LAPLACE_SLICE) {
        gp.setUsePsisLaplace(config.use_psis_laplace);
        gp.setUsePsisDeterministicGrid(config.use_psis_deterministic);
        gp.setUseDeltaMethod(config.use_delta_method);
    }
    // RFF request is uncertainty-mode-agnostic: the cutoff-gated
    // RFF-replace path (updateModelWithFullData) serves mean AND variance
    // from the RFF posterior for every mode (MAP included), so enable it
    // unconditionally. Above the design cutoff it replaces the exact
    // dual-kernel eigensolve; below it, it leaves the exact path active.
    if (config.rff_features == -1)
        gp.enableRFFFeatureSelection(config.rff_force_tol_fraction);
    else
        gp.setRFFFeaturesRequested(config.rff_features);

    // Classic profiles select the joint prior, objective and normalization.
    // The configured solver optimizes that objective independently.
    gp.setModelProfile(config.model_profile);
    gp.setActivePosteriorRefits(config.active_posterior_refits);
    gp.setEnvironmentResiduals(config.environment_residuals);
    gp.setAtomicEnvironmentModel(config.atomic_environments);
    gp.setAdditivePairResiduals(config.additive_pair_residuals);
    gp.setPriorMeanStatistic(config.prior_mean_statistic);
    // The classic profiles reset the objective to NLML. An objective named
    // on the command line is a decision, not a default: re-apply it after
    // the profile so `--hyperparameter-objective loo` fits LOO under
    // gprd_zbl instead of silently fitting NLML (every downstream switch
    // below keys on the effective mode, so it must be settled here).
    if (config.hyperparameter_objective_explicit &&
        gp.getHyperparameterObjectiveMode() !=
            config.hyperparameter_objective) {
        gp.setHyperparameterObjectiveMode(config.hyperparameter_objective);
    }
    {
        const auto effective = gp.getHyperparameterObjectiveMode();
        const char* name =
            effective == gpr::HyperparameterObjectiveMode::LOO ? "loo"
            : effective == gpr::HyperparameterObjectiveMode::LOCAL_LOO
                ? "local_loo"
                : "nlml";
        neb_log() << "GP objective: " << name
                  << (config.hyperparameter_objective_explicit
                          ? " (command line)"
                          : " (model profile default)")
                  << "\n";
    }
    if (gp.getHyperparameterOptimizationMode() != config.hyperparameter_mode) {
        gp.setHyperparameterOptimizationMode(config.hyperparameter_mode);
    }

    // Noise fitting follows the effective objective, including an explicit
    // command-line choice. The trailing-noise gradient lives in the NLML
    // paths; the LOO direction loop has no branch for it.
    gp.getLikGaussian().setOptimizeSigma2(
        config.learn_likelihood_noise &&
        gp.getHyperparameterObjectiveMode() ==
            gpr::HyperparameterObjectiveMode::NLML);
    gp.setRobustNu(config.robust_nu);
    gp.setFitStepStop(config.fit_step_stop);

    // LOO requires the dual basis. Other objectives honor the requested
    // HS-SVD setting independently of the model profile.
    const bool effective_objective_requires_hssvd =
        gp.getHyperparameterObjectiveMode() ==
        gpr::HyperparameterObjectiveMode::LOO;
    gp.setHssvdBackend(config.use_hssvd_solver ||
                       effective_objective_requires_hssvd);
    gp.setHssvdObjectiveContractions(config.use_hssvd_objective_contractions ||
                                     effective_objective_requires_hssvd);
    gp.setChemFactorizedHyperparameters(config.use_chem_factorized_hyper);
}

namespace {

bool isGpOieMode(NEBMode mode)
{
    return mode == NEBMode::GP_AIE || mode == NEBMode::GP_OIE;
}

double gpOieTrustThreshold(const GPNEBConfig& config, int n_training,
                           int n_atoms)
{
    if (config.trust_metric == DistanceMetricType::MAX_1D_LOG) {
        return std::abs(std::log(config.trust_ratio_at_limit));
    }
    if (!config.use_adaptive_trust) return config.trust_radius;

    const double half_life =
        std::max(1.0, static_cast<double>(config.trust_half_life));
    const double n = std::max(0, n_training);
    const double adaptive =
        config.trust_t_min +
        config.trust_delta_explore *
            (1.0 - std::exp(-std::log(2.0) * n / half_life));
    const double physical_limit =
        std::max(config.trust_adaptive_floor,
                 config.trust_adaptive_A /
                     std::sqrt(std::max(1.0, static_cast<double>(n_atoms))));
    return std::min(adaptive, physical_limit);
}

bool reparametrizeGeodesicBandForConfig(NEBPath& path,
                                        const GPNEBConfig& config,
                                        int anchor_idx = -1)
{
    const bool keep_anchor =
        anchor_idx > 0 && anchor_idx < path.numImages() - 1;
    if (!(config.sidpp_geodesic && config.n_atoms > 1 &&
          path.image(0).positions.size() ==
              static_cast<Eigen::Index>(3 * config.n_atoms))) {
        return false;
    }
    try {
        if (keep_anchor) {
            (void)path
                .reparametrizeByInverseDistanceGeodesicArcLengthKeepingImage(
                    config.n_atoms, config.moving_atoms, anchor_idx);
        } else {
            (void)path.reparametrizeByInverseDistanceGeodesicArcLength(
                config.n_atoms, config.moving_atoms);
        }
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

void reparametrizeBandForConfig(NEBPath& path, const GPNEBConfig& config,
                                int anchor_idx = -1)
{
    if (reparametrizeGeodesicBandForConfig(path, config, anchor_idx)) {
        return;
    }

    const bool keep_anchor =
        anchor_idx > 0 && anchor_idx < path.numImages() - 1;
    // Degenerate inverse-distance coordinates do not define a geodesic
    // update. Cartesian arc length remains well-defined.
    if (keep_anchor) {
        (void)path.reparametrizeByArcLengthKeepingImage(anchor_idx);
    } else {
        (void)path.reparametrizeByArcLength();
    }
}

}  // namespace

namespace detail {

int bootstrapOracleSessionFromCheckpoint(
    const NEBOracleSessionCheckpoint& checkpoint, NEBOracle& oracle,
    const std::function<void(const NEBOracleEvaluationContext&)>&
        evaluation_context,
    ActiveLearningSession& session, OracleSessionBootstrapScope scope)
{
    const int n_images = static_cast<int>(checkpoint.positions.rows());
    const Eigen::Index coordinates = checkpoint.positions.cols();
    if (n_images < 2 || coordinates <= 0 || !checkpoint.positions.allFinite()) {
        return 0;
    }

    std::vector<int> image_indices;
    const auto append_unique = [&image_indices](int image) {
        if (std::find(image_indices.begin(), image_indices.end(), image) ==
            image_indices.end()) {
            image_indices.push_back(image);
        }
    };
    const int focal = checkpoint.focal_image_index;
    if (scope == OracleSessionBootstrapScope::FullPath) {
        image_indices.reserve(static_cast<std::size_t>(n_images));
        for (int image = 0; image < n_images; ++image) {
            append_unique(image);
        }
    } else {
        append_unique(0);
        if (focal > 0 && focal < n_images - 1) {
            append_unique(focal - 1);
            append_unique(focal);
            append_unique(focal + 1);
        }
        append_unique(n_images - 1);
    }

    std::vector<Eigen::VectorXd> positions;
    std::vector<NEBOracleEvaluationContext> contexts;
    positions.reserve(image_indices.size());
    contexts.reserve(image_indices.size());
    for (const int image: image_indices) {
        positions.push_back(checkpoint.positions.row(image).transpose());
        NEBOracleEvaluationContext context;
        context.image_index = image;
        const bool force_stencil = focal > 0 && focal < n_images - 1 &&
                                   image >= focal - 1 && image <= focal + 1;
        const bool current_chain =
            scope == OracleSessionBootstrapScope::FullPath || force_stencil;
        context.force_quality = current_chain;
        context.current_chain_certificate = current_chain;
        context.force_stencil = force_stencil;
        contexts.push_back(context);
    }

    auto results =
        parallelEvaluate(positions, oracle, &contexts, evaluation_context);
    session.initialise();
    session.initializePerImage(n_images);
    for (std::size_t i = 0; i < image_indices.size(); ++i) {
        const auto& result = results[i];
        if (!std::isfinite(result.energy) ||
            result.gradient.size() != coordinates ||
            !result.gradient.allFinite()) {
            throw std::runtime_error(
                "oracle session bootstrap returned a non-finite row");
        }
        const int image = image_indices[i];
        if (contexts[i].current_chain_certificate) {
            session.appendCurrentChainObservation(
                image, positions[i], result.energy, result.gradient);
        } else {
            session.appendObservation(image, positions[i], result.energy,
                                      result.gradient);
        }
    }
    return static_cast<int>(image_indices.size());
}

bool activateOracleTransitionFocalClimbingImage(
    const GPNEBConfig& config, NEBPath& path,
    const ActiveLearningSession& session, int outer_iteration)
{
    const int focal = config.oracle_transition_focal_image;
    if (outer_iteration != 0 || focal <= 0 || focal >= path.numImages() - 1) {
        return false;
    }
    for (const int image: {focal - 1, focal, focal + 1}) {
        if (!session.hasCurrentChainCertificate(image,
                                                path.image(image).positions) ||
            findRestorableObservationRow(session.training_obs,
                                         path.image(image)) < 0) {
            return false;
        }
    }
    for (const int image: {focal - 1, focal, focal + 1}) {
        (void)restoreObservedImageIfPresent(session.training_obs,
                                            path.image(image));
    }
    for (int image = 0; image < path.numImages(); ++image) {
        path.image(image).is_climbing = image == focal;
    }
    path.computeNEBForces();
    return true;
}

std::vector<Eigen::VectorXd> proposeReparametrizedBand(
    const NEBPath& accepted_path, const GPNEBConfig& config, int anchor_index)
{
    NEBPath candidate = accepted_path;
    reparametrizeBandForConfig(candidate, config, anchor_index);
    std::vector<Eigen::VectorXd> proposed_positions(candidate.numImages());
    for (int i = 0; i < candidate.numImages(); ++i) {
        proposed_positions[static_cast<std::size_t>(i)] =
            candidate.image(i).positions;
    }
    return proposed_positions;
}

/// True max-atom (or the configured stopping norm) force of an interior
/// image that this search has already measured. A surrogate gradient and an
/// endpoint do not qualify: Sella stops on the candidate it has evaluated.
/// Without a climbing image, the image must also be the energy maximum of
/// the band, so a low-force image that is not the saddle candidate does not
/// end the search.
bool evaluatedTrueForceBelowFinalTolerance(const NEBPath& path, int index,
                                           double tolerance,
                                           bool require_energy_bracket)
{
    if (!(std::isfinite(tolerance) && tolerance >= 0.0)) return false;
    if (index <= 0 || index >= path.numImages() - 1) return false;
    const Image& image = path.image(index);
    if (!image.evaluated || image.gradient.size() == 0 ||
        image.gradient.size() != image.positions.size() ||
        !image.gradient.allFinite() || !image.positions.allFinite() ||
        !std::isfinite(image.energy))
        return false;
    if (require_energy_bracket) {
        const double left = path.image(0).energy;
        const double right = path.image(path.numImages() - 1).energy;
        if (!(std::isfinite(left) && std::isfinite(right) &&
              image.energy > left && image.energy > right))
            return false;
    }
    const double force = path.saddleForce(index);
    return std::isfinite(force) && force < tolerance;
}

bool adoptMeasuredOracleRow(NEBPath& path, int index,
                            const gpr::Observation& measured, double* force)
{
    if (index <= 0 || index >= path.numImages() - 1) return false;
    Image& image = path.image(index);
    if (!image.positions.allFinite()) return false;
    const int row = findRestorableObservationRow(measured, image);
    if (row < 0 || row >= measured.E.rows() || measured.E.cols() < 1) {
        return false;
    }
    const double energy = measured.E(row, 0);
    const Eigen::VectorXd gradient = measured.G.row(row).transpose();
    if (!std::isfinite(energy) || gradient.size() != image.positions.size() ||
        !gradient.allFinite()) {
        return false;
    }
    image.energy = energy;
    image.gradient = gradient;
    image.evaluated = true;
    const double magnitude = path.forceMagnitude(gradient);
    if (force != nullptr) *force = magnitude;
    return std::isfinite(magnitude);
}

bool measuredForceBelowFinalTolerance(NEBPath& path, int index,
                                      double tolerance,
                                      bool require_energy_bracket,
                                      const gpr::Observation& measured,
                                      double* force)
{
    double magnitude = std::numeric_limits<double>::infinity();
    if (!adoptMeasuredOracleRow(path, index, measured, &magnitude)) {
        if (force != nullptr) {
            *force = std::numeric_limits<double>::infinity();
        }
        return false;
    }
    if (force != nullptr) *force = magnitude;
    if (!(std::isfinite(tolerance) && tolerance >= 0.0)) return false;
    if (require_energy_bracket) {
        const double left = path.image(0).energy;
        const double right = path.image(path.numImages() - 1).energy;
        const double energy = path.image(index).energy;
        if (!(std::isfinite(left) && std::isfinite(right) &&
              std::isfinite(energy) && energy > left && energy > right)) {
            return false;
        }
    }
    return std::isfinite(magnitude) && magnitude <= tolerance;
}

/// Highest-energy interior image that already carries a true gradient.
int bestEvaluatedSaddleCandidate(const NEBPath& path)
{
    int best = -1;
    double best_energy = -std::numeric_limits<double>::infinity();
    for (int i = 1; i < path.numImages() - 1; ++i) {
        const Image& image = path.image(i);
        if (!image.evaluated || !std::isfinite(image.energy)) continue;
        if (image.energy > best_energy) {
            best_energy = image.energy;
            best = i;
        }
    }
    return best;
}

}  // namespace detail

namespace {

// Post-convergence competing-channel survey (surrogate-only, zero
// oracle cost). Re-relaxes perturbed copies of the INITIAL band on the
// final GP with a plain steepest-descent NEB and reports where each
// copy's highest-energy image lands relative to the certified saddle.
// Variant 0 relaxes the untouched initial band on the final surface;
// variant 1 mirrors the certified displacement field about the initial
// band, probing the basin on the other side of the initial path. A
// survey col far from the certified one with a lower predicted barrier
// marks a competing channel candidate; the predicted sigma states how
// much of that is extrapolation. Report-only: the loop's answer is
// unchanged.
void runChannelSurvey(gpr::GaussianProcessRegression& gp,
                      const std::vector<Eigen::VectorXd>& initial_band,
                      const NEBPath& certified_path, double reactant_energy)
{
    const int n_im = certified_path.numImages();
    if (static_cast<int>(initial_band.size()) != n_im || n_im < 3) return;

    auto predictInto = [&gp](const Eigen::VectorXd& x, double& energy,
                             Eigen::VectorXd& gradient) {
        gpr::Observation probe;
        probe.R.resize(1, x.size());
        probe.R.row(0) = x.transpose();
        gp.calculatePotentialDispatched(probe);
        energy = probe.E.size() > 0 ? probe.E(0, 0)
                                    : std::numeric_limits<double>::quiet_NaN();
        gradient = probe.G.size() > 0 ? Eigen::VectorXd(probe.G.row(0))
                                      : Eigen::VectorXd();
    };
    auto energyVarianceAt = [&gp](const Eigen::VectorXd& x) {
        gpr::Observation probe;
        probe.R.resize(1, x.size());
        probe.R.row(0) = x.transpose();
        gp.calculateVarianceDispatched(probe);
        return probe.E.size() > 0 ? probe.E(0, 0)
                                  : std::numeric_limits<double>::quiet_NaN();
    };

    const int certified_col = detail::climbingStopImage(certified_path);
    const Eigen::VectorXd certified_col_positions =
        certified_path.image(certified_col).positions;
    constexpr int kMaxSteps = 300;
    constexpr double kStepScale = 0.05;
    constexpr double kStepCap = 0.1;
    constexpr double kForceTol = 0.1;
    constexpr double kSpring = 1.0;
    constexpr double kDistinctColDistance = 0.3;
    // A survey image that travels further than this from its start has
    // left any plausibly-supported region; the variant is reported as
    // escaped (negative steps) instead of pretending its prior-reverted
    // energies rank anything.
    constexpr double kMaxImageTravel = 1.5;

    for (int variant = 0; variant < 2; ++variant) {
        std::vector<Eigen::VectorXd> band(initial_band);
        if (variant == 1) {
            for (int i = 1; i < n_im - 1; ++i) {
                const Eigen::VectorXd displacement =
                    certified_path.image(i).positions - initial_band[i];
                band[static_cast<std::size_t>(i)] =
                    initial_band[static_cast<std::size_t>(i)] - displacement;
            }
        }
        std::vector<double> energies(static_cast<std::size_t>(n_im), 0.0);
        std::vector<Eigen::VectorXd> gradients(static_cast<std::size_t>(n_im));
        std::vector<double> travel(static_cast<std::size_t>(n_im), 0.0);
        energies[0] = certified_path.image(0).energy;
        energies[static_cast<std::size_t>(n_im - 1)] =
            certified_path.image(n_im - 1).energy;
        int steps = 0;
        double max_perp_force = std::numeric_limits<double>::infinity();
        for (; steps < kMaxSteps; ++steps) {
            for (int i = 1; i < n_im - 1; ++i) {
                predictInto(band[static_cast<std::size_t>(i)],
                            energies[static_cast<std::size_t>(i)],
                            gradients[static_cast<std::size_t>(i)]);
            }
            max_perp_force = 0.0;
            std::vector<Eigen::VectorXd> forces(static_cast<std::size_t>(n_im));
            bool finite = true;
            for (int i = 1; i < n_im - 1; ++i) {
                const auto& gradient = gradients[static_cast<std::size_t>(i)];
                if (gradient.size() == 0 || !gradient.allFinite()) {
                    finite = false;
                    break;
                }
                Eigen::VectorXd tangent =
                    band[static_cast<std::size_t>(i + 1)] -
                    band[static_cast<std::size_t>(i - 1)];
                const double tangent_norm = tangent.norm();
                if (tangent_norm > 0.0) tangent /= tangent_norm;
                const Eigen::VectorXd perp_force =
                    -(gradient - gradient.dot(tangent) * tangent);
                const double spring_stretch =
                    (band[static_cast<std::size_t>(i + 1)] -
                     band[static_cast<std::size_t>(i)])
                        .norm() -
                    (band[static_cast<std::size_t>(i)] -
                     band[static_cast<std::size_t>(i - 1)])
                        .norm();
                forces[static_cast<std::size_t>(i)] =
                    perp_force + kSpring * spring_stretch * tangent;
                max_perp_force = std::max(max_perp_force, perp_force.norm());
            }
            if (!finite || max_perp_force < kForceTol) break;
            // Adaptive damping: on a surrogate reverting to its prior
            // the forces can reach tens of eV/A; a fixed step there
            // thrashes against the cap without descending. Scale the
            // whole step down so the largest per-image move stays at
            // kStepCap.
            const double damping =
                max_perp_force > 1.0 ? 1.0 / max_perp_force : 1.0;
            for (int i = 1; i < n_im - 1; ++i) {
                Eigen::VectorXd step =
                    kStepScale * damping * forces[static_cast<std::size_t>(i)];
                const double step_norm = step.norm();
                if (step_norm > kStepCap) step *= kStepCap / step_norm;
                band[static_cast<std::size_t>(i)] += step;
                travel[static_cast<std::size_t>(i)] += step.norm();
            }
            bool escaped = false;
            for (int i = 1; i < n_im - 1; ++i) {
                if (travel[static_cast<std::size_t>(i)] > kMaxImageTravel) {
                    escaped = true;
                    break;
                }
            }
            if (escaped) {
                steps = -steps;
                break;
            }
        }
        int survey_col = 1;
        for (int i = 2; i < n_im - 1; ++i) {
            if (energies[static_cast<std::size_t>(i)] >
                energies[static_cast<std::size_t>(survey_col)])
                survey_col = i;
        }
        const double barrier_pred =
            energies[static_cast<std::size_t>(survey_col)] - reactant_energy;
        const double energy_variance =
            energyVarianceAt(band[static_cast<std::size_t>(survey_col)]);
        const double col_distance =
            (band[static_cast<std::size_t>(survey_col)] -
             certified_col_positions)
                .norm();
        neb_log() << "[channel-survey] variant=" << variant
                  << " steps=" << steps << " fmax=" << max_perp_force
                  << " col=" << survey_col << " bar_pred=" << barrier_pred
                  << " sigma=" << std::sqrt(std::max(0.0, energy_variance))
                  << " dist_to_certified=" << col_distance << " distinct="
                  << (col_distance > kDistinctColDistance ? 1 : 0) << "\n";
    }
}

// A fixed-point proposal parked across outer iterations: the acquisition it
// waits on, the band positions it proposes, the interior signature of the path
// that produced them, and which proposal produced them. Every site that reads
// one reads the others, and all four are discarded together, so they travel as
// One trial geometry handed to the oracle: whether the measurement happened and
// what it returned. An unmeasured trial keeps a NaN energy, so reading it
// without first checking measured does not quietly pass for zero.
struct TrialMeasurement {
    bool measured = false;
    double energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd gradient;
    Eigen::VectorXd positions;
};
// a single value rather than as four parallel locals.
enum class FixedPointProposalKind {
    None,
    MeasuredChainSweep,
    MeasuredNebStep,
    MeasuredNebStepRejected,
    Reparameterization,
    ReparameterizationRejected,
};

struct PendingFixedPointCampaign {
    detail::ProposalAcquisitionTarget acquisition;
    Eigen::VectorXd source_signature;
    std::vector<Eigen::VectorXd> candidate_positions;
    FixedPointProposalKind kind = FixedPointProposalKind::None;
    int climbing_image = -1;

    // A campaign is live exactly while it still names positions to observe.
    [[nodiscard]] bool active() const noexcept
    {
        return !candidate_positions.empty();
    }

    void clear() noexcept
    {
        acquisition.clear();
        source_signature.resize(0);
        candidate_positions.clear();
        kind = FixedPointProposalKind::None;
        climbing_image = -1;
    }
};

// The concatenated interior-image positions: the value that identifies a
// band geometry for the fixed-point campaign, and empty when the band has no
// interior or its images disagree on their degree count.
Eigen::VectorXd interiorPositionSignature(const NEBPath& path)
{
    if (path.numImages() <= 2) return Eigen::VectorXd();
    const Eigen::Index image_dof = path.image(1).positions.size();
    if (image_dof <= 0) return Eigen::VectorXd();
    Eigen::VectorXd signature(static_cast<Eigen::Index>(path.numImages() - 2) *
                              image_dof);
    for (int i = 1; i < path.numImages() - 1; ++i) {
        if (path.image(i).positions.size() != image_dof) {
            return Eigen::VectorXd();
        }
        signature.segment(static_cast<Eigen::Index>(i - 1) * image_dof,
                          image_dof) = path.image(i).positions;
    }
    return signature;
}

// A fixed-point proposal is resolved once every interior position it named
// has been observed: the band either adopts the proposal or the campaign is
// abandoned. A campaign whose source geometry has since moved is stale and is
// discarded without being applied.
void resolvePendingFixedPointCampaign(
    NEBPath& path, const GPNEBConfig& config, gpr::Observation& training_obs,
    bool ci_active, int log_rank, int outer,
    const std::vector<double>& anchor_true_force_profile,
    double anchor_true_max_force,
    PendingFixedPointCampaign& pending_fixed_point,
    FixedPointProposalKind& fixed_point_applied_kind,
    detail::MeasuredBandRecoveryState& measured_band_recovery)
{
    if (!pending_fixed_point.active()) return;
    const Eigen::VectorXd current_signature = interiorPositionSignature(path);
    const int climbing_image = pending_fixed_point.climbing_image;
    if (!detail::positionsCoincide(current_signature,
                                   pending_fixed_point.source_signature) ||
        (climbing_image > 0 && (!ci_active || detail::activeClimbingMarkerIndex(
                                                  path) != climbing_image))) {
        pending_fixed_point.clear();
    } else {
        bool all_candidates_observed = true;
        for (std::size_t i = 1;
             i + 1 < pending_fixed_point.candidate_positions.size(); ++i) {
            if (climbing_image > 0 &&
                (static_cast<int>(i) < climbing_image - 1 ||
                 static_cast<int>(i) > climbing_image + 1)) {
                continue;
            }
            all_candidates_observed =
                all_candidates_observed &&
                detail::hasPosition(training_obs,
                                    pending_fixed_point.candidate_positions[i]);
        }
        if (all_candidates_observed) {
            bool candidate_followup_scheduled = false;
            if (pending_fixed_point.kind ==
                FixedPointProposalKind::MeasuredChainSweep) {
                (void)detail::restoreOiePathPositions(
                    path, pending_fixed_point.candidate_positions,
                    /*preserve_climbing_marker=*/ci_active);
                fixed_point_applied_kind =
                    FixedPointProposalKind::MeasuredChainSweep;
            } else {
                std::vector<double> recovery_anchor_profile =
                    anchor_true_force_profile;
                if (climbing_image > 0) {
                    for (int i = std::max(1, climbing_image - 1);
                         i < std::min(path.numImages() - 1, climbing_image + 2);
                         ++i) {
                        (void)detail::restoreObservedImageIfPresent(
                            training_obs, path.image(i));
                    }
                    recovery_anchor_profile =
                        detail::measuredBandForceProfile(path, climbing_image);
                }
                NEBPath measured_candidate = path;
                bool candidate_observations_restored = true;
                for (int i = 1; i < measured_candidate.numImages() - 1; ++i) {
                    measured_candidate.image(i).positions =
                        pending_fixed_point
                            .candidate_positions[static_cast<std::size_t>(i)];
                    measured_candidate.image(i).evaluated = false;
                    const bool observed = detail::restoreObservedImageIfPresent(
                        training_obs, measured_candidate.image(i));
                    if (climbing_image < 0 ||
                        std::abs(i - climbing_image) <= 1) {
                        candidate_observations_restored =
                            observed && candidate_observations_restored;
                    }
                }
                const std::vector<double> candidate_force_profile =
                    candidate_observations_restored
                        ? detail::measuredBandForceProfile(measured_candidate,
                                                           climbing_image)
                        : std::vector<double>{};
                const double candidate_max_force =
                    candidate_force_profile.empty()
                        ? std::numeric_limits<double>::infinity()
                        : candidate_force_profile.front();
                int moved_image = -1;
                if (pending_fixed_point.kind ==
                    FixedPointProposalKind::MeasuredNebStep) {
                    for (int i = 1; i < path.numImages() - 1; ++i) {
                        if (detail::positionsCoincide(
                                path.image(i).positions,
                                pending_fixed_point.candidate_positions
                                    [static_cast<std::size_t>(i)])) {
                            continue;
                        }
                        if (moved_image >= 0) {
                            moved_image = -1;
                            break;
                        }
                        moved_image = i;
                    }
                }
                if (moved_image > 0) {
                    path.computeNEBForces();
                    measured_candidate.computeNEBForces();
                }
                const bool measured_climbing_step =
                    moved_image > 0 && moved_image == climbing_image;
                const auto climbing_step =
                    measured_climbing_step
                        ? detail::assessMeasuredClimbingStep(
                              path, measured_candidate, climbing_image)
                        : detail::MeasuredResidualStepAssessment{};
                const bool candidate_improves_anchor =
                    measured_climbing_step
                        ? climbing_step.action ==
                              detail::MeasuredResidualStepAction::Accept
                        : !candidate_force_profile.empty() &&
                              ((climbing_image < 0 &&
                                recovery_anchor_profile.empty()) ||
                               detail::shouldAcceptMeasuredBandCandidate(
                                   candidate_force_profile,
                                   recovery_anchor_profile));
                if (candidate_improves_anchor) {
                    if (moved_image > 0) {
                        (void)measured_band_recovery.observeAcceptedStep(
                            moved_image, path.image(moved_image).positions,
                            path.nebForce(moved_image),
                            measured_candidate.image(moved_image).positions,
                            measured_candidate.nebForce(moved_image));
                    } else {
                        measured_band_recovery.reset();
                    }
                    if (detail::commitMeasuredBandCandidate(
                            path, measured_candidate, climbing_image)) {
                        fixed_point_applied_kind = pending_fixed_point.kind;
                    }
                } else {
                    if (moved_image > 0) {
                        const auto fraction =
                            measured_climbing_step
                                ? climbing_step.backtrack_fraction
                                : detail::measuredSecantBacktrackFraction(
                                      path.image(moved_image).positions,
                                      path.nebForce(moved_image),
                                      measured_candidate.image(moved_image)
                                          .positions,
                                      measured_candidate.nebForce(moved_image));
                        if (fraction) {
                            const Eigen::VectorXd backtracked =
                                path.image(moved_image).positions +
                                *fraction *
                                    (measured_candidate.image(moved_image)
                                         .positions -
                                     path.image(moved_image).positions);
                            if (backtracked.allFinite() &&
                                !detail::hasPosition(training_obs,
                                                     backtracked)) {
                                pending_fixed_point.candidate_positions
                                    [static_cast<std::size_t>(moved_image)] =
                                    backtracked;
                                pending_fixed_point.acquisition.image_index =
                                    moved_image;
                                pending_fixed_point.acquisition.positions =
                                    backtracked;
                                candidate_followup_scheduled = true;
                                if (config.verbose && log_rank == 0) {
                                    neb_log() << "[gp_oie] outer=" << outer
                                              << " fixed-point: "
                                                 "backtracking measured "
                                                 "NEB step at image "
                                              << moved_image
                                              << " fraction=" << *fraction
                                              << std::endl;
                                }
                            }
                        }
                    }
                    if (!candidate_followup_scheduled) {
                        fixed_point_applied_kind =
                            pending_fixed_point.kind ==
                                    FixedPointProposalKind::MeasuredNebStep
                                ? FixedPointProposalKind::
                                      MeasuredNebStepRejected
                                : FixedPointProposalKind::
                                      ReparameterizationRejected;
                        if (config.verbose && log_rank == 0) {
                            const char* candidate_name =
                                pending_fixed_point.kind ==
                                        FixedPointProposalKind::MeasuredNebStep
                                    ? "measured NEB step"
                                    : "reparameterization";
                            neb_log()
                                << "[gp_oie] outer=" << outer
                                << " fixed-point: rejecting " << candidate_name
                                << " max_true_F=" << candidate_max_force
                                << " anchor_F="
                                << (climbing_image > 0 &&
                                            !recovery_anchor_profile.empty()
                                        ? recovery_anchor_profile.front()
                                        : anchor_true_max_force)
                                << std::endl;
                        }
                    }
                }
            }
            if (!candidate_followup_scheduled) {
                pending_fixed_point.clear();
            }
        }
    }
}
// The GP-OIE driver: the outer acquisition loop, the inner GP relaxation, the
// climbing-image certification and the hook protocol. It shares nothing with
// the standard and AIE branches beyond the initial path and the values threaded
// in here, and it always returns rather than falling through to them, so it is
// a separate function rather than the first two thirds of gpNEB's body.
GPNEBResult runGpOieNeb(
    NEBOracle& oracle, const GPNEBConfig& config,
    ActiveLearningSession* session, std::unique_ptr<NEBPath>& path_ptr,
    NEBPath& path, GPNEBResult& result,
    OracleForceProgressTracker& oracle_force_progress,
    std::vector<Eigen::VectorXd>& anchor_positions,
    std::vector<double>& anchor_true_force_profile,
    double anchor_true_max_force,
    const std::vector<Eigen::VectorXd>& ceiling_witness_positions,
    bool ci_active, double connecting_path_energy_ceiling)
{
    // Routing: if the caller supplied an ActiveLearningSession,
    // use its gp / training_obs / atoms_config (shared across NEB
    // + Dimer phases). Otherwise allocate local stack copies and
    // run a local, single-phase GP.
    gpr::InputParameters parameters;
    gpr::AtomsConfiguration local_atoms_config;
    gpr::AtomsConfiguration& atoms_config =
        session ? session->atoms_config : local_atoms_config;
    // Atomic numbers for the band's contact domain: the config's frame, or
    // the session's atoms when a caller left the config without them.
    std::vector<int> domain_atomic_numbers = config.atomic_numbers;
    if (static_cast<int>(domain_atomic_numbers.size()) != config.n_atoms &&
        atoms_config.atomicNrs.size() == config.n_atoms) {
        domain_atomic_numbers.resize(static_cast<std::size_t>(config.n_atoms));
        for (int a = 0; a < config.n_atoms; ++a)
            domain_atomic_numbers[static_cast<std::size_t>(a)] =
                static_cast<int>(atoms_config.atomicNrs(0, a));
    }

    gpr::GaussianProcessRegression local_gp;
    gpr::GaussianProcessRegression& gp = session ? session->gp : local_gp;

    gpr::Observation local_training_obs;
    gpr::Observation& training_obs =
        session ? session->training_obs : local_training_obs;

    if (session) {
        // Session owns gp_setup; ensure it has run once. If the
        // caller's session.gp_setup is empty, fall back to the
        // config's gp_setup so a freshly-constructed session can
        // still bootstrap.
        if (!session->gp_setup) session->gp_setup = config.gp_setup;
        session->setLikelihoodNoiseFloorRms(
            detail::oracleEnergyNoiseRmsPtr(config));
        session->setResolutionDedup(config.use_resolution_dedup);
        session->setEvidenceRefitTrigger(config.evidence_refit_trigger);
        if (config.refit_training_revisions > 0) {
            session->setRefitTrainingRevisions(
                static_cast<std::uint64_t>(config.refit_training_revisions));
        }
        session->initialise();
        atoms_config.pair_cutoff = bandPairCutoff(config);
        atoms_config.pair_cutoff_width = config.pair_cutoff_width;
        session->refreshLikelihoodNoiseFloor();
        applyConfigToGP(config, gp);
        session->min_per_image_n_train = config.per_image_min_train;
        session->per_image_knn = config.per_image_knn;
        // Allocate per-image local GPs aligned with the NEB chain
        // length. The session bookkeeping is idempotent across
        // calls -- only the first hit allocates -- so callers that
        // re-enter ~gpNEB~ on the same path size hit the no-op
        // branch.
        session->initializePerImage(path.numImages());
        for (auto& model: session->image_models) {
            if (auto* local_gp = model.gp()) applyConfigToGP(config, *local_gp);
        }
        if (gpr::geometry::copyMicLattice(atoms_config.cell,
                                          config.cell.data())) {
            gp.updateConfiguration(atoms_config);
            for (auto& model: session->image_models) {
                if (auto* local_gp = model.gp()) {
                    local_gp->updateConfiguration(atoms_config);
                }
            }
        }
    } else {
        config.gp_setup(parameters, local_atoms_config);
        atoms_config.pair_cutoff = bandPairCutoff(config);
        atoms_config.pair_cutoff_width = config.pair_cutoff_width;
        gpr::geometry::copyMicLattice(atoms_config.cell, config.cell.data());
        gp.initialize(parameters, atoms_config);
        applyConfigToGP(config, gp);
        local_training_obs.clear();
    }

    const auto update_frozen_environment = [&]() {
        if (atoms_config.atoms_froz_active.type.size() == 0 &&
            atoms_config.atoms_froz_inactive.type.size() == 0)
            return false;
        gpr::Coord band(path.numImages(), path.image(0).positions.size());
        for (int i = 0; i < path.numImages(); ++i)
            band.row(i) = path.image(i).positions.transpose();
        if (session) return session->updateFrozenEnvironment(band);
        aux::ProblemSetUp setup;
        const bool changed = setup.activateFrozenAtoms(
            band, parameters.actdist_fro.value, atoms_config);
        if (changed) gp.updateConfiguration(atoms_config);
        return changed;
    };
    (void)update_frozen_environment();

    // Per-image prediction: an always-on precision-weighted
    // partial pool of the global GP and image i's per-image GP.
    // Each posterior is weighted by its inverse variance, so where
    // the per-image GP is confident (image i near its own
    // neighbourhood data) the pool leans local -- the global GP,
    // fit across the whole reaction path, carries little signal at
    // an individual image's stationary point -- and where the
    // per-image GP extrapolates (large local variance) the pool
    // leans global. The global posterior is therefore always a
    // valid base: the prediction degrades gracefully to the global
    // trend rather than running away. No regime thresholds -- the
    // inverse-variance weights are continuous in the data.
    auto localEligible = [&](int i) {
        // Classic joint [E,F] profiles run ONE global posterior: the
        // per-image local-expert tier dispatches predictions,
        // variances, band gradients, and trust envelopes through
        // per-image posteriors, and the outer decisions then compare
        // quantities across different probability spaces (acquisition
        // argmax over mixed local/global variances, force
        // certification from a different model than the energy
        // probe). The published formulation conditions every decision
        // on the single global GP.
        if (usesClassicJointEnergyForcePrior(config.model_profile) &&
            !config.local_tier_classic) {
            return false;
        }
        return session && session->imageModelEligibleForPrediction(i);
    };
    int image_state_rank = 0;
    int image_state_nprocs = 1;
#ifdef GPR_HAVE_MPI
    {
        int mpi_up = 0;
        MPI_Initialized(&mpi_up);
        if (mpi_up) {
            MPI_Comm_rank(MPI_COMM_WORLD, &image_state_rank);
            MPI_Comm_size(MPI_COMM_WORLD, &image_state_nprocs);
        }
    }
#endif
    auto ownsImageState = [&](int image_idx) {
        return detail::ownerRankForImage(image_idx, image_state_nprocs) ==
               image_state_rank;
    };

    auto makeProbe = [&](int i) {
        gpr::Observation probe;
        probe.R.resize(1, path.image(i).positions.size());
        probe.R.row(0) = path.image(i).positions.transpose();
        return probe;
    };
    // One probe carrying several images. The HS-SVD variance contracts the
    // cross-covariance against the whole basis, so the basis is streamed once
    // per call regardless of how many images the call covers: asking image by
    // image re-streams it for every image of every relaxation step. The
    // per-image results are identical either way; only the traffic differs.
    auto makeProbeBatch = [&](const std::vector<int>& images) {
        gpr::Observation probe;
        if (images.empty()) return probe;
        const Eigen::Index dof = path.image(images.front()).positions.size();
        probe.R.resize(static_cast<Eigen::Index>(images.size()), dof);
        for (std::size_t k = 0; k < images.size(); ++k) {
            probe.R.row(static_cast<Eigen::Index>(k)) =
                path.image(images[k]).positions.transpose();
        }
        return probe;
    };
    auto observationEnergy = [](const gpr::Observation& obs) {
        return obs.E.size() > 0 ? obs.E(0, 0)
                                : std::numeric_limits<double>::quiet_NaN();
    };
    auto observationGradient = [](const gpr::Observation& obs) {
        return obs.G.size() > 0 ? obs.G.row(0).transpose() : Eigen::VectorXd();
    };
    auto computeGlobalPotentials = [&](const std::vector<char>& required,
                                       std::vector<gpr::Observation>&
                                           global_potential) {
        const int n_im = path.numImages();
        global_potential.clear();
        global_potential.resize(n_im);
        bool any_required = false;
        for (int i = 1; i < n_im - 1; ++i) {
            any_required = any_required || required[i] != 0;
        }
        if (!any_required) return;
        if (gp.hasReusableHssvdPosterior()) {
            const int dof = static_cast<int>(path.image(0).positions.size());
            detail::OwnedImageState local_state;
            local_state.valid.assign(static_cast<std::size_t>(n_im), 0);
            local_state.energy.assign(static_cast<std::size_t>(n_im), 0.0);
            local_state.gradient = Eigen::MatrixXd::Zero(n_im, dof);
            auto compute_owned = [&](gpr::GaussianProcessRegression& model) {
                for (int i = 1; i < n_im - 1; ++i) {
                    if (!required[i] || !ownsImageState(i)) {
                        continue;
                    }
                    gpr::Observation potential = makeProbe(i);
                    model.calculatePotentialDispatched(potential);
                    local_state.valid[static_cast<std::size_t>(i)] = 1;
                    local_state.energy[static_cast<std::size_t>(i)] =
                        observationEnergy(potential);
                    const Eigen::VectorXd gradient =
                        observationGradient(potential);
                    if (gradient.size() == dof) {
                        local_state.gradient.row(i) = gradient.transpose();
                    } else {
                        local_state.energy[static_cast<std::size_t>(i)] =
                            std::numeric_limits<double>::quiet_NaN();
                    }
                }
            };
            if (session) {
                auto model = session->acquireGlobalModel();
                compute_owned(model.gp());
            } else {
                compute_owned(gp);
            }
            const auto consensus =
                detail::allreduceOwnedImageState(local_state);
            for (int i = 1; i < n_im - 1; ++i) {
                if (!required[i]) continue;
                global_potential[i] = makeProbe(i);
                global_potential[i].E.resize(1, 1);
                global_potential[i].G.resize(1, dof);
                if (consensus.valid[static_cast<std::size_t>(i)] == 0) {
                    global_potential[i].E(0, 0) =
                        std::numeric_limits<double>::quiet_NaN();
                    global_potential[i].G.setConstant(
                        std::numeric_limits<double>::quiet_NaN());
                    continue;
                }
                global_potential[i].E(0, 0) =
                    consensus.energy[static_cast<std::size_t>(i)];
                global_potential[i].G.row(0) = consensus.gradient.row(i);
            }
            return;
        }
        // Batched query: one probe carrying every required image
        // instead of one call per image. Both predict paths are
        // multi-row and do their work as matrix operations over the
        // whole probe (HS-SVD projects and predicts the full query
        // block at once), so this trades n_im-2 small assemblies
        // for one wide one per inner step. The per-image results
        // are identical -- the rows do not interact.
        std::vector<int> batch;
        batch.reserve(static_cast<std::size_t>(n_im));
        for (int i = 1; i < n_im - 1; ++i) {
            if (required[i]) batch.push_back(i);
        }
        if (batch.empty()) return;
        const Eigen::Index batch_dof = path.image(0).positions.size();
        gpr::Observation probe;
        probe.R.resize(static_cast<Eigen::Index>(batch.size()), batch_dof);
        for (std::size_t b = 0; b < batch.size(); ++b) {
            probe.R.row(static_cast<Eigen::Index>(b)) =
                path.image(batch[b]).positions.transpose();
        }
        if (session) {
            auto model = session->acquireGlobalModel();
            model.gp().calculatePotentialDispatched(probe);
        } else {
            gp.calculatePotentialDispatched(probe);
        }
        const bool probe_valid =
            probe.E.size() == static_cast<Eigen::Index>(batch.size()) &&
            probe.G.rows() == static_cast<Eigen::Index>(batch.size()) &&
            probe.G.cols() == batch_dof;
        for (std::size_t b = 0; b < batch.size(); ++b) {
            const int i = batch[b];
            global_potential[i] = makeProbe(i);
            global_potential[i].E.resize(1, 1);
            global_potential[i].G.resize(1, batch_dof);
            if (probe_valid) {
                global_potential[i].E(0, 0) =
                    probe.E(0, static_cast<Eigen::Index>(b));
                global_potential[i].G.row(0) =
                    probe.G.row(static_cast<Eigen::Index>(b));
            } else {
                global_potential[i].E(0, 0) =
                    std::numeric_limits<double>::quiet_NaN();
                global_potential[i].G.setConstant(
                    std::numeric_limits<double>::quiet_NaN());
            }
        }
    };
    // Energy-only posterior variance of every interior image on the global
    // model: one batched query for the images this rank owns, then the same
    // allreduce as the joint probe. The per-step expected-improvement
    // selection reads only the energy channel, so the energy block alone is
    // assembled: one column per image against the basis instead of (D+1).
    auto computeGlobalEnergyVariances = [&]() {
        const int n_im = path.numImages();
        std::vector<double> energy_variances(static_cast<std::size_t>(n_im),
                                             0.0);
        if (n_im <= 2) return energy_variances;
        const int dof = static_cast<int>(path.image(0).positions.size());
        auto variancesFor = [&](gpr::GaussianProcessRegression& model,
                                const std::vector<int>& batch) {
            gpr::Observation probe = makeProbeBatch(batch);
            Eigen::RowVectorXd energy_variance;
            if (model.tryGateEnergyVariance(probe, energy_variance) &&
                energy_variance.size() ==
                    static_cast<Eigen::Index>(batch.size())) {
                return Eigen::VectorXd(energy_variance.transpose());
            }
            model.calculateVarianceDispatched(probe);
            Eigen::VectorXd out(static_cast<Eigen::Index>(batch.size()));
            for (std::size_t k = 0; k < batch.size(); ++k) {
                out(static_cast<Eigen::Index>(k)) =
                    detail::jointObservationVariance(
                        probe, static_cast<Eigen::Index>(k))
                        .energy;
            }
            return out;
        };
        auto scatter = [&](const std::vector<int>& batch,
                           const Eigen::VectorXd& values,
                           std::vector<double>& target) {
            for (std::size_t k = 0; k < batch.size(); ++k) {
                target[static_cast<std::size_t>(batch[k])] =
                    values(static_cast<Eigen::Index>(k));
            }
        };
        if (gp.hasReusableHssvdPosterior()) {
            detail::OwnedImageState local_state;
            local_state.valid.assign(static_cast<std::size_t>(n_im), 0);
            local_state.energy.assign(static_cast<std::size_t>(n_im), 0.0);
            local_state.gradient = Eigen::MatrixXd::Zero(n_im, dof);
            std::vector<int> batch;
            for (int i = 1; i < n_im - 1; ++i) {
                if (ownsImageState(i)) batch.push_back(i);
            }
            auto compute_owned = [&](gpr::GaussianProcessRegression& model) {
                if (batch.empty()) return;
                scatter(batch, variancesFor(model, batch), local_state.energy);
                for (int i: batch) {
                    local_state.valid[static_cast<std::size_t>(i)] = 1;
                }
            };
            if (session) {
                auto model = session->acquireGlobalModel();
                compute_owned(model.gp());
            } else {
                compute_owned(gp);
            }
            const auto consensus =
                detail::allreduceOwnedImageState(local_state);
            for (int i = 1; i < n_im - 1; ++i) {
                if (consensus.valid[static_cast<std::size_t>(i)] != 0) {
                    energy_variances[static_cast<std::size_t>(i)] =
                        consensus.energy[static_cast<std::size_t>(i)];
                }
            }
            return energy_variances;
        }
        std::vector<int> batch;
        for (int i = 1; i < n_im - 1; ++i)
            batch.push_back(i);
        if (session) {
            auto model = session->acquireGlobalModel();
            scatter(batch, variancesFor(model.gp(), batch), energy_variances);
        } else {
            scatter(batch, variancesFor(gp, batch), energy_variances);
        }
        return energy_variances;
    };
    auto computeGlobalObservationVariances =
        [&](const std::vector<char>& required,
            std::vector<ObservationVariance>& global_variances) {
            const int n_im = path.numImages();
            const int dof = static_cast<int>(path.image(0).positions.size());
            global_variances.assign(n_im, ObservationVariance{});
            for (auto& variance: global_variances) {
                variance.gradient = Eigen::VectorXd::Zero(dof);
            }
            bool any_required = false;
            for (int i = 1; i < n_im - 1; ++i) {
                any_required = any_required || required[i] != 0;
            }
            if (!any_required) return;
            if (gp.hasReusableHssvdPosterior()) {
                detail::OwnedImageState local_state;
                local_state.valid.assign(static_cast<std::size_t>(n_im), 0);
                local_state.energy.assign(static_cast<std::size_t>(n_im), 0.0);
                local_state.gradient = Eigen::MatrixXd::Zero(n_im, dof);
                auto compute_owned =
                    [&](gpr::GaussianProcessRegression& model) {
                        std::vector<int> batch;
                        batch.reserve(static_cast<std::size_t>(n_im));
                        for (int i = 1; i < n_im - 1; ++i) {
                            if (!required[i] || !ownsImageState(i)) {
                                continue;
                            }
                            batch.push_back(i);
                        }
                        if (batch.empty()) return;
                        gpr::Observation probe = makeProbeBatch(batch);
                        // Chain probes always return the complete joint
                        // energy-and-gradient variance observation.
                        model.calculateVarianceDispatched(probe);
                        for (std::size_t k = 0; k < batch.size(); ++k) {
                            const int i = batch[k];
                            const auto variance =
                                detail::jointObservationVariance(
                                    probe, static_cast<Eigen::Index>(k));
                            if (variance.gradient.size() != dof) {
                                throw std::logic_error(
                                    "GP variance probe did not return every "
                                    "gradient channel");
                            }
                            local_state.valid[static_cast<std::size_t>(i)] = 1;
                            local_state.energy[static_cast<std::size_t>(i)] =
                                variance.energy;
                            local_state.gradient.row(i) =
                                variance.gradient.transpose();
                        }
                    };
                if (session) {
                    auto model = session->acquireGlobalModel();
                    compute_owned(model.gp());
                } else {
                    compute_owned(gp);
                }
                const auto consensus =
                    detail::allreduceOwnedImageState(local_state);
                for (int i = 1; i < n_im - 1; ++i) {
                    if (!required[i]) continue;
                    if (consensus.valid[static_cast<std::size_t>(i)] == 0) {
                        continue;
                    }
                    global_variances[i].energy =
                        consensus.energy[static_cast<std::size_t>(i)];
                    global_variances[i].gradient =
                        consensus.gradient.row(i).transpose();
                }
                return;
            }
            auto compute_with = [&](gpr::GaussianProcessRegression& model) {
                std::vector<int> batch;
                batch.reserve(static_cast<std::size_t>(n_im));
                for (int i = 1; i < n_im - 1; ++i) {
                    if (required[i]) batch.push_back(i);
                }
                if (batch.empty()) return;
                gpr::Observation probe = makeProbeBatch(batch);
                model.calculateVarianceDispatched(probe);
                for (std::size_t k = 0; k < batch.size(); ++k) {
                    const int i = batch[k];
                    global_variances[i] = detail::jointObservationVariance(
                        probe, static_cast<Eigen::Index>(k));
                    if (global_variances[i].gradient.size() != dof) {
                        throw std::logic_error(
                            "GP variance probe did not return every gradient "
                            "channel");
                    }
                }
            };
            if (session) {
                auto model = session->acquireGlobalModel();
                compute_with(model.gp());
            } else {
                compute_with(gp);
            }
        };

    // Initial-design evaluations enter the global corpus at measurement.
    // Populate each image's local view, including a refined warm band, without
    // recording those same acquisitions twice.
    for (int i = 0; i < path.numImages(); ++i) {
        if (!path.image(i).evaluated) continue;
        if (session) {
            const int row = detail::findPositionIndex(session->training_obs,
                                                      path.image(i).positions);
            if (row >= 0) {
                (void)session->attachImageObservation(i, row);
            } else {
                session->appendObservation(
                    i, path.image(i).positions, path.image(i).energy,
                    path.image(i).gradient,
                    ObservationRetention::AlreadyRecorded);
            }
        } else {
            appendObservation(training_obs, path.image(i).positions,
                              path.image(i).energy, path.image(i).gradient);
        }
    }

    // Initial training fit: cold start re-derives hyperparam
    // seeds from data statistics. With a session that already
    // has fitted hyperparams from a previous phase, warm-start
    // instead.
    // Tell the GP the chain image count for image-count-adaptive
    // controls. The count is NOT a length-scale floor: binding the
    // SCG length scale at the chain spacing over-smooths the
    // surrogate and moves the converged saddle (Baker14 anchor
    // 2.36819 eV at free length scales vs 3.7772 eV with the chain
    // bound; single-node A/B). The MAP projection domain keeps only
    // the collapse guard and the dimer stencil resolution floor.
    gp.setChainImageCount(path.numImages());
    if (session) session->gp.setChainImageCount(path.numImages());

    // Imported observations initialize a fresh model; their count carries no
    // information about whether this GP owns fitted hyperparameters.
    const bool cold_start = !gp.hasBeenOptimized();
    if (!config.atomic_environments && config.attach_manifold_chart &&
        usesClassicJointEnergyForcePrior(config.model_profile)) {
        // Seed the pair metric before constructing the chart. The selected
        // chart covariance owns the initial fit used by band relaxation.
        gp.setHyperparameters(training_obs, atoms_config, cold_start,
                              cold_start, cold_start);
        detail::attachClassicGlobalManifoldChart(config, path, session, gp,
                                                 training_obs);
    }
    gpr::Coord initial_heat_reference;
    if (!config.atomic_environments && config.use_geodesic_prior &&
        path.numImages() > 0) {
        initial_heat_reference.resize(path.numImages(),
                                      path.image(0).positions.size());
        for (int image = 0; image < path.numImages(); ++image)
            initial_heat_reference.row(image) =
                path.image(image).positions.transpose();
        if (session)
            (void)session->setBandGeodesicReferencePath(initial_heat_reference);
    }
    if (session) {
        session->refitGP(cold_start);
        // Amplitude is owned by the hyperparameter objective; early
        // training sets can have near-duplicate energies, so a MAD clamp
        // would collapse the fitted signal.
    } else {
        gp.setHyperparameters(training_obs, atoms_config, cold_start,
                              cold_start, cold_start);
        gp.optimize(training_obs);
        if (initial_heat_reference.rows() > 0)
            (void)gp.fitGeodesicHeatPrior(initial_heat_reference, training_obs);
    }
    ++result.hyperparameter_refits;

    // Global L-BFGS band optimizer. The whole interior band is a
    // single objective vector, matching the eOn NEB optimizer
    // contract rather than per-image first-order relaxation.
    detail::GlobalLBFGSOptions band_options;
    band_options.memory = config.lbfgs_memory;
    band_options.inverse_curvature = config.lbfgs_inverse_curvature;
    band_options.finite_difference = config.lbfgs_finite_difference;
    band_options.auto_scale = config.lbfgs_auto_scale;
    band_options.angle_reset = config.lbfgs_angle_reset;
    band_options.distance_reset = config.lbfgs_distance_reset;
    band_options.sketch_history = config.lbfgs_sketch_history;
    band_options.sketch_seed = config.lbfgs_sketch_seed;
    band_options.sketch_h0_rank = config.lbfgs_sketch_h0_rank;
    // Which image is the higher saddle is a question about a posterior,
    // not about two numbers. The marker moves when the rival is higher
    // by more than kappa standard deviations of the difference, which is
    // the same confidence the acquisition already uses; a strict
    // comparison answers a question the data cannot settle and lets the
    // marker swap on noise, so the band climbs a different barrier each
    // outer and never converges.
    {
        double energy_noise = 0.0;
        if (config.oracle_energy_noise_rms != nullptr &&
            std::isfinite(*config.oracle_energy_noise_rms) &&
            *config.oracle_energy_noise_rms > 0.0) {
            energy_noise = *config.oracle_energy_noise_rms;
        }
        detail::setClimbingImageReassignConfidence(config.ucb_kappa,
                                                   energy_noise);
    }
    detail::InternalLbfgsEngine band_optimizer(band_options);
    // rg-saddle is librgsaddle (config.rgsaddle_library), not
    // rgmin. Construct it on every build so a no-rgmin request loads
    // the plugin instead of falling into the rg-lbfgs/rg-fire
    // refusal.
    RgsaddleClient rgsaddle_client;
    detail::RgsaddleBandEngine rgsaddle_engine;
    GprRgsaddleUser rgsaddle_user;
    const bool use_rgsaddle = GPNEBConfig::isRgsaddleEngine(config.band_engine);
    if (use_rgsaddle) {
        if (config.rgsaddle_library.empty() ||
            !rgsaddle_client.load(config.rgsaddle_library)) {
            neb_log() << "rg-saddle requested but rgsaddle library "
                         "did not load\n";
            return std::move(result);
        }
        const int n_im = path.numImages();
        const Eigen::Index dof = n_im > 0 ? path.image(0).positions.size() : 0;
        if (n_im < 3 || dof < 3 || dof % 3 != 0) {
            neb_log() << "rg-saddle refused: band too small\n";
            return std::move(result);
        }
        std::vector<double> packed(static_cast<std::size_t>(n_im) *
                                   static_cast<std::size_t>(dof));
        for (int i = 0; i < n_im; ++i) {
            const Eigen::VectorXd& p = path.image(i).positions;
            if (p.size() != dof) {
                neb_log() << "rg-saddle refused: image size mismatch\n";
                return std::move(result);
            }
            std::copy(p.data(), p.data() + dof,
                      packed.begin() + static_cast<std::ptrdiff_t>(i) * dof);
        }
        detail::RgsaddleBandEngine::Method rg_method =
            detail::RgsaddleBandEngine::Method::Fire;
        switch (config.band_engine) {
            case GPNEBConfig::BandEngineKind::RgsaddleRtr:
                rg_method = detail::RgsaddleBandEngine::Method::Rtr;
                break;
            case GPNEBConfig::BandEngineKind::RgsaddleOde12r:
                rg_method = detail::RgsaddleBandEngine::Method::Ode12r;
                break;
            case GPNEBConfig::BandEngineKind::RgsaddleOde12rExp:
                rg_method = detail::RgsaddleBandEngine::Method::Ode12rExp;
                break;
            default:
                break;
        }
        if (!rgsaddle_engine.bind(rgsaddle_client, n_im, dof / 3, packed.data(),
                                  rg_method)) {
            neb_log() << "rg-saddle bind refused\n";
            return std::move(result);
        }
        rgsaddle_user.gp = &gp;
        rgsaddle_engine.setSurface(&gprRgsaddleSurface, &rgsaddle_user);
    }
#ifdef USE_RGMIN
    detail::RgFireEngine rg_fire_engine;
    detail::RgLbfgsEngine rg_lbfgs_engine(band_options);
    detail::BandRelaxationEngine& band_stepper =
        use_rgsaddle
            ? static_cast<detail::BandRelaxationEngine&>(rgsaddle_engine)
        : (config.band_engine == GPNEBConfig::BandEngineKind::RgFire)
            ? static_cast<detail::BandRelaxationEngine&>(rg_fire_engine)
        : (config.band_engine == GPNEBConfig::BandEngineKind::RgLbfgs)
            ? static_cast<detail::BandRelaxationEngine&>(rg_lbfgs_engine)
            : static_cast<detail::BandRelaxationEngine&>(band_optimizer);
#else
    if (config.band_engine == GPNEBConfig::BandEngineKind::RgLbfgs ||
        config.band_engine == GPNEBConfig::BandEngineKind::RgFire) {
        neb_log() << "rgmin band engine requested without rgmin\n";
        // GPNEBResult owns a unique_ptr<NEBPath>, so it moves rather than
        // copies. Only rg-lbfgs / rg-fire without rgmin reach this
        // line. rg-saddle is selected below.
        return std::move(result);
    }
    detail::BandRelaxationEngine& band_stepper =
        use_rgsaddle
            ? static_cast<detail::BandRelaxationEngine&>(rgsaddle_engine)
            : static_cast<detail::BandRelaxationEngine&>(band_optimizer);
#endif
    int active_oie_fixed_image = -1;
    // The climbing image held through the surrogate relaxation that follows
    // a measured climbing-image step, so the oracle measures the step.
    int measured_step_hold_image = -1;
    // Trust radius of the measured climbing-image step per image.
    std::map<int, double> measured_step_radius;
    // Geometries the oracle refused (an exception from the potential). A
    // refused geometry is a failed measurement, not an abort: it appends
    // no row and is not asked again while an image sits on it.
    std::vector<Eigen::VectorXd> oracle_refused_geometries;
    const geometry::ElementPairContactFloor acquisition_contact_floor = [&] {
        if (!(config.n_atoms > 1 && config.trust_ratio_at_limit > 0.0 &&
              config.trust_ratio_at_limit < 1.0))
            return geometry::ElementPairContactFloor();
        geometry::ElementPairContactFloor floor(
            config.trust_ratio_at_limit *
                std::min(geometry::minimumPairDistance(path.image(0).positions,
                                                       config.cell),
                         geometry::minimumPairDistance(
                             path.image(path.numImages() - 1).positions,
                             config.cell)),
            domain_atomic_numbers);
        // Element floors the endpoints themselves violate describe chemical
        // bonding, not this potential; the endpoints recalibrate them.
        floor.calibrateToGeometries(
            {path.image(0).positions,
             path.image(path.numImages() - 1).positions},
            config.cell);
        return floor;
    }();
    auto oracleGeometryRefused = [&](const Eigen::VectorXd& positions) {
        return std::any_of(
            oracle_refused_geometries.begin(), oracle_refused_geometries.end(),
            [&](const Eigen::VectorXd& refused) {
                return detail::positionsCoincide(positions, refused);
            });
    };
    auto oracleGeometryAdmissible = [&](const Eigen::VectorXd& positions) {
        return !oracleGeometryRefused(positions) &&
               !acquisition_contact_floor.violated(positions, config.cell);
    };
    auto rememberOracleRefusal = [&](const Eigen::VectorXd& positions) {
        if (!oracleGeometryRefused(positions))
            oracle_refused_geometries.push_back(positions);
    };
    // Consecutive refused measurements at band geometries; past
    // kMaxConsecutiveOracleFailures the run stops with an error.
    OracleFailureBudget oracle_failures;
    // Evaluates stencil or certificate targets; a refused target stays
    // unevaluated and is remembered, so it is not requested again.
    auto evaluateBandTargets =
        [&](const std::vector<Eigen::VectorXd>& positions,
            const std::vector<NEBOracleEvaluationContext>* contexts,
            std::vector<char>& measured) {
            std::string failure;
            auto results = evaluateTrialPoints(
                positions, oracle, contexts, config.oracle_evaluation_context,
                config.oracle_session_restart_requested, &config.batch_oracle,
                config.oracle_batch_chunk, measured, failure);
            bool refused = false;
            for (std::size_t k = 0; k < positions.size(); ++k) {
                if (measured[k]) continue;
                refused = true;
                rememberOracleRefusal(positions[k]);
            }
            if (refused) {
                if (config.verbose)
                    neb_log() << "[oracle-refused] band target what=" << failure
                              << std::endl;
                oracle_failures.failed("band", failure);
            } else {
                oracle_failures.measured();
            }
            return results;
        };
    detail::OieRecoveryStencilAnchor recovery_stencil_anchor;
    detail::ProposalAcquisitionTarget recovery_growth_backtrack_target;
    // Barrier of the last certified-best snapshot whose restore fired
    // the terminal stencil check. Restoring the identical snapshot
    // re-measures identical positions, so the check is spent once per
    // distinct snapshot.
    double last_restore_stencil_barrier =
        std::numeric_limits<double>::quiet_NaN();
    // Individual L-BFGS steps are capped by the configured displacement.
    // Measured model agreement controls the separate geometric trust radius;
    // a nonconservative NEB relaxation can increase its residual on one step.
    const double band_max_step = config.lbfgs_max_move;

    TrustRadius trust;
    trust.setAtomsConfiguration(atoms_config);
    trust.setDistanceMetric(config.trust_metric);

    // Per-image trust. The predictor at image i is its per-image
    // GP, fit on image i's own neighbourhood. Proposal
    // certification bounds image i to the same training set as the
    // model that predicts it.
    TrustRadius image_trust;
    image_trust.setAtomsConfiguration(atoms_config);
    image_trust.setDistanceMetric(config.trust_metric);

    // Scale-free trust region (TuRBO/LABCAT fraction-of-spread), behind
    // config.scalefree_trust (default OFF -> no regression). The radius is
    // anchored to tau * median EMD pairwise spread of the training set,
    // so it auto-rescales per system and tau stays a dimensionless O(1)
    // knob (config.scalefree_tau sets it for sweeps without a rebuild).
    // Re-anchored only on the first outer iteration that has >=2 training
    // rows; later outers keep the learned radius (no re-anchor drift).
    const bool scalefree_trust_enabled = config.scalefree_trust;
    ScaleFreeTrustConfig sftr_cfg;
    if (std::isfinite(config.scalefree_tau) && config.scalefree_tau > 0.0)
        sftr_cfg.tau = config.scalefree_tau;
    ScaleFreeTrustRegion sftr(sftr_cfg);

    // Index of the image the convergence gate last oracled. When
    // the run converges this is the saddle (in Phase 2 it is the
    // latched climbing image), and path.image(converged_worst_idx)
    // already carries that image's TRUE oracle energy + gradient
    // from the gate evaluation -- no separate validation pass is
    // needed to get a true-PES barrier.
    int converged_worst_idx = -1;
    double smallest_oracle_force = std::numeric_limits<double>::infinity();
    // Initial-path baseline F0 uses current true oracle rows only.
    // Mixed GP/true whole-band force remains the restart and convergence
    // merit, but CI activation must not scale itself from GP-only spikes.
    double f0_baseline = 0.0;
    auto snapshotPathPositions = [&]() {
        std::vector<Eigen::VectorXd> positions(path.numImages());
        for (int i = 0; i < path.numImages(); ++i) {
            positions[i] = path.image(i).positions;
        }
        return positions;
    };
    auto restorePathPositions =
        [&](const std::vector<Eigen::VectorXd>& positions) {
            (void)detail::restoreOiePathPositions(
                path, positions,
                /*preserve_climbing_marker=*/ci_active);
        };
    auto updateMeasuredAnchor = [&]() {
        std::vector<double> measured_force_profile =
            detail::measuredBandForceProfile(path);
        if (measured_force_profile.empty() ||
            (!anchor_true_force_profile.empty() &&
             !detail::shouldAcceptMeasuredBandCandidate(
                 measured_force_profile, anchor_true_force_profile))) {
            return false;
        }

        anchor_true_force_profile = std::move(measured_force_profile);
        anchor_true_max_force = anchor_true_force_profile.front();
        anchor_positions = snapshotPathPositions();
        return true;
    };
    const std::vector<Eigen::VectorXd> initial_relaxation_positions =
        snapshotPathPositions();
    // Best-path recovery is available only through its explicit
    // force-merit gate. The live trust-accepted band otherwise carries
    // across outer iterations.
    std::vector<Eigen::VectorXd> best_path_positions =
        initial_relaxation_positions;
    std::vector<Eigen::VectorXd> latest_equal_positions =
        initial_relaxation_positions;
    std::vector<Eigen::VectorXd> latest_climb_positions =
        initial_relaxation_positions;
    std::vector<Eigen::VectorXd> best_climb_positions =
        initial_relaxation_positions;
    bool have_latest_equal_positions = false;
    bool have_latest_climb_positions = false;
    bool have_best_climb_positions = false;
    bool latest_climb_from_drift = false;
    // A force-improving, fully measured reparametrized band owns the
    // restart anchor. Surrogate-only snapshots cannot displace it.
    bool measured_reparam_restart_protected = false;
    bool hook_reparam_pending = false;
    bool skip_next_inner_after_rejected_hook = false;
    int hook_reparam_anchor_idx = -1;
    Eigen::VectorXd hook_reparam_source_signature;
    detail::AdjacentMepRecoveryState adjacent_mep_recovery;
    int latest_climb_ci_idx = -1;
    int best_climb_ci_idx = -1;
    double latest_climb_barrier = std::numeric_limits<double>::infinity();
    double best_climb_barrier = std::numeric_limits<double>::infinity();
    double best_oracle_force = std::numeric_limits<double>::infinity();
    double best_climb_oracle_force = std::numeric_limits<double>::infinity();
    double last_outer_oracle_force = std::numeric_limits<double>::infinity();
    // The best climb's own measurement travels with its snapshot so the
    // band can return to that measured point within an outer.
    double best_climb_ci_energy = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd best_climb_ci_gradient;
    // Restore and continue receive rewards in [0, 1]: relative improvements
    // of the best measured climbing force. A decision waits for its measured
    // outcome; returning to the retained best alone earns zero. Each arm
    // uses Beta(1 + sum(rewards), 1 + pulls - sum(rewards)), the fractional
    // update discussed by Agrawal and Goyal (COLT 2012, section 1.2). The
    // uniform prior retains uncertainty for repeated zero rewards. This is
    // a sampling rule for state-dependent rewards, without a stationary
    // bandit regret guarantee.
    detail::OieContinuationRewards continuation_rewards;
    std::mt19937_64 continuation_rng(
        static_cast<std::uint64_t>(config.acquisition_seed_offset) + 1U);
    const auto continuationMerit = [&]() {
        return detail::oieContinuationMerit(
            ci_active, config.climbing_image_converged_only, path);
    };
    auto decideRestoreByThompson = [&](detail::OieLowerBarrierAction action,
                                       double merit_now) {
        if (action != detail::OieLowerBarrierAction::RestoreCertifiedBest)
            return action;
        if (continuation_rewards.pending())
            return detail::OieLowerBarrierAction::KeepCurrent;
        const auto& continue_arm = continuation_rewards.arm(false);
        const auto& restore_arm = continuation_rewards.arm(true);
        bool restore;
        if (continue_arm.pulls < 2 || restore_arm.pulls < 2) {
            // Both arms receive two measured outcomes before sampling.
            restore = restore_arm.pulls <= continue_arm.pulls;
        } else {
            const double restore_draw = detail::sampleOieContinuationReward(
                restore_arm, continuation_rng);
            const double continue_draw = detail::sampleOieContinuationReward(
                continue_arm, continuation_rng);
            restore = restore_draw > continue_draw;
        }
        if (!continuation_rewards.begin(restore, merit_now))
            return detail::OieLowerBarrierAction::KeepCurrent;
        if (config.verbose)
            neb_log() << "[gp_oie] continuation: "
                      << (restore ? "restore" : "continue")
                      << " (restore pulls=" << restore_arm.pulls << " mean="
                      << (restore_arm.pulls
                              ? restore_arm.reward_sum / restore_arm.pulls
                              : 0.0)
                      << ", continue pulls=" << continue_arm.pulls << " mean="
                      << (continue_arm.pulls
                              ? continue_arm.reward_sum / continue_arm.pulls
                              : 0.0)
                      << ")\n";
        return restore ? action : detail::OieLowerBarrierAction::KeepCurrent;
    };
    auto climbRestartBarrier = [&](int climb_idx) {
        if (!(ci_active && climb_idx > 0 && climb_idx < path.numImages() - 1)) {
            return std::numeric_limits<double>::infinity();
        }
        const double saddle_energy = path.image(climb_idx).energy;
        const double e0 = path.image(0).energy;
        const double en = path.image(path.numImages() - 1).energy;
        if (!std::isfinite(saddle_energy) || !std::isfinite(e0) ||
            !std::isfinite(en)) {
            return std::numeric_limits<double>::infinity();
        }
        return saddle_energy - std::min(e0, en);
    };
    auto certifiedClimbIndex = [&](int climb_idx) {
        if (detail::hasTruePesSaddleEnergyCertificate(path, climb_idx,
                                                      config.conv_tol)) {
            return climb_idx;
        }
        return -1;
    };
    auto clearLatestClimbRestartSnapshot = [&]() {
        have_latest_climb_positions = false;
        latest_climb_from_drift = false;
        latest_climb_ci_idx = -1;
        latest_climb_barrier = std::numeric_limits<double>::infinity();
    };
    auto recordLatestClimbRestartSnapshot = [&](int climb_idx,
                                                bool from_drift) {
        latest_climb_positions = snapshotPathPositions();
        have_latest_climb_positions = true;
        latest_climb_from_drift = from_drift;
        latest_climb_ci_idx = certifiedClimbIndex(climb_idx);
        latest_climb_barrier = climbRestartBarrier(latest_climb_ci_idx);
    };
    auto recordBestClimbRestartSnapshot = [&](int climb_idx) {
        best_climb_positions = snapshotPathPositions();
        have_best_climb_positions = true;
        // The step radius describes the model at the previous best climb.
        measured_step_radius.erase(climb_idx);
        best_climb_ci_idx = certifiedClimbIndex(climb_idx);
        best_climb_barrier = climbRestartBarrier(best_climb_ci_idx);
        best_climb_ci_energy = std::numeric_limits<double>::quiet_NaN();
        best_climb_ci_gradient.resize(0);
        if (climb_idx > 0 && climb_idx < path.numImages() - 1 &&
            path.image(climb_idx).evaluated &&
            path.image(climb_idx).gradient.size() ==
                path.image(climb_idx).positions.size() &&
            path.image(climb_idx).gradient.allFinite() &&
            std::isfinite(path.image(climb_idx).energy)) {
            best_climb_ci_energy = path.image(climb_idx).energy;
            best_climb_ci_gradient = path.image(climb_idx).gradient;
        }
    };
    std::optional<Eigen::VectorXd> previous_ci_oracle_position;
    std::optional<Eigen::VectorXd> previous_ci_oracle_force;
    std::optional<int> previous_ci_oracle_index;

    // Canonical OIE control (Koistinen 2017 J.Chem.Phys.147.152720 /
    // Koistinen 2019 JCTC 10.1021/acs.jctc.9b00692 atomic_GP_NEB_OIE.m;
    // Garrido-Torres 2019 PRL 122.156001 CatLearn AcqUME). The outer
    // loop has two regimes:
    //
    //   EXPLORE (frozen_sweep == false): relax the whole band on the
    //   GP, then oracle the single UN-EVALUATED image with the largest
    //   posterior ENERGY variance (the acquisition pick). Relaxing
    //   moves every intermediate image, so every image is marked
    //   un-evaluated at the top of the next round -- the oracle calls
    //   spread across the chain instead of latching one image.
    //
    //   SWEEP (frozen_sweep == true): freeze the band after the GP-side
    //   force and uncertainty certificates are met, then evaluate the
    //   remaining current-geometry images on the true PES one per round:
    //   climbing image first, then by descending variance. Sweep-mode
    //   convergence requires true oracle data at every intermediate image
    //   current geometry (N_uneval == 0) and a true max NEB force below
    //   conv_tol. The CI-only OIE exit above is the cheaper saddle-focused
    //   convergence path; this sweep is a full-band validation regime.
    //
    // path.image(i).evaluated is the per-image "evaluated at current
    // position" flag: refreshAllGpPath (the inner-loop refresh) clears
    // it for every image it GP-predicts, and the oracle sets it true
    // for the image it evaluates -- so it already tracks the MATLAB
    // reference's `uneval` mask.
    bool frozen_sweep = false;

    auto restoreInteriorPositionSignature =
        [&](const Eigen::VectorXd& signature) {
            if (path.numImages() <= 2) return false;
            const Eigen::Index image_dof = path.image(1).positions.size();
            const Eigen::Index expected =
                static_cast<Eigen::Index>(path.numImages() - 2) * image_dof;
            if (image_dof <= 0 || signature.size() != expected ||
                !signature.allFinite()) {
                return false;
            }
            std::vector<Eigen::VectorXd> positions = snapshotPathPositions();
            for (int i = 1; i < path.numImages() - 1; ++i) {
                positions[static_cast<std::size_t>(i)] = signature.segment(
                    static_cast<Eigen::Index>(i - 1) * image_dof, image_dof);
            }
            return detail::restoreOiePathPositions(
                path, positions, /*preserve_climbing_marker=*/ci_active);
        };
    PendingFixedPointCampaign pending_fixed_point;
    detail::OiePendingBandAction pending_band_action;
    detail::ProposalAcquisitionTarget pending_band_action_acquisition;
    detail::MeasuredBandRecoveryState measured_band_recovery(path.numImages());
    // Interior-position signatures of fixed points seen since the
    // training set last changed. A recurring signature after a completed
    // acquisition or redistribution attempt means the outer map remains
    // unchanged. New information resets the set.
    detail::OieFixedPointHistory fixed_point_history;
    auto& fixed_point_signatures = fixed_point_history.resolutions;
    // Brent's doubling windows retain one band state while detecting a
    // recurrent outer relaxation without an iteration-count cutoff.
    Eigen::VectorXd outer_cycle_anchor;
    std::vector<std::uint64_t> outer_cycle_epoch;
    Eigen::Vector3d outer_cycle_parameters = Eigen::Vector3d::Zero();
    std::size_t outer_cycle_power = 1;
    std::size_t outer_cycle_steps = 0;
    // Fixed-point signatures whose one-shot MMF grant is spent. A stalled
    // outer map (recurring signature, or a fixed point whose
    // redistribution has no measured need or GP support) authorizes one
    // dimer burst before the honest non-convergence exit: the stall is
    // structural evidence that band relaxation alone cannot progress,
    // and the burst carries its own certificates, so this changes
    // liveness, never acceptance. The spent set resets with the
    // signature set when new training information arrives.
    auto& fixed_point_mmf_grants = fixed_point_history.mmf_grants;
    bool fixed_point_requests_mmf = false;
    // The empirical gradient-fidelity radius persists across outer iterations.
    // Its numerical floor is independent of the exploration schedule.
    double rho_trust_radius = config.trust_radius;
    // Empirical calibration of the posterior variance: the squared error
    // of the surrogate's force prediction at the latest oracle target over
    // the variance it reported there (with the likelihood noise), floored
    // at one. The same rule the dimer applies to its stop test. Every
    // consumer of the chain's posterior variance (readiness, acquisition,
    // trust certificates) sees the variance scaled by it, so a surrogate
    // that was wrong by many standard deviations is not trusted at the
    // next outer as though it had been right; a surrogate that predicted
    // the measurement is unaffected.
    double measured_variance_calibration = 1.0;
    double measured_variance_error = std::numeric_limits<double>::quiet_NaN();
    double measured_variance_reported =
        std::numeric_limits<double>::quiet_NaN();
    double rho_last_fidelity = std::numeric_limits<double>::quiet_NaN();
    const auto gpneb_wall_t0 = std::chrono::steady_clock::now();
    auto previous_outer_wall_t0 = gpneb_wall_t0;
    double longest_outer_seconds = 0.0;
    // Initial band snapshot for the post-convergence channel
    // survey: the survey re-relaxes perturbed copies of THIS band
    // on the final surrogate, so it must predate any GP-driven
    // relaxation.
    // Seed rows are exempt from the first prune window: the counter
    // starts at the seeded size so pruning first arms only after
    // adaptive_prune_growth ACQUIRED rows, past the activation
    // bootstrap.
    Eigen::Index last_prune_ntrain = training_obs.R.rows();
    // Oracle count at the last hand-off bypass of the inner relaxation.
    // A bypass is honoured once per burst: when no oracle call followed
    // the previous bypass, the prepared hand-off was declined and the
    // band relaxes instead of replaying the same bypass.
    long handoff_bypass_oracle_calls = -1;
    std::vector<Eigen::VectorXd> channel_survey_initial_band;
    if (config.channel_survey) {
        channel_survey_initial_band.resize(path.numImages());
        for (int i = 0; i < path.numImages(); ++i) {
            channel_survey_initial_band[i] = path.image(i).positions;
        }
    }
    // Outer budget, optionally per image. The acquisition oracles about
    // one image per outer iteration, so a band of n images needs n outers
    // to be covered once; read absolutely, the same number gives a longer
    // band less chance per image, and a setting tuned at one image count
    // is silently wrong at another.
    const int outer_budget =
        (config.outer_budget_per_image && path.numImages() > 0)
            ? static_cast<int>(std::min<long>(
                  static_cast<long>(config.max_outer_iter) * path.numImages(),
                  std::numeric_limits<int>::max()))
            : config.max_outer_iter;
    detail::OffBandResidualGuard off_band_residual_guard;
    double logged_prev_predicted_energy =
        std::numeric_limits<double>::quiet_NaN();
    double logged_prev_actual_energy =
        std::numeric_limits<double>::quiet_NaN();
    for (int outer = 0; outer < outer_budget; ++outer) {
        // Set when this outer kept a certified drift and the oracle
        // gradient at that geometry has a squared error outside the
        // posterior that proposed the step. A drift the certifier already
        // refused is back on the last accepted band; rewinding that band
        // to the outer start would drop the steps this outer kept.
        bool drift_left_posterior = false;
        bool kept_certified_drift = false;
        if (update_frozen_environment()) {
            if (session) {
                session->refitGP(true);
            } else {
                gp.setHyperparameters(training_obs, atoms_config, true, true,
                                      true);
                gp.optimize(training_obs);
            }
            ++result.hyperparameter_refits;
            trust.setAtomsConfiguration(atoms_config);
            image_trust.setAtomsConfiguration(atoms_config);
            measured_variance_calibration = 1.0;
            if (scalefree_trust_enabled && training_obs.R.rows() >= 2)
                sftr.initFromTrainingSpread(detail::emdMedianPairwiseDistance(
                    training_obs.R, atoms_config));
        }
        // Soft geodesic heat prior: hand the session the live band
        // as the reference path; the next cadence refit
        // evidence-fits the additive amplitude against the current
        // atomistic model (zero optimum = exact fallback). The
        // setter dedups unchanged paths, so this is free on outers
        // where the band did not move.
        if (!config.atomic_environments &&
            (config.use_geodesic_prior || config.use_chem_factorized_hyper ||
             config.use_adaptive_prune) &&
            session) {
            const Eigen::Index band_dof = path.image(0).positions.size();
            gpr::Coord band_reference(path.numImages(), band_dof);
            for (int i = 0; i < path.numImages(); ++i) {
                band_reference.row(i) = path.image(i).positions.transpose();
            }
            if (config.use_geodesic_prior) {
                (void)session->setBandGeodesicReferencePath(band_reference);
            }
            if (config.use_chem_factorized_hyper) {
                // The live band is the physics collocation set for
                // the constrained empirical-Bayes filter in
                // optimizeChemistryFactorized.
                auto model = session->acquireGlobalModel();
                model.gp().setPhysicsCollocationPath(band_reference);
            }
            // Adaptive pruning on the refit cadence: rows that
            // cannot move any band energy by one noise sigma are
            // dead weight in every later O(n^3) refit.
            // The prune waits for a refit point. Between refits the
            // rematerialize is a suffix append onto the cached
            // factor, and dropping rows makes the training matrix
            // stop being an extension of the one that factor was
            // built on, which turns every later refresh back into a
            // full O(n^3) rebuild (measured: 40 s of a 100 s outer on
            // Baker 21 at inner=0). At a refit point the factor is
            // rebuilt regardless, so the same prune is free there.
            if (config.use_adaptive_prune &&
                (session == nullptr || session->wouldRefitAtNextRefresh())) {
                const Eigen::Index ntrain = training_obs.R.rows();
                if (ntrain - last_prune_ntrain >=
                    static_cast<Eigen::Index>(config.adaptive_prune_growth)) {
                    const int dropped =
                        session->pruneTrainingObservationsAdaptive(
                            band_reference);
                    // Double-GP contract: the global set prunes against
                    // the whole band, and every activated single-image
                    // GP additionally prunes its own local set against
                    // its own band point.
                    const int image_dropped =
                        session->pruneImageModelsAdaptive(band_reference);
                    const int budget_dropped =
                        config.adaptive_prune_max_observations > 0
                            ? session->boundActiveSetToBand(
                                  band_reference,
                                  config.adaptive_prune_max_observations)
                            : 0;
                    last_prune_ntrain = training_obs.R.rows();
                    if (dropped > 0 || image_dropped > 0 ||
                        budget_dropped > 0) {
                        neb_log()
                            << "[prune] outer=" << outer
                            << " dropped=" << dropped
                            << " budget_dropped=" << budget_dropped
                            << " image_dropped=" << image_dropped
                            << " ntrain=" << training_obs.R.rows() << "\n";
                    }
                }
            }
        }
        // Reduce the rank-owned oracle noise floor here, at the one point
        // in the iteration every rank reaches unconditionally. The
        // materialise paths that consume it (ensureSingletonForImage,
        // ensureSingletonForGlobal) sit behind rank-local early returns,
        // so they cannot host the reduction themselves.
        if (session) session->refreshLikelihoodNoiseFloor();
        const auto outer_wall_t0 = std::chrono::steady_clock::now();
        if (outer > 0) {
            longest_outer_seconds =
                std::max(longest_outer_seconds,
                         std::chrono::duration<double>(outer_wall_t0 -
                                                       previous_outer_wall_t0)
                             .count());
        }
        previous_outer_wall_t0 = outer_wall_t0;
        // Per-outer phase attribution, reported next to dt= so a slow
        // outer names its owner (inner relaxation, hyperparameter
        // refit, band posterior refresh) instead of one opaque total.
        double phase_inner_seconds = 0.0;
        double phase_refit_seconds = 0.0;
        double phase_path_seconds = 0.0;
        double phase_predict_seconds = 0.0;
        double phase_cert_seconds = 0.0;
        double phase_drift_seconds = 0.0;
        long phase_predict_count = 0;
        const double elapsed_seconds =
            std::chrono::duration<double>(outer_wall_t0 - gpneb_wall_t0)
                .count();
        if (detail::oieAttemptWallBudgetExhausted(
                elapsed_seconds, longest_outer_seconds,
                config.attempt_wall_seconds)) {
            break;
        }
        int log_rank = 0;
#ifdef GPR_HAVE_MPI
        int log_mpi_up = 0;
        MPI_Initialized(&log_mpi_up);
        if (log_mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &log_rank);
#endif
        FixedPointProposalKind fixed_point_applied_kind =
            FixedPointProposalKind::None;
        // Every required candidate must be measurable. A refused candidate
        // cannot acquire the evidence needed to apply a pending band.
        for (int i = 1;
             i + 1 <
             static_cast<int>(pending_fixed_point.candidate_positions.size());
             ++i) {
            if (pending_fixed_point.climbing_image > 0 &&
                std::abs(i - pending_fixed_point.climbing_image) > 1)
                continue;
            const auto& candidate = pending_fixed_point.candidate_positions[i];
            if (!detail::hasPosition(training_obs, candidate) &&
                !oracleGeometryAdmissible(candidate)) {
                pending_fixed_point.clear();
                break;
            }
        }
        if (pending_band_action.active() &&
            !pending_band_action.sourceMatches(
                interiorPositionSignature(path))) {
            pending_band_action.clear();
            pending_band_action_acquisition.clear();
        }
        if (session) {
            session->ci_active_at_outer_start = ci_active;
            if (ci_active)
                ++session->ci_stable_outer_count;
            else
                session->ci_stable_outer_count = 0;
        }
        // The full-band confirmation sweep (frozen_sweep) holds the band
        // geometry fixed and oracles one un-evaluated image per outer
        // until every intermediate image carries a true gradient
        // (n_uneval == 0), at which point the sweep-mode force gate fires.
        // restorePathPositions resets every image's evaluated flag to
        // false, so running it during the sweep wipes the accumulated
        // confirmations each outer -- the picker then re-oracles the same
        // image forever, n_uneval never reaches 0, and the run freezes
        // until the iteration cap. Skip the restore (and the
        // reparametrization, which also perturbs the held geometry) while
        // the sweep is in progress; the cascade resumes once the sweep
        // rejects the current band on the true PES or reaches convergence.
        if (!frozen_sweep) {
            if (pending_band_action.active() &&
                !restoreInteriorPositionSignature(
                    pending_band_action.sourcePositions())) {
                pending_band_action.clear();
                pending_band_action_acquisition.clear();
            }
            // Carry the live trust-accepted band by default. Explicit
            // certified climb and force-merit recovery states may replace
            // it; the interpolation seed is not recovery evidence. A
            // pending measured campaign owns its source band until its
            // acquisition and candidate assessment resolve.
            const bool surrogate_restart_allowed =
                !measured_reparam_restart_protected &&
                !pending_band_action.active() && !pending_fixed_point.active();
            const bool use_drift_climb_restart =
                surrogate_restart_allowed &&
                detail::shouldPreferLatestOieClimbRestart(
                    ci_active, have_latest_climb_positions,
                    latest_climb_from_drift);
            const bool use_best_climb_restart =
                surrogate_restart_allowed && !use_drift_climb_restart &&
                detail::shouldUseOieBestClimbRestart(
                    ci_active, have_best_climb_positions,
                    best_climb_oracle_force, last_outer_oracle_force,
                    best_climb_ci_idx, best_climb_barrier, latest_climb_ci_idx,
                    latest_climb_barrier);
            if (use_drift_climb_restart) {
                latest_climb_from_drift = false;
            }
            // Force-ratio best-path restarts are off; the restore
            // chain below prefers latest_climb then latest_equal /
            // best_path when climb restart is inactive.
            const bool use_best_restart = false;
            const bool use_latest_climb =
                surrogate_restart_allowed &&
                (use_drift_climb_restart ||
                 (!use_best_climb_restart && !use_best_restart && ci_active &&
                  have_latest_climb_positions));
            const bool use_latest_equal = !use_latest_climb && ci_active &&
                                          surrogate_restart_allowed &&
                                          have_latest_equal_positions;
            const detail::OieRelaxationRestartSource restart_source =
                pending_band_action.active()
                    ? detail::OieRelaxationRestartSource::CurrentPath
                    : detail::selectOieRelaxationRestartSource(
                          frozen_sweep, use_best_climb_restart,
                          use_best_restart, use_latest_climb, use_latest_equal);
            switch (restart_source) {
                case detail::OieRelaxationRestartSource::BestClimb:
                    restorePathPositions(best_climb_positions);
                    break;
                case detail::OieRelaxationRestartSource::BestPath:
                    restorePathPositions(best_path_positions);
                    break;
                case detail::OieRelaxationRestartSource::LatestClimb:
                    restorePathPositions(latest_climb_positions);
                    break;
                case detail::OieRelaxationRestartSource::LatestEqual:
                    restorePathPositions(latest_equal_positions);
                    break;
                case detail::OieRelaxationRestartSource::CurrentPath:
                    break;
            }
            // Hook redistribution is opportunistic: it may reorganize
            // exact-supported images, but it does not open an acquisition
            // campaign away from the measured path. Fixed-point recovery
            // owns deliberate support expansion for a stalled band.
            if (hook_reparam_pending) {
                const Eigen::VectorXd current_signature =
                    interiorPositionSignature(path);
                const bool source_matches =
                    surrogate_restart_allowed &&
                    (hook_reparam_source_signature.size() == 0 ||
                     detail::positionsCoincide(current_signature,
                                               hook_reparam_source_signature));
                if (source_matches && !pending_fixed_point.active()) {
                    std::vector<Eigen::VectorXd> proposed_positions =
                        detail::proposeReparametrizedBand(
                            path, config, hook_reparam_anchor_idx);
                    bool proposal_moves_band = false;
                    bool all_candidate_images_observed = true;
                    for (int i = 1; i < path.numImages() - 1; ++i) {
                        proposal_moves_band =
                            proposal_moves_band ||
                            !detail::positionsCoincide(
                                path.image(i).positions,
                                proposed_positions[static_cast<std::size_t>(
                                    i)]);
                        all_candidate_images_observed =
                            all_candidate_images_observed &&
                            detail::hasPosition(
                                training_obs,
                                proposed_positions[static_cast<std::size_t>(
                                    i)]);
                    }
                    if (detail::shouldQueueOieHookReparamCandidate(
                            proposal_moves_band,
                            all_candidate_images_observed)) {
                        pending_fixed_point.source_signature =
                            current_signature;
                        pending_fixed_point.candidate_positions =
                            std::move(proposed_positions);
                        pending_fixed_point.kind =
                            FixedPointProposalKind::Reparameterization;
                    }
                }
                hook_reparam_pending = false;
                hook_reparam_anchor_idx = -1;
                hook_reparam_source_signature.resize(0);
            }
        }  // end if (!frozen_sweep): restore/reparam skipped during sweep
        if (adjacent_mep_recovery.targetImage() > 0) {
            // The target sits at its measured source while its trial is
            // pending; the rest of the interior keeps its own state.
            (void)adjacent_mep_recovery.restoreTargetSource(path);
        }
        resolvePendingFixedPointCampaign(
            path, config, training_obs, ci_active, log_rank, outer,
            anchor_true_force_profile, anchor_true_max_force,
            pending_fixed_point, fixed_point_applied_kind,
            measured_band_recovery);
        if (ci_active && config.climbing_image_converged_only &&
            (fixed_point_applied_kind ==
                 FixedPointProposalKind::MeasuredNebStep ||
             fixed_point_applied_kind ==
                 FixedPointProposalKind::Reparameterization)) {
            // The measured CI stencil certifies this accepted recovery.
            // Unmeasured tail images cannot revoke its restart ownership.
            recordLatestClimbRestartSnapshot(
                detail::selectOieClimbingImageIndex(ci_active, path),
                /*from_drift=*/false);
            measured_reparam_restart_protected = true;
        }
        const bool transition_focal_handoff =
            session && detail::activateOracleTransitionFocalClimbingImage(
                           config, path, *session, outer);
        if (transition_focal_handoff) {
            ci_active = true;
        }
        // An explicit energy limit applies to each acceptance branch.
        const auto belowPathCeiling = [&](int saddle_idx) {
            if (!std::isfinite(connecting_path_energy_ceiling)) {
                return true;
            }
            if (saddle_idx <= 0 || saddle_idx >= path.numImages() - 1 ||
                !std::isfinite(path.image(saddle_idx).energy)) {
                return false;
            }
            const double slack =
                (config.oracle_energy_noise_rms &&
                 std::isfinite(*config.oracle_energy_noise_rms) &&
                 *config.oracle_energy_noise_rms > 0.0)
                    ? *config.oracle_energy_noise_rms
                    : 0.0;
            return path.image(saddle_idx).energy <=
                   connecting_path_energy_ceiling + slack;
        };
        const int certified_ci_idx_at_outer_start =
            ci_active ? detail::activeClimbingMarkerIndex(path) : -1;
        band_stepper.reset();
        trust.setTrainingData(training_obs.R);
        double trust_threshold =
            config.rho_trust
                ? rho_trust_radius
                : gpOieTrustThreshold(config,
                                      static_cast<int>(training_obs.R.rows()),
                                      config.n_atoms);

        // Scale-free override: replace the fixed/adaptive EMD radius with
        // tau * median EMD pairwise spread, anchored once (first outer with
        // >=2 training rows). sftr.radius() == 0.0 means not yet anchored.
        if (scalefree_trust_enabled && training_obs.R.rows() >= 2) {
            if (sftr.radius() <= 0.0) {
                const double emd_median = detail::emdMedianPairwiseDistance(
                    training_obs.R, atoms_config);
                if (std::isfinite(emd_median) && emd_median > 0.0) {
                    sftr.initFromTrainingSpread(emd_median);
                }
            }
            if (sftr.radius() > 0.0) {
                trust_threshold = sftr.radius();
            }
        }
        // The kernel-drift budget under the measured variance calibration:
        // the predictive spread grows linearly with the kernel distance
        // near the data, so a surrogate whose spread was measured kappa
        // times its report reaches a given tolerance at 1/sqrt(kappa) of
        // the distance (scripts/derive_calibrated_trust_radius.py). A
        // surrogate that predicted its measurement keeps the full budget.
        if (measured_variance_calibration > 1.0 &&
            std::isfinite(measured_variance_calibration) &&
            std::isfinite(trust_threshold) && trust_threshold > 0.0) {
            trust_threshold /= std::sqrt(measured_variance_calibration);
        }
        // Refresh each intermediate image's local GP neighbourhood:
        // the EMD k-nearest global observations to that image's
        // current position. Recomputed every outer iteration so the
        // per-image surrogate tracks the moving chain. The global
        // GP, fit on the whole reaction path, has no usable signal
        // at an individual image's stationary point; the per-image
        // GP is the production surrogate, and its training set must
        // be image i's geometric neighbourhood, not the picker
        // index it happened to be assigned. setImageNeighborhood is
        // a no-op when the membership is unchanged, so a per-image
        // refit fires only when the neighbourhood turns over.
        // A global chart changes on the refit boundary, so every band
        // step uses the coordinate map whose parameters were fitted.
        if (session && !config.atomic_environments &&
            usesClassicJointEnergyForcePrior(config.model_profile) &&
            config.local_tier_classic && !config.attach_manifold_chart &&
            !config.use_geodesic_image_prior) {
            // Local tier without a composed prior uses per-image models of
            // the k nearest rows (no chart, no geodesic prior), and the
            // global posterior becomes a random-feature regulariser once
            // every interior image has its own model. Its feature count is
            // the capacity of one local model, k (1 + dof) design rows.
            bool all_local = path.numImages() > 2;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                const std::vector<int> neigh = trust.kNearestIndices(
                    path.image(i).positions, session->per_image_knn);
                session->setImageNeighborhood(i, neigh,
                                              &path.image(i).positions);
                // "Enough points at each image" means rows bought at that
                // image, not the k nearest rows of the global set, which
                // every image has from the first outer iteration.
                all_local = all_local && localEligible(i) &&
                            session->image_models[i].directObservationCount() >=
                                session->min_per_image_n_train;
            }
            const auto& global_kernel = gp.getSexpAtCovarianceFunction();
            if (all_local && gp.getRFFFeaturesRequested() <= 0 &&
                !gp.rffFeatureSelectionAuto() &&
                !global_kernel.usesManifoldChart() &&
                !global_kernel.usesGeodesicHeatKernel()) {
                const int dof =
                    static_cast<int>(path.image(0).positions.size());
                const int d_rff = session->per_image_knn * (1 + dof);
                gp.setRFFFeaturesRequested(d_rff);
                if (log_rank == 0) {
                    neb_log() << "[local-tier] outer=" << outer
                              << " every interior image is local; global "
                                 "model promoted to RFF regulariser, D_rff="
                              << d_rff << std::endl;
                }
            }
        } else if (session && !config.atomic_environments &&
                   (!usesClassicJointEnergyForcePrior(config.model_profile) ||
                    config.local_tier_classic)) {
            gpr::Coord geodesic_reference_path;
            bool path_is_finite =
                config.use_geodesic_image_prior && path.numImages() > 0;
            if (path_is_finite) {
                const Eigen::Index dimensions = path.image(0).positions.size();
                path_is_finite = dimensions > 0;
                geodesic_reference_path.resize(path.numImages(), dimensions);
                for (int image = 0; path_is_finite && image < path.numImages();
                     ++image) {
                    const Eigen::VectorXd& positions =
                        path.image(image).positions;
                    path_is_finite =
                        positions.size() == dimensions && positions.allFinite();
                    if (path_is_finite) {
                        geodesic_reference_path.row(image) =
                            positions.transpose();
                    }
                }
            }
            bool needs_image_chart = false;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                const std::vector<int> neigh = trust.kNearestIndices(
                    path.image(i).positions, session->per_image_knn);
                session->setImageNeighborhood(i, neigh,
                                              &path.image(i).positions);
                needs_image_chart = needs_image_chart || localEligible(i);
            }
            // Ineligible image models predict through the global posterior.
            // Their unused charts require no Wilson-matrix factorization.
            const auto molecular_internals =
                needs_image_chart
                    ? detail::makeMolecularInternalCoordinatesForPath(path,
                                                                      config)
                    : nullptr;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                if (path_is_finite) {
                    (void)session->setImageGeodesicReferencePath(
                        i, geodesic_reference_path);
                } else {
                    session->image_models[i].clearGeodesicReferencePath();
                }
                if (localEligible(i)) {
                    (void)detail::attachImageManifoldChart(
                        *session, i, molecular_internals,
                        path.image(i).positions);
                } else {
                    session->image_models[i].clearInternalCoordinateChart();
                }
            }
        }

        // ---- Inner GP relaxation ------------------------------------
        // Relaxes intermediate images on the GP mean surface. The band
        // phase targets the whole path; the CI-only phase targets the
        // climbing image. Surrogate convergence requests true-surface
        // evaluation before the outer loop can accept the result.
        // Optimizer: a global L-BFGS over the concatenated band.
        // The whole interior band is one optimization vector; the
        // quasi-Newton step carries
        // curvature across inner iterations, so it converges the
        // GP surface's narrow saddle valleys without the limit
        // cycle a per-image first-order method falls into.
        int inner = 0;
        double max_inner = std::numeric_limits<double>::infinity();
        double relaxation_inner = std::numeric_limits<double>::infinity();
        // Running minimum of the relaxation force within the current
        // doubling window of the inner loop, and the minimum before it.
        double window_best_force = std::numeric_limits<double>::infinity();
        double window_best_force_before =
            std::numeric_limits<double>::infinity();
        const double base_inner_conv_tol = detail::oieGpInnerTolerance(
            config, smallest_oracle_force, ci_active);
        double effective_inner_conv_tol = base_inner_conv_tol;
        detail::OieMeasuredForceMargin measured_force_margin;
        // Whole-band relaxation uses the adaptive non-CI tolerance. A
        // CI-only phase retains neighbours for its tangent without imposing
        // their force tolerance on the climbing image's stopping decision.
        const double chain_inner_conv_tol = detail::oieGpInnerTolerance(
            config, smallest_oracle_force, /*ci_active=*/false);
        const int oie_ci_idx =
            detail::selectOieClimbingImageIndex(ci_active, path);
        const OieFixedImageLease requested_fixed_image_lease =
            detail::resolveOieFixedImageLease(config, path, oie_ci_idx, outer);
        OieFixedImageLease fixed_image_lease =
            detail::arbitrateOieRecoveryBandOwnership(
                requested_fixed_image_lease, oie_ci_idx,
                adjacent_mep_recovery.ciIndex(),
                adjacent_mep_recovery.targetImage());
        // The hold lasts until the oracle has measured the stepped image;
        // a surrogate relaxation of the image before that undoes the step.
        if (measured_step_hold_image > 0 &&
            measured_step_hold_image < path.numImages() - 1 &&
            path.image(measured_step_hold_image).evaluated)
            measured_step_hold_image = -1;
        if (measured_step_hold_image > 0 &&
            measured_step_hold_image < path.numImages() - 1 &&
            fixed_image_lease.image_index <= 0) {
            fixed_image_lease.image_index = measured_step_hold_image;
            fixed_image_lease.retain_climbing_marker = true;
            // The held image is exactly the one to measure: a lease that
            // suppressed replaceable acquisition made the local recovery
            // own the climbing image and refuse its measurement for
            // seventeen outers (10_tetrazine, plain seed).
            fixed_image_lease.allow_replaceable_acquisition = true;
        }
        const int fixed_image = fixed_image_lease.image_index;
        const int protected_oie_ci_idx =
            fixed_image_lease.retain_climbing_marker ? fixed_image : -1;
        const bool recovery_stencil_changed =
            recovery_stencil_anchor.update(path, fixed_image_lease);
        if (recovery_stencil_changed) {
            recovery_growth_backtrack_target.clear();
        }
        (void)recovery_stencil_anchor.restore(path);
        if (fixed_image != active_oie_fixed_image || recovery_stencil_changed) {
            band_stepper.reset();
            active_oie_fixed_image = fixed_image;
            if (config.verbose && log_rank == 0) {
                neb_log() << "[gp_oie] fixed-image lease outer=" << outer
                          << " image=" << fixed_image << " retain_marker="
                          << fixed_image_lease.retain_climbing_marker
                          << " model_growth="
                          << fixed_image_lease.model_growth_required
                          << " stencil_anchor="
                          << recovery_stencil_anchor.active() << std::endl;
            }
        }
        auto refreshGpPath = [&](bool preserve_evaluated) {
            const auto predict_t0 = std::chrono::steady_clock::now();
            const int n_im = path.numImages();
            std::vector<char> local_required(n_im, 0);
            std::vector<char> global_required(n_im, 0);
            for (int i = 1; i < n_im - 1; ++i) {
                const bool observed_current =
                    preserve_evaluated && detail::findRestorableObservationRow(
                                              training_obs, path.image(i)) >= 0;
                const bool needs_prediction =
                    !preserve_evaluated ||
                    (!path.image(i).evaluated && !observed_current);
                local_required[i] =
                    needs_prediction && localEligible(i) ? 1 : 0;
                global_required[i] =
                    needs_prediction && !local_required[i] ? 1 : 0;
            }
            std::vector<gpr::Observation> global_potential;
            computeGlobalPotentials(global_required, global_potential);
            for (int i = 1; i < path.numImages() - 1; ++i) {
                const bool valid = detail::refreshOieImage(
                    path.image(i), training_obs, preserve_evaluated,
                    [&](Image& image) {
                        if (local_required[i]) {
                            gpr::Observation local_potential = makeProbe(i);
                            session->withImageModel(
                                i, [&](gpr::GaussianProcessRegression& local) {
                                    local.calculatePotentialDispatched(
                                        local_potential);
                                });
                            image.energy = observationEnergy(local_potential);
                            image.gradient =
                                observationGradient(local_potential);
                        } else {
                            image.energy =
                                observationEnergy(global_potential[i]);
                            image.gradient =
                                observationGradient(global_potential[i]);
                        }
                        gpr::numerics::perturbPosterior(image.energy,
                                                        image.gradient);
                    });
                if (!valid) {
                    max_inner = std::numeric_limits<double>::infinity();
                    return false;
                }
            }
            phase_predict_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              predict_t0)
                    .count();
            for (int i = 1; i < n_im - 1; ++i) {
                if (local_required[i] || global_required[i])
                    ++phase_predict_count;
            }
            (void)detail::refreshOieClimbingImageMarkerAndResetHistory(
                ci_active, path, band_stepper, protected_oie_ci_idx);
            path.computeNEBForces();
            {
                // The climbing reflection has positive curvature near an
                // aligned index-one saddle. Retain those secants and exclude
                // only a nonpositive CI contribution, following the marker.
                const int climb_idx = detail::activeClimbingMarkerIndex(path);
                const Eigen::Index dof_ex = path.image(1).positions.size();
                if (ci_active && climb_idx > 0 &&
                    climb_idx < path.numImages() - 1 && dof_ex > 0) {
                    band_stepper.setCurvatureExclusion(
                        static_cast<Eigen::Index>(climb_idx - 1) * dof_ex,
                        dof_ex);
                } else {
                    band_stepper.setCurvatureExclusion(-1, 0);
                }
            }
            const int ci_inner_idx =
                detail::selectOieClimbingImageIndex(ci_active, path);
            const bool ci_saddle_energy_certified =
                detail::hasTruePesSaddleEnergyCertificate(path, ci_inner_idx,
                                                          config.conv_tol);
            const detail::OieRelaxableForceMeasure force_measure =
                detail::measureOieRelaxableForces(path, ci_inner_idx,
                                                  fixed_image);
            max_inner = force_measure.max_force;
            // The exponential-metric band converges on the metric
            // residual its library reports (RgsaddleBandEngine::
            // metricResidual), not on the Euclidean perpendicular force,
            // which does not vanish on the metric's minimum energy path.
            if (use_rgsaddle) {
                if (const auto residual = rgsaddle_engine.metricResidual();
                    residual.has_value()) {
                    max_inner = *residual;
                }
            }
            relaxation_inner = detail::oieGpRelaxationForce(
                config, ci_active, max_inner, force_measure.climbing_force,
                ci_saddle_energy_certified);
            // The current climbing image supplies its own stopping margin.
            // A marker change or a smaller measured error releases that margin.
            effective_inner_conv_tol = base_inner_conv_tol;
            if (!preserve_evaluated && ci_active &&
                config.climbing_image_converged_only && ci_inner_idx > 0 &&
                ci_inner_idx < path.numImages() - 1) {
                const Image& image = path.image(ci_inner_idx);
                const int row =
                    detail::findRestorableObservationRow(training_obs, image);
                if (row >= 0) {
                    const Eigen::VectorXd measured =
                        training_obs.G.row(row).transpose();
                    const Eigen::VectorXd error = measured - image.gradient;
                    measured_force_margin.observe(ci_inner_idx,
                                                  path.forceMagnitude(measured),
                                                  path.forceMagnitude(error));
                }
                effective_inner_conv_tol = measured_force_margin.tolerance(
                    config, ci_inner_idx, effective_inner_conv_tol,
                    path.forceMagnitude(image.gradient));
            }
            if (std::isfinite(relaxation_inner))
                window_best_force =
                    std::min(window_best_force, relaxation_inner);
            return true;
        };
        auto refreshAllGpPath = [&]() {
            // The inner line search uses one differentiable GP surface.
            // Oracle observations constrain that surface and certify the
            // outer acquisition; mixing their forces into it changes the
            // objective whenever an image leaves a measured position.
            return refreshGpPath(/*preserve_evaluated=*/false);
        };
        // probeChainVariance dispatches per-image vs global GPs by
        // localEligible. The per-image path acquires an image
        // model lease that re-factorises K when the active model
        // owner changes. Inside the inner loop we call the probe
        // many times; alternating local/global owners triggers a
        // full Cholesky refactor per call (gdb trace on
        // 06_bicyclobutane tr6 outer 45: main thread spent the
        // dominant fraction of 4 hours in
        // updateModelWithFullData -> decomposeCovarianceMatrix
        // -> SexpatCF::ginput3 because each inner iter's variance
        // probe re-leased ~N image models). The force_global_only
        // override skips per-image leases: one acquireGlobalModel
        // lease covers all N images, so the inner-loop probe cost
        // collapses to a single K factorisation reuse per probe.
        // Used by the inner-loop unc-halt and trust-certifier
        // calls; the post-loop picker still calls with
        // force_global_only=false to retain the per-image GP
        // refinement for acquisition scoring.
        struct ChainObservationVarianceProbe {
            std::vector<ObservationVariance> per_image;
            std::vector<ObservationVariance> force_certification_per_image;
            std::pair<double, int> max_energy{0.0, 1};
            std::pair<double, int> max_gradient_trace{0.0, 1};
            double max_reported_variance_calibration = 1.0;
        };
        // A probe is a function of the band geometry, the training set and
        // the fitted posterior. Consecutive callers within one inner step
        // ask for the same geometry under the same model (the restricted
        // variance target and the proposal readiness), and each answer
        // costs a solve against every training row; the last answer is
        // returned again while its inputs stand.
        struct ChainVarianceMemo {
            bool force_global_only = false;
            Eigen::VectorXd positions;
            Eigen::Index training_rows = -1;
            std::uint64_t training_revision = 0;
            std::uint64_t factor_epoch = 0;
            ChainObservationVarianceProbe probe;
        };
        std::optional<ChainVarianceMemo> chain_variance_memo;
        auto probeChainObservationVariance = [&](bool force_global_only =
                                                     false) {
            const int n_im = path.numImages();
            const int dof = static_cast<int>(path.image(0).positions.size());
            Eigen::VectorXd memo_positions(static_cast<Eigen::Index>(n_im) *
                                           dof);
            for (int i = 0; i < n_im; ++i)
                memo_positions.segment(static_cast<Eigen::Index>(i) * dof,
                                       dof) = path.image(i).positions;
            const std::uint64_t memo_revision =
                session ? session->trainingRevision() : 0;
            if (chain_variance_memo &&
                chain_variance_memo->force_global_only == force_global_only &&
                chain_variance_memo->training_rows == training_obs.R.rows() &&
                chain_variance_memo->training_revision == memo_revision &&
                chain_variance_memo->factor_epoch == gp.factorEpoch() &&
                chain_variance_memo->positions.size() ==
                    memo_positions.size() &&
                chain_variance_memo->positions == memo_positions) {
                return chain_variance_memo->probe;
            }
            ChainObservationVarianceProbe result;
            result.per_image.assign(n_im, ObservationVariance{});
            result.force_certification_per_image.assign(n_im,
                                                        ObservationVariance{});
            for (auto& variance: result.per_image) {
                variance.gradient = Eigen::VectorXd::Zero(dof);
            }
            for (auto& variance: result.force_certification_per_image) {
                variance.gradient = Eigen::VectorXd::Zero(dof);
            }
            std::vector<char> local_required(n_im, 0);
            std::vector<char> global_required(n_im, 0);
            for (int i = 1; i < n_im - 1; ++i) {
                const bool eligible_local =
                    !force_global_only && localEligible(i);
                local_required[i] = eligible_local ? 1 : 0;
                global_required[i] = local_required[i] ? 0 : 1;
            }
            // Force certification must see the model that owns the
            // observation: global training rows only condition the global
            // GP. Local neighbourhood GPs can be eligible for prediction
            // without the current band geometry, which left force
            // residual at prior scale and deadlocked acquisition once
            // every image was "observed" globally.
            std::vector<char> global_for_force_cert = global_required;
            for (int i = 1; i < n_im - 1; ++i) {
                if (detail::findRestorableObservationRow(training_obs,
                                                         path.image(i)) >= 0) {
                    global_for_force_cert[i] = 1;
                }
            }
            // Query columns solve independently against one training factor.
            // A shared image contributes the same marginal variance to both
            // consumers, so their union requires only one global solve.
            const auto global_variances = detail::evaluateOieGlobalVariances(
                global_required, global_for_force_cert,
                computeGlobalObservationVariances);
            const double global_variance_calibration =
                gp.reportedVarianceCalibrationFactor();
            for (int i = 1; i < n_im - 1; ++i) {
                ObservationVariance variance = global_variances[i];
                double variance_calibration = global_variance_calibration;
                ObservationVariance force_cert_variance = variance;
                double force_cert_calibration = global_variance_calibration;
                const bool global_owns_geometry =
                    detail::findRestorableObservationRow(training_obs,
                                                         path.image(i)) >= 0;
                if (local_required[i]) {
                    gpr::Observation local_variance = makeProbe(i);
                    session->withImageModel(
                        i, [&](gpr::GaussianProcessRegression& local) {
                            local.calculateVarianceDispatched(local_variance);
                            variance_calibration =
                                local.reportedVarianceCalibrationFactor();
                        });
                    // Force cert stays on the global GP when that GP owns
                    // the geometry. Local variance is retained for
                    // acquisition/energy reporting only.
                    if (!global_owns_geometry) {
                        force_cert_calibration = variance_calibration;
                    }
                    variance = detail::jointObservationVariance(local_variance);
                    if (!global_owns_geometry) {
                        force_cert_variance = variance;
                    }
                }
                if (variance.gradient.size() != dof) {
                    throw std::logic_error(
                        "GP variance probe did not return every gradient "
                        "channel");
                }
                if (force_cert_variance.gradient.size() != dof) {
                    force_cert_variance = variance;
                    force_cert_calibration = variance_calibration;
                }
                if (measured_variance_calibration > 1.0) {
                    variance.energy *= measured_variance_calibration;
                    variance.gradient *= measured_variance_calibration;
                    force_cert_variance.energy *= measured_variance_calibration;
                    force_cert_variance.gradient *=
                        measured_variance_calibration;
                }
                result.per_image[i] = variance;
                result.force_certification_per_image[i] =
                    detail::jointForceCertificationVariance(
                        force_cert_variance, force_cert_calibration);
                result.max_reported_variance_calibration = std::max(
                    result.max_reported_variance_calibration,
                    std::max(variance_calibration, force_cert_calibration));
                const double energy_variance = result.per_image[i].energy;
                if (energy_variance > result.max_energy.first) {
                    result.max_energy = {energy_variance, i};
                }
                const double gradient_trace =
                    detail::observationGradientVarianceTrace(
                        result.force_certification_per_image[i]);
                if (gradient_trace > result.max_gradient_trace.first) {
                    result.max_gradient_trace = {gradient_trace, i};
                }
            }
            chain_variance_memo = ChainVarianceMemo{
                force_global_only,     std::move(memo_positions),
                training_obs.R.rows(), memo_revision,
                gp.factorEpoch(),      result};
            return result;
        };
        auto currentBandObservationMask = [&]() {
            std::vector<char> observed(path.numImages(), 0);
            for (int i = 1; i < path.numImages() - 1; ++i) {
                // An image is observed when a row sits at its exact
                // position, or when the session's resolution gate would
                // refuse to store one there (a row already lies within the
                // model's resolution floor). The second case is not
                // optional: the gate silently drops such purchases, so a
                // stencil that keeps demanding the row never sees it and
                // the outer loop spins without moving (HEAD Baker board:
                // every cell ran 1000 outers at arm=none).
                const bool exact = detail::findRestorableObservationRow(
                                       training_obs, path.image(i)) >= 0;
                const bool resolved =
                    session != nullptr &&
                    session->withinTrainingResolution(path.image(i).positions);
                observed[i] = (exact || resolved) ? 1 : 0;
            }
            return observed;
        };
        auto globalGpOwnsCurrentGeometry = [&](int image_idx) {
            if (image_idx <= 0 || image_idx >= path.numImages() - 1) {
                return false;
            }
            const EigenMatrix& assembled = gp.getRMatrix();
            const Eigen::Index dof = path.image(image_idx).positions.size();
            if (dof <= 0 || assembled.cols() != dof + 1 ||
                assembled.rows() <= 0 || assembled.rows() % (dof + 1) != 0) {
                return false;
            }
            const Eigen::Index ntrain = assembled.rows() / (dof + 1);
            constexpr double kPositionToleranceSquared = 1e-12;
            for (Eigen::Index row = 0; row < ntrain; ++row) {
                if ((assembled.row(row).head(dof) -
                     path.image(image_idx).positions.transpose())
                        .squaredNorm() <= kPositionToleranceSquared) {
                    return true;
                }
            }
            return false;
        };
        auto globalGpTrainingConfigurationCount = [&]() {
            const EigenMatrix& assembled = gp.getRMatrix();
            const Eigen::Index dof = path.image(0).positions.size();
            return dof > 0 && assembled.cols() == dof + 1 &&
                           assembled.rows() % (dof + 1) == 0
                       ? assembled.rows() / (dof + 1)
                       : Eigen::Index{-1};
        };
        const double uncertainty_threshold =
            detail::effectivePosteriorVarianceThreshold(
                config, std::optional<double>{
                            gp.getSexpAtCovarianceFunction().getMagnSigma2()});
        detail::NEBBandObjectiveGeodesicOptions geodesic_options;
        geodesic_options.enabled =
            config.sidpp_geodesic && config.geodesic_retraction;
        geodesic_options.n_atoms = config.n_atoms;
        geodesic_options.moving_atoms = config.moving_atoms;
        geodesic_options.internal_coordinates =
            detail::makeGeodesicInternalCoordinatesForPath(path, config);
        if (geodesic_options.internal_coordinates) {
            geodesic_options.internal_trust_per_primitive =
                detail::internalTrustFromPathSpacing(
                    path, *geodesic_options.internal_coordinates);
        }
        geodesic_options.min_distance_ratio_limit = config.trust_ratio_at_limit;
        geodesic_options.atomic_numbers = domain_atomic_numbers;
        geodesic_options.frozen_positions = config.frozen_positions;
        geodesic_options.frozen_atomic_numbers = config.frozen_atomic_numbers;
        geodesic_options.cell = config.cell;
        const int adjacent_mep_live_ci_idx =
            detail::selectOieClimbingImageIndex(ci_active, path);
        const bool adjacent_mep_recovery_active =
            adjacent_mep_recovery.activeFor(path, adjacent_mep_live_ci_idx);
        if (!adjacent_mep_recovery_active &&
            adjacent_mep_recovery.targetImage() > 0) {
            adjacent_mep_recovery.clear();
        }
        // An armed adjacent-MEP recovery probes where its target image
        // relaxes to on the surrogate and restores the path to its
        // source afterwards, so the whole interior relaxes during the
        // probe: a target relaxed jointly with its neighbours is the
        // MEP position the certificate asks about, and no image is
        // held still with an open force.
        std::vector<char> active_band_images;
        recovery_stencil_anchor.applyActiveImageMask(active_band_images,
                                                     path.numImages());
        detail::NEBBandObjective band_objective(
            path, refreshAllGpPath, std::move(geodesic_options), fixed_image,
            std::move(active_band_images));
        auto calculateBandActionPosteriorCovariance =
            [&](const Eigen::VectorXd& action_positions,
                EigenMatrix& posterior_covariance) {
                const Eigen::Index image_dof = band_objective.imageDof();
                if (image_dof <= 0 || action_positions.size() == 0 ||
                    action_positions.size() % image_dof != 0 ||
                    !action_positions.allFinite()) {
                    return false;
                }
                const Eigen::Index query_count =
                    action_positions.size() / image_dof;
                EigenMatrix query_positions(query_count, image_dof);
                for (Eigen::Index query = 0; query < query_count; ++query) {
                    query_positions.row(query) =
                        action_positions.segment(query * image_dof, image_dof)
                            .transpose();
                }
                if (session) session->ensureSingletonForGlobal();
                gp.calculateObservationPosteriorCovariance(
                    query_positions, posterior_covariance);
                const Eigen::Index expected_channels =
                    query_count * (image_dof + 1);
                return posterior_covariance.rows() == expected_channels &&
                       posterior_covariance.cols() == expected_channels &&
                       posterior_covariance.allFinite();
            };
        // A proposal remains valid while its source band is unchanged.
        // Its trial positions can lie off the band, and observing one trial
        // leaves the campaign live until every candidate is measured.
        // Acquisition selection advances to an unobserved candidate below.
        if (pending_fixed_point.active() &&
            (!detail::positionsCoincide(interiorPositionSignature(path),
                                        pending_fixed_point.source_signature) ||
             (pending_fixed_point.climbing_image > 0 &&
              pending_fixed_point.climbing_image !=
                  detail::activeClimbingMarkerIndex(path)))) {
            pending_fixed_point.clear();
        }
        detail::ProposalAcquisitionTarget rejected_proposal_acquisition =
            pending_fixed_point.acquisition;
        bool pending_band_action_waiting = false;
        bool pending_band_action_applied = false;
        if (pending_band_action.active()) {
            const Eigen::VectorXd source_positions =
                pending_band_action.sourcePositions();
            const Eigen::VectorXd trial_positions =
                pending_band_action.trialPositions();
            band_objective.setPositions(trial_positions);
            if (!band_objective.refresh(false)) {
                band_objective.setPositions(source_positions);
                (void)band_objective.refresh(false);
                pending_band_action.clear();
                pending_band_action_acquisition.clear();
            } else {
                const auto action_variance = probeChainObservationVariance(
                    /*force_global_only=*/true);
                const auto action_readiness =
                    detail::assessOieBandPosteriorReadiness(
                        action_variance.force_certification_per_image,
                        uncertainty_threshold,
                        detail::effectiveModelNoiseTolerance(config),
                        gp.getPhysicalTotalDiagonalRegularization(),
                        currentBandObservationMask());
                if (action_readiness.resolved()) {
                    pending_band_action.clear();
                    pending_band_action_acquisition.clear();
                    pending_band_action_applied = true;
                    band_stepper.reset();
                } else {
                    pending_band_action_acquisition.clear();
                    EigenMatrix action_covariance;
                    if (calculateBandActionPosteriorCovariance(
                            trial_positions, action_covariance)) {
                        pending_band_action_acquisition =
                            detail::selectOieBandActionAcquisition(
                                trial_positions, band_objective.imageDof(),
                                action_covariance, training_obs,
                                gp.getLikGaussian().getSigma2())
                                .target;
                    }
                    if (!pending_band_action_acquisition) {
                        const auto fallback = detail::decideOieInnerProposal(
                            action_readiness, trial_positions,
                            band_objective.imageDof(), training_obs);
                        pending_band_action_acquisition = fallback.acquisition;
                    }
                    band_objective.setPositions(source_positions);
                    (void)band_objective.refresh(false);
                    pending_band_action_waiting = true;
                }
            }
        }
        if (pending_band_action_acquisition) {
            rejected_proposal_acquisition = pending_band_action_acquisition;
        }
        const bool adjacent_mep_trial_pending =
            adjacent_mep_recovery_active &&
            adjacent_mep_recovery.hasPendingTrial();
        if (adjacent_mep_trial_pending) {
            rejected_proposal_acquisition.image_index =
                adjacent_mep_recovery.targetImage();
            rejected_proposal_acquisition.positions =
                adjacent_mep_recovery.pendingTrialPosition();
        }
        std::optional<ChainObservationVarianceProbe> pre_inner_variance_probe;
        std::optional<detail::OieBandPosteriorReadiness> pre_inner_readiness;
        Eigen::VectorXd pre_inner_variance_positions;
        int current_band_acquisition_image = -1;
        const bool classic_oie_relaxation =
            detail::usesClassicOieRelaxation(config.acquisition);
        const std::vector<char> pre_inner_current_observed =
            classic_oie_relaxation && !ci_active ? currentBandObservationMask()
                                                 : std::vector<char>{};
        const int pre_inner_ci_candidate_idx =
            classic_oie_relaxation && !ci_active
                ? path.highestEnergyImageIndex()
                : -1;
        const bool activation_stencil_pending =
            classic_oie_relaxation && !ci_active &&
            !detail::selectOieActivationTripletOracleTargets(
                 pre_inner_ci_candidate_idx, path.numImages(),
                 pre_inner_current_observed, pre_inner_current_observed,
                 /*posterior_energy_variance=*/{})
                 .empty();
        // The classic stencil only fires while some triplet member reads
        // unobserved. A fully observed band that no longer moves is a fixed
        // point it cannot leave, so the band posterior probe supplies the
        // variance-driven escape whenever the stencil has nothing pending.
        const bool classic_stencil_exhausted =
            classic_oie_relaxation && !activation_stencil_pending;
        if ((!classic_oie_relaxation || classic_stencil_exhausted) &&
            !pending_fixed_point.acquisition && !pending_band_action.active() &&
            fixed_point_applied_kind == FixedPointProposalKind::None &&
            !adjacent_mep_trial_pending && !frozen_sweep &&
            !transition_focal_handoff && !skip_next_inner_after_rejected_hook) {
            pre_inner_variance_probe = probeChainObservationVariance();
            pre_inner_variance_positions = band_objective.positions();
            pre_inner_readiness = detail::assessOieBandPosteriorReadiness(
                pre_inner_variance_probe->force_certification_per_image,
                uncertainty_threshold,
                detail::effectiveModelNoiseTolerance(config),
                gp.getPhysicalTotalDiagonalRegularization(),
                currentBandObservationMask());
            if (!pre_inner_readiness->force_resolved) {
                current_band_acquisition_image =
                    pre_inner_readiness->acquisition_image;
            }
        }
        const double inner_variance_tolerance =
            effective_inner_conv_tol * effective_inner_conv_tol;
        const Eigen::VectorXd inner_start_positions =
            band_objective.positions();
        auto flattenedPositionsTrustCertified =
            [&](const Eigen::VectorXd& positions) {
                const Eigen::Index image_dof = band_objective.imageDof();
                const Eigen::Index expected_size =
                    static_cast<Eigen::Index>(path.numImages() - 2) * image_dof;
                if (image_dof <= 0 || positions.size() != expected_size ||
                    !band_objective.stepAdmissible(inner_start_positions,
                                                   positions)) {
                    return false;
                }
                // Surrogate motion requires normalized energy covariance
                // of at least exp(-1/2) with a global training row. Both
                // components participate when the prior is a sum. The
                // posterior remains defined outside this motion region.
                // Real-surface queries use geometric trust instead, so
                // they can extend the region supported by observations.
                // The global model gives every image the same motion
                // policy despite changes in local neighbour subsets.
                // A selected measured radius additionally bounds motion in
                // the same neighbourhood used by the line projector.
                const auto& band_global_kernel =
                    gp.getSexpAtCovarianceFunction();
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    const Eigen::Index offset =
                        static_cast<Eigen::Index>(i - 1) * image_dof;
                    const gpr::Observation* trust_obs = &training_obs;
                    const gpr::TrustRadius* trust_model = &trust;
                    if (session && localEligible(i) &&
                        i < static_cast<int>(session->image_models.size())) {
                        const auto& image_obs =
                            session->image_models[i].observations();
                        if (image_obs.R.rows() > 0) {
                            image_trust.setTrainingData(image_obs.R);
                            trust_obs = &image_obs;
                            trust_model = &image_trust;
                        }
                    }
                    const std::optional<double> measured_radius =
                        config.use_drift_budget || config.rho_trust
                            ? std::optional<double>{trust_threshold}
                            : std::nullopt;
                    if (!detail::imageWithinSurrogateTrust(
                            positions.segment(offset, image_dof), atoms_config,
                            training_obs, band_global_kernel, *trust_obs,
                            *trust_model, measured_radius)) {
                        return false;
                    }
                }
                return true;
            };
        auto proposalTrustCertified = [&]() {
            return flattenedPositionsTrustCertified(band_objective.positions());
        };
        auto projectProposalToOuterTrust = [&](Eigen::VectorXd& positions) {
            const Eigen::Index image_dof = band_objective.imageDof();
            if (image_dof <= 0) return false;
            const int n_im = path.numImages();
            const Eigen::Index expected_size =
                static_cast<Eigen::Index>(n_im - 2) * image_dof;
            if (positions.size() != expected_size) return false;
            bool clipped = false;
            for (int i = 1; i < n_im - 1; ++i) {
                const Eigen::Index offset =
                    static_cast<Eigen::Index>(i - 1) * image_dof;
                Eigen::VectorXd image_positions =
                    positions.segment(offset, image_dof);
                const gpr::Observation* trust_obs = &training_obs;
                const gpr::TrustRadius* trust_model = &trust;
                if (session && localEligible(i) &&
                    i < static_cast<int>(session->image_models.size())) {
                    const auto& image_obs =
                        session->image_models[i].observations();
                    if (image_obs.R.rows() > 0) {
                        image_trust.setTrainingData(image_obs.R);
                        trust_obs = &image_obs;
                        trust_model = &image_trust;
                    }
                }
                if (trust_obs->R.rows() == 0) return false;
                if (detail::clipImageToOuterTrust(image_positions, *trust_obs,
                                                  *trust_model,
                                                  trust_threshold)) {
                    positions.segment(offset, image_dof) = image_positions;
                    clipped = true;
                }
            }
            return clipped;
        };
        const bool force_posterior_resolved =
            !pre_inner_readiness.has_value() ||
            pre_inner_readiness->force_resolved;
        const bool force_posterior_unresolved = !force_posterior_resolved;
        std::optional<detail::PsBaxActionProposal> pre_inner_psbax_action;
        // An unresolved current force posterior cannot drive a GP-mean
        // band step. PS-BAX supplies an informative off-chain target for
        // that blocked state. A resolved band advances first and samples
        // any action acquisition from its updated geometry below.
        if (config.acquisition == AcquisitionType::PSBAX && ci_active &&
            force_posterior_unresolved && pre_inner_readiness.has_value()) {
            if (session) session->ensureSingletonForGlobal();
            const std::uint64_t posterior_seed =
                (static_cast<std::uint64_t>(outer + 1 +
                                            config.acquisition_seed_offset)
                 << 32) ^
                static_cast<std::uint64_t>(path.numImages());
            detail::PsBaxActionProposal proposal =
                detail::proposePsBaxActionAcquisition(
                    path, gp, training_obs, config, posterior_seed,
                    projectProposalToOuterTrust,
                    flattenedPositionsTrustCertified);
            if (proposal.target) {
                pre_inner_psbax_action = std::move(proposal);
            }
        }
        const bool preempt_inner_for_psbax =
            pre_inner_psbax_action.has_value() &&
            detail::shouldPreemptOieInnerForPosteriorAction(
                config.acquisition, ci_active, force_posterior_resolved,
                pre_inner_psbax_action->target);
        double residual_band_force_pre_inner = 0.0;
        for (int i = 1; i < path.numImages() - 1; ++i) {
            const double f = path.nebForceMagnitude(i);
            if (std::isfinite(f) && f > residual_band_force_pre_inner) {
                residual_band_force_pre_inner = f;
            }
        }
        const double residual_tol_pre_inner =
            detail::effectiveModelNoiseTolerance(config);
        const bool residual_force_open_pre_inner =
            residual_tol_pre_inner > 0.0 &&
            residual_band_force_pre_inner > residual_tol_pre_inner;
        // Motion-first cadence: while the TRUE band residual force is
        // above the problem tolerance, trust-certified GP-mean steps
        // always run; the joint force-variance certificate only ranks
        // acquisition targets afterwards. The certificate resolves only
        // on a static fully re-observed band, so a motion veto
        // serializes one acquisition outer (plus an SCG refit) per
        // interior image for every band step and the wall budget dies
        // in the spin. Wrong-channel slides are the accept path's
        // responsibility (saddle-resolution certificate), not a reason
        // to freeze the band.
        const bool skip_inner_for_force_uncertainty =
            !residual_force_open_pre_inner &&
            detail::shouldSkipOieInnerForUnresolvedForcePosterior(
                force_posterior_resolved, current_band_acquisition_image);
        if (detail::releaseTrainedPendingAcquisition(
                pending_fixed_point.acquisition, training_obs,
                residual_force_open_pre_inner) &&
            config.verbose && log_rank == 0) {
            neb_log() << "[gp_oie] outer=" << outer
                      << " fixed-point: trained acquisition released while "
                         "the band force is open\n";
        }
        const bool skip_inner_for_pending_acquisition =
            detail::shouldSkipOieInnerForPendingAcquisition(
                pending_fixed_point.acquisition,
                fixed_point_applied_kind != FixedPointProposalKind::None,
                residual_force_open_pre_inner ? -1
                                              : current_band_acquisition_image,
                force_posterior_unresolved && !residual_force_open_pre_inner,
                activation_stencil_pending) ||
            pending_band_action_waiting || adjacent_mep_trial_pending ||
            preempt_inner_for_psbax || skip_inner_for_force_uncertainty;
        // Closed-form maximal certified step for the per-step trust
        // gate below: min over interior images of TrustRadius::
        // certifiedLineStep(from_image, to_image, trust_threshold),
        // mirroring how proposalTrustCertified/projectProposalToOuterTrust
        // iterate images and pick the per-image trust model. Replaces
        // the acceptTrustCertifiedProposal bisection (12 objective.
        // refresh + full-chain trust evaluations) with one closed-form
        // evaluation per image.
        auto certifiedOuterTrustStep =
            [&](const Eigen::VectorXd& from,
                const Eigen::VectorXd& to) -> double {
            const Eigen::Index image_dof = band_objective.imageDof();
            if (image_dof <= 0) return 0.0;
            const int n_im = path.numImages();
            const Eigen::Index expected_size =
                static_cast<Eigen::Index>(n_im - 2) * image_dof;
            if (from.size() != expected_size || to.size() != expected_size) {
                return 0.0;
            }
            double min_alpha = 1.0;
            for (int i = 1; i < n_im - 1; ++i) {
                const Eigen::Index offset =
                    static_cast<Eigen::Index>(i - 1) * image_dof;
                const Eigen::VectorXd from_image =
                    from.segment(offset, image_dof);
                const Eigen::VectorXd to_image = to.segment(offset, image_dof);
                const gpr::Observation* trust_obs = &training_obs;
                const gpr::TrustRadius* trust_model = &trust;
                if (session && localEligible(i) &&
                    i < static_cast<int>(session->image_models.size())) {
                    const auto& image_obs =
                        session->image_models[i].observations();
                    if (image_obs.R.rows() > 0) {
                        image_trust.setTrainingData(image_obs.R);
                        trust_obs = &image_obs;
                        trust_model = &image_trust;
                    }
                }
                if (trust_obs->R.rows() == 0) return 0.0;
                min_alpha = std::min(
                    min_alpha, trust_model->certifiedLineStep(
                                   from_image, to_image, trust_threshold));
            }
            return min_alpha;
        };
        // Nystrom-sketched H0 rebuild for the chain L-BFGS (Phase B
        // wiring). Builds the rank-k Nystrom approximation of the
        // chain Hessian via k Hessian-vector products on the
        // GP-mean band force. Cost per HvP: two refresh() calls
        // (each predicts GP-mean gradients at all chain images and
        // assembles NEB forces). No oracle calls -- the GP-mean is
        // already fitted to the chain's training set, so the HvP is
        // free of new force evaluations.
        //
        // FD-on-band-force estimate: H @ v = -(F(x + eps v) - F(x -
        // eps v)) / (2 eps), where F is the band NEB force. The
        // sign matches the L-BFGS two-loop's H0 application convention
        // (apply_H0 multiplies the q built from -force on entry).
        //
        // The sketch services every chain L-BFGS step inside this
        // outer's inner loop. Rebuild is amortised across all inner
        // steps; with k = 16 and 8-image Baker chains the total
        // HvP work is sub-millisecond per outer iter.
        if (!skip_inner_for_pending_acquisition && !transition_focal_handoff &&
            config.lbfgs_sketch_h0_rank > 0 &&
            band_objective.positions().size() > 0) {
            const Eigen::VectorXd x0_band = band_objective.positions();
            const double eps = config.lbfgs_sketch_h0_eps > 0.0
                                   ? config.lbfgs_sketch_h0_eps
                                   : 1e-3;
            auto hvp = [&band_objective, &x0_band,
                        eps](const Eigen::VectorXd& v) -> Eigen::VectorXd {
                band_objective.setPositions(
                    band_objective.stepPositions(x0_band, eps * v));
                band_objective.refresh(false);
                Eigen::VectorXd f_plus = band_objective.force();
                band_objective.setPositions(
                    band_objective.stepPositions(x0_band, -eps * v));
                band_objective.refresh(false);
                Eigen::VectorXd f_minus = band_objective.force();
                band_objective.setPositions(x0_band);
                band_objective.refresh(false);
                return -(f_plus - f_minus) / (2.0 * eps);
            };
            band_stepper.rebuildSketchedH0(hvp,
                                           static_cast<int>(x0_band.size()));
        }
        // Snapshot the chain positions at outer start; per-image
        // EMD from this snapshot to the current chain is the
        // cumulative drift signal. Break the inner loop when any
        // image's cumulative EMD exceeds trust_radius. This is the
        // EMD equivalent of Koistinen 2017's max-1d-log cumulative
        // stopping criterion, using the threshold already
        // calibrated for the EMD metric.
        const std::vector<Eigen::VectorXd> outer_start_image_positions = [&] {
            std::vector<Eigen::VectorXd> v(path.numImages());
            for (int i = 0; i < path.numImages(); ++i) {
                v[i] = path.image(i).positions;
            }
            return v;
        }();
        const Eigen::Index outer_start_ntrain = training_obs.R.rows();
        const long outer_start_oracle_calls =
            static_cast<long>(result.oracle_calls);
        // Set when the oracle refused this outer's acquisition (directly,
        // or at a geometry it refused before); a contact-floor rejection
        // is a geometric guard and does not set it.
        bool outer_oracle_refusal = false;
        std::string outer_oracle_refusal_text;
        gpr::TrustRadius drift_metric;
        drift_metric.setAtomsConfiguration(atoms_config);
        drift_metric.setDistanceMetric(config.trust_metric);
        std::vector<double> cumulative_inner_travel(path.numImages(), 0.0);
        // SWEEP regime skips the band relaxation: the band is frozen
        // at the GP-converged geometry and we only confirm remaining
        // un-evaluated images on the true PES. The `!frozen_sweep`
        // guard collapses the inner loop to a no-op (inner stays 0)
        // without moving any image, so the per-image `evaluated`
        // flags persist across sweep rounds.
        const char* inner_exit =
            config.max_inner_iter_gp > 0 ? "itercap" : "condition";
        // The surrogate's climbing force at the walk's endpoint, read when
        // the acquisition is planned: whether the walk proposed an
        // improvement on the best measured climb or was cut short.
        double walk_endpoint_gp_force =
            std::numeric_limits<double>::quiet_NaN();
        int accepted_inner_steps = pending_band_action_applied ? 1 : 0;
        int accepted_drift_priority_idx = -1;
        detail::ProposalAcquisitionTarget held_boundary_acquisition;
        int ei_acquisition_image = -1;
        detail::OieAcceptedDriftKind accepted_drift_kind =
            detail::OieAcceptedDriftKind::GeometricTrustBoundary;
        int drift_diagnostic_image = -1;
        double drift_diagnostic_distance =
            std::numeric_limits<double>::quiet_NaN();
        bool drift_diagnostic_radius = false;
        bool drift_diagnostic_cycle = false;
        bool drift_diagnostic_kernel = false;
        const bool skip_inner_after_rejected_hook =
            skip_next_inner_after_rejected_hook;
        skip_next_inner_after_rejected_hook = false;
        bool skip_inner_for_handoff = transition_focal_handoff;
        //
        // Do not early-exit on non-improving force: the NEB force
        // (spring + tangent projection) is non-conservative, so ||F||
        // is not a merit function. Inner budget remains the configured
        // cap; trust / drift bound unproductive motion.
        if (skip_inner_after_rejected_hook) {
            inner_exit = "hook_reject";
        }
        if (skip_inner_for_pending_acquisition) {
            inner_exit =
                pending_band_action_waiting          ? "psbax_action"
                : preempt_inner_for_psbax            ? "psbax_action"
                : current_band_acquisition_image > 0 ? "joint_acquisition"
                : activation_stencil_pending         ? "activation_acquisition"
                : skip_inner_for_force_uncertainty   ? "force_unresolved"
                : adjacent_mep_trial_pending         ? "mep_trial"
                : fixed_point_applied_kind ==
                        FixedPointProposalKind::Reparameterization
                    ? "reparam_apply"
                : fixed_point_applied_kind ==
                        FixedPointProposalKind::MeasuredChainSweep
                    ? "measured_chain_apply"
                : fixed_point_applied_kind ==
                        FixedPointProposalKind::MeasuredNebStep
                    ? "measured_step_apply"
                : fixed_point_applied_kind ==
                        FixedPointProposalKind::MeasuredNebStepRejected
                    ? "measured_step_reject"
                : fixed_point_applied_kind ==
                        FixedPointProposalKind::ReparameterizationRejected
                    ? "reparam_reject"
                    : "pending_acquisition";
        }
        if (frozen_sweep) {
            inner_exit = "sweep";
        }
        if (transition_focal_handoff) {
            inner_exit = "transition_handoff";
        } else if (!skip_inner_for_pending_acquisition &&
                   !skip_inner_after_rejected_hook && !frozen_sweep &&
                   !adjacent_mep_recovery_active &&
                   config.oie_inner_handoff_priority && ci_active) {
            const int handoff_ci_idx =
                detail::selectOieClimbingImageIndex(ci_active, path);
            if (handoff_ci_idx > 0 && handoff_ci_idx < path.numImages() - 1) {
                const double handoff_ci_force =
                    path.nebForceMagnitude(handoff_ci_idx);
                const bool current_chain_certificate =
                    session &&
                    session->hasCurrentChainCertificate(
                        handoff_ci_idx, path.image(handoff_ci_idx).positions);
                if (current_chain_certificate) {
                    const double handoff_threshold =
                        detail::effectivePosteriorVarianceThreshold(
                            config, std::optional<double>{
                                        gp.getSexpAtCovarianceFunction()
                                            .getMagnSigma2()});
                    const double handoff_chain_variance =
                        session->last_max_chain_energy_variance;
                    const bool planned_current_chain_or_ci = true;
                    skip_inner_for_handoff =
                        std::isfinite(handoff_chain_variance) &&
                        handoff_chain_variance >= 0.0 &&
                        config.oie_inner_handoff_priority(
                            path, handoff_ci_idx, outer, handoff_ci_force,
                            handoff_chain_variance, handoff_threshold,
                            current_chain_certificate,
                            planned_current_chain_or_ci, session);
                    if (skip_inner_for_handoff &&
                        handoff_bypass_oracle_calls ==
                            static_cast<long>(result.oracle_calls)) {
                        skip_inner_for_handoff = false;
                        if (config.verbose && log_rank == 0) {
                            neb_log() << "[handoff] outer=" << outer
                                      << " bypass withheld: no oracle call "
                                         "since the previous bypass"
                                      << std::endl;
                        }
                    } else if (skip_inner_for_handoff) {
                        handoff_bypass_oracle_calls =
                            static_cast<long>(result.oracle_calls);
                    }
                    if (skip_inner_for_handoff) inner_exit = "handoff";
                }
            }
        }
        // Without the anchored drift budget the inner loop loses
        // its distance-based stopping guarantee, and the NEB force
        // is non-conservative (surrogate limit cycles spin
        // forever, measured: 01_hcn hung its 5th outer for the
        // whole 300 s cell). A plain iteration bound restores
        // liveness without re-introducing a distance quantum.
        //
        // The bound is a liveness backstop, so it holds whether or not
        // the drift budget is carrying its distance-based stop. Making
        // it conditional on use_drift_budget left the default
        // configuration with NO bound at all -- iterationAllowedByLimit
        // reads a limit of zero as unbounded, and max_inner_iter_gp
        // defaults to zero -- which is exactly the case the comment
        // above says spins forever. Measured on Baker 02_hcch: one
        // outer took 1174 accepted inner steps and 114 s of the cell's
        // wall. A backstop that the mechanism it backs up can switch
        // off is not a backstop; when the budget does stop the loop
        // first this bound never binds, so keeping it costs nothing.
        // Liveness comes from Brent's cycle detection (doi:10.1007/bf01933190)
        // on the accepted band iterates instead of an iteration count: the
        // anchor is moved to the current iterate at every power of two
        // accepted steps, and an iterate that coincides with the anchor,
        // at the resolution the acquisition uses for one point, closes a
        // limit cycle of the non-conservative band force. A configured
        // inner limit remains an explicit user bound; zero is unbounded.
        const int effective_max_inner_iter = config.max_inner_iter_gp;
        // The same doubling windows also bound a quasi-cycle that never
        // returns to a point exactly: the relaxation force's running
        // minimum must improve within each window, the doubling trick of
        // online learning, so a stall is caught over a horizon that grows
        // with the relaxation instead of a fixed count.
        Eigen::VectorXd cycle_anchor;
        int cycle_anchor_step = 0;
        int cycle_power = 1;
        // The interior images outside the prediction kernel's support at
        // the last inner step; none of them can be predicted, so all of
        // them join this outer's oracle batch.
        std::vector<char> unsupported_images;
        window_best_force = std::numeric_limits<double>::infinity();
        window_best_force_before = std::numeric_limits<double>::infinity();
        const auto inner_phase_t0 = std::chrono::steady_clock::now();
        for (; detail::gpInnerIterationAllowed(inner, effective_max_inner_iter);
             ++inner) {
            if (skip_inner_for_pending_acquisition) break;
            if (skip_inner_for_handoff) break;
            if (skip_inner_after_rejected_hook) break;
            if (frozen_sweep) break;
            if (!band_objective.refresh(false)) {
                inner_exit = "refresh_fail";
                break;
            }
            if (detail::oieGpInnerForceConverged(
                    ci_active && config.climbing_image_converged_only,
                    relaxation_inner, max_inner, effective_inner_conv_tol,
                    chain_inner_conv_tol)) {
                inner_exit = "converged";
                break;
            }
            const Eigen::VectorXd accepted_positions =
                band_objective.positions();
            if (cycle_anchor.size() == accepted_positions.size() &&
                inner > cycle_anchor_step &&
                detail::positionsCoincide(accepted_positions, cycle_anchor)) {
                inner_exit = "cycle";
                break;
            }
            if (inner - cycle_anchor_step >= cycle_power) {
                // Progress is judged only over windows at least as long as
                // the stepper's memory: shorter than that the quasi-Newton
                // model is still being built and a rise in the force is
                // not a stall.
                if (cycle_power >= config.lbfgs_memory &&
                    !(window_best_force < window_best_force_before)) {
                    inner_exit = "cycle";
                    break;
                }
                window_best_force_before = window_best_force;
                window_best_force = std::numeric_limits<double>::infinity();
                cycle_anchor = accepted_positions;
                cycle_anchor_step = inner;
                cycle_power *= 2;
            }
            auto measured_inverse_curvature =
                adjacent_mep_recovery.takeMeasuredInverseCurvature();
            if (!band_stepper.step(band_objective, band_max_step,
                                   measured_inverse_curvature)) {
                inner_exit = "optimizer_stop";
                break;
            }
            if (!band_objective.refresh(false)) {
                inner_exit = "refresh_fail";
                break;
            }
            // A nonconservative NEB step need not decrease the force norm.
            // Its displacement is capped, and the geometric trust certifier
            // bounds extrapolation independently of residual monotonicity.
            const Eigen::VectorXd proposal_positions =
                band_objective.positions();
            // A proposal below the training-set coordinate resolution
            // cannot create a distinct oracle row or measurable band
            // progress. Return to acquisition instead of replaying the
            // same condition-driven relaxation map indefinitely.
            if (detail::shouldStopOieInnerAtCoordinateResolution(
                    accepted_positions, proposal_positions)) {
                band_objective.setPositions(accepted_positions);
                (void)band_objective.refresh(false);
                band_stepper.reset();
                // A surrogate-stationary band with an open force is a
                // point the model cannot move away from: measure the image
                // that carries the force where it stands, so the next
                // outer starts from a corrected surrogate rather than
                // replaying the same relaxation (irc 02_hcch triplet: 263
                // steps to the same point, 999 outers, force 0.71).
                if (!rejected_proposal_acquisition) {
                    const Eigen::Index image_dof = band_objective.imageDof();
                    int open_image = -1;
                    double open_force =
                        detail::effectiveModelNoiseTolerance(config);
                    for (int i = 1; i < path.numImages() - 1; ++i) {
                        const double f =
                            path.nebForce(i).lpNorm<Eigen::Infinity>();
                        if (std::isfinite(f) && f > open_force) {
                            open_force = f;
                            open_image = i;
                        }
                    }
                    if (open_image > 0 && image_dof > 0) {
                        const Eigen::VectorXd stationary_point =
                            accepted_positions.segment(
                                static_cast<Eigen::Index>(open_image - 1) *
                                    image_dof,
                                image_dof);
                        if (stationary_point.allFinite() &&
                            !detail::hasPosition(training_obs,
                                                 stationary_point)) {
                            rejected_proposal_acquisition.image_index =
                                open_image;
                            rejected_proposal_acquisition.positions =
                                stationary_point;
                        }
                    }
                }
                inner_exit = "stationary";
                break;
            }
            const Eigen::Index travel_image_dof = band_objective.imageDof();
            auto imageStepTravelRaw = [&](const Eigen::VectorXd& from,
                                          const Eigen::VectorXd& to) {
                std::vector<double> travel(path.numImages(), 0.0);
                if (travel_image_dof <= 0 || from.size() != to.size() ||
                    from.size() % travel_image_dof != 0) {
                    return travel;
                }
                const Eigen::Index interior_count =
                    from.size() / travel_image_dof;
                for (Eigen::Index j = 0; j < interior_count; ++j) {
                    EigenMatrix R_anchor(1, travel_image_dof);
                    R_anchor.row(0) =
                        from.segment(j * travel_image_dof, travel_image_dof)
                            .transpose();
                    drift_metric.setTrainingData(R_anchor);
                    const Eigen::VectorXd probe =
                        to.segment(j * travel_image_dof, travel_image_dof);
                    const double distance =
                        drift_metric.distanceToTraining(probe);
                    if (std::isfinite(distance) && distance >= 0.0)
                        travel[static_cast<std::size_t>(j + 1)] = distance;
                }
                return travel;
            };
            auto imageStepTravel = [&](const Eigen::VectorXd& from,
                                       const Eigen::VectorXd& to) {
                const auto drift_t0 = std::chrono::steady_clock::now();
                auto travel = imageStepTravelRaw(from, to);
                phase_drift_seconds +=
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - drift_t0)
                        .count();
                return travel;
            };
            const std::vector<double> proposed_step_travel =
                imageStepTravel(accepted_positions, proposal_positions);
            const bool cumulative_travel_break =
                detail::cumulativeTrustTravelExceeded(cumulative_inner_travel,
                                                      proposed_step_travel,
                                                      trust_threshold);
            double max_cumulative_drift = 0.0;
            int max_drift_image = -1;
            const auto drift_loop_t0 = std::chrono::steady_clock::now();
            for (int i = 1; i < path.numImages() - 1; ++i) {
                EigenMatrix R_anchor(1, outer_start_image_positions[i].size());
                R_anchor.row(0) = outer_start_image_positions[i].transpose();
                drift_metric.setTrainingData(R_anchor);
                const double d_i =
                    drift_metric.distanceToTraining(path.image(i).positions);
                if (std::isfinite(d_i) && d_i > max_cumulative_drift) {
                    max_cumulative_drift = d_i;
                    max_drift_image = i;
                }
            }
            phase_drift_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              drift_loop_t0)
                    .count();
            if (cumulative_travel_break) {
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    const double travel =
                        cumulative_inner_travel[i] + proposed_step_travel[i];
                    if (travel > max_cumulative_drift) {
                        max_cumulative_drift = travel;
                        max_drift_image = i;
                    }
                }
            }
            // The support policy bounds surrogate motion using normalized
            // prediction covariance, independently of the image count.
            // An unsupported image is held while a real-surface query
            // extends its local information. Its posterior remains
            // defined outside this motion region.
            int kernel_support_break_image = -1;
            std::vector<char> kernel_blocked_images(
                static_cast<std::size_t>(path.numImages()), 0);
            int kernel_blocked_count = 0;
            const int kernel_interior_count = std::max(0, path.numImages() - 2);
            if (training_obs.R.rows() > 0) {
                const auto& global_kernel = gp.getSexpAtCovarianceFunction();
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    const gpr::Observation* local_observations = nullptr;
                    const gpr::SexpatCF* local_kernel = nullptr;
                    if (session && localEligible(i) &&
                        i < static_cast<int>(session->image_models.size())) {
                        const auto& image_model = session->image_models[i];
                        if (const auto* local_gp = image_model.gp()) {
                            local_observations = &image_model.observations();
                            local_kernel =
                                &local_gp->getSexpAtCovarianceFunction();
                        }
                    }
                    if (!detail::imageWithinPredictionKernelSupport(
                            path.image(i).positions, atoms_config, training_obs,
                            global_kernel, local_observations, local_kernel)) {
                        if (kernel_support_break_image < 0) {
                            kernel_support_break_image = i;
                        }
                        kernel_blocked_images[static_cast<std::size_t>(i)] = 1;
                        ++kernel_blocked_count;
                        // The whole scan runs even when the band-wide stop
                        // is in force: the count decides whether any image
                        // is left that could relax, which the first
                        // blocking index alone cannot answer.
                        continue;
                    }
                }
            }
            unsupported_images = kernel_blocked_images;
            // Blocking images stop the band outright only under the
            // band-wide rule, or when no interior image is left that could
            // relax. Decided here because the drift bookkeeping below
            // rewrites max_drift_image on the strength of it.
            const bool kernel_blocks_everything =
                kernel_blocked_count > 0 &&
                kernel_blocked_count >= kernel_interior_count;
            const bool kernel_stops_band =
                kernel_support_break_image > 0 &&
                (config.kernel_support_freezes_band ||
                 kernel_blocks_everything);
            // A support-blocked image owns the boundary acquisition ahead
            // of ordinary geometric drift, so its missing observations
            // cannot be displaced by a supported image's longer motion.
            if (kernel_stops_band) {
                max_drift_image = kernel_support_break_image;
                max_cumulative_drift = trust_threshold;
            }
            // With the anchored budget retired
            // (use_drift_budget=false) the inner loop relaxes to
            // surrogate convergence bounded by distance-to-data:
            // the kernel-support bound and the per-step certifier
            // remain the only trust gates, so relaxation is no
            // longer quantized into drift-radius installments of
            // one oracle each.
            // Supported images keep relaxing while the held image retains
            // the boundary geometry needed to extend its prediction support.
            if (!kernel_stops_band && kernel_blocked_count > 0) {
                auto held_boundary = detail::holdOieUnsupportedImages(
                    band_objective, accepted_positions, kernel_blocked_images);
                if (held_boundary && accepted_drift_priority_idx < 0) {
                    accepted_drift_priority_idx = held_boundary.image_index;
                    accepted_drift_kind =
                        detail::OieAcceptedDriftKind::PredictionKernelBoundary;
                    const Eigen::Index dof = band_objective.imageDof();
                    const Eigen::Index offset =
                        static_cast<Eigen::Index>(held_boundary.image_index -
                                                  1) *
                        dof;
                    Eigen::VectorXd boundary_positions =
                        band_objective.positions();
                    boundary_positions.segment(offset, dof) =
                        held_boundary.positions;
                    (void)projectProposalToOuterTrust(boundary_positions);
                    held_boundary.positions =
                        boundary_positions.segment(offset, dof);
                    held_boundary_acquisition =
                        detail::prepareOieBoundaryAcquisition(
                            std::move(held_boundary), training_obs, trust,
                            trust_threshold);
                    if (held_boundary_acquisition) {
                        rejected_proposal_acquisition =
                            held_boundary_acquisition;
                    }
                }
                // The curvature history was built over a wider set of
                // moving images and no longer describes this subspace.
                band_stepper.reset();
                if (!band_objective.refresh(false)) {
                    inner_exit = "refresh_fail";
                    break;
                }
            }
            const bool drift_break =
                !config.eon_inner_mode &&
                ((config.use_drift_budget && trust_threshold > 0.0 &&
                  gpr::numerics::exceedsThreshold(max_cumulative_drift,
                                                  trust_threshold) &&
                  max_drift_image > 0) ||
                 (config.use_drift_budget && cumulative_travel_break) ||
                 kernel_stops_band);
            if (drift_break) {
                drift_diagnostic_image = max_drift_image;
                drift_diagnostic_distance = max_cumulative_drift;
                drift_diagnostic_radius =
                    gpr::numerics::exceedsThreshold(max_cumulative_drift,
                                                    trust_threshold) &&
                    max_drift_image > 0;
                drift_diagnostic_cycle = cumulative_travel_break;
                drift_diagnostic_kernel = kernel_stops_band;
                // Virtual conjugate constraint at the clip point: the
                // drifted image's live geometry is the furthest point
                // the band reached beyond internal trust, riding a GP
                // mean the certifier just rejected. Pin the posterior
                // toward the prior there so the next inner pass does
                // not re-launch the same extrapolation fantasy. The
                // retire radius keeps the pin clear of the boundary
                // oracle row that typically follows a drift break.
                if (config.use_virtual_observations && session &&
                    max_drift_image > 0 && training_obs.R.rows() > 0) {
                    const Eigen::VectorXd clip_positions =
                        path.image(max_drift_image).positions;
                    double nearest_real =
                        std::numeric_limits<double>::infinity();
                    for (Eigen::Index r = 0; r < training_obs.R.rows(); ++r) {
                        const double d =
                            (training_obs.R.row(r).transpose() - clip_positions)
                                .norm();
                        if (d < nearest_real) nearest_real = d;
                    }
                    const double retire_radius =
                        std::max(0.25 * nearest_real, 1e-3);
                    session->virtual_obs_noise_sigma2 =
                        config.virtual_obs_noise;
                    if (session->addVirtualObservation(clip_positions,
                                                       retire_radius)) {
                        session->refreshCovarianceCache();
                    }
                }
            }
            // The pre-inner joint certificate blocks motion only when an
            // unresolved force posterior has a new current-chain row to
            // acquire. Once that information is present, the EMD drift
            // certifier and per-step trust gate bound motion within the
            // surrogate's geometric support.
            Eigen::VectorXd rejected_certification_positions;
            // Per-step trust gate via proposalTrustCertified. The certifier
            // bisects toward the proposal and commits the largest
            // trust-certified step (or projects the band onto the trust
            // boundary), so the accepted band ADVANCES by a bounded step
            // every outer instead of reverting to the outer-start
            // geometry.
            //
            // Net displacement and accumulated travel both use the live
            // trust radius. The per-step certifier commits a bounded
            // advance before either signal ends the relaxation burst, so a
            // cycle cannot consume unbounded inner work and a drift stop
            // cannot roll the band back to its outer-start geometry.
            const auto cert_t0 = std::chrono::steady_clock::now();
            const bool certified =
                config.eon_inner_mode ||
                detail::acceptTrustCertifiedProposal(
                    band_objective, accepted_positions, proposalTrustCertified,
                    /*max_bisections=*/12, &rejected_certification_positions,
                    projectProposalToOuterTrust, [&]() {
                        return certifiedOuterTrustStep(accepted_positions,
                                                       proposal_positions);
                    });
            phase_cert_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              cert_t0)
                    .count();
            // Restricted-variance acquisition (qog0): probe the proposed
            // (geometrically certified) positions. An uncertified
            // unobserved image becomes an oracle target. This is not
            // AND-ed into proposalTrustCertified, so residual variance
            // on already-trained rows cannot freeze the inner loop.
            if (certified && !drift_break &&
                config.restricted_variance_acquisition) {
                const auto proposal_variance_probe =
                    probeChainObservationVariance(
                        /*force_global_only=*/true);
                std::vector<double> proposal_energy_var(path.numImages(), 0.0);
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    proposal_energy_var[i] =
                        proposal_variance_probe.per_image[i].energy;
                }
                const double noise_floor = gp.likelihoodNoiseVariance();
                detail::ProposalAcquisitionTarget restricted_var_target =
                    detail::selectRestrictedVarianceAcquisitionTarget(
                        band_objective.positions(), band_objective.imageDof(),
                        proposal_energy_var, noise_floor, training_obs);
                if (restricted_var_target) {
                    rejected_proposal_acquisition =
                        std::move(restricted_var_target);
                    band_objective.setPositions(accepted_positions);
                    (void)band_objective.refresh(false);
                    band_stepper.reset();
                    inner_exit = "restricted_var";
                    break;
                }
            }
            // While the live band force residual is still above problem
            // tolerance, commit trust-certified GP steps without the
            // posterior-readiness reject. Observed-row joint cert can
            // report joint_ready=1 at max_gp_F~7 (variance on unobserved
            // rows only); the posterior gate then rejects every step as
            // posterior_unresolved and F never moves (Baker 01/02 under
            // TPE). Classic MaxVariance already skips this gate.
            const double residual_tol_for_inner =
                detail::effectiveModelNoiseTolerance(config);
            // max_inner excludes an active fixed-image lease (the CI a
            // recovery lease pins), so a quiet band around an OPEN pinned
            // CI reads as residual-closed and the posterior gate
            // hard-stalls the inner loop. Fold the pinned image's own
            // force back into the residual probe; without a lease the
            // probe is unchanged.
            const double fixed_image_force =
                (fixed_image > 0 && fixed_image < path.numImages() - 1)
                    ? path.nebForceMagnitude(fixed_image)
                    : 0.0;
            const double residual_probe =
                std::max(max_inner, fixed_image_force);
            const bool residual_force_open =
                std::isfinite(residual_probe) && residual_tol_for_inner > 0.0 &&
                residual_probe > residual_tol_for_inner;
            if (certified && !drift_break && !classic_oie_relaxation &&
                !residual_force_open) {
                const Eigen::VectorXd trial_positions =
                    band_objective.positions();
                auto assessProposalReadiness = [&]() {
                    const auto proposal_variance =
                        probeChainObservationVariance(
                            /*force_global_only=*/true);
                    return detail::assessOieBandPosteriorReadiness(
                        proposal_variance.force_certification_per_image,
                        uncertainty_threshold,
                        detail::effectiveModelNoiseTolerance(config),
                        gp.getPhysicalTotalDiagonalRegularization(),
                        currentBandObservationMask());
                };
                const auto proposal_readiness = assessProposalReadiness();
                auto proposal_decision = detail::decideOieInnerProposal(
                    proposal_readiness, trial_positions,
                    band_objective.imageDof(), training_obs);
                if (!proposal_decision.accept) {
                    const bool accepted_posterior_segment =
                        detail::acceptPosteriorCertifiedProposal(
                            band_objective, accepted_positions, [&]() {
                                return assessProposalReadiness().resolved();
                            });
                    if (!accepted_posterior_segment) {
                        pending_band_action_acquisition.clear();
                        if (pending_band_action.stage(
                                config.acquisition, accepted_positions,
                                trial_positions, band_objective.imageDof())) {
                            EigenMatrix action_covariance;
                            if (calculateBandActionPosteriorCovariance(
                                    trial_positions, action_covariance)) {
                                pending_band_action_acquisition =
                                    detail::selectOieBandActionAcquisition(
                                        trial_positions,
                                        band_objective.imageDof(),
                                        action_covariance, training_obs,
                                        gp.getLikGaussian().getSigma2())
                                        .target;
                            }
                            if (!pending_band_action_acquisition) {
                                pending_band_action_acquisition =
                                    std::move(proposal_decision.acquisition);
                            }
                            if (pending_band_action_acquisition) {
                                rejected_proposal_acquisition =
                                    pending_band_action_acquisition;
                            }
                            band_objective.setPositions(accepted_positions);
                        } else {
                            // The step is trust-certified; the posterior
                            // readiness only names the image to measure.
                            // The band keeps the relaxation and that image
                            // is measured where it now sits: restoring the
                            // outer's start and measuring an off-band point
                            // replayed the same relaxation every outer
                            // (irc 03_h2co under EI: 1000 outers, one
                            // off-band call each, climbing image at 0.056).
                            pending_band_action.clear();
                            rejected_proposal_acquisition =
                                std::move(proposal_decision.acquisition);
                        }
                        (void)band_objective.refresh(false);
                        band_stepper.reset();
                        pending_band_action_waiting =
                            pending_band_action.active();
                        inner_exit = pending_band_action_acquisition
                                         ? "psbax_action"
                                         : "posterior_unresolved";
                        break;
                    }
                }
            }
            if (certified && !drift_break) {
                const std::vector<double> accepted_step_travel =
                    imageStepTravel(accepted_positions,
                                    band_objective.positions());
                for (std::size_t i = 0; i < cumulative_inner_travel.size();
                     ++i) {
                    cumulative_inner_travel[i] += accepted_step_travel[i];
                }
            }
            // Keep a bounded certified advance on a drift break so the next
            // outer starts from a band that has moved toward relaxation;
            // the advance is trust-certified by construction and cannot run
            // away. Reverting it is what stalled 08/20.
            const bool keep_certified_drift_advance =
                certified && drift_break && !config.eon_inner_mode;
            Eigen::VectorXd certified_drift_positions;
            if (keep_certified_drift_advance) {
                certified_drift_positions = band_objective.positions();
                accepted_drift_priority_idx =
                    detail::selectAcceptedDriftCurrentChainPriority(
                        certified, drift_break, max_drift_image,
                        path.numImages());
                if (drift_diagnostic_kernel && !drift_diagnostic_radius &&
                    !drift_diagnostic_cycle) {
                    accepted_drift_kind =
                        detail::OieAcceptedDriftKind::PredictionKernelBoundary;
                }
            }
            if (keep_certified_drift_advance &&
                !detail::shouldLatchRejectedProposalAcquisition(certified,
                                                                drift_break)) {
                // An initial drift stop can return a measured boundary
                // geometry. Its current-chain row needs no acquisition, so
                // retain a distinct proposal inside the same trust envelope
                // to extend the model. Kernel-support stops also acquire the
                // proposal when their boundary row is absent.
                if (accepted_inner_steps == 0 && max_drift_image > 0 &&
                    max_drift_image < path.numImages() - 1) {
                    const Eigen::Index drift_dof = band_objective.imageDof();
                    const Eigen::Index drift_offset =
                        static_cast<Eigen::Index>(max_drift_image - 1) *
                        drift_dof;
                    if (drift_dof > 0 &&
                        proposal_positions.size() >= drift_offset + drift_dof &&
                        (drift_diagnostic_kernel ||
                         detail::hasPosition(
                             training_obs,
                             path.image(max_drift_image).positions))) {
                        detail::ProposalAcquisitionTarget boundary_target;
                        boundary_target.image_index = max_drift_image;
                        boundary_target.positions =
                            proposal_positions.segment(drift_offset, drift_dof);
                        const Eigen::VectorXd raw_boundary_positions =
                            boundary_target.positions;
                        const gpr::Observation* boundary_observations =
                            &training_obs;
                        const gpr::TrustRadius* boundary_trust = &trust;
                        if (session && localEligible(max_drift_image) &&
                            max_drift_image <
                                static_cast<int>(
                                    session->image_models.size())) {
                            const auto& local_observations =
                                session->image_models[max_drift_image]
                                    .observations();
                            if (local_observations.R.rows() > 0) {
                                image_trust.setTrainingData(
                                    local_observations.R);
                                boundary_observations = &local_observations;
                                boundary_trust = &image_trust;
                            }
                        }
                        boundary_target = detail::prepareOieBoundaryAcquisition(
                            std::move(boundary_target), *boundary_observations,
                            *boundary_trust, trust_threshold);
                        if (boundary_target &&
                            !detail::hasPosition(training_obs,
                                                 boundary_target.positions)) {
                            rejected_proposal_acquisition =
                                std::move(boundary_target);
                        }
                        if (config.verbose && log_rank == 0) {
                            Eigen::VectorXd query_positions =
                                raw_boundary_positions;
                            const bool query_clipped =
                                detail::clipImageToOuterTrust(
                                    query_positions, *boundary_observations,
                                    *boundary_trust, trust_threshold);
                            double nearest_coordinates =
                                std::numeric_limits<double>::infinity();
                            double query_nearest_coordinates =
                                std::numeric_limits<double>::infinity();
                            for (Eigen::Index row = 0;
                                 row < training_obs.R.rows(); ++row) {
                                const Eigen::VectorXd measured =
                                    training_obs.R.row(row).transpose();
                                nearest_coordinates = std::min(
                                    nearest_coordinates,
                                    (raw_boundary_positions - measured).norm());
                                query_nearest_coordinates = std::min(
                                    query_nearest_coordinates,
                                    (query_positions - measured).norm());
                            }
                            neb_log()
                                << "[drift] outer=" << outer
                                << " boundary image=" << max_drift_image
                                << " staged="
                                << static_cast<bool>(
                                       rejected_proposal_acquisition)
                                << " raw_step="
                                << (raw_boundary_positions -
                                    accepted_positions.segment(drift_offset,
                                                               drift_dof))
                                       .norm()
                                << " certified_step="
                                << (path.image(max_drift_image).positions -
                                    accepted_positions.segment(drift_offset,
                                                               drift_dof))
                                       .norm()
                                << " raw_nearest=" << nearest_coordinates
                                << " raw_trust="
                                << boundary_trust->distanceToTraining(
                                       raw_boundary_positions)
                                << " clipped=" << query_clipped
                                << " query_nearest="
                                << query_nearest_coordinates << " query_trust="
                                << boundary_trust->distanceToTraining(
                                       query_positions)
                                << " query_local_duplicate="
                                << detail::hasPosition(*boundary_observations,
                                                       query_positions)
                                << " query_global_duplicate="
                                << detail::hasPosition(training_obs,
                                                       query_positions)
                                << " trust_radius=" << trust_threshold
                                << " trust_rows="
                                << boundary_observations->R.rows() << std::endl;
                        }
                    }
                }
                band_objective.setPositions(certified_drift_positions);
                (void)band_objective.refresh(false);
                band_stepper.reset();
                kept_certified_drift = true;
                inner_exit = "drift";
                break;
            }
            if (!certified || drift_break) {
                // drift_break: oracle the high-drift chain image
                // directly (the bisected certifier output is only
                // relevant when the per-step certifier rejected).
                const bool use_rejected_certification_positions =
                    !drift_break && rejected_certification_positions.size() ==
                                        proposal_positions.size();
                // Kernel-stuck stall: an image outside kernel support
                // breaks the inner loop at step zero and the trust
                // certifier vetoes even its downhill motion, so the
                // band cannot relax the image and its stale force
                // poisons the energy-max identity and the whole-band
                // gate. Acquire at the band's CURRENT geometry (the
                // stuck image's live position, a genuinely occupied
                // state, not a GP-mean proposal): its own measured
                // row restores kernel support and trust coverage
                // there, which re-enables motion on the next outer.
                const bool kernel_stuck_stall =
                    drift_break && drift_diagnostic_kernel &&
                    accepted_inner_steps == 0 && !certified;
                // The blocked image owns the outer's acquisition. While
                // it sits outside kernel support the whole band is
                // frozen, so a row anywhere else cannot change the
                // geometry: only support at the blocking image restores
                // motion. Publishing it as the accepted-drift priority
                // gives it precedence over the certificate arms, whose
                // targets are unreachable until the band can move
                // again.
                if (drift_break && drift_diagnostic_kernel &&
                    kernel_support_break_image > 0 &&
                    kernel_support_break_image < path.numImages() - 1) {
                    accepted_drift_priority_idx = kernel_support_break_image;
                    accepted_drift_kind =
                        detail::OieAcceptedDriftKind::PredictionKernelBoundary;
                }
                Eigen::VectorXd acquisition_positions =
                    kernel_stuck_stall ? accepted_positions
                    : use_rejected_certification_positions
                        ? rejected_certification_positions
                        : proposal_positions;
                // Acquisition rows share the surrogate's trust
                // contract: every training row comes from a
                // trust-certified position. Clip the rejected or
                // drifted proposal onto the outer trust envelope
                // before it can become an oracle target. An
                // unclipped proposal driven by a broken GP mean
                // can sit arbitrarily far outside the data
                // (overlapping atoms, keV-scale energies), and a
                // single such row is outside anything a
                // stationary kernel with one lengthscale can
                // represent: the hyperparameter fit flattens the
                // model (lengthscales at the bound, posterior ==
                // prior) and the outer loop spins without information gain.
                if (!kernel_stuck_stall) {
                    (void)projectProposalToOuterTrust(acquisition_positions);
                }
                std::vector<double> acquisition_per_image_var(path.numImages(),
                                                              0.0);
                std::vector<double> acquisition_energy_var(path.numImages(),
                                                           0.0);
                int acquisition_var_idx = drift_break ? max_drift_image : -1;
                {
                    band_objective.setPositions(acquisition_positions);
                    if (band_objective.refresh(false)) {
                        const auto acquisition_variance_probe =
                            probeChainObservationVariance(
                                /*force_global_only=*/true);
                        for (int i = 1; i < path.numImages() - 1; ++i) {
                            acquisition_energy_var[i] =
                                acquisition_variance_probe.per_image[i].energy;
                            acquisition_per_image_var[i] =
                                detail::observationGradientVarianceTrace(
                                    acquisition_variance_probe.per_image[i]);
                        }
                        if (detail::shouldProbeRejectedProposalVariance(
                                certified, drift_break)) {
                            acquisition_var_idx =
                                acquisition_variance_probe.max_gradient_trace
                                    .second;
                        }
                    }
                }
                const double acquisition_noise_floor =
                    config.restricted_variance_acquisition
                        ? std::max(0.0, gp.likelihoodNoiseVariance())
                        : std::max(0.0, gp.getSigma2());
                std::vector<char> proposal_eligible(path.numImages(), 0);
                std::vector<double> proposal_acquisition_score =
                    acquisition_per_image_var;
                const double variance_scale =
                    (inner_variance_tolerance > 0.0 &&
                     std::isfinite(inner_variance_tolerance))
                        ? inner_variance_tolerance
                        : 1.0;
                const Eigen::Index image_dof = band_objective.imageDof();
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    proposal_eligible[i] =
                        config.restricted_variance_acquisition
                            ? (!detail::posteriorVarianceWithinNoiseFloor(
                                   acquisition_energy_var[i],
                                   acquisition_noise_floor)
                                   ? 1
                                   : 0)
                            : (gpr::numerics::exceedsThreshold(
                                   detail::sanitizePosteriorVariance(
                                       acquisition_energy_var[i]),
                                   acquisition_noise_floor)
                                   ? 1
                                   : 0);
                    double variance_margin = detail::sanitizePosteriorVariance(
                                                 acquisition_per_image_var[i]) /
                                             variance_scale;
                    double trust_margin = 0.0;
                    const Eigen::Index offset =
                        static_cast<Eigen::Index>(i - 1) * image_dof;
                    if (image_dof > 0 &&
                        offset + image_dof <= acquisition_positions.size()) {
                        const Eigen::VectorXd proposal_image_positions =
                            acquisition_positions.segment(offset, image_dof);
                        const gpr::Observation* trust_obs = &training_obs;
                        const gpr::TrustRadius* trust_model = &trust;
                        if (session && localEligible(i) &&
                            i < static_cast<int>(
                                    session->image_models.size())) {
                            const auto& image_obs =
                                session->image_models[i].observations();
                            if (image_obs.R.rows() > 0) {
                                image_trust.setTrainingData(image_obs.R);
                                trust_obs = &image_obs;
                                trust_model = &image_trust;
                            }
                        }
                        if (trust_obs->R.rows() == 0) {
                            trust_margin =
                                std::numeric_limits<double>::infinity();
                        } else {
                            const double distance =
                                trust_model->distanceToTraining(
                                    proposal_image_positions);
                            if (std::isfinite(distance)) {
                                trust_margin = (trust_threshold > 0.0)
                                                   ? distance / trust_threshold
                                                   : distance;
                            }
                        }
                    }
                    proposal_acquisition_score[i] =
                        std::max(variance_margin, trust_margin);
                }
                detail::ProposalAcquisitionTarget inner_rejected_target;
                if (config.restricted_variance_acquisition) {
                    inner_rejected_target =
                        detail::selectRestrictedVarianceAcquisitionTarget(
                            acquisition_positions, band_objective.imageDof(),
                            acquisition_energy_var, acquisition_noise_floor,
                            training_obs);
                }
                if (!inner_rejected_target) {
                    inner_rejected_target =
                        detail::selectRejectedProposalAcquisitionTarget(
                            acquisition_positions, band_objective.imageDof(),
                            proposal_acquisition_score, proposal_eligible,
                            training_obs,
                            adjacent_mep_recovery_active
                                ? adjacent_mep_recovery.targetImage()
                                : acquisition_var_idx);
                }
                if (!rejected_proposal_acquisition) {
                    rejected_proposal_acquisition =
                        std::move(inner_rejected_target);
                }
                // A kernel-support break on the first step names the
                // image that blocks the band; the point just past its
                // boundary is the measurement, ahead of any score-ranked
                // target (plain 15_hocl: kernel break at image 8 every
                // outer, no target; irc 11_trans_butadiene ocineb: break
                // at image 12 while the score picked image 1 off-band for
                // 950 outers and 1053 calls).
                if (drift_break && drift_diagnostic_kernel &&
                    accepted_inner_steps == 0 && max_drift_image > 0 &&
                    max_drift_image < path.numImages() - 1) {
                    const Eigen::Index dof = band_objective.imageDof();
                    const Eigen::Index off =
                        static_cast<Eigen::Index>(max_drift_image - 1) * dof;
                    if (dof > 0 && proposal_positions.size() >= off + dof) {
                        const Eigen::VectorXd boundary_point =
                            proposal_positions.segment(off, dof);
                        if (boundary_point.allFinite() &&
                            !detail::hasPosition(training_obs,
                                                 boundary_point)) {
                            rejected_proposal_acquisition.image_index =
                                max_drift_image;
                            rejected_proposal_acquisition.positions =
                                boundary_point;
                        }
                    }
                }
                // A failed proposal remains outside the accepted band.
                band_objective.setPositions(accepted_positions);
                (void)band_objective.refresh(false);
                band_stepper.reset();
                inner_exit = drift_break ? "drift" : "trust_cert";
                break;
            }
            ++accepted_inner_steps;
            if (config.acquisition == AcquisitionType::ExpectedImprovement) {
                const std::vector<double> ei_energy_variance =
                    computeGlobalEnergyVariances();
                gpr::PhaseTimers::notePeak("after_variance");
                std::vector<double> ei_energy(
                    path.numImages(), std::numeric_limits<double>::quiet_NaN());
                std::vector<double> ei_var(path.numImages(), 0.0);
                std::vector<char> ei_eligible(path.numImages(), 0);
                const double ei_noise = std::max(0.0, gp.getSigma2());
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    ei_energy[i] = path.image(i).energy;
                    ei_var[i] = ei_energy_variance[static_cast<std::size_t>(i)];
                    ei_eligible[i] =
                        !detail::hasPosition(training_obs,
                                             path.image(i).positions) &&
                        gpr::numerics::exceedsThreshold(
                            detail::sanitizePosteriorVariance(ei_var[i]),
                            ei_noise);
                }
                const int ei_img = detail::selectExpectedImprovementImage(
                    ei_energy, ei_var, ei_eligible);
                double ei_score = 0.0;
                if (ei_img > 0 && ei_img < path.numImages() - 1) {
                    double mu_best = -std::numeric_limits<double>::infinity();
                    for (int i = 1; i < path.numImages() - 1; ++i) {
                        if (gpr::numerics::clearlyGreater(ei_energy[i],
                                                           mu_best)) {
                            mu_best = ei_energy[i];
                        }
                    }
                    ei_score = detail::expectedImprovementScore(
                        ei_energy[ei_img], mu_best,
                        std::sqrt(std::max(0.0, ei_var[ei_img])));
                }
                if (detail::shouldStopOieInnerForExpectedImprovement(
                        accepted_inner_steps, ei_img, ei_score,
                        uncertainty_threshold)) {
                    ei_acquisition_image = ei_img;
                    inner_exit = "ei";
                    break;
                }
            }
        }
        phase_inner_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          inner_phase_t0)
                .count();
        if (config.verbose && log_rank == 0) {
            // Inner-phase exit trace: what the surrogate relaxation saw
            // when it stopped, so a zero step or a stalled image is
            // attributable to the force it was handed, the images it was
            // allowed to move, or the engine state.
            const Eigen::VectorXd exit_force = band_objective.force();
            const auto& active = band_objective.activeImages();
            int inactive = 0;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                if (i < static_cast<int>(active.size()) && !active[i])
                    ++inactive;
            }
            int max_force_image = -1;
            double max_force = 0.0;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                const double f = path.nebForce(i).lpNorm<Eigen::Infinity>();
                if (std::isfinite(f) && f > max_force) {
                    max_force = f;
                    max_force_image = i;
                }
            }
            gpr::PhaseTimers::notePeak("after_inner");
            neb_log() << "[inner-exit] outer=" << outer
                      << " exit=" << inner_exit << " inner=" << inner
                      << " accepted=" << accepted_inner_steps << " force_inf="
                      << (exit_force.size() > 0
                              ? exit_force.lpNorm<Eigen::Infinity>()
                              : std::numeric_limits<double>::quiet_NaN())
                      << " max_force_image=" << max_force_image
                      << " max_force=" << max_force << " inactive=" << inactive
                      << " engine_iter=" << band_stepper.iteration()
                      << " max_step=" << band_max_step
                      << " drift_kernel=" << drift_diagnostic_kernel
                      << " drift_radius=" << drift_diagnostic_radius
                      << " drift_cycle=" << drift_diagnostic_cycle
                      << " drift_priority=" << accepted_drift_priority_idx
                      << " drift_kind=" << static_cast<int>(accepted_drift_kind)
                      << std::endl;
        }
        if (adjacent_mep_recovery_active && !held_boundary_acquisition &&
            !adjacent_mep_recovery.hasPendingTrial() &&
            adjacent_mep_recovery.stageTrial(path)) {
            rejected_proposal_acquisition.image_index =
                adjacent_mep_recovery.targetImage();
            rejected_proposal_acquisition.positions =
                adjacent_mep_recovery.pendingTrialPosition();
            // Only the target returns to its measured source while its
            // trial is measured; the rest of the interior keeps the
            // surrogate relaxation it just made, so a climbing image
            // that still carries force is not held still by the probe.
            (void)adjacent_mep_recovery.restoreTargetSource(path);
            accepted_drift_priority_idx = -1;
            inner_exit = "mep_trial";
        }
        // True-force anchor update: the anchor moves ONLY to a band
        // whose forces are oracle-measured at every interior image
        // and whose true max NEB force strictly beats the anchor's.
        // Surrogate claims never move it -- a GP-converged fixed
        // point on a wrong surface installed a collapsed band as the
        // anchor once (fast01 Baker 01), and GP-force reverts before
        // that anchored torn states. The frozen sweeps and full-band
        // confirmations produce exactly the fully-true states this
        // update consumes.
        const bool measured_anchor_improved_before_refit =
            updateMeasuredAnchor();
        // GP force on the band after the inner relaxation (MATLAB
        // normF_R_ae before the oracle eval). Captured here, before
        // the oracle + retrain perturbs the GP, so the freeze
        // decision tests the relaxed surrogate band rather than the
        // post-retrain jump. Stale (carried from the prior round)
        // during a frozen sweep, where the inner loop is skipped and
        // this value is not consulted.
        const double relaxed_gp_force = relaxation_inner;
        const bool retain_restart_snapshot =
            detail::shouldRetainOieRestartSnapshot(
                ci_active, inner_exit, accepted_inner_steps, relaxed_gp_force,
                measured_reparam_restart_protected);
        if (!ci_active && retain_restart_snapshot) {
            latest_equal_positions = snapshotPathPositions();
            have_latest_equal_positions = true;
        }
        if (ci_active && retain_restart_snapshot) {
            recordLatestClimbRestartSnapshot(
                detail::selectOieClimbingImageIndex(ci_active, path),
                std::strcmp(inner_exit, "drift") == 0);
        }

        // ---- Pick worst image, oracle-eval, retrain -----------------
        //
        // Compute per-image GP posterior variance, then derive
        // triplet-aggregated variance for the acquisition:
        //   var_triplet(i) = var(i-1) + var(i) + var(i+1)
        //   (endpoints contribute 0 since they are evaluated)
        // The Phase-1 picker chooses argmax var_triplet, which
        // sends the oracle to the image whose neighbourhood is
        // most uncertain rather than the single most-uncertain
        // point. Reduces "lonely spike" oracle waste: a tall
        // single-point variance with low-variance neighbours
        // is usually a numerical artefact; a triplet-wide
        // variance plateau is a genuine GP weakness.
        // max_chain_var (= max single-point variance) is still
        // used as the Phase-1/2 transition signal and unc-
        // convergence gate -- those criteria are about absolute
        // confidence, not relative.
        double max_chain_var = 0.0;
        int max_var_idx = 1;
        const int n_im = path.numImages();
        double selected_imspe_score = std::numeric_limits<double>::quiet_NaN();
        double imspe_chain_trace = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> per_image_var(n_im, 0.0);
        std::vector<double> per_image_gradient_var(n_im, 0.0);
        ChainObservationVarianceProbe variance_probe;
        const Eigen::VectorXd post_inner_variance_positions =
            band_objective.positions();
        const bool pre_inner_probe_matches_band =
            pre_inner_variance_probe.has_value() &&
            pre_inner_variance_positions.size() ==
                post_inner_variance_positions.size() &&
            (pre_inner_variance_positions.array() ==
             post_inner_variance_positions.array())
                .all();
        if (pre_inner_probe_matches_band) {
            variance_probe = std::move(*pre_inner_variance_probe);
        } else {
            variance_probe = probeChainObservationVariance();
        }
        // UA-NEB: give the band the surrogate's per-degree-of-freedom force
        // variance, so every computeNEBForces below removes the tangent
        // component in the Sigma^{-1} metric rather than the Euclidean one.
        //
        // Outside the branch above on purpose. Placed in the else arm it was
        // skipped on exactly the outers that reused the pre-inner probe, so
        // the metric applied on some iterations and not others; placed in the
        // inner acquisition block it was reachable only when that block ran,
        // and the run came out identical with the flag on.
        //
        // The metric is refreshed once per outer and held through the inner
        // relaxation while the band moves, so it is the uncertainty at the
        // start of the iteration rather than at the current geometry. That is
        // the same bargain a trust region makes, and it keeps the projection
        // off the inner loop's cost.
        if (config.uncertainty_aware_projection) {
            for (int ua = 1; ua < path.numImages() - 1; ++ua) {
                const Eigen::VectorXd& gvar =
                    variance_probe.per_image[static_cast<std::size_t>(ua)]
                        .gradient;
                if (gvar.size() == path.image(ua).positions.size()) {
                    path.setForceVariance(ua, gvar);
                }
            }
            path.computeNEBForces();
        }
        for (int i = 1; i < n_im - 1; ++i) {
            per_image_var[i] = variance_probe.per_image[i].energy;
            per_image_gradient_var[i] =
                detail::observationGradientVarianceTrace(
                    variance_probe.per_image[i]);
        }
        max_chain_var = variance_probe.max_energy.first;
        max_var_idx = variance_probe.max_energy.second;
        const std::vector<char> current_band_observed =
            currentBandObservationMask();
        const auto joint_readiness = detail::assessOieBandPosteriorReadiness(
            variance_probe.force_certification_per_image, uncertainty_threshold,
            detail::effectiveModelNoiseTolerance(config),
            gp.getPhysicalTotalDiagonalRegularization(), current_band_observed);
        const auto reported_joint_readiness =
            detail::assessOieBandPosteriorReadiness(
                variance_probe.per_image, uncertainty_threshold,
                detail::effectiveModelNoiseTolerance(config),
                gp.getPhysicalTotalDiagonalRegularization(),
                current_band_observed);
        auto imageLocalTrustDistance = [&](int image_idx,
                                           const Eigen::VectorXd& positions) {
            const gpr::Observation* trust_obs = &training_obs;
            const gpr::TrustRadius* trust_model = &trust;
            if (session && localEligible(image_idx) &&
                image_idx < static_cast<int>(session->image_models.size())) {
                const auto& image_obs =
                    session->image_models[image_idx].observations();
                if (image_obs.R.rows() > 0) {
                    image_trust.setTrainingData(image_obs.R);
                    trust_obs = &image_obs;
                    trust_model = &image_trust;
                }
            }
            if (detail::hasPosition(*trust_obs, positions)) return 0.0;
            if (trust_obs->R.rows() == 0 ||
                trust_obs->R.cols() != positions.size()) {
                return std::numeric_limits<double>::infinity();
            }
            return trust_model->distanceToTraining(positions);
        };
        auto candidatePosteriorVariance =
            [&](int image_idx, const Eigen::VectorXd& positions) {
                gpr::Observation probe;
                probe.R.resize(1, positions.size());
                probe.R.row(0) = positions.transpose();
                if (session) {
                    session->observationVarianceAtImage(image_idx, probe);
                } else {
                    gp.calculateVarianceDispatched(probe);
                }
                if (probe.E.rows() == 0 || probe.E.cols() == 0) {
                    return std::numeric_limits<double>::infinity();
                }
                const double variance = probe.E(0, 0);
                return variance >= 0.0 && std::isfinite(variance)
                           ? variance
                           : std::numeric_limits<double>::infinity();
            };
        auto fixedPointProposalSupport = [&]() {
            std::vector<detail::ReparametrizationSupportMetric> support = {
                {trust_threshold, imageLocalTrustDistance},
            };
            if (uncertainty_threshold > 0.0 &&
                std::isfinite(uncertainty_threshold)) {
                support.push_back(
                    {uncertainty_threshold, candidatePosteriorVariance});
            }
            return support;
        };
        auto selectFixedPointProposalTarget =
            [&](const std::vector<Eigen::VectorXd>& proposed_positions,
                int preferred_image, int climbing_image = -1) {
                const auto support = fixedPointProposalSupport();
                return detail::selectUnobservedBandProposalTarget(
                    proposed_positions, preferred_image, support,
                    [&](int i, const Eigen::VectorXd& positions) {
                        return (climbing_image > 0 &&
                                std::abs(i - climbing_image) > 1) ||
                               !oracleGeometryAdmissible(positions) ||
                               detail::hasPosition(training_obs, positions);
                    });
            };
        auto fixedPointTpePreferredImage = [&]() {
            if (config.acquisition != AcquisitionType::TPE) return -1;
            std::vector<double> energies(path.numImages(), 0.0);
            std::vector<double> force_norm(path.numImages(), 0.0);
            for (int i = 0; i < path.numImages(); ++i) {
                energies[static_cast<std::size_t>(i)] = path.image(i).energy;
                if (i > 0 && i < path.numImages() - 1) {
                    force_norm[static_cast<std::size_t>(i)] =
                        path.nebForceMagnitude(i);
                }
            }
            return oie::selectTpeOracleTarget(
                       energies, per_image_var, force_norm,
                       per_image_gradient_var,
                       outer + 1 + config.acquisition_seed_offset)
                .image_index;
        };
        if (pending_fixed_point.active()) {
            pending_fixed_point.acquisition = selectFixedPointProposalTarget(
                pending_fixed_point.candidate_positions,
                fixedPointTpePreferredImage(),
                pending_fixed_point.climbing_image);
            // An empty fixed-point selection must not erase a target the
            // inner phase staged (the support-boundary point): that is
            // the new information the campaign is looking for.
            if (pending_fixed_point.acquisition ||
                !rejected_proposal_acquisition) {
                rejected_proposal_acquisition = pending_fixed_point.acquisition;
            }
            if (config.verbose && log_rank == 0) {
                neb_log() << "[fixed-point] outer=" << outer << " selection="
                          << pending_fixed_point.acquisition.image_index
                          << " rejected_target="
                          << rejected_proposal_acquisition.image_index
                          << std::endl;
            }
        }
        const bool variance_exceeded = classic_oie_relaxation
                                           ? !joint_readiness.force_resolved
                                           : !joint_readiness.resolved();
        {
            // Phase 1 acquisition dispatch. config.acquisition
            // picks the interior image to oracle next:
            // MaxVariance scores per-image force variance;
            // IMSPE scores the joint-observation force-trace
            // reduction from calculateObservationPosteriorCovariance;
            // EI scores (mu - mu_best) Phi(z) + sigma phi(z);
            // unresolved PSBAX uses the joint-readiness deficit;
            // every other arm uses UCB, F_NEB + kappa * sigma_F
            // on the image triplet (tangent/spring stencil).
            std::vector<double> acquisition_score(
                n_im, -std::numeric_limits<double>::infinity());
            std::vector<char> acquisition_eligible(n_im, 0);
            std::vector<Eigen::VectorXd> acquisition_positions(n_im);
            for (int i = 1; i < n_im - 1; ++i) {
                acquisition_eligible[i] = 1;
                acquisition_positions[i] = path.image(i).positions;
            }
            double best_score = -std::numeric_limits<double>::infinity();
            const double kappa = config.ucb_kappa;
            const double sigma_n_sq =
                std::max(0.0, gp.getLikGaussian().getSigma2());
            if (config.acquisition == AcquisitionType::PSBAX &&
                !joint_readiness.resolved()) {
                acquisition_score = joint_readiness.per_image_deficit;
                max_var_idx = joint_readiness.acquisition_image;
            } else if (config.acquisition == AcquisitionType::MaxVariance) {
                for (int i = 1; i < n_im - 1; ++i) {
                    const double score = per_image_gradient_var[i];
                    acquisition_score[i] = score;
                    if (gpr::numerics::clearlyGreater(score, best_score)) {
                        best_score = score;
                        max_var_idx = i;
                    }
                }
            } else if (config.acquisition == AcquisitionType::IMSPE) {
                // Exact joint-observation IMSPE acquisition. One oracle
                // call conditions every energy and Cartesian-gradient
                // channel at its geometry. The score is the force-trace
                // reduction from that complete D+1 conditioning block
                // over the complete interior-band force posterior.
                EigenMatrix chain_pos(n_im - 2, path.image(0).positions.size());
                for (int i = 1; i < n_im - 1; ++i) {
                    chain_pos.row(i - 1) = path.image(i).positions.transpose();
                }
                // Per-image probes earlier this outer iter may have
                // switched the DistributedState's active model away
                // from the global GP, leaving its distributed
                // Cholesky L at 0x0 (cholesky_distributed pitfall,
                // see reference_scalapack_state_pitfalls). Refresh
                // the global cache before the IMSPE posterior
                // covariance solve to avoid the cache-miss abort.
                if (session) {
                    session->ensureSingletonForGlobal();
                }
                EigenMatrix K_post;
                gp.calculateObservationPosteriorCovariance(chain_pos, K_post);
                std::vector<Eigen::Index> target_queries(
                    static_cast<std::size_t>(chain_pos.rows()));
                std::iota(target_queries.begin(), target_queries.end(),
                          Eigen::Index{0});
                for (int i = 1; i < n_im - 1; ++i) {
                    const Eigen::Index ki = i - 1;
                    const auto reduction =
                        gpr::jointObservationForceVarianceReduction(
                            K_post, chain_pos.rows(), chain_pos.cols(), ki,
                            target_queries, sigma_n_sq);
                    if (!reduction) {
                        continue;
                    }
                    imspe_chain_trace = reduction->target_variance;
                    const double score = reduction->variance_reduction;
                    acquisition_score[i] = score;
                    if (gpr::numerics::clearlyGreater(score, best_score)) {
                        best_score = score;
                        max_var_idx = i;
                    }
                }
            } else if (config.acquisition ==
                       AcquisitionType::ExpectedImprovement) {
                // EI(i) = (mu_i - mu_best) * Phi(z_i)
                //         + sigma_i * phi(z_i)
                // z_i = (mu_i - mu_best) / sigma_i.
                // mu_i = path.image(i).energy (post-inner-relax GP
                // posterior mean); mu_best = max over chain.
                double mu_best = -std::numeric_limits<double>::infinity();
                for (int i = 1; i < n_im - 1; ++i) {
                    if (gpr::numerics::clearlyGreater(path.image(i).energy,
                                                       mu_best))
                        mu_best = path.image(i).energy;
                }
                for (int i = 1; i < n_im - 1; ++i) {
                    const double mu = path.image(i).energy;
                    const double sigma =
                        std::sqrt(std::max(0.0, per_image_var[i]));
                    const double score =
                        detail::expectedImprovementScore(mu, mu_best, sigma);
                    acquisition_score[i] = score;
                    if (gpr::numerics::clearlyGreater(score, best_score)) {
                        best_score = score;
                        max_var_idx = i;
                    }
                }
            } else {
                // Default UCB: F_NEB(i) + kappa * sigma_F,triplet(i).
                // The exploitation term is a force (eV/A), so the
                // exploration term must be a FORCE standard deviation;
                // adding sqrt(energy variance) (eV) mixed dimensions
                // and mis-weighted exploration by the energy scale.
                for (int i = 1; i < n_im - 1; ++i) {
                    const double v_minus =
                        (i - 1 >= 1) ? per_image_gradient_var[i - 1] : 0.0;
                    const double v_plus = (i + 1 <= n_im - 2)
                                              ? per_image_gradient_var[i + 1]
                                              : 0.0;
                    const double v_triplet =
                        per_image_gradient_var[i] + v_minus + v_plus;
                    const double f_neb = path.nebForceMagnitude(i);
                    const double score =
                        f_neb + kappa * std::sqrt(std::max(0.0, v_triplet));
                    acquisition_score[i] = score;
                    if (gpr::numerics::clearlyGreater(score, best_score)) {
                        best_score = score;
                        max_var_idx = i;
                    }
                }
            }
            if (variance_exceeded && max_var_idx <= 0 &&
                config.acquisition != AcquisitionType::PSBAX) {
                max_var_idx = variance_probe.max_energy.second;
            }
            max_var_idx = detail::selectUnobservedAcquisitionIndex(
                acquisition_score, acquisition_eligible, acquisition_positions,
                training_obs, max_var_idx);
            if (config.acquisition == AcquisitionType::IMSPE &&
                max_var_idx > 0 && max_var_idx < n_im) {
                selected_imspe_score = acquisition_score[max_var_idx];
            }
        }
        // Phase 1 -> Phase 2 (CI activation): before activation the
        // GP-energy maximum is the CI candidate. During active CI
        // refinement, a candidate image must posterior-dominate the
        // latched arm before it becomes the climbing image.
        // The climbing-image candidate is the GP posterior-mean energy
        // maximum: the predicted saddle image. The acquisition
        // confirms it on the true PES every outer iteration; once
        // confirmed it enters the evaluated set and the climbing
        // marker (highest evaluated energy) climbs it. Keeping the
        // candidate on the predicted peak (rather than on the
        // evaluated-energy marker) is what feeds the saddle estimate
        // into the oracle data on a flat saddle region, where the
        // marker would otherwise lag in a lower-energy evaluated
        // image and the peak would stay confidently predicted but
        // never confirmed.
        // The candidate is the strict local maximum. A higher shoulder
        // that is not strict would move the climb off the seeded
        // coordinate and add oracle calls on a band that had already
        // settled. highestEnergyImageIndex remains the global maximum.
        const int prev_ci = [&]() {
            for (int i = 1; i < path.numImages() - 1; ++i) {
                if (path.image(i).is_climbing) return i;
            }
            return -1;
        }();
        // An image held at its measured source by the adjacent-MEP recovery
        // carries a measured perpendicular force above the climbing image's
        // residual (the recovery's arming condition): it lies off the MEP,
        // so its energy includes the perpendicular excess and is no
        // estimate of a higher point on the path. It cannot be the climbing
        // candidate until its trial moves it. 19_hnccs: image 15 held at
        // 6 eV/A outranked the climbing image by 0.01 eV, took the marker
        // through a handover stencil, and the measurement of its trial was
        // displaced by handovers 14 -> 15 -> 13 -> 14 for 12 outers.
        const int ci_candidate_idx = [&]() {
            if (!(ci_active && prev_ci > 0))
                return path.highestLocalMaximumImageIndex();
            const int candidate =
                path.highestLocalMaximumImageIndexPreferring(prev_ci);
            const bool candidate_held_off_path =
                candidate != prev_ci &&
                adjacent_mep_recovery.targetImage() == candidate &&
                adjacent_mep_recovery.ciIndex() == prev_ci;
            return candidate_held_off_path ? prev_ci : candidate;
        }();
        const double ci_candidate_gp_force =
            (ci_candidate_idx > 0 && ci_candidate_idx < path.numImages() - 1)
                ? path.nebForceMagnitude(ci_candidate_idx)
                : std::numeric_limits<double>::infinity();
        std::vector<char> image_evaluated(path.numImages(), 0);
        std::vector<char> image_observed_current(path.numImages(), 0);
        std::vector<char> image_posterior_certified_current(path.numImages(),
                                                            0);
        const detail::OieClimbingEnergyChange climb_change =
            [&](const NEBPath& band, int image_idx) {
                return session ? detail::oieClimbingStepEnergyChange(
                                     band, image_idx, *session,
                                     !gpr::geometry::cellIsMicLattice(
                                         atoms_config.cell),
                                     band_max_step)
                               : std::numeric_limits<double>::quiet_NaN();
            };
        auto current_observation_state =
            detail::restoreOieCurrentObservationsAndMarker(
                training_obs, path, ci_active, ci_candidate_idx,
                certified_ci_idx_at_outer_start, per_image_var,
                config.ucb_kappa, uncertainty_threshold, image_observed_current,
                image_evaluated,
                /*require_true_handover_certificate=*/true,
                protected_oie_ci_idx, climb_change);
        std::vector<char> image_acquisition_unavailable(path.numImages(), 0);
        for (int i = 1; i < path.numImages() - 1; ++i) {
            image_acquisition_unavailable[i] =
                oracleGeometryRefused(path.image(i).positions);
        }
        int ci_idx = current_observation_state.ci_idx;
        if (protected_oie_ci_idx < 1 && session &&
            detail::activateOracleTransitionFocalClimbingImage(
                config, path, *session, outer)) {
            ci_active = true;
            ci_idx = config.oracle_transition_focal_image;
        }
        if (session) {
            // Whole-chain max energy variance for MMF noise-floor
            // exhaustion. Do NOT restrict to unobserved images: when
            // every interior is observed, selectable_max was 0 and
            // falsely certified noise-floor exhaustion every outer
            // (Baker 01 arm=none freeze: 16+ identical MMF rejects).
            double chain_max = 0.0;
            bool any_var = false;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                if (i >= static_cast<int>(per_image_var.size())) break;
                const double v =
                    detail::sanitizePosteriorVariance(per_image_var[i]);
                if (!std::isfinite(v) || v < 0.0) continue;
                any_var = true;
                chain_max = std::max(chain_max, v);
            }
            session->last_max_chain_energy_variance =
                any_var ? chain_max : std::numeric_limits<double>::quiet_NaN();
        }
        const double current_true_activation_force =
            detail::oieCurrentTrueForceCertificate(path, image_evaluated,
                                                   image_observed_current);
        const double ci_candidate_variance =
            ci_candidate_idx >= 0 &&
                    ci_candidate_idx < static_cast<int>(per_image_var.size())
                ? per_image_var[ci_candidate_idx]
                : std::numeric_limits<double>::infinity();
        const bool ci_band_force_gate_ready =
            ci_active ||
            detail::shouldActivateClimbingImage(
                config, /*ci_active=*/false, outer, relaxation_inner,
                f0_baseline, ci_candidate_variance);
        const auto activation_state = detail::updateOieClimbingImageActivation(
            config, path, ci_active, per_image_var, config.ucb_kappa,
            uncertainty_threshold,
            protected_oie_ci_idx > 0   ? protected_oie_ci_idx
            : transition_focal_handoff ? config.oracle_transition_focal_image
                                       : -1,
            ci_band_force_gate_ready);
        ci_active = activation_state.ci_active;
        ci_idx = activation_state.ci_idx;

        // Acquisition. worst_idx is chosen from the frozen sweep,
        // trust-certified rejected proposal, or Phase-1 acquisition
        // target.
        // Three-phase acquisition dispatch. Phase 1 (exploration):
        // pick argmax IMSPE score (the image whose oracle evaluation
        // maximally reduces summed chain posterior variance, R&W
        // sec. 5.4.2 via joint observation covariance). Phase 2
        // (climbing image): oracle the highest-energy image to drive
        // saddle convergence. Phase 3 (dimer): handed off via
        // outer_iter_hook once the dimer reports converged.
        //
        // Per-image local GPs inside refreshGpPath deliver inner-loop
        // prediction; predictAtImage falls back to the global GP when
        // an image has fewer than min_per_image_n_train neighborhood
        // rows. EMD k-nearest neighbourhood keeps each bead's
        // training set close to evaluated points, preventing
        // extrapolation.
        // Canonical OIE acquisition (Koistinen 2017 / Koistinen 2019
        // atomic_GP_NEB_OIE.m; Garrido-Torres 2019 CatLearn AcqUME).
        // One oracle evaluation per outer iteration. The image chosen
        // depends on the regime:
        //
        //   EXPLORE: the acquisition pick max_var_idx (max posterior
        //   energy variance for the MaxVar baseline; the IMSPE / EI /
        //   UCB score when those opt-in modes are selected). The inner
        //   relaxation has just moved every image, so every image is
        //   un-evaluated and max_var_idx is the right target.
        //
        //   SWEEP: confirm remaining un-evaluated images on the true
        //   PES. The climbing image goes first (Koistinen eval_next_CI
        //   override) so the saddle is checked before its neighbours;
        //   then descending posterior energy variance over images that
        //   still lack a true evaluation at their current geometry.
        //
        // The oracle-data mask spreads the oracle across the chain. In
        // sweep mode, every CI image is confirmed on the true PES while
        // ordinary images either carry a true gradient or satisfy the
        // same scale-free force/variance certificate used by the selector.
        int secondary_idx = -1;  // canonical OIE: one oracle per round
        for (int i = 0; i < path.numImages(); ++i) {
            const double variance =
                i < static_cast<int>(per_image_var.size())
                    ? per_image_var[i]
                    : std::numeric_limits<double>::infinity();
            const double force = (i > 0 && i < path.numImages() - 1)
                                     ? path.nebForceMagnitude(i)
                                     : std::numeric_limits<double>::infinity();
            if (detail::posteriorCertifiesCurrentImage(
                    ci_active, ci_idx, i, force, variance,
                    uncertainty_threshold, config.conv_tol)) {
                image_posterior_certified_current[i] = 1;
            }
            // Publish the posterior variance onto the image so the OCINEB
            // dimer-handover gate can read the GP's confidence at the
            // climbing image directly (replaces an iteration counter).
            path.image(i).posterior_variance = variance;
        }
        path.setPosteriorVarianceThreshold(uncertainty_threshold);
        // Anchor the activation/CI-handoff oracle on the CI candidate (the
        // energy-peak triplet whose peak-1/peak/peak+1 images gate climbing
        // image activation). The activation triplet must keep oracling this
        // triplet so the peak variance drops and the peak becomes
        // posterior-confident; diverting it to the acquisition pick is
        // self-reinforcing and starves CI activation on the systems that
        // converge via CI.
        // Same observation predicate as the pre-inner stencil gate
        // (currentBandObservationMask: a stored row at this exact position,
        // or a position the session's resolution gate would refuse to
        // store). The per-image evaluated/observed flags can disagree with
        // it (a flag survives a GP-side refresh; the mask does not), and a
        // gate that blocks the inner loop on one predicate while the selector
        // buys on another has no fixed point (ioykB 09_parentdielsalder:
        // 300 outers at arm=none, calls frozen at 16).
        const std::vector<char> activation_observation_mask =
            !ci_active ? currentBandObservationMask() : std::vector<char>{};
        const auto ci_activation_triplet_targets =
            !ci_active ? detail::selectOieActivationTripletOracleTargets(
                             ci_candidate_idx, path.numImages(),
                             activation_observation_mask,
                             activation_observation_mask, per_image_var)
                       : std::vector<int>{};
        const int ci_activation_triplet_idx =
            ci_activation_triplet_targets.empty()
                ? -1
                : ci_activation_triplet_targets.front();
        // The activation stencil is binding: while a triplet member reads
        // unobserved the inner relaxation is skipped
        // (activation_stencil_pending
        // -> shouldSkipOieInnerForPendingAcquisition), so the only action that
        // changes the outer state is to buy that member. The eOn-style
        // activation-force rule alone left the selector at -1 whenever the
        // stencil was pending but the force rule was quiet, and the outer map
        // became the identity (HEAD Baker board: every cell spent 1000 outers
        // at arm=none with zero oracle calls). Buying the stencil member
        // terminates: each purchase converts one unobserved member to observed,
        // and a triplet has three.
        const bool ci_activation_stencil_needs_oracle =
            !ci_active && ci_activation_triplet_idx > 0;
        const bool ci_activation_needs_oracle =
            ci_activation_stencil_needs_oracle ||
            detail::shouldSampleCurrentChainForCiActivation(
                config, ci_active, outer, current_true_activation_force,
                f0_baseline);
        const int ci_activation_priority_idx = [&]() {
            if (ci_activation_triplet_idx > 0) return ci_activation_triplet_idx;
            // Without a predicted barrier, the energy maximum can be an
            // arbitrary image on a flat prior. Acquire information about
            // the path before giving that image the climbing priority.
            if (!ci_active && ci_candidate_idx > 0 &&
                ci_candidate_idx < path.numImages() - 1 && max_var_idx > 0 &&
                max_var_idx < path.numImages() - 1 &&
                path.image(ci_candidate_idx).energy <=
                    std::max(path.image(0).energy,
                             path.image(path.numImages() - 1).energy)) {
                return max_var_idx;
            }
            return ci_candidate_idx;
        }();
        const bool valid_current_ci =
            ci_active && ci_idx > 0 && ci_idx < path.numImages() - 1;
        const double current_ci_gp_force =
            valid_current_ci ? path.nebForceMagnitude(ci_idx)
                             : std::numeric_limits<double>::quiet_NaN();
        walk_endpoint_gp_force = current_ci_gp_force;
        const bool saddle_handoff_needs_ci_oracle = [&]() {
            if (!valid_current_ci) {
                return false;
            }
            bool controller_requests_handoff =
                config.outer_iter_hook != nullptr;
            if (config.current_ci_oracle_priority) {
                controller_requests_handoff = config.current_ci_oracle_priority(
                    path, ci_idx, outer, current_ci_gp_force);
            }
            return detail::shouldPrioritizeCurrentCiOracleForOciMmfHandoff(
                controller_requests_handoff, ci_active, ci_idx,
                path.numImages(), current_ci_gp_force, config.conv_tol,
                max_chain_var, uncertainty_threshold);
        }();
        double ci_certificate_deficit = detail::oieSaddleCertificateDeficit(
            ci_candidate_idx, path, per_image_var, config.conv_tol,
            uncertainty_threshold);
        const bool ci_candidate_posterior_confident =
            detail::ciPosteriorConfident(path, ci_candidate_idx,
                                         config.ucb_kappa);
        const bool ci_convergence_needs_oracle =
            valid_current_ci && config.climbing_image_converged_only &&
            ci_candidate_idx == ci_idx && ci_candidate_posterior_confident &&
            detail::shouldRequestOieSaddleForceConfirmation(
                detail::oieSaddleForceLowerConfidenceBound(
                    current_ci_gp_force,
                    ci_candidate_idx >= 0 &&
                            ci_candidate_idx <
                                static_cast<int>(per_image_gradient_var.size())
                        ? per_image_gradient_var[ci_candidate_idx]
                        : 0.0,
                    config.ucb_kappa),
                detail::effectiveModelNoiseTolerance(config));
        const bool ci_candidate_observed =
            ci_candidate_idx >= 0 &&
            ci_candidate_idx <
                static_cast<int>(image_observed_current.size()) &&
            image_observed_current[static_cast<std::size_t>(ci_candidate_idx)];
        const bool ci_candidate_handover_certified =
            detail::hasTrueClimbingImageHandoverCertificate(
                path, ci_candidate_idx, ci_active ? ci_idx : -1, climb_change);
        const int recovery_candidate_certificate_image =
            detail::selectOieRecoveryCandidateCertificateImage(
                path.numImages(), fixed_image,
                fixed_image_lease.model_growth_required, ci_candidate_idx,
                ci_candidate_handover_certified);
        std::vector<int> ci_candidate_handover_targets;
        // A measured candidate already refuted by its perpendicular residual
        // stays refuted whatever its neighbours measure: the stencil would
        // buy rows for a handover the measurement has decided against.
        const bool ci_candidate_handover_refuted =
            ci_active && detail::measuredClimbRefutesHandover(
                             path, ci_candidate_idx, ci_idx, climb_change);
        if (ci_active && ci_candidate_idx != ci_idx &&
            (ci_candidate_posterior_confident ||
             recovery_candidate_certificate_image == ci_candidate_idx) &&
            !ci_candidate_handover_certified &&
            !ci_candidate_handover_refuted) {
            ci_candidate_handover_targets =
                session ? detail::selectOciHandoffCertificateOracleTargets(
                              ci_candidate_idx, path, *session)
                        : detail::selectOciHandoffStencilOracleTargets(
                              ci_candidate_idx, path.numImages(),
                              image_evaluated, image_observed_current);
        }
        const bool ci_candidate_handover_needs_oracle =
            !ci_candidate_handover_targets.empty();
        detail::ProposalAcquisitionTarget recovery_model_growth_target;
        std::size_t recovery_growth_candidate_count = 0;
        std::size_t recovery_growth_admissible_count = 0;
        double recovery_growth_variance =
            std::numeric_limits<double>::quiet_NaN();
        double recovery_growth_trust_distance =
            std::numeric_limits<double>::quiet_NaN();
        detail::MeasuredNebStepStatus recovery_proposal_status =
            detail::MeasuredNebStepStatus::NotRequested;
        int recovery_stencil_measurement_image = -1;
        if (detail::shouldAcquireOieOwnerModelGrowth(
                fixed_image_lease.model_growth_required) &&
            recovery_candidate_certificate_image < 0 && fixed_image > 0 &&
            fixed_image < path.numImages() - 1) {
            if (session) {
                const auto missing_measurements =
                    detail::selectOciHandoffCertificateOracleTargets(
                        fixed_image, path, *session);
                if (!missing_measurements.empty()) {
                    recovery_stencil_measurement_image =
                        missing_measurements.front();
                    recovery_proposal_status =
                        detail::MeasuredNebStepStatus::MissingMeasurement;
                }
            }
            const std::vector<Eigen::VectorXd> measured_proposal =
                recovery_stencil_measurement_image < 0
                    ? session ? detail::proposeCertifiedMeasuredNebStep(
                                    path, *session, config, fixed_image,
                                    &recovery_proposal_status)
                              : detail::proposeCertifiedMeasuredNebStep(
                                    path, training_obs, config, fixed_image,
                                    &recovery_proposal_status)
                    : std::vector<Eigen::VectorXd>{};
            const std::vector<Eigen::VectorXd> isolated_proposal =
                detail::isolateBandProposalImage(path, measured_proposal,
                                                 fixed_image);
            if (!isolated_proposal.empty()) {
                gpr::Observation empty_local_observations;
                const gpr::Observation* local_observations =
                    &empty_local_observations;
                const gpr::Observation* trust_obs = &training_obs;
                const gpr::TrustRadius* trust_model = &trust;
                if (session &&
                    fixed_image <
                        static_cast<int>(session->image_models.size())) {
                    const auto& local_obs =
                        session->image_models[fixed_image].observations();
                    local_observations = &local_obs;
                    if (local_obs.R.rows() > 0) {
                        image_trust.setTrainingData(local_obs.R);
                        trust_obs = &local_obs;
                        trust_model = &image_trust;
                    }
                }
                if (trust_obs->R.rows() > 0) {
                    auto candidates = detail::oieRecoveryGrowthCandidates(
                        path.image(fixed_image).positions,
                        isolated_proposal[static_cast<std::size_t>(
                            fixed_image)],
                        *local_observations);
                    const int measured_step_index = candidates.empty() ? -1 : 0;
                    int secant_backtrack_index = -1;
                    if (recovery_growth_backtrack_target &&
                        recovery_growth_backtrack_target.image_index ==
                            fixed_image) {
                        const auto existing = std::find_if(
                            candidates.begin(), candidates.end(),
                            [&](const Eigen::VectorXd& candidate) {
                                return detail::positionsCoincide(
                                    candidate,
                                    recovery_growth_backtrack_target.positions);
                            });
                        if (existing == candidates.end()) {
                            secant_backtrack_index =
                                static_cast<int>(candidates.size());
                            candidates.push_back(
                                recovery_growth_backtrack_target.positions);
                        } else {
                            secant_backtrack_index = static_cast<int>(
                                std::distance(candidates.begin(), existing));
                        }
                    }
                    recovery_growth_candidate_count = candidates.size();
                    std::vector<Eigen::VectorXd> admissible_candidates;
                    std::vector<Eigen::VectorXd> proposed_candidates(
                        candidates.size());
                    std::vector<char> admissible(candidates.size(), 0);
                    std::vector<double> candidate_variances(
                        candidates.size(),
                        std::numeric_limits<double>::quiet_NaN());
                    std::vector<double> candidate_trust_distances(
                        candidates.size(),
                        std::numeric_limits<double>::quiet_NaN());
                    for (std::size_t index = 0; index < candidates.size();
                         ++index) {
                        const Eigen::VectorXd& candidate = candidates[index];
                        Eigen::VectorXd proposed = candidate;
                        (void)detail::clipImageToOuterTrust(
                            proposed, *trust_obs, *trust_model,
                            trust_threshold);
                        const bool trusted = detail::isImageWithinTrainingTrust(
                            proposed, *trust_obs, *trust_model,
                            trust_threshold);
                        const bool distinct_from_chain =
                            !detail::positionsCoincide(
                                proposed, path.image(fixed_image).positions);
                        const bool duplicate_candidate =
                            std::any_of(admissible_candidates.begin(),
                                        admissible_candidates.end(),
                                        [&](const Eigen::VectorXd& existing) {
                                            return detail::positionsCoincide(
                                                existing, proposed);
                                        });
                        if (!trusted || !distinct_from_chain ||
                            duplicate_candidate ||
                            detail::hasPosition(training_obs, proposed)) {
                            continue;
                        }
                        const double variance =
                            candidatePosteriorVariance(fixed_image, proposed);
                        const double trust_distance =
                            trust_model->distanceToTraining(proposed);
                        if (!std::isfinite(variance) ||
                            !std::isfinite(trust_distance)) {
                            continue;
                        }
                        admissible_candidates.push_back(proposed);
                        proposed_candidates[index] = std::move(proposed);
                        admissible[index] = 1;
                        candidate_variances[index] = variance;
                        candidate_trust_distances[index] = trust_distance;
                        ++recovery_growth_admissible_count;
                    }
                    const int selected_candidate =
                        detail::selectOieRecoveryGrowthCandidate(
                            admissible, candidate_variances,
                            candidate_trust_distances, measured_step_index,
                            secant_backtrack_index);
                    if (selected_candidate >= 0) {
                        recovery_model_growth_target.image_index = fixed_image;
                        recovery_model_growth_target.positions =
                            proposed_candidates[static_cast<std::size_t>(
                                selected_candidate)];
                        recovery_growth_variance =
                            candidate_variances[static_cast<std::size_t>(
                                selected_candidate)];
                        recovery_growth_trust_distance =
                            candidate_trust_distances[static_cast<std::size_t>(
                                selected_candidate)];
                    }
                    if (secant_backtrack_index >= 0 &&
                        selected_candidate != secant_backtrack_index) {
                        recovery_growth_backtrack_target.clear();
                    }
                }
            }
        }
        if (ci_active && ci_candidate_idx > 0 &&
            ci_candidate_idx < path.numImages() - 1) {
            const double candidate_force =
                path.nebForceMagnitude(ci_candidate_idx);
            const double force_confirmation_tol =
                detail::effectiveModelNoiseTolerance(config);
            if (detail::shouldRequestOieSaddleForceConfirmation(
                    candidate_force, force_confirmation_tol)) {
                ci_certificate_deficit = std::max(
                    ci_certificate_deficit,
                    detail::oieSaddleForceConfirmationDeficit(
                        ci_candidate_idx, path, force_confirmation_tol));
            }
        }
        const detail::OieChainCertificateTarget current_chain_certificate =
            detail::selectCurrentOieChainCertificateTarget(
                saddle_handoff_needs_ci_oracle, ci_active ? ci_idx : -1,
                config.climbing_image_converged_only, path, per_image_var,
                detail::effectiveModelNoiseTolerance(config),
                uncertainty_threshold,
                adjacent_mep_recovery_active
                    ? adjacent_mep_recovery.targetImage()
                    : -1,
                adjacent_mep_recovery_active ? adjacent_mep_recovery.deficit()
                                             : 0.0);
        const double current_chain_certificate_deficit =
            current_chain_certificate.deficit;
        const int certificate_chain_priority_idx =
            detail::selectCurrentChainPriorityForOieOracle(
                ci_active, ci_idx, ci_activation_needs_oracle,
                ci_candidate_handover_needs_oracle
                    ? ci_candidate_handover_targets.front()
                    : ci_activation_priority_idx,
                ci_certificate_deficit, current_chain_certificate_deficit,
                saddle_handoff_needs_ci_oracle,
                ci_candidate_handover_needs_oracle, ci_convergence_needs_oracle,
                current_chain_certificate.image_index,
                detail::isAcceptedDriftCurrentChainPriorityPending(
                    accepted_drift_priority_idx, path.numImages(),
                    image_evaluated, image_observed_current));
        const bool classic_ci_current_row_required =
            classic_oie_relaxation && valid_current_ci;
        // The held image keys the measurement, not the climbing marker: an
        // image without an evaluated energy can lose the marker to a
        // neighbour for the outer in which it must be measured.
        const bool measured_step_needs_ci_oracle =
            measured_step_hold_image > 0 &&
            measured_step_hold_image < path.numImages() - 1 &&
            !path.image(measured_step_hold_image).evaluated;
        const int oracle_chain_priority_idx =
            measured_step_needs_ci_oracle     ? measured_step_hold_image
            : classic_ci_current_row_required ? ci_idx
                                              : certificate_chain_priority_idx;
        const int local_recovery_image =
            fixed_image_lease.model_growth_required
                ? fixed_image
                : detail::resolveOieLocalRecoveryImage(
                      fixed_image, ci_candidate_idx,
                      ci_candidate_posterior_confident);
        const bool local_recovery_owns_replaceable_work =
            detail::oieLocalRecoveryOwnsReplaceableWork(
                path.numImages(), local_recovery_image, image_evaluated,
                image_observed_current);
        const bool local_recovery_suppresses_replaceable_work =
            detail::oieLocalRecoverySuppressesReplaceableWork(
                local_recovery_owns_replaceable_work,
                fixed_image_lease.allow_replaceable_acquisition);
        const bool local_recovery_acquisition_hold =
            local_recovery_suppresses_replaceable_work;
        const detail::OieOracleTargetPlanner oracle_target_planner(
            path.numImages(), frozen_sweep, ci_active, ci_idx, image_evaluated,
            image_observed_current, image_posterior_certified_current,
            per_image_var, std::max(0.0, gp.getSigma2()), local_recovery_image,
            fixed_image_lease.allow_replaceable_acquisition,
            config.climbing_image_converged_only,
            image_acquisition_unavailable);
        // A held image's boundary query retains ownership while supported
        // images relax and propose other acquisitions.
        if (held_boundary_acquisition) {
            rejected_proposal_acquisition = held_boundary_acquisition;
            accepted_drift_priority_idx = held_boundary_acquisition.image_index;
            accepted_drift_kind =
                detail::OieAcceptedDriftKind::PredictionKernelBoundary;
        }
        const detail::ProposalAcquisitionTarget no_rejected_action;
        const detail::ProposalAcquisitionTarget& planner_rejected_target =
            pending_band_action_acquisition ? no_rejected_action
                                            : rejected_proposal_acquisition;
        auto local_oracle_decision = oracle_target_planner.selectPriorityTarget(
            planner_rejected_target, variance_exceeded, max_var_idx,
            oracle_chain_priority_idx,
            detail::OieAcceptedDriftTarget{accepted_drift_priority_idx,
                                           accepted_drift_kind},
            ci_activation_needs_oracle || saddle_handoff_needs_ci_oracle ||
                ci_candidate_handover_needs_oracle ||
                ci_convergence_needs_oracle ||
                classic_ci_current_row_required ||
                measured_step_needs_ci_oracle,
            pending_band_action_acquisition);
        if (current_band_acquisition_image > 0) {
            local_oracle_decision =
                oracle_target_planner
                    .selectRequiredCurrentChainMeasurementTarget(
                        local_oracle_decision, current_band_acquisition_image,
                        detail::OieAcceptedDriftTarget{
                            accepted_drift_priority_idx, accepted_drift_kind});
        }
        if (recovery_stencil_measurement_image >= 0) {
            local_oracle_decision =
                oracle_target_planner
                    .selectRequiredCurrentChainMeasurementTarget(
                        local_oracle_decision,
                        recovery_stencil_measurement_image);
        } else if (recovery_model_growth_target) {
            local_oracle_decision =
                oracle_target_planner.selectRecoveryModelGrowthTarget(
                    local_oracle_decision,
                    recovery_model_growth_target.image_index);
        }
        int surrogate_repair_image = -1;
        {
            const bool measurement_owned =
                ci_activation_needs_oracle || saddle_handoff_needs_ci_oracle ||
                ci_candidate_handover_needs_oracle ||
                ci_convergence_needs_oracle || measured_step_needs_ci_oracle ||
                pending_band_action.active() || planner_rejected_target ||
                local_recovery_image > 0 ||
                recovery_stencil_measurement_image >= 0 ||
                recovery_model_growth_target ||
                detail::oieGpInnerForceConverged(
                    ci_active && config.climbing_image_converged_only,
                    relaxed_gp_force, max_inner, effective_inner_conv_tol,
                    chain_inner_conv_tol);
            const auto before_repair = local_oracle_decision;
            local_oracle_decision =
                oracle_target_planner.selectSurrogateRepairTarget(
                    local_oracle_decision, inner_exit, joint_readiness,
                    measurement_owned);
            if (local_oracle_decision.image_index != before_repair.image_index)
                surrogate_repair_image = local_oracle_decision.image_index;
        }
        // True force residual on the live band (not GP variance): when the
        // picker is idle or thrashing rejected/off-path rows while
        // max_oracle_F still exceeds problem tolerance, re-measure the
        // max-force current-chain image.
        const double force_residual_tol =
            detail::effectiveModelNoiseTolerance(config);
        int residual_max_force_image = -1;
        double residual_max_band_force = 0.0;
        double measured_current_force = 0.0;
        bool has_measured_current_force = false;
        for (int i = 1; i < path.numImages() - 1; ++i) {
            const double f = path.nebForceMagnitude(i);
            if (std::isfinite(f) && f > residual_max_band_force) {
                residual_max_band_force = f;
                residual_max_force_image = i;
            }
            if (image_evaluated[static_cast<std::size_t>(i)] ||
                image_observed_current[static_cast<std::size_t>(i)]) {
                has_measured_current_force = true;
                measured_current_force =
                    std::isfinite(f) ? std::max(measured_current_force, f)
                                     : std::numeric_limits<double>::infinity();
            }
        }
        const bool force_residual_unresolved =
            residual_max_force_image > 0 && std::isfinite(force_residual_tol) &&
            force_residual_tol > 0.0 &&
            residual_max_band_force > force_residual_tol;
        // The force-residual remeasure carries an anti-thrash rule that
        // drops a rejected proposal whose image already holds current
        // true data. That rule reasons about the band geometry, so it
        // cannot see that an off-band proposal asks for a DIFFERENT,
        // never-measured position: the adjacent-MEP recovery stages a
        // trial away from the band and restores the band to its measured
        // source, so the image reads as known while the requested
        // geometry is not. Letting it fire there discards the trial every
        // outer and the recovery restages forever, which is what makes
        // climbing_image_converged_only=false hang (994 of 1000 outers
        // exit "mep_trial" on 23 oracle calls with arm=none).
        // The anti-thrash rule reasons from the per-image observed flag,
        // which survives pruning and band motion; the ledger is the
        // authority on whether the requested geometry was ever measured.
        // A proposal the ledger lacks is a new measurement, whether or
        // not it coincides with the band image, and is never dropped.
        const int rejected_decision_idx = local_oracle_decision.image_index;
        const bool rejected_has_positions =
            local_oracle_decision.selectedByRejectedProposal() &&
            rejected_proposal_acquisition.positions.size() > 0 &&
            rejected_decision_idx > 0 &&
            rejected_decision_idx < path.numImages() - 1;
        const bool rejected_coincides =
            rejected_has_positions &&
            detail::positionsCoincide(
                rejected_proposal_acquisition.positions,
                path.image(rejected_decision_idx).positions);
        const bool rejected_in_training =
            rejected_has_positions &&
            detail::hasPosition(training_obs,
                                rejected_proposal_acquisition.positions);
        const bool protect_off_band = detail::protectUnmeasuredOffBandProposal(
            off_band_residual_guard,
            local_oracle_decision.selectedByRejectedProposal(),
            rejected_has_positions, rejected_coincides, rejected_in_training,
            rejected_proposal_acquisition.positions, residual_max_band_force,
            force_residual_tol);
        const auto priority_decision_for_log = local_oracle_decision;
        if (!protect_off_band) {
            const auto remeasure =
                oracle_target_planner.selectForceResidualRemeasureTarget(
                    local_oracle_decision, residual_max_force_image,
                    residual_max_band_force, force_residual_tol);
            if (!detail::keepProposalWithoutRemeasure(rejected_has_positions,
                                                      rejected_in_training,
                                                      remeasure.image_index))
                local_oracle_decision = remeasure;
        }
        // An idle exploration picker can still owe true-force confirmation
        // of a confident band. Enter the terminal sweep before spending an
        // outer iteration on the unchanged posterior.
        if (local_oracle_decision.image_index < 0 &&
            !local_recovery_acquisition_hold && !pending_band_action.active() &&
            detail::shouldStartTerminalSweep(
                detail::oieTerminalSweepReferenceForce(
                    relaxed_gp_force, residual_max_band_force,
                    has_measured_current_force),
                max_chain_var, uncertainty_threshold,
                has_measured_current_force, measured_current_force,
                std::max(config.conv_tol, force_residual_tol), false,
                config.climbing_image_converged_only && ci_active)) {
            const detail::OieOracleTargetPlanner confirmation_planner(
                path.numImages(), true, ci_active, ci_idx, image_evaluated,
                image_observed_current, image_posterior_certified_current,
                per_image_var, std::max(0.0, gp.getSigma2()),
                local_recovery_image,
                fixed_image_lease.allow_replaceable_acquisition,
                config.climbing_image_converged_only,
                image_acquisition_unavailable);
            local_oracle_decision = confirmation_planner.selectPriorityTarget(
                no_rejected_action, false, -1, -1, {}, false);
            frozen_sweep = local_oracle_decision.image_index >= 0;
        }
        if (config.verbose && log_rank == 0) {
            // Planner stage trace: which stage produced the target and
            // whether the residual remeasure rule replaced it.
            neb_log()
                << "[acq-plan] outer=" << outer
                << " priority=" << priority_decision_for_log.image_index << "/"
                << detail::oieOracleSelectionArmName(
                       priority_decision_for_log.arm)
                << " after_residual=" << local_oracle_decision.image_index
                << "/"
                << detail::oieOracleSelectionArmName(local_oracle_decision.arm)
                << " surrogate_repair=" << surrogate_repair_image
                << " rejected_target="
                << rejected_proposal_acquisition.image_index
                << " off_band=" << protect_off_band
                << " residual_image=" << residual_max_force_image
                << " residual_force=" << residual_max_band_force
                << " mep_pending=" << adjacent_mep_trial_pending
                << " mep_trained="
                << (rejected_proposal_acquisition.positions.size() > 0 &&
                    detail::hasPosition(
                        training_obs, rejected_proposal_acquisition.positions))
                << std::endl;
        }
        int tpe_candidate_idx = -1;
        int tpe_eligible_count = 0;
        oie::TpeObjective tpe_objective = oie::TpeObjective::ForceAccuracy;
        bool tpe_objective_evaluated = false;
        detail::PsBaxActionProposal psbax_action;
        if (pre_inner_psbax_action.has_value()) {
            psbax_action = std::move(*pre_inner_psbax_action);
        }
        // TPE acquisition (opt-in). Only unobserved interiors are eligible
        // (standard). Do NOT re-oracle already-observed high-force images
        // via TPE: that produced 10k oracles/120s thrash on Baker 01/02.
        // Force residual is handled above (remeasure once, else idle→OCI).
        // When residual force is open under rejected thrash, allow TPE if
        // replaceable or idle so unobserved picks can still run.
        const bool tpe_open_under_residual =
            force_residual_unresolved &&
            (local_oracle_decision.replaceableByPosteriorAcquisition() ||
             local_oracle_decision.image_index < 0 ||
             local_oracle_decision.selectedByRejectedProposal());
        if (config.acquisition == AcquisitionType::TPE && !frozen_sweep &&
            !local_recovery_acquisition_hold &&
            (local_oracle_decision.replaceableByPosteriorAcquisition() ||
             tpe_open_under_residual)) {
            const int n_im_tpe = path.numImages();
            std::vector<double> tpe_energies(n_im_tpe, 0.0);
            std::vector<double> tpe_force(n_im_tpe, 0.0);
            for (int i = 0; i < n_im_tpe; ++i) {
                tpe_energies[i] = path.image(i).energy;
                if (i >= 1 && i < n_im_tpe - 1) {
                    const double f = path.nebForceMagnitude(i);
                    tpe_force[i] = std::isfinite(f) ? f : 0.0;
                }
            }
            const double tpe_noise_floor = std::max(0.0, gp.getSigma2());
            std::vector<char> tpe_eligible(static_cast<std::size_t>(n_im_tpe),
                                           0);
            for (int i = 1; i < n_im_tpe - 1; ++i) {
                const bool clears_noise_floor =
                    !(tpe_noise_floor > 0.0) ||
                    gpr::numerics::exceedsThreshold(
                        detail::sanitizePosteriorVariance(per_image_var[i]),
                        tpe_noise_floor);
                // Unobserved only — never re-target current true rows.
                const bool informative =
                    !image_evaluated[static_cast<std::size_t>(i)] &&
                    !image_observed_current[static_cast<std::size_t>(i)] &&
                    clears_noise_floor;
                tpe_eligible[static_cast<std::size_t>(i)] = informative ? 1 : 0;
                if (informative) ++tpe_eligible_count;
            }
            tpe_objective = oie::tpeObjectiveForSaddleState(
                ci_active, ci_candidate_posterior_confident,
                gpr::numerics::withinThreshold(
                    current_chain_certificate_deficit, 1.0));
            tpe_objective_evaluated = true;
            const oie::AcquisitionPolicy tpe_policy(std::move(tpe_eligible),
                                                    tpe_objective);
            const oie::TpePickResult tpe = tpe_policy.selectTpeOracleTarget(
                tpe_energies, per_image_var, tpe_force, per_image_gradient_var,
                outer + 1 + config.acquisition_seed_offset);
            tpe_candidate_idx = tpe.image_index;
            if (tpe.image_index >= 1 &&
                tpe.image_index < path.numImages() - 1) {
                local_oracle_decision =
                    oracle_target_planner.selectPosteriorAcquisitionTarget(
                        local_oracle_decision, tpe.image_index,
                        detail::OieOracleSelectionArm::TPE);
            }
        }
        if (config.acquisition == AcquisitionType::ExpectedImprovement) {
            std::vector<double> ei_energy(
                path.numImages(), std::numeric_limits<double>::quiet_NaN());
            std::vector<char> ei_eligible(path.numImages(), 0);
            const double ei_noise = std::max(0.0, gp.getSigma2());
            for (int i = 1; i < path.numImages() - 1; ++i) {
                ei_energy[i] = path.image(i).energy;
                ei_eligible[i] =
                    !image_observed_current[static_cast<std::size_t>(i)] &&
                    gpr::numerics::exceedsThreshold(
                        detail::sanitizePosteriorVariance(per_image_var[i]),
                        ei_noise);
            }
            if (ei_acquisition_image <= 0) {
                ei_acquisition_image = detail::selectExpectedImprovementImage(
                    ei_energy, per_image_var, ei_eligible);
            }
            if (ei_acquisition_image > 0 &&
                ei_acquisition_image < path.numImages() - 1) {
                local_oracle_decision =
                    oracle_target_planner.selectExpectedImprovementTarget(
                        local_oracle_decision, ei_acquisition_image);
            }
        }
        // Action-level PS-BAX draws one joint posterior E/G realization,
        // executes the production NEB action on that sampled surface, and
        // queries the trust-certified action-output geometry with the
        // largest latent force variance. Geometric trust boundaries,
        // certificates, and rejected proposals retain priority. Full-band
        // force readiness is not required: the sampled action itself
        // identifies the unresolved trust-certified output.
        if (config.acquisition == AcquisitionType::PSBAX && ci_active &&
            !frozen_sweep && !local_recovery_acquisition_hold &&
            local_oracle_decision.replaceableByPosteriorActionAcquisition()) {
            if (!psbax_action.target) {
                if (session) session->ensureSingletonForGlobal();
                const std::uint64_t posterior_seed =
                    (static_cast<std::uint64_t>(outer + 1 +
                                                config.acquisition_seed_offset)
                     << 32) ^
                    static_cast<std::uint64_t>(path.numImages());
                psbax_action = detail::proposePsBaxActionAcquisition(
                    path, gp, training_obs, config, posterior_seed,
                    projectProposalToOuterTrust,
                    flattenedPositionsTrustCertified);
            }
            if (psbax_action.target) {
                const Eigen::Index image_dof = path.image(0).positions.size();
                const double force_noise_floor =
                    static_cast<double>(image_dof) *
                    std::max(0.0, gp.getSigma2());
                local_oracle_decision =
                    oracle_target_planner.selectPosteriorActionTarget(
                        local_oracle_decision, psbax_action.target,
                        psbax_action.trust_certified,
                        psbax_action.force_variance, force_noise_floor,
                        detail::OieOracleSelectionArm::PSBAX);
            }
        }
        // The stepped climbing image is measured next, whatever the
        // certificate and noise-floor arms would pick: its measurement is
        // the acceptance of a step, not an information purchase, and the
        // noise-floor gate refuses a point one step from a measured row
        // (10_tetrazine: four outers of chain measurements after the step).
        if (measured_step_needs_ci_oracle) {
            const detail::OieOracleTargetDecision planned =
                local_oracle_decision;
            local_oracle_decision =
                oracle_target_planner
                    .selectRequiredCurrentChainMeasurementTarget(
                        local_oracle_decision, measured_step_hold_image,
                        detail::OieAcceptedDriftTarget{});
            if (config.verbose && log_rank == 0) {
                neb_log() << "[oie-measured-step] outer=" << outer
                          << " measure held image=" << measured_step_hold_image
                          << " ci_idx=" << ci_idx
                          << " planned=" << planned.image_index << "/"
                          << detail::oieOracleSelectionArmName(planned.arm)
                          << " forced=" << local_oracle_decision.image_index
                          << "/"
                          << detail::oieOracleSelectionArmName(
                                 local_oracle_decision.arm)
                          << std::endl;
            }
        }
        const int local_worst_idx = local_oracle_decision.image_index;
        const bool local_oracle_target_from_rejected_arm =
            local_oracle_decision.selectedByRejectedProposal();
        const bool local_oracle_target_from_recovery_growth =
            local_oracle_decision.arm ==
            detail::OieOracleSelectionArm::RecoveryModelGrowth;
        const bool local_oracle_performed = local_worst_idx >= 0;
        const bool local_oracle_uses_rejected_proposal =
            local_oracle_performed && local_oracle_target_from_rejected_arm &&
            rejected_proposal_acquisition &&
            local_worst_idx == rejected_proposal_acquisition.image_index;
        const bool local_oracle_uses_recovery_growth_proposal =
            local_oracle_performed &&
            local_oracle_target_from_recovery_growth &&
            recovery_model_growth_target &&
            local_worst_idx == recovery_model_growth_target.image_index;
        const bool local_oracle_uses_psbax_action =
            local_oracle_performed &&
            local_oracle_decision.arm == detail::OieOracleSelectionArm::PSBAX &&
            psbax_action.target &&
            local_worst_idx == psbax_action.target.image_index;
        const bool local_oracle_uses_pending_band_action =
            local_oracle_performed &&
            local_oracle_decision.arm == detail::OieOracleSelectionArm::PSBAX &&
            pending_band_action_acquisition &&
            local_worst_idx == pending_band_action_acquisition.image_index;
        Eigen::VectorXd local_oracle_positions;
        if (local_oracle_performed) {
            local_oracle_positions =
                local_oracle_uses_rejected_proposal
                    ? rejected_proposal_acquisition.positions
                : local_oracle_uses_recovery_growth_proposal
                    ? recovery_model_growth_target.positions
                : local_oracle_uses_pending_band_action
                    ? pending_band_action_acquisition.positions
                : local_oracle_uses_psbax_action
                    ? psbax_action.target.positions
                    : path.image(local_worst_idx).positions;
        }
        const bool local_oracle_uses_off_path_proposal =
            local_oracle_uses_rejected_proposal ||
            local_oracle_uses_recovery_growth_proposal ||
            local_oracle_uses_pending_band_action ||
            local_oracle_uses_psbax_action;
        const auto oracle_consensus = detail::broadcastOieOracleConsensus(
            local_worst_idx, local_oracle_uses_off_path_proposal,
            local_oracle_positions);
        const int worst_idx = oracle_consensus.image_index;
        const bool oracle_uses_off_path_proposal =
            oracle_consensus.from_rejected;
        const bool oracle_uses_rejected_proposal =
            oracle_uses_off_path_proposal &&
            local_oracle_decision.selectedByRejectedProposal();
        const bool oracle_uses_pending_band_action =
            oracle_uses_off_path_proposal &&
            local_oracle_uses_pending_band_action &&
            worst_idx == pending_band_action_acquisition.image_index &&
            detail::positionsCoincide(
                oracle_consensus.positions,
                pending_band_action_acquisition.positions);
        const bool oracle_uses_recovery_growth_proposal =
            oracle_uses_off_path_proposal &&
            local_oracle_target_from_recovery_growth;
        const bool model_boundary_evidence =
            accepted_drift_priority_idx > 0 &&
            worst_idx == accepted_drift_priority_idx &&
            !oracle_uses_off_path_proposal &&
            detail::positionsCoincide(
                oracle_consensus.positions,
                path.image(accepted_drift_priority_idx).positions);
        if (oracle_uses_rejected_proposal) {
            rejected_proposal_acquisition.clear();
        }
        if (oracle_uses_pending_band_action) {
            pending_band_action_acquisition.clear();
            // The observation updates the posterior used to define the
            // action. Replan from the unchanged accepted band instead of
            // exhaustively certifying a stale multi-image trial.
            pending_band_action.clear();
        }
        const bool oracle_performed = worst_idx >= 0;
        if (config.verbose) {
            int log_rank_dbg = 0;
#ifdef GPR_HAVE_MPI
            int log_mpi_dbg = 0;
            MPI_Initialized(&log_mpi_dbg);
            if (log_mpi_dbg) MPI_Comm_rank(MPI_COMM_WORLD, &log_rank_dbg);
#endif
            if (log_rank_dbg == 0) {
                std::cerr
                    << "[acq-pick] outer=" << outer
                    << " sweep=" << (frozen_sweep ? 1 : 0)
                    << " ci_active=" << ci_active << " worst=" << worst_idx
                    << " arm="
                    << detail::oieOracleSelectionArmName(
                           local_oracle_decision.arm)
                    << " recovery_hold=" << local_recovery_acquisition_hold
                    << " recovery_owns=" << local_recovery_owns_replaceable_work
                    << " recovery_suppresses="
                    << local_recovery_suppresses_replaceable_work
                    << " recovery_allows_replaceable="
                    << fixed_image_lease.allow_replaceable_acquisition
                    << " recovery_growth="
                    << fixed_image_lease.model_growth_required
                    << " recovery_image=" << local_recovery_image
                    << " recovery_candidate_cert="
                    << recovery_candidate_certificate_image
                    << " recovery_measurement="
                    << recovery_stencil_measurement_image
                    << " recovery_proposal="
                    << (recovery_model_growth_target ? 1 : 0)
                    << " recovery_proposal_status="
                    << detail::measuredNebStepStatusName(
                           recovery_proposal_status)
                    << " recovery_candidates="
                    << recovery_growth_candidate_count
                    << " recovery_admissible="
                    << recovery_growth_admissible_count
                    << " recovery_variance=" << recovery_growth_variance
                    << " recovery_trust_distance="
                    << recovery_growth_trust_distance << " ci_marker=" << ci_idx
                    << " ci_cand=" << ci_candidate_idx
                    << " cand_confident=" << ci_candidate_posterior_confident
                    << " cand_observed=" << ci_candidate_observed
                    << " handover_cert=" << ci_candidate_handover_certified
                    << " handover_targets="
                    << ci_candidate_handover_targets.size()
                    << " ci_deficit=" << ci_certificate_deficit
                    << " chain_deficit=" << current_chain_certificate_deficit
                    << " chain_priority=" << oracle_chain_priority_idx
                    << " chain_certificate_image="
                    << current_chain_certificate.image_index
                    << " adjacent_mep_priority="
                    << (adjacent_mep_recovery_active
                            ? adjacent_mep_recovery.targetImage()
                            : -1)
                    << " drift_priority=" << accepted_drift_priority_idx
                    << " tpe_idx=" << tpe_candidate_idx
                    << " tpe_eligible=" << tpe_eligible_count << " tpe_obj="
                    << oie::tpeObjectiveLogName(tpe_objective_evaluated,
                                                tpe_objective)
                    << " psbax_status="
                    << detail::measuredNebStepStatusName(psbax_action.status)
                    << " psbax_image=" << psbax_action.target.image_index
                    << " psbax_force_variance=" << psbax_action.force_variance
                    << " psbax_trust_projected=" << psbax_action.trust_projected
                    << " psbax_trust_certified=" << psbax_action.trust_certified
                    << " band_action_pending=" << pending_band_action.active()
                    << " band_action_waiting=" << pending_band_action_waiting
                    << " band_action_applied=" << pending_band_action_applied
                    << " band_action_oracle=" << oracle_uses_pending_band_action
                    << " model_boundary=" << model_boundary_evidence
                    << " maxVar=" << max_chain_var
                    << " uncTol=" << uncertainty_threshold
                    << " joint_energy_ratio="
                    << joint_readiness.max_energy_ratio
                    << " joint_force_ratio=" << joint_readiness.max_force_ratio
                    << " reported_force_ratio="
                    << reported_joint_readiness.max_force_ratio
                    << " variance_calibration="
                    << variance_probe.max_reported_variance_calibration
                    << " force_cert_image="
                    << variance_probe.max_gradient_trace.second
                    << " force_cert_observed="
                    << (variance_probe.max_gradient_trace.second >= 0 &&
                                variance_probe.max_gradient_trace.second <
                                    static_cast<int>(
                                        current_band_observed.size())
                            ? static_cast<int>(
                                  current_band_observed[variance_probe
                                                            .max_gradient_trace
                                                            .second])
                            : 0)
                    << " force_cert_gp_row="
                    << globalGpOwnsCurrentGeometry(
                           variance_probe.max_gradient_trace.second)
                    << " global_gp_ntrain="
                    << globalGpTrainingConfigurationCount()
                    << " joint_ready=" << joint_readiness.resolved()
                    << " joint_acquisition_target="
                    << current_band_acquisition_image
                    << " max_var_idx=" << max_var_idx << std::endl;
            }
        }
        // Canonical OIE pays one oracle image per outer iteration. OCI
        // handoff additionally fills the missing current true rows in the
        // CI force stencil because the dimer consumes that local NEB
        // force certificate directly.
        // Off-path positions are sampled by rejected-proposal,
        // recovery-growth, and posterior-action arms. A certificate arm
        // that lands on the same image index needs the chain position: the
        // saddle handoff, MMF hook, and convergence gates trade in
        // chain-position certificates, and an off-path row cannot mark the
        // image evaluated.
        bool oracle_updates_current_path = false;
        bool any_oracle_path_update = false;
        bool current_ci_oracle_updates_path = false;
        double current_ci_oracle_force =
            std::numeric_limits<double>::infinity();
        Eigen::VectorXd current_ci_oracle_force_vector;
        Eigen::VectorXd current_ci_oracle_position;
        // Posterior comparison diagnostics for the climbing image's
        // measured row, before that row enters the refit.
        double ci_walk_force_error = std::numeric_limits<double>::quiet_NaN();
        double ci_walk_force_sd = std::numeric_limits<double>::quiet_NaN();
        TrialMeasurement adjacent_mep_trial;
        TrialMeasurement recovery_growth_trial;
        std::vector<int> oracle_indices;
        std::vector<Eigen::VectorXd> oracle_positions_batch;
        Observation refit_oracle_batch;
        std::vector<char> oracle_off_path_position;
        std::vector<NEBOracleEvaluationContext> oracle_context_batch;
        bool acquisition_refused =
            std::any_of(image_acquisition_unavailable.begin(),
                        image_acquisition_unavailable.end(),
                        [](char unavailable) { return unavailable != 0; });
        auto appendOracleTarget = [&](int image_idx,
                                      const Eigen::VectorXd& positions,
                                      bool off_path_position,
                                      bool force_quality = false,
                                      bool posterior_acquisition = false,
                                      bool current_chain_certificate = false,
                                      bool force_stencil = false) {
            if (image_idx <= 0 || image_idx >= path.numImages() - 1) {
                return;
            }
            if (!oracleGeometryAdmissible(positions)) {
                const bool contact_violation =
                    acquisition_contact_floor.violated(positions, config.cell);
                rememberOracleRefusal(positions);
                acquisition_refused = true;
                if (!contact_violation) {
                    outer_oracle_refusal = true;
                    outer_oracle_refusal_text =
                        "acquisition at a geometry the oracle refused";
                }
                if (log_rank == 0) {
                    neb_log() << (contact_violation ? "[contact-domain]"
                                                    : "[oracle-refused]")
                              << " image=" << image_idx
                              << " acquisition rejected before evaluation";
                    if (contact_violation)
                        neb_log() << " min_contact_ratio="
                                  << acquisition_contact_floor.minimumRatio(
                                         positions, config.cell);
                    neb_log() << std::endl;
                }
                return;
            }
            for (std::size_t i = 0; i < oracle_positions_batch.size(); ++i) {
                if (detail::positionsCoincide(oracle_positions_batch[i],
                                              positions)) {
                    auto& context = oracle_context_batch[i];
                    context.force_quality =
                        context.force_quality || force_quality;
                    context.posterior_acquisition =
                        context.posterior_acquisition || posterior_acquisition;
                    context.current_chain_certificate =
                        context.current_chain_certificate ||
                        current_chain_certificate;
                    context.force_stencil =
                        context.force_stencil || force_stencil;
                    return;
                }
            }
            oracle_indices.push_back(image_idx);
            oracle_positions_batch.push_back(positions);
            oracle_off_path_position.push_back(off_path_position ? 1 : 0);
            NEBOracleEvaluationContext context;
            context.image_index = image_idx;
            context.rejected_position = off_path_position;
            context.force_quality = force_quality;
            context.posterior_acquisition = posterior_acquisition;
            context.current_chain_certificate = current_chain_certificate;
            context.force_stencil = force_stencil;
            oracle_context_batch.push_back(context);
        };
        // Every image outside the kernel's support is measured in this
        // round: the surrogate has no prediction for it, an oracle call is
        // cheap next to an outer round, and a band held there otherwise
        // waits one round per image (grignard: 21 atoms, one acquisition
        // per five-second round with the whole band unsupported).
        if (oracle_performed) {
            for (int i = 1; i < path.numImages() - 1; ++i) {
                if (i == worst_idx) continue;
                if (static_cast<std::size_t>(i) >= unsupported_images.size() ||
                    !unsupported_images[static_cast<std::size_t>(i)])
                    continue;
                if (path.image(i).evaluated) continue;
                appendOracleTarget(i, path.image(i).positions,
                                   /*off_path_position=*/false,
                                   /*force_quality=*/false,
                                   /*posterior_acquisition=*/true);
            }
        }
        if (oracle_performed) {
            appendOracleTarget(
                worst_idx, oracle_consensus.positions,
                oracle_uses_off_path_proposal,
                local_oracle_decision.requires_force_quality,
                detail::oieSelectionArmUsesPosteriorAcquisition(
                    local_oracle_decision.arm),
                local_oracle_decision.arm ==
                        detail::OieOracleSelectionArm::CurrentChainPriority ||
                    local_oracle_decision.arm ==
                        detail::OieOracleSelectionArm::AcceptedDrift ||
                    local_oracle_decision.arm ==
                        detail::OieOracleSelectionArm::CurrentClimbingImage ||
                    local_oracle_decision.arm ==
                        detail::OieOracleSelectionArm::FrozenSweep,
                /*force_stencil=*/false);
            // Triplet lever: the chosen image's on-path neighbours are
            // measured in the same round, so the round returns the
            // local tangent and curvature rather than one point.
            if (config.use_triplet && !oracle_uses_off_path_proposal) {
                for (const int neighbour: {worst_idx - 1, worst_idx + 1}) {
                    if (neighbour <= 0 || neighbour >= path.numImages() - 1) {
                        continue;
                    }
                    if (image_observed_current[static_cast<std::size_t>(
                            neighbour)]) {
                        continue;
                    }
                    appendOracleTarget(neighbour,
                                       path.image(neighbour).positions,
                                       /*rejected_position=*/false,
                                       /*force_quality=*/true,
                                       /*posterior_acquisition=*/false,
                                       /*current_chain_certificate=*/true,
                                       /*force_stencil=*/true);
                }
            }
        }
        if (ci_activation_needs_oracle) {
            for (const int stencil_idx: ci_activation_triplet_targets) {
                appendOracleTarget(stencil_idx,
                                   path.image(stencil_idx).positions,
                                   /*rejected_position=*/false,
                                   /*force_quality=*/true,
                                   /*posterior_acquisition=*/false,
                                   /*current_chain_certificate=*/true,
                                   /*force_stencil=*/true);
            }
        }
        for (const int stencil_idx: ci_candidate_handover_targets) {
            appendOracleTarget(stencil_idx, path.image(stencil_idx).positions,
                               /*rejected_position=*/false,
                               /*force_quality=*/true,
                               /*posterior_acquisition=*/false,
                               /*current_chain_certificate=*/true,
                               /*force_stencil=*/true);
        }
        if (detail::shouldExpandOciHandoffStencil(
                ci_active, saddle_handoff_needs_ci_oracle,
                current_chain_certificate_deficit)) {
            const auto stencil_targets =
                session ? detail::selectOciHandoffCertificateOracleTargets(
                              ci_idx, path, *session)
                        : detail::selectOciHandoffStencilOracleTargets(
                              ci_idx, path.numImages(), image_evaluated,
                              image_observed_current);
            for (const int stencil_idx: stencil_targets) {
                appendOracleTarget(stencil_idx,
                                   path.image(stencil_idx).positions,
                                   /*rejected_position=*/false,
                                   /*force_quality=*/true,
                                   /*posterior_acquisition=*/false,
                                   /*current_chain_certificate=*/true,
                                   /*force_stencil=*/true);
            }
        }
        // GP-AIE measures the complete current band in the oracle batch.
        // The frozen sweep confirms remaining images on the true PES
        // with the band frozen, so confirmation order cannot matter.
        // Confirm every missing interior image in one batched outer:
        // one image per outer pays a full probe + refit cycle per
        // confirmation, which is pure certification latency on a band
        // that has already physically converged.
        const bool evaluate_all_images = config.mode == NEBMode::GP_AIE;
        if (evaluate_all_images || frozen_sweep) {
            for (int i = 1; i < path.numImages() - 1; ++i) {
                if (!evaluate_all_images &&
                    image_observed_current[static_cast<std::size_t>(i)]) {
                    continue;
                }
                appendOracleTarget(i, path.image(i).positions,
                                   /*rejected_position=*/false,
                                   /*force_quality=*/true,
                                   /*posterior_acquisition=*/false,
                                   /*current_chain_certificate=*/true,
                                   /*force_stencil=*/false);
            }
        }
        // CI-only acceptance requires a this-outer oracle at the climbing
        // image (shouldAcceptOieCiOnlyConvergence), but an active climbing
        // image is moved each outer and so carries no true gradient when the
        // certificate is tested. Spend one oracle call at the climbing
        // image whenever the surrogate already places it inside the requested
        // tolerance, so the criterion is evaluated on the true PES rather
        // than skipped.
        //
        // The condition is "not oracled THIS outer", which is what the accept
        // tests. Keying on image.evaluated instead leaves a hole: restoring a
        // row from training marks the image evaluated while its gradient
        // belongs to a previous position, so the append would skip exactly
        // when the stale-gradient case needs it.
        if (ci_active && ci_idx > 0 && ci_idx < path.numImages() - 1 &&
            !current_ci_oracle_updates_path) {
            const auto ci_surrogate_force = path.nebForce(ci_idx);
            const double ci_surrogate_force_magnitude =
                ci_surrogate_force.size() > 0
                    ? path.saddleForce(ci_idx)
                    : std::numeric_limits<double>::infinity();
            if (std::isfinite(ci_surrogate_force_magnitude) &&
                ci_surrogate_force_magnitude <
                    detail::effectiveModelNoiseTolerance(config)) {
                appendOracleTarget(ci_idx, path.image(ci_idx).positions,
                                   /*rejected_position=*/false,
                                   /*force_quality=*/true,
                                   /*posterior_acquisition=*/false,
                                   /*current_chain_certificate=*/true,
                                   /*force_stencil=*/false);
            }
        }
        if (!oracle_positions_batch.empty()) {
            (void)detail::publishOracleSessionPathCheckpoint(config, path);
            // CGT fidelity probe: predict the gradient at the
            // acquisition target with the CURRENT surrogate, before
            // the fresh row retrains it. The comparison against the
            // oracle gradient below is the agreement signal that
            // drives the rho-controlled trust radius.
            Eigen::VectorXd rho_pred_gradient;
            double fidelity_force_variance =
                std::numeric_limits<double>::quiet_NaN();
            {
                gpr::Observation fidelity_probe;
                fidelity_probe.R.resize(1, oracle_positions_batch[0].size());
                fidelity_probe.R.row(0) = oracle_positions_batch[0].transpose();
                gpr::Observation fidelity_variance = fidelity_probe;
                if (session) {
                    auto model = session->acquireGlobalModel();
                    model.gp().calculatePotentialDispatched(fidelity_probe);
                    model.gp().calculateVarianceDispatched(fidelity_variance);
                } else {
                    gp.calculatePotentialDispatched(fidelity_probe);
                    gp.calculateVarianceDispatched(fidelity_variance);
                }
                if (fidelity_probe.G.size() > 0) {
                    rho_pred_gradient = fidelity_probe.G.row(0).transpose();
                }
                const ObservationVariance reported =
                    detail::jointObservationVariance(fidelity_variance);
                if (reported.gradient.size() == rho_pred_gradient.size()) {
                    fidelity_force_variance =
                        detail::observationGradientVarianceTrace(reported);
                }
            }
            gpr::PhaseTimers::notePeak("before_oracle");
            // The potential can refuse a geometry (the UMA graph raised an
            // index error on a band image of 10_tetrazine and the process
            // aborted). A refusal is a failed measurement: the outer keeps
            // its band, records that geometry so it is not asked again, and
            // the acquisition moves on. The other geometries in the same
            // step stay. One refused image does not drop the measurements
            // that returned. Single-rank contract: every rank
            // evaluates its own points, so a refusal on one rank of a
            // multi-rank run still propagates through the agreed mask.
            std::vector<EvalResult> oracle_results;
            bool oracle_refused = false;
            std::vector<char> oracle_accepted(oracle_positions_batch.size(), 0);
            std::string oracle_refusal;
            try {
                oracle_results = parallelEvaluate(
                    oracle_positions_batch, oracle, &oracle_context_batch,
                    config.oracle_evaluation_context,
                    config.oracle_session_restart_requested,
                    &config.batch_oracle, config.oracle_batch_chunk,
                    &oracle_accepted, &oracle_refusal);
            } catch (const OracleSessionRestartRequested&) {
                throw;
            } catch (const std::exception& error) {
                oracle_accepted.assign(oracle_positions_batch.size(), 0);
                oracle_refusal = error.what();
            }
            if (oracle_accepted.size() != oracle_positions_batch.size())
                oracle_accepted.assign(oracle_positions_batch.size(), 0);
            int oracle_kept = 0;
            int oracle_refused_count = 0;
            for (std::size_t i = 0; i < oracle_positions_batch.size(); ++i) {
                if (oracle_accepted[i]) {
                    ++oracle_kept;
                    continue;
                }
                ++oracle_refused_count;
                rememberOracleRefusal(oracle_positions_batch[i]);
            }
            if (oracle_refused_count > 0 && log_rank == 0) {
                neb_log() << "[oracle-refused] outer=" << outer
                          << " geometries=" << oracle_refused_count;
                if (oracle_kept > 0) neb_log() << " kept=" << oracle_kept;
                neb_log() << " what=" << oracle_refusal << std::endl;
            }
            if (oracle_refused_count > 0) {
                outer_oracle_refusal = true;
                outer_oracle_refusal_text = oracle_refusal;
            }
            if (oracle_kept > 0) oracle_failures.measured();
            if (oracle_kept == 0) {
                oracle_refused = true;
                acquisition_refused = true;
            } else if (oracle_refused_count > 0) {
                std::vector<int> kept_indices;
                std::vector<Eigen::VectorXd> kept_positions;
                std::vector<char> kept_off_path;
                std::vector<NEBOracleEvaluationContext> kept_contexts;
                std::vector<EvalResult> kept_results;
                kept_indices.reserve(static_cast<std::size_t>(oracle_kept));
                kept_positions.reserve(static_cast<std::size_t>(oracle_kept));
                kept_off_path.reserve(static_cast<std::size_t>(oracle_kept));
                kept_contexts.reserve(static_cast<std::size_t>(oracle_kept));
                kept_results.reserve(static_cast<std::size_t>(oracle_kept));
                for (std::size_t i = 0; i < oracle_positions_batch.size();
                     ++i) {
                    if (!oracle_accepted[i]) continue;
                    kept_indices.push_back(oracle_indices[i]);
                    kept_positions.push_back(oracle_positions_batch[i]);
                    kept_off_path.push_back(oracle_off_path_position[i]);
                    kept_contexts.push_back(oracle_context_batch[i]);
                    kept_results.push_back(oracle_results[i]);
                }
                oracle_indices.swap(kept_indices);
                oracle_positions_batch.swap(kept_positions);
                oracle_off_path_position.swap(kept_off_path);
                oracle_context_batch.swap(kept_contexts);
                oracle_results.swap(kept_results);
            }
            // The fidelity probe was taken at the original first geometry.
            // A refusal of that geometry leaves the probe pointing at a
            // row the kept batch no longer starts with.
            if (oracle_accepted.empty() || !oracle_accepted[0])
                rho_pred_gradient.resize(0);
            gpr::PhaseTimers::notePeak("after_oracle");
            if (!oracle_refused) {
                if (config.active_posterior_refits) {
                    const Eigen::Index count = oracle_positions_batch.size();
                    const Eigen::Index dof =
                        oracle_positions_batch.front().size();
                    refit_oracle_batch.R.resize(count, dof);
                    refit_oracle_batch.G.resize(count, dof);
                    for (Eigen::Index row = 0; row < count; ++row) {
                        refit_oracle_batch.R.row(row) =
                            oracle_positions_batch[row].transpose();
                        refit_oracle_batch.G.row(row) =
                            oracle_results[row].gradient.transpose();
                    }
                    for (Eigen::Index row = 0; row < count; ++row) {
                        if (!ci_active || oracle_indices[row] != ci_idx ||
                            oracle_off_path_position[row] != 0)
                            continue;
                        gpr::Observation measured;
                        measured.R = refit_oracle_batch.R.middleRows(row, 1);
                        measured.G = refit_oracle_batch.G.middleRows(row, 1);
                        (void)gp.measuredRowsAgreeWithPosterior(
                            measured, path.convergenceForceNorm(dof),
                            &ci_walk_force_error, &ci_walk_force_sd);
                        break;
                    }
                }
                result.oracle_calls +=
                    static_cast<int>(oracle_positions_batch.size());
                result.oracle_calls_outer +=
                    static_cast<int>(oracle_positions_batch.size());
                if (config.rho_trust && !oracle_results.empty() &&
                    rho_pred_gradient.size() > 0 &&
                    rho_pred_gradient.size() ==
                        oracle_results[0].gradient.size()) {
                    // Relative gradient error at the frontier row. The
                    // scale floors at conv_tol so a near-stationary true
                    // gradient cannot inflate the ratio into a spurious
                    // shrink. The radius uses the shared trust-region update
                    // with quality 1 - fidelity; this empirical error measure
                    // is separate from an actual/predicted merit ratio.
                    const double err =
                        (rho_pred_gradient - oracle_results[0].gradient).norm();
                    const double scale = std::max(
                        oracle_results[0].gradient.norm(), config.conv_tol);
                    const double fidelity = err / scale;
                    rho_last_fidelity = fidelity;
                    rho_trust_radius = detail::gradientFidelityTrustRadius(
                        config, rho_trust_radius, fidelity);
                }
                if (!oracle_results.empty() && rho_pred_gradient.size() > 0 &&
                    rho_pred_gradient.size() ==
                        oracle_results[0].gradient.size() &&
                    std::isfinite(fidelity_force_variance)) {
                    measured_variance_error =
                        (rho_pred_gradient - oracle_results[0].gradient).norm();
                    measured_variance_reported = fidelity_force_variance;
                    measured_variance_calibration =
                        detail::measuredVarianceCalibration(
                            measured_variance_error, fidelity_force_variance,
                            rho_pred_gradient.size(), gp.getSigma2());
                    const bool measured_on_band =
                        !oracle_positions_batch.empty() &&
                        oracle_indices[0] > 0 &&
                        oracle_indices[0] < path.numImages() &&
                        detail::positionsCoincide(
                            oracle_positions_batch[0],
                            path.image(oracle_indices[0]).positions);
                    drift_left_posterior = detail::keptDriftOutsidePosterior(
                        kept_certified_drift, measured_on_band,
                        measured_variance_error, fidelity_force_variance,
                        rho_pred_gradient.size(), gp.getSigma2());
                }
                for (std::size_t k = 0; k < oracle_positions_batch.size();
                     ++k) {
                    const int image_idx = oracle_indices[k];
                    const Eigen::VectorXd& oracle_positions =
                        oracle_positions_batch[k];
                    const bool off_path_position =
                        oracle_off_path_position[k] != 0;
                    // Geometry-based current-chain test: fixed-point /
                    // rejected arms still target live band positions
                    // (measured-chain sweep). The rejected flag alone must
                    // not mark those rows off-path or skip_off_path_growth
                    // drops durable training while residual force is high
                    // (Baker 01: arm=rejected, oracle_calls↑, ntrain frozen).
                    const bool geometry_is_current_path =
                        detail::positionsCoincide(
                            oracle_positions, path.image(image_idx).positions);
                    if (!off_path_position) {
                        path.image(image_idx).positions = oracle_positions;
                    }
                    const bool updates_current_path = geometry_is_current_path;
                    if (k == 0) {
                        oracle_updates_current_path = updates_current_path;
                    }
                    // A rewrite that reproduces the image's stored state
                    // bitwise changes nothing; counting it as an update
                    // suppresses the fixed-point detector and the loop
                    // replays verbatim at one wasted oracle call per outer.
                    bool oracle_state_changes = false;
                    if (updates_current_path) {
                        const auto& image_prior = path.image(image_idx);
                        oracle_state_changes =
                            !image_prior.evaluated ||
                            image_prior.energy != oracle_results[k].energy ||
                            image_prior.gradient.size() !=
                                oracle_results[k].gradient.size() ||
                            (image_prior.gradient.size() > 0 &&
                             !(image_prior.gradient.array() ==
                               oracle_results[k].gradient.array())
                                  .all());
                    }
                    const double e_oracle = oracle_results[k].energy;
                    const Eigen::VectorXd& g_oracle =
                        oracle_results[k].gradient;
                    if (config.oracle_optimization_outcome) {
                        const auto progress = oracle_force_progress.observe(
                            image_idx, g_oracle.norm());
                        if (progress) {
                            config.oracle_optimization_outcome(*progress);
                        }
                    }
                    if (adjacent_mep_recovery_active &&
                        adjacent_mep_recovery.hasPendingTrial() &&
                        image_idx == adjacent_mep_recovery.targetImage() &&
                        detail::positionsCoincide(
                            oracle_positions,
                            adjacent_mep_recovery.pendingTrialPosition())) {
                        adjacent_mep_trial.measured = true;
                        adjacent_mep_trial.energy = e_oracle;
                        adjacent_mep_trial.gradient = g_oracle;
                    }
                    if (oracle_uses_recovery_growth_proposal &&
                        recovery_model_growth_target &&
                        image_idx == recovery_model_growth_target.image_index &&
                        detail::positionsCoincide(
                            oracle_positions,
                            recovery_model_growth_target.positions)) {
                        recovery_growth_trial.measured = true;
                        recovery_growth_trial.energy = e_oracle;
                        recovery_growth_trial.gradient = g_oracle;
                        recovery_growth_trial.positions = oracle_positions;
                    }
                    if (updates_current_path) {
                        path.image(image_idx).energy = e_oracle;
                        path.image(image_idx).gradient = g_oracle;
                        path.image(image_idx).evaluated = true;
                        if (image_idx == ci_idx) {
                            current_ci_oracle_updates_path = true;
                        }
                    }
                    // Per-image dual-update: the session overload writes to
                    // both the global ~training_obs~ and to image
                    // ~image_idx~'s local set, so the per-image GP at
                    // ~image_idx~ accumulates evidence of its own
                    // neighbourhood across outer iters. Without a session
                    // there is no per-image storage; fall back to a
                    // global-only append.
                    //
                    // Every measurement enters the ledger. The planner selects
                    // a rejected proposal exactly because the ledger lacks it;
                    // withholding the row would re-select the same geometry on
                    // the next outer and spend an oracle call per outer without
                    // changing the model. Redundant rows leave through the
                    // influence pruner, not through an admission gate.
                    const bool force_quality_current_chain =
                        updates_current_path &&
                        oracle_context_batch[k].force_quality;
                    if (session) {
                        if (force_quality_current_chain) {
                            session->appendCurrentChainObservation(
                                image_idx, oracle_positions, e_oracle,
                                g_oracle);
                        } else {
                            session->appendObservation(image_idx,
                                                       oracle_positions,
                                                       e_oracle, g_oracle);
                        }
                    } else {
                        appendObservation(training_obs, oracle_positions,
                                          e_oracle, g_oracle);
                    }
                    // Oracle progress requires durable evidence across the
                    // outer-top restore and re-derivation.
                    any_oracle_path_update =
                        any_oracle_path_update ||
                        (oracle_state_changes &&
                         detail::hasPosition(training_obs, oracle_positions));
                }
                detail::throwIfOracleSessionRestartRequested(
                    config.oracle_session_restart_requested);
            }
        }

        // The inner loop already kept this drift. The oracle gradient at
        // the point it reached has a squared error larger than the
        // posterior's own expected squared error, so the mean that walked
        // there is not a force to follow. Keep the row (it is already in
        // the training set, and the refit below conditions on it) and put
        // the band back on the geometry the outer started from.
        if (drift_left_posterior) {
            const gpr::Observation& obs =
                session ? session->training_obs : training_obs;
            for (int i = 0; i < path.numImages(); ++i) {
                if (i >= static_cast<int>(outer_start_image_positions.size()))
                    break;
                path.image(i).positions =
                    outer_start_image_positions[static_cast<std::size_t>(i)];
                path.image(i).evaluated = false;
                const bool restored =
                    detail::restoreObservedImageIfPresent(obs, path.image(i));
                if (!restored) {
                    path.image(i).energy =
                        std::numeric_limits<double>::quiet_NaN();
                    if (path.image(i).gradient.size() ==
                        path.image(i).positions.size()) {
                        path.image(i).gradient.setZero();
                    }
                }
                if (i < static_cast<int>(image_observed_current.size())) {
                    image_observed_current[static_cast<std::size_t>(i)] =
                        restored ? 1 : 0;
                }
                if (i < static_cast<int>(image_evaluated.size())) {
                    image_evaluated[static_cast<std::size_t>(i)] =
                        path.image(i).evaluated ? 1 : 0;
                }
            }
            path.computeNEBForces();
            band_stepper.reset();
            oracle_updates_current_path = false;
            current_ci_oracle_updates_path = false;
            neb_log() << "[gp_oie] outer=" << outer
                      << " drift outside posterior (error "
                      << measured_variance_error << " variance "
                      << measured_variance_reported
                      << "); restored the pre-drift band\n";
        }

        if (recovery_growth_trial.measured) {
            const auto trial = detail::makeOieRecoveryGrowthTrial(
                path, fixed_image, recovery_growth_trial.positions,
                recovery_growth_trial.energy, recovery_growth_trial.gradient);
            detail::MeasuredResidualStepAssessment assessment;
            if (trial) {
                assessment = detail::assessMeasuredResidualStep(
                    trial->source_stencil_positions[1],
                    trial->source_force_vector, trial->source_force,
                    trial->positions, trial->trial_force_vector,
                    trial->trial_force, /*trial_certificate=*/true);
            }
            const bool accepted =
                trial &&
                assessment.action ==
                    detail::MeasuredResidualStepAction::Accept &&
                detail::commitOieRecoveryGrowthTrial(path, *trial);
            if (accepted) {
                recovery_growth_backtrack_target.clear();
                if (session) {
                    session->appendCurrentChainObservation(
                        fixed_image, recovery_growth_trial.positions,
                        recovery_growth_trial.energy,
                        recovery_growth_trial.gradient);
                }
                (void)recovery_stencil_anchor.reanchor(path, fixed_image_lease);
                band_stepper.reset();
                oracle_updates_current_path = true;
                any_oracle_path_update = true;
                current_ci_oracle_updates_path =
                    current_ci_oracle_updates_path || fixed_image == ci_idx;
            } else if (trial &&
                       assessment.action ==
                           detail::MeasuredResidualStepAction::Backtrack &&
                       assessment.backtrack_fraction) {
                const Eigen::VectorXd source =
                    trial->source_stencil_positions[1];
                Eigen::VectorXd backtracked =
                    source + *assessment.backtrack_fraction *
                                 (trial->positions - source);
                if (backtracked.allFinite() &&
                    !detail::positionsCoincide(backtracked, source) &&
                    !detail::hasPosition(training_obs, backtracked)) {
                    recovery_growth_backtrack_target.image_index = fixed_image;
                    recovery_growth_backtrack_target.positions =
                        std::move(backtracked);
                } else {
                    recovery_growth_backtrack_target.clear();
                    assessment.action =
                        detail::MeasuredResidualStepAction::Reject;
                }
            } else {
                recovery_growth_backtrack_target.clear();
            }
            if (config.verbose && log_rank == 0) {
                const char* action_name =
                    accepted ? "accept"
                    : assessment.action ==
                            detail::MeasuredResidualStepAction::Backtrack
                        ? "backtrack"
                        : "reject";
                neb_log() << "[gp_oie] recovery trial outer=" << outer
                          << " image=" << fixed_image << " source_F="
                          << (trial ? trial->source_force
                                    : std::numeric_limits<double>::quiet_NaN())
                          << " trial_F="
                          << (trial ? trial->trial_force
                                    : std::numeric_limits<double>::quiet_NaN())
                          << " action=" << action_name;
                if (assessment.backtrack_fraction) {
                    neb_log() << " fraction=" << *assessment.backtrack_fraction;
                }
                neb_log() << std::endl;
            }
        }

        if (adjacent_mep_trial.measured) {
            const detail::AdjacentMepTrialAssessment assessment =
                adjacent_mep_recovery.observePendingTrial(
                    path, adjacent_mep_trial.energy,
                    adjacent_mep_trial.gradient, config.conv_tol);
            auto applied_action = assessment.step.action;
            const double backtrack_fraction =
                assessment.step.backtrack_fraction.value_or(
                    std::numeric_limits<double>::quiet_NaN());
            if (applied_action == detail::MeasuredResidualStepAction::Accept) {
                if (adjacent_mep_recovery.commitPendingTrial(
                        path, adjacent_mep_trial.energy,
                        adjacent_mep_trial.gradient)) {
                    adjacent_mep_recovery.clearPendingTrial();
                    oracle_updates_current_path = true;
                    any_oracle_path_update = true;
                    recordLatestClimbRestartSnapshot(
                        adjacent_mep_recovery.ciIndex(),
                        /*from_drift=*/false);
                } else {
                    applied_action = detail::MeasuredResidualStepAction::Reject;
                    adjacent_mep_recovery.clearPendingTrial();
                }
            } else if (applied_action ==
                       detail::MeasuredResidualStepAction::Backtrack) {
                if (!std::isfinite(backtrack_fraction) ||
                    !adjacent_mep_recovery.backtrackPendingTrial(
                        backtrack_fraction)) {
                    applied_action = detail::MeasuredResidualStepAction::Reject;
                    adjacent_mep_recovery.clearPendingTrial();
                }
            } else {
                adjacent_mep_recovery.clearPendingTrial();
            }
            if (config.verbose && log_rank == 0) {
                const char* action_name =
                    applied_action == detail::MeasuredResidualStepAction::Accept
                        ? "accept"
                    : applied_action ==
                            detail::MeasuredResidualStepAction::Backtrack
                        ? "backtrack"
                        : "reject";
                neb_log() << "[gp_oie] outer=" << outer << " mep_trial: image="
                          << adjacent_mep_recovery.targetImage()
                          << " source_perp_linf="
                          << adjacent_mep_recovery.sourceResidual()
                          << " trial_perp_linf=" << assessment.residual
                          << " saddle_energy_ok="
                          << assessment.saddle_energy_certificate
                          << " action=" << action_name;
                if (applied_action ==
                    detail::MeasuredResidualStepAction::Backtrack) {
                    neb_log() << " fraction=" << backtrack_fraction;
                }
                neb_log() << std::endl;
            }
        }

        (void)secondary_idx;  // canonical OIE admits at most one image/round

        // A true force of the climbing image, or of the best evaluated
        // saddle candidate, is already under the final tolerance. Stop
        // before the refit and before any further oracle call, and return
        // that geometry. Sella checks the same way after each true
        // evaluation.
        auto acceptMeasuredCandidate = [&](int index, bool require_bracket) {
            double force = std::numeric_limits<double>::infinity();
            if (!detail::measuredForceBelowFinalTolerance(
                    path, index, config.conv_tol, require_bracket, training_obs,
                    &force))
                return false;
            result.returned_true_force = force;
            result.converged = true;
            result.convergence_status = GPNEBConvergenceStatus::ForceTolerance;
            converged_worst_idx = index;
            result.max_energy_image = index;
            result.outer_iterations = outer + 1;
            if (config.record_composition_trace) {
                OuterIterCompositionTraceRecord rec;
                rec.outer_idx = outer;
                rec.oracle_target_image = index;
                rec.max_oracle_force = path.saddleForce(index);
                rec.ci_active = ci_active;
                rec.ci_index = ci_active ? index : -1;
                rec.barrier_estimate = detail::forwardBarrierEnergy(path, index);
                rec.certificates.force_tolerance = true;
                rec.certificates.ci_force_ok = true;
                rec.theta.push_back(
                    gp.getSexpAtCovarianceFunction().getMagnSigma2());
                rec.theta.push_back(gp.getSigma2());
                const auto& length_scales =
                    gp.getSexpAtCovarianceFunction().getLengthScaleRef();
                for (Eigen::Index k = 0; k < length_scales.size(); ++k)
                    rec.theta.push_back(*(length_scales.data() + k));
                result.composition_trace.push_back(std::move(rec));
            }
            if (config.verbose && log_rank == 0) {
                neb_log() << "[gp_oie] outer=" << outer
                          << " true force " << force
                          << " at image " << index
                          << " is below tolerance " << config.conv_tol
                          << "; returning that geometry" << std::endl;
            }
            return true;
        };
        const int measured_candidate =
            (ci_active && ci_idx > 0 && ci_idx < path.numImages() - 1)
                ? ci_idx
                : detail::bestEvaluatedSaddleCandidate(path);
        if (acceptMeasuredCandidate(measured_candidate,
                                    !(ci_active && measured_candidate == ci_idx)))
            break;
        if (have_best_climb_positions &&
            std::isfinite(best_climb_ci_energy) &&
            best_climb_ci_gradient.size() > 0 &&
            path.forceMagnitude(best_climb_ci_gradient) < config.conv_tol &&
            detail::restoreOieMeasuredClimb(
                path, best_climb_positions, best_climb_ci_idx,
                best_climb_ci_energy, best_climb_ci_gradient) &&
            acceptMeasuredCandidate(best_climb_ci_idx, false)) {
            break;
        }

        // Phase 2 secondary oracle: canonical OIE uses the same
        // worst_idx slot for CI refinement.

        // Warm-start the hyperparam optimizer after the first
        // num_bigiter_initparam outer iters. Re-seeding from data
        // every iter blows away the previous fit and lets SCG land
        // in a different local minimum, producing wildly different
        // GP gradients across iters. AtomicDimer.cpp:1218-1233
        // does this for the dimer; without it the gprn NEB chain
        // oscillates between unrelated configurations even when
        // climbing-image marker reassignment is correct.
        const bool reinit_hyperparams = (outer < config.num_bigiter_initparam);
        const bool fixed_theta_refresh =
            detail::shouldUseFixedThetaRefreshForOracleBatch(
                config, config.acquisition, oracle_positions_batch.size(),
                selected_imspe_score, imspe_chain_trace, reinit_hyperparams,
                frozen_sweep, oracle_uses_rejected_proposal,
                oracle_updates_current_path, model_boundary_evidence,
                oracle_uses_recovery_growth_proposal);
        const auto refit_phase_t0 = std::chrono::steady_clock::now();
        bool conditioned_consistent_rows = false;
        if (config.active_posterior_refits) {
            gp.clearModeRefitHint();
            if (!reinit_hyperparams && refit_oracle_batch.R.rows() > 0) {
                const auto force_norm =
                    path.convergenceForceNorm(refit_oracle_batch.R.cols());
                // The kernel parameters are held only when the prediction
                // made without the acquired rows resolved them: its error and
                // its spread both lie below the convergence tolerance, so the
                // rows change no decision of the search. The conditioned
                // posterior reproduces its own rows under any kernel and
                // cannot supply that evidence; a broad or collapsed kernel
                // takes the refit, whose objective stationarity test decides
                // whether the parameters move. Coordinate-map changes and
                // rows exceeding the active-set ceiling retain their full
                // refit path.
                gpr::GaussianProcessRegression::RefitTrustReport trust_report;
                if (session && !config.attach_manifold_chart &&
                    !config.use_geodesic_prior)
                    conditioned_consistent_rows =
                        session->conditionGPOnConsistentRows(
                            refit_oracle_batch, force_norm,
                            config.adaptive_prune_max_observations,
                            config.conv_tol, &trust_report);
                if (!conditioned_consistent_rows)
                    (void)gp.configureMinimumModeRefit(
                        refit_oracle_batch, config.conv_tol, force_norm,
                        &trust_report);
            }
        }
        // The posterior and image-row indices must describe the retained set.
        // A trusted correction retains the full-fit prefix. Pruning belongs
        // to a full refit so it cannot discard data owned by the background.
        int ceiling_dropped = 0;
        if (session != nullptr && config.adaptive_prune_max_observations > 0 &&
            path.numImages() > 0 && !gp.hasPendingActivePosteriorRefit() &&
            !gp.hasPendingResidualModelRefit()) {
            gpr::Coord ceiling_band(path.numImages(),
                                    path.image(0).positions.size());
            for (int i = 0; i < path.numImages(); ++i) {
                ceiling_band.row(i) = path.image(i).positions.transpose();
            }
            ceiling_dropped = session->boundActiveSetToBand(
                ceiling_band, config.adaptive_prune_max_observations);
            if (ceiling_dropped > 0) {
                neb_log() << "[ceiling] outer=" << outer
                          << " dropped=" << ceiling_dropped
                          << " ntrain=" << training_obs.R.rows() << "\n";
            }
        }
        if (!oracle_positions_batch.empty() || ceiling_dropped > 0) {
            if (!config.local_tier_classic)
                detail::attachClassicGlobalManifoldChart(config, path, session,
                                                         gp, training_obs);
            if (conditioned_consistent_rows) {
                ++result.fixed_theta_refreshes;
            } else if (config.active_posterior_refits) {
                if (session) {
                    session->refitGP(reinit_hyperparams);
                } else {
                    gp.setHyperparameters(
                        training_obs, atoms_config, reinit_hyperparams,
                        reinit_hyperparams, reinit_hyperparams);
                    gp.optimize(training_obs);
                }
                ++result.hyperparameter_refits;
            } else if (fixed_theta_refresh) {
                if (session) {
                    session->refreshCovarianceCache();
                } else {
                    gp.updateModelWithFullData(training_obs);
                }
                ++result.fixed_theta_refreshes;
            } else {
                if (session) {
                    if (!reinit_hyperparams) {
                        // Every profile takes the training-revision
                        // cadence gate in refreshCovarianceCache: a
                        // full SCG on every append random-walks the
                        // sloppy magnitude/lengthscale valley, the
                        // surface breathes with theta, and the band
                        // re-equilibrates to each new surface (09/17:
                        // mag2 swings 2-3x between consecutive outers
                        // with the barrier tracking it). On the
                        // extended profile the per-append SCG is also
                        // the outer-iteration wall once ntrain grows:
                        // O(iters * n^3) per outer, 30-70 s per outer
                        // at ntrain ~ 100 on the Baker campaign cells
                        // that never enter the inner loop.
                        session->refreshCovarianceCache();
                    } else {
                        session->refitGP(reinit_hyperparams);
                        gpr::PhaseTimers::notePeak("after_refit");
                        // No MAD amplitude clamp; see cold-start refit
                        // note.
                    }
                } else {
                    gp.setHyperparameters(
                        training_obs, atoms_config, reinit_hyperparams,
                        reinit_hyperparams, reinit_hyperparams);
                    gp.optimize(training_obs);
                }
                ++result.hyperparameter_refits;
            }
        }
        phase_refit_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          refit_phase_t0)
                .count();
        // Force gates use the refit posterior for unevaluated images
        // while retaining oracle data installed on the accepted band.
        const int ci_marker_before_refit =
            detail::activeClimbingMarkerIndex(path);
        const auto path_phase_t0 = std::chrono::steady_clock::now();
        (void)refreshGpPath(/*preserve_evaluated=*/true);
        phase_path_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          path_phase_t0)
                .count();
        detail::refreshOieClimbingImageAfterRefit(
            config, path, ci_active, ci_candidate_idx, ci_marker_before_refit,
            protected_oie_ci_idx, per_image_var, uncertainty_threshold,
            climb_change);
        const bool measured_anchor_improved_after_refit =
            updateMeasuredAnchor();
        if (detail::shouldProtectMeasuredProposalRestart(
                fixed_point_applied_kind != FixedPointProposalKind::None,
                measured_anchor_improved_before_refit,
                measured_anchor_improved_after_refit)) {
            if (ci_active) {
                recordLatestClimbRestartSnapshot(
                    detail::selectOieClimbingImageIndex(ci_active, path),
                    /*from_drift=*/false);
            } else {
                latest_equal_positions = snapshotPathPositions();
                have_latest_equal_positions = true;
            }
            measured_reparam_restart_protected = true;
        }

        // ---- Convergence check (Acq. 2: variance + force) -----------
        //
        // Two simultaneous gates:
        //   1. max chain GP posterior variance < unc_convergence
        //      (the surrogate is everywhere-confident on the
        //      relaxed chain),
        //   2. max NEB-force across ALL intermediate images
        //      < conv_tol. Each image's NEB-force uses oracle
        //      gradient when path.image(i).evaluated, otherwise
        //      the GP-predicted gradient stored on the image; a
        //      one-image gate at worst_idx admits false convergence
        //      whenever the acquisition picks a low-force image
        //      for information rather than for residual gradient.
        const int n_imgs = path.numImages();
        auto wholeBandMaxNebForce = [&]() {
            path.computeNEBForces();
            double max_force = 0.0;
            int max_force_idx = -1;
            for (int i = 1; i < n_imgs - 1; ++i) {
                const double fi = path.nebForceMagnitude(i);
                if (std::isfinite(fi) && fi > max_force) {
                    max_force = fi;
                    max_force_idx = i;
                }
            }
            return std::make_pair(max_force, max_force_idx);
        };
        auto [max_oracle_force, max_oracle_force_idx] = wholeBandMaxNebForce();
        // The batch can hold stencil or sweep confirmations with no
        // planner pick (worst_idx = -1); batch[0]'s path update then
        // says nothing about a worst image, and nebForce(-1) is out
        // of bounds.
        double oracle_target_force =
            (oracle_updates_current_path && worst_idx > 0 &&
             worst_idx < n_imgs - 1)
                ? path.nebForceMagnitude(worst_idx)
                : std::numeric_limits<double>::infinity();
        if (current_ci_oracle_updates_path && ci_idx > 0 &&
            ci_idx < n_imgs - 1) {
            current_ci_oracle_force_vector = path.nebForce(ci_idx);
            current_ci_oracle_force = current_ci_oracle_force_vector.norm();
            current_ci_oracle_position = path.image(ci_idx).positions;
        }
        for (int i = 0; i < n_imgs; ++i) {
            if (path.image(i).evaluated) {
                if (i >= static_cast<int>(image_evaluated.size())) {
                    image_evaluated.resize(n_imgs, 0);
                }
                image_evaluated[i] = 1;
            }
        }
        const double ci_activation_oracle_force =
            detail::oieCurrentTrueForceCertificate(path, image_evaluated,
                                                   image_observed_current);
        f0_baseline = detail::updateInitialForceBaseline(
            f0_baseline, ci_activation_oracle_force, ci_active);
        const bool ci_was_active = ci_active;
        const bool post_oracle_ci_band_force_gate_ready =
            ci_active ||
            detail::shouldActivateClimbingImage(
                config, /*ci_active=*/false, outer, relaxation_inner,
                f0_baseline, ci_candidate_variance);
        const auto post_oracle_activation_state =
            detail::updateOieClimbingImageActivation(
                config, path, ci_active, per_image_var, config.ucb_kappa,
                uncertainty_threshold,
                protected_oie_ci_idx > 0 ? protected_oie_ci_idx
                : transition_focal_handoff
                    ? config.oracle_transition_focal_image
                    : -1,
                post_oracle_ci_band_force_gate_ready);
        ci_active = post_oracle_activation_state.ci_active;
        ci_idx = post_oracle_activation_state.ci_idx;
        if (!ci_was_active && ci_active) {
            const auto refreshed_force = wholeBandMaxNebForce();
            max_oracle_force = refreshed_force.first;
            max_oracle_force_idx = refreshed_force.second;
            oracle_target_force = oracle_updates_current_path
                                      ? path.nebForceMagnitude(worst_idx)
                                      : std::numeric_limits<double>::infinity();
        }
        current_ci_oracle_updates_path = false;
        if (ci_idx > 0 && ci_idx < n_imgs - 1) {
            for (std::size_t k = 0; k < oracle_indices.size(); ++k) {
                if (oracle_off_path_position[k] == 0 &&
                    oracle_indices[k] == ci_idx) {
                    current_ci_oracle_updates_path = true;
                    current_ci_oracle_force_vector = path.nebForce(ci_idx);
                    current_ci_oracle_force =
                        current_ci_oracle_force_vector.norm();
                    current_ci_oracle_position = path.image(ci_idx).positions;
                    break;
                }
            }
        }
        if (std::isfinite(oracle_target_force) && oracle_target_force > 0.0) {
            smallest_oracle_force =
                std::min(smallest_oracle_force, oracle_target_force);
        }
        result.max_force_history.push_back(max_oracle_force);
        // Best-path tracking (CatLearn ML-NEB; see best_path_positions
        // decl above). Snapshot the band whenever this outer's WHOLE-BAND
        // max NEB force (max over every intermediate image, true gradient
        // where evaluated else GP) is the lowest seen. The whole-band max
        // -- not the picked image's force -- is the merit because the
        // divergence that must be rejected is a single non-picked image
        // collapsing into a GP-extrapolation region (force spiking to
        // 1e3-1e4 eV/A while the picked image stays low); tracking only
        // the picked image's force is blind to it. The outer-loop-top
        // restore relaxes from this snapshot, so a band with any exploded
        // image never becomes the anchor.
        if (std::isfinite(max_oracle_force) && max_oracle_force > 0.0 &&
            max_oracle_force < best_oracle_force &&
            detail::bandBracketsSaddle(path)) {
            best_oracle_force = max_oracle_force;
            best_path_positions = snapshotPathPositions();
        }
        if (std::isfinite(max_oracle_force) && max_oracle_force > 0.0) {
            last_outer_oracle_force = max_oracle_force;
        }
        const double current_ci_merit_force = detail::oieClimbMeritForce(
            ci_active,
            current_ci_oracle_updates_path ? true : oracle_updates_current_path,
            current_ci_oracle_updates_path ? ci_idx : worst_idx, ci_idx,
            current_ci_oracle_updates_path ? current_ci_oracle_force
                                           : oracle_target_force,
            max_oracle_force, max_oracle_force_idx,
            detail::shouldUseCiOnlyClimbMerit(
                /*mmf_handoff_snapshot=*/false,
                config.climbing_image_converged_only));
        if (detail::shouldRetainOieBestClimbSnapshot(
                ci_active, current_ci_merit_force, best_climb_oracle_force,
                detail::hasTruePesSaddleEnergyCertificate(path, ci_idx,
                                                          config.conv_tol),
                climbRestartBarrier(ci_idx), best_climb_barrier)) {
            best_climb_oracle_force = current_ci_merit_force;
            recordBestClimbRestartSnapshot(ci_idx);
        }
        result.outer_iterations = outer + 1;

        if (config.record_band_trace) {
            auto capture = [&](gpr::GaussianProcessRegression& model) {
                result.band_trace.push_back(
                    captureOieBandTrace(path, model, outer, per_image_var,
                                        config.record_band_trace_geometry));
            };
            if (session) {
                auto model = session->acquireGlobalModel();
                capture(model.gp());
            } else {
                capture(gp);
            }
        }

        // Canonical OIE convergence + sweep control (Koistinen 2017 /
        // 2019 atomic_GP_NEB_OIE.m N_uneval==0 gate). Count the
        // intermediate images that still lack TRUE oracle data at
        // their current geometry. Posterior certification spares
        // oracle calls in the exploring arms, but a convergence
        // claim is a statement about the true PES: an image whose
        // only evidence is the surrogate's own confidence does not
        // count as confirmed, otherwise a smooth seed GP certifies
        // the whole band and the N_uneval==0 gate accepts an
        // unrelaxed chain with a surrogate barrier.
        int n_uneval = 0;
        double max_true_force_eval = 0.0;
        bool has_true_force_eval = false;
        for (int i = 1; i < n_imgs - 1; ++i) {
            const bool observed_current_i =
                i < static_cast<int>(image_observed_current.size()) &&
                image_observed_current[i] != 0;
            if (!path.image(i).evaluated && !observed_current_i) {
                ++n_uneval;
            } else {
                const double fi = path.nebForceMagnitude(i);
                if (std::isfinite(fi) && fi > max_true_force_eval) {
                    max_true_force_eval = fi;
                }
                if (std::isfinite(fi)) {
                    has_true_force_eval = true;
                }
            }
        }
        const int conv_ci_idx =
            detail::selectOieClimbingImageIndex(ci_active, path);
        if (ci_active && config.climbing_image_converged_only &&
            conv_ci_idx > 0 && conv_ci_idx < n_imgs - 1) {
            (void)detail::restoreObservedImageIfPresent(
                training_obs, path.image(conv_ci_idx));
        }
        // Saddle convergence uses the oracle force at the climbing image's
        // current positions. A gradient left behind by a step that this
        // image no longer occupies is not that force.
        double ci_force_now = std::numeric_limits<double>::infinity();
        if (conv_ci_idx > 0 && conv_ci_idx < n_imgs - 1) {
            double measured = std::numeric_limits<double>::infinity();
            if (detail::adoptMeasuredOracleRow(path, conv_ci_idx, training_obs,
                                               &measured)) {
                ci_force_now = measured;
            }
        }
        continuation_rewards.observe(continuationMerit());
        // CI-image GP fixed-point trap: the climbing image's own GP
        // NEB force has fallen below inner_conv_tol while its true
        // oracle force stays above conv_tol -- the surrogate is
        // confidently wrong at the CI. Consumed by the dimer hook.
        const bool ci_gp_min_trap =
            (current_ci_oracle_updates_path || oracle_updates_current_path) &&
            detail::shouldFlagGpMinTrap(
                ci_candidate_gp_force,
                current_ci_oracle_updates_path ? current_ci_oracle_force
                                               : oracle_target_force,
                config.conv_tol, config.inner_conv_tol, inner_exit);
        if (detail::shouldInvalidateOieClimbRestartSnapshot(
                ci_active,
                current_ci_oracle_updates_path ? true
                                               : oracle_updates_current_path,
                current_ci_oracle_updates_path ? ci_idx : worst_idx,
                ci_candidate_idx, ci_candidate_gp_force,
                current_ci_oracle_updates_path ? current_ci_oracle_force
                                               : oracle_target_force,
                config.conv_tol, config.inner_conv_tol, inner_exit)) {
            clearLatestClimbRestartSnapshot();
        }
        // CI-only convergence requires a true gradient at this geometry.
        // Off-saddle spring residuals do not determine saddle stationarity.
        const bool ci_true_saddle_energy_ok =
            detail::hasTruePesSaddleEnergyCertificate(path, conv_ci_idx,
                                                      config.conv_tol);
        const bool same_previous_ci_oracle =
            previous_ci_oracle_index &&
            *previous_ci_oracle_index == conv_ci_idx;
        const double previous_ci_oracle_force_norm =
            previous_ci_oracle_force ? previous_ci_oracle_force->norm()
                                     : std::numeric_limits<double>::infinity();
        const bool ci_true_force_worsened =
            detail::shouldApplyOieTrueForceBbCorrection(
                ci_active, current_ci_oracle_updates_path, conv_ci_idx,
                previous_ci_oracle_index.value_or(-1), current_ci_oracle_force,
                previous_ci_oracle_force_norm, ci_true_saddle_energy_ok);
        const double model_noise_tol =
            detail::effectiveModelNoiseTolerance(config);
        auto refreshAdjacentMepRecovery = [&]() {
            if (classic_oie_relaxation &&
                config.climbing_image_converged_only) {
                adjacent_mep_recovery.clear();
                return false;
            }
            const int target = detail::selectOieAdjacentMepRecoveryTarget(
                ci_active, fixed_image > 0, path, conv_ci_idx, config.conv_tol,
                model_noise_tol);
            if (target > 0) {
                return adjacent_mep_recovery.arm(path, conv_ci_idx, target,
                                                 model_noise_tol);
            }
            adjacent_mep_recovery.clear();
            return false;
        };
        (void)refreshAdjacentMepRecovery();
        bool lower_barrier_checked = false;
        auto lower_barrier_action = detail::OieLowerBarrierAction::KeepCurrent;
        bool ci_adjacent_mep_checked = false;
        bool ci_adjacent_mep_ok = false;
        // Composition-level outer-iter trace (opt-in golden harness).
        // Filled once per outer with deterministic decision-state fields;
        // pushed on every exit path of this outer (converge breaks + fall
        // through). See OuterIterCompositionTrace.h.
        bool composition_trace_pushed = false;
        OuterIterCompositionTraceRecord composition_rec;
        if (config.record_composition_trace) {
            composition_rec.outer_idx = outer;
            composition_rec.oracle_target_image = worst_idx;
            composition_rec.max_oracle_force = max_oracle_force;
            composition_rec.n_uneval = n_uneval;
            composition_rec.ci_active = ci_active;
            composition_rec.ci_index = ci_active ? conv_ci_idx : -1;
            {
                const int hi_bar =
                    detail::selectOieClimbingImageIndex(ci_active, path);
                composition_rec.barrier_estimate =
                    detail::forwardBarrierEnergy(path, hi_bar);
            }
            composition_rec.theta.clear();
            composition_rec.theta.push_back(
                gp.getSexpAtCovarianceFunction().getMagnSigma2());
            composition_rec.theta.push_back(gp.getSigma2());
            {
                const auto& ls =
                    gp.getSexpAtCovarianceFunction().getLengthScaleRef();
                for (Eigen::Index k = 0; k < ls.size(); ++k)
                    composition_rec.theta.push_back(*(ls.data() + k));
            }
            composition_rec.certificates.n_uneval_zero = (n_uneval == 0);
            composition_rec.certificates.mep_force_ok =
                (max_oracle_force < model_noise_tol);
            composition_rec.certificates.ci_force_ok =
                (!ci_active || ci_force_now < model_noise_tol);
            composition_rec.certificates.true_saddle_energy =
                ci_true_saddle_energy_ok;
            // ci_adjacent_perp is evaluated only on the CI-only path when
            // the force is already below tol; default false until then.
            composition_rec.certificates.ci_adjacent_perp = false;
        }
        auto push_composition_trace = [&]() {
            if (!config.record_composition_trace || composition_trace_pushed)
                return;
            composition_trace_pushed = true;
            result.composition_trace.push_back(composition_rec);
        };
        if (detail::shouldAcceptOieCiOnlyConvergence(
                pending_band_action.active(), ci_active,
                config.climbing_image_converged_only,
                conv_ci_idx > 0 && conv_ci_idx < n_imgs - 1 &&
                    path.image(conv_ci_idx).evaluated,
                ci_true_saddle_energy_ok, belowPathCeiling(conv_ci_idx),
                ci_force_now, model_noise_tol)) {
            result.converged = true;
            result.convergence_status =
                detail::convergenceStatusForCurrentTolerance(config);
            converged_worst_idx = conv_ci_idx;
            if (config.record_composition_trace) {
                composition_rec.certificates.certified_ci_only_branch = true;
                composition_rec.certificates.ci_force_ok = true;
                composition_rec.certificates.ci_adjacent_perp =
                    detail::ciAdjacentPerpendicularForceConverged(
                        path, conv_ci_idx, model_noise_tol);
            }
            push_composition_trace();
            break;
        }
        // Proactive collapse restore: a force-quiet CI on a barrier that
        // dropped well below a retained certified climb is a shoulder, not
        // a new pass. Restore the best climb even when the collapsed path
        // fails the local-max energy certificate (Baker 01 outer~28: bar
        // 1.4 with F_ci~0 while best is ~2.16). Without this, the accept
        // path never runs and OIE thrashs the shoulder.
        //
        // A collapse can also present NOT force-quiet: a non-picked image
        // detonates into a GP-extrapolation valley, the barrier drops far
        // below the retained certified climb, the CI energy certificate
        // breaks, and the band posterior variance blows past the ceiling
        // (exothermic Diels-Alder: bar 0.09 vs retained ~1.1 with the CI
        // still at force ~0.4). The retained CERTIFIED bracket outranks
        // an unconfident collapsed state, so the lower-barrier decision
        // must also be consulted in that signature; its own logic still
        // refuses to restore over a certified or pending true-PES local
        // maximum.
        const bool ci_force_quiet =
            std::isfinite(ci_force_now) && ci_force_now < model_noise_tol;
        const bool band_collapse_unconfident =
            !ci_true_saddle_energy_ok &&
            !detail::posteriorVarianceConverged(max_chain_var,
                                                uncertainty_threshold);
        // The surrogate relaxation carried the band above the best measured
        // climb by more than the posterior can explain.
        const double band_spread =
            std::isfinite(max_chain_var) && max_chain_var > 0.0
                ? std::sqrt(max_chain_var)
                : std::numeric_limits<double>::quiet_NaN();
        const bool band_excursion =
            have_best_climb_positions && std::isfinite(band_spread) &&
            std::isfinite(best_climb_barrier) &&
            climbRestartBarrier(conv_ci_idx) - best_climb_barrier >
                std::sqrt(2.0) * band_spread;
        if (ci_active && config.climbing_image_converged_only &&
            have_best_climb_positions &&
            (ci_force_quiet || band_collapse_unconfident || band_excursion)) {
            const double cur_bar_now = climbRestartBarrier(conv_ci_idx);
            detail::OieLowerBarrierEvidence current_evidence;
            current_evidence.true_pes_local_max = ci_true_saddle_energy_ok;
            lower_barrier_checked = true;
            lower_barrier_action = decideRestoreByThompson(
                detail::selectOieLowerBarrierAction(
                    have_best_climb_positions, best_climb_ci_idx,
                    best_climb_barrier, best_climb_oracle_force, cur_bar_now,
                    current_evidence, band_spread),
                continuationMerit());
            if (lower_barrier_action ==
                    detail::OieLowerBarrierAction::RestoreCertifiedBest &&
                detail::restoreOieMeasuredClimb(
                    path, best_climb_positions, best_climb_ci_idx,
                    best_climb_ci_energy, best_climb_ci_gradient)) {
                // Recovery anchors belong to the geometry they measured.
                recovery_stencil_anchor.clear();
                recovery_growth_backtrack_target.clear();
                adjacent_mep_recovery.clear();
                path.computeNEBForces();
                band_stepper.reset();
                frozen_sweep = false;
                // The retained climb supplies its own measurement. Acquire
                // missing neighbors once for this retained barrier.
                if (best_climb_ci_idx > 0 &&
                    best_climb_ci_idx < path.numImages() - 1 &&
                    !(best_climb_barrier == last_restore_stencil_barrier)) {
                    last_restore_stencil_barrier = best_climb_barrier;
                    // The accept certificate is band-wide, so refresh
                    // every interior image of the restored geometry
                    // with true oracle data before certifying.
                    std::vector<int> rest_targets;
                    for (int ti = 1; ti < path.numImages() - 1; ++ti) {
                        // Climbing-image-only convergence reads the two
                        // neighbours; the rest of the band is not bought.
                        if (config.climbing_image_converged_only &&
                            std::abs(ti - best_climb_ci_idx) > 1) {
                            continue;
                        }
                        if (path.image(ti).evaluated) continue;
                        // A row already bought at exactly this position
                        // is the same observation of the same PES: restore
                        // it from the training set instead of purchasing it
                        // again.
                        if (session &&
                            detail::restoreObservedImageIfPresent(
                                session->training_obs, path.image(ti))) {
                            continue;
                        }
                        if (oracleGeometryRefused(path.image(ti).positions))
                            continue;
                        rest_targets.push_back(ti);
                    }
                    if (!rest_targets.empty()) {
                        std::vector<Eigen::VectorXd> rest_pos;
                        rest_pos.reserve(rest_targets.size());
                        std::vector<NEBOracleEvaluationContext> rest_ctx;
                        rest_ctx.reserve(rest_targets.size());
                        for (const int ti: rest_targets) {
                            rest_pos.push_back(path.image(ti).positions);
                            NEBOracleEvaluationContext ctx;
                            ctx.image_index = ti;
                            ctx.force_quality = true;
                            ctx.current_chain_certificate = true;
                            ctx.force_stencil = true;
                            rest_ctx.push_back(ctx);
                        }
                        std::vector<char> rest_measured;
                        const auto rest_res = evaluateBandTargets(
                            rest_pos, &rest_ctx, rest_measured);
                        result.oracle_calls +=
                            static_cast<int>(rest_targets.size());
                        result.oracle_calls_outer +=
                            static_cast<int>(rest_targets.size());
                        for (std::size_t k = 0; k < rest_targets.size(); ++k) {
                            if (!rest_measured[k]) continue;
                            const int ti = rest_targets[k];
                            path.image(ti).energy = rest_res[k].energy;
                            path.image(ti).gradient = rest_res[k].gradient;
                            path.image(ti).evaluated = true;
                            if (session) {
                                session->appendObservation(
                                    ti, path.image(ti).positions,
                                    rest_res[k].energy, rest_res[k].gradient);
                            }
                        }
                        if (session) session->refreshCovarianceCache();
                    }
                    path.computeNEBForces();
                    const auto f_rest = path.nebForce(best_climb_ci_idx);
                    const double rest_ci_f =
                        f_rest.size() > 0
                            ? path.saddleForce(best_climb_ci_idx)
                            : std::numeric_limits<double>::infinity();
                    if (!pending_band_action.active() &&
                        belowPathCeiling(best_climb_ci_idx) &&
                        detail::hasTruePesSaddleEnergyCertificate(
                            path, best_climb_ci_idx, config.conv_tol) &&
                        (config.climbing_image_converged_only ||
                         detail::bandPerpendicularForceConverged(
                             path, model_noise_tol)) &&
                        std::isfinite(rest_ci_f) &&
                        rest_ci_f < model_noise_tol) {
                        result.converged = true;
                        result.convergence_status =
                            detail::convergenceStatusForCurrentTolerance(
                                config);
                        converged_worst_idx = best_climb_ci_idx;
                        if (config.record_composition_trace) {
                            composition_rec.certificates
                                .certified_ci_only_branch = true;
                            composition_rec.certificates.true_saddle_energy =
                                true;
                            composition_rec.certificates.ci_adjacent_perp =
                                detail::ciAdjacentPerpendicularForceConverged(
                                    path, best_climb_ci_idx, model_noise_tol);
                        }
                        push_composition_trace();
                        break;
                    }
                }
                recordLatestClimbRestartSnapshot(best_climb_ci_idx,
                                                 /*from_drift=*/false);
                push_composition_trace();
                // Force decisions below refer to the displaced band.
                continue;
            }
        }
        if (!pending_band_action.active() && ci_active &&
            config.climbing_image_converged_only && !ci_true_saddle_energy_ok &&
            !oracle_performed && std::isfinite(ci_force_now) &&
            ci_force_now < model_noise_tol) {
            // A force-quiet climbing image that the true-PES energy
            // certificate refutes, with nothing acquired this outer, leaves
            // the loop refitting the same model forever (12_ethane: 128
            // outers at 0.028 eV/A with arm none, the marker on a 2.98 eV
            // shoulder while a measured image sat higher). The marker
            // follows the highest measured interior image; the climb
            // restarts there on the next outer.
            const int marker_before = conv_ci_idx;
            detail::refreshOieClimbingImageMarker(ci_active, path);
            const int marker_after = detail::activeClimbingMarkerIndex(path);
            if (marker_after != marker_before && marker_after > 0) {
                clearLatestClimbRestartSnapshot();
                if (log_rank == 0)
                    neb_log()
                        << "[ci-marker] outer=" << outer
                        << " energy certificate refuted image " << marker_before
                        << "; climbing marker moved to image " << marker_after
                        << std::endl;
            }
        }
        if (!pending_band_action.active() && ci_active &&
            config.climbing_image_converged_only && ci_true_saddle_energy_ok &&
            std::isfinite(ci_force_now) && ci_force_now < model_noise_tol) {
            // CI force under effective model-noise tol (mat26 HCN: CI
            // ~0.21, status model-noise floor, bar 2.165). Fill adj stencil
            // and require MEP adj-perp. Collapsed lower-barrier shoulders
            // are resolved through the typed lower-barrier policy.
            std::vector<char> conv_image_evaluated(
                static_cast<std::size_t>(path.numImages()), 0);
            std::vector<char> conv_image_observed_current(
                static_cast<std::size_t>(path.numImages()), 0);
            for (int i = 0; i < path.numImages(); ++i) {
                const auto& img = path.image(i);
                if (img.evaluated && img.gradient.size() > 0) {
                    conv_image_evaluated[static_cast<std::size_t>(i)] = 1;
                    conv_image_observed_current[static_cast<std::size_t>(i)] =
                        1;
                }
            }
            // Neighbour energies establish the measured saddle bracket.
            // Their force residuals remain diagnostics in the CI-only phase.
            std::vector<int> missing_conv_stencil;
            for (int i = conv_ci_idx - 1; i <= conv_ci_idx + 1; i += 2) {
                if (i < 1 || i >= path.numImages() - 1) continue;
                if (conv_image_evaluated[static_cast<std::size_t>(i)] == 0 &&
                    !oracleGeometryRefused(path.image(i).positions)) {
                    missing_conv_stencil.push_back(i);
                }
            }
            if (!missing_conv_stencil.empty()) {
                std::vector<Eigen::VectorXd> stencil_positions;
                stencil_positions.reserve(missing_conv_stencil.size());
                std::vector<NEBOracleEvaluationContext> stencil_contexts;
                stencil_contexts.reserve(missing_conv_stencil.size());
                for (const int stencil_idx: missing_conv_stencil) {
                    stencil_positions.push_back(
                        path.image(stencil_idx).positions);
                    NEBOracleEvaluationContext ctx;
                    ctx.image_index = stencil_idx;
                    ctx.force_quality = true;
                    ctx.current_chain_certificate = true;
                    ctx.force_stencil = true;
                    stencil_contexts.push_back(ctx);
                }
                std::vector<char> stencil_measured;
                const auto stencil_results = evaluateBandTargets(
                    stencil_positions, &stencil_contexts, stencil_measured);
                result.oracle_calls +=
                    static_cast<int>(missing_conv_stencil.size());
                result.oracle_calls_outer +=
                    static_cast<int>(missing_conv_stencil.size());
                int stencil_appended = 0;
                for (std::size_t k = 0; k < missing_conv_stencil.size(); ++k) {
                    if (!stencil_measured[k]) continue;
                    const int image_idx = missing_conv_stencil[k];
                    const double e_oracle = stencil_results[k].energy;
                    const Eigen::VectorXd& g_oracle =
                        stencil_results[k].gradient;
                    path.image(image_idx).energy = e_oracle;
                    path.image(image_idx).gradient = g_oracle;
                    path.image(image_idx).evaluated = true;
                    if (session) {
                        session->appendObservation(
                            image_idx, path.image(image_idx).positions,
                            e_oracle, g_oracle);
                        ++stencil_appended;
                    }
                }
                // Session training rows and the shared distributed
                // Cholesky factor must remain size-consistent before any
                // GP variance probe or relaxation solve.
                if (session && stencil_appended > 0) {
                    session->refreshCovarianceCache();
                }
                path.computeNEBForces();
                if (conv_ci_idx > 0 && conv_ci_idx < path.numImages() - 1) {
                    ci_force_now = path.saddleForce(conv_ci_idx);
                }
            }
            if (detail::shouldAcceptOieCiOnlyConvergence(
                    pending_band_action.active(), ci_active,
                    config.climbing_image_converged_only,
                    path.image(conv_ci_idx).evaluated,
                    detail::hasTruePesSaddleEnergyCertificate(path, conv_ci_idx,
                                                              config.conv_tol),
                    belowPathCeiling(conv_ci_idx), ci_force_now,
                    model_noise_tol)) {
                result.converged = true;
                result.convergence_status =
                    detail::convergenceStatusForCurrentTolerance(config);
                converged_worst_idx = conv_ci_idx;
                if (config.record_composition_trace) {
                    composition_rec.certificates.certified_ci_only_branch =
                        true;
                    composition_rec.certificates.ci_force_ok = true;
                    composition_rec.certificates.ci_adjacent_perp =
                        detail::ciAdjacentPerpendicularForceConverged(
                            path, conv_ci_idx, model_noise_tol);
                }
                push_composition_trace();
                break;
            }
            const bool adj_perp_ok =
                std::isfinite(ci_force_now) && ci_force_now < model_noise_tol &&
                detail::ciAdjacentPerpendicularForceConverged(path, conv_ci_idx,
                                                              model_noise_tol);
            ci_adjacent_mep_checked = true;
            ci_adjacent_mep_ok = adj_perp_ok;
            (void)refreshAdjacentMepRecovery();
            if (config.record_composition_trace) {
                composition_rec.certificates.ci_adjacent_perp = adj_perp_ok;
                composition_rec.certificates.ci_force_ok =
                    (ci_force_now < model_noise_tol);
            }
            const double current_accept_barrier =
                climbRestartBarrier(conv_ci_idx);
            detail::OieLowerBarrierEvidence current_evidence;
            current_evidence.true_pes_local_max = ci_true_saddle_energy_ok;
            current_evidence.adjacent_mep_checked = true;
            current_evidence.adjacent_mep = adj_perp_ok;
            lower_barrier_checked = true;
            lower_barrier_action = decideRestoreByThompson(
                detail::selectOieLowerBarrierAction(
                    have_best_climb_positions, best_climb_ci_idx,
                    best_climb_barrier, best_climb_oracle_force,
                    current_accept_barrier, current_evidence),
                continuationMerit());
            if (adj_perp_ok &&
                lower_barrier_action ==
                    detail::OieLowerBarrierAction::RestoreCertifiedBest &&
                have_best_climb_positions) {
                if (detail::restoreOieMeasuredClimb(
                        path, best_climb_positions, best_climb_ci_idx,
                        best_climb_ci_energy, best_climb_ci_gradient)) {
                    // Recovery anchors belong to the geometry they measured.
                    recovery_stencil_anchor.clear();
                    recovery_growth_backtrack_target.clear();
                    adjacent_mep_recovery.clear();
                    path.computeNEBForces();
                    band_stepper.reset();
                    frozen_sweep = false;
                    if (best_climb_ci_idx > 0 &&
                        best_climb_ci_idx < path.numImages() - 1 &&
                        !(best_climb_barrier == last_restore_stencil_barrier)) {
                        last_restore_stencil_barrier = best_climb_barrier;
                        // Band-wide certificate: refresh every interior
                        // image of the restored geometry.
                        std::vector<int> rest_targets;
                        for (int ti = 1; ti < path.numImages() - 1; ++ti) {
                            if (config.climbing_image_converged_only &&
                                std::abs(ti - best_climb_ci_idx) > 1) {
                                continue;
                            }
                            if (path.image(ti).evaluated) continue;
                            // Same reuse rule as the restore path above.
                            if (session &&
                                detail::restoreObservedImageIfPresent(
                                    session->training_obs, path.image(ti))) {
                                continue;
                            }
                            if (oracleGeometryRefused(path.image(ti).positions))
                                continue;
                            rest_targets.push_back(ti);
                        }
                        if (!rest_targets.empty()) {
                            std::vector<Eigen::VectorXd> rest_pos;
                            rest_pos.reserve(rest_targets.size());
                            std::vector<NEBOracleEvaluationContext> rest_ctx;
                            rest_ctx.reserve(rest_targets.size());
                            for (const int ti: rest_targets) {
                                rest_pos.push_back(path.image(ti).positions);
                                NEBOracleEvaluationContext ctx;
                                ctx.image_index = ti;
                                ctx.force_quality = true;
                                ctx.current_chain_certificate = true;
                                ctx.force_stencil = true;
                                rest_ctx.push_back(ctx);
                            }
                            std::vector<char> rest_measured;
                            const auto rest_res = evaluateBandTargets(
                                rest_pos, &rest_ctx, rest_measured);
                            result.oracle_calls +=
                                static_cast<int>(rest_targets.size());
                            result.oracle_calls_outer +=
                                static_cast<int>(rest_targets.size());
                            for (std::size_t k = 0; k < rest_targets.size();
                                 ++k) {
                                if (!rest_measured[k]) continue;
                                const int ti = rest_targets[k];
                                path.image(ti).energy = rest_res[k].energy;
                                path.image(ti).gradient = rest_res[k].gradient;
                                path.image(ti).evaluated = true;
                                if (session) {
                                    session->appendObservation(
                                        ti, path.image(ti).positions,
                                        rest_res[k].energy,
                                        rest_res[k].gradient);
                                }
                            }
                            if (session) session->refreshCovarianceCache();
                        }
                        path.computeNEBForces();
                        const auto f_rest = path.nebForce(best_climb_ci_idx);
                        const double rest_ci_f =
                            f_rest.size() > 0
                                ? path.saddleForce(best_climb_ci_idx)
                                : std::numeric_limits<double>::infinity();
                        const bool rest_energy_ok =
                            detail::hasTruePesSaddleEnergyCertificate(
                                path, best_climb_ci_idx, config.conv_tol);
                        const bool rest_adj_ok =
                            config.climbing_image_converged_only ||
                            detail::bandPerpendicularForceConverged(
                                path, model_noise_tol);
                        if (rest_energy_ok && rest_adj_ok &&
                            belowPathCeiling(best_climb_ci_idx) &&
                            std::isfinite(rest_ci_f) &&
                            rest_ci_f < model_noise_tol) {
                            result.converged = true;
                            result.convergence_status =
                                detail::convergenceStatusForCurrentTolerance(
                                    config);
                            converged_worst_idx = best_climb_ci_idx;
                            if (config.record_composition_trace) {
                                composition_rec.certificates
                                    .certified_ci_only_branch = true;
                                composition_rec.certificates
                                    .true_saddle_energy = true;
                                composition_rec.certificates.ci_adjacent_perp =
                                    detail::
                                        ciAdjacentPerpendicularForceConverged(
                                            path, best_climb_ci_idx,
                                            model_noise_tol);
                            }
                            push_composition_trace();
                            break;
                        }
                    }
                    recordLatestClimbRestartSnapshot(best_climb_ci_idx,
                                                     /*from_drift=*/false);
                    push_composition_trace();
                    // Force decisions below refer to the displaced band.
                    continue;
                }
            } else if (adj_perp_ok &&
                       lower_barrier_action ==
                           detail::OieLowerBarrierAction::KeepCurrent &&
                       belowPathCeiling(conv_ci_idx)) {
                result.converged = true;
                result.convergence_status =
                    detail::convergenceStatusForCurrentTolerance(config);
                converged_worst_idx = conv_ci_idx;
                if (config.record_composition_trace) {
                    composition_rec.certificates.certified_ci_only_branch =
                        true;
                }
                push_composition_trace();
                break;
            }
        }
        if (pending_band_action.active()) {
            frozen_sweep = false;
        }
        if (!pending_band_action.active() && n_uneval == 0) {
            // Every intermediate image carries oracle-grade data at its
            // current geometry. Accept when the band force is below the
            // effective model-noise tol and (for CI-NEB) the climbing
            // image is also quiet with a true-PES energy certificate.
            const bool mep_ok = max_oracle_force < model_noise_tol;
            const bool ci_ok = !ci_active || ci_force_now < model_noise_tol;
            if (mep_ok && ci_ok && belowPathCeiling(conv_ci_idx) &&
                (!ci_active || ci_true_saddle_energy_ok)) {
                result.converged = true;
                result.convergence_status =
                    detail::convergenceStatusForCurrentTolerance(config);
                converged_worst_idx =
                    (conv_ci_idx > 0 && conv_ci_idx < n_imgs - 1) ? conv_ci_idx
                                                                  : worst_idx;
                if (config.record_composition_trace) {
                    composition_rec.certificates.mep_force_ok = mep_ok;
                    composition_rec.certificates.ci_force_ok = ci_ok;
                    composition_rec.certificates.certified_full_band_branch =
                        true;
                }
                push_composition_trace();
                break;
            }
            // Confirmed un-converged on the true PES: leave the sweep
            // and relax the band again against the now fully-sampled
            // GP.
            frozen_sweep = false;
        } else if (frozen_sweep) {
            // Mid-sweep: keep confirming images one per round as long
            // as every image confirmed so far sits below the band
            // acceptance tier on the true PES. The band tier is the
            // two-tier T_MEP role (Koistinen 2017 Sec. 5): the full-band
            // accept above demands max_oracle_force < model_noise_tol,
            // and the CI keeps the tight conv_tol via its certificates,
            // so a sweep only becomes pointless once a confirmed image
            // exceeds BOTH tiers -- the GP-converged band was wrong
            // there; bail out and relax again with the new data.
            frozen_sweep = (max_true_force_eval <
                            std::max(config.conv_tol, model_noise_tol));
        } else {
            // Exploring: enter the full-band sweep once the inner
            // relaxation drove the GP band force below conv_tol
            // everywhere (MATLAB normF_R < T_MEP), the posterior
            // variance is below threshold, and any true-gradient
            // current-chain image already observed in this round also
            // sits below conv_tol.
            // Bayesian acquisition stop: the GP is confident the climbing
            // image's force is converged when (a) its GP NEB force is below
            // conv_tol and (b) the GP is locally confident there -- the
            // climbing image's posterior ENERGY variance is below the same
            // scale-relative threshold (unc_convergence * sigma_f^2) the
            // global gate uses, applied to the climbing image alone rather
            // than the chain max. Using the local variance lets the sweep
            // start while far-from-saddle images are still uncertain; the
            // force and energy-variance gates are kept separate (no
            // dimensional mixing of an eV^2 variance into an eV/A force).
            // The full-band sweep confirms selected images on the true PES
            // without changing the CI-only convergence exit above.
            const double ci_var =
                (conv_ci_idx > 0 &&
                 conv_ci_idx < static_cast<int>(per_image_var.size()))
                    ? std::max(0.0, per_image_var[conv_ci_idx])
                    : std::numeric_limits<double>::infinity();
            const bool ci_force_confident =
                detail::oieCiPosteriorForceCertificate(ci_active, ci_force_now,
                                                       ci_var, config.conv_tol,
                                                       uncertainty_threshold);
            const double terminal_reference_force =
                detail::oieTerminalSweepReferenceForce(
                    relaxed_gp_force, max_oracle_force, has_true_force_eval);
            // The sweep-entry force gates are band-tier checks (MATLAB
            // normF_R < T_MEP): the GP band force and any already
            // observed true force compare against the loosest tier an
            // accept path uses, not the tight CI conv_tol. The CI's own
            // gate (ci_force_confident above) keeps conv_tol.
            frozen_sweep =
                !pending_band_action.active() &&
                detail::shouldStartTerminalSweep(
                    terminal_reference_force, max_chain_var,
                    uncertainty_threshold, has_true_force_eval,
                    max_true_force_eval,
                    std::max(config.conv_tol, model_noise_tol),
                    ci_force_confident,
                    config.climbing_image_converged_only && ci_active);
        }
        bool measured_ci_step_applied = false;
        // The image is at a measured point above tolerance, whether the
        // measurement is this outer's or a restored row's: a band whose
        // surrogate reports the climbing image converged relaxes nothing
        // and measures chain images while the true force stands
        // (09_parentdielsalder: inner=0 every outer after one rejected
        // step). The step's own trust radius bounds the retries.
        if (!result.converged && !config.outer_iter_hook && session &&
            ci_active && config.climbing_image_converged_only &&
            ci_true_saddle_energy_ok && conv_ci_idx > 0 &&
            conv_ci_idx < n_imgs - 1 && path.image(conv_ci_idx).evaluated) {
            int measured_step_calls = 0;
            double& step_radius =
                measured_step_radius.try_emplace(conv_ci_idx, band_max_step)
                    .first->second;
            bool marginal_step = false;
            measured_ci_step_applied =
                detail::applyOieMeasuredClimbingImageStep(
                    path, conv_ci_idx, *session, oracle, measured_step_calls,
                    !gpr::geometry::cellIsMicLattice(atoms_config.cell),
                    config.conv_tol, band_max_step, step_radius,
                    /*surrogate_measured_non_descent=*/false, outer,
                    config.verbose && log_rank == 0, config.cell,
                    acquisition_contact_floor, &marginal_step);
            result.oracle_calls += measured_step_calls;
            result.oracle_calls_outer += measured_step_calls;
            const double marginal_radius = step_radius;
            if (measured_ci_step_applied) {
                // An accepted step is a measured improvement at a measured
                // point and supersedes the climb-restart bookkeeping: the
                // best-climb restart otherwise restores the higher-barrier
                // geometry the step left and undoes it on the next outer
                // (10_tetrazine: the same step accepted four times from
                // the same point).
                best_climb_oracle_force = path.nebForceMagnitude(conv_ci_idx);
                last_outer_oracle_force = best_climb_oracle_force;
                recordBestClimbRestartSnapshot(conv_ci_idx);
                // The recovery anchors refer to the geometry before the
                // step; left active they re-stage that geometry and
                // suppress the measurement the step asks for.
                adjacent_mep_recovery.clear();
                recovery_stencil_anchor.clear();
                recovery_growth_backtrack_target.clear();
                recordLatestClimbRestartSnapshot(conv_ci_idx,
                                                 /*from_drift=*/false);
                // A marginal step leaves the stored radius at zero, which
                // spends the measured-step radius of this image; the zero
                // survives the best-climb snapshot reset above.
                if (marginal_step)
                    measured_step_radius[conv_ci_idx] = marginal_radius;
                frozen_sweep = false;
                band_stepper.reset();
            }
        }
        // The surrogate walk from the best measured climb was measured as
        // non-descent: the climbing image's true force this outer is above
        // the best measured at the same image. Left to the next outer, the
        // restart restores that geometry and the same surrogate relaxes it
        // along the same walk (17_claisen: 0.065 eV/A at the restored point,
        // 0.2-2 eV/A after each walk, outers 60-90). A measured non-descent
        // is the trust-region evidence: the band returns to the best
        // measured climb now and takes the measured step from it, the step
        // radius the only walk the model still owns. A rejected step halves
        // that radius and the band stands at the measured point either way.
        // The measured step decides for itself whether the model at the
        // best climb still has a step to offer (its radius); the return
        // costs no call when it has none.
        // A walk whose endpoint the surrogate itself ranks below the best
        // measured climb proposed an improvement; when the oracle refuses
        // it, the row is information and the refit makes the next walk a
        // different walk (09_dfcp: fourteen returns for nothing). A walk
        // whose endpoint the surrogate ranks no better than the best climb
        // was cut short by its budget, not proposed: the measured step
        // from the best climb is the step the model still owns
        // (17_claisen: the surrogate's climbing force at every endpoint
        // above the best climb's measured force). The posterior force error
        // and uncertainty remain diagnostics in the return log.
        const bool walk_not_a_proposal =
            std::isfinite(walk_endpoint_gp_force) &&
            std::isfinite(best_climb_oracle_force) &&
            walk_endpoint_gp_force >= best_climb_oracle_force;
        // A walk that ended where the previous walk ended measured a point
        // the model already holds: the return would restore the same best
        // climb for the same walk (23_hcn_h2: fifteen outers at one drift
        // endpoint, the true force creeping 2.70 to 2.89 eV/A, the step
        // radius spent). The band keeps that endpoint and the drift
        // restart continues from it.
        const bool walk_reproduced_endpoint =
            current_ci_oracle_updates_path && previous_ci_oracle_position &&
            same_previous_ci_oracle &&
            current_ci_oracle_position.size() ==
                previous_ci_oracle_position->size() &&
            detail::positionsCoincide(current_ci_oracle_position,
                                      *previous_ci_oracle_position);
        // The return applies the tolerance-edge step, and the tolerance
        // edge is the best climb within one tolerance of convergence: its
        // residual above the tolerance no larger than the tolerance itself
        // (17_claisen: 0.014 eV/A of residual against 0.051). A best climb
        // further out (23_hcn_h2 at 1.0 eV/A, 09_dfcp at 0.86, 12_ethane
        // at 0.39) is explored by the walk; returning to it restored a
        // band the walks had left for good reason. The model's force
        // uncertainty at a measured climb is far below either residual and
        // does not separate them.
        const auto bestClimbAtTheToleranceEdge = [&]() {
            if (best_climb_ci_gradient.size() == 0) return false;
            const double residual =
                path.forceMagnitude(best_climb_ci_gradient) - config.conv_tol;
            return residual > 0.0 && residual <= config.conv_tol;
        };
        const bool surrogate_walk_measured_non_descent =
            walk_not_a_proposal && !walk_reproduced_endpoint && ci_active &&
            current_ci_oracle_updates_path && have_best_climb_positions &&
            best_climb_ci_idx == conv_ci_idx &&
            std::isfinite(best_climb_oracle_force) &&
            best_climb_oracle_force > config.conv_tol &&
            std::isfinite(current_ci_oracle_force) &&
            current_ci_oracle_force > best_climb_oracle_force &&
            std::isfinite(best_climb_ci_energy) && conv_ci_idx > 0 &&
            conv_ci_idx < n_imgs - 1 &&
            best_climb_ci_gradient.size() ==
                path.image(conv_ci_idx).positions.size() &&
            bestClimbAtTheToleranceEdge();
        if (!measured_ci_step_applied && !result.converged &&
            !config.outer_iter_hook && session &&
            config.climbing_image_converged_only &&
            surrogate_walk_measured_non_descent) {
            restorePathPositions(best_climb_positions);
            Image& climb = path.image(conv_ci_idx);
            climb.energy = best_climb_ci_energy;
            climb.gradient = best_climb_ci_gradient;
            climb.evaluated = true;
            path.computeNEBForces();
            int measured_step_calls = 0;
            double& step_radius =
                measured_step_radius.try_emplace(conv_ci_idx, band_max_step)
                    .first->second;
            bool marginal_step = false;
            measured_ci_step_applied =
                detail::applyOieMeasuredClimbingImageStep(
                    path, conv_ci_idx, *session, oracle, measured_step_calls,
                    !gpr::geometry::cellIsMicLattice(atoms_config.cell),
                    config.conv_tol, band_max_step, step_radius,
                    /*surrogate_measured_non_descent=*/true, outer,
                    config.verbose && log_rank == 0, config.cell,
                    acquisition_contact_floor, &marginal_step);
            result.oracle_calls += measured_step_calls;
            result.oracle_calls_outer += measured_step_calls;
            // Accepted or not, the band stands at a measured climb whose
            // force is the best measured at this image; the restart
            // bookkeeping records that geometry so the next outer relaxes
            // from it rather than from the walk's endpoint.
            best_climb_oracle_force = path.nebForceMagnitude(conv_ci_idx);
            last_outer_oracle_force = best_climb_oracle_force;
            const double retained_radius = step_radius;
            recordBestClimbRestartSnapshot(conv_ci_idx);
            if (!measured_ci_step_applied || marginal_step)
                measured_step_radius[conv_ci_idx] = retained_radius;
            adjacent_mep_recovery.clear();
            recovery_stencil_anchor.clear();
            recovery_growth_backtrack_target.clear();
            recordLatestClimbRestartSnapshot(conv_ci_idx,
                                             /*from_drift=*/false);
            frozen_sweep = false;
            band_stepper.reset();
            if (config.verbose && log_rank == 0 && measured_step_calls > 0) {
                neb_log() << "[oie-measured-step] outer=" << outer
                          << " returned to the best measured climb (force "
                          << best_climb_oracle_force
                          << ") after the walk "
                             "measured "
                          << current_ci_oracle_force << " (surrogate "
                          << walk_endpoint_gp_force
                          << " at the endpoint; walk error "
                          << ci_walk_force_error << ", posterior sd "
                          << ci_walk_force_sd << ")"
                          << (measured_ci_step_applied ? "; step accepted"
                                                       : "; step rejected")
                          << std::endl;
            }
        }
        if (!measured_ci_step_applied && !result.converged &&
            !config.outer_iter_hook &&
            (ci_gp_min_trap || ci_true_force_worsened) &&
            current_ci_oracle_updates_path && previous_ci_oracle_position &&
            previous_ci_oracle_force && same_previous_ci_oracle &&
            conv_ci_idx > 0 && conv_ci_idx < n_imgs - 1) {
            if (detail::applyOieBbForceCorrection(
                    path, conv_ci_idx, *previous_ci_oracle_position,
                    *previous_ci_oracle_force, current_ci_oracle_force_vector,
                    config.conv_tol, band_max_step)) {
                recordLatestClimbRestartSnapshot(conv_ci_idx,
                                                 /*from_drift=*/false);
                if (detail::shouldScheduleOiePathMotionReparam(config, true)) {
                    hook_reparam_pending = true;
                    hook_reparam_anchor_idx = conv_ci_idx;
                    hook_reparam_source_signature =
                        interiorPositionSignature(path);
                }
                frozen_sweep = false;
                band_stepper.reset();
            }
        }
        if (current_ci_oracle_updates_path &&
            current_ci_oracle_position.size() > 0 &&
            current_ci_oracle_force_vector.size() > 0) {
            previous_ci_oracle_position = current_ci_oracle_position;
            previous_ci_oracle_force = current_ci_oracle_force_vector;
            previous_ci_oracle_index = conv_ci_idx;
        }
        // The measured climbing step can be the evaluation that crosses
        // the final tolerance. Return that geometry before the handoff
        // buys another force.
        if (!result.converged) {
            double stepped_returned = std::numeric_limits<double>::infinity();
            if (detail::measuredForceBelowFinalTolerance(
                    path, conv_ci_idx, config.conv_tol, false, training_obs,
                    &stepped_returned)) {
                result.returned_true_force = stepped_returned;
                result.converged = true;
                result.convergence_status =
                    GPNEBConvergenceStatus::ForceTolerance;
                converged_worst_idx = conv_ci_idx;
                result.max_energy_image = conv_ci_idx;
                result.outer_iterations = outer + 1;
                if (config.record_composition_trace) {
                    composition_rec.certificates.ci_force_ok = true;
                    composition_rec.certificates.force_tolerance = true;
                }
                push_composition_trace();
                break;
            }
        }
        // Per-outer-iter hook: the OCI-NEB MMF dimer burst. The
        // burst target is the current climbing image, which the
        // reassignment above keeps on the highest-energy image.
        // The controller owns the relative adaptive trigger; the
        // GP-NEB layer only provides the climbing-image callback.
        const int hook_ci_idx = conv_ci_idx;
        const bool hook_ci_evaluated = hook_ci_idx > 0 &&
                                       hook_ci_idx < path.numImages() - 1 &&
                                       path.image(hook_ci_idx).evaluated;
        bool hook_ran = false;
        bool hook_converged = false;
        bool hook_added_training = false;
        bool hook_left_chain_moved = false;
        const std::vector<Eigen::VectorXd> pre_hook_positions =
            snapshotPathPositions();
        double hook_max_chain_var = std::numeric_limits<double>::infinity();
        if (!per_image_var.empty()) {
            hook_max_chain_var = 0.0;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                if (i >= static_cast<int>(per_image_var.size())) break;
                const double v = per_image_var[static_cast<std::size_t>(i)];
                if (std::isfinite(v) && v > hook_max_chain_var)
                    hook_max_chain_var = v;
            }
        }
        if (config.outer_iter_hook && session &&
            !pending_band_action.active() &&
            detail::shouldRunOciMmfHookOnCurrentTrueCi(
                ci_active, hook_ci_idx, worst_idx, oracle_updates_current_path,
                path.numImages(), hook_ci_evaluated, max_oracle_force_idx,
                ci_force_now, max_oracle_force, config.conv_tol,
                hook_max_chain_var, uncertainty_threshold,
                config.inner_unc_relative,
                (static_cast<bool>(config.current_ci_oracle_priority) &&
                 saddle_handoff_needs_ci_oracle) ||
                    fixed_point_requests_mmf,
                ci_adjacent_mep_checked && !ci_adjacent_mep_ok)) {
            const Eigen::Index pre_hook_training_rows = training_obs.R.rows();
            const bool granted_burst = fixed_point_requests_mmf;
            {
                NEBOracleEvaluationContext context;
                context.image_index = hook_ci_idx;
                context.force_quality = true;
                context.minimum_mode_search = true;
                const ScopedOracleEvaluationContext context_scope(
                    config.oracle_evaluation_context, context);
                config.outer_iter_hook(path, hook_ci_idx, outer, *session,
                                       hook_converged, ci_gp_min_trap);
            }
            detail::throwIfOracleSessionRestartRequested(
                config.oracle_session_restart_requested);
            hook_ran = true;
            // A fixed-point grant is spent by the burst it authorized.
            fixed_point_requests_mmf = false;
            hook_added_training =
                training_obs.R.rows() > pre_hook_training_rows;
            if (granted_burst && !hook_added_training && session &&
                hook_ci_idx > 0 && hook_ci_idx < path.numImages() - 1) {
                // The stall that granted this burst means the trust-ball
                // information is exhausted, and the controller's harvest
                // caps can then reject every row the dimer paid for
                // (02_hcch: 29 oracle calls, saddle estimate refined from
                // a runaway channel to 0.14 eV, zero rows committed, and
                // the next fixed point stops "without new information").
                // Commit the burst's refined, measured climbing-image row
                // so the training set sees what the grant bought.
                const Image& refined = path.image(hook_ci_idx);
                if (refined.evaluated &&
                    refined.gradient.size() == refined.positions.size() &&
                    refined.positions.allFinite() &&
                    refined.gradient.allFinite() &&
                    std::isfinite(refined.energy) &&
                    detail::findRestorableObservationRow(training_obs,
                                                         refined) < 0) {
                    session->appendObservation(hook_ci_idx, refined.positions,
                                               refined.energy,
                                               refined.gradient);
                    session->refreshCovarianceCache();
                    hook_added_training =
                        training_obs.R.rows() > pre_hook_training_rows;
                    if (config.verbose && log_rank == 0) {
                        neb_log() << "[gp_oie] outer=" << outer
                                  << " granted burst: committed the "
                                     "refined climbing-image row"
                                  << std::endl;
                    }
                }
            }
            const std::vector<Eigen::VectorXd> post_hook_positions =
                snapshotPathPositions();
            auto positions_match = [](const std::vector<Eigen::VectorXd>& lhs,
                                      const std::vector<Eigen::VectorXd>& rhs) {
                if (lhs.size() != rhs.size()) return false;
                for (std::size_t i = 0; i < lhs.size(); ++i) {
                    if (lhs[i].size() != rhs[i].size() ||
                        !lhs[i].isApprox(rhs[i])) {
                        return false;
                    }
                }
                return true;
            };
            // Reparam (redistribute + reset L-BFGS) only when the hook
            // moved the band beyond the trust radius, measured in the same
            // earth-mover's metric the drift certifier uses (the paper ties
            // the SIDPP arc redistribution and the trust ball to one active
            // path geometry). A sub-trust-radius nudge -- e.g. the dimer
            // burst refining a near-saddle climbing image -- does not
            // change the arc-length distribution enough to justify
            // discarding the L-BFGS curvature pairs and the burst's own CI
            // progress.
            bool hook_moved_chain =
                !positions_match(pre_hook_positions, post_hook_positions);
            if (hook_moved_chain && trust_threshold > 0.0) {
                gpr::TrustRadius hook_metric;
                hook_metric.setAtomsConfiguration(atoms_config);
                hook_metric.setDistanceMetric(config.trust_metric);
                double hook_max_move = 0.0;
                for (int i = 1; i < path.numImages() - 1 &&
                                i < static_cast<int>(pre_hook_positions.size());
                     ++i) {
                    EigenMatrix R_anchor(1, pre_hook_positions[i].size());
                    R_anchor.row(0) = pre_hook_positions[i].transpose();
                    hook_metric.setTrainingData(R_anchor);
                    const double d_i =
                        hook_metric.distanceToTraining(post_hook_positions[i]);
                    if (std::isfinite(d_i) && d_i > hook_max_move)
                        hook_max_move = d_i;
                }
                hook_moved_chain = hook_max_move > trust_threshold;
            }
            // A dimer/MMF burst is a local second-order saddle
            // certificate. Final OCI-NEB convergence also requires the
            // band to run through that saddle: the CI-adjacent true-PES
            // perpendicular force certificate excludes off-path saddles
            // while leaving spring-parallel force out of the MEP test.
            // Re-oracle the CI-adjacent stencil after a converged burst so
            // the energy local-max and adj-perp certificates see current
            // true-PES neighbors rather than pre-burst ridge energies.
            std::vector<ActiveLearningSession::IndexedObservation>
                hook_stencil_observations;
            bool hook_stencil_committed = false;
            const auto commitHookStencil = [&]() {
                if (!session || hook_stencil_committed ||
                    hook_stencil_observations.empty()) {
                    return;
                }
                session->appendIndexedObservations(hook_stencil_observations);
                hook_stencil_committed = true;
            };
            double hook_returned = std::numeric_limits<double>::infinity();
            if (hook_converged &&
                detail::measuredForceBelowFinalTolerance(
                    path, hook_ci_idx, config.conv_tol, false, training_obs,
                    &hook_returned)) {
                result.returned_true_force = hook_returned;
                // The burst already measured a climbing image under the
                // final tolerance. Neighbour forces already on the path stay
                // there; do not buy another stencil.
                result.converged = true;
                result.convergence_status =
                    GPNEBConvergenceStatus::ForceTolerance;
                converged_worst_idx = hook_ci_idx;
                result.max_energy_image = hook_ci_idx;
                result.outer_iterations = outer + 1;
                push_composition_trace();
                break;
            }
            if (hook_converged) {
                std::vector<char> hook_image_evaluated(
                    static_cast<std::size_t>(path.numImages()), 0);
                std::vector<char> hook_image_observed_current(
                    static_cast<std::size_t>(path.numImages()), 0);
                for (int i = 0; i < path.numImages(); ++i) {
                    const auto& img = path.image(i);
                    if (img.evaluated && img.gradient.size() > 0) {
                        hook_image_evaluated[static_cast<std::size_t>(i)] = 1;
                        hook_image_observed_current[static_cast<std::size_t>(
                            i)] = 1;
                    }
                }
                // Force re-evaluation of CI-adjacent interiors: clear the
                // observed flags so selectOciHandoffStencilOracleTargets
                // returns them even when stale true data exists.
                for (int j = hook_ci_idx - 1; j <= hook_ci_idx + 1; j += 2) {
                    if (j <= 0 || j >= path.numImages() - 1) continue;
                    hook_image_observed_current[static_cast<std::size_t>(j)] =
                        0;
                    hook_image_evaluated[static_cast<std::size_t>(j)] = 0;
                }
                const auto hook_missing_stencil =
                    detail::selectOciHandoffStencilOracleTargets(
                        hook_ci_idx, path.numImages(), hook_image_evaluated,
                        hook_image_observed_current);
                if (!hook_missing_stencil.empty()) {
                    std::vector<Eigen::VectorXd> stencil_positions;
                    stencil_positions.reserve(hook_missing_stencil.size());
                    std::vector<NEBOracleEvaluationContext> stencil_contexts;
                    stencil_contexts.reserve(hook_missing_stencil.size());
                    for (const int stencil_idx: hook_missing_stencil) {
                        stencil_positions.push_back(
                            path.image(stencil_idx).positions);
                        NEBOracleEvaluationContext ctx;
                        ctx.image_index = stencil_idx;
                        ctx.force_quality = true;
                        ctx.current_chain_certificate = true;
                        ctx.force_stencil = true;
                        stencil_contexts.push_back(ctx);
                    }
                    std::vector<char> stencil_measured;
                    const auto stencil_results = evaluateBandTargets(
                        stencil_positions, &stencil_contexts, stencil_measured);
                    result.oracle_calls +=
                        static_cast<int>(hook_missing_stencil.size());
                    result.oracle_calls_outer +=
                        static_cast<int>(hook_missing_stencil.size());
                    for (std::size_t k = 0; k < hook_missing_stencil.size();
                         ++k) {
                        if (!stencil_measured[k]) continue;
                        const int image_idx = hook_missing_stencil[k];
                        path.image(image_idx).energy =
                            stencil_results[k].energy;
                        path.image(image_idx).gradient =
                            stencil_results[k].gradient;
                        path.image(image_idx).evaluated = true;
                        if (session) {
                            hook_stencil_observations.push_back(
                                {image_idx, path.image(image_idx).positions,
                                 stencil_results[k].energy,
                                 stencil_results[k].gradient, true});
                        }
                    }
                    path.computeNEBForces();
                }
            }
            // Chemistry-quiet CI after a second-order MMF help: eOn CI-only
            // acceptance. Neighbor spring/perp residuals after a single-
            // image burst must not veto (Baker 12: Helped F->0.039 then
            // hook_reject via adj-perp, mat26 greened the same help).
            const double hook_ci_force_magnitude =
                (hook_ci_idx > 0 && hook_ci_idx < path.numImages() - 1 &&
                 path.nebForce(hook_ci_idx).size() > 0)
                    ? path.saddleForce(hook_ci_idx)
                    : std::numeric_limits<double>::infinity();
            const bool hook_energy_ok =
                detail::hasTruePesSaddleEnergyCertificate(
                    path, hook_ci_idx, config.conv_tol,
                    /*force_quiet_adjacent=*/true);
            const double hook_effective_force_tol =
                detail::effectiveModelNoiseTolerance(config);
            const bool hook_chemistry_quiet =
                detail::oieHookChemistryQuietAtTolerance(
                    hook_converged, hook_energy_ok, hook_ci_force_magnitude,
                    hook_effective_force_tol);
            // Dimer returns obey the same explicit energy limit as the band.
            const bool hook_below_path_ceiling = belowPathCeiling(hook_ci_idx);
            // Neighbour forces constrain path convergence. CI-only
            // convergence retains their measured values as diagnostics.
            const bool hook_mep_converged =
                detail::ciAdjacentPerpendicularForceConverged(
                    path, hook_ci_idx, hook_effective_force_tol);
            const bool hook_would_certify =
                (hook_chemistry_quiet &&
                 (config.climbing_image_converged_only ||
                  hook_mep_converged)) ||
                detail::shouldAcceptOieHookConvergence(
                    hook_converged, path, hook_ci_idx, config.conv_tol,
                    hook_effective_force_tol,
                    config.climbing_image_converged_only);
            // Band-wide MEP certificate: a hook accept with interior
            // images missing true data (or off the MEP) declines here
            // and the terminal accepts below evaluate and decide.
            const bool hook_certified =
                hook_below_path_ceiling && hook_would_certify &&
                (config.climbing_image_converged_only ||
                 detail::bandPerpendicularForceConverged(
                     path, hook_effective_force_tol));
            // Above-ceiling rejection reroutes rather than refuses:
            // the certified-but-too-high saddle proves the search left
            // the channel, and the witness band that DEFINES the
            // ceiling is a correct-channel restart. Rethread the whole
            // band onto the witness (all accumulated rows retained),
            // so the climb resumes where a lower crossing is known to
            // exist instead of re-deriving the same wrong saddle until
            // the wall expires.
            bool ceiling_rerouted = false;
            if (hook_would_certify && !hook_below_path_ceiling &&
                !ceiling_witness_positions.empty()) {
                ceiling_rerouted = true;
                commitHookStencil();
                if (config.verbose) {
                    neb_log()
                        << "[gp_oie] outer=" << outer << " ceiling_reject: E="
                        << path.image(hook_ci_idx).energy
                        << " ceiling=" << connecting_path_energy_ceiling
                        << "; rethreading onto witness band" << std::endl;
                }
                if (detail::restoreOiePathPositions(
                        path, ceiling_witness_positions,
                        /*preserve_climbing_marker=*/false)) {
                    (void)refreshAllGpPath();
                    path.computeNEBForces();
                    band_stepper.reset();
                    frozen_sweep = false;
                    hook_moved_chain = true;
                    recordLatestClimbRestartSnapshot(
                        path.highestEnergyImageIndex(),
                        /*from_drift=*/false);
                }
                if (config.outer_iter_hook_reject) {
                    config.outer_iter_hook_reject(path, hook_ci_idx, outer,
                                                  *session);
                }
            }
            if (hook_certified) {
                commitHookStencil();
                result.converged = true;
                result.convergence_status =
                    detail::convergenceStatusForCurrentTolerance(config);
                converged_worst_idx = hook_ci_idx;
                if (config.record_composition_trace) {
                    composition_rec.certificates.certified_hook_branch = true;
                    composition_rec.ci_index = hook_ci_idx;
                    composition_rec.max_oracle_force = max_oracle_force;
                }
                push_composition_trace();
                break;
            }
            if (!ceiling_rerouted &&
                detail::shouldRestoreRejectedOieHookConvergence(
                    hook_converged, hook_certified)) {
                int hook_log_rank = 0;
#ifdef GPR_HAVE_MPI
                int hook_log_mpi_up = 0;
                MPI_Initialized(&hook_log_mpi_up);
                if (hook_log_mpi_up)
                    MPI_Comm_rank(MPI_COMM_WORLD, &hook_log_rank);
#endif
                if (config.verbose && hook_log_rank == 0) {
                    neb_log()
                        << "[gp_oie] outer=" << outer << " hook_reject: "
                        << detail::oieHookConvergenceRejectionDiagnostic(
                               path, hook_ci_idx, config.conv_tol,
                               detail::effectiveModelNoiseTolerance(config),
                               config.climbing_image_converged_only)
                        << std::endl;
                }
                if (detail::restoreOiePathPositions(
                        path, pre_hook_positions,
                        /*preserve_climbing_marker=*/ci_active)) {
                    path.computeNEBForces();
                    hook_moved_chain = false;
                }
                if (hook_added_training) {
                    session->rollbackTrainingObservationsRetaining(
                        pre_hook_training_rows, hook_stencil_observations);
                    hook_stencil_committed = true;
                } else {
                    commitHookStencil();
                }
                if (config.outer_iter_hook_reject) {
                    config.outer_iter_hook_reject(path, hook_ci_idx, outer,
                                                  *session);
                }
            }
            if (detail::shouldScheduleOieHookReparam(config,
                                                     hook_moved_chain)) {
                hook_reparam_pending = true;
                hook_reparam_anchor_idx = hook_ci_idx;
                hook_reparam_source_signature = interiorPositionSignature(path);
            }
            const Eigen::VectorXd hook_ci_force_vector =
                (hook_ci_idx > 0 && hook_ci_idx < path.numImages() - 1)
                    ? path.nebForce(hook_ci_idx)
                    : Eigen::VectorXd();
            if (!result.converged && !hook_converged && ci_gp_min_trap &&
                previous_ci_oracle_position && previous_ci_oracle_force &&
                same_previous_ci_oracle &&
                detail::hasTruePesSaddleEnergyCertificate(path, hook_ci_idx,
                                                          config.conv_tol)) {
                if (detail::applyOieBbForceCorrection(
                        path, hook_ci_idx, *previous_ci_oracle_position,
                        *previous_ci_oracle_force, hook_ci_force_vector,
                        config.conv_tol, band_max_step)) {
                    recordLatestClimbRestartSnapshot(hook_ci_idx,
                                                     /*from_drift=*/false);
                    if (detail::shouldScheduleOiePathMotionReparam(config,
                                                                   true)) {
                        hook_reparam_pending = true;
                        hook_reparam_anchor_idx = hook_ci_idx;
                        hook_reparam_source_signature =
                            interiorPositionSignature(path);
                    }
                    frozen_sweep = false;
                    band_stepper.reset();
                }
            }
            hook_left_chain_moved =
                !positions_match(pre_hook_positions, snapshotPathPositions());
            if (detail::shouldSkipOieInnerAfterRejectedHookAttempt(
                    hook_ran, hook_added_training, hook_converged,
                    hook_certified, hook_left_chain_moved)) {
                skip_next_inner_after_rejected_hook = true;
            }
        }
        if (detail::shouldRetainOieHookRestartSnapshot(ci_active, hook_ran,
                                                       hook_converged)) {
            auto [hook_max_force, hook_max_force_idx] = wholeBandMaxNebForce();
            max_oracle_force = hook_max_force;
            max_oracle_force_idx = hook_max_force_idx;
            if (std::isfinite(max_oracle_force) && max_oracle_force > 0.0 &&
                max_oracle_force < best_oracle_force) {
                best_oracle_force = max_oracle_force;
                best_path_positions = snapshotPathPositions();
            }
            if (std::isfinite(max_oracle_force) && max_oracle_force > 0.0) {
                last_outer_oracle_force = max_oracle_force;
            }
            recordLatestClimbRestartSnapshot(hook_ci_idx,
                                             /*from_drift=*/false);
            const double hook_ci_force =
                (hook_ci_idx > 0 && hook_ci_idx < n_imgs - 1)
                    ? path.nebForceMagnitude(hook_ci_idx)
                    : std::numeric_limits<double>::infinity();
            const double hook_ci_merit_force = detail::oieClimbMeritForce(
                ci_active, /*oracle_updates_current_path=*/true, hook_ci_idx,
                hook_ci_idx, hook_ci_force, max_oracle_force,
                max_oracle_force_idx,
                detail::shouldUseCiOnlyClimbMerit(
                    /*mmf_handoff_snapshot=*/true,
                    config.climbing_image_converged_only));
            const bool promote_hook_restart =
                detail::shouldPromoteOieHookRestartSnapshot(
                    hook_ran, hook_converged, hook_left_chain_moved);
            if (promote_hook_restart) {
                best_climb_oracle_force = hook_ci_merit_force;
                recordBestClimbRestartSnapshot(hook_ci_idx);
            } else if (detail::shouldRetainOieBestClimbSnapshot(
                           ci_active, hook_ci_merit_force,
                           best_climb_oracle_force,
                           detail::hasTruePesSaddleEnergyCertificate(
                               path, hook_ci_idx, config.conv_tol),
                           climbRestartBarrier(hook_ci_idx),
                           best_climb_barrier)) {
                best_climb_oracle_force = hook_ci_merit_force;
                recordBestClimbRestartSnapshot(hook_ci_idx);
            }
        }

        if (hook_ran) {
            // A hook handback owns the local geometry. Retaining an
            // adjacent-recovery source across it would restore a competing
            // path snapshot.
            adjacent_mep_recovery.clear();
        }

        const auto reported_forces = detail::summarizeOieBandForces(path);
        if (auto* tracker = gpr::track::activeRun(); tracker && log_rank == 0) {
            // One record per outer: the state of the surrogate and of the
            // band at the boundary, with the per-image energies and the
            // GP's own prediction at the climbing image against its
            // measured row, so a post-mortem can locate a surrogate-only
            // ridge or a misfit without re-running the search.
            const int hi = detail::selectOieClimbingImageIndex(ci_active, path);
            const double bar = detail::forwardBarrierEnergy(path, hi);
            const auto& cf = gp.getSexpAtCovarianceFunction();
            const auto& ls = cf.getLengthScaleRef();
            Eigen::VectorXd length_scales(ls.size());
            for (Eigen::Index k = 0; k < ls.size(); ++k)
                length_scales(k) = *(ls.data() + k);
            Eigen::VectorXd image_energy(path.numImages());
            Eigen::VectorXd image_force(path.numImages());
            Eigen::VectorXd image_variance(path.numImages());
            Eigen::VectorXd image_evaluated(path.numImages());
            for (int i = 0; i < path.numImages(); ++i) {
                image_energy(i) = path.image(i).energy;
                image_force(i) = path.nebForceMagnitude(i);
                image_variance(i) = path.image(i).posterior_variance;
                image_evaluated(i) = path.image(i).evaluated ? 1.0 : 0.0;
            }
            gpr::track::JsonRecord record;
            record.add("outer", outer)
                .add("inner", inner)
                .add("exit", inner_exit)
                .add("arm", detail::oieOracleSelectionArmName(
                                local_oracle_decision.arm))
                .add("ci_active", ci_active)
                .add("ci", hi)
                .add("ci_oracle", current_ci_oracle_updates_path)
                .add("barrier", bar)
                .add("max_gp_force", max_inner)
                .add("ci_gp_force", ci_candidate_gp_force)
                .add("ci_true_force", ci_force_now)
                .add("max_band_force", reported_forces.max_neb_force)
                .add("max_measured_neb_force",
                     reported_forces.max_measured_neb_force)
                .add("measured_images", reported_forces.measured_images)
                .add("interior_images", reported_forces.interior_images)
                .add("max_variance", max_chain_var)
                .add("measured_variance_calibration",
                     measured_variance_calibration)
                .add("measured_force_error", measured_variance_error)
                .add("measured_force_variance", measured_variance_reported)
                .add("oracle_calls", static_cast<long>(result.oracle_calls))
                .add("oracle_calls_outer",
                     static_cast<long>(result.oracle_calls_outer))
                .add("ntrain", static_cast<long>(training_obs.R.rows()))
                .add("nvirtual",
                     static_cast<long>(session ? session->virtual_obs.R.rows()
                                               : Eigen::Index{0}))
                .add("magnitude_sigma2", cf.getMagnSigma2())
                .add("noise_sigma2", gp.getSigma2())
                .add("length_scales", length_scales)
                .add("refit", gp.lastRefitKind())
                .add("hmode", gp.hyperparameterOptimizationModeName())
                .add("active_posterior", gp.hasActivePosterior())
                .add("accepted_inner_steps",
                     static_cast<long>(accepted_inner_steps))
                .add("band_max_step", band_max_step)
                .add("seconds_inner", phase_inner_seconds)
                .add("seconds_refit", phase_refit_seconds)
                .add("seconds_path", phase_path_seconds)
                .add("seconds_predict", phase_predict_seconds)
                .add("seconds_certificate", phase_cert_seconds)
                .add("seconds_drift", phase_drift_seconds)
                .add("seconds_assembly", gpr::PhaseTimers::assembly_seconds)
                .add("seconds_factorization",
                     gpr::PhaseTimers::factorization_seconds)
                .add("seconds_objective", gpr::PhaseTimers::objective_seconds)
                .add("seconds_residual", gpr::PhaseTimers::residual_seconds)
                .add("seconds_correction", gpr::PhaseTimers::correction_seconds)
                .add("seconds_subset", gpr::PhaseTimers::subset_seconds)
                .add("seconds_condition", gpr::PhaseTimers::condition_seconds)
                .add("seconds_cholesky", gpr::PhaseTimers::cholesky_seconds)
                .add("seconds_gradient", gpr::PhaseTimers::gradient_seconds)
                .add("seconds_gradient_inverse",
                     gpr::PhaseTimers::gradient_inverse_seconds)
                .add("seconds_gradient_accumulate",
                     gpr::PhaseTimers::gradient_accumulate_seconds)
                .add("objective_rows",
                     static_cast<long>(gpr::PhaseTimers::objective_rows))
                .add("objective_channels",
                     static_cast<long>(gpr::PhaseTimers::objective_channels))
                .add("gradient_count",
                     static_cast<long>(gpr::PhaseTimers::gradient_count))
                .add("geometry_builds",
                     static_cast<long>(gpr::PhaseTimers::geometry_builds))
                .add("objective_count",
                     static_cast<long>(gpr::PhaseTimers::objective_count))
                .add("factorization_count",
                     static_cast<long>(gpr::PhaseTimers::factorization_count))
                .add("factorization_rows",
                     static_cast<long>(gpr::PhaseTimers::factorization_rows))
                .add("rss_mb", detail::residentSetMegabytes())
                .add("image_energy", image_energy)
                .add("image_force", image_force)
                .add("image_variance", image_variance)
                .add("image_evaluated", image_evaluated);
            double accepted_step = 0.0;
            for (double travel: cumulative_inner_travel)
                if (std::isfinite(travel))
                    accepted_step = std::max(accepted_step, travel);
            record.add("trust_radius", trust_threshold)
                .add("step", accepted_step)
                .add("step_cap", band_max_step)
                .add("curvature", band_stepper.lastCurvatureScale())
                .add("gp_variance", max_chain_var)
                .add("hook_ran", hook_ran);
            double predicted_energy = std::numeric_limits<double>::quiet_NaN();
            double actual_energy = std::numeric_limits<double>::quiet_NaN();
            if (hi > 0 && hi < path.numImages() - 1) {
                const auto& ci_image = path.image(hi);
                record.add("ci_positions", ci_image.positions);
                if (ci_image.evaluated) {
                    record.add("ci_oracle_gradient", ci_image.gradient);
                    if (std::isfinite(ci_image.energy))
                        actual_energy = ci_image.energy;
                }
                if (session) {
                    gpr::Observation probe = makeProbe(hi);
                    {
                        auto model = session->acquireGlobalModel();
                        model.gp().calculatePotentialDispatched(probe);
                    }
                    const Eigen::VectorXd gp_gradient =
                        observationGradient(probe);
                    record.add("ci_gp_gradient", gp_gradient);
                    if (probe.E.size() > 0) {
                        record.add("ci_gp_energy", probe.E(0));
                        if (std::isfinite(probe.E(0)))
                            predicted_energy = probe.E(0);
                    }
                    if (ci_image.evaluated &&
                        ci_image.gradient.size() == gp_gradient.size())
                        record.add("ci_gradient_misfit",
                                   (gp_gradient - ci_image.gradient).norm());
                }
            }
            const auto energy_change = [](double now, double previous) {
                if (!std::isfinite(now) || !std::isfinite(previous))
                    return std::numeric_limits<double>::quiet_NaN();
                return now - previous;
            };
            record.add("predicted_energy", predicted_energy)
                .add("actual_energy", actual_energy)
                .add("predicted_energy_change",
                     energy_change(predicted_energy,
                                   logged_prev_predicted_energy))
                .add("actual_energy_change",
                     energy_change(actual_energy, logged_prev_actual_energy));
            if (std::isfinite(predicted_energy))
                logged_prev_predicted_energy = predicted_energy;
            if (std::isfinite(actual_energy))
                logged_prev_actual_energy = actual_energy;
            tracker->appendRecord("band/outer", record);
            const long step = static_cast<long>(outer);
            tracker->logMetric("band.ci_true_force", ci_force_now, step);
            tracker->logMetric("band.ci_gp_force", ci_candidate_gp_force, step);
            tracker->logMetric("band.max_gp_force", max_inner, step);
            tracker->logMetric("band.max_force", reported_forces.max_neb_force,
                               step);
            tracker->logMetric("band.max_measured_neb_force",
                               reported_forces.max_measured_neb_force, step);
            tracker->logMetric("band.measured_images",
                               reported_forces.measured_images, step);
            tracker->logMetric("band.max_variance", max_chain_var, step);
            tracker->logMetric("band.measured_variance_calibration",
                               measured_variance_calibration, step);
            tracker->logMetric("band.measured_force_error",
                               measured_variance_error, step);
            tracker->logMetric("band.barrier", bar, step);
            tracker->logMetric("band.oracle_calls",
                               static_cast<double>(result.oracle_calls), step);
            tracker->logMetric("band.ntrain",
                               static_cast<double>(training_obs.R.rows()),
                               step);
            tracker->logMetric("band.seconds_refit", phase_refit_seconds, step);
            tracker->logMetric("band.seconds_correction",
                               gpr::PhaseTimers::correction_seconds, step);
            tracker->logMetric("band.seconds_gradient",
                               gpr::PhaseTimers::gradient_seconds, step);
            tracker->logMetric("band.seconds_inner", phase_inner_seconds, step);
            tracker->logMetric("band.seconds_predict", phase_predict_seconds,
                               step);
            tracker->logMetric(
                "band.factorization_count",
                static_cast<double>(gpr::PhaseTimers::factorization_count),
                step);
            tracker->logMetric("band.noise_sigma2", gp.getSigma2(), step);
            tracker->logMetric("band.magnitude_sigma2", cf.getMagnSigma2(),
                               step);
            tracker->logMetric("band.rss_mb", detail::residentSetMegabytes(),
                               step);
            tracker->flush();
        }
        if (config.verbose && log_rank == 0) {
            int hi = detail::selectOieClimbingImageIndex(ci_active, path);
            const double bar = detail::forwardBarrierEnergy(path, hi);
            neb_log()
                << "[gp_oie] outer=" << outer << " inner=" << inner
                << " max_gp_F=" << max_inner
                << " ci_gp_F=" << ci_candidate_gp_force
                << " ci_true_Fmax=" << ci_force_now
                << " ci_oracle=" << (current_ci_oracle_updates_path ? 1 : 0)
                << " ci_energy_cert=" << (ci_true_saddle_energy_ok ? 1 : 0)
                << " ci_adj_checked=" << (ci_adjacent_mep_checked ? 1 : 0)
                << " ci_adj_perp=" << (ci_adjacent_mep_ok ? 1 : 0)
                << " lower_barrier_checked=" << (lower_barrier_checked ? 1 : 0)
                << " lower_barrier_action="
                << detail::oieLowerBarrierActionName(lower_barrier_action)
                << " max_band_F=" << reported_forces.max_neb_force
                << " max_measured_neb_F="
                << reported_forces.max_measured_neb_force
                << " measured_images=" << reported_forces.measured_images
                << " interior_images=" << reported_forces.interior_images
                << " max_var=" << max_chain_var << " worst=" << worst_idx
                << " joint_energy_ratio=" << joint_readiness.max_energy_ratio
                << " joint_force_ratio=" << joint_readiness.max_force_ratio
                << " reported_force_ratio="
                << reported_joint_readiness.max_force_ratio
                << " variance_calibration="
                << variance_probe.max_reported_variance_calibration
                << " measured_calibration=" << measured_variance_calibration
                << " measured_error=" << measured_variance_error
                << " measured_reported_var=" << measured_variance_reported
                << " force_cert_image="
                << variance_probe.max_gradient_trace.second
                << " force_cert_observed="
                << (variance_probe.max_gradient_trace.second >= 0 &&
                            variance_probe.max_gradient_trace.second <
                                static_cast<int>(current_band_observed.size())
                        ? static_cast<int>(
                              current_band_observed
                                  [variance_probe.max_gradient_trace.second])
                        : 0)
                << " force_cert_gp_row="
                << globalGpOwnsCurrentGeometry(
                       variance_probe.max_gradient_trace.second)
                << " global_gp_ntrain=" << globalGpTrainingConfigurationCount()
                << " joint_ready=" << joint_readiness.resolved()
                << " joint_acquisition_target="
                << current_band_acquisition_image << " arm="
                << detail::oieOracleSelectionArmName(local_oracle_decision.arm)
                << " ci=" << (ci_active ? 1 : 0) << " hi=" << hi
                << " hmode=" << gp.hyperparameterOptimizationModeName()
                << " refit=" << gp.lastRefitKind()
                << " active_posterior=" << gp.hasActivePosterior()
                << " shift=" << gp.lastStationarityShift()
                << " thr=" << gp.lastStationarityThreshold()
                << " smodel=" << gp.lastStationarityModel()
                << " nsvd=" << gpr::StableBasisND::factorizationCount()
                << " bar=" << bar << " ntrain=" << training_obs.R.rows()
                << " virt="
                << (session ? session->virtual_obs.R.rows() : Eigen::Index{0})
                << " oracle_calls=" << result.oracle_calls
                << " exit=" << inner_exit << " asteps=" << accepted_inner_steps
                << " bms=" << band_max_step
                << " kappa=" << band_stepper.lastCurvatureScale();
            if (std::strcmp(inner_exit, "drift") == 0) {
                neb_log() << " drift_img=" << drift_diagnostic_image
                          << " drift_d=" << drift_diagnostic_distance
                          << " drift_radius=" << drift_diagnostic_radius
                          << " drift_cycle=" << drift_diagnostic_cycle
                          << " drift_kernel=" << drift_diagnostic_kernel;
            }
            if (config.rho_trust) {
                neb_log() << " rtr=" << rho_trust_radius
                          << " rho_fid=" << rho_last_fidelity;
            }
            {
                // Band-tear indicator: the largest adjacent-image
                // Cartesian separation. A segment far above the mean
                // spacing turns the k~10 spring term into the dominant
                // force and the inner relaxation spends its budget
                // equalizing spacing instead of descending.
                double max_seg = 0.0;
                for (int i = 0; i + 1 < path.numImages(); ++i) {
                    const double seg =
                        (path.image(i + 1).positions - path.image(i).positions)
                            .norm();
                    if (std::isfinite(seg)) max_seg = std::max(max_seg, seg);
                }
                neb_log() << " maxseg=" << max_seg;
            }
            {
                const auto& ls =
                    gp.getSexpAtCovarianceFunction().getLengthScaleRef();
                double lmin = std::numeric_limits<double>::infinity();
                double lmax = 0.;
                for (Eigen::Index k = 0; k < ls.size(); ++k) {
                    const double v = *(ls.data() + k);
                    lmin = std::min(lmin, v);
                    lmax = std::max(lmax, v);
                }
                neb_log() << " mag2="
                          << gp.getSexpAtCovarianceFunction().getMagnSigma2()
                          << " s2n=" << gp.getSigma2() << " lmin=" << lmin
                          << " lmax=" << lmax;
            }
            const double* energy_noise_rms =
                detail::oracleEnergyNoiseRmsPtr(config);
            const double force_noise_rms =
                config.oracle_force_noise_rms &&
                        std::isfinite(*config.oracle_force_noise_rms) &&
                        *config.oracle_force_noise_rms > 0.0
                    ? *config.oracle_force_noise_rms
                    : 0.0;
            const double energy_noise =
                energy_noise_rms && std::isfinite(*energy_noise_rms) &&
                        *energy_noise_rms > 0.0
                    ? *energy_noise_rms
                    : 0.0;
            neb_log() << " force_noise=" << force_noise_rms
                      << " energy_noise=" << energy_noise << " effective_tol="
                      << detail::effectiveModelNoiseTolerance(config);
            // Direct solve-health observable: the GP's force misfit at
            // the climbing image's own stored training row. A healthy
            // fit interpolates its data to the likelihood noise; a
            // misfit orders of magnitude above sigma_n at a training
            // point indicts the solve (conditioning floor smoothing,
            // stale factor, dropped rows), not the data.
            if (session) {
                const int misfit_idx =
                    detail::selectOieClimbingImageIndex(ci_active, path);
                if (misfit_idx > 0 && misfit_idx < path.numImages() - 1) {
                    const int row = detail::findRestorableObservationRow(
                        training_obs, path.image(misfit_idx));
                    if (row >= 0) {
                        gpr::Observation misfit_probe = makeProbe(misfit_idx);
                        {
                            auto model = session->acquireGlobalModel();
                            model.gp().calculatePotentialDispatched(
                                misfit_probe);
                        }
                        const Eigen::VectorXd pred_grad =
                            observationGradient(misfit_probe);
                        if (pred_grad.size() ==
                            training_obs.G.row(row).size()) {
                            const double misfit =
                                (pred_grad -
                                 training_obs.G.row(row).transpose())
                                    .norm();
                            neb_log() << " ci_row_misfit=" << misfit;
                        }
                    }
                }
            }
            neb_log() << " pt_inner=" << phase_inner_seconds
                      << " pt_refit=" << phase_refit_seconds
                      << " pt_path=" << phase_path_seconds
                      << " pt_pred=" << phase_predict_seconds
                      << " pt_cert=" << phase_cert_seconds
                      << " pt_drift=" << phase_drift_seconds
                      << " npred=" << phase_predict_count
                      << " pt_var=" << gpr::PhaseTimers::variance_seconds
                      << " nvar=" << gpr::PhaseTimers::variance_count
                      << " pt_asm=" << gpr::PhaseTimers::assembly_seconds
                      << " pt_fac=" << gpr::PhaseTimers::factorization_seconds
                      << " nobj=" << gpr::PhaseTimers::objective_count
                      << " pt_obj=" << gpr::PhaseTimers::objective_seconds
                      << " pt_grad=" << gpr::PhaseTimers::gradient_seconds
                      << " nfac=" << gpr::PhaseTimers::factorization_count
                      << " fac_rows=" << gpr::PhaseTimers::factorization_rows
                      << " pt_resid=" << gpr::PhaseTimers::residual_seconds
                      << " pt_corr=" << gpr::PhaseTimers::correction_seconds
                      << " pt_subset=" << gpr::PhaseTimers::subset_seconds
                      << " pt_cond=" << gpr::PhaseTimers::condition_seconds
                      << " pt_chol=" << gpr::PhaseTimers::cholesky_seconds
                      << " pt_ginv="
                      << gpr::PhaseTimers::gradient_inverse_seconds
                      << " pt_gacc="
                      << gpr::PhaseTimers::gradient_accumulate_seconds
                      << " obj_rows=" << gpr::PhaseTimers::objective_rows
                      << " obj_ch=" << gpr::PhaseTimers::objective_channels
                      << " ngrad=" << gpr::PhaseTimers::gradient_count
                      << " ngeom=" << gpr::PhaseTimers::geometry_builds
                      << " rss_mb=" << detail::residentSetMegabytes()
                      << " rss_peak_mb=" << gpr::PhaseTimers::rss_peak_mb
                      << " rss_peak_phase=" << gpr::PhaseTimers::rss_peak_phase;
            gpr::PhaseTimers::reset();
            // Return freed heap to the system at the outer boundary: the
            // dense temporaries of a refit (n x n kernel, factors, per-
            // direction derivative matrices) are released here, and glibc
            // otherwise keeps their arenas mapped, so the resident size of
            // a long run reads fragmentation rather than live data.
#if defined(__GLIBC__)
            malloc_trim(0);
#endif
            neb_log() << " dt="
                      << std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - outer_wall_t0)
                             .count();
            neb_log() << std::endl;
            if (ci_adjacent_mep_checked && !ci_adjacent_mep_ok) {
                neb_log() << "[gp_oie] outer=" << outer
                          << (config.climbing_image_converged_only
                                  ? " ci_path_diagnostic: "
                                  : " ci_certificate_reject: ")
                          << detail::oieHookConvergenceRejectionDiagnostic(
                                 path, conv_ci_idx, config.conv_tol,
                                 model_noise_tol,
                                 config.climbing_image_converged_only)
                          << std::endl;
            }
        }
        // Non-converged outers still contribute one composition snapshot.
        push_composition_trace();
        // A refused purchase supplies no evidence. Release actions waiting on
        // that purchase and let fixed-point recovery select admissible data
        // or report non-convergence when it has no remaining action.
        const bool acquisition_blocked =
            acquisition_refused &&
            static_cast<long>(result.oracle_calls) == outer_start_oracle_calls;
        if (acquisition_blocked) {
            pending_fixed_point.clear();
            pending_band_action.clear();
            pending_band_action_acquisition.clear();
            frozen_sweep = false;
        }
        // An outer whose acquisition the oracle refused is a rejected
        // trial: the refused geometries stay unavailable and the next outer
        // chooses another acquisition. It is not a fixed point, since the
        // admissible set changed; the consecutive-failure bound ends a run
        // in which the oracle refuses every acquisition.
        const bool oracle_rejected_trial =
            acquisition_blocked && outer_oracle_refusal;
        if (oracle_rejected_trial)
            oracle_failures.failed("acquisition", outer_oracle_refusal_text);
        // A band without new observations or motion at the training-set
        // coordinate resolution needs measured-force recovery. Smaller
        // changes cannot produce a distinct oracle row and therefore do
        // not establish progress of the outer map.
        // Acquisition and hook bypasses do not evaluate the GP relaxation
        // map. A resolved measured proposal must return to that map before
        // unchanged coordinates can establish another fixed point.
        const bool outer_without_new_information =
            !result.converged && !frozen_sweep && !oracle_rejected_trial &&
            (acquisition_blocked ||
             (!skip_inner_for_pending_acquisition && !skip_inner_for_handoff &&
              !skip_inner_after_rejected_hook)) &&
            (worst_idx < 0 || !any_oracle_path_update) &&
            training_obs.R.rows() == outer_start_ntrain &&
            // A measurement this outer is new information even when
            // pruning kept the row count level (irc 11_trans_butadiene
            // ocineb: off-band acquisition at image 1, one row pruned,
            // fixed point declared at outer 84).
            static_cast<long>(result.oracle_calls) == outer_start_oracle_calls;
        if (!outer_without_new_information) {
            outer_cycle_anchor.resize(0);
            outer_cycle_epoch.clear();
            outer_cycle_power = 1;
            outer_cycle_steps = 0;
        }
        if (outer_without_new_information) {
            const Eigen::VectorXd current_signature =
                interiorPositionSignature(path);
            std::vector<std::uint64_t> current_epoch{
                static_cast<std::uint64_t>(result.oracle_calls),
                static_cast<std::uint64_t>(training_obs.R.rows()),
                session ? session->trainingRevision() : 0,
                gp.factorEpoch(),
                session ? session->globalModelSurrogateRevision() : 0,
                static_cast<std::uint64_t>(
                    detail::activeClimbingMarkerIndex(path) + 1),
                static_cast<std::uint64_t>(fixed_image + 1),
                static_cast<std::uint64_t>(ci_active),
                static_cast<std::uint64_t>(band_stepper.iteration())};
            if (session) {
                for (int i = 0;
                     i < static_cast<int>(session->image_models.size()); ++i) {
                    current_epoch.push_back(
                        session->imageModelSurrogateRevision(i));
                }
            }
            const Eigen::Vector3d current_parameters{
                trust_threshold, band_max_step, measured_variance_calibration};
            bool band_recurrent = false;
            if (outer_cycle_anchor.size() != current_signature.size() ||
                outer_cycle_anchor.size() == 0 ||
                outer_cycle_epoch != current_epoch ||
                outer_cycle_parameters != current_parameters) {
                outer_cycle_anchor = current_signature;
                outer_cycle_epoch = std::move(current_epoch);
                outer_cycle_parameters = current_parameters;
                outer_cycle_power = 1;
                outer_cycle_steps = 0;
            } else {
                ++outer_cycle_steps;
                const Eigen::Index dof = path.image(1).positions.size();
                band_recurrent = dof > 0;
                for (Eigen::Index offset = 0;
                     offset < current_signature.size() && band_recurrent;
                     offset += dof) {
                    band_recurrent = detail::positionsCoincide(
                        current_signature.segment(offset, dof),
                        outer_cycle_anchor.segment(offset, dof));
                }
                if (!band_recurrent && outer_cycle_steps == outer_cycle_power) {
                    outer_cycle_anchor = current_signature;
                    outer_cycle_steps = 0;
                    const auto largest =
                        std::numeric_limits<std::size_t>::max();
                    outer_cycle_power = outer_cycle_power <= largest / 2
                                            ? 2 * outer_cycle_power
                                            : largest;
                }
            }
            bool state_unchanged = true;
            for (int i = 1; i < path.numImages() - 1 && state_unchanged; ++i) {
                const Eigen::VectorXd& now = path.image(i).positions;
                const Eigen::VectorXd& then_pos =
                    outer_start_image_positions[i];
                state_unchanged = detail::positionsCoincide(now, then_pos);
            }
            if (state_unchanged || band_recurrent) {
                if (band_recurrent && config.verbose && log_rank == 0) {
                    neb_log() << "[gp_oie] outer=" << outer
                              << " fixed-point: recurrent band period="
                              << outer_cycle_steps << std::endl;
                }
                // Prefer CI-certified accept before reparam burn when the
                // climbing image and its adjacent MEP certificate both
                // support the same true-PES saddle.
                const int fp_ci =
                    detail::selectOieClimbingImageIndex(ci_active, path);
                // Recover the measurements this geometry already paid
                // for. The saddle energy certificate reads
                // Image::evaluated, and setPositions clears that flag on
                // every active interior image on every accepted inner
                // step -- tens of them in an outer. A band that returns
                // to a geometry it has already oracled therefore arrives
                // here holding no evidence, and the certificate refuses
                // a saddle the run has in fact measured. Observed on the
                // Baker board with the climbing image at a true force of
                // 0.0104 and a predicted force of 0.0203, both inside a
                // 0.0514 tolerance, rejected for want of a flag.
                //
                // This buys nothing and fabricates nothing: the restore
                // matches a training row against the image's exact
                // positions, so the certificate still rests on a real
                // oracle evaluation of the geometry being certified.
                for (int fp_i = (fp_ci > 0 ? fp_ci - 1 : -1);
                     fp_ci > 0 && fp_i <= fp_ci + 1; ++fp_i) {
                    if (fp_i <= 0 || fp_i >= path.numImages() - 1) continue;
                    if (path.image(fp_i).evaluated) continue;
                    (void)detail::restoreObservedImageIfPresent(
                        training_obs, path.image(fp_i));
                }
                const double fp_ci_force =
                    (ci_active && fp_ci > 0 && fp_ci < path.numImages() - 1 &&
                     path.nebForce(fp_ci).size() > 0)
                        ? path.saddleForce(fp_ci)
                        : std::numeric_limits<double>::infinity();
                const double fp_noise_tol =
                    detail::effectiveModelNoiseTolerance(config);
                const bool fp_energy_ok =
                    detail::hasTruePesSaddleEnergyCertificate(path, fp_ci,
                                                              config.conv_tol);
                const bool fp_ci_ok =
                    ci_active && fp_energy_ok && std::isfinite(fp_ci_force) &&
                    fp_ci_force < fp_noise_tol &&
                    (config.climbing_image_converged_only ||
                     detail::ciAdjacentPerpendicularForceConverged(
                         path, fp_ci, fp_noise_tol));
                if (fp_ci_ok) {
                    result.converged = true;
                    result.convergence_status =
                        detail::convergenceStatusForCurrentTolerance(config);
                    converged_worst_idx = fp_ci;
                    if (config.verbose && log_rank == 0) {
                        neb_log() << "[gp_oie] outer=" << outer
                                  << " fixed-point: accepting CI-certified "
                                     "saddle (ci_force="
                                  << fp_ci_force << " < tol=" << fp_noise_tol
                                  << ")\n";
                    }
                    break;
                }
                const Eigen::VectorXd signature =
                    interiorPositionSignature(path);
                fixed_point_history.observeTraining(
                    training_obs.R.rows(),
                    session ? session->trainingRevision()
                            : static_cast<std::uint64_t>(result.oracle_calls));
                // Only await when an acquisition target is still open.
                // Empty reselect (all current geometries already in the
                // training set) must fall through to re-schedule or clear;
                // otherwise the campaign spins forever with no oracle.
                if (pending_fixed_point.acquisition &&
                    pending_fixed_point.active() &&
                    detail::positionsCoincide(
                        signature, pending_fixed_point.source_signature)) {
                    if (config.verbose && log_rank == 0) {
                        const char* proposal_name =
                            pending_fixed_point.kind ==
                                    FixedPointProposalKind::MeasuredNebStep
                                ? "measured NEB step"
                            : pending_fixed_point.kind ==
                                    FixedPointProposalKind::MeasuredChainSweep
                                ? "measured chain"
                                : "reparameterization";
                        neb_log() << "[gp_oie] outer=" << outer
                                  << " fixed-point: awaiting " << proposal_name
                                  << " acquisition at image "
                                  << pending_fixed_point.acquisition.image_index
                                  << std::endl;
                    }
                    continue;
                }
                if (!acquisition_blocked &&
                    detail::shouldDeferOieFixedPointRecovery(
                        local_recovery_suppresses_replaceable_work,
                        oracle_performed)) {
                    if (config.verbose && log_rank == 0) {
                        neb_log() << "[gp_oie] outer=" << outer
                                  << " fixed-point: local recovery owns image "
                                  << local_recovery_image << std::endl;
                    }
                    continue;
                }
                bool recurring = false;
                for (const Eigen::VectorXd& seen: fixed_point_signatures) {
                    if (seen.size() == signature.size() &&
                        (seen.array() == signature.array()).all()) {
                        recurring = true;
                        break;
                    }
                }
                if (!recurring) {
                    bool recovery_scheduled = false;
                    if (config.oie_fixed_point_measured_step) {
                        const int recovery_ci =
                            ci_active && config.climbing_image_converged_only
                                ? fp_ci
                                : -1;
                        const int uncertainty_preferred_image =
                            recovery_ci > 0 ? recovery_ci
                                            : fixedPointTpePreferredImage();
                        if (!detail::allInteriorImagesObserved(
                                path, training_obs, recovery_ci)) {
                            std::vector<Eigen::VectorXd> current_positions =
                                snapshotPathPositions();
                            detail::ProposalAcquisitionTarget target =
                                selectFixedPointProposalTarget(
                                    current_positions,
                                    uncertainty_preferred_image, recovery_ci);
                            if (target) {
                                pending_fixed_point.acquisition =
                                    std::move(target);
                                pending_fixed_point.source_signature =
                                    signature;
                                pending_fixed_point.candidate_positions =
                                    std::move(current_positions);
                                pending_fixed_point.kind =
                                    FixedPointProposalKind::MeasuredChainSweep;
                                pending_fixed_point.climbing_image =
                                    recovery_ci;
                                recovery_scheduled = true;
                                if (config.verbose && log_rank == 0) {
                                    neb_log() << "[gp_oie] outer=" << outer
                                              << " fixed-point: acquiring true "
                                                 "force for current image "
                                              << pending_fixed_point.acquisition
                                                     .image_index
                                              << std::endl;
                                }
                            }
                        } else {
                            const int force_preferred_image =
                                recovery_ci > 0
                                    ? recovery_ci
                                    : detail::selectMeasuredBandForceTarget(
                                          path);
                            GPNEBConfig measured_recovery_config = config;
                            measured_recovery_config.lbfgs_inverse_curvature =
                                measured_band_recovery.inverseCurvature(
                                    force_preferred_image,
                                    config.lbfgs_inverse_curvature);
                            std::vector<Eigen::VectorXd> proposed_positions =
                                recovery_ci > 0
                                    ? detail::proposeCertifiedMeasuredNebStep(
                                          path, training_obs,
                                          measured_recovery_config, recovery_ci)
                                    : detail::proposeMeasuredNebStep(
                                          path, measured_recovery_config);
                            const Eigen::Index image_dof =
                                band_objective.imageDof();
                            const Eigen::Index expected_size =
                                static_cast<Eigen::Index>(path.numImages() -
                                                          2) *
                                image_dof;
                            if (image_dof > 0 && proposed_positions.size() ==
                                                     static_cast<std::size_t>(
                                                         path.numImages())) {
                                Eigen::VectorXd flat_proposal(expected_size);
                                bool valid_proposal = expected_size > 0;
                                for (int i = 1;
                                     i < path.numImages() - 1 && valid_proposal;
                                     ++i) {
                                    const Eigen::VectorXd& image_positions =
                                        proposed_positions
                                            [static_cast<std::size_t>(i)];
                                    valid_proposal =
                                        image_positions.size() == image_dof;
                                    if (valid_proposal) {
                                        flat_proposal.segment(
                                            static_cast<Eigen::Index>(i - 1) *
                                                image_dof,
                                            image_dof) = image_positions;
                                    }
                                }
                                if (valid_proposal) {
                                    (void)projectProposalToOuterTrust(
                                        flat_proposal);
                                    for (int i = 1; i < path.numImages() - 1;
                                         ++i) {
                                        proposed_positions
                                            [static_cast<std::size_t>(i)] =
                                                flat_proposal.segment(
                                                    static_cast<Eigen::Index>(
                                                        i - 1) *
                                                        image_dof,
                                                    image_dof);
                                    }
                                    detail::ProposalAcquisitionTarget target =
                                        selectFixedPointProposalTarget(
                                            proposed_positions,
                                            force_preferred_image, recovery_ci);
                                    if (target) {
                                        std::vector<Eigen::VectorXd> candidate =
                                            detail::isolateBandProposalImage(
                                                path, proposed_positions,
                                                target.image_index);
                                        if (!candidate.empty()) {
                                            pending_fixed_point.acquisition =
                                                std::move(target);
                                            pending_fixed_point
                                                .source_signature = signature;
                                            pending_fixed_point
                                                .candidate_positions =
                                                std::move(candidate);
                                            pending_fixed_point.kind =
                                                FixedPointProposalKind::
                                                    MeasuredNebStep;
                                            pending_fixed_point.climbing_image =
                                                recovery_ci;
                                            recovery_scheduled = true;
                                            if (config.verbose &&
                                                log_rank == 0) {
                                                neb_log()
                                                    << "[gp_oie] outer="
                                                    << outer
                                                    << " fixed-point: "
                                                       "acquiring "
                                                       "measured NEB step "
                                                       "at image "
                                                    << pending_fixed_point
                                                           .acquisition
                                                           .image_index
                                                    << std::endl;
                                            }
                                        }
                                    } else {
                                        bool proposal_moves_band = false;
                                        for (int i = 1;
                                             i < path.numImages() - 1; ++i) {
                                            proposal_moves_band =
                                                proposal_moves_band ||
                                                !detail::positionsCoincide(
                                                    proposed_positions
                                                        [static_cast<
                                                            std::size_t>(i)],
                                                    path.image(i).positions);
                                        }
                                        if (proposal_moves_band) {
                                            pending_fixed_point
                                                .source_signature = signature;
                                            pending_fixed_point
                                                .candidate_positions =
                                                std::move(proposed_positions);
                                            pending_fixed_point.kind =
                                                FixedPointProposalKind::
                                                    MeasuredNebStep;
                                            pending_fixed_point.climbing_image =
                                                recovery_ci;
                                            recovery_scheduled = true;
                                            if (config.verbose &&
                                                log_rank == 0) {
                                                neb_log()
                                                    << "[gp_oie] outer="
                                                    << outer
                                                    << " fixed-point: "
                                                       "applying "
                                                       "observed measured "
                                                       "NEB step"
                                                    << std::endl;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (recovery_scheduled) {
                        fixed_point_signatures.push_back(signature);
                        band_stepper.reset();
                        continue;
                    }
                    if (measured_reparam_restart_protected) {
                        if (config.verbose && log_rank == 0) {
                            neb_log()
                                << "[gp_oie] outer=" << outer
                                << " fixed-point: measured recovery anchor "
                                   "remains unconverged"
                                << std::endl;
                        }
                        break;
                    }
                    if (!config.oie_fixed_point_reparam) {
                        if (config.verbose && log_rank == 0) {
                            neb_log() << "[gp_oie] outer=" << outer
                                      << " fixed-point: recovery exhausted and "
                                         "reparameterization disabled"
                                      << std::endl;
                        }
                        break;
                    }
                    // Redistribution addresses only a measured tangential
                    // spring defect. The complete proposal must remain in
                    // the current image-local trust and posterior support;
                    // missing exact rows are acquired while the live band
                    // stays unchanged, and the measured force profile
                    // authorizes the eventual mutation.
                    const int reparam_anchor = ci_active ? fp_ci : -1;
                    std::vector<Eigen::VectorXd> proposed_positions =
                        detail::proposeReparametrizedBand(path, config,
                                                          reparam_anchor);
                    const auto reparam_support = fixedPointProposalSupport();
                    const bool launch_reparam =
                        detail::shouldLaunchFixedPointReparametrization(
                            path, proposed_positions, reparam_support,
                            reparam_anchor);
                    fixed_point_signatures.push_back(signature);
                    band_stepper.reset();
                    if (!launch_reparam) {
                        bool grant_mmf =
                            static_cast<bool>(config.outer_iter_hook) &&
                            session && ci_active;
                        for (const Eigen::VectorXd& spent:
                             fixed_point_mmf_grants) {
                            if (grant_mmf && spent.size() == signature.size() &&
                                (spent.array() == signature.array()).all()) {
                                grant_mmf = false;
                            }
                        }
                        if (grant_mmf) {
                            fixed_point_mmf_grants.push_back(signature);
                            fixed_point_requests_mmf = true;
                            if (config.verbose && log_rank == 0) {
                                neb_log() << "[gp_oie] outer=" << outer
                                          << " fixed-point: no redistribution "
                                             "recourse; granting one MMF burst"
                                          << std::endl;
                            }
                            continue;
                        }
                        if (config.verbose && log_rank == 0) {
                            neb_log()
                                << "[gp_oie] outer=" << outer
                                << " fixed-point: redistribution lacks "
                                   "measured tangential need or GP support"
                                << std::endl;
                        }
                        break;
                    }
                    detail::ProposalAcquisitionTarget unobserved_target =
                        detail::selectUnobservedBandProposalTarget(
                            proposed_positions, fixedPointTpePreferredImage(),
                            reparam_support,
                            [&](int, const Eigen::VectorXd& positions) {
                                return detail::hasPosition(training_obs,
                                                           positions);
                            });
                    if (unobserved_target) {
                        pending_fixed_point.acquisition =
                            std::move(unobserved_target);
                        pending_fixed_point.source_signature = signature;
                        pending_fixed_point.candidate_positions =
                            proposed_positions;
                        pending_fixed_point.kind =
                            FixedPointProposalKind::Reparameterization;
                        if (config.verbose && log_rank == 0) {
                            neb_log()
                                << "[gp_oie] outer=" << outer
                                << " fixed-point: acquiring unobserved "
                                   "reparametrization image "
                                << pending_fixed_point.acquisition.image_index
                                << std::endl;
                        }
                    } else {
                        pending_fixed_point.source_signature = signature;
                        pending_fixed_point.candidate_positions =
                            std::move(proposed_positions);
                        pending_fixed_point.kind =
                            FixedPointProposalKind::Reparameterization;
                        if (config.verbose && log_rank == 0) {
                            neb_log() << "[gp_oie] outer=" << outer
                                      << " fixed-point: applying observed "
                                         "reparametrization (anchor="
                                      << reparam_anchor << ")" << std::endl;
                        }
                    }
                } else {
                    // A completed resolution attempt left the outer map
                    // unchanged without a CI certificate.
                    bool grant_mmf =
                        static_cast<bool>(config.outer_iter_hook) && session &&
                        ci_active;
                    for (const Eigen::VectorXd& spent: fixed_point_mmf_grants) {
                        if (grant_mmf && spent.size() == signature.size() &&
                            (spent.array() == signature.array()).all()) {
                            grant_mmf = false;
                        }
                    }
                    if (grant_mmf) {
                        fixed_point_mmf_grants.push_back(signature);
                        fixed_point_requests_mmf = true;
                        if (config.verbose && log_rank == 0) {
                            neb_log() << "[gp_oie] outer=" << outer
                                      << " fixed-point recurred; granting "
                                         "one MMF burst before stopping"
                                      << std::endl;
                        }
                        continue;
                    }
                    if (config.verbose && log_rank == 0) {
                        neb_log() << "[gp_oie] outer=" << outer
                                  << " fixed-point resolution recurred without "
                                     "new information; stopping unconverged"
                                  << std::endl;
                    }
                    break;
                }
            }
        }
    }

    // Barrier from the convergence-gate's stored oracle data,
    // plus a single saddle-image oracle when needed.
    //
    // The convergence gate evaluates worst_idx through the
    // distributed oracle every outer iter and stores true E + G
    // into path.image(worst_idx). In Phase 2 worst_idx is the
    // latched climbing image = the highest-energy image, so the
    // converged worst_idx already carries the saddle's true-PES
    // energy and the barrier needs no recompute.
    //
    // In a Phase-1 convergence (the chain force fell everywhere
    // below tol before the climbing image ever activated),
    // worst_idx is the IMSPE / max-variance acquisition pick --
    // NOT the highest-energy image. Reading the barrier off that
    // image gives a value unrelated to the saddle (observed
    // baker_04_ch3o: 0.006 eV vs the true ~2 eV). So when the
    // GP-predicted highest-energy image differs from the oracled
    // worst_idx, evaluate that one image on the true PES -- a
    // single oracle call, not a full n_im chain validation pass.
    //
    // Non-converged runs (hit max_outer_iter) have no oracled
    // saddle; fall back to the GP-predicted highest-energy image
    // for a best-effort advisory barrier.
    path.computeNEBForces();
    if (result.converged) {
        const int gp_max_idx =
            detail::selectOieClimbingImageIndex(ci_active, path);
        if (converged_worst_idx >= 0 && gp_max_idx == converged_worst_idx) {
            // Saddle already carries true-PES energy from the gate.
            result.max_energy_image = converged_worst_idx;
        } else if (gp_max_idx > 0 && gp_max_idx < path.numImages() - 1) {
            // Phase-1 case: oracle the highest-energy image once so
            // the reported barrier is true-PES.
            const Eigen::VectorXd saddle_pos = path.image(gp_max_idx).positions;
            std::vector<char> saddle_measured;
            std::string saddle_failure;
            const auto saddle_result =
                evaluateTrialPoints({saddle_pos}, oracle, nullptr, {},
                                    config.oracle_session_restart_requested,
                                    &config.batch_oracle,
                                    config.oracle_batch_chunk, saddle_measured,
                                    saddle_failure)
                    .front();
            result.oracle_calls++;
            result.oracle_calls_validation++;
            if (!saddle_measured.front()) {
                // Without a true-PES energy at the band maximum the
                // barrier is the surrogate's; the result does not claim
                // convergence.
                if (config.verbose)
                    neb_log() << "[oracle-refused] saddle validation what="
                              << saddle_failure << std::endl;
                result.converged = false;
                result.convergence_status =
                    GPNEBConvergenceStatus::NotConverged;
            }
            const double e_saddle = saddle_result.energy;
            const Eigen::VectorXd g_saddle = saddle_result.gradient;
            if (!saddle_measured.front()) {
                result.max_energy_image = gp_max_idx;
            } else {
                path.image(gp_max_idx).energy = e_saddle;
                path.image(gp_max_idx).gradient = g_saddle;
                path.image(gp_max_idx).evaluated = true;
                if (session)
                    session->appendObservation(gp_max_idx, saddle_pos, e_saddle,
                                               g_saddle);
                result.max_energy_image = gp_max_idx;
            }
        } else {
            result.max_energy_image =
                (converged_worst_idx >= 0) ? converged_worst_idx : gp_max_idx;
        }
    } else {
        result.max_energy_image = path.highestEnergyImageIndex();
    }
    // The stop is the oracle force at the geometry that is returned. A
    // stored gradient from a step that this image no longer occupies does
    // not pass, and neither does a different image chosen after the stop.
    if (result.converged) {
        double force = std::numeric_limits<double>::infinity();
        const int returned = result.max_energy_image;
        const double returned_tol =
            result.convergence_status == GPNEBConvergenceStatus::ModelNoiseFloor
                ? detail::effectiveModelNoiseTolerance(config)
                : config.conv_tol;
        const bool returned_ok = detail::measuredForceBelowFinalTolerance(
            path, returned, returned_tol, false, training_obs, &force);
        const double returned_force = force;
        if (returned_ok) {
            result.returned_true_force = force;
        } else if (converged_worst_idx > 0 &&
                   converged_worst_idx != returned &&
                   detail::measuredForceBelowFinalTolerance(
                       path, converged_worst_idx, returned_tol, false,
                       training_obs, &force)) {
            result.max_energy_image = converged_worst_idx;
            result.returned_true_force = force;
            neb_log() << "[gp_oie] true force " << force << " at image "
                      << converged_worst_idx
                      << " is the returned geometry; image " << returned
                      << " is above tolerance " << returned_tol << std::endl;
        } else {
            neb_log() << "[gp_oie] true force " << returned_force
                      << " at the returned image " << returned
                      << " is above tolerance " << returned_tol
                      << "; not converged" << std::endl;
            result.returned_true_force = returned_force;
            result.converged = false;
            result.convergence_status = GPNEBConvergenceStatus::NotConverged;
        }
    }
    // Non-converged exits report from the ANCHOR band -- the best
    // state the run has MEASURED on the true PES -- never from
    // whatever mid-excursion band the wall kill happened to catch
    // (fast01 Baker 05 reported a 16.2 eV phantom while holding a
    // measured witness band at the correct scale).
    if (!result.converged && !anchor_positions.empty() &&
        static_cast<int>(anchor_positions.size()) == path.numImages()) {
        if (detail::restoreOiePathPositions(
                path, anchor_positions,
                /*preserve_climbing_marker=*/false)) {
            for (int i = 1; i < path.numImages() - 1; ++i) {
                (void)detail::restoreObservedImageIfPresent(training_obs,
                                                            path.image(i));
            }
            path.computeNEBForces();
            result.max_energy_image = path.highestEnergyImageIndex();
        }
    }
    // Forward barrier: E_saddle - E_reactant. The earlier
    // min(reactant, product) variant gave the reverse barrier for
    // exothermic reactions; on Baker24 it printed gpr_bar = 2.25
    // eV for 02_hcch vs eOn 0.27, even though both saddles were
    // the same -22.12 eV first-order TS (1 imag mode at -1.2 kcm
    // under PET-MAD-s, validated via scripts/validate_saddle.py).
    result.barrier_energy =
        detail::forwardBarrierEnergy(path, result.max_energy_image);
    result.reverse_barrier_energy = path.image(result.max_energy_image).energy -
                                    path.image(path.numImages() - 1).energy;
    if (config.channel_survey && result.converged &&
        !channel_survey_initial_band.empty()) {
        runChannelSurvey(gp, channel_survey_initial_band, path,
                         path.image(0).energy);
    }
    if (result.converged) {
        const int image = result.max_energy_image;
        double variance = std::numeric_limits<double>::quiet_NaN();
        if (image >= 0 && image < path.numImages())
            variance = path.image(image).posterior_variance;
        const double threshold = indexGateVarianceThreshold(gp.getSigma2());
        const Eigen::VectorXd gradient =
            image >= 0 && image < path.numImages()
                ? path.image(image).gradient
                : Eigen::VectorXd();
        const Eigen::VectorXd positions =
            image >= 0 && image < path.numImages()
                ? path.image(image).positions
                : Eigen::VectorXd();
        const int n_images = path.numImages();
        const int budget = vibrationalIndexOuterBudget(config, n_images);
        const bool force_already_under_tolerance =
            image > 0 && image < n_images - 1 &&
            path.image(image).evaluated &&
            std::isfinite(path.saddleForce(image)) &&
            path.saddleForce(image) < config.conv_tol;
        result.path = std::move(path_ptr);
        // A force already under tolerance is certified by gpNEB, once,
        // for every mode. This gate is the stop that has not reached it.
        // Both belong to the requested certificate.
        if (config.force_stop_certificate && !force_already_under_tolerance) {
            const Eigen::VectorXd reaction =
                image > 0 && image < n_images - 1 ? path.tangentAt(image)
                                                  : Eigen::VectorXd();
            const double saddle_energy =
                image >= 0 && image < n_images ? path.image(image).energy
                                               : std::numeric_limits<double>::quiet_NaN();
            const double force_noise =
                config.oracle_force_noise_rms != nullptr &&
                        std::isfinite(*config.oracle_force_noise_rms) &&
                        *config.oracle_force_noise_rms > 0.0
                    ? *config.oracle_force_noise_rms
                    : 0.0;
            const auto decision = decideVibrationalIndex(
                positions, gradient, &atoms_config, &gp, variance, threshold,
                config.lbfgs_max_move > 0.0 ? config.lbfgs_max_move
                                            : config.ci_stencil_step,
                gpr::optim::stencilStepOrDefault(config.ci_stencil_step),
                &oracle, &config.batch_oracle, config.oracle_batch_chunk,
                config.curvature_prescreen,
                reaction.size() == positions.size() ? &reaction : nullptr,
                saddle_energy, force_noise);
            applyVibrationalIndexDecision(result, decision, budget);
        }
    } else {
        result.path = std::move(path_ptr);
    }
    gp.logProfileSplitSummary();
    if (auto* tracker = gpr::track::activeRun(); tracker) {
        int terminal_rank = 0;
#ifdef GPR_HAVE_MPI
        int terminal_mpi_up = 0;
        MPI_Initialized(&terminal_mpi_up);
        if (terminal_mpi_up) MPI_Comm_rank(MPI_COMM_WORLD, &terminal_rank);
#endif
        if (terminal_rank == 0) {
            gpr::track::JsonRecord terminal;
            terminal.add("terminal", true)
                .add("converged", result.converged)
                .add("oracle_calls", static_cast<long>(result.oracle_calls))
                .add("oracle_calls_to_convergence",
                     static_cast<long>(result.oracle_calls_to_convergence()))
                .add("hyperparameter_refits",
                     static_cast<long>(result.hyperparameter_refits));
            tracker->appendRecord("band/terminal", terminal);
            tracker->flush();
        }
    }
    return std::move(result);
}

}  // namespace

namespace {

/**
 * @brief GP_LOCAL driver: one oracle call per outer iteration.
 *
 * The atoms that carry the endpoint motion form a Cartesian subspace with
 * a gradient GP. The remaining coordinates of every image take one
 * quasi-Newton step from the force measured at that image, with secant
 * pairs shared across the band because every image relaxes the same
 * substrate. After the step the GP relaxes the local subspace of each
 * image under the band projection, bounded by a trust sphere about the
 * image's last measurement. The worst image is then measured, and the
 * band is converged once every interior image is measured at its current
 * geometry below tolerance.
 */
GPNEBResult runGpLocalOie(NEBOracle& oracle, const GPNEBConfig& config,
                          std::unique_ptr<NEBPath>& path_ptr, NEBPath& path,
                          GPNEBResult& result, bool ci_active)
{
    const int n_images = path.numImages();
    const int n_int = n_images - 2;
    const Eigen::Index band_dof =
        n_images > 0 ? path.image(0).positions.size() : Eigen::Index(0);
    std::vector<Eigen::Index> local_dofs = detail::selectLocalPolishDofs(
        path.image(0).positions, path.image(n_images - 1).positions,
        config.gp_local_fraction, config.gp_local_radius);
    std::vector<char> is_local(static_cast<std::size_t>(band_dof), 0);
    std::vector<Eigen::Index> far_dofs;
    Eigen::Index d = 0, df = 0;
    const bool atomic = band_dof % 3 == 0 && band_dof > 0;
    const Eigen::Index per = atomic ? 3 : 1;
    const Eigen::Index n_atoms = band_dof / per;
    std::vector<char> local_atoms(static_cast<std::size_t>(n_atoms), 0);
    auto split_dofs = [&]() {
        std::fill(is_local.begin(), is_local.end(), 0);
        for (const auto k: local_dofs)
            is_local[static_cast<std::size_t>(k)] = 1;
        far_dofs.clear();
        for (Eigen::Index k = 0; k < band_dof; ++k)
            if (!is_local[static_cast<std::size_t>(k)]) far_dofs.push_back(k);
        d = static_cast<Eigen::Index>(local_dofs.size());
        df = static_cast<Eigen::Index>(far_dofs.size());
        std::fill(local_atoms.begin(), local_atoms.end(), 0);
        for (const auto k: local_dofs)
            local_atoms[static_cast<std::size_t>(k / per)] = 1;
        // The springs space the images by the local coordinates and act on
        // them alone. The substrate holds modes far softer than a spring
        // (free layers sliding over fixed ones); it follows the true force
        // and carries no spring. Rest lengths are measured on the whole
        // chord, so a band that holds them keeps the whole chord.
        if (d > 0 && df > 0 && path.springRestLengths().empty())
            path.setSpringCoordinates(local_dofs);
        else
            path.setSpringCoordinates({});
    };
    // The phase set moves in the local phase of a round: the local atoms
    // and their neighbours within the grow radius. Its shell atoms keep a
    // block-Jacobi scale from the substrate Hessian; everything outside it
    // stands still in that phase.
    std::vector<char> phase_atoms(static_cast<std::size_t>(n_atoms), 0);
    std::vector<char> is_phase(static_cast<std::size_t>(band_dof), 0);
    std::vector<Eigen::Index> phase_dofs, outside_dofs;
    std::vector<Eigen::Index> shell_atoms;
    std::vector<Eigen::Index> far_pos(static_cast<std::size_t>(band_dof), -1);
    // Shell radius of the phase set; stalled rounds widen it.
    double phase_radius = config.gp_local_grow_radius;
    auto build_phase_set = [&]() {
        phase_dofs = local_dofs;
        if (atomic && phase_radius > 0.0) {
            const auto grown = detail::selectLocalPolishDofs(
                path.image(0).positions, path.image(n_images - 1).positions,
                config.gp_local_fraction,
                std::max(config.gp_local_radius, phase_radius));
            phase_dofs.insert(phase_dofs.end(), grown.begin(), grown.end());
            std::sort(phase_dofs.begin(), phase_dofs.end());
            phase_dofs.erase(std::unique(phase_dofs.begin(), phase_dofs.end()),
                             phase_dofs.end());
        }
        std::fill(is_phase.begin(), is_phase.end(), 0);
        std::fill(phase_atoms.begin(), phase_atoms.end(), 0);
        for (const auto k: phase_dofs) {
            is_phase[static_cast<std::size_t>(k)] = 1;
            phase_atoms[static_cast<std::size_t>(k / per)] = 1;
        }
        outside_dofs.clear();
        for (Eigen::Index k = 0; k < band_dof; ++k)
            if (!is_phase[static_cast<std::size_t>(k)])
                outside_dofs.push_back(k);
        shell_atoms.clear();
        for (Eigen::Index atom = 0; atom < n_atoms; ++atom)
            if (phase_atoms[static_cast<std::size_t>(atom)] &&
                !local_atoms[static_cast<std::size_t>(atom)])
                shell_atoms.push_back(atom);
        std::fill(far_pos.begin(), far_pos.end(), -1);
        for (std::size_t p = 0; p < far_dofs.size(); ++p)
            far_pos[static_cast<std::size_t>(far_dofs[p])] =
                static_cast<Eigen::Index>(p);
    };
    split_dofs();
    build_phase_set();
    auto gather = [](const Eigen::VectorXd& v,
                     const std::vector<Eigen::Index>& idx) {
        Eigen::VectorXd out(static_cast<Eigen::Index>(idx.size()));
        for (std::size_t k = 0; k < idx.size(); ++k)
            out(static_cast<Eigen::Index>(k)) = v(idx[k]);
        return out;
    };
    auto scatter = [](const Eigen::VectorXd& part,
                      const std::vector<Eigen::Index>& idx,
                      Eigen::VectorXd& full) {
        for (std::size_t k = 0; k < idx.size(); ++k)
            full(idx[k]) = part(static_cast<Eigen::Index>(k));
    };
    auto clip_per_atom = [&](Eigen::VectorXd& step, double max_move) {
        double largest = 0.0;
        for (Eigen::Index g = 0; g + per <= step.size(); g += per)
            largest = std::max(largest, step.segment(g, per).norm());
        if (largest > max_move && largest > 0.0) step *= max_move / largest;
    };

    // Pair-additive baseline over every atom, available for Cartesian bands.
    std::unique_ptr<PairSplineModel> pair;
    // A cubic spline's force error scales as the fourth power of its knot
    // spacing; the spacing follows the force tolerance from 0.05 A at 0.01.
    const double pair_spacing =
        config.gp_local_pair_spacing > 0.0
            ? config.gp_local_pair_spacing
            : std::clamp(
                  0.05 * std::pow(std::max(config.conv_tol, 1e-6) / 0.01, 0.25),
                  0.01, 0.25);
    if (atomic && config.gp_local_pair_cutoff > 0.0) {
        PairSplineModel probe(n_atoms, config.frozen_positions, config.cell,
                              0.5, config.gp_local_pair_cutoff, pair_spacing);
        double closest = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n_images; ++i)
            closest = std::min(
                closest, probe.minimumSeparation(path.image(i).positions));
        const double r_min = std::isfinite(closest) ? 0.8 * closest : 0.5;
        pair = std::make_unique<PairSplineModel>(
            n_atoms, config.frozen_positions, config.cell, r_min,
            config.gp_local_pair_cutoff, pair_spacing);
        pair->setNoise(config.gp_local_noise, config.gp_local_noise);
        if (config.gp_local_pair_split > 0.0)
            pair->setTailSplit(config.gp_local_pair_split,
                               config.gp_local_pair_tail_refresh);
    }
    // Substrate Hessian of each image at its own geometry, refreshed when
    // the image moves past gp_local_far_refresh or the baseline is refitted.
    // One Cholesky factor of the reactant's substrate Hessian seeds the
    // quasi-Newton inverse on the far block of every image; the band
    // L-BFGS pairs supply the rest. The factor is shifted when indefinite
    // and refreshed with the baseline. It stays in double: a float Cholesky
    // rounds each entry onto a boundary a last-bit change in the pair
    // Hessian can cross, and the climb then leaves the basin.
    Eigen::LLT<Eigen::MatrixXd> far_llt;
    bool far_hessian_ready = false;
    double far_hessian_shift = 0.0;
    int far_factorisations = 0;
    // Images whose substrate response the reactant factor misrepresents
    // get their own factor at their own geometry, refreshed once they move
    // past gp_local_far_refresh.
    std::vector<char> own_far_factor(static_cast<std::size_t>(n_images), 0);
    std::vector<Eigen::LLT<Eigen::MatrixXd>> image_far_llt(
        static_cast<std::size_t>(n_images));
    std::vector<Eigen::VectorXd> image_far_at(
        static_cast<std::size_t>(n_images));
    std::vector<char> image_far_ok(static_cast<std::size_t>(n_images), 0);
    // The Hessians behind the factors, kept so that a round can refactor
    // them with the stiffness its tangents add (NEBPath::tangentStiffness).
    Eigen::MatrixXd far_hessian;
    std::vector<Eigen::MatrixXd> image_far_hessian(
        static_cast<std::size_t>(n_images));
    auto shifted_llt = [&](Eigen::MatrixXd H,
                           Eigen::LLT<Eigen::MatrixXd>& llt) {
        double shift = 0.0;
        for (int attempt = 0; attempt < 10; ++attempt) {
            if (shift > 0.0) H.diagonal().array() += shift;
            llt = factorSubstrate(H);
            ++far_factorisations;
            if (llt.info() == Eigen::Success) return true;
            shift = shift > 0.0 ? shift : 0.5;
        }
        return false;
    };
    auto image_far_ready = [&](int i) -> bool {
        if (!pair || !pair->ready() || df <= 0) return false;
        auto& at = image_far_at[static_cast<std::size_t>(i)];
        const Eigen::VectorXd& x = path.image(i).positions;
        bool stale = at.size() != x.size();
        if (!stale) {
            double moved = 0.0;
            for (Eigen::Index g = 0; g + per <= x.size(); g += per)
                moved = std::max(
                    moved, (x.segment(g, per) - at.segment(g, per)).norm());
            stale = moved > config.gp_local_far_refresh;
        }
        if (stale) {
            auto& H = image_far_hessian[static_cast<std::size_t>(i)];
            H = pair->hessian(x, far_dofs, i);
            image_far_ok[static_cast<std::size_t>(i)] =
                shifted_llt(H, image_far_llt[static_cast<std::size_t>(i)]) ? 1
                                                                           : 0;
            at = x;
        }
        return image_far_ok[static_cast<std::size_t>(i)] != 0;
    };
    std::vector<Eigen::Matrix3d> shell_block_inv(
        static_cast<std::size_t>(n_atoms), Eigen::Matrix3d::Identity());
    // The shared substrate factor plus one tangent stiffness. A later round
    // with the same Hessian and the same stiffness reuses the factor.
    int far_hessian_epoch = 0;
    int cached_stiff_epoch = -1;
    double cached_stiffness = std::numeric_limits<double>::quiet_NaN();
    Eigen::LLT<Eigen::MatrixXd> cached_stiffened_llt;
    auto factor_far_hessian = [&]() {
        far_hessian_ready = false;
        if (!pair || !pair->ready() || df <= 0) return;
        Eigen::MatrixXd H = pair->hessian(path.image(0).positions, far_dofs, 0);
        // Diagonal blocks of the shell atoms for the local phase.
        for (const auto atom: shell_atoms) {
            const Eigen::Index p = far_pos[static_cast<std::size_t>(3 * atom)];
            if (p < 0 || p + 2 >= df) continue;
            const Eigen::Matrix3d block = H.block<3, 3>(p, p);
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(block);
            Eigen::Vector3d inv = es.eigenvalues();
            const double floor =
                std::max(1e-2 * inv.cwiseAbs().maxCoeff(), 1e-3);
            for (int c = 0; c < 3; ++c)
                inv(c) = 1.0 / std::max(inv(c), floor);
            shell_block_inv[static_cast<std::size_t>(atom)] =
                es.eigenvectors() * inv.asDiagonal() *
                es.eigenvectors().transpose();
        }
        double shift = 0.0;
        for (int attempt = 0; attempt < 10; ++attempt) {
            if (shift > 0.0) H.diagonal().array() += shift;
            far_llt = factorSubstrate(H);
            ++far_factorisations;
            if (far_llt.info() == Eigen::Success) {
                far_hessian_ready = true;
                far_hessian_shift = shift;
                far_hessian = std::move(H);
                ++far_hessian_epoch;
                return;
            }
            shift = shift > 0.0 ? shift : 0.5;
        }
    };
    // Trust-region Newton step on the substrate Hessian by Steihaug-Toint
    // conjugate gradients: the step stops at the trust boundary or at the
    // first direction of nonpositive curvature, so a soft or indefinite
    // mode cannot dominate the move of every other atom.
    auto far_trust_step = [&](const Eigen::MatrixXd& far_hessian,
                              const Eigen::VectorXd& g, double radius) {
        Eigen::VectorXd z = Eigen::VectorXd::Zero(g.size());
        Eigen::VectorXd r = g;  // residual of H z = -g
        Eigen::VectorXd dvec = -r;
        const double g_norm = g.norm();
        if (!(g_norm > 0.0)) return z;
        const double tol = std::min(0.1, std::sqrt(g_norm)) * g_norm;
        const int max_iter =
            static_cast<int>(std::min<Eigen::Index>(g.size(), 200));
        for (int it = 0; it < max_iter; ++it) {
            const Eigen::VectorXd Hd = far_hessian * dvec;
            const double curvature = dvec.dot(Hd);
            if (!(curvature > 1e-12)) {
                // Follow the direction to the boundary.
                const double zd = z.dot(dvec), dd = dvec.squaredNorm();
                const double zz = z.squaredNorm();
                const double tau =
                    (-zd + std::sqrt(std::max(
                               zd * zd - dd * (zz - radius * radius), 0.0))) /
                    std::max(dd, 1e-300);
                return Eigen::VectorXd(z + tau * dvec);
            }
            const double alpha = r.squaredNorm() / curvature;
            const Eigen::VectorXd z_next = z + alpha * dvec;
            if (z_next.norm() >= radius) {
                const double zd = z.dot(dvec), dd = dvec.squaredNorm();
                const double zz = z.squaredNorm();
                const double tau =
                    (-zd + std::sqrt(std::max(
                               zd * zd - dd * (zz - radius * radius), 0.0))) /
                    std::max(dd, 1e-300);
                return Eigen::VectorXd(z + tau * dvec);
            }
            const Eigen::VectorXd r_next = r + alpha * Hd;
            z = z_next;
            if (r_next.norm() < tol) return z;
            const double beta = r_next.squaredNorm() / r.squaredNorm();
            r = r_next;
            dvec = -r + beta * dvec;
        }
        return z;
    };

    double observe_seconds = 0.0, gp_seconds = 0.0, restore_seconds = 0.0;
    // Residual model on the local subspace with the full geometry as input.
    LocalCartesianGP gp(band_dof, local_dofs);
    gp.setWindow(config.gp_local_window);
    gp.setNoise(config.gp_local_noise, config.gp_local_noise);
    gp.setLengthScaleBounds(0.05, 50.0);
    gp.setHyperparameters(1.0, 1.0);
    struct Raw {
        Eigen::VectorXd x;
        double energy;
        Eigen::VectorXd gradient;
        int slot;  // band image the geometry belongs to, for its pair list
    };
    std::deque<Raw> raw;
    bool gp_seeded = false;
    auto residual_targets = [&](const Raw& r, double& energy,
                                Eigen::VectorXd& local_gradient) {
        energy = r.energy;
        local_gradient = gather(r.gradient, local_dofs);
        if (pair && pair->ready()) {
            Eigen::VectorXd g;
            energy -= pair->energy(r.x, &g, r.slot);
            local_gradient -= gather(g, local_dofs);
        }
    };
    double seeded_sf2 = 1.0, seeded_ell = 1.0;
    auto rebuild_gp = [&]() {
        gp = LocalCartesianGP(band_dof, local_dofs);
        gp.setWindow(config.gp_local_window);
        gp.setNoise(config.gp_local_noise, config.gp_local_noise);
        gp.setLengthScaleBounds(0.05, 50.0);
        gp.setHyperparameters(seeded_sf2, seeded_ell);
        for (const auto& r: raw) {
            double e;
            Eigen::VectorXd g;
            residual_targets(r, e, g);
            gp.add(r.x, e, g);
        }
        if (gp.size() < 2) {
            gp.condition();
            return;
        }
        // With a pair baseline the residual is small and the data-spacing
        // seed suffices; without one the model carries the whole surface
        // and fits its hyperparameters on every rebuild.
        const int fit_iterations =
            pair ? config.gp_local_refit_iters
                 : std::max(config.gp_local_refit_iters, 20);
        if (!gp_seeded || !pair) {
            gp.setHyperparametersFromData(3.0);
            if (fit_iterations > 0) {
                (void)gp.fit(fit_iterations);
                ++result.hyperparameter_refits;
            } else {
                gp.condition();
            }
            seeded_sf2 = gp.signalVariance();
            seeded_ell = gp.lengthScale();
            gp_seeded = true;
        } else {
            gp.condition();
        }
    };
    // A measurement joins the baseline fit while the baseline still misses
    // its forces by more than a fifth of the tolerance anywhere; once the
    // pair function is pinned down, new points only feed the residual.
    bool pair_dirty = true;
    int pair_skipped = 0;
    auto record = [&](const Eigen::VectorXd& x, double energy,
                      const Eigen::VectorXd& gradient, int slot) {
        raw.push_back({x, energy, gradient, slot});
        while (static_cast<int>(raw.size()) > config.gp_local_window)
            raw.pop_front();
        const auto t0 = std::chrono::steady_clock::now();
        if (pair) {
            bool needed = true;
            if (pair->ready() && pair->observations() >= 4) {
                Eigen::VectorXd g;
                (void)pair->energy(x, &g, slot);
                const double miss = (gradient - g).lpNorm<Eigen::Infinity>();
                needed = !(miss < 0.2 * config.conv_tol);
            }
            if (needed) {
                pair->observe(x, energy, gradient, slot);
                pair_dirty = true;
            } else {
                ++pair_skipped;
            }
        }
        observe_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
        double e;
        Eigen::VectorXd g;
        residual_targets(raw.back(), e, g);
        gp.add(x, e, g);
    };
    // Fit the baseline when it has new data, refresh the substrate Hessian
    // and rebuild the residual model on the new baseline. Returns whether
    // the baseline changed.
    auto refit_models = [&]() {
        bool changed = false;
        if (pair && pair_dirty && pair->fit()) {
            factor_far_hessian();
            pair_dirty = false;
            changed = true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        rebuild_gp();
        gp_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
        return changed;
    };

    struct Measurement {
        bool have = false;
        Eigen::VectorXd positions;
        double energy = 0.0;
        Eigen::VectorXd gradient;
        double trust = 0.0;
        int count = 0;
    };
    std::vector<Measurement> meas(static_cast<std::size_t>(n_images));
    for (int i = 0; i < n_images; ++i) {
        const Image& image = path.image(i);
        auto& m = meas[static_cast<std::size_t>(i)];
        m.trust = config.gp_local_trust;
        if (!image.evaluated || image.gradient.size() != band_dof) continue;
        m.have = true;
        m.positions = image.positions;
        m.energy = image.energy;
        m.gradient = image.gradient;
        m.count = 1;
        raw.push_back({image.positions, image.energy, image.gradient, i});
        if (pair)
            pair->observe(image.positions, image.energy, image.gradient, i);
    }
    refit_models();
    // Only the retry after a stalled local band carries these springs.
    // A search that converges on the atoms that move between the endpoints
    // never reaches here, so its calls stay the ones that search made.
    // A substrate atom the local move pushes against its own endpoint
    // displacement, by more than the tolerance, then carries the fraction
    // of the configured spring equal to that push over the displacement,
    // and never more than the whole spring. An atom the endpoints agree
    // on has nothing to oppose, and one loaded below the tolerance stays
    // free, so a relaxed substrate is not pinned to the chord.
    if (config.gp_local_carry_springs && pair && pair->ready() && atomic &&
        !path.springCoordinates().empty() && path.springRestLengths().empty() &&
        config.spring_constant > 0.0 && config.conv_tol > 0.0) {
        const Eigen::VectorXd& reactant = path.image(0).positions;
        const Eigen::VectorXd& product = path.image(n_images - 1).positions;
        Eigen::VectorXd moved = reactant;
        for (const auto k: local_dofs) moved(k) = product(k);
        Eigen::VectorXd g_reactant, g_moved;
        const int spare = n_images;
        (void)pair->energy(reactant, &g_reactant, spare);
        (void)pair->energy(moved, &g_moved, spare);
        if (g_reactant.size() == band_dof && g_moved.size() == band_dof &&
            g_reactant.allFinite() && g_moved.allFinite()) {
            const Eigen::VectorXd induced = g_moved - g_reactant;
            std::vector<Eigen::Index> coords = path.springCoordinates();
            std::vector<double> weights(coords.size(), 1.0);
            for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
                if (local_atoms[static_cast<std::size_t>(atom)]) continue;
                const Eigen::Vector3d displacement =
                    (product - reactant).segment(3 * atom, 3);
                const double length = displacement.norm();
                if (!(length > 0.0)) continue;
                const double opposing =
                    -induced.segment(3 * atom, 3).dot(displacement) / length;
                if (!(opposing > config.conv_tol)) continue;
                const double weight = std::min(
                    1.0, opposing / (config.spring_constant * length));
                if (!(weight > 0.0)) continue;
                for (int axis = 0; axis < 3; ++axis) {
                    coords.push_back(3 * atom + axis);
                    weights.push_back(weight);
                }
            }
            if (coords.size() != path.springCoordinates().size())
                path.setSpringCoordinates(std::move(coords), std::move(weights));
        }
    }
    const double max_move =
        config.lbfgs_max_move > 0.0 ? config.lbfgs_max_move : 0.2;

    auto measured_current = [&](int i) {
        const auto& m = meas[static_cast<std::size_t>(i)];
        return m.have && m.positions.size() == band_dof &&
               (path.image(i).positions - m.positions)
                       .lpNorm<Eigen::Infinity>() < 1e-12;
    };
    // Local phase of a round: the far atoms stand still, so the baseline
    // pairs among them are constant and only the pairs touching a local
    // atom are summed; the far gradient keeps the value of the full
    // evaluation the phase started from.
    bool local_phase = false;
    std::vector<Eigen::VectorXd> phase_gradient(
        static_cast<std::size_t>(n_images));
    std::vector<double> phase_energy(static_cast<std::size_t>(n_images), 0.0);
    std::vector<Eigen::VectorXd> pair_cache_x(
        static_cast<std::size_t>(n_images));
    std::vector<Eigen::VectorXd> pair_cache_g(
        static_cast<std::size_t>(n_images));
    std::vector<double> pair_cache_e(static_cast<std::size_t>(n_images), 0.0);
    // Surrogate energy and gradient of an image: baseline plus residual.
    auto surrogate = [&](const Eigen::VectorXd& x, Eigen::VectorXd& gradient,
                         int slot = 0) {
        double energy = 0.0;
        gradient.setZero(band_dof);
        if (pair && pair->ready()) {
            auto& pg = phase_gradient[static_cast<std::size_t>(slot)];
            if (local_phase && pg.size() == band_dof) {
                gradient = pg;
                Eigen::VectorXd g_part;
                const double e_part =
                    pair->maskedEnergy(x, phase_atoms, &g_part, slot);
                for (const auto k: phase_dofs)
                    gradient(k) = g_part(k);
                energy = phase_energy[static_cast<std::size_t>(slot)] + e_part;
            } else {
                energy = pair->energy(x, &gradient, slot);
                pair_cache_x[static_cast<std::size_t>(slot)] = x;
                pair_cache_g[static_cast<std::size_t>(slot)] = gradient;
                pair_cache_e[static_cast<std::size_t>(slot)] = energy;
            }
        }
        if (config.gp_local_residual) {
            double e_res = 0.0;
            Eigen::VectorXd g_res;
            gp.predict(x, e_res, g_res);
            energy += e_res;
            for (std::size_t k = 0; k < local_dofs.size(); ++k)
                gradient(local_dofs[k]) += g_res(static_cast<Eigen::Index>(k));
        }
        return energy;
    };
    // Surrogate values of each image at the geometry they were computed
    // for, so repeated refreshes at an unchanged geometry cost nothing.
    struct SurrogateCache {
        Eigen::VectorXd x;
        double energy = 0.0;
        Eigen::VectorXd gradient;
        int model_epoch = -1;
    };
    std::vector<SurrogateCache> cache(static_cast<std::size_t>(n_images));
    int model_epoch = 0;
    auto cached_surrogate = [&](int i, Image& image) {
        auto& c = cache[static_cast<std::size_t>(i)];
        if (c.model_epoch == model_epoch && c.x.size() == band_dof &&
            (c.x - image.positions).lpNorm<Eigen::Infinity>() == 0.0) {
            image.energy = c.energy;
            image.gradient = c.gradient;
            return;
        }
        image.energy = surrogate(image.positions, image.gradient, i);
        c.x = image.positions;
        c.energy = image.energy;
        c.gradient = image.gradient;
        c.model_epoch = model_epoch;
    };
    // Measured images carry their oracle energy and gradient; moved images
    // carry the surrogate.
    auto restore = [&]() {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 1; i < n_images - 1; ++i) {
            Image& image = path.image(i);
            const auto& m = meas[static_cast<std::size_t>(i)];
            if (measured_current(i)) {
                image.energy = m.energy;
                image.gradient = m.gradient;
                image.evaluated = true;
                continue;
            }
            cached_surrogate(i, image);
            image.evaluated = false;
        }
        path.computeNEBForces();
        restore_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
    };
    auto image_converged = [&](int i) {
        return measured_current(i) &&
               path.nebForceMagnitude(i) < config.conv_tol;
    };

    // Band quasi-Newton memory kept across outer iterations; the surrogate
    // changes slowly once the baseline has settled.
    std::deque<Eigen::VectorXd> band_s_hist, band_y_hist;
    std::deque<double> band_rho_hist;
    Eigen::Index band_history_dof = -1;
    double h0_local = 0.05;
    int stall_rounds = 0;
    int grows = 0;
    double initial_max_force = 0.0;
    double local_fit_seconds = 0.0, local_polish_seconds = 0.0;
    double measure_seconds = 0.0;
    int polish_steps_total = 0;
    const int outer_budget = config.max_outer_iter;
    if (config.verbose) {
        neb_log() << "[gp_local] subspace dofs=" << d << " far=" << df << " of "
                  << band_dof << " fraction=" << config.gp_local_fraction
                  << " radius=" << config.gp_local_radius
                  << " window=" << config.gp_local_window
                  << " trust=" << config.gp_local_trust
                  << " pair_basis=" << (pair ? pair->nBasis() : 0)
                  << " pair_cutoff=" << (pair ? pair->cutoff() : 0.0)
                  << " far_hessian=" << (far_hessian_ready ? 1 : 0)
                  << " shift=" << far_hessian_shift
                  << " pair_rms=" << (pair ? pair->gradientResidual() : 0.0)
                  << "\n";
    }
    double last_far_step = 0.0;
    double last_far_force = 0.0;
    (void)far_trust_step;
    BandForceStall band_stall;
    const int stall_window = bandStallWindow(n_images, static_cast<int>(d));
    for (int outer = 0; outer < outer_budget; ++outer) {
        // 1. Models: baseline refit every outer, residual model rebuilt on
        //    the schedule and otherwise appended.
        const auto t0 = std::chrono::steady_clock::now();
        if (outer > 0) {
            const bool scheduled = config.gp_local_refit_every > 0 &&
                                   outer % config.gp_local_refit_every == 0;
            if (scheduled) {
                if (refit_models()) {
                    // The surrogate changed; the band memory is stale.
                    band_s_hist.clear();
                    band_y_hist.clear();
                    band_rho_hist.clear();
                }
            } else {
                gp.condition();
                ++result.fixed_theta_refreshes;
            }
            ++model_epoch;
        }
        const auto t1 = std::chrono::steady_clock::now();
        local_fit_seconds += std::chrono::duration<double>(t1 - t0).count();

        restore();
        if (!ci_active) {
            double band_force = 0.0;
            for (int i = 1; i < n_images - 1; ++i)
                band_force = std::max(band_force, path.nebForceMagnitude(i));
            if (initial_max_force <= 0.0 && std::isfinite(band_force))
                initial_max_force = band_force;
            if (detail::ciActivationForceGateReady(
                    config, ci_active, outer, band_force, initial_max_force))
                ci_active = true;
        }
        if (config.climbing_image && ci_active) path.enableClimbingImage();

        std::vector<char> frozen(static_cast<std::size_t>(n_images), 0);
        for (int i = 1; i < n_images - 1; ++i)
            frozen[static_cast<std::size_t>(i)] = image_converged(i) ? 1 : 0;
        std::vector<Eigen::VectorXd> anchor(static_cast<std::size_t>(n_images));
        for (int i = 1; i < n_images - 1; ++i) {
            const auto& m = meas[static_cast<std::size_t>(i)];
            anchor[static_cast<std::size_t>(i)] =
                m.have ? gather(m.positions, local_dofs)
                       : gather(path.image(i).positions, local_dofs);
        }
        const auto t2 = std::chrono::steady_clock::now();
        int steps = 0;
        // 2. Relax every unconverged image on the surrogate with one band
        //    quasi-Newton over all coordinates. The substrate block of the
        //    initial inverse Hessian is the baseline Hessian of each image,
        //    the local block a scalar scale, so the springs, the tangent
        //    projection and the climbing image act on every atom at once.
        if (band_dof > 0 && (gp.ready() || (pair && pair->ready()))) {
            std::vector<int> active;
            for (int i = 1; i < n_images - 1; ++i)
                if (!frozen[static_cast<std::size_t>(i)]) active.push_back(i);
            const Eigen::Index n_active =
                static_cast<Eigen::Index>(active.size());
            auto refresh = [&]() {
                for (int i = 1; i < n_images - 1; ++i) {
                    Image& image = path.image(i);
                    if (measured_current(i)) {
                        const auto& m = meas[static_cast<std::size_t>(i)];
                        image.energy = m.energy;
                        image.gradient = m.gradient;
                        image.evaluated = true;
                        continue;
                    }
                    cached_surrogate(i, image);
                    image.evaluated = false;
                }
                path.computeNEBForces();
            };
            auto band_force = [&]() {
                Eigen::VectorXd f(n_active * band_dof);
                for (Eigen::Index a = 0; a < n_active; ++a)
                    f.segment(a * band_dof, band_dof) =
                        path.nebForce(active[static_cast<std::size_t>(a)]);
                return f;
            };
            auto band_positions = [&]() {
                Eigen::VectorXd z(n_active * band_dof);
                for (Eigen::Index a = 0; a < n_active; ++a)
                    z.segment(a * band_dof, band_dof) =
                        path.image(active[static_cast<std::size_t>(a)])
                            .positions;
                return z;
            };
            // Per-coordinate scale of the local block from the diagonal of
            // the baseline Hessian at each active image: a positive metric
            // that cannot mix the climbing direction into the step.
            std::vector<Eigen::VectorXd> local_scale(
                static_cast<std::size_t>(n_active));
            if (config.gp_local_jacobi && pair && pair->ready() && d > 0) {
                for (Eigen::Index a = 0; a < n_active; ++a) {
                    const int i = active[static_cast<std::size_t>(a)];
                    const Eigen::VectorXd diag =
                        pair->hessian(path.image(i).positions, local_dofs, i)
                            .diagonal()
                            .cwiseAbs();
                    const double floor = std::max(0.1 * diag.mean(), 1e-3);
                    Eigen::VectorXd inv(d);
                    for (Eigen::Index k = 0; k < d; ++k)
                        inv(k) = 1.0 / std::max(diag(k), floor);
                    local_scale[static_cast<std::size_t>(a)] = inv;
                }
            }
            std::vector<char> own(static_cast<std::size_t>(n_active), 0);
            for (Eigen::Index a = 0; a < n_active; ++a) {
                const int i = active[static_cast<std::size_t>(a)];
                if (own_far_factor[static_cast<std::size_t>(i)] &&
                    image_far_ready(i))
                    own[static_cast<std::size_t>(a)] = 1;
            }
            // The factors of this round: the substrate Hessian plus the
            // stiffness the tangents add, set before the first band step.
            const Eigen::LLT<Eigen::MatrixXd>* round_far_llt = &far_llt;
            std::vector<Eigen::LLT<Eigen::MatrixXd>> stiffened_image_far_llt(
                static_cast<std::size_t>(n_images));
            std::vector<char> image_stiffened(
                static_cast<std::size_t>(n_images), 0);
            auto round_image_far_llt =
                [&](int i) -> const Eigen::LLT<Eigen::MatrixXd>& {
                const auto s = static_cast<std::size_t>(i);
                return image_stiffened[s] ? stiffened_image_far_llt[s]
                                          : image_far_llt[s];
            };
            auto apply_h0 = [&](const Eigen::VectorXd& q) {
                Eigen::VectorXd out = h0_local * q;
                for (Eigen::Index a = 0; a < n_active; ++a) {
                    const auto& inv = local_scale[static_cast<std::size_t>(a)];
                    if (inv.size() != d) continue;
                    for (std::size_t k = 0; k < local_dofs.size(); ++k)
                        out(a * band_dof + local_dofs[k]) =
                            inv(static_cast<Eigen::Index>(k)) *
                            q(a * band_dof + local_dofs[k]);
                }
                // Outside the phase set the force is zero while those atoms
                // stand still, so the local phase skips the substrate solve
                // and scales the shell atoms by their own Hessian blocks.
                if (local_phase) {
                    if (far_hessian_ready)
                        for (Eigen::Index a = 0; a < n_active; ++a)
                            for (const auto atom: shell_atoms)
                                out.segment<3>(a * band_dof + 3 * atom) =
                                    shell_block_inv[static_cast<std::size_t>(
                                        atom)] *
                                    q.segment<3>(a * band_dof + 3 * atom);
                    return out;
                }
                if (!far_hessian_ready) return out;
                // One triangular solve for the far blocks of every image on
                // the shared factor; images with their own factor solve alone.
                Eigen::MatrixXd q_far(df, n_active);
                for (Eigen::Index a = 0; a < n_active; ++a)
                    for (std::size_t k = 0; k < far_dofs.size(); ++k)
                        q_far(static_cast<Eigen::Index>(k), a) =
                            q(a * band_dof + far_dofs[k]);
                Eigen::MatrixXd sol = round_far_llt->solve(q_far);
                for (Eigen::Index a = 0; a < n_active; ++a) {
                    if (own[static_cast<std::size_t>(a)]) {
                        const int i = active[static_cast<std::size_t>(a)];
                        sol.col(a) = round_image_far_llt(i).solve(q_far.col(a));
                    }
                    for (std::size_t k = 0; k < far_dofs.size(); ++k)
                        out(a * band_dof + far_dofs[k]) =
                            sol(static_cast<Eigen::Index>(k), a);
                }
                return out;
            };
            const double inner_tol =
                config.gp_local_inner_tol_factor * config.conv_tol;
            if (band_history_dof != n_active * band_dof ||
                !config.gp_local_keep_memory) {
                band_s_hist.clear();
                band_y_hist.clear();
                band_rho_hist.clear();
                band_history_dof = n_active * band_dof;
            }
            auto& s_hist = band_s_hist;
            auto& y_hist = band_y_hist;
            auto& rho_hist = band_rho_hist;
            Eigen::VectorXd z_prev, f_prev;
            int inner = 0;
            double round_first_worst = -1.0, round_last_worst = -1.0;
            int round_worst_image = -1;
            const int ci_at_round_start = path.highestEnergyImageIndex();
            // The baseline tail is summed afresh for every image at the
            // start of the round and held fixed through its band steps.
            if (pair && pair->ready()) {
                for (int i = 0; i < n_images; ++i)
                    pair->staleTail(i);
                ++model_epoch;
            }
            // Once the substrate force is under the round tolerance the far
            // atoms stand still and the local atoms finish against them on
            // the pairs that touch them alone; the full band is checked
            // again before the round ends.
            local_phase = false;
            bool phase_changed = false;
            const bool phase_allowed = config.gp_local_phase && atomic &&
                                       df > 0 && d > 0 && pair && pair->ready();
            auto zero_far = [&](Eigen::VectorXd& v) {
                for (Eigen::Index a = 0; a < n_active; ++a)
                    for (const auto k: outside_dofs)
                        v(a * band_dof + k) = 0.0;
            };
            auto far_worst_of = [&](const Eigen::VectorXd& v) {
                double worst = 0.0;
                for (Eigen::Index a = 0; a < n_active; ++a)
                    worst = std::max(
                        worst,
                        gather(v.segment(a * band_dof, band_dof), outside_dofs)
                            .norm());
                return worst;
            };
            auto worst_of = [&](const Eigen::VectorXd& v) {
                double worst = 0.0;
                for (Eigen::Index a = 0; a < n_active; ++a) {
                    const double fa = v.segment(a * band_dof, band_dof).norm();
                    if (fa > worst) {
                        worst = fa;
                        round_worst_image = active[static_cast<std::size_t>(a)];
                    }
                }
                return worst;
            };
            int local_steps = 0, phase_entries = 0, full_steps_since_leave = 0;
            std::deque<Eigen::VectorXd> full_s_hist, full_y_hist;
            std::deque<double> full_rho_hist;
            auto enter_local_phase = [&]() {
                for (Eigen::Index a = 0; a < n_active; ++a) {
                    const int i = active[static_cast<std::size_t>(a)];
                    const auto s = static_cast<std::size_t>(i);
                    const Eigen::VectorXd& x = path.image(i).positions;
                    if (pair_cache_x[s].size() != band_dof ||
                        (pair_cache_x[s] - x).lpNorm<Eigen::Infinity>() !=
                            0.0) {
                        pair_cache_e[s] = pair->energy(x, &pair_cache_g[s], i);
                        pair_cache_x[s] = x;
                    }
                    phase_gradient[s] = pair_cache_g[s];
                    phase_energy[s] =
                        pair_cache_e[s] -
                        pair->maskedEnergy(x, phase_atoms, nullptr, i);
                }
                local_phase = true;
                phase_changed = true;
                ++phase_entries;
                ++model_epoch;
                // The full band's memory waits out the phase: the full
                // surrogate is unchanged, so its secant pairs stay valid.
                std::swap(full_s_hist, s_hist);
                std::swap(full_y_hist, y_hist);
                std::swap(full_rho_hist, rho_hist);
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
            };
            auto leave_local_phase = [&]() {
                local_phase = false;
                full_steps_since_leave = 0;
                phase_changed = true;
                ++model_epoch;
                std::swap(full_s_hist, s_hist);
                std::swap(full_y_hist, y_hist);
                std::swap(full_rho_hist, rho_hist);
                full_s_hist.clear();
                full_y_hist.clear();
                full_rho_hist.clear();
            };
            // The band force of an image depends on its own position
            // through the tangent as well as the gradient: across the path
            // it is held by the parallel gradient over the chord length on
            // top of the curvature of the surface. A substrate mode softer
            // than that (free layers sliding over fixed ones) would take
            // the Newton step of the bare Hessian several times too far,
            // so the factors of this round carry the tangent stiffness:
            // the largest over the images on the shared factor, each
            // image's own on its own factor.
            if (far_hessian_ready && n_active > 0 && far_hessian.rows() == df) {
                refresh();
                double shared_stiffness = 0.0;
                for (Eigen::Index a = 0; a < n_active; ++a) {
                    const int i = active[static_cast<std::size_t>(a)];
                    const double stiffness = path.tangentStiffness(i);
                    if (!(stiffness > 0.0) || !std::isfinite(stiffness))
                        continue;
                    if (!own[static_cast<std::size_t>(a)]) {
                        shared_stiffness =
                            std::max(shared_stiffness, stiffness);
                        continue;
                    }
                    const auto s = static_cast<std::size_t>(i);
                    if (image_far_hessian[s].rows() != df) continue;
                    Eigen::MatrixXd H = image_far_hessian[s];
                    H.diagonal().array() += stiffness;
                    if (shifted_llt(std::move(H), stiffened_image_far_llt[s]))
                        image_stiffened[s] = 1;
                }
                if (shared_stiffness > 0.0) {
                    if (cached_stiff_epoch == far_hessian_epoch &&
                        cached_stiffness == shared_stiffness &&
                        cached_stiffened_llt.info() == Eigen::Success) {
                        round_far_llt = &cached_stiffened_llt;
                    } else {
                        Eigen::MatrixXd H = far_hessian;
                        H.diagonal().array() += shared_stiffness;
                        if (shifted_llt(std::move(H), cached_stiffened_llt)) {
                            cached_stiff_epoch = far_hessian_epoch;
                            cached_stiffness = shared_stiffness;
                            round_far_llt = &cached_stiffened_llt;
                        }
                    }
                }
            }
            // The local phase runs while the substrate force is the smaller
            // part and the local force keeps falling by three per cent a
            // step; the full band takes over otherwise.
            double worst_prev = -1.0;
            for (; inner < config.gp_local_inner_max && n_active > 0; ++inner) {
                refresh();
                Eigen::VectorXd f = band_force();
                if (local_phase) zero_far(f);
                double worst = worst_of(f);
                if (local_phase)
                    ++local_steps;
                else
                    ++full_steps_since_leave;
                const bool local_stalled = local_phase && worst_prev > 0.0 &&
                                           worst > 0.97 * worst_prev;
                if (local_phase &&
                    (!(worst > inner_tol) || !f.allFinite() || local_stalled)) {
                    leave_local_phase();
                    refresh();
                    f = band_force();
                    worst = worst_of(f);
                } else if (!local_phase && phase_allowed && phase_entries < 5 &&
                           (phase_entries == 0 ||
                            full_steps_since_leave >= 2) &&
                           worst > inner_tol && f.allFinite() &&
                           far_worst_of(f) <=
                               std::max(inner_tol, 0.5 * worst)) {
                    enter_local_phase();
                    zero_far(f);
                    worst = worst_of(f);
                }
                if (round_first_worst < 0.0) round_first_worst = worst;
                round_last_worst = worst;
                if (!(worst > inner_tol) || !f.allFinite()) break;
                const Eigen::VectorXd z = band_positions();
                if (inner > 0 && !phase_changed) {
                    const Eigen::VectorXd sv = z - z_prev;
                    const Eigen::VectorXd yv = f_prev - f;
                    const double sy = sv.dot(yv);
                    if (sy > 1e-14 && std::isfinite(sy)) {
                        s_hist.push_back(sv);
                        y_hist.push_back(yv);
                        rho_hist.push_back(1.0 / sy);
                        while (static_cast<int>(s_hist.size()) >
                               config.lbfgs_memory) {
                            s_hist.pop_front();
                            y_hist.pop_front();
                            rho_hist.pop_front();
                        }
                        // Scale the local block from its own secant pair.
                        double sl = 0.0, yl = 0.0;
                        for (Eigen::Index a = 0; a < n_active; ++a)
                            for (std::size_t k = 0; k < local_dofs.size();
                                 ++k) {
                                const Eigen::Index idx =
                                    a * band_dof + local_dofs[k];
                                sl += sv(idx) * yv(idx);
                                yl += yv(idx) * yv(idx);
                            }
                        if (sl > 0.0 && yl > 0.0)
                            h0_local = std::clamp(sl / yl, 1e-3, 1.0);
                    } else {
                        s_hist.clear();
                        y_hist.clear();
                        rho_hist.clear();
                    }
                }
                Eigen::VectorXd step = -gpr::optim::twoLoopRecursion(
                    s_hist, y_hist, rho_hist, f, apply_h0);
                if (!(step.dot(f) > 0.0) || !step.allFinite()) {
                    s_hist.clear();
                    y_hist.clear();
                    rho_hist.clear();
                    step = apply_h0(f);
                }
                clip_per_atom(step, max_move);
                if (local_phase) zero_far(step);
                // Trust spheres about the measurement bound the move: the
                // local subspace by the adapted radius, the substrate by
                // its own.
                auto apply_step = [&](const Eigen::VectorXd& delta) {
                    for (Eigen::Index a = 0; a < n_active; ++a) {
                        const int i = active[static_cast<std::size_t>(a)];
                        Image& image = path.image(i);
                        Eigen::VectorXd target =
                            z.segment(a * band_dof, band_dof) +
                            delta.segment(a * band_dof, band_dof);
                        const auto& anc = anchor[static_cast<std::size_t>(i)];
                        const double trust =
                            meas[static_cast<std::size_t>(i)].trust;
                        Eigen::VectorXd disp = gather(target, local_dofs) - anc;
                        const double dn = disp.norm();
                        if (dn > trust && dn > 0.0)
                            scatter(anc + disp * (trust / dn), local_dofs,
                                    target);
                        const auto& m = meas[static_cast<std::size_t>(i)];
                        if (df > 0 && m.have &&
                            config.gp_local_far_trust > 0.0) {
                            const Eigen::VectorXd far_anchor =
                                gather(m.positions, far_dofs);
                            Eigen::VectorXd far_disp =
                                gather(target, far_dofs) - far_anchor;
                            const double fn = far_disp.norm();
                            if (fn > config.gp_local_far_trust)
                                scatter(
                                    far_anchor +
                                        far_disp *
                                            (config.gp_local_far_trust / fn),
                                    far_dofs, target);
                        }
                        image.positions = target;
                        path.pinFixedAtoms(image.positions);
                    }
                };
                if (config.gp_local_safeguard) {
                    // A step that raises the largest surrogate band force by
                    // more than half is halved; one that still does after
                    // three halvings drops the quasi-Newton memory and takes
                    // a short descent. The accepted trial's surrogate values
                    // stay cached for the next iteration.
                    bool accepted = false;
                    for (int halving = 0; halving < 3; ++halving) {
                        apply_step(step);
                        refresh();
                        Eigen::VectorXd f_trial = band_force();
                        if (local_phase) zero_far(f_trial);
                        double trial_worst = 0.0;
                        for (Eigen::Index a = 0; a < n_active; ++a)
                            trial_worst = std::max(
                                trial_worst,
                                f_trial.segment(a * band_dof, band_dof).norm());
                        if (!std::isfinite(trial_worst)) break;
                        if (trial_worst <= 1.5 * worst) {
                            accepted = true;
                            break;
                        }
                        step *= 0.5;
                    }
                    if (!accepted) {
                        s_hist.clear();
                        y_hist.clear();
                        rho_hist.clear();
                        step = apply_h0(f);
                        clip_per_atom(step, 0.25 * max_move);
                        apply_step(step);
                    }
                } else {
                    apply_step(step);
                }
                z_prev = z;
                f_prev = f;
                phase_changed = false;
                worst_prev = worst;
            }
            if (local_phase) {
                leave_local_phase();
                refresh();
            }
            steps = inner;
            // A round that fails to lower the worst image's force by a tenth
            // moves that image onto its own substrate factor; a second such
            // round in a row grows the local set by the neighbours of the
            // atoms it holds, so atoms that respond anharmonically leave the
            // quadratic substrate model.
            const bool stalled = round_worst_image > 0 &&
                                 round_first_worst > 0.0 &&
                                 round_last_worst > 0.9 * round_first_worst &&
                                 round_last_worst > 10.0 * config.conv_tol;
            if (stalled && df > 0)
                own_far_factor[static_cast<std::size_t>(round_worst_image)] = 1;
            stall_rounds = stalled ? stall_rounds + 1 : 0;
            if (stalled && stall_rounds >= 3 && grows < 2 && atomic &&
                config.gp_local_grow_radius > 0.0) {
                // Atoms that respond anharmonically leave the quadratic
                // substrate model by joining the phase set, whose shell
                // widens by one grow radius; the residual model keeps its
                // dofs, so the substrate factor keeps its shape.
                phase_radius += config.gp_local_grow_radius;
                build_phase_set();
                ++grows;
                stall_rounds = 0;
                if (far_hessian_ready) factor_far_hessian();
                ++model_epoch;
                if (config.verbose)
                    neb_log() << "[gp_local] grow outer=" << outer
                              << " phase_radius=" << phase_radius
                              << " phase_dofs=" << phase_dofs.size() << "\n";
            }
            if (config.verbose && n_active > 0) {
                double worst_local = 0.0, worst_far = 0.0;
                if (round_worst_image > 0) {
                    const Eigen::VectorXd fw = path.nebForce(round_worst_image);
                    worst_local = gather(fw, local_dofs).norm();
                    worst_far = df > 0 ? gather(fw, far_dofs).norm() : 0.0;
                }
                neb_log() << "[gp_local] round outer=" << outer
                          << " steps=" << inner
                          << " worst_image=" << round_worst_image
                          << " F_first=" << round_first_worst
                          << " F_last=" << round_last_worst
                          << " F_local=" << worst_local
                          << " F_far=" << worst_far
                          << " ci_start=" << ci_at_round_start
                          << " ci_end=" << path.highestEnergyImageIndex()
                          << " active=" << n_active
                          << " local_steps=" << local_steps
                          << " phase_entries=" << phase_entries << "\n";
            }
        }
        polish_steps_total += steps;
        local_polish_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t2)
                .count();

        // 4. Convergence on measured forces only.
        restore();
        double max_force = 0.0;
        double max_true_force = 0.0;
        bool all_measured = true;
        for (int i = 1; i < n_images - 1; ++i) {
            const double f = path.nebForceMagnitude(i);
            max_force = std::max(max_force, f);
            if (measured_current(i))
                max_true_force = std::max(max_true_force, f);
            else
                all_measured = false;
        }
        result.max_force_history.push_back(max_force);
        result.outer_iterations = outer + 1;
        const auto saddle_candidate = [&]() {
            // The stop names the bead that is climbing. The energy
            // maximum can be a different bead after the surrogate step.
            if (ci_active && config.climbing_image_converged_only)
                return detail::activeClimbingMarkerIndex(path);
            return ci_active ? path.highestEnergyImageIndex()
                             : detail::bestEvaluatedSaddleCandidate(path);
        };
        // The band returns once its candidate is measured under the final
        // tolerance. A returned band carries an oracle result at every
        // interior image, so the images that moved since their
        // measurement are measured where they stand first; the candidate
        // is already measured and does not move. The measured neighbours
        // can change the tangent at the candidate, so its force is read
        // again.
        const auto returns_on_candidate = [&]() {
            if (!detail::evaluatedTrueForceBelowFinalTolerance(
                    path, saddle_candidate(), config.conv_tol, !ci_active))
                return false;
            std::vector<int> stale;
            for (int i = 1; i < n_images - 1; ++i)
                if (!measured_current(i)) stale.push_back(i);
            if (stale.empty()) return true;
            std::vector<Eigen::VectorXd> points;
            for (const int i: stale)
                points.push_back(path.image(i).positions);
            const auto t_measure = std::chrono::steady_clock::now();
            std::vector<char> measured;
            std::string failure;
            auto res = evaluateTrialPoints(
                points, oracle, nullptr, {},
                config.oracle_session_restart_requested, &config.batch_oracle,
                config.oracle_batch_chunk, measured, failure);
            result.oracle_calls += static_cast<int>(points.size());
            result.oracle_calls_outer += static_cast<int>(points.size());
            measure_seconds += std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - t_measure)
                                   .count();
            bool complete = true;
            for (std::size_t k = 0; k < stale.size(); ++k) {
                const int i = stale[k];
                auto& mk = meas[static_cast<std::size_t>(i)];
                if (measured.size() <= k || !measured[k]) {
                    // A refused geometry returns the image to its
                    // measurement; an image never measured leaves the
                    // band incomplete and the search goes on.
                    if (mk.have)
                        path.image(i).positions = mk.positions;
                    else
                        complete = false;
                    continue;
                }
                Image& img = path.image(i);
                mk.have = true;
                mk.positions = img.positions;
                mk.energy = res[k].energy;
                mk.gradient = res[k].gradient;
                ++mk.count;
                img.energy = res[k].energy;
                img.gradient = res[k].gradient;
                img.evaluated = true;
                record(img.positions, img.energy, img.gradient, i);
            }
            restore();
            return complete &&
                   detail::evaluatedTrueForceBelowFinalTolerance(
                       path, saddle_candidate(), config.conv_tol, !ci_active);
        };
        if (returns_on_candidate()) {
            const int measured_candidate = saddle_candidate();
            result.converged = true;
            result.convergence_status = GPNEBConvergenceStatus::ForceTolerance;
            if (config.verbose)
                neb_log() << "[gp_local] outer=" << outer << " true force "
                          << path.saddleForce(measured_candidate)
                          << " at image " << measured_candidate
                          << " is below tolerance; returning that geometry\n";
            break;
        }
        double stop_force = max_force;
        if (ci_active && config.climbing_image_converged_only) {
            const int climbing = saddle_candidate();
            stop_force = (climbing > 0 && climbing < n_images - 1)
                             ? path.saddleForce(climbing)
                             : std::numeric_limits<double>::infinity();
        }
        if (all_measured && detail::outerConvergenceCertifiedByTolerance(
                                config, path, ci_active, stop_force)) {
            result.converged = true;
            result.convergence_status =
                detail::convergenceStatusForCurrentTolerance(config);
            if (config.verbose)
                neb_log() << "[gp_local] outer=" << outer
                          << " converged max_F=" << max_force
                          << " noracle=" << result.oracle_calls << "\n";
            break;
        }

        // 5. Measure the worst images whose geometry has no oracle data, up
        //    to gp_local_batch per round. An image measured at its current
        //    geometry above tolerance needs another relaxation round, not a
        //    repeated call.
        std::vector<std::pair<double, int>> candidates;
        bool pending_relaxation = false;
        for (int i = 1; i < n_images - 1; ++i) {
            if (image_converged(i)) continue;
            if (measured_current(i)) {
                pending_relaxation = true;
                continue;
            }
            candidates.emplace_back(path.nebForceMagnitude(i), i);
        }
        if (candidates.empty()) {
            if (pending_relaxation && steps > 0) continue;
            break;
        }
        std::sort(
            candidates.begin(), candidates.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
        // Early rounds measure one image; a band that keeps needing rounds
        // measures more per round, up to gp_local_batch_max.
        int batch = std::max(1, config.gp_local_batch);
        // A short band measures every interior image each round: its
        // relaxation costs as much as a long band's and a sweep halves the
        // rounds for a few extra calls.
        if (n_int <= config.gp_local_sweep_images)
            batch = std::max(batch, n_int);
        if (config.gp_local_batch_growth > 0)
            batch = std::max(batch, 1 + outer / config.gp_local_batch_growth);
        batch = std::min(batch, std::max(1, config.gp_local_batch_max));
        if (static_cast<int>(candidates.size()) > batch)
            candidates.resize(static_cast<std::size_t>(batch));
        const int target = candidates.front().second;
        const double worst = candidates.front().first;
        std::vector<Eigen::VectorXd> points;
        std::vector<double> predicted;
        for (const auto& c: candidates) {
            points.push_back(path.image(c.second).positions);
            predicted.push_back(path.image(c.second).energy);
        }
        const auto t_measure = std::chrono::steady_clock::now();
        std::vector<char> measured;
        std::string failure;
        auto res = evaluateTrialPoints(
            points, oracle, nullptr, {},
            config.oracle_session_restart_requested, &config.batch_oracle,
            config.oracle_batch_chunk, measured, failure);
        result.oracle_calls += static_cast<int>(points.size());
        result.oracle_calls_outer += static_cast<int>(points.size());
        measure_seconds += std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t_measure)
                               .count();
        double surprise = 0.0;
        for (std::size_t k = 0; k < candidates.size(); ++k) {
            const int i = candidates[k].second;
            auto& mk = meas[static_cast<std::size_t>(i)];
            if (measured.size() <= k || !measured[k]) {
                // A refused geometry returns the image to its measurement.
                if (mk.have) path.image(i).positions = mk.positions;
                mk.trust = std::max(0.5 * mk.trust, 0.02);
                if (config.verbose)
                    neb_log() << "[gp_local] outer=" << outer << " image=" << i
                              << " refused what=" << failure << "\n";
                continue;
            }
            Image& img = path.image(i);
            const double s_k = std::isfinite(predicted[k])
                                   ? std::abs(res[k].energy - predicted[k])
                                   : 0.0;
            surprise = std::max(surprise, s_k);
            // An energy surprise of a hundred force tolerances over an Angstrom
            // halves the trust sphere; ten widen it.
            if (s_k > 100.0 * config.conv_tol)
                mk.trust = std::max(0.5 * mk.trust, 0.02);
            else if (s_k < 10.0 * config.conv_tol)
                mk.trust = std::min(1.5 * mk.trust,
                                    std::max(1.0, config.gp_local_trust));
            mk.have = true;
            mk.positions = img.positions;
            mk.energy = res[k].energy;
            mk.gradient = res[k].gradient;
            ++mk.count;
            img.energy = res[k].energy;
            img.gradient = res[k].gradient;
            img.evaluated = true;
            record(img.positions, img.energy, img.gradient, i);
        }
        auto& m = meas[static_cast<std::size_t>(target)];
        Image& image = path.image(target);
        if (!m.have ||
            (image.positions - m.positions).lpNorm<Eigen::Infinity>() > 0.0) {
            continue;
        }
        const double far_moved_last = 0.0;
        (void)far_moved_last;
        restore();
        // The baseline evaluation refreshes the reactant slot's neighbour
        // list and pair cache. It used to run only while logging, so
        // --quiet kept that list stale and the band took another path.
        Eigen::VectorXd g_model;
        double far_model_error = 0.0, local_model_error = 0.0;
        (void)surrogate(image.positions, g_model);
        if (df > 0)
            far_model_error = (gather(g_model, far_dofs) -
                               gather(image.gradient, far_dofs))
                                  .norm();
        if (d > 0)
            local_model_error = (gather(g_model, local_dofs) -
                                 gather(image.gradient, local_dofs))
                                    .norm();
        if (config.verbose) {
            // Largest per-atom true force of the measured image and whether
            // that atom belongs to the local subspace.
            Eigen::Index worst_atom = -1;
            double worst_atom_force = 0.0;
            for (Eigen::Index g = 0; g + per <= band_dof; g += per) {
                const double f = image.gradient.segment(g, per).norm();
                if (f > worst_atom_force) {
                    worst_atom_force = f;
                    worst_atom = g / per;
                }
            }
            neb_log()
                << "[gp_local] outer=" << outer << " image=" << target
                << " far_moved=" << far_moved_last
                << " far_model_err=" << far_model_error
                << " local_model_err=" << local_model_error << " worst_pos="
                << Eigen::VectorXd(worst_atom >= 0 ? image.positions.segment(
                                                         worst_atom * per, per)
                                                   : Eigen::VectorXd())
                       .transpose()
                << " worst_F="
                << Eigen::VectorXd(worst_atom >= 0 ? image.gradient.segment(
                                                         worst_atom * per, per)
                                                   : Eigen::VectorXd())
                       .transpose()
                << " worst_atom=" << worst_atom
                << " worst_atom_F=" << worst_atom_force << " worst_local="
                << (worst_atom >= 0 &&
                            local_atoms[static_cast<std::size_t>(worst_atom)]
                        ? 1
                        : 0)
                << " neb_F=" << path.nebForceMagnitude(target)
                << " raw_F=" << image.gradient.norm() << " E=" << image.energy
                << "\n";
            neb_log() << "[gp_local] outer=" << outer << " image=" << target
                      << " est_F=" << worst
                      << " true_F=" << path.nebForceMagnitude(target)
                      << " max_true_F=" << max_true_force
                      << " surprise=" << surprise << " trust=" << m.trust
                      << " ci=" << (ci_active ? 1 : 0)
                      << " hi=" << path.highestEnergyImageIndex()
                      << " polish=" << steps << " n_obs=" << gp.size()
                      << " ell=" << gp.lengthScale()
                      << " pair_rms=" << (pair ? pair->gradientResidual() : 0.0)
                      << " far_F=" << last_far_force
                      << " far_step=" << last_far_step
                      << " far_H=" << (far_hessian_ready ? 1 : 0)
                      << " noracle=" << result.oracle_calls << "\n";
        }
        if (returns_on_candidate()) {
            result.converged = true;
            result.convergence_status = GPNEBConvergenceStatus::ForceTolerance;
            result.outer_iterations = outer + 1;
            result.max_energy_image = saddle_candidate();
            break;
        }
        if (config.band_stall) {
            noteLowestCertifiedClimb(band_stall, path, path.highestEnergyImageIndex());
            double measured_max = 0.0;
            for (int i = 1; i < n_images - 1; ++i)
                measured_max = std::max(measured_max, path.nebForceMagnitude(i));
            const BandStallAction action = observeMaxBandForce(
                band_stall, measured_max, config.conv_tol, stall_window);
            if (action != BandStallAction::Continue) {
                restoreCertifiedClimb(path, band_stall);
                for (int i = 0; i < n_images; ++i) {
                    const Image& img = path.image(i);
                    auto& mk = meas[static_cast<std::size_t>(i)];
                    if (!img.evaluated) {
                        mk.have = false;
                        continue;
                    }
                    mk.have = true;
                    mk.positions = img.positions;
                    mk.energy = img.energy;
                    mk.gradient = img.gradient;
                }
                band_s_hist.clear();
                band_y_hist.clear();
                band_rho_hist.clear();
                raw.clear();
                for (int i = 0; i < n_images; ++i) {
                    const Image& img = path.image(i);
                    if (!img.evaluated) continue;
                    raw.push_back({img.positions, img.energy, img.gradient, i});
                }
                rebuild_gp();
                double restored_max = 0.0;
                for (int i = 1; i < n_images - 1; ++i)
                    restored_max = std::max(restored_max, path.nebForceMagnitude(i));
                band_stall.best_force = restored_max;
                if (config.verbose)
                    neb_log() << "[band] stall outer=" << outer
                              << " action="
                              << (action == BandStallAction::Stop ? "stop" : "restore")
                              << " image=" << band_stall.image
                              << " E=" << band_stall.energy
                              << " F=" << restored_max
                              << " window=" << stall_window << "\n";
                if (action == BandStallAction::Stop) {
                    result.outer_iterations = outer + 1;
                    if (detail::evaluatedTrueForceBelowFinalTolerance(
                            path, band_stall.image, config.conv_tol, !ci_active)) {
                        result.converged = true;
                        result.convergence_status =
                            GPNEBConvergenceStatus::ForceTolerance;
                    }
                    break;
                }
            }
        }
    }
    restore();
    if (config.verbose) {
        neb_log() << "[gp_local] summary dofs=" << d
                  << " polish_steps=" << polish_steps_total
                  << " pair_skipped=" << pair_skipped
                  << " fit_seconds=" << local_fit_seconds
                  << " polish_seconds=" << local_polish_seconds
                  << " measure_seconds=" << measure_seconds
                  << " observe_seconds=" << observe_seconds
                  << " gp_seconds=" << gp_seconds
                  << " restore_seconds=" << restore_seconds
                  << " list_builds=" << (pair ? pair->listBuilds() : 0)
                  << " list_seconds=" << (pair ? pair->listSeconds() : 0.0)
                  << " far_factorisations=" << far_factorisations
                  << " pair_spacing=" << pair_spacing << "\n";
    }
    if (ci_active && config.climbing_image_converged_only) {
        const int climbing = detail::activeClimbingMarkerIndex(path);
        result.max_energy_image =
            climbing > 0 ? climbing : path.highestEnergyImageIndex();
    } else {
        result.max_energy_image = path.highestEnergyImageIndex();
    }
    result.barrier_energy =
        detail::forwardBarrierEnergy(path, result.max_energy_image);
    result.reverse_barrier_energy = path.image(result.max_energy_image).energy -
                                    path.image(n_images - 1).energy;
    result.path = std::move(path_ptr);
    return std::move(result);
}

}  // namespace

GPNEBResult gpNEBUngated(NEBOracle oracle, const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  const GPNEBConfig& config, ActiveLearningSession* session)
{
    const NebVerboseGuard verbose_guard(config.verbose);
    GPNEBResult result;

    // Initialize path
    std::unique_ptr<NEBPath> path_ptr;
    if (config.has_initial_path) {
        path_ptr = std::make_unique<NEBPath>(config.initial_path,
                                             config.spring_constant);
        path_ptr->setSpringBounds(config.spring_constant,
                                  config.spring_constant_min);
        // A warm-started band holds the spacing it was given (a local
        // refinement at the ridge) for the whole attempt; the rest lengths
        // are a fixed target, never refreshed under the relaxation.
        if (config.hold_refined_spacing &&
            static_cast<int>(config.initial_rest_lengths.size()) ==
                path_ptr->numImages() - 1) {
            path_ptr->setSpringRestLengths(config.initial_rest_lengths);
        }
    } else {
        path_ptr = std::make_unique<NEBPath>(initial, final_state, n_images,
                                             config.spring_constant);
        path_ptr->setSpringBounds(config.spring_constant,
                                  config.spring_constant_min);
    }
    NEBPath& path = *path_ptr;
    path.setConvergenceForceNorm(config.convergence_force_norm);
    path.setPeriodicCell(config.cell);
    if (!config.moving_atoms.empty()) path.setMovingAtoms(config.moving_atoms);
    path.setExternalFixedAtoms(config.frozen_positions.size() > 0);
    path.setMolecularRigidMotion(config.remove_molecular_rigid_motion &&
                                 config.n_atoms >= 2 &&
                                 config.frozen_positions.size() == 0);
    path.alignMolecularFrames();
    if (!config.has_initial_path) path.interpolateFromEndpoints();
    if (!config.has_initial_path && config.use_idpp && config.n_atoms > 0) {
        if (config.use_sidpp) {
            if (config.sidpp_geodesic) {
                path.initializeSIDPPGeodesic(
                    config.n_atoms, config.moving_atoms, config.sidpp_alpha);
            } else {
                path.initializeSIDPP(config.n_atoms, config.moving_atoms,
                                     config.sidpp_alpha);
            }
        } else {
            path.initializeIDPP(config.n_atoms, config.moving_atoms, false);
        }
    }
    path.setGeometricSpring(config.use_geometric_spring);
    // The surrogate bands relax with a predicted interior and are certified
    // on measured rows at the same geometry; one spring law serves both.
    path.setEnergyWeightedSprings(config.mode != NEBMode::GP_AIE &&
                                  config.mode != NEBMode::GP_OIE &&
                                  config.mode != NEBMode::OIE);
    path.alignMolecularFrames();
    (void)detail::publishOracleSessionPathCheckpoint(config, path);

    result.oracle_calls = 0;
    std::mt19937 rng(config.seed);
    bool ci_active = false;

    // Evaluate endpoints (always needed) - parallelized to avoid
    // replication. Wall-budget restarts restore the session's endpoint
    // rows instead of re-purchasing them.
    {
        const bool endpoints_restored =
            session &&
            detail::restoreObservedImageIfPresent(session->training_obs,
                                                  path.image(0)) &&
            detail::restoreObservedImageIfPresent(
                session->training_obs, path.image(path.numImages() - 1));
        if (!endpoints_restored) {
            // Sample the band endpoints. A warm start can carry a
            // geometry other than the initial/final arguments; writing
            // that sample onto the other geometry poisons the endpoint
            // rows. A matching warm start has the same positions.
            std::vector<Eigen::VectorXd> endpoints = {
                path.image(0).positions,
                path.image(path.numImages() - 1).positions};
            // The endpoints are the given minima the band hangs from; a
            // band has no accepted state without them, so a failure there
            // ends the run.
            std::vector<EvalResult> res;
            try {
                res = parallelEvaluate(endpoints, oracle, nullptr, {},
                                       config.oracle_session_restart_requested,
                                       &config.batch_oracle,
                                       config.oracle_batch_chunk);
            } catch (const OracleSessionRestartRequested&) {
                throw;
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    std::string("the oracle failed at a band endpoint (the "
                                "given reactant or product): ") +
                    error.what());
            }

            path.image(0).energy = res[0].energy;
            path.image(0).gradient = res[0].gradient;
            path.image(0).evaluated = true;

            path.image(path.numImages() - 1).energy = res[1].energy;
            path.image(path.numImages() - 1).gradient = res[1].gradient;
            path.image(path.numImages() - 1).evaluated = true;
            if (session) {
                session->appendObservation(0, path.image(0).positions,
                                           res[0].energy, res[0].gradient);
                session->appendObservation(
                    path.numImages() - 1,
                    path.image(path.numImages() - 1).positions, res[1].energy,
                    res[1].gradient);
            }

            // Oracle calls are distributed; we increment by the number of
            // points evaluated across all ranks.
            result.oracle_calls += 2;
            result.oracle_calls_endpoints += 2;
        }
    }

    const bool uses_one_image_eval =
        config.mode == NEBMode::OIE || config.mode == NEBMode::GP_OIE;

    // Initial-design: oracle every intermediate image once before the
    // outer loop. Standard / AIE modes always do this. GP-OIE does it
    // when config.seed_full_chain is true (ChemGP's gp_neb_oie default,
    // neb_oie.rs:648-664). Without it the GP starts knowing only the 2
    // endpoints and any chain-relaxation step is on a path-blind
    // surrogate; the chain settles into a wrong basin.
    const bool do_initial_design =
        config.mode == NEBMode::GP_LOCAL
            ? config.gp_local_initial_sweep
            : (!uses_one_image_eval ||
               (isGpOieMode(config.mode) && config.seed_full_chain));

    if (do_initial_design) {
        // Bayesian continuation across wall-budget restarts: rows the
        // session already holds at these exact positions are restored,
        // not re-purchased -- the deterministic band reset makes every
        // restart's initial design identical, and re-oracling it would
        // pay the full design again on each attempt.
        std::vector<Eigen::VectorXd> intermediates;
        std::vector<int> pending_idx;
        for (int i = 1; i < path.numImages() - 1; ++i) {
            if (session && detail::restoreObservedImageIfPresent(
                               session->training_obs, path.image(i))) {
                continue;
            }
            intermediates.push_back(path.image(i).positions);
            pending_idx.push_back(i);
        }
        if (!intermediates.empty()) {
            // A GP band can start without a failed image's row; a band
            // relaxed on the true forces cannot move an image it has no
            // force for, so there a failure ends the run.
            std::vector<char> measured;
            std::string failure;
            auto res = evaluateTrialPoints(
                intermediates, oracle, nullptr, {},
                config.oracle_session_restart_requested, &config.batch_oracle,
                config.oracle_batch_chunk, measured, failure);
            for (int k = 0; k < static_cast<int>(pending_idx.size()); ++k) {
                const int i = pending_idx[k];
                if (!measured[static_cast<std::size_t>(k)]) {
                    if (!isGpOieMode(config.mode))
                        throw std::runtime_error(
                            "the oracle failed at image " + std::to_string(i) +
                            " of the initial band: " + failure);
                    if (config.verbose)
                        neb_log() << "[oracle-refused] initial image=" << i
                                  << " what=" << failure << std::endl;
                    continue;
                }
                path.image(i).energy = res[k].energy;
                path.image(i).gradient = res[k].gradient;
                path.image(i).evaluated = true;
                if (session)
                    session->appendObservation(i, path.image(i).positions,
                                               res[k].energy, res[k].gradient);
            }
            result.oracle_calls += static_cast<int>(intermediates.size());
            result.oracle_calls_initial +=
                static_cast<int>(intermediates.size());
        }
    }

    // Sampled energies do not bound the maximum between images. Only an
    // externally supplied energy limit can constrain the accepted saddle.
    const double connecting_path_energy_ceiling =
        session ? session->path_energy_ceiling
                : std::numeric_limits<double>::infinity();
    // Retain the initial geometry as a restart target for an explicit limit.
    std::vector<Eigen::VectorXd> ceiling_witness_positions;
    if (std::isfinite(connecting_path_energy_ceiling)) {
        ceiling_witness_positions.reserve(path.numImages());
        for (int i = 0; i < path.numImages(); ++i) {
            ceiling_witness_positions.push_back(path.image(i).positions);
        }
    }
    // Fully measured fallback anchor: initially the seeded band and
    // replaced only by a lower-force band whose interior gradients all come
    // from the oracle. The restart selector prefers retained trust-bounded
    // path/climb snapshots and uses this anchor when none exists; an
    // unconverged result also restores it so a surrogate-only excursion is
    // never returned as the physical band.
    std::vector<Eigen::VectorXd> anchor_positions = ceiling_witness_positions;
    if (anchor_positions.empty()) {
        anchor_positions.reserve(path.numImages());
        for (int i = 0; i < path.numImages(); ++i) {
            anchor_positions.push_back(path.image(i).positions);
        }
    }
    // Descending true-force residuals refine the usual max-force merit:
    // equal maxima compare the next-largest residual. The anchor moves only
    // to a lexicographically better, fully measured band.
    std::vector<double> anchor_true_force_profile =
        detail::measuredBandForceProfile(path);
    double anchor_true_max_force = anchor_true_force_profile.empty()
                                       ? std::numeric_limits<double>::infinity()
                                       : anchor_true_force_profile.front();

    // Compute initial NEB forces
    path.computeNEBForces();
    OracleForceProgressTracker oracle_force_progress(path.numImages());
    for (int i = 0; i < path.numImages(); ++i) {
        const Image& image = path.image(i);
        if (image.evaluated && image.gradient.size() > 0 &&
            image.gradient.allFinite()) {
            (void)oracle_force_progress.observe(i, image.gradient.norm());
        }
    }

    // ------------------------------------------------------------------
    // GP-OIE branch: GP inner relaxation with one oracle acquisition.
    //
    // Outer iter:
    //   1. Build a GP with no across-iteration cache state; apply
    //      layered-chain knobs;
    //      train on accumulated obs.
    //   2. Inner GP-relaxation loop: predict (E, G) at each
    //      intermediate image's current position from the GP, recompute
    //      NEB forces, take a clipped global L-BFGS step. Break on
    //      a condition certificate or an explicit positive inner budget.
    //   3. Pick the worst image (max variance with non-MAP modes, max
    //      GP force otherwise), oracle-eval it, append to the training
    //      set, then check the oracle-force convergence condition.
    //
    // Callers without gp_setup use the acquisition branch below.
    // ------------------------------------------------------------------
    if (config.mode == NEBMode::GP_LOCAL && !config.gp_local_sweep) {
        result = runGpLocalOie(oracle, config, path_ptr, path, result, ci_active);
        if (result.converged) return result;
        // The surrogate stopped above the force tolerance. Its springs
        // followed only the atoms that move between the endpoints, so a
        // substrate atom the pair model says is loaded by that motion was
        // left free. Search the same chord once more with those atoms
        // sprung. A search that already carried them, and still stopped,
        // finishes on the plain band.
        if (!config.gp_local_carry_springs) {
            GPNEBConfig carried = config;
            carried.gp_local_carry_springs = true;
            carried.has_initial_path = false;
            GPNEBResult second = gpNEBUngated(oracle, initial, final_state,
                                              n_images, carried, session);
            second.oracle_calls_endpoints += result.oracle_calls_endpoints;
            second.oracle_calls_initial += result.oracle_calls_initial;
            second.oracle_calls_outer += result.oracle_calls_outer;
            second.oracle_calls_validation += result.oracle_calls_validation;
            second.oracle_calls = second.oracle_calls_endpoints +
                                  second.oracle_calls_initial +
                                  second.oracle_calls_outer +
                                  second.oracle_calls_validation;
            return second;
        }
        // The plain band on the same chord springs every atom. Finish
        // there and keep the surrogate's calls.
        GPNEBConfig plain = config;
        plain.mode = NEBMode::Standard;
        plain.has_initial_path = false;
        GPNEBResult finished =
            gpNEBUngated(oracle, initial, final_state, n_images, plain, session);
        finished.oracle_calls_endpoints += result.oracle_calls_endpoints;
        finished.oracle_calls_initial += result.oracle_calls_initial;
        finished.oracle_calls_outer += result.oracle_calls_outer;
        finished.oracle_calls_validation += result.oracle_calls_validation;
        finished.oracle_calls = finished.oracle_calls_endpoints +
                                finished.oracle_calls_initial +
                                finished.oracle_calls_outer +
                                finished.oracle_calls_validation;
        return finished;
    }
    if (isGpOieMode(config.mode) && config.gp_setup) {
        return runGpOieNeb(oracle, config, session, path_ptr, path, result,
                           oracle_force_progress, anchor_positions,
                           anchor_true_force_profile, anchor_true_max_force,
                           ceiling_witness_positions, ci_active,
                           connecting_path_energy_ceiling);
    }
    // ------------------------------------------------------------------
    // Standard / AIE / OIE branches.
    // Allocate a band-L-BFGS chain optimizer once for these branches.
    // refresh() does NOT touch the GP -- the chain image gradients
    // come from the oracle (in AIE/Standard via re-evaluate after each
    // step; in OIE via the worst-image oracle). NEB forces are
    // recomputed from the stored gradients each refresh.
    detail::GlobalLBFGSOptions ndl_band_options;
    ndl_band_options.memory = config.lbfgs_memory;
    ndl_band_options.inverse_curvature = config.lbfgs_inverse_curvature;
    ndl_band_options.finite_difference = config.lbfgs_finite_difference;
    ndl_band_options.auto_scale = config.lbfgs_auto_scale;
    ndl_band_options.angle_reset = config.lbfgs_angle_reset;
    ndl_band_options.distance_reset = config.lbfgs_distance_reset;
    ndl_band_options.sketch_history = config.lbfgs_sketch_history;
    ndl_band_options.sketch_seed = config.lbfgs_sketch_seed;
    ndl_band_options.sketch_h0_rank = config.lbfgs_sketch_h0_rank;
    // GP_LOCAL never buys an oracle sweep inside a band step, so the
    // finite-difference curvature probe, which would read stale gradients
    // at the probed geometry, stays off and H0 comes from the scalar seed.
    if (config.mode == NEBMode::GP_LOCAL)
        ndl_band_options.finite_difference = 0.0;
    detail::GlobalLBFGSOptimizer ndl_band_optimizer(ndl_band_options);
    // Consecutive refused band evaluations; past the bound the run stops.
    OracleFailureBudget oracle_failures;
    auto ndl_refresh = [&]() {
        // Standard / AIE relax the band on the TRUE potential. The L-BFGS
        // chain optimizer probes the objective at perturbed band geometries
        // (finite-difference curvature + trial steps); without a GP to supply
        // forces there, the image gradients must be re-evaluated on the oracle
        // at the current positions, else computeNEBForces() runs on stale
        // gradients, the curvature model degenerates, and the band freezes
        // (max NEB force constant across outer iters). The post-step re-eval
        // (the mode switch below) still runs; the extra evals here are what
        // make the chain L-BFGS see a consistent true-force surface.
        if (config.mode == NEBMode::Standard || config.mode == NEBMode::AIE) {
            std::vector<Eigen::VectorXd> pts;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                pts.push_back(path.image(i).positions);
            }
            if (!pts.empty()) {
                // A refused image keeps its last measured state, and the
                // refresh reports failure so the optimizer rejects the
                // probe that led there.
                std::vector<char> measured;
                std::string failure;
                auto res = evaluateTrialPoints(
                    pts, oracle, nullptr, {},
                    config.oracle_session_restart_requested,
                    &config.batch_oracle, config.oracle_batch_chunk, measured,
                    failure);
                bool all_measured = true;
                for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
                    if (!measured[static_cast<std::size_t>(i)]) {
                        all_measured = false;
                        continue;
                    }
                    path.image(i + 1).energy = res[i].energy;
                    path.image(i + 1).gradient = res[i].gradient;
                }
                result.oracle_calls += static_cast<int>(pts.size());
                result.oracle_calls_outer += static_cast<int>(pts.size());
                if (!all_measured) {
                    oracle_failures.failed("band", failure);
                    if (config.verbose)
                        neb_log()
                            << "[oracle-refused] band refresh what=" << failure
                            << std::endl;
                    path.computeNEBForces();
                    return false;
                }
                oracle_failures.measured();
            }
        }
        path.computeNEBForces();
        return true;
    };
    detail::NEBBandObjective ndl_band_objective(path, ndl_refresh);
    // Halved after a band step whose geometry the oracle refused.
    double ndl_band_max_step = config.lbfgs_max_move;
    // Running maximum of the initial NEB force across the band. eOn's
    // relative CI activation rule fires once the current max NEB
    // force drops below ci_activation_factor * initial_max_force,
    // capped from below by ci_activation_tol.
    double initial_max_force = 0.0;
    // ------------------------------------------------------------------

    // Main outer loop
    // Outer budget, optionally per image. The acquisition oracles about
    // one image per outer iteration, so a band of n images needs n outers
    // to be covered once; read absolutely, the same number gives a longer
    // band less chance per image, and a setting tuned at one image count
    // is silently wrong at another.
    const int outer_budget =
        (config.outer_budget_per_image && path.numImages() > 0)
            ? static_cast<int>(std::min<long>(
                  static_cast<long>(config.max_outer_iter) * path.numImages(),
                  std::numeric_limits<int>::max()))
            : config.max_outer_iter;
    // This loop is the model-free driver for OIE and for GP-OIE with
    // no gp_setup. Unevaluated interiors still hold energy 0.
    const bool model_free_one_image =
        config.mode == NEBMode::OIE || config.mode == NEBMode::GP_OIE;
    // ------------------------------------------------------------------
    // GP_LOCAL: the atoms that carry the endpoint motion form a Cartesian
    // subspace; a gradient GP over that subspace polishes every interior
    // image after each true-force band step, with the other coordinates
    // held at the stepped geometry. The oracle then measures the polished
    // band once, so each outer costs one sweep, and the band L-BFGS keeps
    // every measured secant pair, including the polish displacement.
    // ------------------------------------------------------------------
    const bool local_polish = config.mode == NEBMode::GP_LOCAL;
    std::vector<Eigen::Index> local_dofs;
    std::unique_ptr<LocalCartesianGP> local_gp;
    double local_trust = config.gp_local_trust;
    std::vector<double> local_predicted_energy;
    double local_fit_seconds = 0.0;
    double local_polish_seconds = 0.0;
    int local_polish_steps = 0;
    const Eigen::Index band_dof =
        path.numImages() > 0 ? path.image(0).positions.size() : Eigen::Index(0);
    if (local_polish && band_dof > 0) {
        local_dofs = detail::selectLocalPolishDofs(
            path.image(0).positions, path.image(path.numImages() - 1).positions,
            config.gp_local_fraction, config.gp_local_radius);
        if (!local_dofs.empty()) {
            local_gp = std::make_unique<LocalCartesianGP>(band_dof, local_dofs);
            local_gp->setWindow(config.gp_local_window);
            local_gp->setNoise(config.gp_local_noise, config.gp_local_noise);
            local_gp->setLengthScaleBounds(0.05, 50.0);
            local_gp->setHyperparameters(1.0, 1.0);
        }
        if (config.verbose) {
            neb_log() << "[gp_local] subspace dofs=" << local_dofs.size()
                      << " of " << band_dof
                      << " fraction=" << config.gp_local_fraction
                      << " radius=" << config.gp_local_radius
                      << " window=" << config.gp_local_window
                      << " trust=" << local_trust << "\n";
        }
    }
    auto local_gather = [&](const Eigen::VectorXd& v) {
        Eigen::VectorXd out(static_cast<Eigen::Index>(local_dofs.size()));
        for (std::size_t k = 0; k < local_dofs.size(); ++k)
            out(static_cast<Eigen::Index>(k)) = v(local_dofs[k]);
        return out;
    };
    // Every measured image feeds the local model; a repeated geometry
    // replaces its earlier row.
    auto local_observe = [&](const Image& image) {
        if (!local_gp || !image.evaluated) return;
        if (image.gradient.size() != band_dof || !std::isfinite(image.energy))
            return;
        local_gp->add(image.positions, image.energy,
                      local_gather(image.gradient));
    };
    if (local_gp) {
        for (int i = 0; i < path.numImages(); ++i)
            local_observe(path.image(i));
    }
    // Relax the local subspace of every interior image on the GP mean
    // under the band projection, the other coordinates fixed. Returns the
    // number of inner iterations taken.
    auto local_polish_band = [&](int outer) -> int {
        if (!local_gp) return 0;
        const auto t_fit = std::chrono::steady_clock::now();
        if (local_gp->size() >= 2 && !local_gp->ready() &&
            result.hyperparameter_refits == 0) {
            local_gp->setHyperparametersFromData(3.0);
            (void)local_gp->fit(config.gp_local_refit_iters);
            ++result.hyperparameter_refits;
        } else if (config.gp_local_refit_every > 0 &&
                   outer % config.gp_local_refit_every == 0) {
            (void)local_gp->fit(config.gp_local_refit_iters);
            ++result.hyperparameter_refits;
        } else {
            local_gp->condition();
            ++result.fixed_theta_refreshes;
        }
        const auto t_polish = std::chrono::steady_clock::now();
        local_fit_seconds +=
            std::chrono::duration<double>(t_polish - t_fit).count();
        if (!local_gp->ready()) return 0;
        const int n_int = path.numImages() - 2;
        const Eigen::Index d = static_cast<Eigen::Index>(local_dofs.size());
        const Eigen::Index per = (band_dof % 3 == 0) ? 3 : 1;
        if (n_int <= 0 || d <= 0) return 0;
        std::vector<Eigen::VectorXd> start(static_cast<std::size_t>(n_int));
        std::vector<Image> before(static_cast<std::size_t>(n_int));
        for (int i = 0; i < n_int; ++i) {
            before[static_cast<std::size_t>(i)] = path.image(i + 1);
            start[static_cast<std::size_t>(i)] =
                local_gather(path.image(i + 1).positions);
        }
        auto refresh = [&]() {
            for (int i = 1; i < path.numImages() - 1; ++i) {
                Image& image = path.image(i);
                double energy = 0.0;
                Eigen::VectorXd grad;
                local_gp->predict(image.positions, energy, grad);
                gpr::numerics::perturbPosterior(energy, grad);
                image.energy = energy;
                image.gradient.setZero(band_dof);
                for (std::size_t k = 0; k < local_dofs.size(); ++k)
                    image.gradient(local_dofs[k]) =
                        grad(static_cast<Eigen::Index>(k));
                image.evaluated = false;
            }
            path.computeNEBForces();
        };
        auto band_force = [&]() {
            Eigen::VectorXd f(static_cast<Eigen::Index>(n_int) * d);
            for (int i = 0; i < n_int; ++i)
                f.segment(static_cast<Eigen::Index>(i) * d, d) =
                    local_gather(path.nebForce(i + 1));
            return f;
        };
        auto band_positions = [&]() {
            Eigen::VectorXd z(static_cast<Eigen::Index>(n_int) * d);
            for (int i = 0; i < n_int; ++i)
                z.segment(static_cast<Eigen::Index>(i) * d, d) =
                    local_gather(path.image(i + 1).positions);
            return z;
        };
        const double inner_tol =
            config.gp_local_inner_tol_factor * config.conv_tol;
        const double max_move =
            config.lbfgs_max_move > 0.0 ? config.lbfgs_max_move : 0.2;
        std::deque<Eigen::VectorXd> s_hist, y_hist;
        std::deque<double> rho_hist;
        Eigen::VectorXd z_prev, f_prev;
        double H0 = 0.05;
        int steps = 0;
        for (; steps < config.gp_local_inner_max; ++steps) {
            refresh();
            const Eigen::VectorXd f = band_force();
            double worst = 0.0;
            for (int i = 0; i < n_int; ++i)
                worst = std::max(
                    worst,
                    f.segment(static_cast<Eigen::Index>(i) * d, d).norm());
            if (!(worst > inner_tol) || !f.allFinite()) break;
            const Eigen::VectorXd z = band_positions();
            if (steps > 0) {
                const Eigen::VectorXd sv = z - z_prev;
                const Eigen::VectorXd yv = f_prev - f;
                const double sy = sv.dot(yv);
                if (sy > 1e-14 && std::isfinite(sy)) {
                    s_hist.push_back(sv);
                    y_hist.push_back(yv);
                    rho_hist.push_back(1.0 / sy);
                    while (static_cast<int>(s_hist.size()) > 20) {
                        s_hist.pop_front();
                        y_hist.pop_front();
                        rho_hist.pop_front();
                    }
                    H0 = gpr::optim::barzilaiBorweinInverseScale(sv, yv, H0);
                } else {
                    s_hist.clear();
                    y_hist.clear();
                    rho_hist.clear();
                }
            }
            Eigen::VectorXd step =
                -gpr::optim::twoLoopRecursion(s_hist, y_hist, rho_hist, f, H0);
            if (step.dot(f) <= 0.0) {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                step = H0 * f;
            }
            // Per-atom move bound, then the per-image trust sphere about
            // the stepped geometry.
            double largest = 0.0;
            for (Eigen::Index g = 0; g + per <= step.size(); g += per)
                largest = std::max(largest, step.segment(g, per).norm());
            if (largest > max_move) step *= max_move / largest;
            for (int i = 0; i < n_int; ++i) {
                const Eigen::Index off = static_cast<Eigen::Index>(i) * d;
                Eigen::VectorXd target =
                    z.segment(off, d) + step.segment(off, d);
                Eigen::VectorXd disp =
                    target - start[static_cast<std::size_t>(i)];
                const double dn = disp.norm();
                if (dn > local_trust && dn > 0.0) {
                    target = start[static_cast<std::size_t>(i)] +
                             disp * (local_trust / dn);
                }
                Image& image = path.image(i + 1);
                for (std::size_t k = 0; k < local_dofs.size(); ++k)
                    image.positions(local_dofs[k]) =
                        target(static_cast<Eigen::Index>(k));
                path.pinFixedAtoms(image.positions);
            }
            z_prev = z;
            f_prev = f;
        }
        refresh();
        local_predicted_energy.assign(static_cast<std::size_t>(n_int), 0.0);
        for (int i = 0; i < n_int; ++i)
            local_predicted_energy[static_cast<std::size_t>(i)] =
                path.image(i + 1).energy;
        local_polish_steps += steps;
        local_polish_seconds += std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - t_polish)
                                    .count();
        if (config.verbose) {
            double moved = 0.0;
            for (int i = 0; i < n_int; ++i)
                moved =
                    std::max(moved, (local_gather(path.image(i + 1).positions) -
                                     start[static_cast<std::size_t>(i)])
                                        .norm());
            neb_log() << "[gp_local] outer=" << outer
                      << " polish_steps=" << steps << " moved=" << moved
                      << " trust=" << local_trust
                      << " n_obs=" << local_gp->size()
                      << " ell=" << local_gp->lengthScale()
                      << " sf=" << std::sqrt(local_gp->signalVariance())
                      << "\n";
        }
        return steps;
    };
    BandForceStall band_stall;
    const int stall_window =
        bandStallWindow(path.numImages(), static_cast<int>(local_dofs.size()));
    for (int outer = 0; outer < outer_budget; ++outer) {
        if (local_gp) {
            for (int i = 1; i < path.numImages() - 1; ++i)
                local_observe(path.image(i));
        }
        if (session) {
            session->ci_active_at_outer_start = ci_active;
            if (ci_active)
                ++session->ci_stable_outer_count;
            else
                session->ci_stable_outer_count = 0;
        }
        // Check convergence
        double max_force = 0.0;
        for (int i = 1; i < path.numImages() - 1; ++i) {
            double f = path.nebForceMagnitude(i);
            max_force = std::max(max_force, f);
        }
        // CI-converged-only semantics. eOn (neb_loose default) checks
        // only the climbing image's NEB-force norm once CI is active;
        // the off-saddle band can remain slack since the saddle is the
        // physically meaningful target. Mirrors
        // NudgedElasticBand::convergenceForce() in eOn:399-422. Without
        // this gate the Standard/AIE branch needs ~2x more outer iters
        // (gpr AIE 03_h2co: 626 calls vs eOn 298 at conv_tol=0.5).
        double convergence_force = max_force;
        const bool climb_only =
            config.climbing_image_converged_only && ci_active;
        // The installed marker, not the current energy maximum. The
        // maximum can move onto a quieter neighbour while the bead that
        // is climbing is still above --converged-force.
        const int climbing_image =
            climb_only ? detail::activeClimbingMarkerIndex(path) : -1;
        const int measured_candidate =
            climb_only ? climbing_image
                       : (ci_active ? path.highestEnergyImageIndex()
                                    : detail::bestEvaluatedSaddleCandidate(
                                          path));
        if (detail::evaluatedTrueForceBelowFinalTolerance(
                path, measured_candidate, config.conv_tol, !ci_active)) {
            // The climbing bead's true force is already the final
            // tolerance. Do not spend another outer on the rest of the band.
            result.converged = true;
            result.convergence_status = GPNEBConvergenceStatus::ForceTolerance;
            convergence_force = path.saddleForce(measured_candidate);
        }
        if (climb_only) {
            if (climbing_image > 0 && climbing_image < path.numImages() - 1) {
                convergence_force = path.saddleForce(climbing_image);
            } else {
                convergence_force = std::numeric_limits<double>::infinity();
            }
        }
        result.max_force_history.push_back(convergence_force);

        if (detail::outerConvergenceCertifiedByTolerance(
                config, path, ci_active, convergence_force)) {
            result.converged = true;
            result.convergence_status =
                detail::convergenceStatusForCurrentTolerance(config);
            // Fall through to the composition-trace write below, then break.
        }

        // Climbing image activation. eOn (neb_loose) uses
        //   activate when max_force <= max(ci_after,
        //                                  ci_after_rel * initial_max_force)
        // with ci_after = 0.5 eV/A and ci_after_rel = 0.8. The relative
        // trigger fires much earlier than the absolute one for runs
        // starting with max_force >> 1 eV/A; the absolute floor caps
        // it so converged_force=0.5 runs still activate CI before
        // reaching the band-wide convergence threshold (otherwise
        // ci_converged_only never kicks in and the convergence
        // criterion is max-over-band, which costs ~2x more outer
        // iterations than eOn).
        if (result.converged) {
            // Count the accepting outer (parity with the GP-OIE branch, which
            // sets outer_iterations before its convergence gate).
            result.outer_iterations = outer + 1;
            // Still emit one composition snapshot for the accepting outer
            // before leaving the loop (no further band step / re-eval).
            if (config.record_composition_trace) {
                OuterIterCompositionTraceRecord rec;
                rec.outer_idx = outer;
                rec.oracle_target_image = -1;
                rec.max_oracle_force = max_force;
                rec.n_uneval = 0;
                rec.ci_active = ci_active;
                rec.ci_index =
                    ci_active ? (climbing_image > 0
                                     ? climbing_image
                                     : path.highestEnergyImageIndex())
                              : -1;
                {
                    const int hi = path.highestEnergyImageIndex();
                    rec.barrier_estimate =
                        detail::forwardBarrierEnergy(path, hi);
                }
                rec.certificates.force_tolerance = true;
                rec.certificates.mep_force_ok =
                    (max_force < detail::effectiveModelNoiseTolerance(config));
                rec.certificates.ci_force_ok =
                    (!ci_active ||
                     convergence_force <
                         detail::effectiveModelNoiseTolerance(config));
                rec.certificates.n_uneval_zero = true;
                rec.certificates.certified_full_band_branch = true;
                result.composition_trace.push_back(std::move(rec));
            }
            break;
        }
        if (initial_max_force <= 0.0 && std::isfinite(max_force)) {
            initial_max_force = max_force;
        }
        const double ci_relative_trigger =
            (initial_max_force > 0.0 && config.ci_activation_factor > 0.0)
                ? config.ci_activation_factor * initial_max_force
                : 0.0;
        const double ci_activation_threshold =
            std::max(config.ci_activation_tol, ci_relative_trigger);
        if (config.climbing_image && !ci_active &&
            max_force < ci_activation_threshold) {
            ci_active = true;
        }
        if (config.climbing_image && ci_active) {
            if (model_free_one_image && detail::hasUnevaluatedInterior(path)) {
                detail::assignClimbingImageFromEvaluatedEnergies(path);
            } else {
                path.enableClimbingImage();
            }
        }

        // Band L-BFGS step. Same chain optimizer the GP-OIE branch uses
        // (gpr::neb::detail::GlobalLBFGSOptimizer with Nocedal two-loop
        // recursion and per-atom maxMove clip), matching eOn/ChemGP
        // NEB chain optimization. Per-image steepest descent
        // (step = inner_step_size * nebForce, clipped to 0.1 A) can
        // park the barrier near the saddle while leaving max force
        // above conv_tol; L-BFGS is the force-reducing step.
        path.computeNEBForces();
        // The measured band before the step, restored when the oracle
        // refuses a geometry the step moved an image to.
        std::vector<Image> band_before_step;
        band_before_step.reserve(static_cast<std::size_t>(path.numImages()));
        for (int i = 0; i < path.numImages(); ++i)
            band_before_step.push_back(path.image(i));
        const int prev_hist = ndl_band_optimizer.historySize();
        (void)ndl_band_optimizer.step(ndl_band_objective, ndl_band_max_step);
        const int post_hist = ndl_band_optimizer.historySize();
        const bool hist_reset = post_hist <= prev_hist && prev_hist > 0;
        // Per-outer AIE trace (one line per outer iter). Mirrors the
        // [gp_oie] line emitted by the GP-OIE branch so smokes can
        // diff iteration-by-iteration against eOn / OIE for the same
        // cell. Includes the chain L-BFGS history size and a
        // history-reset flag so angle_reset cascades
        // are visible without recompiling for verbose mode.
        if (config.verbose) {
            const int hi_now = path.highestEnergyImageIndex();
            const double bar_now = detail::forwardBarrierEnergy(path, hi_now);
            neb_log() << "[aie] outer=" << outer << " max_F=" << max_force
                      << " conv_F=" << convergence_force
                      << " ci=" << (ci_active ? 1 : 0) << " hi=" << hi_now
                      << " bar=" << bar_now << " hist=" << post_hist
                      << (hist_reset ? " (LBFGS_RESET)" : "")
                      << " noracle=" << result.oracle_calls << "\n";
        }

        // Re-evaluate based on mode
        switch (config.mode) {
            case NEBMode::Standard:
            case NEBMode::AIE:
            case NEBMode::GP_LOCAL: {
                if (local_polish) (void)local_polish_band(outer);
                std::vector<Eigen::VectorXd> pts;
                for (int i = 1; i < path.numImages() - 1; ++i) {
                    pts.push_back(path.image(i).positions);
                }
                std::vector<char> measured;
                std::string failure;
                auto res = evaluateTrialPoints(
                    pts, oracle, nullptr, {},
                    config.oracle_session_restart_requested,
                    &config.batch_oracle, config.oracle_batch_chunk, measured,
                    failure);
                result.oracle_calls += static_cast<int>(pts.size());
                result.oracle_calls_outer += static_cast<int>(pts.size());
                if (std::find(measured.begin(), measured.end(), 0) !=
                    measured.end()) {
                    // A rejected band step: the measured band comes back,
                    // the step bound halves, and the curvature pairs that
                    // aimed at the refused geometry are dropped.
                    oracle_failures.failed("band", failure);
                    for (int i = 0; i < path.numImages(); ++i)
                        path.image(i) =
                            band_before_step[static_cast<std::size_t>(i)];
                    path.computeNEBForces();
                    ndl_band_max_step *= 0.5;
                    ndl_band_optimizer.reset();
                    if (config.verbose)
                        neb_log() << "[oracle-refused] band step rejected, "
                                     "max move "
                                  << ndl_band_max_step << " what=" << failure
                                  << std::endl;
                    break;
                }
                oracle_failures.measured();
                for (int i = 0; i < static_cast<int>(pts.size()); ++i) {
                    path.image(i + 1).energy = res[i].energy;
                    path.image(i + 1).gradient = res[i].gradient;
                    path.image(i + 1).evaluated = true;
                }
                if (local_polish && local_gp &&
                    local_predicted_energy.size() == pts.size()) {
                    // The measured energies grade the polish: a surprise
                    // halves the trust sphere, agreement widens it.
                    double surprise = 0.0;
                    for (std::size_t i = 0; i < pts.size(); ++i)
                        surprise = std::max(
                            surprise, std::abs(res[i].energy -
                                               local_predicted_energy[i]));
                    if (surprise > 0.1) {
                        local_trust = std::max(0.5 * local_trust, 0.02);
                    } else if (surprise < 0.01) {
                        local_trust =
                            std::min(1.5 * local_trust,
                                     std::max(1.0, config.gp_local_trust));
                    }
                    if (config.verbose)
                        neb_log() << "[gp_local] outer=" << outer
                                  << " surprise=" << surprise
                                  << " trust=" << local_trust << "\n";
                }
                // OCINEB MMF on the climbing image, true-potential dimer.
                // Standard/AIE relax the band but otherwise never run the
                // minimum-mode-following step, so they were plain CI-NEB and
                // climbed a higher saddle than the eOn OCINEB reference. Drive
                // the SAME outer_iter_hook the GP-OIE branch uses (the OCINEB
                // controller): it gates triggering via stability + adaptive
                // threshold and writes the dimer-refined saddle back to the CI.
                if (config.outer_iter_hook && session && ci_active) {
                    const int hook_ci_idx =
                        detail::activeClimbingMarkerIndex(path);
                    if (hook_ci_idx > 0 && hook_ci_idx < path.numImages() - 1) {
                        path.computeNEBForces();
                        bool hook_converged = false;
                        config.outer_iter_hook(path, hook_ci_idx, outer,
                                               *session, hook_converged,
                                               /*trap_detected=*/false);
                        if (hook_converged) {
                            result.converged = true;
                            result.convergence_status =
                                detail::convergenceStatusForCurrentTolerance(
                                    config);
                        }
                    }
                }
                break;
            }

            case NEBMode::GP_AIE:
            case NEBMode::GP_OIE:
            case NEBMode::OIE: {
                // Select image(s) to evaluate via acquisition strategy.
                int n_int = path.numIntermediate();
                std::vector<Eigen::VectorXd> forces(n_int);
                std::vector<ObservationVariance> variances(n_int);
                const bool have_variance_estimator =
                    static_cast<bool>(config.observation_variance_estimator);
                std::vector<Eigen::VectorXd> tangents(n_int);
                std::vector<bool> evaluated(n_int, false);

                for (int i = 0; i < n_int; ++i) {
                    forces[i] = path.nebForce(i + 1);
                    // Tangent at image i+1
                    Eigen::VectorXd tau =
                        path.image(i + 2).positions - path.image(i).positions;
                    double tn = tau.norm();
                    if (tn > 1e-10) tau /= tn;
                    tangents[i] = tau;

                    if (have_variance_estimator) {
                        variances[i] = config.observation_variance_estimator(
                            path.image(i + 1).positions);
                    } else {
                        variances[i].gradient = Eigen::VectorXd::Zero(
                            path.image(i + 1).positions.size());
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
                            auto triplet =
                                expandToTriplet(sel + 1, path.numImages());
                            for (int idx: triplet) {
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
                std::vector<Eigen::VectorXd> pts_to_eval;
                for (int idx: to_eval) {
                    pts_to_eval.push_back(path.image(idx).positions);
                }
                std::vector<char> measured;
                std::string failure;
                auto res = evaluateTrialPoints(
                    pts_to_eval, oracle, nullptr, {},
                    config.oracle_session_restart_requested,
                    &config.batch_oracle, config.oracle_batch_chunk, measured,
                    failure);
                if (std::find(measured.begin(), measured.end(), 0) !=
                    measured.end()) {
                    // As for the full-band modes: the step that moved the
                    // image onto the refused geometry is rejected.
                    result.oracle_calls += static_cast<int>(to_eval.size());
                    result.oracle_calls_outer +=
                        static_cast<int>(to_eval.size());
                    oracle_failures.failed("band", failure);
                    for (int i = 0; i < path.numImages(); ++i)
                        path.image(i) =
                            band_before_step[static_cast<std::size_t>(i)];
                    path.computeNEBForces();
                    ndl_band_max_step *= 0.5;
                    ndl_band_optimizer.reset();
                    if (config.verbose)
                        neb_log() << "[oracle-refused] band step rejected, "
                                     "max move "
                                  << ndl_band_max_step << " what=" << failure
                                  << std::endl;
                    break;
                }
                oracle_failures.measured();
                for (int i = 0; i < static_cast<int>(to_eval.size()); ++i) {
                    int idx = to_eval[i];
                    path.image(idx).energy = res[i].energy;
                    path.image(idx).gradient = res[i].gradient;
                    path.image(idx).evaluated = true;
                }
                if (model_free_one_image && config.climbing_image &&
                    ci_active && detail::hasUnevaluatedInterior(path)) {
                    detail::assignClimbingImageFromEvaluatedEnergies(path);
                }
                result.oracle_calls += static_cast<int>(to_eval.size());
                result.oracle_calls_outer += static_cast<int>(to_eval.size());
                break;
            }
        }

        // Recompute NEB forces with updated energies/gradients
        path.computeNEBForces();
        result.outer_iterations = outer + 1;
        if (config.band_stall) {
            noteLowestCertifiedClimb(band_stall, path,
                                    path.highestEnergyImageIndex());
            double measured_max = 0.0;
            for (int i = 1; i < path.numImages() - 1; ++i)
                measured_max =
                    std::max(measured_max, path.nebForceMagnitude(i));
            const BandStallAction action = observeMaxBandForce(
                band_stall, measured_max, config.conv_tol, stall_window);
            if (action != BandStallAction::Continue) {
                restoreCertifiedClimb(path, band_stall);
                ndl_band_optimizer.reset();
                double restored_max = 0.0;
                for (int i = 1; i < path.numImages() - 1; ++i)
                    restored_max =
                        std::max(restored_max, path.nebForceMagnitude(i));
                band_stall.best_force = restored_max;
                if (config.verbose)
                    neb_log() << "[band] stall outer=" << outer
                              << " action="
                              << (action == BandStallAction::Stop ? "stop"
                                                                 : "restore")
                              << " image=" << band_stall.image
                              << " E=" << band_stall.energy
                              << " F=" << restored_max
                              << " window=" << stall_window << "\n";
                if (action == BandStallAction::Stop) {
                    if (detail::evaluatedTrueForceBelowFinalTolerance(
                            path, band_stall.image, config.conv_tol,
                            !ci_active)) {
                        result.converged = true;
                        result.convergence_status =
                            GPNEBConvergenceStatus::ForceTolerance;
                    }
                    break;
                }
            }
        }

        // Composition-level snapshot for Standard / AIE / model-free OIE.
        // Captures post-step decision state for this outer. (The accepting
        // outer is recorded on the early-exit path above.)
        if (config.record_composition_trace) {
            double post_max_force = 0.0;
            for (int i = 1; i < path.numImages() - 1; ++i) {
                const double f = path.nebForceMagnitude(i);
                post_max_force = std::max(post_max_force, f);
            }
            OuterIterCompositionTraceRecord rec;
            rec.outer_idx = outer;
            // Standard/AIE re-eval the full band; OIE uses acquisition. This
            // composition branch does not retain the primary target, so -1
            // means "band-wide / acquisition-driven".
            rec.oracle_target_image = -1;
            rec.max_oracle_force = post_max_force;
            rec.n_uneval = 0;
            rec.ci_active = ci_active;
            const int trace_ci =
                ci_active ? detail::activeClimbingMarkerIndex(path) : -1;
            rec.ci_index = trace_ci;
            {
                const int hi = path.highestEnergyImageIndex();
                rec.barrier_estimate = detail::forwardBarrierEnergy(path, hi);
            }
            const double model_tol =
                detail::effectiveModelNoiseTolerance(config);
            rec.certificates.n_uneval_zero = true;
            rec.certificates.mep_force_ok = (post_max_force < model_tol);
            rec.certificates.ci_force_ok =
                (!ci_active ||
                 (trace_ci > 0 && path.saddleForce(trace_ci) < model_tol));
            const double trace_stop_force =
                (config.climbing_image_converged_only && ci_active)
                    ? (trace_ci > 0 ? path.saddleForce(trace_ci)
                                    : std::numeric_limits<double>::infinity())
                    : post_max_force;
            rec.certificates.force_tolerance =
                detail::outerConvergenceCertifiedByTolerance(
                    config, path, ci_active, trace_stop_force);
            result.composition_trace.push_back(std::move(rec));
        }
    }

    if (local_polish && config.verbose) {
        neb_log() << "[gp_local] summary dofs=" << local_dofs.size()
                  << " polish_steps=" << local_polish_steps
                  << " fit_seconds=" << local_fit_seconds
                  << " polish_seconds=" << local_polish_seconds << "\n";
    }
    // Find barrier (forward convention: E_saddle - E_reactant, matching
    // the eOn results.dat extremum convention consumed downstream).
    // Energy 0 on an image the oracle has not touched is not a saddle.
    if (model_free_one_image && detail::hasUnevaluatedInterior(path)) {
        const int evaluated_hi =
            detail::highestEvaluatedInteriorImageIndex(path);
        result.max_energy_image =
            evaluated_hi > 0 ? evaluated_hi : path.highestEnergyImageIndex();
    } else if (config.climbing_image_converged_only && ci_active) {
        const int climbing = detail::activeClimbingMarkerIndex(path);
        result.max_energy_image =
            climbing > 0 ? climbing : path.highestEnergyImageIndex();
    } else {
        result.max_energy_image = path.highestEnergyImageIndex();
    }
    result.barrier_energy =
        detail::forwardBarrierEnergy(path, result.max_energy_image);
    result.reverse_barrier_energy = path.image(result.max_energy_image).energy -
                                    path.image(path.numImages() - 1).energy;
    result.path = std::move(path_ptr);

    return result;
}

namespace {

void resumeFromSteppedPath(GPNEBConfig& cfg, const GPNEBConfig& original,
                           const GPNEBResult& result, long cap, long spent)
{
    const NEBPath& path = *result.path;
    cfg = original;
    cfg.has_initial_path = true;
    cfg.initial_path.resize(path.numImages(), path.image(0).positions.size());
    for (int i = 0; i < path.numImages(); ++i)
        cfg.initial_path.row(i) = path.image(i).positions.transpose();
    cfg.initial_rest_lengths.clear();
    cfg.outer_budget_per_image = false;
    cfg.band_refinement_max = 0;
    cfg.max_outer_iter =
        static_cast<int>(std::max<long>(cap - spent, 1));
}

}  // namespace

GPNEBResult gpNEB(NEBOracle oracle, const Eigen::VectorXd& initial,
                  const Eigen::VectorXd& final_state, int n_images,
                  const GPNEBConfig& config, ActiveLearningSession* session)
{
    GPNEBConfig cfg = config;
    long spent = 0;
    long cap = -1;
    int carried_oracle = 0;
    int carried_true = 0;
    Eigen::VectorXd refused_at;
    GPNEBResult result;
    for (int guard = 0; guard < gpr::optim::forceStopMinModeEscapes();
         ++guard) {
        result = gpNEBUngated(oracle, initial, final_state, n_images, cfg,
                              session);
        result.oracle_calls += carried_oracle;
        result.oracle_calls_outer += carried_oracle;
        result.index_gate_true_calls += carried_true;
        spent += result.outer_iterations;
        if (config.force_stop_certificate && result.converged &&
            !result.index_checked && result.path) {
            const int image = result.max_energy_image;
            NEBPath& path = *result.path;
            const bool force_under =
                image > 0 && image < path.numImages() - 1 &&
                path.image(image).evaluated &&
                std::isfinite(path.saddleForce(image)) &&
                path.saddleForce(image) < config.conv_tol;
            if (force_under) {
                certifyForceStoppedNeb(
                    result, oracle, config,
                    session != nullptr ? &session->atoms_config : nullptr);
            } else if (image > 0 && image < path.numImages() - 1) {
                const double move = config.lbfgs_max_move > 0.0
                                        ? config.lbfgs_max_move
                                        : config.ci_stencil_step;
                const int images = path.numImages();
                const int budget =
                    vibrationalIndexOuterBudget(config, images);
                const double threshold =
                    session != nullptr
                        ? indexGateVarianceThreshold(session->gp.getSigma2())
                        : std::numeric_limits<double>::infinity();
                const Eigen::VectorXd reaction = path.tangentAt(image);
                const double force_noise =
                    config.oracle_force_noise_rms != nullptr &&
                            std::isfinite(*config.oracle_force_noise_rms) &&
                            *config.oracle_force_noise_rms > 0.0
                        ? *config.oracle_force_noise_rms
                        : 0.0;
                const auto decision = decideVibrationalIndex(
                    path.image(image).positions, path.image(image).gradient,
                    session != nullptr ? &session->atoms_config : nullptr,
                    session != nullptr ? &session->gp : nullptr,
                    path.image(image).posterior_variance, threshold, move,
                    gpr::optim::stencilStepOrDefault(config.ci_stencil_step),
                    &oracle, &config.batch_oracle, config.oracle_batch_chunk,
                    config.curvature_prescreen,
                    reaction.size() == path.image(image).positions.size()
                        ? &reaction
                        : nullptr,
                    path.image(image).energy, force_noise);
                applyVibrationalIndexDecision(result, decision, budget);
            }
        }
        if (!result.index_continue || !result.path) return result;
        if (cap < 0)
            cap = vibrationalIndexOuterBudget(config,
                                             result.path->numImages());
        const int image = result.max_energy_image;
        const Eigen::VectorXd& claimed = result.path->image(image).positions;
        const bool repeated =
            refused_at.size() == claimed.size() &&
            (claimed - refused_at).norm() <=
                1e-8 * (1.0 + refused_at.norm());
        if (spent >= cap || repeated) {
            result.converged = false;
            result.convergence_status = GPNEBConvergenceStatus::NotConverged;
            result.index_refused = true;
            result.index_continue = false;
            return result;
        }
        refused_at = claimed;
        carried_oracle = result.oracle_calls;
        carried_true = result.index_gate_true_calls;
        resumeFromSteppedPath(cfg, config, result, cap, spent);
    }
    result.converged = false;
    result.convergence_status = GPNEBConvergenceStatus::NotConverged;
    result.index_refused = true;
    result.index_continue = false;
    return result;
}

}  // namespace neb
}  // namespace gpr
