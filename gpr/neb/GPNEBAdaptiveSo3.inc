// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

namespace {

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
