// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// A-posteriori choice of the random-feature count. The count is not a
// fixed accuracy floor: a uniform bound on this kernel asks for 1e12 to
// 1e19 features on the 811-geometry gradient GP (PR 223). The selector
// doubles a power-of-two count until the random-feature posterior matches
// the exact GP on a deterministic farthest-point subset that fits in the
// validation memory cap.

#ifndef GPR_ML_RFF_FEATURE_SELECTION_H_
#define GPR_ML_RFF_FEATURE_SELECTION_H_

#include <Eigen/Core>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpr {

/// Energy-channel floor used by the production random-feature model.
inline constexpr double kRFFEnergyNoiseFloor = 1e-6;
/// Gradient-channel floor used by the production random-feature model.
inline constexpr double kRFFGradientNoiseFloor = 1e-4;
/// Band force tolerance the random-feature error is not allowed to cross.
inline constexpr double kRFFForceConvergenceTolerance = 0.0514221;
/// Exact validation Gram, and the D-by-D normal matrix, stay under this.
inline constexpr std::uint64_t kRFFValidationMemoryCapBytes =
    256ull * 1024ull * 1024ull;
/// Sentinel stored in integer feature-count fields for the automatic rule.
inline constexpr int kRFFFeaturesAuto = -1;

/// How many geometries and which feature counts the memory cap admits.
/// Farthest-point order is not decided here; only the counts are.
struct RFFValidationPlan {
    int full_geometries = 0;
    int cartesian_dimension = 0;
    int fit_geometries = 0;
    int holdout_geometries = 0;
    int joint_rows = 0;
    int feature_start = 0;
    int feature_limit = 0;
    std::int64_t exact_gram_bytes = 0;
    std::int64_t full_gram_bytes = 0;
    std::int64_t memory_cap_bytes = 0;
    bool deferred = false;
    bool admissible = false;
};

/// Measured result of one automatic selection. Unmeasured errors stay NaN.
struct RFFFeatureSelection {
    bool accepted = false;
    bool deferred = false;
    int features = 0;
    int start_features = 0;
    int limit_features = 0;
    int fit_geometries = 0;
    int holdout_geometries = 0;
    int full_geometries = 0;
    int cartesian_dimension = 0;
    int joint_rows = 0;
    double force_tol_fraction = 0.0;
    double force_convergence_tolerance = kRFFForceConvergenceTolerance;
    double energy_tolerance = 0.0;
    double force_tolerance = 0.0;
    double energy_noise = 0.0;
    double gradient_noise = 0.0;
    double max_energy_error = std::numeric_limits<double>::quiet_NaN();
    double max_force_error = std::numeric_limits<double>::quiet_NaN();
    double max_energy_oracle_error = std::numeric_limits<double>::quiet_NaN();
    double max_force_oracle_error = std::numeric_limits<double>::quiet_NaN();
    double exact_energy_oracle_error = std::numeric_limits<double>::quiet_NaN();
    double exact_force_oracle_error = std::numeric_limits<double>::quiet_NaN();
    std::int64_t exact_gram_bytes = 0;
    std::int64_t memory_cap_bytes = 0;
    std::int64_t full_gram_bytes = 0;
    std::string status;
    std::string detail;
};

/// Raised when no admissible count meets the tolerance or the cap cannot
/// hold an overdetermined fit. The report is the measurement that failed.
class RFFFeatureSelectionError : public std::runtime_error {
 public:
    explicit RFFFeatureSelectionError(RFFFeatureSelection report)
        : std::runtime_error(report.detail.empty()
                                 ? std::string("RFF feature selection failed")
                                 : report.detail),
          report_(std::move(report))
    {
    }

    [[nodiscard]] const RFFFeatureSelection& report() const noexcept
    {
        return report_;
    }

 private:
    RFFFeatureSelection report_;
};

/// Counts for `n_geometries` rows of `cartesian_dimension` coordinates.
/// The fit is the longest farthest-point prefix whose joint Gram fits in
/// `memory_cap_bytes`, leaving at least one hold-out when there are two
/// or more geometries. Feature counts are the powers of two from 1 through
/// the largest power of two that is twice-overdetermined on both the fit
/// and the full design and whose normal matrix fits in the same cap.
[[nodiscard]] RFFValidationPlan planRFFFeatureValidation(
    int n_geometries, int cartesian_dimension,
    std::uint64_t memory_cap_bytes = kRFFValidationMemoryCapBytes);

/// Greedy maximin on squared Euclidean distance. Index 0 is first. A tie
/// keeps the smaller index, so the order does not use a random generator.
[[nodiscard]] std::vector<int> rffFarthestPointOrder(
    const Eigen::MatrixXd& positions);

[[nodiscard]] std::string formatRFFFeatureSelection(
    const RFFFeatureSelection& report);

}  // namespace gpr

#endif  // GPR_ML_RFF_FEATURE_SELECTION_H_
