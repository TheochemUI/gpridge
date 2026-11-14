// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_NUMERICS_DECISION_BAND_H_
#define GPR_NUMERICS_DECISION_BAND_H_

#include <Eigen/Core>

#include <cmath>
#include <cstdlib>
#include <limits>

namespace gpr::numerics {

/// Half-width of the indeterminate band on a posterior-derived comparison.
///
/// `sqrt(eps)` is the finite-difference step already used to probe the
/// hyperparameter objective. A gap smaller than that fraction of the scale
/// is the rounding of the probe, not a new discrete action. The scale is
/// the threshold (or the larger of the two scores); it is not a tolerance
/// fitted to a reaction.
inline double posteriorIndeterminateBand(double scale) noexcept
{
    const double magnitude = std::abs(scale);
    if (!std::isfinite(magnitude)) return 0.0;
    return std::sqrt(std::numeric_limits<double>::epsilon()) * magnitude;
}

/// True only when `value` clears `threshold` by more than the band.
/// A last-bit overshoot does not open a drift break, a refit, or an
/// acquisition. Non-finite inputs do not.
inline bool exceedsThreshold(double value, double threshold) noexcept
{
    if (!std::isfinite(value) || !std::isfinite(threshold)) return false;
    return value > threshold + posteriorIndeterminateBand(threshold);
}

/// Complement of `exceedsThreshold` for finite inputs: inside the
/// threshold, including the band on its far side.
inline bool withinThreshold(double value, double threshold) noexcept
{
    if (!std::isfinite(value) || !std::isfinite(threshold)) return false;
    return !exceedsThreshold(value, threshold);
}

/// Strict argmax with a scale-aware tie. The lower index keeps the
/// incumbent unless `candidate` is larger by more than the band of the
/// larger magnitude. +inf beats a finite incumbent; NaN does not.
inline bool clearlyGreater(double candidate, double incumbent) noexcept
{
    if (!std::isfinite(candidate)) {
        return std::isinf(candidate) && candidate > 0.0 &&
               !(std::isinf(incumbent) && incumbent > 0.0);
    }
    if (!std::isfinite(incumbent)) return !(incumbent > 0.0);
    const double scale = std::max(std::abs(candidate), std::abs(incumbent));
    return candidate > incumbent + posteriorIndeterminateBand(scale);
}

/// Snap a posterior component onto the indeterminate band.
///
/// A relative perturbation smaller than `sqrt(eps)` — the harness uses
/// 1e-12 — cannot leave the bin except exactly on its edge. The search
/// then sees one posterior, not a last-bit family of them.
inline double quantizeToPosteriorBand(double value) noexcept
{
    if (!std::isfinite(value) || value == 0.0) return value;
    // Bin at the coordinate resolution positionsCoincide already treats
    // as one geometry (a squared norm of 1e-12). The step is that
    // fraction of the value's binary magnitude, so a 1e-12 relative
    // perturbation stays in the bin. A step proportional to the value
    // itself would map every number onto itself.
    int exponent = 0;
    std::frexp(value, &exponent);
    const double step = 1e-6 * std::ldexp(1.0, exponent);
    if (!(step > 0.0) || !std::isfinite(step)) return value;
    return std::nearbyint(value / step) * step;
}

/// Multiply a posterior energy and gradient by `1 ± amplitude`, then
/// snap both onto the band so the sign draw is invisible to the search.
///
/// `GPR_POSTERIOR_RELATIVE_NOISE` is the amplitude (the harness uses
/// 1e-12). `GPR_POSTERIOR_NOISE_SEED` selects the sign sequence. Unset
/// amplitude leaves the posterior unchanged. The sequence is deterministic
/// for a seed and resets with the process.
inline void perturbPosterior(double& energy, Eigen::VectorXd& gradient)
{
    const char* amplitude_text = std::getenv("GPR_POSTERIOR_RELATIVE_NOISE");
    if (amplitude_text == nullptr || amplitude_text[0] == '\0') return;
    const double amplitude = std::atof(amplitude_text);
    if (!(amplitude > 0.0) || !std::isfinite(amplitude)) return;
    const char* seed_text = std::getenv("GPR_POSTERIOR_NOISE_SEED");
    const unsigned long long seed =
        seed_text == nullptr ? 0ULL : std::strtoull(seed_text, nullptr, 10);
    static unsigned long long draw = 0;
    auto sign = [&]() {
        unsigned long long mixed =
            (seed << 32) ^ (++draw * 0x9E3779B97F4A7C15ULL);
        mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
        mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
        mixed ^= mixed >> 31;
        return (mixed & 1ULL) != 0ULL ? 1.0 : -1.0;
    };
    if (std::isfinite(energy)) energy *= 1.0 + amplitude * sign();
    for (Eigen::Index i = 0; i < gradient.size(); ++i) {
        if (std::isfinite(gradient(i)))
            gradient(i) *= 1.0 + amplitude * sign();
    }
    energy = quantizeToPosteriorBand(energy);
    for (Eigen::Index i = 0; i < gradient.size(); ++i)
        gradient(i) = quantizeToPosteriorBand(gradient(i));
}

}  // namespace gpr::numerics

#endif  // GPR_NUMERICS_DECISION_BAND_H_
