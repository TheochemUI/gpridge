/**
 * @file StationaryCurvature.h
 * @brief The curvature of a mode at the stationary point the search
 * converges to, from the cubic model along the mode, with its posterior
 * over the stencil errors.
 */
#ifndef GPR_OPTIMIZATION_STATIONARY_CURVATURE_H_
#define GPR_OPTIMIZATION_STATIONARY_CURVATURE_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "SmoothedCurvatureSpectrum.h"

namespace gpr::optim {

/// Contribution of a measured axis u to the cubic along v. The measured
/// gradient second difference supplies T[u,u]; overlap is u dot v. Summing
/// over orthonormal measured axes retains every symmetric cubic coefficient
/// with a repeated axis index. Coefficients with three distinct unmeasured
/// index combinations are zero in this model; two axes determine a full
/// bivariate cubic. Reversing u preserves this contribution, while reversing
/// v reverses its sign.
inline double measuredCubicColumnContribution(double overlap,
                                              double mode_quadratic,
                                              double axis_quadratic)
{
    return overlap * overlap *
           (3.0 * mode_quadratic - 2.0 * overlap * axis_quadratic);
}

/// The curvature of a mode at the stationary point the search converges
/// to, from the cubic model along the mode: with gradient component f,
/// curvature c and cubic coefficient b, E(q) = f q + c q^2 / 2 + b q^3 / 6
/// has stationary points where f + c q + b q^2 / 2 = 0, and the curvature
/// there is c + b q = sign(c) sqrt(c^2 - 2 b f) (derive_smoothed_index_
/// certificate.py). The measured c, f and b carry Gaussian errors; the
/// posterior of the stationary curvature is sampled, and a sample whose
/// discriminant is negative (no stationary point of the model along the
/// mode) leaves the sign undetermined and widens both bounds. The bounds
/// are the one-spread quantiles the certificate uses everywhere. The force
/// target is the |f| at which the discriminant c^2 - 2 b f exceeds zero by
/// its own one-spread error under the same Gaussian errors, to first
/// order sqrt((2 c s_c)^2 + (2 b s_f)^2 + (2 f s_b)^2): there the sign
/// becomes decidable at one spread. A target below the stencil's own
/// force error cannot be resolved by any search this stencil judges: the
/// target is then not decidable and the sign of the curvature at the
/// point stands.
struct StationaryCurvaturePosterior {
    bool valid = false;
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
    double undetermined = 1.0;  ///< fraction of samples without a model root
    double force_target = std::numeric_limits<double>::infinity();
    bool force_decidable = false;  ///< force_target resolvable at f_spread
};

inline StationaryCurvaturePosterior stationaryCurvaturePosterior(
    double c, double c_spread, double f, double f_spread, double b,
    double b_spread, Eigen::Index samples = detail::kSpectrumSamples)
{
    StationaryCurvaturePosterior out;
    if (!(std::isfinite(c) && std::isfinite(c_spread) && std::isfinite(f) &&
          std::isfinite(f_spread) && std::isfinite(b) && std::isfinite(b_spread)) ||
        samples < 4)
        return out;
    // A mode and its negative describe the same stationary point. Reflect
    // both odd coefficients into one frame so a fixed finite sample also
    // preserves that symmetry, not only its limiting distribution.
    if (f < 0.0 || (f == 0.0 && b < 0.0)) {
        f = -f;
        b = -b;
    }
    std::mt19937_64 rng(0x5C0FFEEULL + static_cast<std::uint64_t>(samples));
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> roots;
    roots.reserve(static_cast<std::size_t>(samples));
    Eigen::Index undetermined = 0;
    for (Eigen::Index n = 0; n < samples; ++n) {
        const double cs = c + c_spread * normal(rng);
        const double fs = f + f_spread * normal(rng);
        const double bs = b + b_spread * normal(rng);
        const double discriminant = cs * cs - 2.0 * bs * fs;
        if (discriminant < 0.0) {
            ++undetermined;
            continue;
        }
        roots.push_back(std::copysign(std::sqrt(discriminant), cs));
    }
    std::sort(roots.begin(), roots.end());
    const auto total = static_cast<double>(samples);
    out.undetermined = static_cast<double>(undetermined) / total;
    // One-spread quantiles over every sample: an undetermined sample sits
    // below every root for the lower bound and above every root for the
    // upper bound.
    const double q = 0.1587;
    const auto rank_low = static_cast<Eigen::Index>(std::floor(q * total));
    const auto rank_high = static_cast<Eigen::Index>(std::floor((1.0 - q) * total));
    const Eigen::Index n_roots = static_cast<Eigen::Index>(roots.size());
    out.lower = rank_low < undetermined
                    ? -std::numeric_limits<double>::infinity()
                    : roots[static_cast<std::size_t>(
                          std::min(rank_low - undetermined, n_roots - 1))];
    out.upper = rank_high >= n_roots
                    ? std::numeric_limits<double>::infinity()
                    : roots[static_cast<std::size_t>(rank_high)];
    if (n_roots == 0) {
        out.lower = -std::numeric_limits<double>::infinity();
        out.upper = std::numeric_limits<double>::infinity();
    }
    const double discriminant_spread =
        std::sqrt(std::pow(2.0 * c * c_spread, 2) +
                  std::pow(2.0 * b * f_spread, 2) +
                  std::pow(2.0 * f * b_spread, 2));
    const double margin = c * c - discriminant_spread;
    out.force_target = std::abs(b) > 0.0 && margin > 0.0
                           ? margin / (2.0 * std::abs(b))
                           : (margin > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
    out.force_decidable =
        std::isfinite(out.force_target) && out.force_target >= f_spread;
    out.valid = true;
    return out;
}


}  // namespace gpr::optim

#endif  // GPR_OPTIMIZATION_STATIONARY_CURVATURE_H_
