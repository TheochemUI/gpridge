// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_SEARCH_FACTORS_H_
#define GPR_SEARCH_FACTORS_H_

#include <cmath>
#include <string>

namespace gpr {

/// Dimensionless multipliers of model-derived quantities. The unflagged
/// values are the derivations named on each field. ``--search-factors``
/// replaces them for one process; a missing file leaves this record.
struct SearchFactors {
    /// Information floor ``d = resolution * l_min * sqrt(noise/magn)``.
    /// One half is the spacing at which the recoverable posterior
    /// curvature halves.
    double resolution = 0.5;
    /// Kernel support in correlation lengths. One length scale is the
    /// boundary of the prediction kernel.
    double kernel_support = 1.0;
    /// Gaussian evidence, in nats, at which a measured row contradicts
    /// the posterior and requests a refit. One nat is that threshold.
    double refit_evidence_nats = 1.0;
    /// Barrier gap, in units of the posterior spread, that restores the
    /// certified climb. Zero selects ``sqrt(2)``, the standard deviation
    /// of the difference of two independent equal spreads.
    double barrier_spread = 0.0;
    /// A measured curvature is negative only below this many curvature
    /// resolutions. One resolution is that test.
    double rotation_resolution = 1.0;
    /// Posterior-variance fraction passed to the band when non-negative.
    /// Negative leaves ``GPNEBConfig::unc_convergence``.
    double unc_convergence = -1.0;

    [[nodiscard]] double barrierSpread() const noexcept
    {
        return barrier_spread > 0.0 ? barrier_spread : std::sqrt(2.0);
    }
};

[[nodiscard]] const SearchFactors& searchFactors() noexcept;

/// Replace the process record from ``key=value`` lines. Unknown keys and
/// non-positive factors throw.
void loadSearchFactors(const std::string& path);

}  // namespace gpr

#endif  // GPR_SEARCH_FACTORS_H_
