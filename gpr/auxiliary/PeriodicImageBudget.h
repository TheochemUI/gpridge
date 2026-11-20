// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_AUXILIARY_PERIODICIMAGEBUDGET_H_
#define GPR_AUXILIARY_PERIODICIMAGEBUDGET_H_

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace gpr {
namespace geometry {

/// Most lattice shifts the periodic image sum of one pair may visit.
inline constexpr double kMaxPeriodicImageShifts = 1048576.0;

/// Upper bound on the lattice shifts the image sum of one pair visits on a
/// lattice of this rank whose dual rows have these norms. Along row r the
/// coefficients of the images inside the cutoff span at most
/// 2 * cutoff * dual_norm[r], and the rounding pad adds at most one more.
[[nodiscard]] inline double periodicImageShifts(int rank,
                                                const double dual_norm[3],
                                                double cutoff) noexcept
{
    double count = 1.0;
    for (int r = 0; r < rank; ++r)
        count *= std::floor(2.0 * cutoff * dual_norm[r]) + 2.0;
    return count;
}

/// Throws std::invalid_argument when the image sum of one pair would visit
/// more than kMaxPeriodicImageShifts shifts, as a cell much smaller than the
/// cutoff asks for.
inline void requirePeriodicImageBudget(int rank, const double dual_norm[3],
                                       double cutoff)
{
    const double count = periodicImageShifts(rank, dual_norm, cutoff);
    if (count <= kMaxPeriodicImageShifts) return;
    char message[256];
    std::snprintf(message, sizeof message,
                  "pair cutoff %g A needs up to %g lattice images per pair, "
                  "more than the %.0f of the periodic image sum: use a "
                  "smaller pair cutoff or a larger cell",
                  cutoff, count, kMaxPeriodicImageShifts);
    throw std::invalid_argument(message);
}

}  // namespace geometry
}  // namespace gpr

#endif  // GPR_AUXILIARY_PERIODICIMAGEBUDGET_H_
