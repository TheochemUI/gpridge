// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <cmath>
#include <stdexcept>

// Exact bead correction of a harmonic ring mode. For u = beta hbar omega the
// N-bead ring partition function is Z_N = 1/(2 sinh(N asinh(u/(2N)))), so the
// correction that converts a finite-N harmonic factor to the continuum is
//
//   ln Z_inf - ln Z_N = ln sinh(N asinh(u/2N)) - ln sinh(u/2).
//
// With the phase deficit delta = u/2 - N asinh(u/2N), certified for u/N <= 1/2
// by bead_correction_bounds.sollya as
//   u^3/(48N^2) - 3u^5/(1280N^4) <= delta <= u^3/(48N^2),
// the correction is -delta - ln[(1 - exp(-u)) / (1 - exp(-u + 2 delta))],
// which stays finite for stiff modes at low temperature where sinh overflows.
namespace gpr::quantum::beadcorrection {

struct Correction {
    double logPartitionCorrection = 0;  // ln Z_inf - ln Z_N
    double phaseDeficit = 0;            // u/2 - N asinh(u/2N)
    bool certifiedRegime = false;       // u/N <= 1/2
    double deficitLower = 0, deficitUpper = 0;
};

inline Correction harmonic(double u, int beads)
{
    if (!(u > 0) || !std::isfinite(u) || beads < 1)
        throw std::invalid_argument(
            "Positive finite u and at least one bead required");
    const double N = beads;
    Correction c;
    const double phase = N * std::asinh(u / (2 * N));
    c.phaseDeficit = u / 2 - phase;
    // ln sinh(a) = a + log1p(-exp(-2a)) - ln 2, stable for large a.
    const auto logSinh = [](double a) {
        return a + std::log1p(-std::exp(-2 * a)) - std::log(2.);
    };
    c.logPartitionCorrection = logSinh(phase) - logSinh(u / 2);
    c.certifiedRegime = u / N <= .5;
    if (c.certifiedRegime) {
        c.deficitUpper = u * u * u / (48 * N * N);
        c.deficitLower =
            c.deficitUpper - 3 * std::pow(u, 5) / (1280 * std::pow(N, 4));
    }
    return c;
}
}  // namespace gpr::quantum::beadcorrection
