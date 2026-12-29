// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <cmath>
#include <stdexcept>

#include "../linalg/SafeMath.h"

// Exact bead correction of a harmonic ring mode. For u = beta hbar omega the
// N-bead ring partition function is Z_N = 1/(2 sinh(phi)) with the phase
// phi = N asinh(u/(2N)), so the correction that converts a finite-N harmonic
// factor to the continuum is
//
//   ln Z_inf - ln Z_N = ln sinh(phi) - ln sinh(u/2).
//
// With the phase deficit delta = u/2 - phi it is
//
//   -delta + ln[1 - exp(-2 phi) (1 - exp(-2 delta)) / (1 - exp(-u))].
//
// Both terms are negative, so nothing cancels for a soft mode, whose
// correction falls like u^2/(24 N^2) while the two ln sinh agree in more and
// more digits. No term overflows for a stiff mode at low temperature.
//
// The Maclaurin series of asinh gives delta = N (x^3/6 - 3x^5/40 + ...) with
// x = u/(2N). It alternates and its terms fall for x <= 1, so its partial sums
// enclose the deficit:
//   u^3/(48N^2) - 3u^5/(1280N^4) <= delta <= u^3/(48N^2).
// For u/N <= 1/2 the interval is narrower than three percent of delta.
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
    c.phaseDeficit = gpr::safemath::harmonicPhaseDeficit(u, beads);
    const double phase = N * std::asinh(u / (2 * N));
    c.logPartitionCorrection =
        -c.phaseDeficit +
        std::log1p(-std::exp(-2 * phase) * std::expm1(-2 * c.phaseDeficit) /
                   std::expm1(-u));
    c.certifiedRegime = u / N <= .5;
    if (c.certifiedRegime) {
        c.deficitUpper = u * u * u / (48 * N * N);
        c.deficitLower =
            c.deficitUpper - 3 * std::pow(u, 5) / (1280 * std::pow(N, 4));
    }
    return c;
}
}  // namespace gpr::quantum::beadcorrection
