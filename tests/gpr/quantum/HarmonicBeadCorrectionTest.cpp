// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <numbers>
#include <string>

#include "gpr/quantum/HarmonicBeadCorrection.h"

using namespace gpr::quantum::beadcorrection;
namespace {
int checks = 0;
void check(bool value, const std::string& what)
{
    ++checks;
    if (!value) throw std::runtime_error("Harmonic bead correction: " + what);
}

// ln Z_N from the ring eigenvalues: prod_k [beta_N hbar sqrt(w^2 + (2/beta_N
// hbar)^2 sin^2(pi k/N))]^-1.
double ringLogPartition(double u, int N)
{
    double value = 0;
    for (int k = 0; k < N; ++k) {
        const double s = std::sin(std::numbers::pi * k / N);
        value -= .5 * std::log((u / N) * (u / N) + 4 * s * s);
    }
    return value;
}
}  // namespace

int main()
{
    // The closed form matches the explicit ring spectrum for modest u.
    for (double u: {.5, 3., 12.})
        for (int N: {4, 16, 64}) {
            const double exact = -std::log(2 * std::sinh(u / 2));
            const double finite = ringLogPartition(u, N);
            const Correction c = harmonic(u, N);
            check(std::abs(c.logPartitionCorrection - (exact - finite)) <
                      1e-10 * std::max(1., std::abs(exact - finite)),
                  "closed form matches the ring spectrum");
        }
    // Certified bounds hold wherever u/N <= 1/2, including stiff 5 K modes.
    for (double u: {1., 50., 882.78})
        for (int N: {2048, 8192, 32768}) {
            const Correction c = harmonic(u, N);
            if (!c.certifiedRegime) continue;
            const double rounding = 8 * 2.220446049250313e-16 * u;
            check(c.phaseDeficit <= c.deficitUpper + rounding &&
                      c.phaseDeficit >= c.deficitLower - rounding,
                  "phase deficit lies in the certified interval");
        }
    // A stiff mode at 32 beads stays finite where sinh(u/2) overflows.
    const Correction stiff = harmonic(882.78, 32);
    check(std::isfinite(stiff.logPartitionCorrection) &&
              stiff.logPartitionCorrection < 0,
          "stiff correction is finite and lowers the free energy estimate");
    // For u >> 1 the correction approaches -delta.
    check(std::abs(stiff.logPartitionCorrection + stiff.phaseDeficit) < 1e-10,
          "large-u limit is minus the phase deficit");
    std::cout << "u=882.78 N=32 correction " << stiff.logPartitionCorrection
              << "\n";
    std::cout << checks << " harmonic bead correction checks passed\n";
}
