// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <limits>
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

struct Reference {
    double u;
    int beads;
    double deficit;
    double correction;
};

// u/2 - N asinh(u/2N) and ln sinh(N asinh(u/2N)) - ln sinh(u/2) from 80-digit
// arithmetic at the binary value of u, from soft modes over the switch of the
// deficit at u = 2N to modes whose sinh(u/2) overflows.
constexpr Reference kReference[] = {
    {1e-6, 1, 2.0833333333330986755e-20, -4.1666666666666315673e-14},
    {1e-6, 32, 2.0345052083333328336e-23, -4.0690104166670050184e-17},
    {1e-3, 1, 2.0833330989583683407e-11, -4.1666666319444451691e-8},
    {1e-3, 32, 2.0345052081098160425e-14, -4.0690107553866119225e-11},
    {0.03, 1, 5.6244305450148281667e-7, -3.7499718754017786567e-5},
    {0.1, 32, 2.034502973162402785e-8, -4.0723970467593898916e-7},
    {0.3, 1, 5.568798150423437783e-4, -3.7471915110893128113e-3},
    {1.0, 1, 1.8788174940396552502e-2, -4.1324854612918108978e-2},
    {1.5, 1, 5.6852819440054690583e-2, -9.2052432966381621984e-2},
    {1.99, 1, 0.1171663699796695989, -0.15987763642523947966},
    {2.01, 1, 0.12009529480219822589, -0.16300798517344851064},
    {3.0, 32, 5.4877396824425080008e-4, -6.0631398198123296427e-4},
    {4.0, 1, 0.55636452482118965751, -0.59522019205422282064},
    {10.0, 1, 2.6875616587272473797, -2.6973695060455838268},
    {12.0, 4, 1.2209471308515627836, -1.2210116155715223183},
    {50.0, 2048, 6.2084008673929171351e-4, -6.2084008673929171351e-4},
    {882.78, 32, 335.1931509555967267, -335.1931509555967267},
    {882.78, 2048, 3.3475780487210823366, -3.3475780487210823366},
};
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
    // The deficit and the correction keep their digits for every mode. An
    // asinh good to two units in the last place is amplified by at most 7.5
    // in the subtraction above u = 2N and by 3 in the series below it, the
    // remaining factors add a few roundings, and the correction adds two
    // terms of one sign.
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    for (const Reference& at: kReference) {
        const Correction c = harmonic(at.u, at.beads);
        const std::string where = " at u = " + std::to_string(at.u) +
                                  ", N = " + std::to_string(at.beads);
        check(std::abs(c.phaseDeficit - at.deficit) <= 24 * kEps * at.deficit,
              "phase deficit against 80 digits" + where);
        check(std::abs(c.logPartitionCorrection - at.correction) <=
                  24 * kEps * -at.correction,
              "correction against 80 digits" + where);
    }
    // The partial sums of the series enclose the deficit wherever u/N <= 1/2,
    // including stiff 5 K modes. The slack covers the roundings of the bounds.
    for (double u: {1., 50., 882.78})
        for (int N: {2048, 8192, 32768}) {
            const Correction c = harmonic(u, N);
            if (!c.certifiedRegime) continue;
            const double rounding = 8 * kEps * c.deficitUpper;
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
