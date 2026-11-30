// SPDX-License-Identifier: MIT
#include <Eigen/QR>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "gpr/quantum/SpectralDeterminant.h"

using namespace gpr::quantum::spectraldet;
namespace {
int checks = 0;
void check(bool value, const std::string& what)
{
    ++checks;
    if (!value) throw std::runtime_error("Spectral determinant: " + what);
}
}  // namespace

int main()
{
    std::cout << std::unitbuf << std::setprecision(12);
    // exp(-z) I_0(z): the library value and the asymptotic series meet at z
    // = 50.
    for (double z: {0., .5, 20., 45.})
        check(std::abs(scaledBesselI0(z) -
                       std::exp(-z) * std::cyl_bessel_i(0., z)) <
                  1e-14 * std::max(1., std::cyl_bessel_i(0., z) * std::exp(-z)),
              "scaled I_0 matches the library below the switch");
    // 1e-12 apart, so the function itself moves by about 1e-14 relative.
    const double below = scaledBesselI0(50 - 1e-12),
                 above = scaledBesselI0(50 + 1e-12);
    check(std::abs(below - above) < 1e-9 * below,
          "scaled I_0 is continuous at the switch");
    check(std::isfinite(scaledBesselI0(1e8)) && scaledBesselI0(1e8) > 0,
          "scaled I_0 stays finite");

    // Soft-mode partition function: harmonic and free limits, and the
    // criterion.
    {
        const double a = 2.5, kT = 1e-3;
        const SoftMode stiff = softModePartition(10., a, kT);
        std::cout << "stiff mode Z / harmonic " << stiff.ratio << "\n";
        check(std::abs(stiff.ratio - 1) < 1e-4, "a stiff mode is harmonic");
        check(stiff.harmonicRegime,
              "the criterion marks a stiff mode harmonic");
        const SoftMode free = softModePartition(1e-9, a, kT);
        check(std::abs(free.partition - a) < 1e-6 * a,
              "a vanishing curvature leaves the mode volume");
        check(!free.harmonicRegime,
              "the criterion marks a vanishing curvature free");
        check(free.partition < free.harmonic,
              "the harmonic integral overcounts a free mode");
        check(softModePartition(0., a, kT).partition == a,
              "an exact zero mode contributes its volume");
    }

    // Shifted det+: two near-zero modes removed by extrapolation in the shift.
    {
        const Eigen::Index n = 60;
        Vector lambda = Vector::LinSpaced(n, .5, 4.);
        lambda(0) = 1e-10;
        lambda(1) = 3e-9;
        std::mt19937_64 rng(7);
        std::normal_distribution<double> normal;
        Matrix G(n, n);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < n; ++j)
                G(i, j) = normal(rng);
        const Matrix Q = Eigen::HouseholderQR<Matrix>(G).householderQ();
        const Matrix dense = Q * lambda.asDiagonal() * Q.transpose();
        const Sparse H = dense.sparseView();
        double exact = 0;
        for (Eigen::Index i = 2; i < n; ++i)
            exact += std::log(lambda(i));
        const Extrapolated got =
            shiftedLogDetPlus(H, {lambda(0), lambda(1)}, 1e-4, 1e-2);
        std::cout << "det+ extrapolated " << got.value << " +- " << got.error
                  << " exact " << exact << "\n";
        check(std::abs(got.value - exact) <= 2 * got.error + 1e-9,
              "det+ lands within its extrapolation error");
        check(got.error < 1e-4,
              "the extrapolation error is small with the excluded modes known");
    }

    // Stochastic Lanczos quadrature against an exact sparse log-determinant.
    {
        const Eigen::Index n = 300;
        std::vector<Eigen::Triplet<double>> t;
        for (Eigen::Index i = 0; i < n; ++i) {
            t.emplace_back(i, i, 2.7);
            t.emplace_back(i, (i + 1) % n, -1.);
            t.emplace_back((i + 1) % n, i, -1.);
        }
        Sparse A(n, n);
        A.setFromTriplets(t.begin(), t.end());
        Eigen::SimplicialLDLT<Sparse> ldlt(A);
        const double exact = ldlt.vectorD().array().log().sum();
        int products = 0;
        const Stochastic got = stochasticLogDet(
            [&](const Vector& v) {
                ++products;
                return Vector(A * v);
            },
            n, 64, 30);
        std::cout << "stochastic log det " << got.value << " +- "
                  << got.standardError << " exact " << exact << " (" << products
                  << " products)\n";
        check(std::abs(got.value - exact) <
                  4 * got.standardError + 1e-6 * std::abs(exact),
              "stochastic Lanczos agrees with the exact log-determinant");
        check(got.standardError < .02 * std::abs(exact),
              "the standard error is small");
        check(products <= 64 * 30, "only Hessian-vector products are used");
    }
    std::cout << checks << " spectral determinant checks passed\n";
}
