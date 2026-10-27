// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <numbers>

#include "gpr/quantum/GaussianTwistedRestriction.h"

using namespace gpr::quantum::gaussian;
namespace {
long checks = 0;
void require(bool value, const char *message)
{
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void close(double actual, double expected)
{
    require(std::isfinite(actual) && std::isfinite(expected) &&
                std::abs(actual - expected) < 3e-10,
            "Independent multi-normal Gaussian value agrees");
}
void compare(int n, int k)
{
    constexpr int d = 2;
    const int total = n * d;
    Matrix twist(2, 2);
    twist << std::cos(.61), -std::sin(.61), std::sin(.61), std::cos(.61);
    std::vector<Segment> segments;
    Matrix dense = Matrix::Zero(total, total);
    double logL = 0;
    for (int j = 0; j < n; ++j) {
        Matrix h(2, 2);
        h << .5 + .1 * j, .2, .2, 1 + .3 * j;
        segments.push_back(exactSegment(h, .2 + .1 * j));
        const auto &s = segments.back();
        logL += s.logDetL;
        Matrix left = Matrix::Zero(d, total), right = Matrix::Zero(d, total);
        left.block(0, j * d, d, d) = Matrix::Identity(d, d);
        if (j + 1 < n)
            right.block(0, (j + 1) * d, d, d) = Matrix::Identity(d, d);
        else
            right.leftCols(d) = twist;
        dense += left.transpose() * s.A * left +
                 right.transpose() * s.A * right -
                 left.transpose() * s.L * right -
                 right.transpose() * s.L.transpose() * left;
    }
    Matrix seed = Matrix::Identity(total, k);
    for (int i = 0; i < total; ++i)
        for (int j = 0; j < k; ++j)
            seed(i, j) += .04 * std::sin(.3 + i + .6 * j);
    Eigen::HouseholderQR<Matrix> qr(seed);
    const Matrix full = qr.householderQ() * Matrix::Identity(total, total);
    const Matrix normals = full.leftCols(k),
                 complement = full.rightCols(total - k);
    const Matrix projected = complement.transpose() * dense * complement;
    const auto result = restrictedTraceDeterminant(segments, twist, normals);
    double logDet = -logL;
    if (total > k) {
        Eigen::SelfAdjointEigenSolver<Matrix> eig(projected);
        require(
            eig.info() == Eigen::Success && eig.eigenvalues().minCoeff() > 0,
            "Independent projected action is positive");
        logDet += eig.eigenvalues().array().log().sum();
    }
    require(result.logAbsNormalizedDet.has_value() &&
                result.dimension == total - k && result.codimension == k,
            "All constraints retain their measure dimensions");
    close(*result.logAbsNormalizedDet, logDet);
    close(result.logPositiveDensity(.37),
          -.5 * logDet - .5 * k * std::log(2 * std::numbers::pi * .37));
    require(result.inertia.positive == static_cast<std::size_t>(total - k) &&
                !result.inertia.negative && !result.inertia.zero,
            "Signed multi-border inertia matches the restricted action");
    Matrix features(total, 3);
    for (int i = 0; i < total; ++i)
        for (int j = 0; j < 3; ++j)
            features(i, j) = std::cos(.4 + .7 * i + .2 * j);
    const auto covariance = restrictedTraceCovarianceProjection(
        segments, twist, normals, features, .37);
    Matrix expected = Matrix::Zero(3, 3);
    if (total > k) {
        Eigen::FullPivLU<Matrix> factor(projected);
        expected = .37 * features.transpose() * complement *
                   factor.solve(complement.transpose() * features);
    }
    require(
        (covariance.covariance - expected).norm() < 3e-10,
        "Gaussian observable covariance matches independent dense projection");
    require(covariance.relativeEquationResidual < 1e-11 &&
                covariance.relativeConstraintResidual < 1e-11,
            "Original constrained covariance equations are satisfied");
    const auto fixed = restrictedTraceCovarianceProjection(
        segments, twist, normals, normals, .37);
    require(fixed.covariance.norm() < 3e-10,
            "Constrained coordinates have zero Gaussian variance");
}
}  // namespace
int main()
{
    try {
        compare(1, 1);
        compare(1, 2);
        compare(2, 2);
        compare(4, 3);
        compare(4, 8);
        std::cout << checks
                  << " independent multi-constraint Gaussian measure and "
                     "covariance checks passed\n";
        return 0;
    } catch (const std::exception &failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
}
