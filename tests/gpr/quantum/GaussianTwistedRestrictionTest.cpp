// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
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
    require(
        std::isfinite(actual) && std::isfinite(expected) &&
            std::abs(actual - expected) < 3e-10,
        "Restricted determinant agrees with independent orthogonal projection");
}
void compare(const std::vector<Segment> &segments, const Matrix &p,
             const Vector &v)
{
    const Eigen::Index n = segments.size(), d = p.rows(), total = n * d;
    Matrix dense = Matrix::Zero(total, total);
    double logL = 0;
    for (Eigen::Index j = 0; j < n; ++j) {
        Matrix left = Matrix::Zero(d, total), right = Matrix::Zero(d, total);
        left.block(0, j * d, d, d) = Matrix::Identity(d, d);
        if (j + 1 < n)
            right.block(0, (j + 1) * d, d, d) = Matrix::Identity(d, d);
        else
            right.leftCols(d) = p;
        dense += left.transpose() * segments[j].A * left +
                 right.transpose() * segments[j].A * right -
                 left.transpose() * segments[j].L * right -
                 right.transpose() * segments[j].L.transpose() * left;
        logL += segments[j].logDetL;
    }
    Eigen::HouseholderQR<Matrix> qr{Matrix(v)};
    const Matrix basis = qr.householderQ() * Matrix::Identity(total, total);
    const Matrix complement = basis.rightCols(total - 1);
    const Matrix restricted = complement.transpose() * dense * complement;
    Inertia inertia;
    double logDet = -logL;
    if (total > 1) {
        Eigen::SelfAdjointEigenSolver<Matrix> eig(restricted);
        require(eig.info() == Eigen::Success,
                "Independent restricted eigensolve succeeds");
        for (double value: eig.eigenvalues()) {
            require(std::abs(value) > 1e-12,
                    "Dense fixture restricted eigenvalues are resolved");
            if (value > 0)
                ++inertia.positive;
            else
                ++inertia.negative;
            logDet += std::log(std::abs(value));
        }
    }
    const auto result = restrictedTraceDeterminant(segments, p, v);
    require(result.dimension == total - 1,
            "One normalized nodal coordinate is restricted");
    require(result.inertia.positive == inertia.positive &&
                result.inertia.negative == inertia.negative &&
                !result.inertia.zero,
            "Restricted signed inertia agrees with independent projection");
    require(result.logAbsNormalizedDet.has_value(),
            "Restricted determinant is resolved");
    close(*result.logAbsNormalizedDet, logDet);
    if (!inertia.negative)
        close(result.logPositiveDensity(.37),
              -.5 * logDet - .5 * std::log(2 * std::numbers::pi * .37));
    else {
        bool rejected = false;
        try {
            result.logPositiveDensity(.37);
        } catch (const std::domain_error &) {
            rejected = true;
        }
        require(rejected, "An indefinite restricted Gaussian is rejected");
    }
}
}  // namespace

int main()
{
    try {
        for (int n: {1, 2, 5}) {
            std::vector<Segment> free;
            for (int j = 0; j < n; ++j)
                free.push_back(exactSegment(Matrix::Zero(1, 1), .3));
            const Vector phase = Vector::Ones(n) / std::sqrt(n);
            compare(free, Matrix::Identity(1, 1), phase);
            const auto result =
                restrictedTraceDeterminant(free, Matrix::Identity(1, 1), phase);
            close(*result.logAbsNormalizedDet, 2 * std::log(n) + std::log(.3));
            Matrix rotation(2, 2);
            rotation << std::cos(.8), -std::sin(.8), std::sin(.8), std::cos(.8);
            std::vector<Segment> varying;
            for (int j = 0; j < n; ++j) {
                Matrix h(2, 2);
                h << 1 + .3 * j, .2, .2, .7 + .1 * j;
                varying.push_back(exactSegment(h, .2 + .1 * j));
            }
            Vector direction(2 * n);
            for (int i = 0; i < 2 * n; ++i)
                direction[i] = std::sin(.4 + i);
            direction.normalize();
            compare(varying, rotation, direction);
        }
        Matrix negative = Matrix::Zero(2, 2);
        negative(0, 0) = -.25;
        negative(1, 1) = .49;
        Vector normal(2);
        normal << 0, 1;
        compare({exactSegment(negative, .4)}, Matrix::Identity(2, 2), normal);
        const auto unresolved =
            restrictedTraceDeterminant({exactSegment(Matrix::Zero(2, 2), .4)},
                                       Matrix::Identity(2, 2), normal);
        require(!unresolved.logAbsNormalizedDet && unresolved.inertia.zero == 1,
                "A second free mode is retained as an unresolved divergence");
        bool rejected = false;
        try {
            unresolved.logPositiveDensity(.37);
        } catch (const std::domain_error &) {
            rejected = true;
        }
        require(rejected,
                "A residual free Gaussian direction cannot supply a density");
        std::cout << checks
                  << " independent twisted Gaussian cofactor checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
