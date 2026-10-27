// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>

#include "gpr/quantum/GaussianSegments.h"

using namespace gpr::quantum::gaussian;
namespace {
long checks = 0;
void require(bool value, const std::string &message)
{
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void close(double actual, double expected, double tolerance,
           const std::string &message)
{
    require(std::isfinite(actual) && std::isfinite(expected) &&
                std::abs(actual - expected) <= tolerance,
            message);
}
template <class Error, class Function>
void throws(Function function, const std::string &message)
{
    bool caught = false;
    try {
        function();
    } catch (const Error &) {
        caught = true;
    }
    require(caught, message);
}
Matrix scalar(double value)
{
    return Matrix::Constant(1, 1, value);
}
Matrix rotation(double angle)
{
    Matrix result(2, 2);
    result << std::cos(angle), -std::sin(angle), std::sin(angle),
        std::cos(angle);
    return result;
}
Matrix rotated(double first, double second, double angle)
{
    const Matrix q = rotation(angle);
    Vector values(2);
    values << first, second;
    return q * values.asDiagonal() * q.transpose();
}
std::vector<Segment> constant(const Matrix &hessian,
                              const std::vector<double> &times)
{
    std::vector<Segment> result;
    for (double time: times)
        result.push_back(exactSegment(hessian, time));
    return result;
}
Matrix dense(const std::vector<Segment> &segments)
{
    const Eigen::Index d = segments.front().A.rows();
    const Eigen::Index n = static_cast<Eigen::Index>(segments.size()) - 1;
    Matrix result = Matrix::Zero(n * d, n * d);
    for (Eigen::Index i = 0; i < n; ++i) {
        result.block(i * d, i * d, d, d) = segments[i].A + segments[i + 1].A;
        if (i + 1 < n) {
            result.block(i * d, (i + 1) * d, d, d) = -segments[i + 1].L;
            result.block((i + 1) * d, i * d, d, d) =
                -segments[i + 1].L.transpose();
        }
    }
    return result;
}
double denseLogAbs(const Matrix &matrix)
{
    Eigen::SelfAdjointEigenSolver<Matrix> eig(matrix);
    require(eig.info() == Eigen::Success, "Dense oracle eigensolve");
    double result = 0;
    for (double value: eig.eigenvalues())
        result += std::log(std::abs(value));
    return result;
}
void constantCurvature()
{
    const double total = 2.7;
    const std::vector<std::vector<double>> partitions = {
        {total}, {.8, 1.9}, {.1, .2, .3, 2.1}, {.7, .01, 1., .99}};
    for (const auto &times: partitions) {
        const Factorization positive(constant(scalar(2.3 * 2.3), times));
        const long double expected = std::log(std::sinh(2.3L * total) / 2.3L);
        close(positive.logAbsD(), expected, 3e-12,
              "Positive harmonic partition independence");
        require(
            positive.determinantSign() == 1 && positive.inertia().negative == 0,
            "Positive harmonic inertia");
        const Factorization negative(constant(scalar(-.7 * .7), times));
        close(negative.logAbsD(), std::log(std::sin(.7L * total) / .7L), 3e-12,
              "Convergent negative harmonic partition independence");
        require(negative.inertia().negative == 0,
                "Negative bridges before total caustic remain positive");
        const Factorization free(constant(Matrix::Zero(3, 3), times));
        close(free.logAbsD(), 3 * std::log(total), 4e-12,
              "Three-dimensional free normalization");
        close(free.logFixedEndpointKernel(.37),
              -1.5 * std::log(2 * std::numbers::pi * .37 * total), 3e-12,
              "Free fixed-end kernel normalization");
        require(free.inertia().positive == 3 * (times.size() - 1),
                "Free nodal dimension and inertia");
    }
    const Matrix hessian = rotated(0, 169, .43);
    const Factorization mixed(constant(hessian, {.2, .35, .4, .35}));
    close(mixed.logAbsD(), std::log(1.3L) + std::log(std::sinh(16.9L) / 13),
          2e-11, "Constant rotated free and stiff modes compose exactly");
    const auto smallPositive = exactSegment(scalar(1e-8), 1);
    const auto smallNegative = exactSegment(scalar(-1e-8), 1);
    require(
        smallPositive.A(0, 0) > 1 && smallNegative.A(0, 0) < 1,
        "Small physical curvature is retained, without an eigenvalue floor");
    require(smallPositive.logDetL < 0 && smallNegative.logDetL > 0,
            "Small-curvature logarithmic continuation has its physical sign");
}
void noncommutingAndRestriction()
{
    const std::vector<Segment> segments = {
        exactSegment(rotated(1, 4, .31), .3),
        exactSegment(rotated(.3, 2, -.61), .4),
        exactSegment(rotated(1.5, .2, .07), .2)};
    require(
        (segments[0].A * segments[1].A - segments[1].A * segments[0].A).norm() >
            .01,
        "Oracle genuinely uses noncommuting segments");
    const Matrix k = dense(segments);
    const Factorization factor(segments);
    close(factor.logAbsDetK(), denseLogAbs(k), 5e-12,
          "Full off-diagonal dense determinant oracle");
    Vector rhs(4);
    rhs << .2, -.7, 1.3, .1;
    const Vector solution = factor.solve(rhs);
    require((k * solution - rhs).norm() < 2e-13,
            "Ordered block Schur solve residual");
    const Vector normal = rhs.normalized();
    const auto restricted = factor.restrictUnitNormal(normal);
    Eigen::HouseholderQR<Matrix> qr(normal);
    const Matrix q = qr.householderQ() * Matrix::Identity(4, 4);
    const Matrix basis = q.rightCols(3);
    double logs = 0;
    for (const auto &segment: segments)
        logs += segment.logDetL;
    close(restricted.logAbsD, denseLogAbs(basis.transpose() * k * basis) - logs,
          5e-12, "Cofactor equals independently restricted dense operator");
    require(restricted.inertia.positive == 3 && !restricted.inertia.negative,
            "Restricted dimension and positive inertia");
    throws<std::invalid_argument>(
        [&] { factor.restrictUnitNormal(2 * normal); },
        "Nonunit nodal measure is rejected rather than silently rescaled");
}
void inertiaAndCaustics()
{
    const auto oneNegative = constant(scalar(-4), {.5, .5, .5, .5});
    const Factorization indefinite(oneNegative);
    require(indefinite.inertia().negative == 1 &&
                indefinite.inertia().positive == 2,
            "Global Morse index survives individually convergent bridges");
    require(indefinite.determinantSign() == -1,
            "Negative determinant sign is retained");
    close(indefinite.logAbsD(), std::log(std::abs(std::sin(4.) / 2)), 3e-12,
          "Signed constant-curvature normalization beyond total caustic");
    throws<std::domain_error>([&] { indefinite.logFixedEndpointKernel(1); },
                              "Absolute determinant cannot turn an indefinite "
                              "integral into a real Gaussian");
    const Factorization twoNegative(
        constant(scalar(-4), {.5, .5, .5, .5, .5, .5, .5}));
    require(
        twoNegative.inertia().negative == 2 &&
            twoNegative.determinantSign() == 1,
        "Positive determinant sign does not erase two physical negative modes");
    throws<std::domain_error>(
        [] { exactSegment(scalar(-1), std::numbers::pi); },
        "Segment caustic rejected");
    throws<std::domain_error>([] { exactSegment(scalar(-1), 4); },
                              "Beyond-caustic real bridge rejected");
    const auto near = exactSegment(scalar(-1), std::numbers::pi - 1e-8);
    require(
        near.minimumCausticDistance > 0 && near.minimumCausticDistance < 2e-8,
        "Distance to a resolved approaching caustic is reported");
    const auto singular =
        constant(scalar(-1), {std::numbers::pi / 2, std::numbers::pi / 2});
    throws<SingularBlockPivot>([&] { Factorization f(singular); },
                               "Unresolved total conjugate point is explicit");
    std::vector<Segment> badPivot = {exactSegment(scalar(0), 1),
                                     exactSegment(scalar(0), 1),
                                     exactSegment(scalar(0), 1)};
    badPivot[0].A(0, 0) = 1;
    badPivot[1].A(0, 0) = -1;
    badPivot[1].L(0, 0) = 2;
    badPivot[2].A(0, 0) = 2;
    close(dense(badPivot).determinant(), -4, 1e-14,
          "Singular first pivot has nonsingular global matrix");
    throws<SingularBlockPivot>(
        [&] { Factorization f(badPivot); },
        "Unpivotable block fails without declaring global zero eigenvalue");
}
void underflowAndValidation()
{
    const auto segment = exactSegment(scalar(1e6), 1);
    require(
        segment.L(0, 0) == 0 && std::isfinite(segment.logDetL),
        "Underflowed stiff coupling retains finite logarithmic normalization");
    const Factorization high({segment, segment});
    close(high.logAbsD(), 2000 - std::log(2000.), 2e-12,
          "High-frequency determinant does not lose underflowed bridge "
          "normalization");
    close(high.logFixedEndpointKernel(1e308),
          -.5 * (std::log(2 * std::numbers::pi) + std::log(1e308)) -
              .5 * high.logAbsD(),
          2e-12,
          "Logarithmic Gaussian measure avoids intermediate hbar overflow");
    const Factorization extreme({exactSegment(scalar(1e308), 1)});
    close(
        extreme.logAbsD() / 1e154, 1, 2e-14,
        "Finite extreme curvature avoids overflow during symmetric averaging");
    Matrix asymmetric = Matrix::Identity(2, 2);
    asymmetric(0, 1) = 1e-4;
    throws<std::invalid_argument>([&] { exactSegment(asymmetric, 1); },
                                  "Asymmetric physical Hessian rejected");
    Matrix nan = scalar(std::numeric_limits<double>::quiet_NaN());
    throws<std::invalid_argument>([&] { exactSegment(nan, 1); },
                                  "Nonfinite physical Hessian rejected");
    throws<std::invalid_argument>([] { exactSegment(scalar(1), 0); },
                                  "Zero duration rejected");
}
void analyticSurfaceDensity()
{
    Matrix physical = Matrix::Zero(2, 2);
    physical.diagonal() << -4, 1;
    const auto segments = constant(physical, {1, 1});
    const Factorization saddle(segments);
    Vector normal(2);
    normal << 1, 0;
    const auto perpendicular = saddle.restrictUnitNormal(normal);
    require(
        perpendicular.inertia.positive == 1 && !perpendicular.inertia.negative,
        "Actual fixed hyperplane removes its specified unstable direction");
    const auto referenceSegments = constant(Matrix::Identity(2, 2), {1, 1});
    const Factorization reference(referenceSegments);
    const double hbar = .37, action = .81;
    const Matrix k = dense(segments);
    Vector nullRestriction(2);
    nullRestriction << std::sqrt(-k(0, 0)), std::sqrt(k(1, 1));
    nullRestriction.normalize();
    throws<std::runtime_error>(
        [&] { saddle.restrictUnitNormal(nullRestriction); },
        "Singular induced hyperplane is not silently regularized");
    double logs = 0;
    for (const auto &segment: segments)
        logs += segment.logDetL;
    const double logProductNormalization =
        .5 * logs - 2 * std::log(2 * std::numbers::pi * hbar);
    const double logSurface =
        logProductNormalization +
        .5 * std::log(2 * std::numbers::pi * hbar / k(1, 1));
    const double independent =
        logSurface - reference.logFixedEndpointKernel(hbar) - action / hbar;
    close(logRestrictedDensityRatio(reference, perpendicular, action, hbar),
          independent, 2e-12,
          "Restricted density keeps the exact extra inverse sqrt(2pi hbar) "
          "measure");
    const Factorization wrongDuration(
        constant(Matrix::Identity(2, 2), {.5, .5}));
    throws<std::invalid_argument>(
        [&] {
            logRestrictedDensityRatio(wrongDuration, perpendicular, action,
                                      hbar);
        },
        "Different-duration density references rejected");
}
}  // namespace

int main()
{
    try {
        constantCurvature();
        noncommutingAndRestriction();
        inertiaAndCaustics();
        underflowAndValidation();
        analyticSurfaceDensity();
        std::cout << checks
                  << " exact-segment Gaussian checks passed; no physical "
                     "splitting claim\n";
    } catch (const std::exception &error) {
        std::cerr << "Gaussian segment check failed: " << error.what() << '\n';
        return 1;
    }
}
