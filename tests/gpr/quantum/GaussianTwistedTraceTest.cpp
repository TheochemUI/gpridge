// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <string>

#include "gpr/quantum/GaussianSegments.h"
#include "gpr/quantum/GaussianTwistedTrace.h"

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
    Matrix q(2, 2);
    q << std::cos(angle), -std::sin(angle), std::sin(angle), std::cos(angle);
    return q;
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

// Selection matrices assemble the physical action directly, without a Schur
// complement or a special cyclic-block rule for coincident endpoint indices.
Matrix denseCyclic(const std::vector<Segment> &segments, const Matrix &twist)
{
    const Eigen::Index d = twist.rows(), n = segments.size();
    Matrix result = Matrix::Zero(n * d, n * d);
    for (Eigen::Index j = 0; j < n; ++j) {
        Matrix left = Matrix::Zero(d, n * d), right = Matrix::Zero(d, n * d);
        left.block(0, j * d, d, d) = Matrix::Identity(d, d);
        if (j + 1 < n)
            right.block(0, (j + 1) * d, d, d) = Matrix::Identity(d, d);
        else
            right.block(0, 0, d, d) = twist;
        const auto &segment = segments[j];
        result += left.transpose() * segment.A * left +
                  right.transpose() * segment.A * right -
                  left.transpose() * segment.L * right -
                  right.transpose() * segment.L.transpose() * left;
    }
    return result;
}
struct DenseOracle {
    double logAbsNormalized;
    Inertia inertia;
    int sign;
};
DenseOracle denseOracle(const std::vector<Segment> &segments,
                        const Matrix &twist)
{
    const Matrix matrix = denseCyclic(segments, twist);
    Eigen::SelfAdjointEigenSolver<Matrix> eigen(matrix);
    require(eigen.info() == Eigen::Success,
            "Independent full cyclic eigensolve succeeds");
    const double scale = matrix.cwiseAbs().rowwise().sum().maxCoeff();
    const double tolerance =
        64 * std::numeric_limits<double>::epsilon() * matrix.rows() * scale;
    DenseOracle result{0, {}, 1};
    for (double value: eigen.eigenvalues()) {
        if (std::abs(value) <= tolerance) {
            ++result.inertia.zero;
            continue;
        }
        if (value < 0)
            ++result.inertia.negative;
        else
            ++result.inertia.positive;
        result.logAbsNormalized += std::log(std::abs(value));
    }
    for (const auto &segment: segments)
        result.logAbsNormalized -= segment.logDetL;
    result.sign = result.inertia.zero           ? 0
                  : result.inertia.negative % 2 ? -1
                                                : 1;
    return result;
}
double oscillatorLogZ(double frequency, double total, int parity)
{
    const double x = frequency * total;
    if (parity == 1) return -.5 * x - std::log(-std::expm1(-x));
    return -.5 * x - std::log1p(std::exp(-x));
}
void compareDense(const std::vector<Segment> &segments, const Matrix &twist,
                  const std::string &label)
{
    const auto expected = denseOracle(segments, twist);
    const auto actual = traceDeterminant(segments, twist);
    require(actual.dimension ==
                static_cast<Eigen::Index>(segments.size()) * twist.rows(),
            label + ": total dimension");
    double duration = 0;
    for (const auto &segment: segments)
        duration += segment.duration;
    close(actual.duration, duration, 1e-14 * duration, label + ": duration");
    require(actual.inertia.positive == expected.inertia.positive &&
                actual.inertia.negative == expected.inertia.negative &&
                actual.inertia.zero == expected.inertia.zero,
            label + ": independent dense inertia");
    require(actual.logAbsNormalizedDet.has_value() &&
                actual.unresolvedSchurEigenvalues == 0,
            label + ": determinant is resolved");
    close(*actual.logAbsNormalizedDet, expected.logAbsNormalized, 2e-11,
          label + ": dense normalized log determinant");
    if (!expected.inertia.negative && !expected.inertia.zero)
        close(actual.logPositiveTrace(), -.5 * expected.logAbsNormalized, 1e-11,
              label + ": positive trace normalization");
    else
        throws<std::domain_error>([&] { actual.logPositiveTrace(); },
                                  label + ": indefinite real trace rejected");
}
void constantPhysicalOscillators()
{
    const double total = 1.7;
    const std::vector<std::vector<double>> partitions = {
        {total}, {.2, 1.5}, {.1, .3, .5, .8}};
    for (double frequency: {.4, 1.3, 7.})
        for (int parity: {1, -1}) {
            const double expected = oscillatorLogZ(frequency, total, parity);
            for (const auto &times: partitions) {
                const auto result = traceDeterminant(
                    constant(scalar(frequency * frequency), times),
                    scalar(parity));
                require(result.logAbsNormalizedDet.has_value() &&
                            result.inertia.negative == 0 &&
                            result.inertia.zero == 0,
                        "Constant physical oscillator is positive");
                close(result.logPositiveTrace(), expected, 3e-11,
                      "Exact harmonic parity trace is partition independent");
                require(result.inertia.positive == times.size(),
                        "Harmonic trace retains every integrated node");
            }
        }
    const Matrix q = rotation(.37);
    Vector curvatures(2);
    curvatures << 1.1 * 1.1, 2.3 * 2.3;
    Vector parity(2);
    parity << 1, -1;
    const Matrix h = q * curvatures.asDiagonal() * q.transpose(),
                 p = q * parity.asDiagonal() * q.transpose();
    const double expected =
        oscillatorLogZ(1.1, total, 1) + oscillatorLogZ(2.3, total, -1);
    require(std::abs(p(0, 1)) > .2,
            "Mixed-parity fixture is genuinely rotated");
    for (const auto &times: partitions)
        close(traceDeterminant(constant(h, times), p).logPositiveTrace(),
              expected, 3e-11,
              "Rotated mixed physical parities preserve normalization");
    for (const auto &fractions:
         std::vector<std::vector<double>>{{1.}, {.25, .75}, {.1, .2, .3, .4}}) {
        std::vector<double> times;
        for (double fraction: fractions)
            times.push_back(fraction * 1e12);
        close(traceDeterminant(constant(scalar(1e-24), times), scalar(1))
                  .logPositiveTrace(),
              oscillatorLogZ(1e-12, 1e12, 1), 3e-11,
              "Small physical units do not introduce a curvature floor");
    }
}
void freeAndGeneralOrthogonalTwists()
{
    const double total = 1.3, angle = .83;
    const Matrix p = rotation(angle);
    require((p * p - Matrix::Identity(2, 2)).norm() > .5,
            "Rotation fixture is not an involution");
    const std::vector<std::vector<double>> partitions = {
        {total}, {.3, 1.}, {.1, .2, .4, .6}};
    for (const auto &times: partitions) {
        close(traceDeterminant(constant(scalar(0), times), scalar(-1))
                  .logPositiveTrace(),
              -std::log(2.), 3e-11, "Free antiperiodic trace equals one half");
        close(traceDeterminant(constant(Matrix::Zero(2, 2), times), p)
                  .logPositiveTrace(),
              -std::log(2 * (1 - std::cos(angle))), 3e-11,
              "Free general rotation has reciprocal determinant normalization");
        close(traceDeterminant(
                  constant(.7 * .7 * Matrix::Identity(2, 2), times), p)
                  .logPositiveTrace(),
              -std::log(2 * (std::cosh(.7 * total) - std::cos(angle))), 3e-11,
              "Isotropic oscillator supports a non-involutory rotation");
    }
    const Matrix anisotropic = rotated(.4, 2.1, .2);
    require((anisotropic * p - p * anisotropic).norm() > .1,
            "Anisotropic constant fixture does not commute with the twist");
    const auto reference = denseOracle(constant(anisotropic, {total}), p);
    for (const auto &times: partitions)
        close(traceDeterminant(constant(anisotropic, times), p)
                  .logPositiveTrace(),
              -.5 * reference.logAbsNormalized, 3e-11,
              "Constant noncommuting twist obeys exact kernel composition");
}
void fullDenseCyclicAssembly()
{
    const Matrix p = rotation(.53);
    compareDense({exactSegment(rotated(.4, 1.7, .2), .7)}, p,
                 "One-segment endpoint self-coupling");
    compareDense({exactSegment(rotated(.4, 1.7, .2), .3),
                  exactSegment(rotated(.9, 2.3, 1.1), .5)},
                 p, "Two-segment first and last couplings add");
    std::vector<Segment> four = {exactSegment(rotated(.4, 1.7, .2), .2),
                                 exactSegment(rotated(.9, 2.3, 1.1), .4),
                                 exactSegment(rotated(.6, 1.3, -.6), .3),
                                 exactSegment(rotated(1.1, 2.8, .7), .5)};
    require((four[0].L * four[1].L - four[1].L * four[0].L).norm() > 1e-4,
            "Dense oracle fixture has noncommuting segment couplings");
    compareDense(four, p, "Four-segment noncommuting cyclic action");
    Vector parity(2);
    parity << 1, -1;
    const Matrix q = rotation(.43);
    compareDense(four, q * parity.asDiagonal() * q.transpose(),
                 "Mixed-parity noncommuting cyclic action");
}
void signedAndUnresolvedCases()
{
    for (int n: {1, 2, 4}) {
        const auto result = traceDeterminant(
            constant(scalar(0), std::vector<double>(n, 1.)), scalar(1));
        require(!result.logAbsNormalizedDet.has_value() &&
                    result.unresolvedSchurEigenvalues == 1,
                "Free periodic determinant is unresolved, not mode-deleted");
        require(result.inertia.zero == 1 &&
                    result.inertia.positive == static_cast<size_t>(n - 1) &&
                    !result.inertia.negative,
                "Free periodic arithmetic null count retains interior positive "
                "directions");
        throws<std::domain_error>([&] { result.logPositiveTrace(); },
                                  "Divergent free periodic trace rejected");
    }
    compareDense(constant(scalar(-.25), {.5}), scalar(1),
                 "One negative full Gaussian direction");
    Matrix negative = Matrix::Zero(2, 2);
    negative(0, 0) = -.25;
    negative(1, 1) = -.49;
    const auto even =
        traceDeterminant(constant(negative, {.5}), Matrix::Identity(2, 2));
    require(
        even.logAbsNormalizedDet.has_value() && even.inertia.negative == 2 &&
            even.inertia.zero == 0,
        "Two negative directions retain a resolved positive-sign determinant");
    throws<std::domain_error>(
        [&] { even.logPositiveTrace(); },
        "Positive determinant does not make an indefinite Gaussian integrable");
    const double nu = std::numbers::pi / 2;
    const auto representation = constant(scalar(-nu * nu), {1., 1., 1.});
    require(denseOracle(representation, scalar(-1)).inertia.zero == 0,
            "Singular open pivot fixture has nonsingular full cyclic matrix");
    throws<SingularBlockPivot>(
        [&] { traceDeterminant(representation, scalar(-1)); },
        "Unpivoted representation failure is not a global zero-mode decision");
}
void malformedAndHighFrequency()
{
    const auto segments = constant(Matrix::Identity(2, 2), {.3, .7});
    throws<std::invalid_argument>(
        [&] { traceDeterminant(segments, 2 * Matrix::Identity(2, 2)); },
        "Nonorthogonal twist rejected");
    throws<std::invalid_argument>(
        [&] { traceDeterminant(segments, Matrix::Identity(3, 3)); },
        "Twist dimension mismatch rejected");
    Matrix nan = Matrix::Identity(2, 2);
    nan(0, 1) = std::numeric_limits<double>::quiet_NaN();
    throws<std::invalid_argument>([&] { traceDeterminant(segments, nan); },
                                  "Nonfinite twist rejected");
    throws<std::invalid_argument>([] { traceDeterminant({}, scalar(1)); },
                                  "Empty segment sequence rejected");
    throws<std::domain_error>(
        [] {
            traceDeterminant(constant(scalar(-1), {std::numbers::pi}),
                             scalar(-1));
        },
        "Local segment caustic cannot be repaired by a twist");
    for (int parity: {1, -1})
        for (const auto &times:
             std::vector<std::vector<double>>{{2.}, {.5, .5, .5, .5}}) {
            const auto bridges = constant(scalar(1e6), times);
            if (times.size() == 1)
                require(
                    bridges.front().L(0, 0) == 0,
                    "High-frequency fixture underflows L in ordinary storage");
            close(traceDeterminant(bridges, scalar(parity)).logPositiveTrace(),
                  oscillatorLogZ(1000, 2, parity), 2e-10,
                  "High-frequency trace retains finite logarithmic "
                  "normalization");
        }
}
}  // namespace

int main()
{
    try {
        constantPhysicalOscillators();
        freeAndGeneralOrthogonalTwists();
        fullDenseCyclicAssembly();
        signedAndUnresolvedCases();
        malformedAndHighFrequency();
        std::cout << checks
                  << " independent finite-temperature twisted Gaussian trace "
                     "checks passed; no physical splitting claim\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Twisted Gaussian trace check failed: " << error.what()
                  << '\n';
        return 1;
    }
}
