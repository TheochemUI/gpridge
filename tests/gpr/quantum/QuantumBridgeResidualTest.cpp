// SPDX-License-Identifier: MIT
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpr/quantum/QuantumBridgeResidual.h"

using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
using Options = quantumbridge::BridgeResidualOptions;
using Result = quantumbridge::BridgeResidualResult;

namespace {
struct Case {
    Vector frequencies;
    Vector left;
    Vector right;
    double hbar = .9;
    double duration = 2.3;
    std::vector<quantumbridge::PolynomialTerm> terms;
};
struct Checks {
    std::size_t count = 0;
    std::vector<std::pair<std::string, double>> metrics;
};
void verify(Checks& checks, bool condition, const char* message)
{
    ++checks.count;
    if (!condition) throw std::runtime_error(message);
}
void near(Checks& checks, const char* label, double error, double tolerance)
{
    checks.metrics.emplace_back(label, error);
    verify(checks, std::isfinite(error) && error <= tolerance, label);
}
void addTerm(Case& c, long double coefficient, unsigned p, unsigned q)
{
    quantumbridge::PolynomialTerm term;
    term.coefficient = coefficient;
    term.powers.resize(2);
    term.powers[0] = p;
    term.powers[1] = q;
    c.terms.push_back(term);
}
Case example()
{
    Case c;
    c.frequencies.resize(2);
    c.frequencies[0] = .8;
    c.frequencies[1] = 1.7;
    c.left.resize(2);
    c.left[0] = .7;
    c.left[1] = -.4;
    c.right.resize(2);
    c.right[0] = -.25;
    c.right[1] = .6;
    addTerm(c, .17L, 2, 1);
    addTerm(c, -.11L, 1, 2);
    addTerm(c, .09L, 3, 1);
    addTerm(c, .13L, 2, 2);
    addTerm(c, .07L, 1, 3);
    addTerm(c, .05L, 3, 0);
    addTerm(c, .08L, 0, 4);
    // Young's inequality bounds the quartic part below by
    // .035*x^4+.005*y^4+.13*x^2*y^2; the cubic residual can have either sign.
    addTerm(c, .12L, 4, 0);
    return c;
}
Options accurate(bool force)
{
    Options options;
    options.absoluteTolerance = 1e-12L;
    options.relativeTolerance = 1e-12L;
    options.forceQuadrature = force;
    return options;
}
Vector endpoints(const Case& c)
{
    Vector z(4);
    z.head(2) = c.left;
    z.tail(2) = c.right;
    return z;
}
Result evaluate(const Case& c, const Vector& z, double duration,
                const Options& options)
{
    const Vector left = z.head(2), right = z.tail(2);
    const auto result = quantumbridge::integrateQuantumBridgeResidual(
        c.frequencies, c.hbar, duration, left, right, c.terms, options);
    if (!result.integrationConverged)
        throw std::runtime_error("A scalar bridge oracle is unresolved");
    return result;
}
double relative(long double a, long double b)
{
    return double(std::abs(a - b) / (1.L + std::abs(a)));
}
void compareCumulants(const Result& a, const Result& b, Checks& checks)
{
    near(checks, "analytic_GK_full", relative(a.firstCumulant, b.firstCumulant),
         5e-10);
    near(checks, "analytic_GK_reference",
         relative(a.referenceFirstCumulant, b.referenceFirstCumulant), 5e-10);
    near(checks, "analytic_GK_excess",
         relative(a.excessFirstCumulant, b.excessFirstCumulant), 5e-10);
}
void compareTimeOutputs(const Result& a, const Result& b, Checks& checks)
{
    near(checks, "analytic_GK_duration",
         relative(a.durationDerivative, b.durationDerivative), 5e-10);
    near(checks, "analytic_GK_reference_duration",
         relative(a.referenceDurationDerivative, b.referenceDurationDerivative),
         5e-10);
    near(checks, "analytic_GK_excess_duration",
         relative(a.excessDurationDerivative, b.excessDurationDerivative),
         5e-10);
}
void compareSpatialMethods(const Result& a, const Result& b, Checks& checks)
{
    near(checks, "analytic_GK_gradient",
         (a.endpointGradient - b.endpointGradient).cwiseAbs().maxCoeff() /
             (1. + a.endpointGradient.cwiseAbs().maxCoeff()),
         5e-10);
    near(checks, "analytic_GK_Hessian",
         (a.endpointHessian - b.endpointHessian).cwiseAbs().maxCoeff() /
             (1. + a.endpointHessian.cwiseAbs().maxCoeff()),
         5e-10);
}
void checkHessianBlocks(const Result& a, Checks& checks)
{
    near(checks, "total_Hessian_symmetry",
         (a.endpointHessian - a.endpointHessian.transpose()).norm(), 1e-12);
    const Matrix lr = a.endpointHessian.block(0, 2, 2, 2);
    const Matrix rl = a.endpointHessian.block(2, 0, 2, 2);
    near(checks, "opposite_cross_block_transpose", (lr - rl.transpose()).norm(),
         1e-12);
    const double skew = (lr - lr.transpose()).norm();
    checks.metrics.emplace_back("mixed_LR_nonsymmetry", skew);
    verify(checks, skew > 1e-6,
           "The unequal-endpoint mixed left/right block was incorrectly "
           "symmetrized");
}
struct DifferenceJet {
    Vector gradient;
    Matrix hessian;
};
long double excessAt(const Case& c, const Vector& z)
{
    return evaluate(c, z, c.duration, accurate(false)).excessFirstCumulant;
}
void diagonalDifference(const Case& c, const Vector& z, long double f0,
                        Eigen::Index i, DifferenceJet& result)
{
    const double hi = 2e-4 * (1. + std::abs(z[i]));
    Vector plus = z;
    Vector minus = z;
    plus[i] += hi;
    minus[i] -= hi;
    const long double fp = excessAt(c, plus);
    const long double fm = excessAt(c, minus);
    result.gradient[i] = double((fp - fm) / (2.L * hi));
    result.hessian(i, i) = double((fp - 2.L * f0 + fm) / (hi * hi));
}
double mixedDifference(const Case& c, const Vector& z, Eigen::Index i,
                       Eigen::Index j)
{
    const double hi = 2e-4 * (1. + std::abs(z[i]));
    const double hj = 2e-4 * (1. + std::abs(z[j]));
    Vector pp = z;
    Vector pm = z;
    Vector mp = z;
    Vector mm = z;
    pp[i] += hi;
    pp[j] += hj;
    pm[i] += hi;
    pm[j] -= hj;
    mp[i] -= hi;
    mp[j] += hj;
    mm[i] -= hi;
    mm[j] -= hj;
    const long double fpp = excessAt(c, pp);
    const long double fpm = excessAt(c, pm);
    const long double fmp = excessAt(c, mp);
    const long double fmm = excessAt(c, mm);
    return double((fpp - fpm - fmp + fmm) / (4.L * hi * hj));
}
DifferenceJet finiteDifferenceJet(const Case& c)
{
    const Vector z = endpoints(c);
    const long double f0 = excessAt(c, z);
    DifferenceJet result;
    result.gradient.resize(4);
    result.hessian.resize(4, 4);
    for (Eigen::Index i = 0; i < 4; ++i) {
        diagonalDifference(c, z, f0, i, result);
        for (Eigen::Index j = 0; j < i; ++j)
            result.hessian(i, j) = result.hessian(j, i) =
                mixedDifference(c, z, i, j);
    }
    return result;
}
void compareJet(const Case& c, Checks& checks)
{
    const Vector z = endpoints(c);
    const auto a = evaluate(c, z, c.duration, accurate(false));
    const auto fd = finiteDifferenceJet(c);
    near(checks, "scalar_FD_gradient",
         (a.endpointGradient - fd.gradient).cwiseAbs().maxCoeff(), 3e-7);
    near(checks, "scalar_FD_Hessian",
         (a.endpointHessian - fd.hessian).cwiseAbs().maxCoeff(), 2e-6);
}
void compareTimeDerivative(const Case& c, Checks& checks)
{
    const Vector z = endpoints(c);
    const auto a = evaluate(c, z, c.duration, accurate(false));
    const double dt = 2e-4 * (1. + c.duration);
    const auto plus = evaluate(c, z, c.duration + dt, accurate(false));
    const auto minus = evaluate(c, z, c.duration - dt, accurate(false));
    near(checks, "fixed_endpoint_FD_duration",
         relative(a.durationDerivative,
                  (plus.firstCumulant - minus.firstCumulant) / (2.L * dt)),
         3e-7);
    near(checks, "fixed_endpoint_FD_reference_duration",
         relative(a.referenceDurationDerivative,
                  (plus.referenceFirstCumulant - minus.referenceFirstCumulant) /
                      (2.L * dt)),
         3e-7);
    near(checks, "fixed_endpoint_FD_excess_duration",
         relative(a.excessDurationDerivative,
                  (plus.excessFirstCumulant - minus.excessFirstCumulant) /
                      (2.L * dt)),
         3e-7);
}
long double normalMoment(unsigned power, long double mean, long double variance)
{
    long double previous = 1.L, current = mean;
    if (power == 0) return previous;
    for (unsigned n = 2; n <= power; ++n) {
        const long double next = mean * current + (n - 1) * variance * previous;
        previous = current;
        current = next;
    }
    return current;
}
std::array<long double, 3> independentIntegrand(const Case& c,
                                                long double duration,
                                                long double time)
{
    std::array<long double, 3> result;
    result.fill(0.L);
    for (const auto& term: c.terms) {
        long double full = term.coefficient, reference = term.coefficient;
        for (Eigen::Index i = 0; i < 2; ++i) {
            const long double w = c.frequencies[i];
            const long double denominator = std::sinh(w * duration);
            const long double left = std::sinh(w * (duration - time));
            const long double right = std::sinh(w * time);
            const long double mean =
                (left * c.left[i] + right * c.right[i]) / denominator;
            const long double covariance =
                c.hbar * left * right / (w * denominator);
            full *= normalMoment(term.powers[i], mean, covariance);
            reference *= normalMoment(term.powers[i], 0.L, covariance);
        }
        result[0] += full;
        result[1] += reference;
        result[2] += full - reference;
    }
    return result;
}
std::array<long double, 3> independentSimpson(const Case& c,
                                              long double duration,
                                              unsigned intervals)
{
    std::array<long double, 3> result;
    result.fill(0.L);
    for (unsigned i = 0; i <= intervals; ++i) {
        const auto point =
            independentIntegrand(c, duration, duration * i / intervals);
        const unsigned weight =
            (i == 0 || i == intervals) ? 1 : (i % 2 ? 4 : 2);
        for (std::size_t j = 0; j < result.size(); ++j)
            result[j] += weight * point[j];
    }
    for (auto& value: result)
        value *= duration / (3.L * intervals);
    return result;
}
void shortDuration(const Case& c, Checks& checks)
{
    const double duration = .12;
    const auto value = evaluate(c, endpoints(c), duration, accurate(false));
    verify(checks, !value.analytic,
           "Short duration did not exercise quadrature");
    const auto coarse = independentSimpson(c, duration, 1024);
    const auto fine = independentSimpson(c, duration, 2048);
    for (std::size_t i = 0; i < fine.size(); ++i)
        near(checks, "independent_Simpson_convergence",
             relative(fine[i], coarse[i]), 1e-10);
    near(checks, "short_GK_full", relative(fine[0], value.firstCumulant),
         5e-10);
    near(checks, "short_GK_reference",
         relative(fine[1], value.referenceFirstCumulant), 5e-10);
    near(checks, "short_GK_mixed_excess",
         relative(fine[2], value.excessFirstCumulant), 5e-10);
}
void longDuration(const Case& c, Checks& checks)
{
    const double duration = 45. / c.frequencies.minCoeff();
    const auto value = evaluate(c, endpoints(c), duration, accurate(false));
    verify(checks, value.analytic,
           "Long duration did not exercise analytic integration");
    long double bulk = 0.L;
    for (const auto& term: c.terms) {
        long double expected = term.coefficient;
        for (Eigen::Index i = 0; i < 2; ++i)
            expected *= normalMoment(term.powers[i], 0.L,
                                     c.hbar / (2.L * c.frequencies[i]));
        bulk += expected;
    }
    near(checks, "long_reference_bulk_energy",
         relative(bulk, value.referenceDurationDerivative), 5e-10);
    near(checks, "long_full_bulk_energy",
         relative(bulk, value.durationDerivative), 5e-10);
    near(checks, "long_excess_bulk_cancellation",
         double(std::abs(value.excessDurationDerivative)), 5e-10);
    near(checks, "long_cumulant_decomposition",
         relative(value.firstCumulant,
                  value.referenceFirstCumulant + value.excessFirstCumulant),
         5e-12);
}
Matrix oscillatorCoordinate(const Case& c, unsigned mode, Eigen::Index basis)
{
    const Eigen::Index total = basis * basis;
    Matrix result = Matrix::Zero(total, total);
    for (Eigen::Index i = 0; i < basis; ++i) {
        for (Eigen::Index j = 0; j < basis; ++j) {
            const Eigen::Index n = mode == 0 ? i : j;
            if (n + 1 == basis) continue;
            const Eigen::Index source = i * basis + j;
            const Eigen::Index target =
                mode == 0 ? (i + 1) * basis + j : i * basis + j + 1;
            const double element =
                std::sqrt(c.hbar * double(n + 1) / (2. * c.frequencies[mode]));
            result(source, target) = result(target, source) = element;
        }
    }
    return result;
}
Matrix polynomialOperator(const Case& c,
                          const std::array<Matrix, 2>& coordinate)
{
    const Eigen::Index total = coordinate[0].rows();
    Matrix residual = Matrix::Zero(total, total);
    for (const auto& term: c.terms) {
        Matrix product = Matrix::Identity(total, total);
        for (unsigned mode = 0; mode < 2; ++mode)
            for (unsigned power = 0; power < term.powers[mode]; ++power)
                product = (product * coordinate[mode]).eval();
        residual += double(term.coefficient) * product;
    }
    return residual;
}
Vector rayleighCorrection(const Case& c, const Matrix& residual,
                          Eigen::Index basis)
{
    const Eigen::Index total = basis * basis;
    Vector correction = Vector::Zero(total);
    for (Eigen::Index n = 1; n < total; ++n) {
        const Eigen::Index i = n / basis;
        const Eigen::Index j = n % basis;
        correction[n] =
            -residual(n, 0) /
            (c.hbar * (i * c.frequencies[0] + j * c.frequencies[1]));
    }
    return correction;
}
void groundMoments(const Case& c, Checks& checks)
{
    const Eigen::Index basis = 6;
    std::array<Matrix, 2> coordinate;
    coordinate[0] = oscillatorCoordinate(c, 0, basis);
    coordinate[1] = oscillatorCoordinate(c, 1, basis);
    const Matrix residual = polynomialOperator(c, coordinate);
    const Vector correction = rayleighCorrection(c, residual, basis);
    const auto value = quantumbridge::firstOrderGroundStateMoments(
        c.frequencies, c.hbar, c.terms);
    Vector expectedMean(2);
    Matrix expectedCovariance(2, 2);
    Matrix reference = Matrix::Zero(2, 2);
    for (Eigen::Index i = 0; i < 2; ++i) {
        expectedMean[i] = 2. * correction.dot(coordinate[i].col(0));
        reference(i, i) = c.hbar / (2. * c.frequencies[i]);
        for (Eigen::Index j = 0; j < 2; ++j) {
            const Matrix product = coordinate[i] * coordinate[j];
            expectedCovariance(i, j) = 2. * correction.dot(product.col(0));
        }
    }
    near(checks, "Rayleigh_reference_covariance",
         (value.referenceCovariance - reference).norm(), 1e-12);
    near(checks, "Rayleigh_ground_mean",
         (value.meanCorrection - expectedMean).norm(), 1e-12);
    near(checks, "Rayleigh_ground_covariance",
         (value.covarianceCorrection - expectedCovariance).norm(), 1e-12);
    verify(checks, std::abs(expectedCovariance(0, 1)) > 1e-6,
           "Mixed first-order physical covariance was not exercised");
}
void printMetrics(const Checks& checks)
{
    std::cout << std::setprecision(17);
    for (const auto& metric: checks.metrics)
        std::cout << metric.first << " = " << metric.second << '\n';
    std::cout << "checks = " << checks.count << '\n';
}
void runChecks(Checks& checks)
{
    const Case c = example();
    const Vector z = endpoints(c);
    const auto a = evaluate(c, z, c.duration, accurate(false));
    const auto b = evaluate(c, z, c.duration, accurate(true));
    verify(checks, a.analytic && !b.analytic,
           "Analytic and forced quadrature branches were not both exercised");
    compareCumulants(a, b, checks);
    compareTimeOutputs(a, b, checks);
    compareSpatialMethods(a, b, checks);
    checkHessianBlocks(a, checks);
    compareJet(c, checks);
    compareTimeDerivative(c, checks);
    shortDuration(c, checks);
    longDuration(c, checks);
    groundMoments(c, checks);
}
}  // namespace

int main()
{
    Checks checks;
    try {
        runChecks(checks);
        printMetrics(checks);
        return 0;
    } catch (const std::exception& error) {
        printMetrics(checks);
        std::cerr << error.what() << '\n';
        return 1;
    }
}
