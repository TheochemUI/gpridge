// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench/quantum/PathHessianResidualGP.h"

using namespace gpr::quantum::bench;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
namespace {
int checks = 0;
void check(bool value, const std::string& message)
{
    ++checks;
    if (!value) throw std::runtime_error(message);
}
void close(double actual, double expected, double tolerance,
           const std::string& message)
{
    check(std::isfinite(actual) && std::isfinite(expected) &&
              std::abs(actual - expected) <=
                  tolerance *
                      std::max({1., std::abs(actual), std::abs(expected)}),
          message);
}

double independentPeriodizedMatern32(double a, double b, double length)
{
    const double alpha = std::sqrt(3.) / length;
    const double delta = std::remainder(a - b, 1.);
    const auto term = [alpha](double distance) {
        const double scaled = alpha * std::abs(distance);
        return (1. + scaled) * std::exp(-scaled);
    };
    double numerator = term(delta), denominator = 1.;
    std::size_t cutoff = 0;
    for (;;) {
        // Each omitted image lies at least cutoff + 1/2 periods away.
        // Monotonicity bounds the tail by its first term plus its integral.
        const double first = double(cutoff) + .5;
        const double tailBound = 2. * std::exp(-alpha * first) *
                                 (1. + alpha * first + first + 2. / alpha);
        if (tailBound <= 1e-15) return numerator / denominator;
        ++cutoff;
        if (cutoff > 100000)
            throw std::runtime_error(
                "Independent image sum did not reach its tail bound");
        numerator +=
            term(delta + double(cutoff)) + term(delta - double(cutoff));
        denominator += 2. * term(double(cutoff));
    }
}

double independentKernel(double a, double b, double length,
                         PeriodicHessianKernel family)
{
    if (family == PeriodicHessianKernel::PeriodizedMatern32)
        return independentPeriodizedMatern32(a, b, length);
    const Eigen::Vector2d first(std::cos(2 * std::numbers::pi * a),
                                std::sin(2 * std::numbers::pi * a));
    const Eigen::Vector2d second(std::cos(2 * std::numbers::pi * b),
                                 std::sin(2 * std::numbers::pi * b));
    const double distance = (first - second).norm() / length;
    if (family == PeriodicHessianKernel::SquaredExponential)
        return std::exp(-.5 * distance * distance);
    const double scaled = std::sqrt(3.) * distance;
    return (1 + scaled) * std::exp(-scaled);
}

struct DenseFit {
    double length{};
    double score = std::numeric_limits<double>::infinity();
    std::vector<Matrix> prediction;
};
DenseFit directLeaveOneOutFit(const std::vector<double>& phase,
                              const std::vector<Matrix>& native,
                              const std::vector<Matrix>& baseline,
                              const std::vector<std::size_t>& sites,
                              double noise, PeriodicHessianKernel family)
{
    const Eigen::Index count = sites.size(), dimension = native.front().rows();
    Matrix observations(count, dimension * dimension);
    for (Eigen::Index i = 0; i < count; ++i)
        for (Eigen::Index row = 0; row < dimension; ++row)
            for (Eigen::Index column = 0; column < dimension; ++column)
                observations(i, row * dimension + column) =
                    native[sites[i]](row, column) -
                    baseline[sites[i]](row, column);
    DenseFit best;
    for (double length: {.04, .055, .075, .10, .14, .20, .28, .40, .58}) {
        Matrix covariance(count, count);
        for (Eigen::Index i = 0; i < count; ++i)
            for (Eigen::Index j = 0; j < count; ++j)
                covariance(i, j) = independentKernel(
                    phase[sites[i]], phase[sites[j]], length, family);
        covariance.diagonal().array() += noise;
        double score = 0.;
        for (Eigen::Index held = 0; held < count; ++held) {
            Matrix reduced(count - 1, count - 1);
            Matrix values(count - 1, observations.cols());
            Vector toHeld(count - 1);
            Eigen::Index row = 0;
            for (Eigen::Index i = 0; i < count; ++i) {
                if (i == held) continue;
                values.row(row) = observations.row(i);
                toHeld[row] = covariance(held, i);
                Eigen::Index column = 0;
                for (Eigen::Index j = 0; j < count; ++j) {
                    if (j == held) continue;
                    reduced(row, column++) = covariance(i, j);
                }
                ++row;
            }
            const Matrix alpha = reduced.fullPivLu().solve(values);
            const Eigen::RowVectorXd error =
                observations.row(held) - toHeld.transpose() * alpha;
            score += error.squaredNorm();
        }
        if (score >= best.score) continue;
        best.length = length;
        best.score = score;
        const Matrix alpha = covariance.fullPivLu().solve(observations);
        best.prediction = baseline;
        for (std::size_t i = 0; i < phase.size(); ++i) {
            Eigen::RowVectorXd weights(count);
            for (Eigen::Index j = 0; j < count; ++j)
                weights[j] = independentKernel(phase[i], phase[sites[j]],
                                               length, family);
            const Eigen::RowVectorXd correction = weights * alpha;
            for (Eigen::Index row = 0; row < dimension; ++row)
                for (Eigen::Index column = 0; column < dimension; ++column)
                    best.prediction[i](row, column) +=
                        correction[row * dimension + column];
        }
    }
    return best;
}

void checkAcquisition(PeriodicHessianKernel family)
{
    const std::vector<double> phase = {0., .04, .19, .37, .54, .73, .91};
    const std::vector<std::size_t> selected = {0, 3, 5};
    const Eigen::Index n = phase.size(), m = selected.size();
    const double length = .42, noise = 1e-6;
    Vector influence(n);
    influence << .4, -.7, 1.1, .2, -1.3, .8, .6;
    std::vector<Matrix> gradients(n, Matrix::Zero(1, 1));
    std::vector<Matrix> residuals(n, Matrix::Zero(1, 1));
    for (Eigen::Index i = 0; i < n; ++i)
        gradients[i](0, 0) = influence[i];
    residuals[0](0, 0) = .8;
    residuals[3](0, 0) = -1.3;
    residuals[5](0, 0) = .4;

    Matrix prior(n, n), observed(m, m), cross(n, m);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            prior(i, j) = independentKernel(phase[i], phase[j], length, family);
    for (Eigen::Index i = 0; i < m; ++i) {
        for (Eigen::Index j = 0; j < m; ++j)
            observed(i, j) = prior(selected[i], selected[j]);
        cross.col(i) = prior.col(selected[i]);
    }
    observed.diagonal().array() += noise;
    const Matrix posterior =
        prior - cross * observed.fullPivLu().solve(cross.transpose());
    const Vector response = posterior * influence;
    double outputVariance = 0.;
    for (auto site: selected)
        outputVariance += residuals[site](0, 0) * residuals[site](0, 0);
    outputVariance /= double(m);
    const double expectedVariance = outputVariance * influence.dot(response);
    std::size_t expectedSite = phase.size();
    double expectedScore = -1.;
    for (std::size_t site = 0; site < phase.size(); ++site) {
        if (std::find(selected.begin(), selected.end(), site) != selected.end())
            continue;
        const double score = outputVariance * response[site] * response[site] /
                             (posterior(site, site) + noise);
        if (score > expectedScore) {
            expectedScore = score;
            expectedSite = site;
        }
    }
    double variance = -1., score = -1.;
    const auto site = selectNextRateWeightedHessianSite(
        phase, gradients, residuals, selected, length, 0., noise, &variance,
        &score, family);
    check(
        site == expectedSite,
        "Acquisition must maximize dense conditional rate variance reduction");
    close(variance, expectedVariance, 2e-11,
          "Acquisition variance must match independent Gaussian conditioning");
    close(score, expectedScore, 2e-11,
          "Acquisition score must match independent Gaussian conditioning");
    if (family == PeriodicHessianKernel::SquaredExponential) {
        double defaultVariance = -1., defaultScore = -1.;
        const auto defaultSite = selectNextRateWeightedHessianSite(
            phase, gradients, residuals, selected, length, 0., noise,
            &defaultVariance, &defaultScore);
        check(defaultSite == site && defaultVariance == variance &&
                  defaultScore == score,
              "Default acquisition must preserve squared-exponential behavior");
    }
}
void checkPeriodizedCovariance(const std::vector<double>& phases)
{
    constexpr auto family = PeriodicHessianKernel::PeriodizedMatern32;
    for (double length: {.04, .2, 1.5, 100.}) {
        Matrix covariance(phases.size(), phases.size());
        for (std::size_t i = 0; i < phases.size(); ++i)
            for (std::size_t j = 0; j < phases.size(); ++j) {
                const double value =
                    periodicHessianKernel(phases[i], phases[j], length, family);
                covariance(i, j) = value;
                close(
                    value,
                    independentPeriodizedMatern32(phases[i], phases[j], length),
                    2e-13,
                    "Closed covariance must match the bounded independent "
                    "image sum");
                close(value,
                      periodicHessianKernel(phases[i] + 3., phases[j] - 2.,
                                            length, family),
                      2e-13,
                      "Periodized covariance must be periodic in each phase");
            }
        close((covariance - covariance.transpose()).norm(), 0., 1e-13,
              "Periodized covariance must be symmetric");
        Eigen::SelfAdjointEigenSolver<Matrix> spectrum(covariance);
        check(spectrum.info() == Eigen::Success &&
                  spectrum.eigenvalues().minCoeff() >= -2e-12,
              "Periodized covariance must be positive semidefinite");
    }
    checkAcquisition(family);
    const double tiny = std::numeric_limits<double>::denorm_min();
    check(periodicHessianKernel(.25, .25, tiny, family) == 1. &&
              periodicHessianKernel(.25, .5, tiny, family) == 0.,
          "Overflowing inverse length must retain the independent-site limit");
    const double largest = std::numeric_limits<double>::max();
    close(
        periodicHessianKernel(largest, -largest, .2, family), 1., 1e-14,
        "Finite phase reduction must support an overflowing phase difference");
    for (auto candidate: {PeriodicHessianKernel::SquaredExponential,
                          PeriodicHessianKernel::Matern32,
                          PeriodicHessianKernel::PeriodizedMatern32})
        for (double invalid: {std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
            bool firstRejected = false, secondRejected = false;
            try {
                (void)periodicHessianKernel(invalid, .25, .2, candidate);
            } catch (const std::invalid_argument&) {
                firstRejected = true;
            }
            try {
                (void)periodicHessianKernel(.25, invalid, .2, candidate);
            } catch (const std::invalid_argument&) {
                secondRejected = true;
            }
            check(firstRejected && secondRejected,
                  "Every covariance must reject nonfinite phase inputs");
        }
}
}  // namespace

int main()
{
    try {
        const std::vector<double> phases = {-.91, -.37, 0.,  .071,
                                            .239, .501, .88, 1.13};
        for (auto family: {PeriodicHessianKernel::SquaredExponential,
                           PeriodicHessianKernel::Matern32}) {
            for (double length: {.04, .2, 1.5, 100.}) {
                Matrix covariance(phases.size(), phases.size());
                for (std::size_t i = 0; i < phases.size(); ++i)
                    for (std::size_t j = 0; j < phases.size(); ++j) {
                        const double value = periodicHessianKernel(
                            phases[i], phases[j], length, family);
                        covariance(i, j) = value;
                        close(value,
                              independentKernel(phases[i], phases[j], length,
                                                family),
                              2e-13,
                              "Kernel must equal the unit-circle pullback");
                        close(
                            value,
                            periodicHessianKernel(
                                phases[i] + 3., phases[j] - 2., length, family),
                            2e-13, "Kernel must be periodic in each phase");
                    }
                close((covariance - covariance.transpose()).norm(), 0., 1e-13,
                      "Covariance must be symmetric");
                Eigen::SelfAdjointEigenSolver<Matrix> spectrum(covariance);
                check(spectrum.info() == Eigen::Success &&
                          spectrum.eigenvalues().minCoeff() >= -2e-12,
                      "Periodic covariance must be positive semidefinite");
            }
            checkAcquisition(family);
        }
        checkPeriodizedCovariance(phases);
        for (double a: phases)
            for (double b: phases) {
                const double sine = std::sin(std::numbers::pi * (a - b));
                check(periodicHessianKernel(a, b, .37) ==
                          std::exp(-2. * sine * sine / (.37 * .37)),
                      "Three-argument kernel must preserve its exact formula");
            }

        constexpr std::size_t n = 24;
        std::vector<Vector> path;
        std::vector<Matrix> native, baseline;
        const Vector masses = Vector::Ones(2);
        for (std::size_t i = 0; i < n; ++i) {
            const double angle = 2 * std::numbers::pi * double(i) / double(n);
            Vector point(2);
            point << std::cos(angle), std::sin(angle);
            path.push_back(point);
            Matrix base = Matrix::Zero(2, 2);
            base.diagonal() << 3., 4.;
            Matrix residual(2, 2);
            residual << .4 + .3 * std::cos(angle), .2 * std::sin(2 * angle),
                .2 * std::sin(2 * angle), -.1 + .15 * std::sin(angle);
            baseline.push_back(base);
            native.push_back(base + residual);
        }
        const auto phase = periodicMassArclengthPhase(path, masses);
        const std::vector<std::size_t> sites = {0, 3, 7, 12, 17, 21};
        const double noise = 1e-10;
        for (auto family: {PeriodicHessianKernel::SquaredExponential,
                           PeriodicHessianKernel::Matern32,
                           PeriodicHessianKernel::PeriodizedMatern32}) {
            const auto fit =
                fitPeriodicHessianResiduals(path, masses, native, baseline,
                                            sites.size(), noise, sites, family);
            const auto expected = directLeaveOneOutFit(phase, native, baseline,
                                                       sites, noise, family);
            check(fit.trainingIndices == sites &&
                      fit.lengthScale == expected.length,
                  "Length selection must use the selected covariance and "
                  "direct leave-one-out score");
            double referenceNorm = 0.;
            for (auto site: sites)
                referenceNorm += native[site].squaredNorm();
            close(fit.leaveOneOutRelativeRms,
                  std::sqrt(expected.score / referenceNorm), 2e-10,
                  "Reported leave-one-out score must match independent refits");
            for (std::size_t i = 0; i < n; ++i)
                check(
                    (fit.prediction[i] - expected.prediction[i]).norm() < 2e-9,
                    "Predicted Hessians must match independent dense "
                    "regression");
            for (auto site: sites)
                check((fit.prediction[site] - native[site]).norm() < 2e-7,
                      "Measured Hessians must be interpolated at small "
                      "diagonal noise");
            if (family == PeriodicHessianKernel::SquaredExponential) {
                const auto defaultFit = fitPeriodicHessianResiduals(
                    path, masses, native, baseline, sites.size(), noise, sites);
                check(
                    defaultFit.lengthScale == fit.lengthScale &&
                        defaultFit.leaveOneOutRelativeRms ==
                            fit.leaveOneOutRelativeRms,
                    "Default fitting must retain squared-exponential scoring");
                for (std::size_t i = 0; i < n; ++i)
                    check(
                        (defaultFit.prediction[i] - fit.prediction[i]).norm() ==
                            0.,
                        "Default fitting must retain squared-exponential "
                        "predictions");
            }
        }
        std::cout << checks
                  << " periodic covariance, independent conditioning, "
                     "interpolation and compatibility checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
