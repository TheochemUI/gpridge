// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "gpr/bo/MaternMixture.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpr::bo {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void requireHalfInteger(double nu)
{
    if (nu != 1.5 && nu != 2.5) {
        throw std::invalid_argument(
            "the Matern scale mixture is implemented for nu = 3/2 and 5/2");
    }
}

double gammaOfNu(double nu)
{
    // Gamma(3/2) = sqrt(pi)/2, Gamma(5/2) = 3 sqrt(pi)/4.
    return nu == 1.5 ? 0.5 * std::sqrt(kPi) : 0.75 * std::sqrt(kPi);
}

/// Step of the trapezoid rule that makes the aliasing bound
/// 2 cos(d)^(-nu) / (exp(2 pi d / h) - 1) equal to `part`, for the strip
/// half-width d that gives the largest step.
void stepForAliasing(double nu, double part, double& step, double& width)
{
    const auto step_at = [&](double d) {
        return 2.0 * kPi * d /
               std::log1p(2.0 * std::pow(std::cos(d), -nu) / part);
    };
    const double golden = 0.5 * (std::sqrt(5.0) - 1.0);
    double lo = 0.0;
    double hi = 0.5 * kPi;
    double a = hi - golden * (hi - lo);
    double b = lo + golden * (hi - lo);
    double fa = step_at(a);
    double fb = step_at(b);
    // Golden-section search to the spacing of representable widths.
    for (int iteration = 0;
         iteration < 200 &&
         hi - lo > 4.0 * std::numeric_limits<double>::epsilon();
         ++iteration) {
        if (fa < fb) {
            lo = a;
            a = b;
            fa = fb;
            b = lo + golden * (hi - lo);
            fb = step_at(b);
        } else {
            hi = b;
            b = a;
            fb = fa;
            a = hi - golden * (hi - lo);
            fa = step_at(a);
        }
    }
    width = 0.5 * (lo + hi);
    step = step_at(width);
}

}  // namespace

double maternProfile(double nu, double scaled_radius)
{
    const double r = std::abs(scaled_radius);
    if (nu == 0.5) {
        return std::exp(-r);
    }
    if (nu == 1.5) {
        const double s = std::sqrt(3.0) * r;
        return (1.0 + s) * std::exp(-s);
    }
    if (nu == 2.5) {
        const double s = std::sqrt(5.0) * r;
        return (1.0 + s + s * s / 3.0) * std::exp(-s);
    }
    throw std::invalid_argument("Matern profile needs nu in {1/2, 3/2, 5/2}");
}

double maternUpperGammaRatio(double nu, double x)
{
    requireHalfInteger(nu);
    if (!(x >= 0.0)) {
        throw std::invalid_argument("incomplete gamma argument is negative");
    }
    const double root = std::sqrt(x);
    // Gamma(3/2, x) / Gamma(3/2) = erfc(sqrt x) + 2 sqrt(x / pi) e^-x.
    const double three_halves =
        std::erfc(root) + 2.0 * root / std::sqrt(kPi) * std::exp(-x);
    if (nu == 1.5) {
        return three_halves;
    }
    // Gamma(5/2, x) = x^(3/2) e^-x + (3/2) Gamma(3/2, x) and
    // Gamma(5/2) = (3/2) Gamma(3/2).
    return x * root * std::exp(-x) / gammaOfNu(2.5) + three_halves;
}

MaternMixtureRule maternMixtureRule(double nu, double abs_tol)
{
    requireHalfInteger(nu);
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double tol = abs_tol == 0.0 ? epsilon : abs_tol;
    if (!(tol >= epsilon) || !(tol < 1.0) || !std::isfinite(tol)) {
        throw std::invalid_argument(
            "Matern mixture tolerance must lie in [machine epsilon, 1)");
    }
    // Normalised rule error is at most 2 B / (1 - B); B = tol / (2 + tol)
    // gives exactly tol. Split B over aliasing and the two discarded tails.
    const double total = tol / (2.0 + tol);
    const double part = total / 3.0;

    MaternMixtureRule rule;
    rule.nu = nu;
    rule.abs_tol = tol;
    stepForAliasing(nu, part, rule.step, rule.strip_half_width);

    const double gamma_nu = gammaOfNu(nu);
    rule.log_min = std::log(part * nu * gamma_nu) / nu;

    // The summand e^(nu u - e^u) decreases for u >= ln(nu); the sum of the
    // omitted right-hand terms is bounded by the integral of the tail.
    double lo = std::log(nu);
    double hi = lo + 1.0;
    while (maternUpperGammaRatio(nu, std::exp(hi)) > part) {
        lo = hi;
        hi += 1.0;
    }
    for (int iteration = 0; iteration < 200 && hi - lo > epsilon; ++iteration) {
        const double mid = 0.5 * (lo + hi);
        if (maternUpperGammaRatio(nu, std::exp(mid)) > part) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const double log_max_required = hi;
    const int count = static_cast<int>(std::ceil(
                          (log_max_required - rule.log_min) / rule.step)) +
                      1;
    rule.log_max = rule.log_min + (count - 1) * rule.step;

    rule.variance_multipliers.resize(count);
    rule.weights.resize(count);
    Eigen::VectorXd log_weight(count);
    for (int j = 0; j < count; ++j) {
        const double u = rule.log_min + j * rule.step;
        rule.variance_multipliers[j] = std::exp(u);
        log_weight[j] = nu * u - rule.variance_multipliers[j];
    }
    const double shift = log_weight.maxCoeff();
    for (int j = 0; j < count; ++j) {
        rule.weights[j] = std::exp(log_weight[j] - shift);
    }
    // Sum smallest terms first.
    long double sum = 0.0L;
    for (int j = 0; j < count; ++j) {
        sum += rule.weights[j];
    }
    rule.weights /= static_cast<double>(sum);

    rule.aliasing_bound =
        2.0 * std::pow(std::cos(rule.strip_half_width), -nu) /
        std::expm1(2.0 * kPi * rule.strip_half_width / rule.step);
    rule.left_tail_bound = std::exp(nu * rule.log_min) / (nu * gamma_nu);
    rule.right_tail_bound = maternUpperGammaRatio(nu, std::exp(rule.log_max));
    const double bound =
        rule.aliasing_bound + rule.left_tail_bound + rule.right_tail_bound;
    rule.kernel_error_bound = 2.0 * bound / (1.0 - bound);
    rule.rounding_allowance = (static_cast<double>(count) + 8.0) * epsilon;
    return rule;
}

double maternMixtureProfile(const MaternMixtureRule& rule, double scaled_radius)
{
    const double half_nu_r2 = 0.5 * rule.nu * scaled_radius * scaled_radius;
    long double sum = 0.0L;
    for (int j = rule.nodeCount() - 1; j >= 0; --j) {
        sum += static_cast<long double>(rule.weights[j]) *
               std::exp(-half_nu_r2 / rule.variance_multipliers[j]);
    }
    return static_cast<double>(sum);
}

}  // namespace gpr::bo
