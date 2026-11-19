// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_BO_MATERN_MIXTURE_H_
#define GPR_BO_MATERN_MIXTURE_H_

#include <Eigen/Dense>

namespace gpr::bo {

/// Gamma scale mixture of squared exponentials for the radial Matern kernel.
///
/// With r the scaled radius, nu = 3/2 or 5/2 and a = nu r^2 / 2,
///
///   k_nu(r) = 1/Gamma(nu) int_0^inf t^(nu-1) e^(-t) exp(-a/t) dt.
///
/// The substitution t = e^u turns the integral into
///
///   1/Gamma(nu) int_R g(u) du,  g(u) = e^(nu u) exp(-e^u) exp(-a e^(-u)).
///
/// For |Im u| < pi/2 the factor exp(-a e^(-u)) has modulus at most one, so g is
/// analytic in that strip with int |g(x + i d)| dx <= Gamma(nu) cos(d)^(-nu)
/// for every a >= 0. The trapezoid rule with step h therefore converges
/// geometrically and uniformly in r, with all weights positive. The rule is
/// k(r) ~ sum_j w_j exp(-nu r^2 / (2 t_j)), sum_j w_j = 1. Each term is a
/// squared exponential with length scale ell sqrt(t_j / nu), so box and
/// Gaussian kernel means and their derivatives are sums of exact
/// squared-exponential means. The approximate kernel is itself positive
/// definite.
struct MaternMixtureRule {
    double nu = 0.0;
    double abs_tol = 0.0;
    double step = 0.0;
    double strip_half_width = 0.0;
    double log_min = 0.0;
    double log_max = 0.0;
    Eigen::VectorXd variance_multipliers;
    Eigen::VectorXd weights;
    /// Bounds are on the exact-arithmetic rule. Their sum bounds the
    /// unnormalised rule error B; the normalised rule differs from k_nu by at
    /// most 2 B / (1 - B) uniformly in r.
    double aliasing_bound = 0.0;
    double left_tail_bound = 0.0;
    double right_tail_bound = 0.0;
    double kernel_error_bound = 0.0;
    /// Allowance for double-precision evaluation of the node sum.
    double rounding_allowance = 0.0;

    [[nodiscard]] int nodeCount() const
    {
        return static_cast<int>(weights.size());
    }
};

/// Closed-form unit-variance Matern profile of the scaled radius for
/// nu in {1/2, 3/2, 5/2}.
double maternProfile(double nu, double scaled_radius);

/// Upper incomplete gamma ratio Gamma(nu, x) / Gamma(nu) for nu in {3/2, 5/2}.
double maternUpperGammaRatio(double nu, double x);

/// Build the rule for nu in {3/2, 5/2}. abs_tol bounds the uniform kernel
/// error in exact arithmetic and must lie in [machine epsilon, 1). Passing zero
/// selects machine epsilon, which makes the surrogate indistinguishable from
/// the Matern kernel in double precision.
MaternMixtureRule maternMixtureRule(double nu, double abs_tol = 0.0);

/// sum_j w_j exp(-nu r^2 / (2 t_j)).
double maternMixtureProfile(const MaternMixtureRule& rule,
                            double scaled_radius);

}  // namespace gpr::bo

#endif  // GPR_BO_MATERN_MIXTURE_H_
