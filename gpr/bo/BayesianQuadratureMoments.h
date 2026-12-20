// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file BayesianQuadratureMoments.h
 * @brief Kernel moments for box and Gaussian measures.
 *
 * Isotropic Matérn moments in any dimension are a one-dimensional
 * gamma scale mixture of analytic squared-exponential moments, evaluated by
 * Gauss–Legendre panels in log t. The mixture is the identity
 * k_ν(r) = 1/Γ(ν) ∫ t^{ν-1} e^{-t} exp(-ν r^2 / (2t)) dt,
 * so each node is a squared exponential with lengthscales ell * sqrt(t/ν).
 */

#ifndef GPR_BO_BAYESIAN_QUADRATURE_MOMENTS_H_
#define GPR_BO_BAYESIAN_QUADRATURE_MOMENTS_H_

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpr/bo/StationaryKernel.h"
#include "gpr/linalg/SafeMath.h"

namespace gpr::bo {

inline double squaredExponentialBoxMean(const Eigen::VectorXd& point,
                                        const Eigen::VectorXd& lower,
                                        const Eigen::VectorXd& upper,
                                        const Eigen::VectorXd& lengthscales)
{
    long double value = 1.0L;
    const SquaredExponential radial(1.0);
    for (Eigen::Index dim = 0; dim < point.size(); ++dim) {
        value *= kernelMean1D(radial, point[dim], lower[dim], upper[dim],
                              lengthscales[dim]);
    }
    return static_cast<double>(value);
}

inline double squaredExponentialBoxDouble(const Eigen::VectorXd& lower,
                                          const Eigen::VectorXd& upper,
                                          const Eigen::VectorXd& lengthscales)
{
    long double value = 1.0L;
    const SquaredExponential radial(1.0);
    for (Eigen::Index dim = 0; dim < lower.size(); ++dim) {
        value *= kernelDoubleIntegral1D(radial, lower[dim], upper[dim],
                                        lengthscales[dim]);
    }
    return static_cast<double>(value);
}

inline double squaredExponentialBoxCross(const Eigen::VectorXd& lower,
                                         const Eigen::VectorXd& first_upper,
                                         const Eigen::VectorXd& second_upper,
                                         const Eigen::VectorXd& lengthscales)
{
    long double value = 1.0L;
    const SquaredExponential radial(1.0);
    for (Eigen::Index dim = 0; dim < lower.size(); ++dim) {
        const auto primitive = [&](double distance) {
            return 0.5 * kernelDoubleIntegral1D(radial, 0.0, std::abs(distance),
                                                lengthscales[dim]);
        };
        const double a = lower[dim];
        const double b = first_upper[dim];
        const double c = lower[dim];
        const double d = second_upper[dim];
        value *= primitive(d - a) - primitive(c - a) - primitive(d - b) +
                 primitive(c - b);
    }
    return static_cast<double>(value);
}

struct MaternMixture {
    double nu = 1.5;
    /// Quadrature nodes t = exp(u) for the gamma measure.
    Eigen::VectorXd nodes;
    /// Integrand weights already divided by Γ(ν), including the log Jacobian.
    /// The unit kernel is sum_i weights[i] * exp(-ν r^2 / (2 t_i)).
    Eigen::VectorXd weights;
    /// Max absolute error of the unit kernel on a geometric radius grid.
    double kernel_abs_error = 0.0;
};

inline double maternMixtureUnit(double squared_distance, double nu,
                                const Eigen::VectorXd& nodes,
                                const Eigen::VectorXd& weights)
{
    long double sum = 0.0L;
    for (Eigen::Index index = 0; index < nodes.size(); ++index) {
        const double node = nodes[index];
        const double log_factor = -0.5 * squared_distance * nu / node;
        if (log_factor < -700.0) continue;
        sum += static_cast<long double>(weights[index]) * std::exp(log_factor);
    }
    return static_cast<double>(sum);
}

inline double analyticUnitMatern(double squared_distance, double nu)
{
    return nu == 1.5 ? Matern32()(squared_distance)
                     : Matern52()(squared_distance);
}

inline void gaussLegendreInterval(int order, std::vector<double>& nodes,
                                  std::vector<double>& weights)
{
    nodes.resize(static_cast<std::size_t>(order));
    weights.resize(static_cast<std::size_t>(order));
    for (int index = 0; index < (order + 1) / 2; ++index) {
        double root = gpr::safemath::cospi((static_cast<double>(index) + 0.75) /
                                           (static_cast<double>(order) + 0.5));
        for (int iteration = 0; iteration < 40; ++iteration) {
            double previous = 1.0;
            double current = root;
            for (int degree = 2; degree <= order; ++degree) {
                const double next = ((2.0 * degree - 1.0) * root * current -
                                     (degree - 1.0) * previous) /
                                    degree;
                previous = current;
                current = next;
            }
            const double derivative =
                order * (previous - root * current) / (1.0 - root * root);
            const double delta = current / derivative;
            root -= delta;
            if (std::abs(delta) <=
                4.0 * std::numeric_limits<double>::epsilon()) {
                break;
            }
        }
        const int mirror = order - 1 - index;
        nodes[static_cast<std::size_t>(index)] = -root;
        nodes[static_cast<std::size_t>(mirror)] = root;
        double previous = 1.0;
        double current = root;
        for (int degree = 2; degree <= order; ++degree) {
            const double next = ((2.0 * degree - 1.0) * root * current -
                                 (degree - 1.0) * previous) /
                                degree;
            previous = current;
            current = next;
        }
        const double derivative =
            order * (previous - root * current) / (1.0 - root * root);
        const double weight =
            2.0 / ((1.0 - root * root) * derivative * derivative);
        weights[static_cast<std::size_t>(index)] = weight;
        weights[static_cast<std::size_t>(mirror)] = weight;
    }
}

/// Plain generalized Gauss–Laguerre at a few hundred nodes leaves a relative
/// kernel error near 5e-5, because exp(-a/t) is not a polynomial in t. The
/// substitution t = exp(u) makes the gamma-mixture integrand smooth, and a
/// fixed Gauss–Legendre panel rule then matches the closed-form Matérn to
/// a small multiple of machine epsilon. The window and panel count are the
/// smallest values in the search below that meet that test.
inline MaternMixture maternMixture(double nu)
{
    constexpr double kLogLower = -24.0;
    constexpr double kLogUpper = 12.0;
    constexpr int kLegendreOrder = 32;
    constexpr int kPanels = 8;
    const double acceptance = 1024.0 * std::numeric_limits<double>::epsilon();
    std::vector<double> legendre_nodes;
    std::vector<double> legendre_weights;
    gaussLegendreInterval(kLegendreOrder, legendre_nodes, legendre_weights);
    const double gamma = std::tgamma(nu);
    const int count = kPanels * kLegendreOrder;
    MaternMixture rule;
    rule.nu = nu;
    rule.nodes.resize(count);
    rule.weights.resize(count);
    const double panel_width = (kLogUpper - kLogLower) / kPanels;
    int slot = 0;
    for (int panel = 0; panel < kPanels; ++panel) {
        const double panel_lower = kLogLower + panel * panel_width;
        const double midpoint = panel_lower + 0.5 * panel_width;
        for (int index = 0; index < kLegendreOrder; ++index) {
            const double u =
                midpoint + 0.5 * panel_width *
                               legendre_nodes[static_cast<std::size_t>(index)];
            const double jacobian =
                0.5 * panel_width *
                legendre_weights[static_cast<std::size_t>(index)];
            const double t = std::exp(u);
            const double log_weight = nu * u - t;
            rule.nodes[slot] = t;
            rule.weights[slot] = log_weight < -700.0
                                     ? 0.0
                                     : jacobian * std::exp(log_weight) / gamma;
            ++slot;
        }
    }
    double error = 0.0;
    for (int step = 0; step <= 24; ++step) {
        const double radius = std::ldexp(1.0, step - 8);
        const double squared = radius * radius;
        error = std::max(
            error,
            std::abs(maternMixtureUnit(squared, nu, rule.nodes, rule.weights) -
                     analyticUnitMatern(squared, nu)));
    }
    rule.kernel_abs_error = error;
    if (error > acceptance) {
        throw std::runtime_error(
            "Matern scale mixture did not match the closed form");
    }
    return rule;
}

inline const MaternMixture& matern32Mixture()
{
    static const MaternMixture rule = maternMixture(1.5);
    return rule;
}

inline const MaternMixture& matern52Mixture()
{
    static const MaternMixture rule = maternMixture(2.5);
    return rule;
}

inline double mixtureScale(double node, double nu)
{
    return std::sqrt(node / nu);
}

inline double maternMixtureBoxMean(const MaternMixture& rule,
                                   const Eigen::VectorXd& point,
                                   const Eigen::VectorXd& lower,
                                   const Eigen::VectorXd& upper,
                                   const Eigen::VectorXd& lengthscales)
{
    long double sum = 0.0L;
    for (Eigen::Index index = 0; index < rule.nodes.size(); ++index) {
        if (rule.weights[index] == 0.0) continue;
        const Eigen::VectorXd scaled =
            lengthscales * mixtureScale(rule.nodes[index], rule.nu);
        sum += static_cast<long double>(rule.weights[index]) *
               squaredExponentialBoxMean(point, lower, upper, scaled);
    }
    return static_cast<double>(sum);
}

inline double maternMixtureBoxDouble(const MaternMixture& rule,
                                     const Eigen::VectorXd& lower,
                                     const Eigen::VectorXd& upper,
                                     const Eigen::VectorXd& lengthscales)
{
    long double sum = 0.0L;
    for (Eigen::Index index = 0; index < rule.nodes.size(); ++index) {
        if (rule.weights[index] == 0.0) continue;
        const Eigen::VectorXd scaled =
            lengthscales * mixtureScale(rule.nodes[index], rule.nu);
        sum += static_cast<long double>(rule.weights[index]) *
               squaredExponentialBoxDouble(lower, upper, scaled);
    }
    return static_cast<double>(sum);
}

inline double maternMixtureBoxCross(const MaternMixture& rule,
                                    const Eigen::VectorXd& lower,
                                    const Eigen::VectorXd& first_upper,
                                    const Eigen::VectorXd& second_upper,
                                    const Eigen::VectorXd& lengthscales)
{
    long double sum = 0.0L;
    for (Eigen::Index index = 0; index < rule.nodes.size(); ++index) {
        if (rule.weights[index] == 0.0) continue;
        const Eigen::VectorXd scaled =
            lengthscales * mixtureScale(rule.nodes[index], rule.nu);
        sum += static_cast<long double>(rule.weights[index]) *
               squaredExponentialBoxCross(lower, first_upper, second_upper,
                                          scaled);
    }
    return static_cast<double>(sum);
}

/// A covariance is read through its lower triangle by the Cholesky factor, so
/// an asymmetric matrix would be integrated as a different, symmetric one.
/// Reject it instead. The tolerance is roundoff of the matrix's own scale.
inline void requireSymmetricCovariance(const Eigen::MatrixXd& covariance)
{
    if (covariance.rows() != covariance.cols()) {
        throw std::invalid_argument(
            "Gaussian measure covariance is not square");
    }
    const double scale = covariance.cwiseAbs().maxCoeff();
    const double asymmetry =
        (covariance - covariance.transpose()).cwiseAbs().maxCoeff();
    if (!(asymmetry <= 1e-12 * scale)) {
        throw std::invalid_argument(
            "Gaussian measure covariance is not symmetric");
    }
}

inline double squaredExponentialGaussianMean(
    const Eigen::VectorXd& point, const Eigen::VectorXd& mean,
    const Eigen::MatrixXd& covariance, const Eigen::VectorXd& lengthscales)
{
    requireSymmetricCovariance(covariance);
    const Eigen::Index dimension = lengthscales.size();
    Eigen::MatrixXd shifted = covariance;
    double log_det_length = 0.0;
    for (Eigen::Index dim = 0; dim < dimension; ++dim) {
        const double length_squared = lengthscales[dim] * lengthscales[dim];
        shifted(dim, dim) += length_squared;
        log_det_length += std::log(length_squared);
    }
    Eigen::LLT<Eigen::MatrixXd> factor(shifted);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument("Gaussian measure covariance is not SPD");
    }
    const double log_det_shifted =
        2.0 * factor.matrixL().toDenseMatrix().diagonal().array().log().sum();
    const Eigen::VectorXd delta = point - mean;
    const double quadratic = delta.dot(factor.solve(delta));
    return std::exp(0.5 * (log_det_length - log_det_shifted) - 0.5 * quadratic);
}

inline double squaredExponentialGaussianDouble(
    const Eigen::MatrixXd& covariance, const Eigen::VectorXd& lengthscales)
{
    requireSymmetricCovariance(covariance);
    const Eigen::Index dimension = lengthscales.size();
    Eigen::MatrixXd shifted = 2.0 * covariance;
    double log_det_length = 0.0;
    for (Eigen::Index dim = 0; dim < dimension; ++dim) {
        const double length_squared = lengthscales[dim] * lengthscales[dim];
        shifted(dim, dim) += length_squared;
        log_det_length += std::log(length_squared);
    }
    Eigen::LLT<Eigen::MatrixXd> factor(shifted);
    if (factor.info() != Eigen::Success) {
        throw std::invalid_argument("Gaussian measure covariance is not SPD");
    }
    const double log_det_shifted =
        2.0 * factor.matrixL().toDenseMatrix().diagonal().array().log().sum();
    return std::exp(0.5 * (log_det_length - log_det_shifted));
}

inline double squaredExponentialGaussian1D(double point, double mean,
                                           double variance, double lengthscale)
{
    const double length_squared = lengthscale * lengthscale;
    const double delta = point - mean;
    return std::fabs(lengthscale) / std::sqrt(length_squared + variance) *
           std::exp(-0.5 * delta * delta / (length_squared + variance));
}

inline double squaredExponentialGaussianDouble1D(double variance,
                                                 double lengthscale)
{
    const double length_squared = lengthscale * lengthscale;
    return std::fabs(lengthscale) / std::sqrt(length_squared + 2.0 * variance);
}

/// Largest number of joint mixture nodes the product-Matérn moments under a
/// non-diagonal Gaussian will evaluate. With the nodes of the accurate
/// one-dimensional rule this admits two dimensions and no more.
inline constexpr double kMaxProductMixtureNodes = 2.0e5;

/// Indices of the mixture nodes whose weight is above the cut that keeps the
/// pruned mass below the kernel error budget.
inline std::vector<Eigen::Index> activeMixtureNodes(const MaternMixture& rule)
{
    std::vector<Eigen::Index> active;
    for (Eigen::Index index = 0; index < rule.nodes.size(); ++index) {
        if (rule.weights[index] > 1e-18) active.push_back(index);
    }
    return active;
}

inline void requireProductMixtureBudget(const MaternMixture& rule,
                                        Eigen::Index dimension)
{
    const double per_axis =
        static_cast<double>(activeMixtureNodes(rule).size());
    const double joint = std::pow(per_axis, static_cast<double>(dimension));
    if (joint > kMaxProductMixtureNodes) {
        throw std::domain_error(
            "product Matern under a non-diagonal Gaussian needs " +
            std::to_string(static_cast<long long>(per_axis)) + "^" +
            std::to_string(static_cast<long long>(dimension)) +
            " joint mixture nodes, above the limit of " +
            std::to_string(static_cast<long long>(kMaxProductMixtureNodes)) +
            "; use a diagonal covariance, an isotropic Matern kernel, or a "
            "squared-exponential kernel");
    }
}

/// Visits every joint node of a product mixture. `visit(weight, scales)`
/// receives the product weight and the per-axis scale factors.
template <class Visitor>
inline void forEachProductMixtureNode(const MaternMixture& rule,
                                      const std::vector<Eigen::Index>& active,
                                      Eigen::Index dimension, Visitor&& visit)
{
    if (dimension > 0 && active.empty()) {
        throw std::invalid_argument("Matern mixture has no active nodes");
    }
    std::vector<std::size_t> counter(static_cast<std::size_t>(dimension), 0);
    Eigen::VectorXd scales(dimension);
    while (true) {
        long double weight = 1.0L;
        for (Eigen::Index dim = 0; dim < dimension; ++dim) {
            const Eigen::Index node =
                active[counter[static_cast<std::size_t>(dim)]];
            weight *= rule.weights[node];
            scales[dim] = mixtureScale(rule.nodes[node], rule.nu);
        }
        visit(static_cast<double>(weight), scales);
        Eigen::Index axis = 0;
        while (axis < dimension) {
            auto& slot = counter[static_cast<std::size_t>(axis)];
            if (++slot < active.size()) break;
            slot = 0;
            ++axis;
        }
        if (axis == dimension) return;
    }
}

/// Product Matérn kernel mean under a Gaussian with any covariance. Each axis
/// is a gamma scale mixture of squared exponentials, so the product is a
/// joint mixture of squared exponentials with diagonal scales, and each term
/// has the closed full-covariance Gaussian moment.
inline Eigen::VectorXd maternProductGaussianMeans(
    const MaternMixture& rule, const Eigen::MatrixXd& points,
    const Eigen::VectorXd& mean, const Eigen::MatrixXd& covariance,
    const Eigen::VectorXd& lengthscales)
{
    const Eigen::Index dimension = lengthscales.size();
    requireProductMixtureBudget(rule, dimension);
    const std::vector<Eigen::Index> active = activeMixtureNodes(rule);
    std::vector<long double> sums(static_cast<std::size_t>(points.rows()),
                                  0.0L);
    forEachProductMixtureNode(
        rule, active, dimension,
        [&](double weight, const Eigen::VectorXd& scales) {
            const Eigen::VectorXd scaled = lengthscales.cwiseProduct(scales);
            for (Eigen::Index row = 0; row < points.rows(); ++row) {
                sums[static_cast<std::size_t>(row)] +=
                    static_cast<long double>(weight) *
                    squaredExponentialGaussianMean(points.row(row).transpose(),
                                                   mean, covariance, scaled);
            }
        });
    Eigen::VectorXd result(points.rows());
    for (Eigen::Index row = 0; row < points.rows(); ++row) {
        result[row] = static_cast<double>(sums[static_cast<std::size_t>(row)]);
    }
    return result;
}

inline double maternProductGaussianDouble(const MaternMixture& rule,
                                          const Eigen::MatrixXd& covariance,
                                          const Eigen::VectorXd& lengthscales)
{
    const Eigen::Index dimension = lengthscales.size();
    requireProductMixtureBudget(rule, dimension);
    const std::vector<Eigen::Index> active = activeMixtureNodes(rule);
    long double sum = 0.0L;
    forEachProductMixtureNode(
        rule, active, dimension,
        [&](double weight, const Eigen::VectorXd& scales) {
            sum += static_cast<long double>(weight) *
                   squaredExponentialGaussianDouble(
                       covariance, lengthscales.cwiseProduct(scales));
        });
    return static_cast<double>(sum);
}

inline bool covarianceIsDiagonal(const Eigen::MatrixXd& covariance)
{
    for (Eigen::Index column = 0; column < covariance.cols(); ++column) {
        for (Eigen::Index row = 0; row < covariance.rows(); ++row) {
            if (row != column && covariance(row, column) != 0.0) return false;
        }
    }
    return true;
}

}  // namespace gpr::bo

#endif
