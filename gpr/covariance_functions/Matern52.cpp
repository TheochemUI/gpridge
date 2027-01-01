// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Matern52.h"

#include <rgsafemath_exp.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpr {

namespace {

void requirePositiveFinite(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
}

}  // namespace

Matern52::Matern52(std::shared_ptr<const geometry::CoordinateChart> chart,
                   double magnitude_variance, double length_scale)
    : chart_(std::move(chart))
{
    if (!chart_ || !chart_->valid()) {
        throw std::invalid_argument("Matern 5/2 kernel requires a valid chart");
    }
    requirePositiveFinite(magnitude_variance, "kernel magnitude variance");
    requirePositiveFinite(length_scale, "kernel length scale");
    magnitude_variance_ = magnitude_variance;
    length_scale_ = length_scale;
}

std::vector<Matern52::ChartPoint> Matern52::evaluatePoints(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (positions.cols() != dimensions || !positions.allFinite()) {
        throw std::invalid_argument(
            "Matern 5/2 positions have invalid shape or values");
    }
    std::vector<ChartPoint> points;
    points.reserve(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd x = positions.row(row).transpose();
        ChartPoint point{chart_->coordinates(x), chart_->jacobian(x)};
        if (point.coordinates.size() != chart_->rank() ||
            point.jacobian.rows() != chart_->rank() ||
            point.jacobian.cols() != dimensions ||
            !point.coordinates.allFinite() || !point.jacobian.allFinite()) {
            throw std::runtime_error("Matern 5/2 chart evaluation is invalid");
        }
        points.push_back(std::move(point));
    }
    return points;
}

double Matern52::covariance(const ChartPoint& left, const ChartPoint& right,
                            Eigen::Index left_channel,
                            Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (left_channel < -1 || left_channel >= dimensions || right_channel < -1 ||
        right_channel >= dimensions) {
        throw std::invalid_argument(
            "Matern 5/2 channel is outside the geometry dimension");
    }
    const Eigen::VectorXd delta = left.coordinates - right.coordinates;
    const double radius = std::sqrt(delta.squaredNorm());
    const double rho = std::sqrt(5.0) / length_scale_;
    const double scaled = rho * radius;
    // Past u ~ 700, exp(-u) is 0 in double. Past u ~ 1e154, u*u is Inf and
    // Inf*0 is NaN. Flush that range to 0. Coincident points stay on the
    // exact limit below.
    if (radius != 0.0 && (!std::isfinite(scaled) || !(scaled < 1.0e8))) {
        return 0.0;
    }
    const double decay = rgsafemath_exp_scalar(-scaled);
    // sf2 * (1 + sqrt(5) r/l + 5 r^2 / (3 l^2)) * exp(-sqrt(5) r/l).
    const double kernel =
        magnitude_variance_ * (1.0 + scaled + (scaled * scaled) / 3.0) * decay;
    if (left_channel < 0 && right_channel < 0) {
        // Coincident energy is the signal variance even if rho overflowed.
        if (radius == 0.0) return magnitude_variance_;
        return std::isnan(kernel) ? 0.0 : kernel;
    }

    const double phi =
        magnitude_variance_ * (rho * rho / 3.0) * (1.0 + scaled) * decay;
    const double left_delta =
        left_channel < 0 ? 0.0 : left.jacobian.col(left_channel).dot(delta);
    const double right_delta =
        right_channel < 0 ? 0.0 : right.jacobian.col(right_channel).dot(delta);
    if (left_channel < 0) {
        const double cross = phi * right_delta;
        return std::isnan(cross) ? 0.0 : cross;
    }
    if (right_channel < 0) {
        const double cross = -phi * left_delta;
        return std::isnan(cross) ? 0.0 : cross;
    }
    const double tangent =
        left.jacobian.col(left_channel).dot(right.jacobian.col(right_channel));
    const double rho4 = rho * rho * rho * rho;
    if (std::isfinite(rho4)) {
        const double outer = magnitude_variance_ * (rho4 / 3.0) * decay;
        return phi * tangent - outer * left_delta * right_delta;
    }
    // rho^4 overflows near length 1e-77. outer * dl * dr is then NaN on the
    // coincident diagonal (Inf*0) and Inf for a short separation whose true
    // value is still finite. Rebuild as
    // (sf2 * rho^2 / 3 * exp(-u)) * (rho * dl) * (rho * dr).
    if (left_delta == 0.0 || right_delta == 0.0) {
        const double diagonal = phi * tangent;
        if (!std::isnan(diagonal)) return diagonal;
        if (tangent == 0.0 || std::isnan(tangent)) return 0.0;
        return std::copysign(std::numeric_limits<double>::infinity(), tangent);
    }
    const double common = magnitude_variance_ * (rho * rho / 3.0) * decay;
    const double radial = common * (rho * left_delta) * (rho * right_delta);
    const double rebuilt = phi * tangent - radial;
    return std::isnan(rebuilt) ? 0.0 : rebuilt;
}

Eigen::VectorXd Matern52::energyDiagonal(const Eigen::MatrixXd& positions) const
{
    if (positions.cols() != chart_->anchor().size() || !positions.allFinite()) {
        throw std::invalid_argument(
            "Matern 5/2 positions have invalid shape or values");
    }
    return Eigen::VectorXd::Constant(positions.rows(), magnitude_variance_);
}

Eigen::MatrixXd Matern52::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    Eigen::MatrixXd block(left_positions.rows(), right_positions.rows());
    for (Eigen::Index i = 0; i < block.rows(); ++i) {
        for (Eigen::Index j = 0; j < block.cols(); ++j) {
            block(i, j) = covariance(left[static_cast<std::size_t>(i)],
                                     right[static_cast<std::size_t>(j)],
                                     left_channel, right_channel);
        }
    }
    return block;
}

namespace {

using ExtendedVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;

struct Matern52TrainingSite {
    Eigen::VectorXd coordinates;
    ExtendedVector contraction;
    long double energy_weight = 0.0L;
};

bool buildMatern52TrainingSites(const geometry::CoordinateChart& chart,
                                const Eigen::MatrixXd& training,
                                const Eigen::VectorXd& weights,
                                std::vector<Matern52TrainingSite>& sites)
{
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = chart.anchor().size();
    if (n <= 0 || dof <= 0 || training.cols() != dof ||
        weights.size() != n * (dof + 1) || !training.allFinite() ||
        !weights.allFinite()) {
        return false;
    }
    sites.clear();
    sites.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index row = 0; row < n; ++row) {
        Eigen::VectorXd coefficients(dof);
        for (Eigen::Index d = 0; d < dof; ++d)
            coefficients(d) = weights((d + 1) * n + row);
        const Eigen::VectorXd x = training.row(row).transpose();
        const Eigen::VectorXd q_train = chart.coordinates(x);
        const Eigen::MatrixXd j_train = chart.jacobian(x);
        if (q_train.size() != chart.rank() || j_train.rows() != chart.rank() ||
            j_train.cols() != dof || !q_train.allFinite() ||
            !j_train.allFinite()) {
            return false;
        }
        sites.push_back({q_train, (j_train * coefficients).cast<long double>(),
                         static_cast<long double>(weights(row))});
    }
    return true;
}

}  // namespace

KernelOperator::MeanFunction Matern52::prepareMean(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = chart_->anchor().size();
    if (training.cols() != dof || !training.allFinite() ||
        weights.size() != n * (dof + 1) || !weights.allFinite()) {
        throw std::invalid_argument(
            "Matern 5/2 mean preparation inputs have invalid shape or values");
    }
    if (n == 0) {
        return [dof](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
            if (query.cols() != dof || !query.allFinite()) {
                throw std::invalid_argument(
                    "Matern 5/2 query positions have invalid shape or values");
            }
            return Eigen::VectorXd::Zero(query.rows() * (dof + 1));
        };
    }

    std::vector<Matern52TrainingSite> sites;
    if (!buildMatern52TrainingSites(*chart_, training, weights, sites)) {
        throw std::runtime_error(
            "Matern 5/2 training chart evaluation is invalid");
    }
    const long double rho =
        std::sqrt(5.0L) / static_cast<long double>(length_scale_);
    const long double magnitude = static_cast<long double>(magnitude_variance_);
    auto sites_ptr = std::make_shared<const std::vector<Matern52TrainingSite>>(
        std::move(sites));

    return [kernel = *this, sites = std::move(sites_ptr), dof, rho,
            magnitude](const Eigen::MatrixXd& query) -> Eigen::VectorXd {
        const auto query_points = kernel.evaluatePoints(query);
        const Eigen::Index m = query.rows();
        Eigen::VectorXd prediction = Eigen::VectorXd::Zero(m * (dof + 1));
        for (Eigen::Index q_idx = 0; q_idx < m; ++q_idx) {
            const auto& qp = query_points[static_cast<std::size_t>(q_idx)];
            long double energy = 0.0L;
            ExtendedVector chart_grad =
                ExtendedVector::Zero(qp.coordinates.size());
            for (const auto& site: *sites) {
                const ExtendedVector delta =
                    (qp.coordinates - site.coordinates).cast<long double>();
                const long double radius = std::sqrt(delta.squaredNorm());
                const long double u = rho * radius;
                const long double exp_term = magnitude * std::exp(-u);
                const long double k_val =
                    exp_term * (1.0L + u + (u * u) / 3.0L);
                const long double phi =
                    exp_term * (rho * rho / 3.0L) * (1.0L + u);
                const long double psi =
                    exp_term * (rho * rho * rho * rho / 3.0L);
                const long double delta_dot_g = delta.dot(site.contraction);
                energy += site.energy_weight * k_val + phi * delta_dot_g;
                const long double s1 =
                    site.energy_weight * phi + psi * delta_dot_g;
                chart_grad += -s1 * delta + phi * site.contraction;
            }
            prediction(q_idx) = static_cast<double>(energy);
            const ExtendedVector cartesian_grad =
                qp.jacobian.transpose().cast<long double>() * chart_grad;
            for (Eigen::Index d = 0; d < dof; ++d) {
                prediction((d + 1) * m + q_idx) =
                    static_cast<double>(cartesian_grad(d));
            }
        }
        return prediction;
    };
}

Eigen::VectorXd Matern52::applyJointCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions,
    const Eigen::VectorXd& weights) const
{
    return prepareMean(right_positions, weights)(left_positions);
}

KernelOperator::MeanHessianPreparation Matern52::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    // Same contract as Pullback: no prepared Hessian without chart curvature,
    // and no finite-difference stand-in for directionalJacobian.
    if (!chart_->providesDirectionalJacobian()) return {};
    const Eigen::Index dof = chart_->anchor().size();
    std::vector<Matern52TrainingSite> sites;
    if (!buildMatern52TrainingSites(*chart_, training, weights, sites)) {
        return [](const Eigen::VectorXd&) -> HessianAction { return {}; };
    }
    const long double rho =
        std::sqrt(5.0L) / static_cast<long double>(length_scale_);
    const long double magnitude = static_cast<long double>(magnitude_variance_);
    auto sites_ptr = std::make_shared<const std::vector<Matern52TrainingSite>>(
        std::move(sites));

    return [kernel = *this, sites = std::move(sites_ptr), dof, rho,
            magnitude](const Eigen::VectorXd& position) -> HessianAction {
        if (position.size() != dof || !position.allFinite()) return {};
        const auto& chart_ref = kernel.chart();
        const Eigen::VectorXd q = chart_ref.coordinates(position);
        const Eigen::MatrixXd jacobian = chart_ref.jacobian(position);
        if (q.size() != chart_ref.rank() ||
            jacobian.rows() != chart_ref.rank() || jacobian.cols() != dof ||
            !q.allFinite() || !jacobian.allFinite()) {
            return {};
        }

        // At query chart point q, for each training site z_i with chart
        // gradient weight g_i = J(x_i) w_{G,i} and delta_i = q - z_i:
        //   nabla_q mu_i(q) = -s_{1,i} delta_i + phi_i g_i
        //   nabla^2_q mu_i(q) = -s_{1,i} I + s_{2,i} delta_i delta_i^T
        //                       - psi_i (g_i delta_i^T + delta_i g_i^T)
        // where phi = sf^2 (rho^2 / 3) (1 + u) e^{-u},
        //       psi = sf^2 (rho^4 / 3) e^{-u},
        //       chi = rho * psi / r (for r > 0),
        //       s_1 = w_E phi + psi (delta^T g),
        //       s_2 = w_E psi + chi (delta^T g).
        struct QueryJetSite {
            ExtendedVector delta;
            ExtendedVector g;
            long double psi = 0.0L;
            long double s1 = 0.0L;
            long double s2 = 0.0L;
        };
        std::vector<QueryJetSite> query_sites;
        query_sites.reserve(sites->size());
        ExtendedVector chart_gradient = ExtendedVector::Zero(q.size());
        for (const auto& site: *sites) {
            const ExtendedVector delta =
                (q - site.coordinates).cast<long double>();
            const long double r2 = delta.squaredNorm();
            const long double radius = std::sqrt(r2);
            const long double u = rho * radius;
            const long double exp_term = magnitude * std::exp(-u);
            const long double phi = exp_term * (rho * rho / 3.0L) * (1.0L + u);
            const long double psi = exp_term * (rho * rho * rho * rho / 3.0L);
            const long double delta_dot_g = delta.dot(site.contraction);
            // Note: chi * (delta . g) = (rho * psi / r) * (delta . g) is O(1)
            // as r -> 0 and vanishes at r == 0 since delta == 0.
            const long double chi_delta_dot_g =
                radius > 0.0L ? (rho * psi * (delta_dot_g / radius)) : 0.0L;
            const long double s1 = site.energy_weight * phi + psi * delta_dot_g;
            const long double s2 = site.energy_weight * psi + chi_delta_dot_g;
            chart_gradient += -s1 * delta + phi * site.contraction;
            query_sites.push_back({delta, site.contraction, psi, s1, s2});
        }
        return [kernel, position, jacobian,
                query_sites = std::move(query_sites),
                chart_gradient = std::move(chart_gradient), dof](
                   const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
            if (direction.size() != dof || !direction.allFinite()) return false;
            const ExtendedVector v = (jacobian * direction).cast<long double>();
            ExtendedVector chart_hessian_v =
                ExtendedVector::Zero(jacobian.rows());
            for (const auto& site: query_sites) {
                const long double delta_dot_v = site.delta.dot(v);
                const long double g_dot_v = site.g.dot(v);
                chart_hessian_v +=
                    -site.s1 * v +
                    (site.s2 * delta_dot_v - site.psi * g_dot_v) * site.delta -
                    (site.psi * delta_dot_v) * site.g;
            }
            ExtendedVector result =
                jacobian.transpose().cast<long double>() * chart_hessian_v;
            if (direction.norm() > 0.0) {
                const auto& chart_ref = kernel.chart();
                Eigen::MatrixXd curvature;
                try {
                    curvature =
                        chart_ref.directionalJacobian(position, direction);
                } catch (const geometry::UndefinedInternalCoordinate&) {
                    action.resize(0);
                    return false;
                }
                if (curvature.rows() != jacobian.rows() ||
                    curvature.cols() != jacobian.cols()) {
                    action.resize(0);
                    return false;
                }
                result +=
                    curvature.transpose().cast<long double>() * chart_gradient;
            }
            action = result.cast<double>();
            return action.allFinite();
        };
    };
}

KernelOperator::MeanHessianFunction Matern52::prepareMeanHessianVector(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto prepare = prepareMeanHessian(training, weights);
    if (!prepare) return {};
    return [prepare = std::move(prepare)](const Eigen::VectorXd& position,
                                          const Eigen::VectorXd& direction,
                                          Eigen::VectorXd& action) {
        const auto apply = prepare(position);
        return static_cast<bool>(apply) && apply(direction, action);
    };
}

bool Matern52::meanHessianVector(const Coord& training,
                                 const Eigen::VectorXd& weights,
                                 const Eigen::VectorXd& position,
                                 const Eigen::VectorXd& direction,
                                 Eigen::VectorXd& action) const
{
    if (position.size() != chart_->anchor().size() ||
        direction.size() != position.size() || !position.allFinite() ||
        !direction.allFinite()) {
        return false;
    }
    const auto prepare = prepareMeanHessian(training, weights);
    if (!prepare) return false;
    const auto apply = prepare(position);
    return static_cast<bool>(apply) && apply(direction, action);
}

std::shared_ptr<const KernelOperator> makeChartScalarKernel(
    std::shared_ptr<const geometry::CoordinateChart> chart,
    double magnitude_variance, double length_scale, ChartScalarKernel kernel)
{
    if (kernel == ChartScalarKernel::SquaredExponential) {
        return std::make_shared<Pullback>(std::move(chart), magnitude_variance,
                                          length_scale);
    }
    if (kernel == ChartScalarKernel::Matern52) {
        return std::make_shared<Matern52>(std::move(chart), magnitude_variance,
                                          length_scale);
    }
    throw std::invalid_argument("unknown chart scalar kernel");
}

}  // namespace gpr
