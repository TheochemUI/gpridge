// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "Matern52.h"

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpr {

namespace {

using ExtendedVector = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
using ExtendedMatrix =
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;

void requirePositiveFinite(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
}

struct Matern52PreparedHessian {
    Eigen::MatrixXd jacobian;
    Eigen::MatrixXd delta_mat;   // (n x rank): q(x) - q(x_i)
    Eigen::MatrixXd b_mat;       // (n x rank): J_i * w_{G, i}
    Eigen::VectorXd psi_vec;     // (n)
    Eigen::VectorXd energy_psi;  // (n): w_{E, i} * psi_i
    Eigen::VectorXd
        chi_db;  // (n): (rho * psi_i / r_i) * (delta_i . b_i) (0 at r_i == 0)
    Eigen::VectorXd gradient_q;  // (rank)
    double scalar_identity =
        0.0;  // -sum_i (w_{E,i} * phi_i + psi_i * (delta_i . b_i))
    bool affine_chart = false;
};

void buildMatern52PreparedHessian(const geometry::CoordinateChart& chart,
                                  double magnitude_variance,
                                  double length_scale,
                                  const std::vector<Eigen::VectorXd>& train_q,
                                  const std::vector<Eigen::VectorXd>& train_b,
                                  const Eigen::VectorXd& energy_weights,
                                  const Eigen::VectorXd& position,
                                  Matern52PreparedHessian& out)
{
    const Eigen::Index n = static_cast<Eigen::Index>(train_q.size());
    const Eigen::VectorXd q = chart.coordinates(position);
    out.jacobian = chart.jacobian(position);
    const Eigen::Index rank = q.size();
    out.delta_mat.resize(n, rank);
    out.b_mat.resize(n, rank);
    out.psi_vec.resize(n);
    out.energy_psi.resize(n);
    out.chi_db.resize(n);
    out.affine_chart =
        dynamic_cast<const geometry::AffineCoordinateChart*>(&chart) != nullptr;

    const long double rho =
        std::sqrt(5.0L) / static_cast<long double>(length_scale);
    const long double rho2_3 = (rho * rho) / 3.0L;
    const long double rho4_3 = (rho * rho * rho * rho) / 3.0L;
    const long double sf2 = static_cast<long double>(magnitude_variance);

    ExtendedVector grad_q = ExtendedVector::Zero(rank);
    long double scalar_id = 0.0L;
    for (Eigen::Index i = 0; i < n; ++i) {
        const ExtendedVector delta =
            (q - train_q[static_cast<std::size_t>(i)]).cast<long double>();
        const ExtendedVector b =
            train_b[static_cast<std::size_t>(i)].cast<long double>();
        const long double r = std::sqrt(delta.squaredNorm());
        const long double scaled = rho * r;
        const long double decay = std::exp(-scaled);
        const long double phi = sf2 * rho2_3 * (1.0L + scaled) * decay;
        const long double psi = sf2 * rho4_3 * decay;
        const long double wE = static_cast<long double>(energy_weights(i));
        const long double db = delta.dot(b);
        const long double c_id = wE * phi + psi * db;

        scalar_id -= c_id;
        grad_q += phi * b - c_id * delta;

        out.delta_mat.row(i) = delta.cast<double>().transpose();
        out.b_mat.row(i) = b.cast<double>().transpose();
        out.psi_vec(i) = static_cast<double>(psi);
        out.energy_psi(i) = static_cast<double>(wE * psi);
        // Smooth at r = 0: (delta . b) / r = (delta_hat . b) is bounded, and
        // multiplying by delta * (delta . v) adds O(r^2) -> 0.
        out.chi_db(i) =
            r > 0.0L ? static_cast<double>((rho * psi / r) * db) : 0.0;
    }
    out.gradient_q = grad_q.cast<double>();
    out.scalar_identity = static_cast<double>(scalar_id);
}

void applyMatern52ChartHessianBlock(const Matern52PreparedHessian& state,
                                    const Eigen::MatrixXd& directions,
                                    Eigen::MatrixXd& result_out)
{
    const Eigen::MatrixXd vq = state.jacobian * directions;  // (rank x K)
    const Eigen::MatrixXd dv = state.delta_mat * vq;         // (n x K)
    const Eigen::MatrixXd bv = state.b_mat * vq;             // (n x K)

    // H_q * vq = scalar_identity * vq
    //            + delta_mat^T * (energy_psi * dv - psi * bv + chi_db * dv)
    //            - b_mat^T * (psi * dv)
    Eigen::MatrixXd hq = state.scalar_identity * vq;
    const Eigen::MatrixXd delta_coeff =
        (dv.array().colwise() * (state.energy_psi + state.chi_db).array() -
         bv.array().colwise() * state.psi_vec.array())
            .matrix();
    const Eigen::MatrixXd b_coeff =
        -(dv.array().colwise() * state.psi_vec.array()).matrix();
    hq.noalias() += state.delta_mat.transpose() * delta_coeff;
    hq.noalias() += state.b_mat.transpose() * b_coeff;
    result_out.noalias() = state.jacobian.transpose() * hq;
}

// d/dt |_{0} J(x + t v)^T grad_q, from the chart's analytic directional
// Jacobian. A missing or undefined derivative refuses; the Jacobian is not
// differenced.
bool addNonAffineChartCurvature(const geometry::CoordinateChart& chart,
                                const Eigen::VectorXd& position,
                                const Eigen::VectorXd& gradient_q,
                                const Eigen::VectorXd& direction,
                                Eigen::Ref<Eigen::VectorXd> out)
{
    if (!(direction.norm() > 0.0)) return true;
    if (!chart.providesDirectionalJacobian()) return false;
    Eigen::MatrixXd curvature;
    try {
        curvature = chart.directionalJacobian(position, direction);
    } catch (const geometry::UndefinedInternalCoordinate&) {
        return false;
    }
    if (curvature.rows() != gradient_q.size() ||
        curvature.cols() != out.size() || !curvature.allFinite())
        return false;
    out.noalias() += curvature.transpose() * gradient_q;
    return out.allFinite();
}

std::optional<Eigen::MatrixXd> nonAffineChartHessian(
    const geometry::CoordinateChart& chart, const Eigen::VectorXd& position,
    const Eigen::VectorXd& gradient_q, Eigen::Index dof)
{
    if (!chart.providesDirectionalJacobian()) return std::nullopt;
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(dof, dof);
    for (Eigen::Index c = 0; c < dof; ++c) {
        if (!addNonAffineChartCurvature(chart, position, gradient_q,
                                        Eigen::VectorXd::Unit(dof, c),
                                        hessian.col(c)))
            return std::nullopt;
    }
    hessian = 0.5 * (hessian + hessian.transpose()).eval();
    if (!hessian.allFinite()) return std::nullopt;
    return hessian;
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
    const double decay = std::exp(-scaled);
    // sf2 * (1 + sqrt(5) r/l + 5 r^2 / (3 l^2)) * exp(-sqrt(5) r/l).
    const double kernel =
        magnitude_variance_ * (1.0 + scaled + (scaled * scaled) / 3.0) * decay;
    if (left_channel < 0 && right_channel < 0) return kernel;

    const double phi =
        magnitude_variance_ * (rho * rho / 3.0) * (1.0 + scaled) * decay;
    const double left_delta =
        left_channel < 0 ? 0.0 : left.jacobian.col(left_channel).dot(delta);
    const double right_delta =
        right_channel < 0 ? 0.0 : right.jacobian.col(right_channel).dot(delta);
    if (left_channel < 0) return phi * right_delta;
    if (right_channel < 0) return -phi * left_delta;
    const double tangent =
        left.jacobian.col(left_channel).dot(right.jacobian.col(right_channel));
    const double outer =
        magnitude_variance_ * (rho * rho * rho * rho / 3.0) * decay;
    return phi * tangent - outer * left_delta * right_delta;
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

bool Matern52::meanHessianVector(const Coord& training,
                                 const Eigen::VectorXd& weights,
                                 const Eigen::VectorXd& position,
                                 const Eigen::VectorXd& direction,
                                 Eigen::VectorXd& action) const
{
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = position.size();
    if (n <= 0 || dof <= 0 || training.cols() != dof ||
        weights.size() != n * (dof + 1) || direction.size() != dof ||
        !training.allFinite() || !weights.allFinite() ||
        !position.allFinite() || !direction.allFinite())
        return false;
    auto prepare = prepareMeanHessian(training, weights);
    if (!prepare) return false;
    auto apply = prepare(position);
    return apply && apply(direction, action);
}

KernelOperator::MeanHessianPreparation Matern52::prepareMeanHessian(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    auto prepare_block = prepareMeanHessianBlock(training, weights);
    if (!prepare_block) return {};
    const Eigen::Index dof = training.cols();
    return [prepare_block = std::move(prepare_block),
            dof](const Eigen::VectorXd& position) -> HessianAction {
        auto block_action = prepare_block(position);
        if (!block_action) return {};
        return [block_action = std::move(block_action), dof](
                   const Eigen::VectorXd& direction, Eigen::VectorXd& action) {
            if (direction.size() != dof || !direction.allFinite()) return false;
            Eigen::MatrixXd dirs(dof, 1);
            dirs.col(0) = direction;
            Eigen::MatrixXd out;
            if (!block_action(dirs, out) || out.rows() != dof ||
                out.cols() != 1)
                return false;
            action = out.col(0);
            return action.allFinite();
        };
    };
}

KernelOperator::MeanHessianBlockPreparation Matern52::prepareMeanHessianBlock(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = training.cols();
    if (!chart_->providesDirectionalJacobian() || n <= 0 || dof <= 0 ||
        dof != chart_->anchor().size() || weights.size() != n * (dof + 1) ||
        !training.allFinite() || !weights.allFinite())
        return {};
    struct Basis {
        std::vector<Eigen::VectorXd> train_q;
        std::vector<Eigen::VectorXd> train_b;
        Eigen::VectorXd energy_weights;
    };
    auto basis = std::make_shared<Basis>();
    basis->train_q.reserve(static_cast<std::size_t>(n));
    basis->train_b.reserve(static_cast<std::size_t>(n));
    basis->energy_weights = weights.head(n);
    const auto points = evaluatePoints(training);
    for (Eigen::Index row = 0; row < n; ++row) {
        Eigen::VectorXd coeff(dof);
        for (Eigen::Index d = 0; d < dof; ++d)
            coeff(d) = weights((d + 1) * n + row);
        const auto& pt = points[static_cast<std::size_t>(row)];
        basis->train_q.push_back(pt.coordinates);
        basis->train_b.push_back(pt.jacobian * coeff);
    }
    const auto chart = chart_;
    const double sf2 = magnitude_variance_;
    const double ls = length_scale_;
    return [chart, sf2, ls, basis = std::move(basis),
            dof](const Eigen::VectorXd& position) -> HessianBlockAction {
        if (position.size() != dof || !position.allFinite()) return {};
        auto state = std::make_shared<Matern52PreparedHessian>();
        buildMatern52PreparedHessian(*chart, sf2, ls, basis->train_q,
                                     basis->train_b, basis->energy_weights,
                                     position, *state);
        Eigen::MatrixXd chart_hessian = Eigen::MatrixXd::Zero(dof, dof);
        if (!state->affine_chart) {
            const auto chart_term =
                nonAffineChartHessian(*chart, position, state->gradient_q, dof);
            if (!chart_term) return {};
            chart_hessian = *chart_term;
        }
        return
            [chart_hessian, state = std::move(state), dof](
                const Eigen::MatrixXd& directions, Eigen::MatrixXd& actions) {
                if (directions.rows() != dof || directions.cols() == 0 ||
                    !directions.allFinite())
                    return false;
                applyMatern52ChartHessianBlock(*state, directions, actions);
                actions.noalias() += chart_hessian * directions;
                return actions.allFinite();
            };
    };
}

KernelOperator::MeanHessianMatrixFunction Matern52::prepareMeanHessianMatrix(
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const
{
    const Eigen::Index n = training.rows();
    const Eigen::Index dof = training.cols();
    if (!chart_->providesDirectionalJacobian() || n <= 0 || dof <= 0 ||
        dof != chart_->anchor().size() || weights.size() != n * (dof + 1) ||
        !training.allFinite() || !weights.allFinite())
        return {};
    struct Basis {
        std::vector<Eigen::VectorXd> train_q;
        std::vector<Eigen::VectorXd> train_b;
        Eigen::VectorXd energy_weights;
    };
    auto basis = std::make_shared<Basis>();
    basis->train_q.reserve(static_cast<std::size_t>(n));
    basis->train_b.reserve(static_cast<std::size_t>(n));
    basis->energy_weights = weights.head(n);
    const auto points = evaluatePoints(training);
    for (Eigen::Index row = 0; row < n; ++row) {
        Eigen::VectorXd coeff(dof);
        for (Eigen::Index d = 0; d < dof; ++d)
            coeff(d) = weights((d + 1) * n + row);
        const auto& pt = points[static_cast<std::size_t>(row)];
        basis->train_q.push_back(pt.coordinates);
        basis->train_b.push_back(pt.jacobian * coeff);
    }
    const auto chart = chart_;
    const double sf2 = magnitude_variance_;
    const double ls = length_scale_;
    return [chart, sf2, ls, basis = std::move(basis), dof](
               const Eigen::VectorXd& position, Eigen::MatrixXd& hessian) {
        if (position.size() != dof || !position.allFinite())
            return MeanHessianStatus::Refused;
        Matern52PreparedHessian state;
        buildMatern52PreparedHessian(*chart, sf2, ls, basis->train_q,
                                     basis->train_b, basis->energy_weights,
                                     position, state);
        // Structured rank-2N + scalar-metric assembly in chart space:
        // H_q = scalar_id * I + D^T diag(energy_psi + chi_db) D
        //       - D^T diag(psi) B - B^T diag(psi) D
        const Eigen::MatrixXd& J = state.jacobian;
        const Eigen::MatrixXd DJ = state.delta_mat * J;  // (n x dof)
        const Eigen::MatrixXd BJ = state.b_mat * J;      // (n x dof)
        hessian.noalias() = state.scalar_identity * (J.transpose() * J);
        const Eigen::MatrixXd d_weighted =
            (DJ.array().colwise() * (state.energy_psi + state.chi_db).array() -
             BJ.array().colwise() * state.psi_vec.array())
                .matrix();
        const Eigen::MatrixXd b_weighted =
            -(DJ.array().colwise() * state.psi_vec.array()).matrix();
        hessian.noalias() += DJ.transpose() * d_weighted;
        hessian.noalias() += BJ.transpose() * b_weighted;
        if (!state.affine_chart) {
            const auto chart_term =
                nonAffineChartHessian(*chart, position, state.gradient_q, dof);
            if (!chart_term) return MeanHessianStatus::Refused;
            hessian.noalias() += *chart_term;
        }
        hessian = 0.5 * (hessian + hessian.transpose()).eval();
        return hessian.allFinite() ? MeanHessianStatus::Computed
                                   : MeanHessianStatus::Refused;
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
