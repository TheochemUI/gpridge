// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "SpectralMaternPullbackKernel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace gpr {

namespace {

constexpr double kMachEps = std::numeric_limits<double>::epsilon();

void requirePositiveFinite(double value, const char* name)
{
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
}

void requireNonNegativeFinite(double value, const char* name)
{
    if (!(value >= 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be non-negative and finite");
    }
}

double computeAnchorChartScale(const geometry::CoordinateChart& chart)
{
    const Eigen::MatrixXd j0 = chart.jacobian(chart.anchor());
    if (!j0.allFinite()) {
        throw std::runtime_error(
            "SpectralMaternPullbackKernel anchor Jacobian is not finite");
    }
    const double frob_sq = j0.squaredNorm();
    const double denom =
        static_cast<double>(std::max<Eigen::Index>(1, chart.rank()));
    const double rms = std::sqrt(frob_sq / denom);
    return (rms > kMachEps && std::isfinite(rms)) ? rms : 1.0;
}

double oasShrinkage(double tr_a, double tr_a2, Eigen::Index p_dim,
                    Eigen::Index n_samples)
{
    if (p_dim <= 1 || n_samples == 0 || !(tr_a > kMachEps)) {
        return 1.0;
    }
    const double p = static_cast<double>(p_dim);
    const double n = static_cast<double>(n_samples);
    const double tr_sq = tr_a * tr_a;
    const double spread = tr_a2 - tr_sq / p;
    const double denom = (n + 1.0 - 2.0 / p) * spread;
    if (!(denom > kMachEps * tr_sq)) {
        return 1.0;
    }
    const double numer = (1.0 - 2.0 / p) * tr_a2 + tr_sq;
    return std::clamp(numer / denom, kMachEps, 1.0);
}

}  // namespace

SpectralMaternPullbackKernel::SpectralMaternPullbackKernel(
    std::shared_ptr<const geometry::CoordinateChart> chart, Config config)
    : chart_(std::move(chart)), smoothness_(config.smoothness)
{
    if (!chart_ || !chart_->valid()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel requires a valid coordinate chart");
    }
    requirePositiveFinite(config.magnitude_variance,
                          "kernel magnitude variance");
    requirePositiveFinite(config.length_scale, "kernel length scale");
    requireNonNegativeFinite(config.residual_variance,
                             "kernel residual variance");
    requirePositiveFinite(config.residual_length_scale,
                          "kernel residual length scale");
    if (!std::isfinite(config.chart_scale)) {
        throw std::invalid_argument("chart scale must be finite");
    }

    magnitude_variance_ = config.magnitude_variance;
    length_scale_ = config.length_scale;
    residual_variance_ = config.residual_variance;
    residual_length_scale_ = config.residual_length_scale;
    chart_scale_ = (config.chart_scale > 0.0)
                       ? config.chart_scale
                       : computeAnchorChartScale(*chart_);
}

double SpectralMaternPullbackKernel::oasResidualVariance(
    const geometry::CoordinateChart& chart, double magnitude_variance,
    double length_scale, double residual_length_scale, Smoothness smoothness,
    Eigen::Index horizontal_dim)
{
    if (!chart.valid()) {
        throw std::invalid_argument(
            "oasResidualVariance requires a valid coordinate chart");
    }
    requirePositiveFinite(magnitude_variance, "kernel magnitude variance");
    requirePositiveFinite(length_scale, "kernel length scale");
    requirePositiveFinite(residual_length_scale,
                          "kernel residual length scale");

    const Eigen::MatrixXd j0 = chart.jacobian(chart.anchor());
    if (!j0.allFinite()) {
        throw std::runtime_error(
            "oasResidualVariance anchor Jacobian is not finite");
    }
    const double s_phi = computeAnchorChartScale(chart);
    const Eigen::MatrixXd a = j0.transpose() * j0;
    const double tr_a = a.trace();
    const Eigen::Index k_horiz =
        (horizontal_dim > 0)
            ? horizontal_dim
            : std::max<Eigen::Index>(1, std::min(j0.rows(), j0.cols()));
    const double mean_sv2 =
        std::max(tr_a / static_cast<double>(k_horiz), kMachEps);
    const double row_thresh = kMachEps * mean_sv2;
    Eigen::Index active_rows = 0;
    for (Eigen::Index r = 0; r < j0.rows(); ++r) {
        if (j0.row(r).squaredNorm() > row_thresh) {
            ++active_rows;
        }
    }
    const double rho = oasShrinkage(tr_a, a.squaredNorm(), k_horiz,
                                    std::max<Eigen::Index>(1, active_rows));
    const double ratio = (rho >= 1.0 - kMachEps) ? 1.0 : (rho / (1.0 - rho));
    const double lambda_oas = ratio * mean_sv2;
    const double c_nu =
        (smoothness == Smoothness::Matern52) ? (5.0 / 3.0) : (7.0 / 5.0);
    const double scale_ratio = (residual_length_scale * residual_length_scale) /
                               (length_scale * length_scale * s_phi * s_phi);
    return (3.0 * c_nu / 5.0) * magnitude_variance * scale_ratio * lambda_oas;
}

void SpectralMaternPullbackKernel::setMagnitudeVariance(double value)
{
    requirePositiveFinite(value, "kernel magnitude variance");
    magnitude_variance_ = value;
}

void SpectralMaternPullbackKernel::setLengthScale(double value)
{
    requirePositiveFinite(value, "kernel length scale");
    length_scale_ = value;
}

void SpectralMaternPullbackKernel::setResidualVariance(double value)
{
    requireNonNegativeFinite(value, "kernel residual variance");
    residual_variance_ = value;
}

void SpectralMaternPullbackKernel::setResidualLengthScale(double value)
{
    requirePositiveFinite(value, "kernel residual length scale");
    residual_length_scale_ = value;
}

SpectralMaternPullbackKernel::RadialJets
SpectralMaternPullbackKernel::evaluateRadial(double q, double variance,
                                             Smoothness smoothness)
{
    const double q_clamped = std::max(0.0, q);
    if (smoothness == Smoothness::Matern52) {
        const double r = std::sqrt(5.0 * q_clamped);
        const double e = std::exp(-r);
        return RadialJets{
            variance * (1.0 + r + (r * r) / 3.0) * e,
            -(5.0 / 6.0) * variance * (1.0 + r) * e,
            (25.0 / 12.0) * variance * e,
            -(25.0 / 24.0) * variance * r * e,
        };
    }
    // Smoothness::Matern72 (nu = 7/2, C^3)
    const double r = std::sqrt(7.0 * q_clamped);
    const double r2 = r * r;
    const double e = std::exp(-r);
    return RadialJets{
        variance * (1.0 + r + 0.4 * r2 + (r2 * r) / 15.0) * e,
        -(7.0 / 30.0) * variance * (3.0 + 3.0 * r + r2) * e,
        (49.0 / 60.0) * variance * (1.0 + r) * e,
        -(49.0 / 120.0) * variance * r2 * e,
    };
}

double SpectralMaternPullbackKernel::radialChannelEntry(
    const RadialJets& jets, double q, double inv_l2, double left_delta,
    double right_delta, double tangent_inner, Eigen::Index left_channel,
    Eigen::Index right_channel, bool log_length_derivative)
{
    if (!log_length_derivative) {
        if (left_channel < 0 && right_channel < 0) {
            return jets.value;
        }
        if (left_channel < 0) {
            return -2.0 * inv_l2 * right_delta * jets.d1;
        }
        if (right_channel < 0) {
            return 2.0 * inv_l2 * left_delta * jets.d1;
        }
        return -4.0 * inv_l2 * inv_l2 * left_delta * right_delta * jets.d2 -
               2.0 * inv_l2 * tangent_inner * jets.d1;
    }

    if (left_channel < 0 && right_channel < 0) {
        return -2.0 * q * jets.d1;
    }
    const double c1 = jets.d1 + q * jets.d2;
    if (left_channel < 0) {
        return 4.0 * inv_l2 * right_delta * c1;
    }
    if (right_channel < 0) {
        return -4.0 * inv_l2 * left_delta * c1;
    }
    return 8.0 * inv_l2 * inv_l2 * left_delta * right_delta *
               (2.0 * jets.d2 + jets.q_d3) +
           4.0 * inv_l2 * tangent_inner * c1;
}

void SpectralMaternPullbackKernel::validateChannel(
    Eigen::Index channel, Eigen::Index dimensions) const
{
    if (channel < -1 || channel >= dimensions) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel channel is outside geometry "
            "dimension");
    }
}

std::vector<SpectralMaternPullbackKernel::ChartPoint>
SpectralMaternPullbackKernel::evaluatePoints(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (positions.cols() != dimensions || !positions.allFinite()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel positions have invalid shape or "
            "values");
    }
    const double inv_scale = 1.0 / chart_scale_;
    std::vector<ChartPoint> points;
    points.reserve(static_cast<std::size_t>(positions.rows()));
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        const Eigen::VectorXd x = positions.row(row).transpose();
        Eigen::VectorXd coords = chart_->coordinates(x);
        Eigen::MatrixXd jac = chart_->jacobian(x);
        if (coords.size() != chart_->rank() || jac.rows() != chart_->rank() ||
            jac.cols() != dimensions || !coords.allFinite() ||
            !jac.allFinite()) {
            throw std::runtime_error(
                "SpectralMaternPullbackKernel chart evaluation is invalid");
        }
        points.push_back(ChartPoint{x, coords * inv_scale, jac * inv_scale});
    }
    return points;
}

SpectralMaternPullbackKernel::PairBlock
SpectralMaternPullbackKernel::evaluatePairBlock(const ChartPoint& left,
                                                const ChartPoint& right) const
{
    const Eigen::Index dim = left.cartesian.size();
    PairBlock out;
    out.ee = 0.0;
    out.eg = Eigen::RowVectorXd::Zero(dim);
    out.ge = Eigen::VectorXd::Zero(dim);
    out.gg = Eigen::MatrixXd::Zero(dim, dim);

    const bool want_pullback =
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogMagnitudeVariance ||
         derivative_ == Derivative::LogLengthScale);
    if (want_pullback) {
        const Eigen::VectorXd delta = left.coordinates - right.coordinates;
        const double inv_l2 = 1.0 / (length_scale_ * length_scale_);
        const double q = inv_l2 * delta.squaredNorm();
        const RadialJets jets =
            evaluateRadial(q, magnitude_variance_, smoothness_);
        const Eigen::VectorXd dL = left.jacobian.transpose() * delta;
        const Eigen::VectorXd dR = right.jacobian.transpose() * delta;
        const Eigen::MatrixXd gram = left.jacobian.transpose() * right.jacobian;
        const Eigen::MatrixXd outer_lr = dL * dR.transpose();

        if (derivative_ != Derivative::LogLengthScale) {
            out.ee += jets.value;
            out.eg.noalias() += (-2.0 * inv_l2 * jets.d1) * dR.transpose();
            out.ge.noalias() += (2.0 * inv_l2 * jets.d1) * dL;
            out.gg.noalias() += (-4.0 * inv_l2 * inv_l2 * jets.d2) * outer_lr;
            out.gg.noalias() += (-2.0 * inv_l2 * jets.d1) * gram;
        } else {
            const double c1 = jets.d1 + q * jets.d2;
            out.ee += -2.0 * q * jets.d1;
            out.eg.noalias() += (4.0 * inv_l2 * c1) * dR.transpose();
            out.ge.noalias() += (-4.0 * inv_l2 * c1) * dL;
            out.gg.noalias() +=
                (8.0 * inv_l2 * inv_l2 * (2.0 * jets.d2 + jets.q_d3)) *
                outer_lr;
            out.gg.noalias() += (4.0 * inv_l2 * c1) * gram;
        }
    }

    const bool want_residual =
        (residual_variance_ > 0.0) &&
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogResidualVariance ||
         derivative_ == Derivative::LogResidualLengthScale);
    if (want_residual) {
        const Eigen::VectorXd dx = left.cartesian - right.cartesian;
        const double inv_lp2 =
            1.0 / (residual_length_scale_ * residual_length_scale_);
        const double q_iso = inv_lp2 * dx.squaredNorm();
        const RadialJets iso_jets =
            evaluateRadial(q_iso, residual_variance_, Smoothness::Matern52);
        const Eigen::MatrixXd outer_x = dx * dx.transpose();

        if (derivative_ != Derivative::LogResidualLengthScale) {
            out.ee += iso_jets.value;
            out.eg.noalias() += (-2.0 * inv_lp2 * iso_jets.d1) * dx.transpose();
            out.ge.noalias() += (2.0 * inv_lp2 * iso_jets.d1) * dx;
            out.gg.noalias() +=
                (-4.0 * inv_lp2 * inv_lp2 * iso_jets.d2) * outer_x;
            out.gg.diagonal().array() += -2.0 * inv_lp2 * iso_jets.d1;
        } else {
            const double ic1 = iso_jets.d1 + q_iso * iso_jets.d2;
            out.ee += -2.0 * q_iso * iso_jets.d1;
            out.eg.noalias() += (4.0 * inv_lp2 * ic1) * dx.transpose();
            out.ge.noalias() += (-4.0 * inv_lp2 * ic1) * dx;
            out.gg.noalias() += (8.0 * inv_lp2 * inv_lp2 *
                                 (2.0 * iso_jets.d2 + iso_jets.q_d3)) *
                                outer_x;
            out.gg.diagonal().array() += 4.0 * inv_lp2 * ic1;
        }
    }

    return out;
}

double SpectralMaternPullbackKernel::pairEntry(const ChartPoint& left,
                                               const ChartPoint& right,
                                               Eigen::Index left_channel,
                                               Eigen::Index right_channel) const
{
    double result = 0.0;
    const bool want_pullback =
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogMagnitudeVariance ||
         derivative_ == Derivative::LogLengthScale);
    if (want_pullback) {
        const Eigen::VectorXd delta = left.coordinates - right.coordinates;
        const double inv_l2 = 1.0 / (length_scale_ * length_scale_);
        const double q = inv_l2 * delta.squaredNorm();
        const RadialJets jets =
            evaluateRadial(q, magnitude_variance_, smoothness_);
        const double left_delta =
            left_channel < 0 ? 0.0 : left.jacobian.col(left_channel).dot(delta);
        const double right_delta =
            right_channel < 0 ? 0.0
                              : right.jacobian.col(right_channel).dot(delta);
        const double tangent =
            (left_channel < 0 || right_channel < 0)
                ? 0.0
                : left.jacobian.col(left_channel)
                      .dot(right.jacobian.col(right_channel));
        result += radialChannelEntry(jets, q, inv_l2, left_delta, right_delta,
                                     tangent, left_channel, right_channel,
                                     derivative_ == Derivative::LogLengthScale);
    }

    const bool want_residual =
        (residual_variance_ > 0.0) &&
        (derivative_ == Derivative::Value ||
         derivative_ == Derivative::LogResidualVariance ||
         derivative_ == Derivative::LogResidualLengthScale);
    if (want_residual) {
        const Eigen::VectorXd dx = left.cartesian - right.cartesian;
        const double inv_lp2 =
            1.0 / (residual_length_scale_ * residual_length_scale_);
        const double q_iso = inv_lp2 * dx.squaredNorm();
        const RadialJets iso_jets =
            evaluateRadial(q_iso, residual_variance_, Smoothness::Matern52);
        const double dx_l = left_channel < 0 ? 0.0 : dx(left_channel);
        const double dx_r = right_channel < 0 ? 0.0 : dx(right_channel);
        const double eye =
            (left_channel >= 0 && left_channel == right_channel) ? 1.0 : 0.0;
        result += radialChannelEntry(
            iso_jets, q_iso, inv_lp2, dx_l, dx_r, eye, left_channel,
            right_channel, derivative_ == Derivative::LogResidualLengthScale);
    }

    return result;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::localGradientMetric(
    const Eigen::VectorXd& position) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (position.size() != dimensions || !position.allFinite()) {
        throw std::invalid_argument(
            "localGradientMetric position has invalid shape or values");
    }
    const Eigen::MatrixXd jac = chart_->jacobian(position) / chart_scale_;
    const double c_nu =
        (smoothness_ == Smoothness::Matern52) ? (5.0 / 3.0) : (7.0 / 5.0);
    const double alpha =
        c_nu * magnitude_variance_ / (length_scale_ * length_scale_);
    Eigen::MatrixXd metric = alpha * (jac.transpose() * jac);
    if (residual_variance_ > 0.0) {
        const double beta = (5.0 / 3.0) * residual_variance_ /
                            (residual_length_scale_ * residual_length_scale_);
        metric.diagonal().array() += beta;
    }
    return metric;
}

double SpectralMaternPullbackKernel::effectiveMetricRegularization()
    const noexcept
{
    if (residual_variance_ <= 0.0) {
        return 0.0;
    }
    const double c_nu =
        (smoothness_ == Smoothness::Matern52) ? (5.0 / 3.0) : (7.0 / 5.0);
    const double alpha =
        c_nu * magnitude_variance_ /
        (length_scale_ * length_scale_ * chart_scale_ * chart_scale_);
    const double beta = (5.0 / 3.0) * residual_variance_ /
                        (residual_length_scale_ * residual_length_scale_);
    return beta / alpha;
}

Eigen::VectorXd SpectralMaternPullbackKernel::energyDiagonal(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    if (positions.cols() != dimensions || !positions.allFinite()) {
        throw std::invalid_argument(
            "SpectralMaternPullbackKernel positions have invalid shape or "
            "values");
    }
    double diag = 0.0;
    switch (derivative_) {
        case Derivative::Value:
            diag = magnitude_variance_ + residual_variance_;
            break;
        case Derivative::LogMagnitudeVariance:
            diag = magnitude_variance_;
            break;
        case Derivative::LogResidualVariance:
            diag = residual_variance_;
            break;
        case Derivative::LogLengthScale:
        case Derivative::LogResidualLengthScale:
            diag = 0.0;
            break;
    }
    return Eigen::VectorXd::Constant(positions.rows(), diag);
}

Eigen::MatrixXd SpectralMaternPullbackKernel::covarianceBlock(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
    Eigen::Index right_channel) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    validateChannel(left_channel, dimensions);
    validateChannel(right_channel, dimensions);
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    Eigen::MatrixXd block(left_positions.rows(), right_positions.rows());
    for (Eigen::Index i = 0; i < block.rows(); ++i) {
        for (Eigen::Index j = 0; j < block.cols(); ++j) {
            block(i, j) = pairEntry(left[static_cast<std::size_t>(i)],
                                    right[static_cast<std::size_t>(j)],
                                    left_channel, right_channel);
        }
    }
    return block;
}

Eigen::MatrixXd
SpectralMaternPullbackKernel::jointEnergyGradientCrossCovariance(
    const Eigen::MatrixXd& left_positions,
    const Eigen::MatrixXd& right_positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto left = evaluatePoints(left_positions);
    const auto right = evaluatePoints(right_positions);
    const Eigen::Index n_left = left_positions.rows();
    const Eigen::Index n_right = right_positions.rows();
    const Eigen::Index n_channels = 1 + dimensions;

    Eigen::MatrixXd cov(n_channels * n_left, n_channels * n_right);
    for (Eigen::Index i = 0; i < n_left; ++i) {
        for (Eigen::Index j = 0; j < n_right; ++j) {
            const PairBlock blk =
                evaluatePairBlock(left[static_cast<std::size_t>(i)],
                                  right[static_cast<std::size_t>(j)]);
            cov(i, j) = blk.ee;
            for (Eigen::Index d = 0; d < dimensions; ++d) {
                cov(i, (1 + d) * n_right + j) = blk.eg(d);
                cov((1 + d) * n_left + i, j) = blk.ge(d);
            }
            for (Eigen::Index dl = 0; dl < dimensions; ++dl) {
                const Eigen::Index row = (1 + dl) * n_left + i;
                for (Eigen::Index dr = 0; dr < dimensions; ++dr) {
                    cov(row, (1 + dr) * n_right + j) = blk.gg(dl, dr);
                }
            }
        }
    }
    return cov;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::jointEnergyGradientCovariance(
    const Eigen::MatrixXd& positions) const
{
    const Eigen::Index dimensions = chart_->anchor().size();
    const auto points = evaluatePoints(positions);
    const Eigen::Index n = positions.rows();
    const Eigen::Index n_channels = 1 + dimensions;

    Eigen::MatrixXd cov(n_channels * n, n_channels * n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i; j < n; ++j) {
            const PairBlock blk =
                evaluatePairBlock(points[static_cast<std::size_t>(i)],
                                  points[static_cast<std::size_t>(j)]);
            cov(i, j) = blk.ee;
            cov(j, i) = blk.ee;
            for (Eigen::Index d = 0; d < dimensions; ++d) {
                const Eigen::Index ri = (1 + d) * n + i;
                const Eigen::Index rj = (1 + d) * n + j;
                cov(i, rj) = blk.eg(d);
                cov(rj, i) = blk.eg(d);
                cov(ri, j) = blk.ge(d);
                cov(j, ri) = blk.ge(d);
            }
            for (Eigen::Index dl = 0; dl < dimensions; ++dl) {
                const Eigen::Index ri = (1 + dl) * n + i;
                const Eigen::Index rj_t = (1 + dl) * n + j;
                for (Eigen::Index dr = 0; dr < dimensions; ++dr) {
                    const double val = blk.gg(dl, dr);
                    cov(ri, (1 + dr) * n + j) = val;
                    if (i != j) {
                        cov((1 + dr) * n + j, ri) = val;
                    }
                    (void)rj_t;
                }
            }
        }
    }
    return cov;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::jointEnergyForceCovariance(
    const Eigen::MatrixXd& positions) const
{
    Eigen::MatrixXd cov = jointEnergyGradientCovariance(positions);
    const Eigen::Index n = positions.rows();
    if (cov.rows() > n) {
        // Flip signs of E-F and F-E off-diagonal blocks (F = -G).
        cov.topRightCorner(n, cov.cols() - n) *= -1.0;
        cov.bottomLeftCorner(cov.rows() - n, n) *= -1.0;
    }
    return cov;
}

Eigen::MatrixXd SpectralMaternPullbackKernel::spectralFeatureMatrix(
    const Eigen::MatrixXd& positions, Eigen::Index n_features,
    std::uint64_t seed) const
{
    if (n_features <= 0) {
        throw std::invalid_argument(
            "spectralFeatureMatrix requires n_features > 0");
    }
    const auto points = evaluatePoints(positions);
    const Eigen::Index n_pts = positions.rows();
    const Eigen::Index dims = chart_->anchor().size();
    const Eigen::Index rank = chart_->rank();
    const Eigen::Index n_rows = (1 + dims) * n_pts;
    const bool has_residual = (residual_variance_ > 0.0);
    const Eigen::Index total_cols =
        has_residual ? (2 * n_features) : n_features;

    Eigen::MatrixXd psi = Eigen::MatrixXd::Zero(n_rows, total_cols);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> phase_dist(
        0.0, 2.0 * std::numbers::pi_v<double>);

    // 1. Pullback Student-t Bochner RFF block:
    //    omega_m = (sqrt(nu) / (l * sqrt(u_m))) * z_m,  u_m ~ Gamma(nu, 1)
    const double nu = (smoothness_ == Smoothness::Matern52) ? 2.5 : 3.5;
    std::gamma_distribution<double> gamma_pull(nu, 1.0);
    const double amp_pull =
        std::sqrt(2.0 * magnitude_variance_ / static_cast<double>(n_features));
    const double sqrt_nu_over_l = std::sqrt(nu) / length_scale_;

    Eigen::VectorXd omega(rank);
    for (Eigen::Index m = 0; m < n_features; ++m) {
        const double u = std::max(kMachEps, gamma_pull(rng));
        const double scale = sqrt_nu_over_l / std::sqrt(u);
        for (Eigen::Index r = 0; r < rank; ++r) {
            omega(r) = scale * normal(rng);
        }
        const double phase = phase_dist(rng);
        for (Eigen::Index i = 0; i < n_pts; ++i) {
            const auto& pt = points[static_cast<std::size_t>(i)];
            const double arg = omega.dot(pt.coordinates) + phase;
            psi(i, m) = amp_pull * std::cos(arg);
            const double grad_coeff = -amp_pull * std::sin(arg);
            const Eigen::VectorXd jt_omega = pt.jacobian.transpose() * omega;
            for (Eigen::Index d = 0; d < dims; ++d) {
                psi((1 + d) * n_pts + i, m) = grad_coeff * jt_omega(d);
            }
        }
    }

    // 2. Nullspace-completing isotropic Cartesian Matern-5/2 RFF block
    if (has_residual) {
        std::gamma_distribution<double> gamma_iso(2.5, 1.0);
        const double amp_iso = std::sqrt(2.0 * residual_variance_ /
                                         static_cast<double>(n_features));
        const double sqrt_52_over_lp = std::sqrt(2.5) / residual_length_scale_;
        Eigen::VectorXd omega_iso(dims);
        for (Eigen::Index m = 0; m < n_features; ++m) {
            const double u = std::max(kMachEps, gamma_iso(rng));
            const double scale = sqrt_52_over_lp / std::sqrt(u);
            for (Eigen::Index d = 0; d < dims; ++d) {
                omega_iso(d) = scale * normal(rng);
            }
            const double phase = phase_dist(rng);
            const Eigen::Index col = n_features + m;
            for (Eigen::Index i = 0; i < n_pts; ++i) {
                const auto& pt = points[static_cast<std::size_t>(i)];
                const double arg = omega_iso.dot(pt.cartesian) + phase;
                psi(i, col) = amp_iso * std::cos(arg);
                const double grad_coeff = -amp_iso * std::sin(arg);
                for (Eigen::Index d = 0; d < dims; ++d) {
                    psi((1 + d) * n_pts + i, col) = grad_coeff * omega_iso(d);
                }
            }
        }
    }

    return psi;
}

}  // namespace gpr
