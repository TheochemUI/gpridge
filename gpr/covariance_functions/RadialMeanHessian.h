// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_RADIALMEANHESSIAN_H_
#define GPR_RADIALMEANHESSIAN_H_

#include <Eigen/Dense>
#include <cmath>
#include <memory>
#include <utility>

#include "KernelOperator.h"

namespace gpr::radial {

/// @brief Radial kernels with an energy and gradient mean Hessian.
///
/// Squared exponential is sf2 exp(-r^2 / (2 l^2)); Matern 5/2 is
/// sf2 (1 + s + s^2/3) exp(-s) with s = sqrt(5) r / l.
enum class Profile { SquaredExponential, Matern52 };

/// @brief Jet of a radial kernel and the factors of its mean Hessian.
///
/// At separation d, r = norm(d): f1 = k'/r, f2 = f1'/r, and the contraction
/// f3 (c . d) with f3 = f2'/r. Matern 5/2 has f3 ~ 1/r, but
/// norm(c . d) / r <= norm(c) and the term multiplies d d^T, so it
/// vanishes at r = 0 (scripts/derive_radial_mean_hessian.py).
struct Jet {
    double value;
    double f1;
    double f2;
    double f3_cd;
};

[[nodiscard]] inline Jet jet(Profile profile, double variance, double length,
                             double r, double cd) noexcept
{
    if (profile == Profile::SquaredExponential) {
        const double c = 1.0 / (length * length);
        const double value = variance * std::exp(-0.5 * c * r * r);
        return {value, -c * value, c * c * value, -c * c * c * value * cd};
    }
    const double a = std::sqrt(5.0) / length;
    const double s = a * r;
    const double decay = variance * std::exp(-s);
    const double a2 = a * a;
    return {decay * (1.0 + s + s * s / 3.0), -a2 / 3.0 * (1.0 + s) * decay,
            a2 * a2 / 3.0 * decay,
            r > 0.0 ? -a2 * a2 * a / 3.0 * decay * (cd / r) : 0.0};
}

/// @brief Rank-structured Hessian of a radial posterior mean.
///
/// m(q) = sum_j w_j k(norm(q - z_j)) + c_j . grad_{z_j} k in chart
/// coordinates. Its Hessian is
///     H = sum_j a_j I + B_j d_j d_j^T + C_j (c_j d_j^T + d_j c_j^T),
/// with d_j = q - z_j, a = w f1 - f2 (c.d), B = w f2 - f3 (c.d), C = -f2.
/// A query costs O(n r); each product O(n r); the dense Hessian O(n r^2).
class ChartMeanHessian {
public:
    struct Query {
        Eigen::MatrixXd separation;
        Eigen::VectorXd outer;
        Eigen::VectorXd cross;
        double identity = 0.0;
    };

    ChartMeanHessian(Profile profile, double variance, double length,
                     Eigen::MatrixXd centres, Eigen::VectorXd energy_weights,
                     Eigen::MatrixXd contractions)
        : profile_(profile),
          variance_(variance),
          length_(length),
          centres_(std::move(centres)),
          energy_weights_(std::move(energy_weights)),
          contractions_(std::move(contractions))
    {
    }

    [[nodiscard]] Eigen::Index rank() const noexcept
    {
        return centres_.cols();
    }

    [[nodiscard]] bool prepare(const Eigen::VectorXd& q, Query& query) const
    {
        if (q.size() != rank() || !q.allFinite()) return false;
        const Eigen::Index n = centres_.rows();
        query.separation = (-centres_).rowwise() + q.transpose();
        query.outer.resize(n);
        query.cross.resize(n);
        query.identity = 0.0;
        for (Eigen::Index j = 0; j < n; ++j) {
            const auto d = query.separation.row(j);
            const double cd = contractions_.row(j).dot(d);
            const Jet k = jet(profile_, variance_, length_, d.norm(), cd);
            const double w = energy_weights_(j);
            query.identity += w * k.f1 - k.f2 * cd;
            query.outer(j) = w * k.f2 - k.f3_cd;
            query.cross(j) = -k.f2;
        }
        return std::isfinite(query.identity) && query.outer.allFinite() &&
               query.cross.allFinite();
    }

    void apply(const Query& query, const Eigen::VectorXd& v,
               Eigen::VectorXd& action) const
    {
        const Eigen::VectorXd dv = query.separation * v;
        const Eigen::VectorXd cv = contractions_ * v;
        action = query.identity * v;
        action.noalias() +=
            query.separation.transpose() *
            (query.outer.cwiseProduct(dv) + query.cross.cwiseProduct(cv));
        action.noalias() +=
            contractions_.transpose() * query.cross.cwiseProduct(dv);
    }

    void dense(const Query& query, Eigen::MatrixXd& hessian) const
    {
        hessian.noalias() = query.separation.transpose() *
                            (query.outer.asDiagonal() * query.separation);
        const Eigen::MatrixXd mixed =
            query.separation.transpose() *
            (query.cross.asDiagonal() * contractions_);
        hessian += mixed + mixed.transpose();
        hessian.diagonal().array() += query.identity;
    }

private:
    Profile profile_;
    double variance_;
    double length_;
    Eigen::MatrixXd centres_;
    Eigen::VectorXd energy_weights_;
    Eigen::MatrixXd contractions_;
};

/// @brief Affine-chart expansion of a radial energy and gradient mean.
///
/// z = N^T (x - x0), whose Jacobian N^T is constant: the Cartesian
/// Hessian is N H_z N^T with no chart-curvature term.
class AffineChartMeanHessian
    : public std::enable_shared_from_this<AffineChartMeanHessian> {
public:
    /// @brief Build the expansion, or null when the chart is not affine.
    [[nodiscard]] static std::shared_ptr<const AffineChartMeanHessian> make(
        Profile profile, double variance, double length,
        const geometry::CoordinateChart& chart, const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights);

    [[nodiscard]] KernelOperator::HessianAction action(
        const Eigen::VectorXd& position) const;
    [[nodiscard]] bool dense(const Eigen::VectorXd& position,
                             Eigen::MatrixXd& hessian) const;

private:
    AffineChartMeanHessian(ChartMeanHessian hessian, Eigen::MatrixXd basis,
                           Eigen::VectorXd anchor)
        : hessian_(std::move(hessian)),
          basis_(std::move(basis)),
          anchor_(std::move(anchor))
    {
    }
    [[nodiscard]] bool query(const Eigen::VectorXd& position,
                             ChartMeanHessian::Query& prepared) const;

    ChartMeanHessian hessian_;
    Eigen::MatrixXd basis_;
    Eigen::VectorXd anchor_;
};

[[nodiscard]] KernelOperator::MeanHessianPreparation affineMeanHessian(
    std::shared_ptr<const AffineChartMeanHessian> expansion);
[[nodiscard]] KernelOperator::MeanHessianFunction affineMeanHessianVector(
    std::shared_ptr<const AffineChartMeanHessian> expansion);
[[nodiscard]] KernelOperator::MeanHessianMatrixFunction affineMeanHessianMatrix(
    std::shared_ptr<const AffineChartMeanHessian> expansion);

}  // namespace gpr::radial

#endif  // GPR_RADIALMEANHESSIAN_H_
