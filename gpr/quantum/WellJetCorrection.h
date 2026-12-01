// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "PotentialPath.h"
namespace gpr::quantum {
// A compact C2 correction matches a surrogate's value, gradient and curvature
// at the reference well. Coordinates and radii use the same mass metric.
class WellJetCorrection {
    double energy_, inner2_, outer2_, span2_;
    Eigen::VectorXd gradient_;
    Eigen::MatrixXd curvature_;
    struct Window {
        double value, first, second;
    };
    static void require(bool valid, const char* message)
    {
        if (!valid) throw std::invalid_argument(message);
    }
    double squaredRadius(const Eigen::VectorXd& q) const
    {
        require(q.size() == gradient_.size() && q.allFinite(),
                "Well correction coordinate dimensions or values differ");
        const double u = q.squaredNorm();
        require(std::isfinite(u), "Well correction radius is nonfinite");
        return u;
    }
    Window window(double u) const
    {
        if (u <= inner2_) return {1., 0., 0.};
        if (u >= outer2_) return {0., 0., 0.};
        const double t = (u - inner2_) / span2_, one = 1 - t;
        return {one * one * one * (1 + 3 * t + 6 * t * t),
                -30 * t * t * one * one / span2_,
                -60 * t * one * (1 - 2 * t) / (span2_ * span2_)};
    }

public:
    WellJetCorrection(const PotentialEvaluation& original,
                      const Eigen::MatrixXd& originalHessian,
                      const PotentialEvaluation& reference,
                      const Eigen::MatrixXd& referenceHessian,
                      double innerRadius, double outerRadius)
    {
        const auto d = reference.gradient.size();
        require(d > 0 && original.gradient.size() == d &&
                    original.gradient.allFinite() &&
                    reference.gradient.allFinite() &&
                    std::isfinite(original.energy) &&
                    std::isfinite(reference.energy),
                "Finite matching well values and gradients required");
        for (const auto* h: {&originalHessian, &referenceHessian})
            require(h->rows() == d && h->cols() == d && h->allFinite() &&
                        (*h - h->transpose()).norm() <=
                            1e-10 * std::max(1., h->norm()),
                    "Finite symmetric matching well curvature required");
        require(Eigen::LLT<Eigen::MatrixXd>(referenceHessian).info() ==
                    Eigen::Success,
                "Positive reference well curvature required");
        require(std::isfinite(innerRadius) && std::isfinite(outerRadius) &&
                    innerRadius > 0 && outerRadius > innerRadius,
                "Positive ordered compact well radii required");
        inner2_ = innerRadius * innerRadius;
        outer2_ = outerRadius * outerRadius;
        span2_ = outer2_ - inner2_;
        require(inner2_ > 0 && std::isfinite(outer2_) && span2_ > 0,
                "Compact well radius range is invalid");
        energy_ = reference.energy - original.energy;
        gradient_ = reference.gradient - original.gradient;
        curvature_ = referenceHessian - originalHessian;
    }
    PotentialEvaluation evaluate(const Eigen::VectorXd& q,
                                 const PotentialEvaluation& original) const
    {
        const auto d = gradient_.size();
        require(original.gradient.size() == d &&
                    original.gradient.allFinite() &&
                    std::isfinite(original.energy),
                "Finite matching surrogate value and gradient required");
        const double u = squaredRadius(q);
        if (u >= outer2_) return original;
        const auto w = window(u);
        const Eigen::VectorXd g = gradient_ + curvature_ * q;
        const double value =
            energy_ + gradient_.dot(q) + .5 * q.dot(curvature_ * q);
        return {original.energy + w.value * value,
                Eigen::VectorXd(original.gradient + w.value * g +
                                2 * w.first * value * q)};
    }
    Eigen::MatrixXd hessian(const Eigen::VectorXd& q,
                            const Eigen::MatrixXd& original) const
    {
        const auto d = gradient_.size();
        require(original.rows() == d && original.cols() == d &&
                    original.allFinite(),
                "Finite matching surrogate Hessian required");
        const double u = squaredRadius(q);
        if (u >= outer2_) return original;
        const auto w = window(u);
        const Eigen::VectorXd g = gradient_ + curvature_ * q;
        const double value =
            energy_ + gradient_.dot(q) + .5 * q.dot(curvature_ * q);
        return Eigen::MatrixXd(
            original + w.value * curvature_ +
            2 * w.first * (q * g.transpose() + g * q.transpose()) +
            value * (2 * w.first * Eigen::MatrixXd::Identity(d, d) +
                     4 * w.second * q * q.transpose()));
    }
};
}  // namespace gpr::quantum
