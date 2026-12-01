// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Eigenvalues>
#include <cmath>
#include <vector>

#include "gpr/quantum/HarmonicReference.h"

namespace gpr::quantum {
struct ArcTailEvaluation {
    double action{}, durationGradient{}, durationHessian{},
        logKernelNormalization{};
    std::vector<Eigen::VectorXd> gradient, durationCrossGradient;
    std::vector<gpr::quantum::gaussian::Segment> fluctuationSegments;
    bool fluctuationHessianPhysical{};
};

// Native nodes resolve the anharmonic excursion. One exact positive-well
// bridge closes it and represents the dwell without interior force calls.
class ArcTailAction {
    using M = Eigen::MatrixXd;
    using V = Eigen::VectorXd;
    M well_;
    double period_{}, hbar_{};
    std::vector<double> weights_;
    static void require(bool value, const char* text)
    {
        if (!value) throw std::invalid_argument(text);
    }

public:
    ArcTailAction(M positiveWell, double period, double hbar,
                  std::vector<double> arcWeights)
        : well_(std::move(positiveWell)),
          period_(period),
          hbar_(hbar),
          weights_(std::move(arcWeights))
    {
        require(period_ > 0 && std::isfinite(period_) && hbar_ > 0 &&
                    std::isfinite(hbar_),
                "Finite positive arc-tail scales required");
        require(!weights_.empty(), "An anharmonic arc needs at least one link");
        double sum = 0;
        for (double weight: weights_) {
            require(weight > 0 && std::isfinite(weight),
                    "Positive finite arc time weights required");
            sum += weight;
        }
        require(std::abs(sum - 1) <= 1e-12, "Arc time weights must sum to one");
        require(well_.rows() > 0 && well_.rows() == well_.cols() &&
                    well_.allFinite() &&
                    (well_ - well_.transpose()).norm() <=
                        1e-12 * std::max(1., well_.norm()),
                "Finite symmetric well curvature required");
        Eigen::SelfAdjointEigenSolver<M> eig(well_);
        require(eig.info() == Eigen::Success &&
                    (eig.eigenvalues().array() > 0).all(),
                "Positive well curvature required");
    }
    double period() const
    {
        return period_;
    }
    const M& wellCurvature() const
    {
        return well_;
    }
    const std::vector<double>& arcWeights() const
    {
        return weights_;
    }
    // Coordinates are relative to the quadratic well centre. Potential values
    // and gradients use that mass metric and the same relative energy origin.
    // Native Hessians are optional; supplied Hessians define these links' own
    // quadratic fluctuations, including the exact tail normalization.
    ArcTailEvaluation evaluate(
        const std::vector<V>& q,
        const std::vector<gpr::quantum::PotentialEvaluation>& native,
        double arcDuration, const std::vector<M>& nativeHessians = {}) const
    {
        const auto n = weights_.size() + 1;
        const auto d = well_.rows();
        require(q.size() == n && native.size() == n &&
                    (nativeHessians.empty() || nativeHessians.size() == n),
                "Arc-tail node counts differ");
        require(arcDuration > 0 && arcDuration < period_ &&
                    std::isfinite(arcDuration),
                "Arc duration must lie inside the thermal period");
        for (std::size_t j = 0; j < n; ++j)
            require(q[j].size() == d && q[j].allFinite() &&
                        native[j].gradient.size() == d &&
                        native[j].gradient.allFinite() &&
                        std::isfinite(native[j].energy),
                    "Invalid native arc point");
        ArcTailEvaluation out;
        out.gradient.assign(n, V::Zero(d));
        out.durationCrossGradient.assign(n, V::Zero(d));
        out.fluctuationHessianPhysical = !nativeHessians.empty();
        const double logScale = std::log(2 * std::acos(-1.) * hbar_);
        auto add = [&](std::size_t a, std::size_t b, double duration,
                       double durationSlope, bool tail) {
            const gpr::quantum::HarmonicReference reference(well_, duration);
            const auto& kernel = reference.kernel();
            const auto left =
                tail ? gpr::quantum::PotentialEvaluation{.5 * q[a].dot(well_ *
                                                                       q[a]),
                                                         V(well_ * q[a])}
                     : native[a];
            const auto right =
                tail ? gpr::quantum::PotentialEvaluation{.5 * q[b].dot(well_ *
                                                                       q[b]),
                                                         V(well_ * q[b])}
                     : native[b];
            const auto link = reference.evaluate(q[a], q[b], left, right);
            out.action += link.action;
            out.gradient[a] += link.leftGradient;
            out.gradient[b] += link.rightGradient;
            out.logKernelNormalization += .5 * (kernel.logDetL - d * logScale);
            const M adot = -kernel.L * kernel.L, ldot = -kernel.A * kernel.L;
            const M addot = 2 * kernel.A * kernel.L * kernel.L;
            const M lddot =
                (kernel.L * kernel.L + kernel.A * kernel.A) * kernel.L;
            const double residual =
                tail ? 0
                     : .5 * (left.energy - .5 * q[a].dot(well_ * q[a]) +
                             right.energy - .5 * q[b].dot(well_ * q[b]));
            const double energy = .5 * q[a].dot(adot * q[a]) +
                                  .5 * q[b].dot(adot * q[b]) -
                                  q[a].dot(ldot * q[b]) + residual;
            out.durationGradient += durationSlope * energy;
            out.durationHessian +=
                durationSlope * durationSlope *
                (.5 * q[a].dot(addot * q[a]) + .5 * q[b].dot(addot * q[b]) -
                 q[a].dot(lddot * q[b]));
            out.durationCrossGradient[a] +=
                durationSlope *
                (adot * q[a] - ldot * q[b] +
                 (tail ? V::Zero(d).eval()
                       : V(.5 * (left.gradient - well_ * q[a]))));
            out.durationCrossGradient[b] +=
                durationSlope *
                (adot * q[b] - ldot * q[a] +
                 (tail ? V::Zero(d).eval()
                       : V(.5 * (right.gradient - well_ * q[b]))));
            if (!nativeHessians.empty())
                out.fluctuationSegments.push_back(
                    tail ? kernel
                         : reference.quadratic(nativeHessians[a],
                                               nativeHessians[b]));
        };
        for (std::size_t j = 0; j + 1 < n; ++j)
            add(j, j + 1, weights_[j] * arcDuration, weights_[j], false);
        add(n - 1, 0, period_ - arcDuration, -1, true);
        require(std::isfinite(out.action) &&
                    std::isfinite(out.durationGradient) &&
                    std::isfinite(out.durationHessian) &&
                    std::isfinite(out.logKernelNormalization),
                "Nonfinite arc-tail action");
        for (std::size_t j = 0; j < n; ++j)
            require(out.gradient[j].allFinite() &&
                        out.durationCrossGradient[j].allFinite(),
                    "Nonfinite arc-tail derivative");
        return out;
    }
};
}  // namespace gpr::quantum
