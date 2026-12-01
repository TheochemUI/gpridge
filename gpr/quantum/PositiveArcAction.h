// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Cholesky>

#include "ArcTailAction.h"

namespace gpr::quantum {
// The primitive arc uses positive kinetic and native-potential weights. The
// reference well closes the dwell; it is not subtracted from the native arc.
class PositiveArcAction : public ArcTailAction {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    bool positive_;

public:
    PositiveArcAction(M well, double period, double hbar,
                      std::vector<double> weights, bool positive = true)
        : ArcTailAction(std::move(well), period, hbar, std::move(weights)),
          positive_(positive),
          hbar_(hbar)
    {
    }
    bool positiveQuadrature() const
    {
        return positive_;
    }
    ArcTailEvaluation evaluate(const std::vector<V>& q,
                               const std::vector<PotentialEvaluation>& native,
                               double duration,
                               const std::vector<M>& hessians = {}) const
    {
        if (!positive_)
            return ArcTailAction::evaluate(q, native, duration, hessians);
        const auto n = arcWeights().size() + 1;
        const auto d = wellCurvature().rows();
        if (q.size() != n || native.size() != n ||
            (!hessians.empty() && hessians.size() != n) ||
            !(duration > 0 && duration < period()) || !std::isfinite(duration))
            throw std::invalid_argument(
                "Matching positive arc nodes and duration required");
        for (std::size_t j = 0; j < n; ++j)
            if (q[j].size() != d || !q[j].allFinite() ||
                native[j].gradient.size() != d ||
                !native[j].gradient.allFinite() ||
                !std::isfinite(native[j].energy))
                throw std::invalid_argument(
                    "Finite matching positive arc values required");
        const V weights = nodalWeights(duration);
        const M identity = M::Identity(d, d);
        ArcTailEvaluation out;
        out.gradient.assign(n, V::Zero(d));
        out.durationCrossGradient.assign(n, V::Zero(d));
        out.fluctuationHessianPhysical = !hessians.empty();
        const double logScale = std::log(2 * std::acos(-1.) * hbar_);
        for (std::size_t j = 0; j + 1 < n; ++j) {
            const double h = duration * arcWeights()[j];
            const V delta = q[j + 1] - q[j];
            const double kinetic = .5 * delta.squaredNorm() / h;
            out.action += kinetic;
            out.gradient[j] -= delta / h;
            out.gradient[j + 1] += delta / h;
            out.durationGradient -= kinetic / duration;
            out.durationHessian += 2 * kinetic / (duration * duration);
            out.durationCrossGradient[j] += delta / (h * duration);
            out.durationCrossGradient[j + 1] -= delta / (h * duration);
            out.logKernelNormalization += .5 * d * (-std::log(h) - logScale);
            if (!hessians.empty()) {
                if (hessians[j].rows() != d || hessians[j].cols() != d ||
                    !hessians[j].allFinite())
                    throw std::invalid_argument(
                        "Matching finite positive arc search curvature "
                        "required");
                gaussian::Segment link;
                link.A = identity / h + weights[j] * hessians[j];
                link.L = identity / h;
                link.rightA = identity / h;
                link.duration = h;
                link.logDetL = -d * std::log(h);
                out.fluctuationSegments.push_back(std::move(link));
            }
        }
        for (std::size_t j = 0; j < n; ++j) {
            out.action += weights[j] * native[j].energy;
            out.gradient[j] += weights[j] * native[j].gradient;
            out.durationGradient += weights[j] * native[j].energy / duration;
            out.durationCrossGradient[j] +=
                weights[j] * native[j].gradient / duration;
        }
        const double tail = period() - duration;
        const HarmonicReference reference(wellCurvature(), tail);
        const auto& kernel = reference.kernel();
        const Eigen::SelfAdjointEigenSolver<M> spectrum(wellCurvature());
        if (spectrum.info() != Eigen::Success)
            throw std::runtime_error(
                "Positive arc well spectrum is unresolved");
        const M& modes = spectrum.eigenvectors();
        const V omega = spectrum.eigenvalues().array().sqrt();
        const V difference = modes.transpose() * (q.back() - q.front()),
                sum = modes.transpose() * (q.back() + q.front());
        V left(d), right(d), leftTime(d), rightTime(d);
        for (Eigen::Index k = 0; k < d; ++k) {
            const double w = omega[k], x = w * tail, e = std::exp(-x),
                         one = -std::expm1(-x);
            const double th = one / (1 + e), ct = (1 + e) / one,
                         sech2 = 4 * e / ((1 + e) * (1 + e)),
                         csch2 = 4 * e / (one * one);
            const double a = difference[k], b = sum[k];
            out.action += .25 * w * (ct * a * a + th * b * b);
            left[k] = .5 * w * (ct * a + th * b);
            right[k] = .5 * w * (-ct * a + th * b);
            out.durationGradient -=
                w * w / 8 * (-csch2 * a * a + sech2 * b * b);
            out.durationHessian +=
                w * w * w / 8 * (csch2 * ct * a * a - sech2 * th * b * b);
            leftTime[k] = -.25 * w * w * (-csch2 * a + sech2 * b);
            rightTime[k] = -.25 * w * w * (csch2 * a + sech2 * b);
        }
        out.gradient.back() += modes * left;
        out.gradient.front() += modes * right;
        out.durationCrossGradient.back() += modes * leftTime;
        out.durationCrossGradient.front() += modes * rightTime;
        out.logKernelNormalization += .5 * (kernel.logDetL - d * logScale);
        if (!hessians.empty()) {
            if (hessians.back().rows() != d || hessians.back().cols() != d ||
                !hessians.back().allFinite())
                throw std::invalid_argument(
                    "Matching finite positive arc endpoint curvature required");
            auto link = kernel;
            link.rightA = kernel.A;
            link.A += weights[n - 1] * hessians.back();
            out.fluctuationSegments.push_back(std::move(link));
        }
        if (!std::isfinite(out.action) ||
            !std::isfinite(out.durationGradient) ||
            !std::isfinite(out.durationHessian))
            throw std::overflow_error(
                "Positive arc action exceeds arithmetic range");
        return out;
    }
    V nodalWeights(double duration) const
    {
        const auto n = arcWeights().size() + 1;
        V out = V::Zero(n);
        for (std::size_t j = 0; j + 1 < n; ++j) {
            const double h = .5 * duration * arcWeights()[j];
            out[j] += h;
            out[j + 1] += h;
        }
        return out;
    }
    // Modes stay independent in the harmonic reference. Each small cyclic
    // precision is positive; the long exact bridge keeps its dwell implicit.
    std::vector<M> referenceModalGreen(double duration) const
    {
        if (!positive_) return {};
        const auto n = arcWeights().size() + 1;
        const auto d = wellCurvature().rows();
        const Eigen::SelfAdjointEigenSolver<M> spectrum(wellCurvature());
        if (spectrum.info() != Eigen::Success)
            throw std::runtime_error("Positive reference modes are unresolved");
        const V weights = nodalWeights(duration);
        std::vector<M> result;
        for (Eigen::Index k = 0; k < d; ++k) {
            const double w = std::sqrt(spectrum.eigenvalues()[k]);
            M precision = M::Zero(n, n);
            for (std::size_t j = 0; j < n; ++j)
                precision(j, j) += weights[j] * w * w;
            for (std::size_t j = 0; j + 1 < n; ++j) {
                const double a = 1 / (duration * arcWeights()[j]);
                precision(j, j) += a;
                precision(j + 1, j + 1) += a;
                precision(j, j + 1) -= a;
                precision(j + 1, j) -= a;
            }
            const auto link = gaussian::exactSegment(M::Constant(1, 1, w * w),
                                                     period() - duration);
            precision(0, 0) += link.A(0, 0);
            precision(n - 1, n - 1) += link.A(0, 0);
            precision(0, n - 1) -= link.L(0, 0);
            precision(n - 1, 0) -= link.L(0, 0);
            const Eigen::LDLT<M> factor(precision);
            if (factor.info() != Eigen::Success ||
                (factor.vectorD().array() <= 0).any())
                throw std::runtime_error(
                    "Positive arc harmonic reference precision is unresolved");
            result.push_back(factor.solve(M::Identity(n, n)));
        }
        return result;
    }

private:
    double hbar_;
};
}  // namespace gpr::quantum
