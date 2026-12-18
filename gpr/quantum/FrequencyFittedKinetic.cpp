// SPDX-License-Identifier: MIT
#include "FrequencyFittedKinetic.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "gpr/linalg/SafeMath.h"
namespace gpr::quantum {
gaussian::Segment frequencyFittedKinetic(const Eigen::MatrixXd& curvature,
                                         double h)
{
    const auto d = curvature.rows();
    if (!d || curvature.cols() != d || !curvature.allFinite() || !(h > 0) ||
        !std::isfinite(h) ||
        (curvature - curvature.transpose()).norm() >
            1e-12 * std::max(1., curvature.norm()))
        throw std::invalid_argument(
            "Finite symmetric fitting curvature and positive duration "
            "required");
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        .5 * (curvature + curvature.transpose()));
    if (eigen.info() != Eigen::Success || !eigen.eigenvalues().allFinite())
        throw std::runtime_error(
            "Frequency-fitted curvature eigensolve failed");
    Eigen::VectorXd coupling(d);
    double logarithm = 0, caustic = std::numeric_limits<double>::infinity();
    for (Eigen::Index i = 0; i < d; ++i) {
        const double lambda = eigen.eigenvalues()[i],
                     x = .5 * h * std::sqrt(std::abs(lambda));
        if (!std::isfinite(x))
            throw std::overflow_error("Unrepresentable fitted phase");
        double ratio = 1;
        if (lambda < 0) {
            if (!(x < std::numbers::pi / 2))
                throw std::domain_error(
                    "Fitted unstable link reaches its reference caustic");
            if (x > 0) ratio = x / std::sin(x);
            caustic = std::min(caustic, std::numbers::pi - 2 * x);
        } else if (x > 0) {
            ratio = x < 20 ? 1.0 / gpr::safemath::sinhcPair(x).first
                           : 2 * x * std::exp(-x) / (-std::expm1(-2 * x));
        }
        coupling[i] = ratio * ratio / h;
        if (!(coupling[i] > 0) || !std::isfinite(coupling[i]))
            throw std::overflow_error(
                "Unrepresentable positive fitted kinetic coupling");
        logarithm += std::log(coupling[i]);
    }
    Eigen::MatrixXd l = eigen.eigenvectors() * coupling.asDiagonal() *
                        eigen.eigenvectors().transpose();
    l = (.5 * l + .5 * l.transpose()).eval();
    if (!l.allFinite() || !std::isfinite(logarithm))
        throw std::overflow_error("Nonfinite fitted kinetic link");
    return {l, l, logarithm, h, caustic, {}};
}
}  // namespace gpr::quantum
