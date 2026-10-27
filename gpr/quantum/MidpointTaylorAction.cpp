// SPDX-License-Identifier: MIT
#include "MidpointTaylorAction.h"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <stdexcept>

namespace gpr::quantum::gaussian {
double midpointTaylorAction(const Matrix &hessian, const Vector &gradient,
                            const Vector &displacement, double potential,
                            double duration)
{
    // The segment validation includes symmetry, finite inputs and caustics.
    exactSegment(hessian, duration);
    if (gradient.size() != hessian.rows() ||
        displacement.size() != hessian.rows() || !gradient.allFinite() ||
        !displacement.allFinite() || !std::isfinite(potential))
        throw std::invalid_argument("Invalid midpoint Taylor action data");
    Eigen::SelfAdjointEigenSolver<Matrix> eig(.5 * hessian +
                                              .5 * hessian.transpose());
    if (eig.info() != Eigen::Success)
        throw std::runtime_error("Midpoint action eigendecomposition failed");
    const Vector g = eig.eigenvectors().transpose() * gradient;
    const Vector d = eig.eigenvectors().transpose() * displacement;
    long double action = duration * potential;
    for (Eigen::Index i = 0; i < g.size(); ++i) {
        const double lambda = eig.eigenvalues()[i];
        const double x = duration * std::sqrt(std::abs(lambda));
        double kinetic, affine;
        if (x < 1e-2) {
            const double z = std::copysign(x * x, lambda);
            kinetic =
                (1 + z / 12 - z * z / 720 + z * z * z / 30240) / (2 * duration);
            affine = duration * duration * duration *
                     (-1. / 24 + z / 240 - 17 * z * z / 40320 +
                      31 * z * z * z / 725760);
        } else {
            const double t = lambda > 0 ? std::tanh(x / 2) : std::tan(x / 2);
            kinetic = std::sqrt(std::abs(lambda)) / (4 * t);
            affine = duration * (2 * t / x - 1) / (2 * lambda);
        }
        action += static_cast<long double>(kinetic) * d[i] * d[i] +
                  static_cast<long double>(affine) * g[i] * g[i];
    }
    const double result = static_cast<double>(action);
    if (!std::isfinite(result))
        throw std::overflow_error("Nonfinite midpoint Taylor action");
    return result;
}
}  // namespace gpr::quantum::gaussian
