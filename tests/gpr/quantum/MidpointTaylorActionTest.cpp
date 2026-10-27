// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/MidpointTaylorAction.h"
using namespace gpr::quantum::gaussian;

// Integrate the independent exact boundary-value solution's Lagrangian.
double oracle(double lambda, double g, double d, double value, double h)
{
    constexpr int intervals = 16384;
    long double sum = 0;
    for (int i = 0; i <= intervals; ++i) {
        const double t = h * i / intervals - h / 2;
        double q, velocity;
        if (lambda == 0) {
            q = d * t / h + g * (t * t - h * h / 4) / 2;
            velocity = d / h + g * t;
        } else if (lambda > 0) {
            const double w = std::sqrt(lambda);
            q = d * std::sinh(w * t) / (2 * std::sinh(w * h / 2)) +
                g / lambda * (std::cosh(w * t) / std::cosh(w * h / 2) - 1);
            velocity = d * w * std::cosh(w * t) / (2 * std::sinh(w * h / 2)) +
                       g / w * std::sinh(w * t) / std::cosh(w * h / 2);
        } else {
            const double w = std::sqrt(-lambda);
            q = d * std::sin(w * t) / (2 * std::sin(w * h / 2)) +
                g / lambda * (std::cos(w * t) / std::cos(w * h / 2) - 1);
            velocity = d * w * std::cos(w * t) / (2 * std::sin(w * h / 2)) +
                       g / w * std::sin(w * t) / std::cos(w * h / 2);
        }
        const double lagrangian =
            velocity * velocity / 2 + value + g * q + lambda * q * q / 2;
        sum += (i == 0 || i == intervals ? 1 : i % 2 ? 4 : 2) * lagrangian;
    }
    return sum * h / (3 * intervals);
}
int main()
{
    try {
        long checks = 0;
        for (double lambda: {0., .0004, -.0004, .7, -.7, 25.})
            for (double h: {.1, .7, 1.2}) {
                Matrix matrix = Matrix::Constant(1, 1, lambda);
                Vector gradient = Vector::Constant(1, .31);
                Vector displacement = Vector::Constant(1, -.8);
                const double actual = midpointTaylorAction(
                    matrix, gradient, displacement, .23, h);
                const double expected = oracle(lambda, .31, -.8, .23, h);
                if (!std::isfinite(actual) ||
                    std::abs(actual - expected) > 2e-10)
                    throw std::runtime_error(
                        "Exact midpoint action disagrees with independent "
                        "boundary-value quadrature");
                ++checks;
            }
        Matrix hessian(2, 2), rotation(2, 2);
        rotation << .8, -.6, .6, .8;
        hessian << .7, 0, 0, -.4;
        Vector g(2), d(2);
        g << .31, -.22;
        d << -.8, .4;
        const double unrotated = midpointTaylorAction(hessian, g, d, .23, .7);
        const double rotated =
            midpointTaylorAction(rotation * hessian * rotation.transpose(),
                                 rotation * g, rotation * d, .23, .7);
        if (std::abs(unrotated - rotated) > 2e-13)
            throw std::runtime_error(
                "Midpoint action violates orthogonal covariance");
        ++checks;
        std::cout << checks << " exact midpoint action checks passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
