// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/SphereEnergyProjection.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
try {
    auto check = [](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };
    for (bool nonlinear: {false, true})
        for (bool rotated: {false, true}) {
            V axis(3);
            axis << 1., 2., 3.;
            axis.normalize();
            M rotation = M::Identity(3, 3);
            if (rotated) rotation -= 2 * axis * axis.transpose();
            V center(3);
            center << .3, -.2, .1;
            V initial(3);
            initial << std::cos(.25), std::sin(.25), 0.;
            const V point = center + rotation * initial;
            std::size_t calls = 0;
            auto values = [&](const V& q) {
                const V x = rotation.transpose() * (q - center);
                V g = V::Zero(3);
                g[1] = 1.;
                double energy = x[1];
                if (nonlinear) {
                    energy += .1 * x[0] * x[0] - .05;
                    g[0] = .2 * x[0];
                }
                return PotentialEvaluation{energy, V(rotation * g)};
            };
            auto native = [&](const V& q) {
                ++calls;
                check(std::abs((q - center).norm() - 1.) < 2e-15,
                      "Native contour probe changes its link length");
                return values(q);
            };
            const auto result = projectSphereEnergy(
                center, point, values(point), 0., 1e-12, native);
            check(result.converged && calls == result.evaluations && calls <= 5,
                  "Native sphere contour fails its Newton convergence");
            const V expected = rotation.transpose() * (result.point - center);
            const double y = nonlinear ? (1. - std::sqrt(1.02)) / .2 : 0.;
            check(std::abs(expected[1] - y) < 2e-12 &&
                      std::abs(expected[2]) < 2e-14,
                  "Native contour differs from the independent analytic sphere "
                  "intersection");
            check(std::abs(expected[0] - std::sqrt(1. - y * y)) < 2e-12,
                  "The projection selects the opposite sphere branch");
        }
    V center = V::Zero(2), point(2);
    point << 1., 0.;
    std::size_t calls = 0;
    auto native = [&](const V& x) {
        ++calls;
        return PotentialEvaluation{1., x};
    };
    const auto unresolved = projectSphereEnergy(
        center, point, PotentialEvaluation{1., point}, 0., 1e-12, native);
    check(!unresolved.converged && calls == 0,
          "A radial gradient invents a tangential contour direction");
    const auto exact = projectSphereEnergy(
        center, point, PotentialEvaluation{0., point}, 0., 1e-12, native);
    check(exact.converged && calls == 0,
          "A qualified turning point repeats its native force call");
    std::cout << "sphere_energy_projection=passed "
                 "linear_nonlinear_rotations_and_unresolved_tangents=passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
