// SPDX-License-Identifier: MIT
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>

#include "bench/quantum/JctcMAPRatePath.h"

using V = Eigen::VectorXd;
using namespace gpr::quantum;
using namespace gpr::quantum::bench;

int main()
{
    try {
        std::size_t checks = 0;
        auto check = [&](bool condition, const std::string& message) {
            ++checks;
            if (!condition) throw std::runtime_error(message);
        };
        V origin(9), tangent = V::Zero(9), masses(9);
        origin << .3, -.7, 1.2, -2.1, .8, .4, 1.6, -.2, .9;
        tangent[0] = 1.1;
        tangent[3] = -.6;
        tangent[7] = .8;
        masses.segment<3>(0).setConstant(1.);
        masses.segment<3>(3).setConstant(12.);
        masses.segment<3>(6).setConstant(2.);
        const double effectiveMass = tangent.dot(masses.cwiseProduct(tangent));
        constexpr double boltzmann = 3.1668152e-6, timeStep = .002;
        for (double omega: {.7, 1.3}) {
            for (std::size_t nodes: {std::size_t{3}, std::size_t{7}}) {
                const double amplitude = nodes == 3 ? .65 : 1.1;
                std::vector<V> path;
                for (std::size_t node = 0; node < nodes; ++node) {
                    const double xi = amplitude * (-1. + 2. * double(node) /
                                                             double(nodes - 1));
                    path.push_back(origin + xi * tangent);
                }
                auto native = [&](const V& x) {
                    const double xi =
                        tangent.dot(x - origin) / tangent.squaredNorm();
                    const double curvature = omega * omega * effectiveMass;
                    return PotentialEvaluation{
                        .9 - .5 * curvature * xi * xi,
                        V(-curvature * xi * tangent / tangent.squaredNorm())};
                };
                auto energy = [&](const V& x) { return native(x).energy; };
                const double exactHalfPeriod = std::numbers::pi / omega;
                const double exactTemperature =
                    omega / (2. * std::numbers::pi * boltzmann);
                double loosePeriod = 0.;
                for (double endTolerance: {1e-2, 1e-6}) {
                    const auto trajectory =
                        integrateJctcMAP(path, masses, native, energy, timeStep,
                                         boltzmann, 10000, endTolerance);
                    check(trajectory.turningPointEvent == "velocity-reversal",
                          "MAP trajectory lacks an opposite velocity event");
                    check(trajectory.turningPointCoordinateCorrection < 1e-8,
                          "MAP velocity event lies away from the opposite "
                          "endpoint");
                    const auto& final = trajectory.samples.back();
                    check(std::abs(final.pathVelocity) < 1e-12 &&
                              final.velocity.norm() < 1e-12,
                          "MAP endpoint retains a nonzero velocity");
                    check(std::abs(final.pathCoordinate - 1.) < 1e-14 &&
                              (final.position - path.back()).norm() < 1e-12,
                          "MAP event path coordinate and Cartesian position "
                          "differ");
                    check(trajectory.maximumEnergyDrift < 1e-8,
                          "MAP harmonic trajectory does not conserve energy");
                    const auto ring =
                        sampleJctcBondCenteredRing(trajectory, 80);
                    for (std::size_t bead = 0; bead < ring.size(); ++bead) {
                        const double phase = 2. * std::numbers::pi *
                                             (double(bead) + .5) /
                                             double(ring.size());
                        const V exact =
                            origin - amplitude * std::cos(phase) * tangent;
                        check((ring[bead] - exact).norm() < 1e-7,
                              "Bond-centered MAP ring differs from harmonic "
                              "motion");
                        check(
                            (ring[bead] - ring[ring.size() - 1 - bead]).norm() <
                                1e-12,
                            "Bond-centered MAP ring does not preserve "
                            "reflection");
                    }
                    check(
                        std::abs(trajectory.halfPeriod - exactHalfPeriod) <
                            1e-7,
                        "MAP half period differs from the harmonic reference");
                    check(std::abs(trajectory.period - 2. * exactHalfPeriod) <
                              1e-7,
                          "MAP period differs from the harmonic reference");
                    check(
                        std::abs(trajectory.temperature - exactTemperature) <
                            1e-7 * exactTemperature,
                        "MAP temperature differs from the harmonic reference");
                    if (endTolerance == 1e-2)
                        loosePeriod = trajectory.period;
                    else
                        check(std::abs(trajectory.period - loosePeriod) < 1e-11,
                              "Geometry tolerance changes the MAP turning "
                              "period");
                }
                bool exhausted = false;
                try {
                    const auto maximumSteps = static_cast<std::size_t>(
                        (exactHalfPeriod - .01) / timeStep);
                    (void)integrateJctcMAP(path, masses, native, energy,
                                           timeStep, boltzmann, maximumSteps,
                                           1e-2);
                } catch (const std::runtime_error& error) {
                    exhausted =
                        std::string(error.what())
                            .find("did not reach the opposite turning point") !=
                        std::string::npos;
                }
                check(exhausted,
                      "MAP trajectory exhaustion inside the endpoint tolerance "
                      "is accepted");
            }
        }
        std::cout << checks << " MAP turning-event checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
