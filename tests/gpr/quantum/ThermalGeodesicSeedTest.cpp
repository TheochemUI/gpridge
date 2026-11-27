// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/ThermalGeodesicSeed.h"

using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
try {
    auto require = [](bool value, const char* message) {
        if (!value) throw std::runtime_error(message);
    };
    std::vector<V> path;
    std::vector<PotentialEvaluation> values;
    for (unsigned j = 0; j < 33; ++j) {
        const double x = .01 + .99 * j / 32.;
        V q = V::Zero(2), g = V::Zero(2);
        q[0] = x;
        g[0] = x - 1.5 * x * x;
        path.push_back(q);
        values.push_back({.5 * x * x * (1 - x), g});
    }
    M well = M::Identity(2, 2);
    well(1, 1) = 4.;
    for (double period: {150., 2500.}) {
        const ThermalGeodesicSeed seed(well, path, values, period,
                                       .06465415129579072);
        const auto& matched = seed.matching();
        require(std::abs(matched.periodResidual) < 1e-8,
                "Thermal period differs");
        require(std::isfinite(matched.logEnergy), "Log energy is nonfinite");
        if (period == 2500.)
            require(matched.energy == 0.,
                    "Underflow control does not underflow");
        for (unsigned n: {17, 128, 256}) {
            const auto ring = seed.ring(n);
            require(ring.size() == n, "Ring size differs");
            for (unsigned j = 0; j < n; ++j) {
                require(ring[j].allFinite(), "Nonfinite thermal coordinate");
                require((ring[j] - ring[(n - j) % n]).norm() == 0.,
                        "Time reflection differs");
            }
            require((ring.front() - seed.at(period)).norm() == 0.,
                    "Periodic endpoint differs");
        }
        const double t = matched.tailHalfDuration - .5, h = 1e-5;
        const V q = seed.at(t),
                velocity = (seed.at(t + h) - seed.at(t - h)) / (2 * h);
        require(std::abs(.5 * velocity.squaredNorm() - .5 * q.dot(well * q) +
                         matched.energy) < 1e-11,
                "Harmonic imaginary-time energy differs");
        const double angle = .7;
        M rotation(2, 2);
        rotation << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle);
        auto rotatedPath = path;
        auto rotatedValues = values;
        for (std::size_t j = 0; j < path.size(); ++j) {
            rotatedPath[j] = rotation * path[j];
            rotatedValues[j].gradient = rotation * values[j].gradient;
        }
        const ThermalGeodesicSeed rotated(
            rotation * well * rotation.transpose(), rotatedPath, rotatedValues,
            period, .06465415129579072);
        for (unsigned j = 0; j < 128; ++j) {
            const double time = period * j / 128.;
            require(
                (rotated.at(time) - rotation * seed.at(time)).norm() < 1e-11,
                "Rotated thermal coordinates differ");
        }
        std::cout << "period=" << period << " log_energy=" << matched.logEnergy
                  << " harmonic_energy_and_rotation=passed\n";
    }
    auto extrapolated = values;
    extrapolated.back().energy = 1e-9;
    const ThermalGeodesicSeed outside(well, path, extrapolated, 150.,
                                      .06465415129579072);
    require(outside.at(75.)[0] > 1., "Outer contour extrapolation is lost");
    bool rejected = false;
    try {
        (void)outside.at(-1.);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Negative seed time is accepted");
    rejected = false;
    try {
        (void)outside.ring(3);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "Undersized seed ring is accepted");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
