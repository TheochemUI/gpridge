// SPDX-License-Identifier: MIT
#include <iomanip>
#include <iostream>

#include "gpr/quantum/ThermalJacobiPeriod.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
int main()
{
    try {
        auto check = [](bool value, const char* text) {
            if (!value) throw std::runtime_error(text);
        };
        const double hbar = .06465415129579072,
                     period5K = hbar / (8.617333262145177e-5 * 5.);
        const M well = M::Identity(1, 1);
        std::vector<V> q{V::Constant(1, .1), V::Constant(1, .2),
                         V::Constant(1, .4)};
        std::vector<PotentialEvaluation> values{{.005, V::Constant(1, .15)},
                                                {.02, V::Zero(1)},
                                                {-.01, V::Constant(1, -.15)}};
        const HarmonicTurningTail tail(well);
        auto actionAtEnergy = [&](double energy) {
            const double t = tail.halfDurationForLogEnergy(
                q.front(), std::log(energy), hbar);
            const auto harmonic = tail.evaluate(q.front(), t, hbar);
            const auto arc = jacobiArcToTurningContour(q, values, energy);
            return std::pair{2 * arc.action + harmonic.abbreviatedAction,
                             2 * (arc.traversalTime + t)};
        };
        const double energy = 1e-4, step = 1e-8;
        const auto center = actionAtEnergy(energy);
        const double derivative = (actionAtEnergy(energy + step).first -
                                   actionAtEnergy(energy - step).first) /
                                  (2 * step);
        check(std::abs(derivative + center.second) < 2e-6,
              "Moving-contour action violates -dW/dE=period");
        for (double period: {20., period5K, 2000.}) {
            const auto matched =
                matchThermalJacobiPeriod(well, q, values, period, hbar);
            check(std::abs(matched.periodResidual) < 1e-10 * period,
                  "Thermal period equation is not satisfied");
            check(matched.tailHalfDuration > 0 && matched.oneWayArcTime > 0,
                  "Thermal arc and dwell times must be positive");
            check(matched.outerTurningPoint[0] > .2 &&
                      matched.outerTurningPoint[0] < .4,
                  "Outer contour must lie on the measured descending chord");
            check(matched.cutMomentumResidual < 1e-14,
                  "The full cut momentum must match the harmonic tail");
            check(matched.matchingEnergyError < 1e-16,
                  "The tail must retain its native cut mismatch diagnostic");
            check(std::isfinite(matched.canonicalAction) &&
                      std::isfinite(matched.logEnergy),
                  "Thermal action or log energy is nonfinite");
            check(std::abs(matched.canonicalAction - matched.abbreviatedAction -
                           period * matched.energy) < 1e-15,
                  "Canonical action must retain the thermal Legendre term");
            if (period == 2000.)
                check(matched.energy == 0 && matched.logEnergy < -745,
                      "Log tail energy must survive floating-point underflow");
            if (period == period5K)
                std::cout << std::setprecision(17)
                          << "temperature_K=5 period=" << matched.period
                          << " period_residual=" << matched.periodResidual
                          << " log_energy_eV=" << matched.logEnergy
                          << " action=" << matched.canonicalAction
                          << " spatial_nodes=" << q.size()
                          << " dwell_force_nodes=0\n";
        }
        auto biased = values;
        biased.front().energy += 1e-5;
        const auto unmatched =
            matchThermalJacobiPeriod(well, q, biased, period5K, hbar);
        check(unmatched.cutMomentumResidual > 1e-5,
              "Radial cut mismatch must not be hidden by angular matching");
        M coupled(2, 2);
        coupled << 1., .3, .3, 2.;
        std::vector<V> points(3, V(2));
        points[0] << .1, .02;
        points[1] << .2, .04;
        points[2] << .4, .08;
        std::vector<PotentialEvaluation> coupledValues{
            {.5 * points[0].dot(coupled * points[0]), V::Zero(2)},
            {.02, V::Zero(2)},
            {-.01, V::Zero(2)}};
        M rotation(2, 2);
        const double angle = .7;
        rotation << std::cos(angle), -std::sin(angle), std::sin(angle),
            std::cos(angle);
        auto rotated = points;
        auto rotatedValues = coupledValues;
        for (std::size_t j = 0; j < points.size(); ++j) {
            rotated[j] = rotation * points[j];
            rotatedValues[j].gradient = rotation * coupledValues[j].gradient;
        }
        const auto original = matchThermalJacobiPeriod(
            coupled, points, coupledValues, period5K, hbar);
        const auto transformed = matchThermalJacobiPeriod(
            M(rotation * coupled * rotation.transpose()), rotated,
            rotatedValues, period5K, hbar);
        check(std::abs(original.logEnergy - transformed.logEnergy) < 1e-9 &&
                  std::abs(original.canonicalAction -
                           transformed.canonicalAction) < 1e-12,
              "Coupled thermal action must be invariant under mass-coordinate "
              "rotations");
        check((rotation * original.tailMomentum - transformed.tailMomentum)
                      .norm() < 1e-13,
              "Coupled harmonic tail momentum must rotate with the geometry");
        bool rejected = false;
        try {
            (void)matchThermalJacobiPeriod(well, q, values, 1., hbar);
        } catch (const std::domain_error&) {
            rejected = true;
        }
        check(rejected, "An unbracketed thermal branch must be refused");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
