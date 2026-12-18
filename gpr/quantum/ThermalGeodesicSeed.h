// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <algorithm>
#include <limits>

#include "ThermalJacobiPeriod.h"
#include "gpr/linalg/SafeMath.h"

namespace gpr::quantum {
// Coordinates sample a harmonic dwell joined to the measured spatial arc.
// Interpolated points carry no assertion of native stationarity or forces.
class ThermalGeodesicSeed {
    using V = Eigen::VectorXd;
    using M = Eigen::MatrixXd;
    M modes_;
    V frequencies_, modalCut_;
    std::vector<V> path_;
    std::vector<double> energies_, times_;
    ThermalJacobiPeriod match_;
    double period_{};

    static double logCosh(double x)
    {
        return gpr::safemath::logAddExp(x, -x) - std::log(2.);
    }

public:
    ThermalGeodesicSeed(const M& well, const std::vector<V>& path,
                        const std::vector<PotentialEvaluation>& values,
                        double period, double hbar)
        : path_(path), period_(period)
    {
        match_ = matchThermalJacobiPeriod(well, path, values, period, hbar);
        Eigen::SelfAdjointEigenSolver<M> eigen(well);
        if (eigen.info() != Eigen::Success ||
            eigen.eigenvalues().minCoeff() <= 0)
            throw std::invalid_argument("Positive thermal seed well required");
        modes_ = eigen.eigenvectors();
        frequencies_ = eigen.eigenvalues().cwiseSqrt();
        modalCut_ = modes_.transpose() * path.front();
        path_.back() = match_.outerTurningPoint;
        for (const auto& value: values)
            energies_.push_back(value.energy);
        energies_.back() = match_.energy;
        double duration = 0.;
        for (std::size_t j = 0; j + 1 < path_.size(); ++j) {
            const double a = energies_[j] - match_.energy;
            const double b = energies_[j + 1] - match_.energy;
            const double length = (path_[j + 1] - path_[j]).norm();
            if (!(a > 0) || !(b >= 0) || !(length > 0) ||
                !std::isfinite(length))
                throw std::domain_error("Resolved thermal seed arc required");
            const double time =
                std::sqrt(2.) * length / (std::sqrt(a) + std::sqrt(b));
            if (!(time > 0) || !std::isfinite(time))
                throw std::domain_error(
                    "Finite thermal seed traversal time required");
            times_.push_back(time);
            duration += time;
        }
        if (std::abs(2 * (match_.tailHalfDuration + duration) - period_) >
            1e-10 * std::max(1., period_))
            throw std::runtime_error(
                "Thermal seed traversal does not match its period");
    }

    const ThermalJacobiPeriod& matching() const
    {
        return match_;
    }

    V at(double time) const
    {
        if (!std::isfinite(time) || time < 0 || time > period_)
            throw std::invalid_argument(
                "Thermal seed time must lie in one period");
        time = std::min(time, period_ - time);
        if (time >= .5 * period_) return path_.back();
        if (time <= match_.tailHalfDuration) {
            V modal(modalCut_.size());
            for (Eigen::Index j = 0; j < modal.size(); ++j)
                modal[j] =
                    modalCut_[j] * std::exp(logCosh(frequencies_[j] * time) -
                                            logCosh(frequencies_[j] *
                                                    match_.tailHalfDuration));
            return modes_ * modal;
        }
        time -= match_.tailHalfDuration;
        for (std::size_t j = 0; j < times_.size(); ++j) {
            if (time > times_[j] && j + 1 < times_.size()) {
                time -= times_[j];
                continue;
            }
            const double length = (path_[j + 1] - path_[j]).norm();
            const double scaledTime = std::clamp(time, 0., times_[j]) / length;
            const double fraction =
                scaledTime *
                (std::sqrt(2 * (energies_[j] - match_.energy)) +
                 .5 * (energies_[j + 1] - energies_[j]) * scaledTime);
            if (!std::isfinite(fraction) || fraction < -1e-12 ||
                fraction > 1 + 1e-12)
                throw std::runtime_error(
                    "Thermal seed interpolation leaves its link");
            return path_[j] +
                   std::clamp(fraction, 0., 1.) * (path_[j + 1] - path_[j]);
        }
        throw std::runtime_error("Thermal seed arc has no containing link");
    }

    std::vector<V> ring(std::size_t beads) const
    {
        if (beads < 4)
            throw std::invalid_argument(
                "At least four thermal seed beads required");
        std::vector<V> result(beads);
        result[0] = at(0.);
        for (std::size_t j = 1; j <= beads / 2; ++j) {
            result[j] = at(period_ * (double(j) / beads));
            result[beads - j] = result[j];
        }
        return result;
    }
};
}  // namespace gpr::quantum
