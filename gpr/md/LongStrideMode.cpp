// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "LongStrideMode.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace gpr::md {

namespace {
constexpr double kAcceleration = 9648.533212331001;
}

LongStrideMode::LongStrideMode(std::vector<double> masses)
    : LongStrideMode(std::move(masses), Config{})
{
}

LongStrideMode::LongStrideMode(std::vector<double> masses, Config config)
    : masses_(std::move(masses)),
      config_(config),
      gp_(6 * masses_.size(), 6 * masses_.size(), config.gp)
{
    if (masses_.empty())
        throw std::invalid_argument("LongStrideMode needs at least one atom");
    for (double mass: masses_)
        if (!(mass > 0.0) || !std::isfinite(mass))
            throw std::invalid_argument(
                "LongStrideMode masses must be finite and positive");
}

Eigen::VectorXd LongStrideMode::state(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    const Eigen::Ref<const Eigen::VectorXd>& velocities) const
{
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    if (positions.size() != coordinates || velocities.size() != coordinates)
        throw std::invalid_argument("LongStrideMode state shape mismatch");
    Eigen::VectorXd result(2 * coordinates);
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double root_mass = std::sqrt(masses_[static_cast<std::size_t>(i) / 3]);
        result(i) = positions(i);
        result(coordinates + i) = root_mass * velocities(i);
    }
    return result;
}

Eigen::VectorXd LongStrideMode::target(
    const Eigen::Ref<const Eigen::VectorXd>& positions_before,
    const Eigen::Ref<const Eigen::VectorXd>& positions_after,
    const Eigen::Ref<const Eigen::VectorXd>& velocities_after) const
{
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    if (positions_before.size() != coordinates ||
        positions_after.size() != coordinates ||
        velocities_after.size() != coordinates)
        throw std::invalid_argument("LongStrideMode target shape mismatch");
    Eigen::VectorXd result(2 * coordinates);
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double root_mass = std::sqrt(masses_[static_cast<std::size_t>(i) / 3]);
        result(i) = root_mass * (positions_after(i) - positions_before(i));
        result(coordinates + i) = root_mass * velocities_after(i);
    }
    return result;
}

void LongStrideMode::observe(
    const Eigen::Ref<const Eigen::VectorXd>& positions_before,
    const Eigen::Ref<const Eigen::VectorXd>& velocities_before,
    const Eigen::Ref<const Eigen::VectorXd>& positions_after,
    const Eigen::Ref<const Eigen::VectorXd>& velocities_after)
{
    gp_.append(state(positions_before, velocities_before),
               target(positions_before, positions_after, velocities_after));
    // Reversing momenta at the end must map back to the start with reversed
    // initial momenta.
    gp_.append(state(positions_after, -velocities_after),
               target(positions_after, positions_before, -velocities_before));
}

void LongStrideMode::fit()
{
    gp_.fit();
}

void LongStrideMode::removeCom(Eigen::VectorXd& velocities) const
{
    double total_mass = 0.0;
    Eigen::Vector3d momentum = Eigen::Vector3d::Zero();
    for (std::size_t atom = 0; atom < masses_.size(); ++atom) {
        total_mass += masses_[atom];
        momentum += masses_[atom] * velocities.segment<3>(3 * atom);
    }
    const Eigen::Vector3d com_velocity = momentum / total_mass;
    for (std::size_t atom = 0; atom < masses_.size(); ++atom)
        velocities.segment<3>(3 * atom) -= com_velocity;
}

void LongStrideMode::removeComDisplacement(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    Eigen::VectorXd& next_positions) const
{
    double total_mass = 0.0;
    Eigen::Vector3d displacement = Eigen::Vector3d::Zero();
    for (std::size_t atom = 0; atom < masses_.size(); ++atom) {
        total_mass += masses_[atom];
        displacement += masses_[atom] *
                        (next_positions.segment<3>(3 * atom) -
                         positions.segment<3>(3 * atom));
    }
    const Eigen::Vector3d com_displacement = displacement / total_mass;
    for (std::size_t atom = 0; atom < masses_.size(); ++atom)
        next_positions.segment<3>(3 * atom) -= com_displacement;
}

void LongStrideMode::predictFlow(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    const Eigen::Ref<const Eigen::VectorXd>& velocities,
    Eigen::VectorXd& next_positions, Eigen::VectorXd& next_velocities,
    double& variance) const
{
    Eigen::VectorXd output;
    gp_.predict(state(positions, velocities), output, variance);
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    next_positions.resize(coordinates);
    next_velocities.resize(coordinates);
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double root_mass = std::sqrt(masses_[static_cast<std::size_t>(i) / 3]);
        next_positions(i) = positions(i) + output(i) / root_mass;
        next_velocities(i) = output(coordinates + i) / root_mass;
    }
    removeComDisplacement(positions, next_positions);
    removeCom(next_velocities);
}

void LongStrideMode::rescaleVelocities(Eigen::VectorXd& velocities,
                                       double target_total_energy,
                                       double potential_energy) const
{
    if (!config_.rescale_energy) return;
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    if (velocities.size() != coordinates)
        throw std::invalid_argument(
            "LongStrideMode velocity shape mismatch");
    double twice_kinetic = 0.0;
    for (Eigen::Index i = 0; i < coordinates; ++i)
        twice_kinetic += masses_[static_cast<std::size_t>(i) / 3] *
                         velocities(i) * velocities(i) /
                         kAcceleration;
    const double desired = target_total_energy - potential_energy;
    if (desired > 0.0 && twice_kinetic > 0.0)
        velocities *= std::sqrt(2.0 * desired / twice_kinetic);
}

void LongStrideMode::predict(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    const Eigen::Ref<const Eigen::VectorXd>& velocities,
    Eigen::VectorXd& next_positions, Eigen::VectorXd& next_velocities,
    double& variance, double target_total_energy,
    double next_potential_energy) const
{
    predictFlow(positions, velocities, next_positions, next_velocities,
                variance);
    rescaleVelocities(next_velocities, target_total_energy,
                      next_potential_energy);
}

std::size_t LongStrideMode::trainingSize() const noexcept
{
    return gp_.trainingSize();
}

bool LongStrideMode::fitted() const noexcept
{
    return gp_.fitted();
}

}  // namespace gpr::md
