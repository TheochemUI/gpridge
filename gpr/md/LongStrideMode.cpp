// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "LongStrideMode.h"

#include <cmath>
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
        throw DynamicsError("LongStrideMode needs at least one atom");
    for (double mass: masses_)
        if (!(mass > 0.0) || !std::isfinite(mass))
            throw DynamicsError(
                "LongStrideMode masses must be finite and positive");
}

void LongStrideMode::checkCoordinates(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    const Eigen::Ref<const Eigen::VectorXd>& velocities,
    const char* what) const
{
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    if (positions.size() != coordinates || velocities.size() != coordinates)
        throw DynamicsError(what);
}

void LongStrideMode::checkDuration(double stride_duration) const
{
    if (!(stride_duration >= 0.0) || !std::isfinite(stride_duration))
        throw DynamicsError(
            "LongStrideMode stride duration must be finite and non-negative");
}

LongStrideMode::ComMotion LongStrideMode::comMotion(
    const Eigen::Ref<const Eigen::VectorXd>& velocities) const
{
    ComMotion motion;
    Eigen::Vector3d momentum = Eigen::Vector3d::Zero();
    for (std::size_t atom = 0; atom < masses_.size(); ++atom) {
        motion.total_mass += masses_[atom];
        momentum += masses_[atom] * velocities.segment<3>(3 * atom);
    }
    motion.velocity = momentum / motion.total_mass;
    return motion;
}

Eigen::Vector3d LongStrideMode::comPosition(
    const Eigen::Ref<const Eigen::VectorXd>& positions) const
{
    double total_mass = 0.0;
    Eigen::Vector3d moment = Eigen::Vector3d::Zero();
    for (std::size_t atom = 0; atom < masses_.size(); ++atom) {
        total_mass += masses_[atom];
        moment += masses_[atom] * positions.segment<3>(3 * atom);
    }
    return moment / total_mass;
}

Eigen::VectorXd LongStrideMode::state(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    const Eigen::Ref<const Eigen::VectorXd>& velocities) const
{
    checkCoordinates(positions, velocities, "LongStrideMode state shape mismatch");
    const ComMotion motion = comMotion(velocities);
    const Eigen::Vector3d origin = comPosition(positions);
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    Eigen::VectorXd result(2 * coordinates);
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double root_mass =
            std::sqrt(masses_[static_cast<std::size_t>(i) / 3]);
        const Eigen::Index axis = i % 3;
        result(i) = positions(i) - origin(axis);
        result(coordinates + i) =
            root_mass * (velocities(i) - motion.velocity(axis));
    }
    return result;
}

Eigen::VectorXd LongStrideMode::target(
    const Eigen::Ref<const Eigen::VectorXd>& positions_before,
    const Eigen::Ref<const Eigen::VectorXd>& velocities_before,
    const Eigen::Ref<const Eigen::VectorXd>& positions_after,
    const Eigen::Ref<const Eigen::VectorXd>& velocities_after,
    double stride_duration) const
{
    checkCoordinates(positions_before, velocities_before,
                     "LongStrideMode target shape mismatch");
    checkCoordinates(positions_after, velocities_after,
                     "LongStrideMode target shape mismatch");
    checkDuration(stride_duration);
    const ComMotion motion = comMotion(velocities_before);
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    Eigen::VectorXd result(2 * coordinates);
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double root_mass =
            std::sqrt(masses_[static_cast<std::size_t>(i) / 3]);
        const Eigen::Index axis = i % 3;
        const double internal_displacement =
            positions_after(i) - positions_before(i) -
            motion.velocity(axis) * stride_duration;
        const double internal_velocity =
            velocities_after(i) - motion.velocity(axis);
        result(i) = root_mass * internal_displacement;
        result(coordinates + i) = root_mass * internal_velocity;
    }
    return result;
}

void LongStrideMode::observe(
    const Eigen::Ref<const Eigen::VectorXd>& positions_before,
    const Eigen::Ref<const Eigen::VectorXd>& velocities_before,
    const Eigen::Ref<const Eigen::VectorXd>& positions_after,
    const Eigen::Ref<const Eigen::VectorXd>& velocities_after,
    double stride_duration)
{
    gp_.append(state(positions_before, velocities_before),
               target(positions_before, velocities_before, positions_after,
                      velocities_after, stride_duration));
    // Reversing momenta at the end must map back to the start with reversed
    // initial momenta. The same stride duration applies to that partner.
    gp_.append(state(positions_after, -velocities_after),
               target(positions_after, -velocities_after, positions_before,
                      -velocities_before, stride_duration));
}

void LongStrideMode::fit()
{
    gp_.fit();
}

void LongStrideMode::removeCom(Eigen::VectorXd& velocities) const
{
    const Eigen::Vector3d com_velocity = comMotion(velocities).velocity;
    for (std::size_t atom = 0; atom < masses_.size(); ++atom)
        velocities.segment<3>(3 * atom) -= com_velocity;
}

void LongStrideMode::removeComDisplacement(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    Eigen::VectorXd& next_positions) const
{
    const Eigen::Vector3d com_displacement =
        comPosition(next_positions) - comPosition(positions);
    for (std::size_t atom = 0; atom < masses_.size(); ++atom)
        next_positions.segment<3>(3 * atom) -= com_displacement;
}

void LongStrideMode::predictFlow(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    const Eigen::Ref<const Eigen::VectorXd>& velocities,
    double stride_duration, Eigen::VectorXd& next_positions,
    Eigen::VectorXd& next_velocities, double& variance) const
{
    checkDuration(stride_duration);
    const ComMotion incoming = comMotion(velocities);
    Eigen::VectorXd output;
    gp_.predict(state(positions, velocities), output, variance);
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    next_positions.resize(coordinates);
    next_velocities.resize(coordinates);
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double root_mass =
            std::sqrt(masses_[static_cast<std::size_t>(i) / 3]);
        next_positions(i) = positions(i) + output(i) / root_mass;
        next_velocities(i) = output(coordinates + i) / root_mass;
    }
    // The GP is trained on centre-of-mass-frame targets. Drop any residual
    // centre-of-mass motion it introduced, then restore the incoming momentum
    // and the uniform centre-of-mass displacement of this stride.
    removeComDisplacement(positions, next_positions);
    removeCom(next_velocities);
    for (std::size_t atom = 0; atom < masses_.size(); ++atom) {
        next_positions.segment<3>(3 * atom) +=
            incoming.velocity * stride_duration;
        next_velocities.segment<3>(3 * atom) += incoming.velocity;
    }
}

void LongStrideMode::rescaleVelocities(Eigen::VectorXd& velocities,
                                       double target_total_energy,
                                       double potential_energy) const
{
    if (!config_.rescale_energy) return;
    const Eigen::Index coordinates =
        static_cast<Eigen::Index>(3 * masses_.size());
    if (velocities.size() != coordinates)
        throw DynamicsError("LongStrideMode velocity shape mismatch");
    if (!velocities.allFinite() || !std::isfinite(target_total_energy) ||
        !std::isfinite(potential_energy))
        throw DynamicsError("LongStrideMode energy rescaling input is not finite");
    const ComMotion motion = comMotion(velocities);
    const double com_kinetic =
        0.5 * motion.total_mass * motion.velocity.squaredNorm() / kAcceleration;
    double internal_twice = 0.0;
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double internal =
            velocities(i) - motion.velocity(i % 3);
        internal_twice += masses_[static_cast<std::size_t>(i) / 3] *
                          internal * internal / kAcceleration;
    }
    const double desired = target_total_energy - potential_energy - com_kinetic;
    if (!(desired >= 0.0) || !std::isfinite(desired))
        throw FlowConstraintError(
            "energy rescaling would require negative kinetic energy");
    if (desired == 0.0) {
        for (std::size_t atom = 0; atom < masses_.size(); ++atom)
            velocities.segment<3>(3 * atom) = motion.velocity;
        return;
    }
    if (!(internal_twice > 0.0))
        throw FlowConstraintError(
            "energy rescaling has no internal velocity to scale");
    const double scale = std::sqrt(2.0 * desired / internal_twice);
    for (Eigen::Index i = 0; i < coordinates; ++i) {
        const double internal = velocities(i) - motion.velocity(i % 3);
        velocities(i) = motion.velocity(i % 3) + scale * internal;
    }
}

void LongStrideMode::predict(
    const Eigen::Ref<const Eigen::VectorXd>& positions,
    const Eigen::Ref<const Eigen::VectorXd>& velocities,
    double stride_duration, Eigen::VectorXd& next_positions,
    Eigen::VectorXd& next_velocities, double& variance,
    double target_total_energy, double next_potential_energy) const
{
    predictFlow(positions, velocities, stride_duration, next_positions,
                next_velocities, variance);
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
