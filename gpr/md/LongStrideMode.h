// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <utility>
#include <vector>

#include "LongStrideGP.h"

namespace gpr::md {

/// Mass-scaled, time-reversal-augmented phase-space map for long MD strides.
///
/// The learned map is the internal motion in the centre-of-mass frame.
/// Incoming total momentum is restored afterwards, and the centre of mass
/// advances at that constant velocity for the stride duration. Those are the
/// FlashMD centre-of-mass constraints (Bigi et al., arXiv:2505.19350,
/// Appendix A.3). Optional energy rescaling multiplies only the
/// centre-of-mass-frame momenta, which is Appendix C when the total momentum
/// vanishes and which keeps the momentum constraint when it does not.
class LongStrideMode {
public:
    struct Config {
        LongStrideGP::Config gp;
        bool rescale_energy = false;

        [[nodiscard]] static Config defaults()
        {
            return {};
        }
        Config& with_gp(LongStrideGP::Config value)
        {
            gp = std::move(value);
            return *this;
        }
        Config& with_rescale_energy(bool enabled)
        {
            rescale_energy = enabled;
            return *this;
        }
    };

    explicit LongStrideMode(std::vector<double> masses);
    LongStrideMode(std::vector<double> masses, Config config);

    void observe(const Eigen::Ref<const Eigen::VectorXd>& positions_before,
                 const Eigen::Ref<const Eigen::VectorXd>& velocities_before,
                 const Eigen::Ref<const Eigen::VectorXd>& positions_after,
                 const Eigen::Ref<const Eigen::VectorXd>& velocities_after,
                 double stride_duration);
    void fit();
    /// Predict the projected flow map without optional energy rescaling.
    void predictFlow(const Eigen::Ref<const Eigen::VectorXd>& positions,
                     const Eigen::Ref<const Eigen::VectorXd>& velocities,
                     double stride_duration, Eigen::VectorXd& next_positions,
                     Eigen::VectorXd& next_velocities, double& variance) const;
    /// Apply the configured energy rescaling to an already projected result.
    void rescaleVelocities(Eigen::VectorXd& velocities,
                           double target_total_energy,
                           double potential_energy) const;
    void predict(const Eigen::Ref<const Eigen::VectorXd>& positions,
                 const Eigen::Ref<const Eigen::VectorXd>& velocities,
                 double stride_duration, Eigen::VectorXd& next_positions,
                 Eigen::VectorXd& next_velocities, double& variance,
                 double target_total_energy = 0.0,
                 double next_potential_energy = 0.0) const;

    [[nodiscard]] std::size_t trainingSize() const noexcept;
    [[nodiscard]] bool fitted() const noexcept;

private:
    struct ComMotion {
        double total_mass = 0.0;
        Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    };

    std::vector<double> masses_;
    Config config_;
    LongStrideGP gp_;

    [[nodiscard]] ComMotion comMotion(
        const Eigen::Ref<const Eigen::VectorXd>& velocities) const;
    [[nodiscard]] Eigen::Vector3d comPosition(
        const Eigen::Ref<const Eigen::VectorXd>& positions) const;
    [[nodiscard]] Eigen::VectorXd state(
        const Eigen::Ref<const Eigen::VectorXd>& positions,
        const Eigen::Ref<const Eigen::VectorXd>& velocities) const;
    [[nodiscard]] Eigen::VectorXd target(
        const Eigen::Ref<const Eigen::VectorXd>& positions_before,
        const Eigen::Ref<const Eigen::VectorXd>& velocities_before,
        const Eigen::Ref<const Eigen::VectorXd>& positions_after,
        const Eigen::Ref<const Eigen::VectorXd>& velocities_after,
        double stride_duration) const;
    void removeCom(Eigen::VectorXd& velocities) const;
    void removeComDisplacement(
        const Eigen::Ref<const Eigen::VectorXd>& positions,
        Eigen::VectorXd& next_positions) const;
    void checkCoordinates(const Eigen::Ref<const Eigen::VectorXd>& positions,
                          const Eigen::Ref<const Eigen::VectorXd>& velocities,
                          const char* what) const;
    void checkDuration(double stride_duration) const;
};

}  // namespace gpr::md
