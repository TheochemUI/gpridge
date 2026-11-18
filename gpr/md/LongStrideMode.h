// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <vector>

#include "LongStrideGP.h"

namespace gpr::md {

/// Mass-scaled, time-reversal-augmented phase-space map for long MD strides.
class LongStrideMode {
public:
    struct Config {
        LongStrideGP::Config gp;
        bool rescale_energy = false;
    };

    explicit LongStrideMode(std::vector<double> masses);
    LongStrideMode(std::vector<double> masses, Config config);

    void observe(const Eigen::Ref<const Eigen::VectorXd>& positions_before,
                 const Eigen::Ref<const Eigen::VectorXd>& velocities_before,
                 const Eigen::Ref<const Eigen::VectorXd>& positions_after,
                 const Eigen::Ref<const Eigen::VectorXd>& velocities_after);
    void fit();
    /// Predict the projected flow map without optional energy rescaling.
    void predictFlow(const Eigen::Ref<const Eigen::VectorXd>& positions,
                     const Eigen::Ref<const Eigen::VectorXd>& velocities,
                     Eigen::VectorXd& next_positions,
                     Eigen::VectorXd& next_velocities,
                     double& variance) const;
    /// Apply the configured energy rescaling to an already projected result.
    void rescaleVelocities(Eigen::VectorXd& velocities,
                           double target_total_energy,
                           double potential_energy) const;
    void predict(const Eigen::Ref<const Eigen::VectorXd>& positions,
                 const Eigen::Ref<const Eigen::VectorXd>& velocities,
                 Eigen::VectorXd& next_positions,
                 Eigen::VectorXd& next_velocities, double& variance,
                 double target_total_energy = 0.0,
                 double next_potential_energy = 0.0) const;

    [[nodiscard]] std::size_t trainingSize() const noexcept;
    [[nodiscard]] bool fitted() const noexcept;

private:
    std::vector<double> masses_;
    Config config_;
    LongStrideGP gp_;

    [[nodiscard]] Eigen::VectorXd state(
        const Eigen::Ref<const Eigen::VectorXd>& positions,
        const Eigen::Ref<const Eigen::VectorXd>& velocities) const;
    [[nodiscard]] Eigen::VectorXd target(
        const Eigen::Ref<const Eigen::VectorXd>& positions_before,
        const Eigen::Ref<const Eigen::VectorXd>& positions_after,
        const Eigen::Ref<const Eigen::VectorXd>& velocities_after) const;
    void removeCom(Eigen::VectorXd& velocities) const;
    void removeComDisplacement(
        const Eigen::Ref<const Eigen::VectorXd>& positions,
        Eigen::VectorXd& next_positions) const;
};

}  // namespace gpr::md
