// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// Shared band-objective fixtures for the GP-NEB test translation units.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "../../../gpr/neb/GPNEB.h"

// Quadratic band surrogate: force = -k .* r, with refresh counters so the
// trust-certification tests can assert how often the objective was probed.
class QuadraticBandObjective final
    : public gpr::neb::detail::GlobalLBFGSObjective {
public:
    QuadraticBandObjective(Eigen::VectorXd positions, Eigen::VectorXd stiffness,
                           Eigen::Index image_dof)
        : positions_(std::move(positions)),
          force_(Eigen::VectorXd::Zero(positions_.size())),
          stiffness_(std::move(stiffness)),
          image_dof_(image_dof)
    {
        refresh(false);
    }

    Eigen::VectorXd positions() const override
    {
        return positions_;
    }
    Eigen::VectorXd force() const override
    {
        return force_;
    }
    void setPositions(const Eigen::VectorXd& positions) override
    {
        positions_ = positions;
    }
    bool refresh(bool finite_difference_step) override
    {
        ++refresh_count;
        if (finite_difference_step) ++fd_refresh_count;
        force_ = -stiffness_.cwiseProduct(positions_);
        return true;
    }
    Eigen::Index imageDof() const override
    {
        return image_dof_;
    }

    int refresh_count = 0;
    int fd_refresh_count = 0;

private:
    Eigen::VectorXd positions_;
    Eigen::VectorXd force_;
    Eigen::VectorXd stiffness_;
    Eigen::Index image_dof_;
};

// Band surrogate that replays a scripted force sequence, one entry per
// refresh, holding the last entry once the script runs out.
class ScriptedBandObjective final
    : public gpr::neb::detail::GlobalLBFGSObjective {
public:
    ScriptedBandObjective(Eigen::VectorXd positions,
                          std::vector<Eigen::VectorXd> forces,
                          Eigen::Index image_dof)
        : positions_(std::move(positions)),
          forces_(std::move(forces)),
          image_dof_(image_dof)
    {
        if (forces_.empty()) {
            forces_.push_back(Eigen::VectorXd::Zero(positions_.size()));
        }
        force_ = Eigen::VectorXd::Zero(positions_.size());
    }

    Eigen::VectorXd positions() const override
    {
        return positions_;
    }
    Eigen::VectorXd force() const override
    {
        return force_;
    }
    void setPositions(const Eigen::VectorXd& positions) override
    {
        positions_ = positions;
    }
    bool refresh(bool finite_difference_step) override
    {
        (void)finite_difference_step;
        const std::size_t idx =
            std::min(refresh_count, forces_.size() - std::size_t{1});
        force_ = forces_[idx];
        ++refresh_count;
        return true;
    }
    Eigen::Index imageDof() const override
    {
        return image_dof_;
    }

    std::size_t refresh_count = 0;

private:
    Eigen::VectorXd positions_;
    Eigen::VectorXd force_;
    std::vector<Eigen::VectorXd> forces_;
    Eigen::Index image_dof_;
};

// Build an n-interior-image NEB path on a 1D harmonic-like surface and seed
// image energies + gradients so computeNEBForces() produces a deterministic
// non-zero band force for the band objective adapter.
inline gpr::neb::NEBPath makeHarmonicBand(int n_interior, int dof = 2)
{
    Eigen::VectorXd initial = Eigen::VectorXd::Zero(dof);
    initial(0) = -1.0;
    Eigen::VectorXd final_state = Eigen::VectorXd::Zero(dof);
    final_state(0) = 1.0;
    gpr::neb::NEBPath path(initial, final_state, n_interior, 0.1);
    for (int i = 0; i < path.numImages(); ++i) {
        path.image(i).energy = 0.5 * path.image(i).positions.squaredNorm();
        path.image(i).gradient = path.image(i).positions;
        path.image(i).evaluated = true;
    }
    path.computeNEBForces();
    return path;
}
