// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gpr::neb {

/// Map between caller coordinates and the moving coordinates of a band.
struct BandLayout {
    std::vector<int> moving_index;
    Eigen::VectorXd full_template;

    bool packed() const
    {
        return !moving_index.empty();
    }

    Eigen::VectorXd pack(const Eigen::VectorXd& full) const
    {
        if (!packed()) return full;
        if (full.size() != full_template.size()) {
            throw std::invalid_argument(
                "GP NEB layout pack expects a full-size coordinate vector");
        }
        Eigen::VectorXd out(3 * static_cast<Eigen::Index>(moving_index.size()));
        for (std::size_t k = 0; k < moving_index.size(); ++k)
            out.segment<3>(3 * static_cast<Eigen::Index>(k)) =
                full.segment<3>(3 * moving_index[k]);
        return out;
    }

    Eigen::VectorXd unpack(const Eigen::VectorXd& moving) const
    {
        if (!packed()) return moving;
        return scatter(moving, full_template);
    }

    Eigen::VectorXd unpack_gradient(const Eigen::VectorXd& moving) const
    {
        if (!packed()) return moving;
        return scatter(moving, Eigen::VectorXd::Zero(full_template.size()));
    }

private:
    Eigen::VectorXd scatter(const Eigen::VectorXd& moving,
                            Eigen::VectorXd full) const
    {
        if (moving.size() !=
            3 * static_cast<Eigen::Index>(moving_index.size())) {
            throw std::invalid_argument(
                "GP NEB layout unpack expects moving-atom coordinates only");
        }
        for (std::size_t k = 0; k < moving_index.size(); ++k)
            full.segment<3>(3 * moving_index[k]) =
                moving.segment<3>(3 * static_cast<Eigen::Index>(k));
        return full;
    }
};

}  // namespace gpr::neb
