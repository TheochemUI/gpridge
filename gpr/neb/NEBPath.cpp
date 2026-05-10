// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "NEBPath.h"
#include "IDPP.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace gpr {
namespace neb {

NEBPath::NEBPath(const Eigen::VectorXd& initial,
                 const Eigen::VectorXd& final_state, int n_images,
                 double spring_constant)
    : spring_constant_(spring_constant)
{
    int total = n_images + 2;  // including endpoints
    images_.resize(total);
    neb_forces_.resize(total);

    // Endpoint images
    images_[0].positions = initial;
    images_[0].is_endpoint = true;
    images_[total - 1].positions = final_state;
    images_[total - 1].is_endpoint = true;

    // Linear interpolation for intermediate images
    for (int i = 1; i < total - 1; ++i) {
        double t = static_cast<double>(i) / (total - 1);
        images_[i].positions = (1.0 - t) * initial + t * final_state;
        images_[i].gradient.resize(initial.size());
        images_[i].gradient.setZero();
    }

    for (auto& f : neb_forces_) {
        f.resize(initial.size());
        f.setZero();
    }
}

NEBPath::NEBPath(const EigenMatrix& image_positions, double spring_constant)
    : spring_constant_(spring_constant)
{
    if (image_positions.rows() < 2 || image_positions.cols() == 0) {
        throw std::invalid_argument(
            "NEBPath image_positions must contain at least two non-empty rows");
    }

    const int total = static_cast<int>(image_positions.rows());
    const int n_coords = static_cast<int>(image_positions.cols());
    images_.resize(total);
    neb_forces_.resize(total);

    for (int i = 0; i < total; ++i) {
        images_[i].positions = image_positions.row(i).transpose();
        images_[i].gradient = Eigen::VectorXd::Zero(n_coords);
        images_[i].is_endpoint = (i == 0 || i == total - 1);
    }

    for (auto& f : neb_forces_) {
        f = Eigen::VectorXd::Zero(n_coords);
    }
}

void NEBPath::initializeIDPP(int n_atoms, bool collective)
{
    int n_int = numIntermediate();
    if (n_int <= 0 || n_atoms <= 0) return;

    if (collective) {
        auto new_positions = collectiveIdppInterpolation(
            images_[0].positions, images_.back().positions,
            n_int, n_atoms, spring_constant_);
        for (int i = 0; i < n_int; ++i) {
            images_[i + 1].positions = new_positions[i];
        }
    } else {
        auto new_positions = idppInterpolation(
            images_[0].positions, images_.back().positions,
            n_int, n_atoms);
        for (int i = 0; i < n_int; ++i) {
            images_[i + 1].positions = new_positions[i];
        }
    }
}

Eigen::VectorXd NEBPath::tangent(int i) const
{
    // Improved tangent estimate (Henkelman & Jonsson, JCP 113, 2000)
    if (i <= 0 || i >= numImages() - 1) {
        return Eigen::VectorXd::Zero(images_[0].positions.size());
    }

    Eigen::VectorXd tau_plus = images_[i + 1].positions - images_[i].positions;
    Eigen::VectorXd tau_minus = images_[i].positions - images_[i - 1].positions;

    double e_i = images_[i].energy;
    double e_plus = images_[i + 1].energy;
    double e_minus = images_[i - 1].energy;

    // Use the tangent pointing toward the higher-energy neighbor
    if (e_plus > e_i && e_i > e_minus) {
        // Monotonically increasing: use forward tangent
        Eigen::VectorXd tau = tau_plus;
        tau.normalize();
        return tau;
    } else if (e_plus < e_i && e_i < e_minus) {
        // Monotonically decreasing: use backward tangent
        Eigen::VectorXd tau = tau_minus;
        tau.normalize();
        return tau;
    } else {
        // At a local extremum: weighted average
        double dE_max = std::max(std::abs(e_plus - e_i), std::abs(e_minus - e_i));
        double dE_min = std::min(std::abs(e_plus - e_i), std::abs(e_minus - e_i));

        Eigen::VectorXd tau;
        if (e_plus > e_minus) {
            tau = dE_max * tau_plus + dE_min * tau_minus;
        } else {
            tau = dE_min * tau_plus + dE_max * tau_minus;
        }
        tau.normalize();
        return tau;
    }
}

void NEBPath::computeNEBForces()
{
    for (int i = 1; i < numImages() - 1; ++i) {
        Eigen::VectorXd tau = tangent(i);
        const Eigen::VectorXd& grad = images_[i].gradient;

        if (images_[i].is_climbing) {
            // Climbing image: invert parallel component
            // F_CI = -grad + 2*(grad . tau)*tau
            double grad_parallel = grad.dot(tau);
            neb_forces_[i] = -grad + 2.0 * grad_parallel * tau;
        } else {
            // Standard NEB: perpendicular true force + parallel spring force
            double grad_parallel = grad.dot(tau);
            Eigen::VectorXd F_perp = -grad + grad_parallel * tau;

            // Spring force (parallel component only)
            double d_plus = (images_[i + 1].positions - images_[i].positions).norm();
            double d_minus = (images_[i].positions - images_[i - 1].positions).norm();
            double F_spring = spring_constant_ * (d_plus - d_minus);

            neb_forces_[i] = F_perp + F_spring * tau;
        }
    }
}

void NEBPath::enableClimbingImage()
{
    for (auto& img: images_) {
        img.is_climbing = false;
    }
    int hi = highestEnergyImageIndex();
    if (hi > 0 && hi < numImages() - 1) {
        images_[hi].is_climbing = true;
    }
}

int NEBPath::highestEnergyImageIndex() const
{
    int best = 1;
    double best_e = images_[1].energy;
    for (int i = 2; i < numImages() - 1; ++i) {
        if (images_[i].energy > best_e) {
            best_e = images_[i].energy;
            best = i;
        }
    }
    return best;
}

EigenMatrix NEBPath::intermediatePositions() const
{
    int n_int = numIntermediate();
    int n_coords = static_cast<int>(images_[0].positions.size());
    EigenMatrix R(n_int, n_coords);
    for (int i = 0; i < n_int; ++i) {
        R.row(i) = images_[i + 1].positions.transpose();
    }
    return R;
}

void NEBPath::setFromObservation(const Observation& obs, int start_image)
{
    for (Eigen::Index row = 0; row < obs.R.rows(); ++row) {
        int img_idx = start_image + static_cast<int>(row);
        if (img_idx >= 0 && img_idx < numImages()) {
            images_[img_idx].energy = obs.E(0, row);
            images_[img_idx].gradient =
                obs.G.row(row).transpose().cast<double>();
            images_[img_idx].evaluated = true;
        }
    }
}

}  // namespace neb
}  // namespace gpr
