// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_ML_MODE_REFIT_POLICY_H_
#define GPR_ML_MODE_REFIT_POLICY_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/InverseDistanceDescriptor.h"

namespace gpr {

/// Selects length scales for a trusted minimum-mode refit. An empty mask
/// requests a full fit; every pair remains present in the covariance.
class ModeRefitPolicy {
public:
    std::vector<bool> select(const Coord& positions,
                             const AtomsConfiguration& configuration,
                             const FieldMatrixd& lengths,
                             const Eigen::VectorXd& mode, double force_sd,
                             double force_error, double force_tolerance,
                             bool require_parameter_reduction = true)
    {
        const double norm = mode.norm();
        if (positions.rows() != 1 || positions.cols() != mode.size() ||
            positions.cols() != 3 * configuration.atoms_mov.type.size() ||
            !positions.allFinite() || !mode.allFinite() || !(norm > 0.0) ||
            !std::isfinite(norm) || lengths.size() == 0 ||
            (require_parameter_reduction && lengths.size() == 1) ||
            lengths.size() != configuration.n_pt || !lengths.allFinite() ||
            !(lengths.minCoeff() > 0.0) || !(force_tolerance > 0.0) ||
            !std::isfinite(force_tolerance) || !std::isfinite(force_sd) ||
            !std::isfinite(force_error) || force_sd < 0.0 ||
            force_error < 0.0 || force_sd >= force_tolerance ||
            force_error >= force_tolerance) {
            reset();
            return {};
        }
        const Eigen::VectorXd direction = mode / norm;
        const bool changed = previous_mode_.size() == direction.size() &&
                             std::abs(previous_mode_.dot(direction)) < 0.9;
        previous_mode_ = direction;
        if (changed || restricted_refits_ >= 7) {
            restricted_refits_ = 0;
            return {};
        }

        Eigen::VectorXd features, derivative;
        std::vector<int> pairtypes;
        InverseDistanceDescriptor::computeDirectionalFeatures(
            positions, configuration, direction, features, derivative,
            pairtypes);
        Eigen::VectorXd scores = Eigen::VectorXd::Zero(lengths.size());
        for (Eigen::Index i = 0; i < derivative.size(); ++i) {
            const auto type = pairtypes[static_cast<std::size_t>(i)];
            const double scaled = derivative(i) / lengths.data()[type];
            scores(type) += scaled * scaled;
        }
        const double total = scores.sum();
        if (!scores.allFinite() || !(total > 0.0) || !std::isfinite(total)) {
            reset();
            return {};
        }
        std::vector<Eigen::Index> order(
            static_cast<std::size_t>(scores.size()));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](auto a, auto b) { return scores(a) > scores(b); });
        std::vector<bool> selected(order.size(), false);
        double covered = 0.0;
        for (const auto index: order) {
            selected[static_cast<std::size_t>(index)] = true;
            covered += scores(index);
            if (covered >= 0.99 * total) break;
        }
        // A conditional posterior still factors only new observations when
        // every length is active. A sparse full-fit mask needs a reduction.
        if (require_parameter_reduction &&
            std::all_of(selected.begin(), selected.end(),
                        [](bool active) { return active; })) {
            restricted_refits_ = 0;
            return {};
        }
        ++restricted_refits_;
        return selected;
    }

    void reset()
    {
        previous_mode_.resize(0);
        restricted_refits_ = 0;
    }

private:
    Eigen::VectorXd previous_mode_;
    int restricted_refits_ = 0;
};

}  // namespace gpr

#endif
