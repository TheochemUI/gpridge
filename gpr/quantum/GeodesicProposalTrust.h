// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <cmath>
#include <stdexcept>

#include "gpr/quantum/ZeroEnergyGeodesic.h"

namespace gpr::quantum {
// Coordinates share one continuous mass-weighted chart. Restricting every
// inner evaluation preserves the model's descent trajectory within the
// native displacement bound; clipping its terminal chord need not do so.
inline ZeroEnergyGeodesicPotential restrictGeodesicProposal(
    ZeroEnergyGeodesicPotential model, std::vector<Eigen::VectorXd> center,
    double radius)
{
    if (center.empty() || !(radius > 0) || !std::isfinite(radius) ||
        !model.evaluate || !model.searchHessians)
        throw std::invalid_argument(
            "A finite positive geodesic proposal domain and model are "
            "required");
    const auto d = center.front().size();
    for (const auto& q: center)
        if (d <= 0 || q.size() != d || !q.allFinite())
            throw std::invalid_argument(
                "Consistent finite geodesic domain centers required");
    auto check = [center = std::move(center),
                  radius](const std::vector<Eigen::VectorXd>& q) {
        if (q.size() != center.size())
            throw std::invalid_argument(
                "Geodesic proposal domain image count differs");
        for (std::size_t j = 0; j < q.size(); ++j) {
            if (q[j].size() != center[j].size() || !q[j].allFinite())
                throw std::invalid_argument(
                    "Geodesic proposal domain coordinates differ");
            if ((q[j] - center[j]).norm() > radius * (1 + 1e-12))
                throw std::domain_error(
                    "Geodesic model trial exceeds the native displacement "
                    "domain");
        }
    };
    auto evaluate = model.evaluate;
    auto hessians = model.searchHessians;
    model.evaluate = [check, evaluate](const auto& q) {
        check(q);
        return evaluate(q);
    };
    model.searchHessians = [check, hessians](const auto& q) {
        check(q);
        return hessians(q);
    };
    return model;
}
}  // namespace gpr::quantum
