// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace gpr::optim {

/// Unit Cartesian directions that turn the smaller side of each acyclic
/// bond about that bond's axis: the torsions, the generic soft modes of a
/// molecule, with no model or fit behind them. A bond on a ring joins its
/// two ends through the rest of the graph and turns nothing; a bond whose
/// smaller side lies on the axis, a terminal atom, moves nothing. One
/// column per turning bond, in the order the bonds were given, with the
/// bond returned beside it.
struct FragmentRotations {
    Eigen::MatrixXd directions;
    std::vector<std::pair<int, int>> bonds;
};

inline FragmentRotations fragmentRotationDirections(
    const Eigen::VectorXd& positions,
    const std::vector<std::pair<int, int>>& bonds)
{
    FragmentRotations out;
    const Eigen::Index dof = positions.size();
    if (dof < 6 || dof % 3 != 0 || !positions.allFinite()) return out;
    const int n = static_cast<int>(dof / 3);
    std::vector<std::vector<int>> adjacent(static_cast<std::size_t>(n));
    for (const auto& [a, b]: bonds) {
        if (a < 0 || b < 0 || a >= n || b >= n || a == b) continue;
        adjacent[static_cast<std::size_t>(a)].push_back(b);
        adjacent[static_cast<std::size_t>(b)].push_back(a);
    }
    const auto atom = [&](int i) {
        return Eigen::Vector3d(positions.segment<3>(3 * i));
    };
    // The atoms reached from `from` without crossing the bond (from, other).
    const auto side = [&](int from, int other) {
        std::vector<char> seen(static_cast<std::size_t>(n), 0);
        std::vector<int> stack{from};
        seen[static_cast<std::size_t>(from)] = 1;
        while (!stack.empty()) {
            const int here = stack.back();
            stack.pop_back();
            for (const int next: adjacent[static_cast<std::size_t>(here)]) {
                if (here == from && next == other) continue;
                if (seen[static_cast<std::size_t>(next)]) continue;
                seen[static_cast<std::size_t>(next)] = 1;
                stack.push_back(next);
            }
        }
        return seen;
    };
    std::vector<Eigen::VectorXd> columns;
    for (const auto& [a, b]: bonds) {
        if (a < 0 || b < 0 || a >= n || b >= n || a == b) continue;
        std::vector<char> reached = side(a, b);
        if (reached[static_cast<std::size_t>(b)]) continue;  // on a ring
        int count = 0;
        for (const char flag: reached) count += flag;
        if (2 * count > n) {
            reached = side(b, a);
        }
        const Eigen::Vector3d origin = atom(a);
        Eigen::Vector3d axis = atom(b) - origin;
        const double length = axis.norm();
        if (!(length > 0.0)) continue;
        axis /= length;
        Eigen::VectorXd direction = Eigen::VectorXd::Zero(dof);
        double scale = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!reached[static_cast<std::size_t>(i)]) continue;
            const Eigen::Vector3d arm = atom(i) - origin;
            scale = std::max(scale, arm.norm());
            direction.segment<3>(3 * i) = axis.cross(arm);
        }
        const double norm = direction.norm();
        // A side on the axis moves by nothing beyond roundoff of its reach.
        if (!(norm > std::numeric_limits<double>::epsilon() * dof * scale))
            continue;
        columns.push_back(direction / norm);
        out.bonds.emplace_back(a, b);
    }
    out.directions.resize(dof, static_cast<Eigen::Index>(columns.size()));
    for (std::size_t j = 0; j < columns.size(); ++j)
        out.directions.col(static_cast<Eigen::Index>(j)) = columns[j];
    return out;
}

}  // namespace gpr::optim
