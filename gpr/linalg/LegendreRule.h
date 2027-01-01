// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>

namespace gpr::quadrature {

struct LegendreRule {
    Eigen::VectorXd nodes;
    Eigen::VectorXd weights;
};

struct Lobatto {
    Eigen::VectorXd nodes;
    Eigen::VectorXd weights;
    Eigen::MatrixXd derivative;  // (i,j) is the derivative of l_j at x_i.
};

/// @brief Integrate on [-1, 1] with count interior nodes.
LegendreRule gaussLegendre(int count);

/// @brief Collocate polynomials of degree order at both endpoints and order - 1
/// interior nodes of [-1, 1].
Lobatto lobatto(int order);

}  // namespace gpr::quadrature
