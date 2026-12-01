// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Core>
#include <vector>

namespace gpr::quantum {
struct TwistedConstraintStep {
    std::vector<Eigen::VectorXd> displacement;
    Eigen::VectorXd multipliers;
    double relativeResidual{};
    double constraintResidual{};
    bool invertible{};
};

// Solve J dq + Q lambda = -g, sum(Q_j^T dq_j) = correction.
// Q_j are d-by-k blocks with globally orthonormal columns. Endpoint and
// constraint variables remain bordered; the physical J may be singular.
TwistedConstraintStep solveTwistedConstraints(
    const std::vector<Eigen::MatrixXd> &diagonal,
    const std::vector<Eigen::VectorXd> &gradient,
    const std::vector<Eigen::MatrixXd> &normals, double coupling,
    const Eigen::MatrixXd &twist, const Eigen::VectorXd &correction);

// Symmetric matrix link coupling: neighbour blocks are -coupling; the closing
// link is -coupling*twist. Coincident short-ring contributions add explicitly.
TwistedConstraintStep solveTwistedConstraints(
    const std::vector<Eigen::MatrixXd> &diagonal,
    const std::vector<Eigen::VectorXd> &gradient,
    const std::vector<Eigen::MatrixXd> &normals,
    const Eigen::MatrixXd &coupling, const Eigen::MatrixXd &twist,
    const Eigen::VectorXd &correction);
}  // namespace gpr::quantum
