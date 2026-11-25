// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <cmath>

namespace gpr::optim {

enum class SecantHessianMethod { Bofill };

/// Apply the measured P-RFO walk's existing Bofill/Powell symmetric
/// Broyden direct-Hessian update to caller-owned state.
class SecantHessian {
public:
    static bool update(Eigen::MatrixXd& matrix, SecantHessianMethod,
                       const Eigen::VectorXd& step,
                       const Eigen::VectorXd& gradient_change)
    {
        if (matrix.rows() == 0 || matrix.rows() != matrix.cols() ||
            step.size() != matrix.rows() ||
            gradient_change.size() != matrix.rows() || !matrix.allFinite() ||
            !step.allFinite() || !gradient_change.allFinite())
            return false;
        const Eigen::VectorXd residual = gradient_change - matrix * step;
        const double rs = residual.dot(step);
        const double ss = step.squaredNorm();
        const double rr = residual.squaredNorm();
        if (!(ss > 0.0) || !(rr > 0.0)) return false;
        const double phi = rs * rs / (rr * ss);
        Eigen::MatrixXd update =
            (1.0 - phi) *
            ((residual * step.transpose() + step * residual.transpose()) / ss -
             rs / (ss * ss) * step * step.transpose());
        if (std::abs(rs) > 0.0)
            update += phi * residual * residual.transpose() / rs;
        if (!update.allFinite()) return false;
        matrix += 0.5 * (update + update.transpose());
        return true;
    }
};

}  // namespace gpr::optim
