// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_GP_DENSE_CHOLESKY_OPS_H_
#define GPR_ML_GP_DENSE_CHOLESKY_OPS_H_

#include "../../../backend/Macros.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>

namespace gpr {
namespace gp_dense {

inline bool cholesky(const EigenMatrix& covariance, EigenMatrix& factor)
{
    Eigen::LLT<EigenMatrix> llt(covariance);
    if (llt.info() != Eigen::Success) return false;
    factor = llt.matrixL().toDenseMatrix();
    return true;
}

inline Eigen::VectorXd forwardSolve(const EigenMatrix& lower,
                                    const Eigen::VectorXd& rhs)
{
    return lower.triangularView<Eigen::Lower>().solve(rhs);
}

inline Eigen::VectorXd backSolve(const EigenMatrix& lower,
                                 const Eigen::VectorXd& rhs)
{
    return lower.transpose().triangularView<Eigen::Upper>().solve(rhs);
}

inline EigenMatrix forwardSolveMat(const EigenMatrix& lower,
                                   const EigenMatrix& rhs)
{
    return lower.triangularView<Eigen::Lower>().solve(rhs);
}

inline EigenMatrix backSolveMat(const EigenMatrix& lower,
                                const EigenMatrix& rhs)
{
    return lower.transpose().triangularView<Eigen::Upper>().solve(rhs);
}

inline Eigen::VectorXd solve(const EigenMatrix& lower,
                             const Eigen::VectorXd& rhs)
{
    return backSolve(lower, forwardSolve(lower, rhs));
}

inline EigenMatrix solveMat(const EigenMatrix& lower, const EigenMatrix& rhs)
{
    return backSolveMat(lower, forwardSolveMat(lower, rhs));
}

inline EigenMatrix choleskyInverse(const EigenMatrix& lower)
{
    const EigenMatrix identity =
        EigenMatrix::Identity(lower.rows(), lower.cols());
    const EigenMatrix lower_inverse =
        lower.triangularView<Eigen::Lower>().solve(identity);
    return lower_inverse.transpose() * lower_inverse;
}

inline Eigen::VectorXd forwardSolveMatColwiseSquaredNorm(
    const EigenMatrix& lower, const EigenMatrix& rhs)
{
    const EigenMatrix solved = forwardSolveMat(lower, rhs);
    return solved.colwise().squaredNorm().transpose();
}

}  // namespace gp_dense
}  // namespace gpr

#endif  // GPR_ML_GP_DENSE_CHOLESKY_OPS_H_
