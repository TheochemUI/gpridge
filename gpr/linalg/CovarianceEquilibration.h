// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem

#ifndef GPR_LINALG_COVARIANCE_EQUILIBRATION_H_
#define GPR_LINALG_COVARIANCE_EQUILIBRATION_H_

#include <Eigen/Core>

#include <cmath>
#include <vector>

namespace gpr::linalg {

/// Power-of-two row units for a positive covariance diagonal. If W_ii=2^p_i,
/// the diagonal of W C W lies in [1,4). The physical factor is W^{-1} L_scaled;
/// restoring it preserves all physical solve, likelihood and rank-update APIs.
class CovarianceEquilibration {
public:
    template <typename Derived>
    bool compute(const Eigen::MatrixBase<Derived>& diagonal)
    {
        powers_.resize(static_cast<std::size_t>(diagonal.size()));
        for (Eigen::Index i = 0; i < diagonal.size(); ++i) {
            const double value = diagonal(i);
            if (!(value > 0.0) || !std::isfinite(value)) return false;
            const int exponent = std::ilogb(value);
            // Integer division rounds toward zero; negative exponents need floor.
            const int half = exponent >= 0 ? exponent / 2
                                           : -((-exponent + 1) / 2);
            powers_[static_cast<std::size_t>(i)] = -half;
        }
        return true;
    }

    [[nodiscard]] double covariance(double value, Eigen::Index row,
                                      Eigen::Index column) const noexcept
    {
        // One exponent shift avoids overflow in the product W_ii * W_jj.
        return std::scalbn(value, power(row) + power(column));
    }

    [[nodiscard]] double physicalFactor(double value,
                                         Eigen::Index row) const noexcept
    {
        return std::scalbn(value, -power(row));
    }

    template <typename Derived>
    void scaleLower(Eigen::MatrixBase<Derived>& matrix) const
    {
        for (Eigen::Index j = 0; j < matrix.cols(); ++j)
            for (Eigen::Index i = j; i < matrix.rows(); ++i)
                matrix(i, j) = covariance(matrix(i, j), i, j);
    }

    template <typename Derived>
    void restoreFactor(Eigen::MatrixBase<Derived>& factor) const
    {
        for (Eigen::Index j = 0; j < factor.cols(); ++j)
            for (Eigen::Index i = j; i < factor.rows(); ++i)
                factor(i, j) = physicalFactor(factor(i, j), i);
    }

private:
    [[nodiscard]] int power(Eigen::Index row) const noexcept
    {
        return powers_[static_cast<std::size_t>(row)];
    }
    std::vector<int> powers_;
};

}  // namespace gpr::linalg

#endif  // GPR_LINALG_COVARIANCE_EQUILIBRATION_H_
