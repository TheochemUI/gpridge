// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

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
        scales_.resize(powers_.size());
        inverse_scales_.resize(powers_.size());
        bounded_products_ = true;
        for (Eigen::Index i = 0; i < diagonal.size(); ++i) {
            const double value = diagonal(i);
            if (!(value > 0.0) || !std::isfinite(value)) return false;
            const int exponent = std::ilogb(value);
            // Integer division rounds toward zero; negative exponents need
            // floor.
            const int half =
                exponent >= 0 ? exponent / 2 : -((-exponent + 1) / 2);
            const auto row = static_cast<std::size_t>(i);
            powers_[row] = -half;
            scales_[row] = std::scalbn(1.0, -half);
            inverse_scales_[row] = std::scalbn(1.0, half);
            bounded_products_ = bounded_products_ && std::abs(half) <= 511;
        }
        return true;
    }

    [[nodiscard]] double covariance(double value, Eigen::Index row,
                                    Eigen::Index column) const noexcept
    {
        // Normal diagonals give representable, exact products of binary scales.
        if (bounded_products_)
            return value * (scales_[static_cast<std::size_t>(row)] *
                            scales_[static_cast<std::size_t>(column)]);
        // Subnormal diagonals can overflow W_ii * W_jj; shift only once.
        return std::scalbn(value, power(row) + power(column));
    }

    [[nodiscard]] double physicalFactor(double value,
                                        Eigen::Index row) const noexcept
    {
        return value * inverse_scales_[static_cast<std::size_t>(row)];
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
    std::vector<double> scales_;
    std::vector<double> inverse_scales_;
    bool bounded_products_ = true;
};

}  // namespace gpr::linalg

#endif  // GPR_LINALG_COVARIANCE_EQUILIBRATION_H_
