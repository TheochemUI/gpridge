// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include "CanonicalTileKernels.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "TileProduct.h"

#if defined(EIGEN_USE_BLAS) || defined(EIGEN_USE_LAPACKE) || \
    defined(EIGEN_USE_MKL_ALL)
#error "Canonical tile kernels require private, compiled Eigen arithmetic"
#endif

namespace gpr::linalg::portable_tiles {

bool fullTileInPlaceAvailable() noexcept
{
    return canonical::wideTileProductAvailable();
}

void subtract(double* out, std::ptrdiff_t out_stride, const double* left,
              std::ptrdiff_t left_stride, const double* right,
              std::ptrdiff_t right_stride, std::ptrdiff_t rows,
              std::ptrdiff_t columns, std::ptrdiff_t depth,
              bool transpose_right)
{
    using Stride = Eigen::OuterStride<>;
    using ConstMap = Eigen::Map<const Eigen::MatrixXd, 0, Stride>;
    Eigen::Map<Eigen::MatrixXd, 0, Stride> result(out, rows, columns,
                                                  Stride(out_stride));
    const ConstMap a(left, rows, depth, Stride(left_stride));
    if (transpose_right) {
        const ConstMap b(right, columns, depth, Stride(right_stride));
        canonical::subtractTileProduct<true>(result, a, b);
    } else {
        const ConstMap b(right, depth, columns, Stride(right_stride));
        canonical::subtractTileProduct(result, a, b);
    }
}

void addTransposeProduct(double* out, const double* left, const double* right,
                         std::ptrdiff_t rows, std::ptrdiff_t columns,
                         std::ptrdiff_t depth)
{
    using ConstMap = Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64>;
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> result(out, rows, columns);
    const ConstMap a(left, depth, rows), b(right, depth, columns);
    result.noalias() += a.transpose() * b;
}

bool factorLower(double* matrix, std::ptrdiff_t order)
{
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> block(matrix, order, order);
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> factor(block);
    return factor.info() == Eigen::Success;
}

void solveLeft(const double* factor, double* rhs, std::ptrdiff_t order,
               std::ptrdiff_t columns, bool lower)
{
    const Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> diagonal(
        factor, order, order);
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> result(rhs, order, columns);
    if (lower)
        diagonal.triangularView<Eigen::Lower>().solveInPlace(result);
    else
        diagonal.triangularView<Eigen::Upper>().solveInPlace(result);
}

void solveRightUpper(const double* factor, double* rhs, std::ptrdiff_t rows,
                     std::ptrdiff_t order)
{
    const Eigen::Map<const Eigen::MatrixXd, Eigen::Aligned64> diagonal(
        factor, order, order);
    Eigen::Map<Eigen::MatrixXd, Eigen::Aligned64> result(rhs, rows, order);
    diagonal.triangularView<Eigen::Upper>().solveInPlace<Eigen::OnTheRight>(
        result);
}

}  // namespace gpr::linalg::portable_tiles
