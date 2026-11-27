// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// D-SKI and D-SKIP: structured kernel interpolation for a gradient-enhanced GP.
// Eriksson, Dong, Lee, Bindel, Wilson, "Scaling Gaussian Process Regression
// with Derivatives", NeurIPS 2018, DOI 10.48550/arxiv.1810.12283.
//
// SKI replaces the kernel by an interpolation through a regular grid,
// k(x,x') ~ w(x)^T K_UU w(x'), with w the cubic-convolution weights (four
// nonzeros per point). D-SKI differentiates the interpolation rather than the
// kernel, so the joint energy/gradient matrix inherits the same factor:
//
//     [ K    dK  ]     [ W  ]        [ W  ]^T
//     [ dK^T d2K ]  ~  [ dW ] K_UU   [ dW ]
//
// which costs one K_UU multiply instead of an (n(d+1))^2 assembly.
//
// The grid is m^d points, so D-SKI alone is confined to low dimension. D-SKIP
// carries it to higher d by keeping the ARD product form
// k(x,x') = prod_i k_i(x_i,x_i') and compressing each pairwise product of
// one-dimensional factors back to low rank with Lanczos.
//
// Whether that helps *this* kernel is an empirical question, not an assumption:
// interpolation error and rank growth are measured against the exact matrix by
// DerivativeSKI::approximationError and the DSkipProduct rank report.

#ifndef GPR_ML_GP_DERIVATIVE_SKI_H_
#define GPR_ML_GP_DERIVATIVE_SKI_H_

#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace gpr {
namespace ski {

/// Keys' cubic convolution weight and its derivative, the interpolation D-SKI
/// differentiates. w has support abs(s) < 2 and reproduces cubics exactly.
[[nodiscard]] double cubicConvolutionWeight(double s) noexcept;
[[nodiscard]] double cubicConvolutionWeightDerivative(double s) noexcept;

/// One-dimensional interpolation onto a uniform grid: for each input the four
/// grid weights and, separately, their derivative with respect to the input.
/// Points outside the grid interior get no weights, which is reported rather
/// than clamped: silently clamping would fabricate covariance at the boundary.
struct InterpolationWeights {
    Eigen::MatrixXd W;         ///< n x m, rows sum to 1 on interior points
    Eigen::MatrixXd dW;        ///< n x m, d/dx of each row
    Eigen::Index out_of_grid;  ///< inputs with no support
};

/// Uniform grid of m points spanning [lo, hi] with two cells of padding, so
/// every interior input keeps its full four-point stencil.
class UniformGrid {
public:
    UniformGrid(double lo, double hi, Eigen::Index m);

    [[nodiscard]] Eigen::Index size() const noexcept
    {
        return m_;
    }
    [[nodiscard]] double spacing() const noexcept
    {
        return h_;
    }
    [[nodiscard]] double at(Eigen::Index i) const noexcept
    {
        return origin_ + static_cast<double>(i) * h_;
    }
    /// Grid coordinate of x in index units.
    [[nodiscard]] double indexOf(double x) const noexcept
    {
        return (x - origin_) / h_;
    }

private:
    double origin_ = 0.0;
    double h_ = 1.0;
    Eigen::Index m_ = 0;
};

[[nodiscard]] InterpolationWeights interpolate(const UniformGrid& grid,
                                               const Eigen::VectorXd& x);

/// D-SKI for one dimension of a squared-exponential factor.
///
///   k(x,x') = exp(-(x-x')^2 / (2 l^2))
///
/// Holds W, dW and the grid kernel K_UU. The grid kernel is symmetric Toeplitz
/// (a uniform grid and a stationary kernel), which is what makes the multiply
/// cheap; it is stored by its first row.
class DerivativeSKI {
public:
    /// Build the interpolant for inputs x on a grid of m points. lengthscale
    /// must be positive; m must be at least 4 for the cubic stencil to fit.
    /// A positive input range needs one interior step, which five points lack.
    DerivativeSKI(const Eigen::VectorXd& x, double lengthscale, Eigen::Index m);

    [[nodiscard]] Eigen::Index numPoints() const noexcept
    {
        return n_;
    }
    [[nodiscard]] Eigen::Index gridSize() const noexcept
    {
        return grid_.size();
    }
    [[nodiscard]] Eigen::Index outOfGrid() const noexcept
    {
        return out_of_grid_;
    }

    /// First row of the symmetric Toeplitz grid kernel.
    [[nodiscard]] const Eigen::VectorXd& gridKernelRow() const noexcept
    {
        return kuu_row_;
    }

    /// y = K_UU v, using the Toeplitz structure.
    [[nodiscard]] Eigen::VectorXd applyGridKernel(
        const Eigen::VectorXd& v) const;

    /// The 2n x 2n joint value/derivative matrix this interpolant represents.
    /// Dense, and only for validation against the exact kernel -- the point of
    /// D-SKI is never to form it.
    [[nodiscard]] Eigen::MatrixXd denseJoint() const;

    /// Exact joint value/derivative SE matrix for the same inputs, in the same
    /// block layout, so the two can be compared entry for entry.
    [[nodiscard]] static Eigen::MatrixXd exactJoint(const Eigen::VectorXd& x,
                                                    double lengthscale);

    /// Relative Frobenius error ||A_ski - A_exact|| / ||A_exact||.
    [[nodiscard]] double approximationError() const;

private:
    UniformGrid grid_;
    Eigen::MatrixXd W_;
    Eigen::MatrixXd dW_;
    Eigen::VectorXd kuu_row_;
    Eigen::VectorXd x_;
    double lengthscale_ = 1.0;
    Eigen::Index n_ = 0;
    Eigen::Index out_of_grid_ = 0;
};

/// D-SKIP: the ARD kernel is a product over dimensions, and the product of two
/// low-rank factors is compressed back to low rank by Lanczos.
///
/// The report is the point. A product kernel keeps a useful low-rank
/// representation only if the rank needed after each multiply stays bounded;
/// on a flat spectrum it does not, and rankAfterEachProduct() shows where it
/// stops being cheaper than the exact matrix.
struct DSkipReport {
    std::vector<Eigen::Index> rank_after_product;  ///< one entry per dimension
    double relative_error = 0.0;  ///< against the exact product
    Eigen::Index exact_rank = 0;  ///< numerical rank of the exact matrix
    bool rank_bounded = false;    ///< did the rank stay below the matrix size
};

/// Compress a symmetric PSD matrix to the rank capturing `tol` of its trace,
/// by Lanczos. Returns the factor Q S^{1/2} with A ~ F F^T.
[[nodiscard]] Eigen::MatrixXd lanczosLowRank(const Eigen::MatrixXd& A,
                                             double tol, Eigen::Index max_rank);

/// Run the D-SKIP product over per-dimension SE factors and report whether the
/// rank stayed bounded. `x` is n x d; one lengthscale per column.
[[nodiscard]] DSkipReport dskipProduct(const Eigen::MatrixXd& x,
                                       const Eigen::VectorXd& lengthscales,
                                       double tol, Eigen::Index max_rank);

}  // namespace ski
}  // namespace gpr

#endif  // GPR_ML_GP_DERIVATIVE_SKI_H_
