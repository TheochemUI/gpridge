// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file StructuredOperators.h
 * @brief High-performance structured SymmetricOperator implementations for
 * gpr::linalg::linop (OpenMP + BLAS-3 + Radix-2 FFT + CSR SpMM + TT-MPO).
 *
 * Every operator implements SymmetricOperator (order, block apply, diagonal,
 * column, applyFlops) so it plugs directly into batchConjugateGradients,
 * partialPivotedCholesky, randomizedNystromPreconditioner,
 * hutchinsonPlusPlusTrace, LanczosVarianceCache, and KrylovCovarianceSolver:
 *   - ToeplitzFftOperator: O(rhs * n log n) radix-2 FFT circulant embedding
 *   - KroneckerOperator: OpenMP/BLAS-3 Kronecker product A_0 x ... x A_{d-1}
 *   - StructuredInterpolationOperator: lock-free OpenMP CSR W * K_grid * W^T
 *   - SparseMatrixOperator: OpenMP row-parallel CSR symmetric SpMM
 *   - LowRankFeatureOperator: BLAS-3 Phi * Phi^T feature operator
 *   - TensorTrainMpoOperator: symmetric Tensor-Train MPO (Kronecker-sum/TT)
 *   - KroneckerSpdeOperator: OpenMP 1D/2D/3D Matern SPDE Q_alpha & Q_alpha^{-1}
 */

#ifndef GPR_LINALG_LINOP_STRUCTURED_OPERATORS_H_
#define GPR_LINALG_LINOP_STRUCTURED_OPERATORS_H_

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "Operator.h"
#include "gpr/bo/SpectralApproximations.h"

namespace gpr::linalg::linop {

namespace detail {

/// @brief Precomputed iterative radix-2 Cooley-Tukey FFT plan (zero allocs per call).
class Radix2FftPlan {
public:
    explicit Radix2FftPlan(std::size_t size) : n_(size)
    {
        if (n_ == 0 || (n_ & (n_ - 1)) != 0) {
            throw std::invalid_argument("Radix2FftPlan requires power-of-two size");
        }
        unsigned bits = 0;
        for (std::size_t t = n_; t > 1; t >>= 1) ++bits;
        bitrev_.resize(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            std::size_t r = 0;
            for (unsigned b = 0; b < bits; ++b) {
                r = (r << 1) | ((i >> b) & 1u);
            }
            bitrev_[i] = r;
        }
        // Precompute stage twiddle factors for forward (-2pi) and inverse (+2pi).
        const double two_pi = 2.0 * std::numbers::pi;
        for (std::size_t len = 2; len <= n_; len <<= 1) {
            const std::size_t half = len >> 1;
            std::vector<std::complex<double>> fwd(half), inv(half);
            const double ang = two_pi / static_cast<double>(len);
            for (std::size_t k = 0; k < half; ++k) {
                const double c = std::cos(ang * static_cast<double>(k));
                const double s = std::sin(ang * static_cast<double>(k));
                fwd[k] = {c, -s};
                inv[k] = {c, s};
            }
            tw_fwd_.push_back(std::move(fwd));
            tw_inv_.push_back(std::move(inv));
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return n_; }

    void execute(std::vector<std::complex<double>>& buf, bool inverse) const
    {
        for (std::size_t i = 0; i < n_; ++i) {
            const std::size_t j = bitrev_[i];
            if (i < j) std::swap(buf[i], buf[j]);
        }
        const auto& tw_stages = inverse ? tw_inv_ : tw_fwd_;
        std::size_t stage = 0;
        for (std::size_t len = 2; len <= n_; len <<= 1, ++stage) {
            const std::size_t half = len >> 1;
            const auto& tw = tw_stages[stage];
            for (std::size_t base = 0; base < n_; base += len) {
                for (std::size_t k = 0; k < half; ++k) {
                    const std::complex<double> u = buf[base + k];
                    const std::complex<double> v = buf[base + k + half] * tw[k];
                    buf[base + k] = u + v;
                    buf[base + k + half] = u - v;
                }
            }
        }
        if (inverse) {
            const double inv_n = 1.0 / static_cast<double>(n_);
            for (auto& z : buf) z *= inv_n;
        }
    }

private:
    std::size_t n_ = 0;
    std::vector<std::size_t> bitrev_;
    std::vector<std::vector<std::complex<double>>> tw_fwd_;
    std::vector<std::vector<std::complex<double>>> tw_inv_;
};

}  // namespace detail

// ---------------------------------------------------------------------------
// 1. O(n log n) Radix-2 FFT Symmetric Toeplitz Operator
// ---------------------------------------------------------------------------

/// @brief Symmetric Toeplitz operator T_{i,j} = first_row(|i - j|) applied in
/// O(rhs * n log n) via circulant embedding + radix-2 FFT, OpenMP-parallel
/// across right-hand-side columns.
class ToeplitzFftOperator final : public SymmetricOperator {
public:
    explicit ToeplitzFftOperator(Eigen::VectorXd first_row)
        : first_row_(std::move(first_row)),
          fft_size_(nextPow2(first_row_.size())),
          plan_(fft_size_)
    {
        if (first_row_.size() <= 0 || !first_row_.allFinite()) {
            throw std::invalid_argument(
                "ToeplitzFftOperator requires a non-empty finite first row");
        }
        const Eigen::Index n = first_row_.size();
        // Embed into symmetric circulant of length M >= 2n - 1:
        // c_circ = [c_0, c_1, ..., c_{n-1}, 0, ..., 0, c_{n-1}, ..., c_1].
        std::vector<std::complex<double>> circ(fft_size_, {0.0, 0.0});
        circ[0] = {first_row_[0], 0.0};
        for (Eigen::Index k = 1; k < n; ++k) {
            circ[static_cast<std::size_t>(k)] = {first_row_[k], 0.0};
            circ[fft_size_ - static_cast<std::size_t>(k)] = {first_row_[k], 0.0};
        }
        plan_.execute(circ, /*inverse=*/false);
        spectrum_.resize(fft_size_);
        for (std::size_t i = 0; i < fft_size_; ++i) {
            spectrum_[i] = circ[i].real();
        }
    }

    [[nodiscard]] Eigen::Index order() const override
    {
        return first_row_.size();
    }

    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        const Eigen::Index n = first_row_.size();
        const Eigen::Index rhs = X.cols();
        if (X.rows() != n) {
            throw std::invalid_argument("ToeplitzFftOperator input size mismatch");
        }
        Y.resize(n, rhs);
        if (rhs == 0) return;

        // Small-n fast path: direct memory-local dot product beats FFT overhead.
        if (n <= 48) {
#pragma omp parallel for schedule(static) if (rhs >= 4)
            for (Eigen::Index c = 0; c < rhs; ++c) {
                for (Eigen::Index i = 0; i < n; ++i) {
                    double s = 0.0;
                    for (Eigen::Index j = 0; j < n; ++j) {
                        s += first_row_[std::abs(i - j)] * X(j, c);
                    }
                    Y(i, c) = s;
                }
            }
            return;
        }

        // Pack pairs of real columns into complex FFTs (re + i * im) to halve
        // total FFT count!
        const Eigen::Index pairs = (rhs + 1) / 2;
#pragma omp parallel for schedule(static) if (pairs >= 2)
        for (Eigen::Index p = 0; p < pairs; ++p) {
            const Eigen::Index c0 = 2 * p;
            const Eigen::Index c1 = c0 + 1;
            const bool has_c1 = c1 < rhs;
            std::vector<std::complex<double>> buf(fft_size_, {0.0, 0.0});
            for (Eigen::Index i = 0; i < n; ++i) {
                buf[static_cast<std::size_t>(i)] = {
                    X(i, c0), has_c1 ? X(i, c1) : 0.0};
            }
            plan_.execute(buf, /*inverse=*/false);
            for (std::size_t i = 0; i < fft_size_; ++i) {
                buf[i] *= spectrum_[i];
            }
            plan_.execute(buf, /*inverse=*/true);
            for (Eigen::Index i = 0; i < n; ++i) {
                Y(i, c0) = buf[static_cast<std::size_t>(i)].real();
                if (has_c1) {
                    Y(i, c1) = buf[static_cast<std::size_t>(i)].imag();
                }
            }
        }
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        return Eigen::VectorXd::Constant(first_row_.size(), first_row_[0]);
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        const Eigen::Index n = first_row_.size();
        if (j < 0 || j >= n) {
            throw std::out_of_range("ToeplitzFftOperator column out of range");
        }
        Eigen::VectorXd col(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            col[i] = first_row_[std::abs(i - j)];
        }
        return col;
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        const double m = static_cast<double>(fft_size_);
        // Two paired real-packed FFTs per 2 columns: ~5 M log2(M) flops per col.
        return static_cast<double>(rhs) * 5.0 * m * std::log2(m);
    }

    [[nodiscard]] const Eigen::VectorXd& firstRow() const noexcept
    {
        return first_row_;
    }

private:
    static std::size_t nextPow2(Eigen::Index n)
    {
        const std::size_t need =
            static_cast<std::size_t>(std::max<Eigen::Index>(1, 2 * n - 1));
        std::size_t p = 1;
        while (p < need) p <<= 1;
        return p;
    }

    Eigen::VectorXd first_row_;
    std::size_t fft_size_ = 0;
    detail::Radix2FftPlan plan_;
    std::vector<double> spectrum_;
};

// ---------------------------------------------------------------------------
// 2. OpenMP + BLAS-3 Kronecker Product Operator A_0 x A_1 [x A_2]
// ---------------------------------------------------------------------------

/// @brief Multi-dimensional Kronecker product operator A = A_0 x ... x A_{d-1}
/// (axis 0 fastest: index i0 + n0 * (i1 + n1 * i2)).
///
/// Each factor may be ANY SymmetricOperator (e.g. DenseOperator or
/// ToeplitzFftOperator for O(N log N) multi-dimensional Toeplitz!). Applies
/// mode products with OpenMP parallelism across slices and RHS columns.
class KroneckerOperator final : public SymmetricOperator {
public:
    explicit KroneckerOperator(
        std::vector<std::shared_ptr<const SymmetricOperator>> factors)
        : factors_(std::move(factors))
    {
        if (factors_.empty() || factors_.size() > 3) {
            throw std::invalid_argument(
                "KroneckerOperator supports 1, 2, or 3 factors");
        }
        order_ = 1;
        for (const auto& f : factors_) {
            if (!f || f->order() <= 0) {
                throw std::invalid_argument("invalid Kronecker factor operator");
            }
            dims_.push_back(f->order());
            order_ *= f->order();
        }
    }

    [[nodiscard]] Eigen::Index order() const override { return order_; }

    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        if (X.rows() != order_) {
            throw std::invalid_argument("KroneckerOperator input size mismatch");
        }
        const Eigen::Index rhs = X.cols();
        if (factors_.size() == 1) {
            factors_[0]->apply(X, Y);
            return;
        }
        Y.resize(order_, rhs);
        if (rhs == 0) return;

        if (factors_.size() == 2) {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1];
#pragma omp parallel for schedule(static) if (rhs >= 2)
            for (Eigen::Index c = 0; c < rhs; ++c) {
                Eigen::MatrixXd V =
                    Eigen::Map<const Eigen::MatrixXd>(X.col(c).data(), n0, n1);
                Eigen::MatrixXd T0;
                factors_[0]->apply(V, T0);  // n0 x n1
                Eigen::MatrixXd T0t = T0.transpose();
                Eigen::MatrixXd T1;
                factors_[1]->apply(T0t, T1);  // n1 x n0
                Eigen::MatrixXd Out = T1.transpose();
                Eigen::Map<Eigen::MatrixXd>(Y.col(c).data(), n0, n1) = Out;
            }
            return;
        }

        // 3D: layout i0 + n0 * (i1 + n1 * i2).
        const Eigen::Index n0 = dims_[0], n1 = dims_[1], n2 = dims_[2];
        const Eigen::Index n01 = n0 * n1;
        for (Eigen::Index c = 0; c < rhs; ++c) {
            // Mode 0: parallel across n2 slices (each slice is n0 x n1).
            Eigen::MatrixXd T0(n01, n2);
#pragma omp parallel for schedule(static) if (n2 >= 4)
            for (Eigen::Index k = 0; k < n2; ++k) {
                Eigen::MatrixXd sl = Eigen::Map<const Eigen::MatrixXd>(
                    X.col(c).data() + k * n01, n0, n1);
                Eigen::MatrixXd out_sl;
                factors_[0]->apply(sl, out_sl);
                Eigen::Map<Eigen::MatrixXd>(T0.col(k).data(), n0, n1) = out_sl;
            }

            // Mode 1: parallel across n2 slices (apply factors_[1] to transpose).
            Eigen::MatrixXd T1(n01, n2);
#pragma omp parallel for schedule(static) if (n2 >= 4)
            for (Eigen::Index k = 0; k < n2; ++k) {
                Eigen::MatrixXd sl_t =
                    Eigen::Map<const Eigen::MatrixXd>(T0.col(k).data(), n0, n1)
                        .transpose();
                Eigen::MatrixXd out_t;
                factors_[1]->apply(sl_t, out_t);
                Eigen::Map<Eigen::MatrixXd>(T1.col(k).data(), n0, n1) =
                    out_t.transpose();
            }

            // Mode 2: T1 is (n0*n1) x n2 -> apply factors_[2] to T1^T in row chunks.
            const Eigen::Index chunk = std::max<Eigen::Index>(1, n01 / 24);
            const Eigen::Index nchunks = (n01 + chunk - 1) / chunk;
#pragma omp parallel for schedule(static) if (nchunks >= 2 && n01 >= 256)
            for (Eigen::Index ch = 0; ch < nchunks; ++ch) {
                const Eigen::Index r0 = ch * chunk;
                const Eigen::Index rc = std::min(chunk, n01 - r0);
                Eigen::MatrixXd blk = T1.middleRows(r0, rc).transpose();
                Eigen::MatrixXd out_blk;
                factors_[2]->apply(blk, out_blk);
                for (Eigen::Index k = 0; k < n2; ++k) {
                    for (Eigen::Index r = 0; r < rc; ++r) {
                        Y(r0 + r + k * n01, c) = out_blk(k, r);
                    }
                }
            }
        }
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        Eigen::VectorXd d = factors_[0]->diagonal();
        for (std::size_t k = 1; k < factors_.size(); ++k) {
            const Eigen::VectorXd dk = factors_[k]->diagonal();
            Eigen::VectorXd next(d.size() * dk.size());
            for (Eigen::Index j = 0; j < dk.size(); ++j) {
                next.segment(j * d.size(), d.size()) = dk[j] * d;
            }
            d = std::move(next);
        }
        return d;
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        if (j < 0 || j >= order_) {
            throw std::out_of_range("KroneckerOperator column out of range");
        }
        Eigen::Index rem = j;
        Eigen::VectorXd col;
        for (std::size_t k = 0; k < factors_.size(); ++k) {
            const Eigen::Index idx_k = rem % dims_[k];
            rem /= dims_[k];
            const Eigen::VectorXd ck = factors_[k]->column(idx_k);
            if (k == 0) {
                col = ck;
            } else {
                Eigen::VectorXd next(col.size() * ck.size());
                for (Eigen::Index a = 0; a < ck.size(); ++a) {
                    next.segment(a * col.size(), col.size()) = ck[a] * col;
                }
                col = std::move(next);
            }
        }
        return col;
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        double total = 0.0;
        for (std::size_t k = 0; k < factors_.size(); ++k) {
            const Eigen::Index other = order_ / dims_[k];
            total += factors_[k]->applyFlops(other * rhs);
        }
        return total;
    }

private:
    std::vector<std::shared_ptr<const SymmetricOperator>> factors_;
    std::vector<Eigen::Index> dims_;
    Eigen::Index order_ = 0;
};

// ---------------------------------------------------------------------------
// 3. OpenMP Row-Parallel CSR Symmetric Sparse Matrix Operator
// ---------------------------------------------------------------------------

/// @brief Symmetric sparse matrix SymmetricOperator with lock-free OpenMP CSR SpMM.
class SparseMatrixOperator final : public SymmetricOperator {
public:
    using RowSparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;

    explicit SparseMatrixOperator(const Eigen::SparseMatrix<double>& matrix)
        : mat_(matrix)
    {
        if (mat_.rows() != mat_.cols() || mat_.rows() <= 0) {
            throw std::invalid_argument(
                "SparseMatrixOperator requires a non-empty square matrix");
        }
        mat_.makeCompressed();
    }

    [[nodiscard]] Eigen::Index order() const override { return mat_.rows(); }

    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        const Eigen::Index n = mat_.rows();
        const Eigen::Index rhs = X.cols();
        if (X.rows() != n) {
            throw std::invalid_argument("SparseMatrixOperator input size mismatch");
        }
        Y.resize(n, rhs);
        const int* outer = mat_.outerIndexPtr();
        const int* inner = mat_.innerIndexPtr();
        const double* vals = mat_.valuePtr();

#pragma omp parallel for schedule(static) if (n >= 256)
        for (Eigen::Index i = 0; i < n; ++i) {
            const int start = outer[i];
            const int end = outer[i + 1];
            for (Eigen::Index c = 0; c < rhs; ++c) {
                double s = 0.0;
                for (int p = start; p < end; ++p) {
                    s += vals[p] * X(inner[p], c);
                }
                Y(i, c) = s;
            }
        }
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        return mat_.diagonal();
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        if (j < 0 || j >= mat_.rows()) {
            throw std::out_of_range("SparseMatrixOperator column out of range");
        }
        // Matrix is symmetric, so column j equals row j.
        Eigen::VectorXd col = Eigen::VectorXd::Zero(mat_.rows());
        for (RowSparse::InnerIterator it(mat_, j); it; ++it) {
            col[it.col()] = it.value();
        }
        return col;
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        return 2.0 * static_cast<double>(mat_.nonZeros()) *
               static_cast<double>(rhs);
    }

private:
    RowSparse mat_;
};

// ---------------------------------------------------------------------------
// 4. Structured Kernel Interpolation Operator W * K_grid * W^T (KISS-GP / SKI)
// ---------------------------------------------------------------------------

/// @brief KISS-GP / SKI operator A = scale * W * K_grid * W^T.
///
/// Stores both CSR W and CSR W^T so both W^T * X and W * Z execute as lock-free
/// OpenMP row-parallel SpMMs. Plugs directly into KrylovCovarianceSolver,
/// batchConjugateGradients, and randomizedNystromPreconditioner!
class StructuredInterpolationOperator final : public SymmetricOperator {
public:
    using RowSparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;

    StructuredInterpolationOperator(
        const Eigen::SparseMatrix<double>& W,
        std::shared_ptr<const SymmetricOperator> grid_op, double scale = 1.0)
        : W_row_(W),
          Wt_row_(W.transpose()),
          grid_op_(std::move(grid_op)),
          scale_(scale)
    {
        if (!grid_op_ || W_row_.rows() <= 0 ||
            W_row_.cols() != grid_op_->order() || !(scale_ > 0.0)) {
            throw std::invalid_argument(
                "invalid StructuredInterpolationOperator arguments");
        }
        W_row_.makeCompressed();
        Wt_row_.makeCompressed();
    }

    [[nodiscard]] Eigen::Index order() const override { return W_row_.rows(); }

    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        if (X.rows() != W_row_.rows()) {
            throw std::invalid_argument(
                "StructuredInterpolationOperator input size mismatch");
        }
        Eigen::MatrixXd WtX;
        spmm(Wt_row_, X, WtX);
        Eigen::MatrixXd KWtX;
        grid_op_->apply(WtX, KWtX);
        spmm(W_row_, KWtX, Y);
        if (scale_ != 1.0) Y *= scale_;
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        // Exact diagonal: scale * w_i^T K_grid w_i using sparse row support.
        const Eigen::Index n = W_row_.rows();
        const Eigen::Index m = W_row_.cols();
        Eigen::VectorXd diag(n);
        const int* outer = W_row_.outerIndexPtr();
        const int* inner = W_row_.innerIndexPtr();
        const double* vals = W_row_.valuePtr();

        // Batch small blocks of unit-row vectors through grid_op_->apply.
        const Eigen::Index blk = 64;
        for (Eigen::Index r0 = 0; r0 < n; r0 += blk) {
            const Eigen::Index rc = std::min(blk, n - r0);
            Eigen::MatrixXd Wr = Eigen::MatrixXd::Zero(m, rc);
            for (Eigen::Index c = 0; c < rc; ++c) {
                for (int p = outer[r0 + c]; p < outer[r0 + c + 1]; ++p) {
                    Wr(inner[p], c) = vals[p];
                }
            }
            Eigen::MatrixXd KWr;
            grid_op_->apply(Wr, KWr);
            for (Eigen::Index c = 0; c < rc; ++c) {
                diag[r0 + c] = scale_ * Wr.col(c).dot(KWr.col(c));
            }
        }
        return diag;
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        if (j < 0 || j >= W_row_.rows()) {
            throw std::out_of_range(
                "StructuredInterpolationOperator column out of range");
        }
        Eigen::MatrixXd wj = Eigen::MatrixXd::Zero(W_row_.cols(), 1);
        for (RowSparse::InnerIterator it(W_row_, j); it; ++it) {
            wj(it.col(), 0) = it.value();
        }
        Eigen::MatrixXd Kwj;
        grid_op_->apply(wj, Kwj);
        Eigen::MatrixXd out;
        spmm(W_row_, Kwj, out);
        return scale_ * out.col(0);
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        return 4.0 * static_cast<double>(W_row_.nonZeros()) *
                   static_cast<double>(rhs) +
               grid_op_->applyFlops(rhs);
    }

private:
    static void spmm(const RowSparse& A, const Eigen::MatrixXd& X,
                     Eigen::MatrixXd& Y)
    {
        const Eigen::Index rows = A.rows();
        const Eigen::Index rhs = X.cols();
        Y.resize(rows, rhs);
        const int* outer = A.outerIndexPtr();
        const int* inner = A.innerIndexPtr();
        const double* vals = A.valuePtr();
#pragma omp parallel for schedule(static) if (rows >= 256)
        for (Eigen::Index i = 0; i < rows; ++i) {
            const int start = outer[i];
            const int end = outer[i + 1];
            for (Eigen::Index c = 0; c < rhs; ++c) {
                double s = 0.0;
                for (int p = start; p < end; ++p) {
                    s += vals[p] * X(inner[p], c);
                }
                Y(i, c) = s;
            }
        }
    }

    RowSparse W_row_;
    RowSparse Wt_row_;
    std::shared_ptr<const SymmetricOperator> grid_op_;
    double scale_ = 1.0;
};

// ---------------------------------------------------------------------------
// 5. Low-Rank Feature Operator Phi * Phi^T (ORFF / Nystrom / POD)
// ---------------------------------------------------------------------------

/// @brief Symmetric low-rank feature operator A = Phi * Phi^T (two BLAS-3 GEMMs).
class LowRankFeatureOperator final : public SymmetricOperator {
public:
    explicit LowRankFeatureOperator(Eigen::MatrixXd features)
        : phi_(std::move(features))
    {
        if (phi_.rows() <= 0 || phi_.cols() <= 0) {
            throw std::invalid_argument("LowRankFeatureOperator requires non-empty features");
        }
    }

    [[nodiscard]] Eigen::Index order() const override { return phi_.rows(); }

    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        const Eigen::MatrixXd tmp = phi_.transpose() * X;
        Y.noalias() = phi_ * tmp;
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        return phi_.rowwise().squaredNorm();
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        return phi_ * phi_.row(j).transpose();
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        return 4.0 * static_cast<double>(phi_.rows()) *
               static_cast<double>(phi_.cols()) * static_cast<double>(rhs);
    }

private:
    Eigen::MatrixXd phi_;
};

// ---------------------------------------------------------------------------
// 6. Tensor-Train Matrix Product Operator (TT-MPO / Low-Rank Kronecker Sum)
// ---------------------------------------------------------------------------

/// @brief Symmetric Tensor-Train Matrix Product Operator (MPO) of d cores.
///
/// Represents A(i_0..i_{d-1}, j_0..j_{d-1}) = sum_{a_1..a_{d-1}}
///   W_0(0, i_0, j_0, a_1) W_1(a_1, i_1, j_1, a_2) ... W_{d-1}(a_{d-1}, i_{d-1}, j_{d-1}, 0)
/// with flat index layout i_0 + n_0 * (i_1 + n_1 * i_2 ...).
///
/// Supports direct construction from sums of Kronecker products (exact TT-MPO
/// of 3D IGA/FVM/PDE stiffness & covariance sums, rank = number of terms!) and
/// exact O(rhs * N * sum_k n_k r_k r_{k+1}) contraction.
class TensorTrainMpoOperator final : public SymmetricOperator {
public:
    /// Core k stores r_k * r_{k+1} blocks of size n_k x n_k indexed by
    /// core[k][a * r_{k+1} + b] = W_k(a, :, :, b).
    struct MpoCore {
        Eigen::Index r_left = 1;
        Eigen::Index r_right = 1;
        Eigen::Index n = 1;
        std::vector<Eigen::MatrixXd> blocks;  ///< size r_left * r_right, each n x n
    };

    explicit TensorTrainMpoOperator(std::vector<MpoCore> cores)
        : cores_(std::move(cores))
    {
        if (cores_.empty() || cores_.front().r_left != 1 ||
            cores_.back().r_right != 1) {
            throw std::invalid_argument("invalid TensorTrainMpoOperator cores");
        }
        order_ = 1;
        for (std::size_t k = 0; k < cores_.size(); ++k) {
            if (cores_[k].n <= 0 ||
                static_cast<Eigen::Index>(cores_[k].blocks.size()) !=
                    cores_[k].r_left * cores_[k].r_right) {
                throw std::invalid_argument("MPO core block count mismatch");
            }
            if (k + 1 < cores_.size() &&
                cores_[k].r_right != cores_[k + 1].r_left) {
                throw std::invalid_argument("MPO adjacent TT ranks disagree");
            }
            dims_.push_back(cores_[k].n);
            order_ *= cores_[k].n;
        }
    }

    /// @brief Exact TT-MPO from a weighted sum of d-mode Kronecker products:
    ///   A = sum_{t=0}^{R-1} w_t * (M_{t,0} x M_{t,1} x ... x M_{t,d-1}).
    /// Note: any 3D Laplace/SPDE/IGA operator is a small Kronecker sum (R = 3..15)
    /// whose exact MPO has TT rank R!
    static TensorTrainMpoOperator fromKroneckerSum(
        const std::vector<std::vector<Eigen::MatrixXd>>& terms,
        const std::vector<double>& weights = {})
    {
        if (terms.empty() || terms[0].empty()) {
            throw std::invalid_argument("fromKroneckerSum requires non-empty terms");
        }
        const Eigen::Index R = static_cast<Eigen::Index>(terms.size());
        const std::size_t d = terms[0].size();
        if (!weights.empty() &&
            static_cast<Eigen::Index>(weights.size()) != R) {
            throw std::invalid_argument("weights count differs from term count");
        }

        std::vector<MpoCore> cores(d);
        for (std::size_t k = 0; k < d; ++k) {
            const Eigen::Index nk = terms[0][k].rows();
            const Eigen::Index rl = (k == 0) ? 1 : R;
            const Eigen::Index rr = (k + 1 == d) ? 1 : R;
            cores[k].r_left = rl;
            cores[k].r_right = rr;
            cores[k].n = nk;
            cores[k].blocks.assign(static_cast<std::size_t>(rl * rr),
                                   Eigen::MatrixXd::Zero(nk, nk));
            for (Eigen::Index t = 0; t < R; ++t) {
                if (terms[static_cast<std::size_t>(t)].size() != d ||
                    terms[static_cast<std::size_t>(t)][k].rows() != nk ||
                    terms[static_cast<std::size_t>(t)][k].cols() != nk) {
                    throw std::invalid_argument("inconsistent Kronecker term shape");
                }
                const double w =
                    (k == 0 && !weights.empty())
                        ? weights[static_cast<std::size_t>(t)]
                        : 1.0;
                const Eigen::Index a = (k == 0) ? 0 : t;
                const Eigen::Index b = (k + 1 == d) ? 0 : t;
                cores[k].blocks[static_cast<std::size_t>(a * rr + b)] +=
                    w * terms[static_cast<std::size_t>(t)][k];
            }
        }
        return TensorTrainMpoOperator(std::move(cores));
    }

    [[nodiscard]] Eigen::Index order() const override { return order_; }

    /// @brief Exact MPO contraction Y = A * X via left-to-right mode sweeps
    /// (axis 0 fastest), parallelized across RHS columns and mode slices.
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        if (X.rows() != order_) {
            throw std::invalid_argument("TensorTrainMpoOperator input mismatch");
        }
        const Eigen::Index rhs = X.cols();
        const std::size_t d = cores_.size();
        Y.resize(order_, rhs);
        if (rhs == 0) return;

        // Sweep mode k = 0..d-1.
        // State tensor before mode k has shape:
        //   (prod_{m<k} n_m) x n_k x (prod_{m>k} n_m) x r_k
        // stored as r_k matrices of flat spatial length order_ (per rhs col).
#pragma omp parallel for schedule(static) if (rhs >= 2)
        for (Eigen::Index col = 0; col < rhs; ++col) {
            std::vector<Eigen::VectorXd> cur(1);
            cur[0] = X.col(col);
            Eigen::Index stride_left = 1;

            for (std::size_t k = 0; k < d; ++k) {
                const auto& core = cores_[k];
                const Eigen::Index nk = core.n;
                const Eigen::Index stride_right = order_ / (stride_left * nk);
                std::vector<Eigen::VectorXd> next(
                    static_cast<std::size_t>(core.r_right),
                    Eigen::VectorXd::Zero(order_));

                for (Eigen::Index a = 0; a < core.r_left; ++a) {
                    const Eigen::VectorXd& src = cur[static_cast<std::size_t>(a)];
                    for (Eigen::Index b = 0; b < core.r_right; ++b) {
                        const Eigen::MatrixXd& W =
                            core.blocks[static_cast<std::size_t>(
                                a * core.r_right + b)];
                        if (W.isZero(0.0)) continue;
                        Eigen::VectorXd& dst =
                            next[static_cast<std::size_t>(b)];
                        if (stride_left == 1) {
                            // Contiguous BLAS-3 GEMM: W (nk x nk) * src (nk x stride_right)
                            Eigen::Map<const Eigen::MatrixXd> S(
                                src.data(), nk, stride_right);
                            Eigen::Map<Eigen::MatrixXd> D(
                                dst.data(), nk, stride_right);
                            D.noalias() += W * S;
                        } else {
                            // Per right-slice: (stride_left x nk) * W^T
                            const Eigen::Index slab = stride_left * nk;
                            for (Eigen::Index s = 0; s < stride_right; ++s) {
                                Eigen::Map<const Eigen::MatrixXd> S(
                                    src.data() + s * slab, stride_left, nk);
                                Eigen::Map<Eigen::MatrixXd> D(
                                    dst.data() + s * slab, stride_left, nk);
                                D.noalias() += S * W.transpose();
                            }
                        }
                    }
                }
                cur = std::move(next);
                stride_left *= nk;
            }
            Y.col(col) = cur[0];
        }
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        // Contract diagonal slices W_k(a, i_k, i_k, b) across modes.
        std::vector<Eigen::VectorXd> cur(1, Eigen::VectorXd::Ones(1));
        for (const auto& core : cores_) {
            const Eigen::Index prev_n = cur[0].size();
            std::vector<Eigen::VectorXd> next(
                static_cast<std::size_t>(core.r_right),
                Eigen::VectorXd::Zero(prev_n * core.n));
            for (Eigen::Index a = 0; a < core.r_left; ++a) {
                for (Eigen::Index b = 0; b < core.r_right; ++b) {
                    const Eigen::MatrixXd& W =
                        core.blocks[static_cast<std::size_t>(
                            a * core.r_right + b)];
                    if (W.isZero(0.0)) continue;
                    const Eigen::VectorXd diag_w = W.diagonal();
                    for (Eigen::Index ik = 0; ik < core.n; ++ik) {
                        if (diag_w[ik] == 0.0) continue;
                        next[static_cast<std::size_t>(b)].segment(
                            ik * prev_n, prev_n) +=
                            diag_w[ik] * cur[static_cast<std::size_t>(a)];
                    }
                }
            }
            cur = std::move(next);
        }
        return cur[0];
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        if (j < 0 || j >= order_) {
            throw std::out_of_range("TensorTrainMpoOperator column out of range");
        }
        Eigen::Index rem = j;
        std::vector<Eigen::VectorXd> cur(1, Eigen::VectorXd::Ones(1));
        for (const auto& core : cores_) {
            const Eigen::Index jk = rem % core.n;
            rem /= core.n;
            const Eigen::Index prev_n = cur[0].size();
            std::vector<Eigen::VectorXd> next(
                static_cast<std::size_t>(core.r_right),
                Eigen::VectorXd::Zero(prev_n * core.n));
            for (Eigen::Index a = 0; a < core.r_left; ++a) {
                for (Eigen::Index b = 0; b < core.r_right; ++b) {
                    const Eigen::MatrixXd& W =
                        core.blocks[static_cast<std::size_t>(
                            a * core.r_right + b)];
                    if (W.isZero(0.0)) continue;
                    const Eigen::VectorXd col_w = W.col(jk);
                    for (Eigen::Index ik = 0; ik < core.n; ++ik) {
                        if (col_w[ik] == 0.0) continue;
                        next[static_cast<std::size_t>(b)].segment(
                            ik * prev_n, prev_n) +=
                            col_w[ik] * cur[static_cast<std::size_t>(a)];
                    }
                }
            }
            cur = std::move(next);
        }
        return cur[0];
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        double flops_per_col = 0.0;
        for (const auto& core : cores_) {
            Eigen::Index active_blocks = 0;
            for (const auto& B : core.blocks) {
                if (!B.isZero(0.0)) ++active_blocks;
            }
            flops_per_col += 2.0 * static_cast<double>(order_) *
                             static_cast<double>(core.n) *
                             static_cast<double>(active_blocks);
        }
        return flops_per_col * static_cast<double>(rhs);
    }

private:
    std::vector<MpoCore> cores_;
    std::vector<Eigen::Index> dims_;
    Eigen::Index order_ = 0;
};

// ---------------------------------------------------------------------------
// 7. Kronecker SPDE Operator (wraps KroneckerSpdeField as SymmetricOperator)
// ---------------------------------------------------------------------------

enum class SpdeOperatorKind {
    Precision,   ///< Q_alpha
    Covariance,  ///< Q_alpha^{-1}
};

/// @brief Exposes KroneckerSpdeField (FVM / GLL-SEM / IGA B-Spline) directly
/// as a gpr::linalg::linop::SymmetricOperator for Krylov/Nystrom/Hutchinson++.
class KroneckerSpdeOperator final : public SymmetricOperator {
public:
    KroneckerSpdeOperator(std::shared_ptr<const bo::KroneckerSpdeField> field,
                          SpdeOperatorKind kind = SpdeOperatorKind::Covariance)
        : field_(std::move(field)), kind_(kind)
    {
        if (!field_) {
            throw std::invalid_argument("KroneckerSpdeOperator needs a field");
        }
    }

    [[nodiscard]] Eigen::Index order() const override { return field_->size(); }

    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        const Eigen::Index n = field_->size();
        const Eigen::Index rhs = X.cols();
        if (X.rows() != n) {
            throw std::invalid_argument("KroneckerSpdeOperator input mismatch");
        }
        Y.resize(n, rhs);
        for (Eigen::Index c = 0; c < rhs; ++c) {
            Y.col(c) = kind_ == SpdeOperatorKind::Covariance
                           ? field_->solvePrior(X.col(c))
                           : field_->applyPrecision(X.col(c));
        }
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        if (kind_ == SpdeOperatorKind::Covariance) {
            return field_->marginalVariances();
        }
        // Precision diagonal via basis action (exact).
        const Eigen::Index n = field_->size();
        Eigen::VectorXd d(n);
        Eigen::VectorXd e = Eigen::VectorXd::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            e[i] = 1.0;
            d[i] = field_->applyPrecision(e)[i];
            e[i] = 0.0;
        }
        return d;
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        Eigen::VectorXd e = Eigen::VectorXd::Zero(field_->size());
        e[j] = 1.0;
        return kind_ == SpdeOperatorKind::Covariance
                   ? field_->solvePrior(e)
                   : field_->applyPrecision(e);
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        double sum_n = 0.0;
        for (Eigen::Index nk : field_->axisDims()) {
            sum_n += static_cast<double>(nk);
        }
        return 4.0 * static_cast<double>(field_->size()) * sum_n *
               static_cast<double>(rhs);
    }

private:
    std::shared_ptr<const bo::KroneckerSpdeField> field_;
    SpdeOperatorKind kind_;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_STRUCTURED_OPERATORS_H_
