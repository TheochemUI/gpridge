// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file StructuredOperators.h
 * @brief High-performance structured SymmetricOperator and LinearPreconditioner
 * implementations for gpr::linalg::linop (SIMD/OpenMP + BLAS-3 + Split-Complex
 * Radix-2 FFT + CSR SpMM + TT-MPO + Vecchia Cholesky + Kronecker Spectral).
 *
 * Operators (implementing SymmetricOperator):
 *   - ToeplitzFftOperator: O(rhs * n log n) split-complex SIMD radix-2 FFT
 *   - KroneckerOperator: OpenMP/BLAS-3 Kronecker product A_0 x ... x A_{d-1}
 *   - StructuredInterpolationOperator: lock-free OpenMP CSR W * K_grid * W^T
 *   - SparseMatrixOperator: OpenMP row-parallel CSR symmetric SpMM
 *   - LowRankFeatureOperator: BLAS-3 Phi * Phi^T feature operator
 *   - TensorTrainMpoOperator: pre-indexed OpenMP/BLAS-3 symmetric TT-MPO
 *   - KroneckerSpdeOperator: OpenMP 1D/2D/3D Matern SPDE Q_alpha & Q_alpha^{-1}
 *   - VecchiaPrecisionOperator: matrix-free sparse factor precision Q = U * U^T
 *
 * Preconditioners (implementing LinearPreconditioner):
 *   - CirculantPreconditioner: T. Chan optimal circulant preconditioner in O(n
 * log n)
 *   - KroneckerSpectralPreconditioner: exact fused-OpenMP (A0 x A1 [x A2] +
 * sI)^{-1}
 *   - VecchiaPrecisionOperator (dual SymmetricOperator + LinearPreconditioner)
 */

#ifndef GPR_LINALG_LINOP_STRUCTURED_OPERATORS_H_
#define GPR_LINALG_LINOP_STRUCTURED_OPERATORS_H_

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "Operator.h"
#include "Preconditioner.h"
#include "gpr/bo/SpectralApproximations.h"

namespace gpr::linalg::linop {

namespace detail {

/// @brief Split-complex (SoA) iterative radix-2 Cooley-Tukey FFT plan.
///
/// Storing real and imaginary lanes in separate contiguous arrays exposes
/// unit-stride AVX2 / AVX-512 SIMD butterflies via `#pragma omp simd` with
/// zero heap allocation when callers pass reusable per-thread scratch buffers.
class Radix2FftPlan {
public:
    explicit Radix2FftPlan(std::size_t size) : n_(size)
    {
        if (n_ == 0 || (n_ & (n_ - 1)) != 0) {
            throw std::invalid_argument(
                "Radix2FftPlan requires power-of-two size");
        }
        unsigned bits = 0;
        for (std::size_t t = n_; t > 1; t >>= 1)
            ++bits;
        bitrev_.resize(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            std::size_t r = 0;
            for (unsigned b = 0; b < bits; ++b) {
                r = (r << 1) | ((i >> b) & 1u);
            }
            bitrev_[i] = r;
        }
        const double two_pi = 2.0 * std::numbers::pi;
        for (std::size_t len = 2; len <= n_; len <<= 1) {
            const std::size_t half = len >> 1;
            std::vector<double> c_vec(half), s_fwd(half), s_inv(half);
            const double ang = two_pi / static_cast<double>(len);
            for (std::size_t k = 0; k < half; ++k) {
                c_vec[k] = std::cos(ang * static_cast<double>(k));
                const double s = std::sin(ang * static_cast<double>(k));
                s_fwd[k] = -s;
                s_inv[k] = s;
            }
            tw_cos_.push_back(std::move(c_vec));
            tw_sin_fwd_.push_back(std::move(s_fwd));
            tw_sin_inv_.push_back(std::move(s_inv));
        }
    }

    [[nodiscard]] std::size_t size() const noexcept
    {
        return n_;
    }

    void execute(double* __restrict re, double* __restrict im,
                 bool inverse) const noexcept
    {
        for (std::size_t i = 0; i < n_; ++i) {
            const std::size_t j = bitrev_[i];
            if (i < j) {
                std::swap(re[i], re[j]);
                std::swap(im[i], im[j]);
            }
        }
        const auto& sin_stages = inverse ? tw_sin_inv_ : tw_sin_fwd_;
        std::size_t stage = 0;
        for (std::size_t len = 2; len <= n_; len <<= 1, ++stage) {
            const std::size_t half = len >> 1;
            const double* __restrict wr = tw_cos_[stage].data();
            const double* __restrict wi = sin_stages[stage].data();
            if (half == 1) {
                // Stage 0 (twiddle = 1 + 0i): unrolled trivial add/sub.
                for (std::size_t base = 0; base < n_; base += 2) {
                    const double ur = re[base], ui = im[base];
                    const double vr = re[base + 1], vi = im[base + 1];
                    re[base] = ur + vr;
                    im[base] = ui + vi;
                    re[base + 1] = ur - vr;
                    im[base + 1] = ui - vi;
                }
            } else {
                for (std::size_t base = 0; base < n_; base += len) {
                    double* __restrict r0 = re + base;
                    double* __restrict i0 = im + base;
                    double* __restrict r1 = r0 + half;
                    double* __restrict i1 = i0 + half;
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (std::size_t k = 0; k < half; ++k) {
                        const double ur = r0[k];
                        const double ui = i0[k];
                        const double xr = r1[k];
                        const double xi = i1[k];
                        const double cr = wr[k];
                        const double ci = wi[k];
                        const double vr = xr * cr - xi * ci;
                        const double vi = xr * ci + xi * cr;
                        r0[k] = ur + vr;
                        i0[k] = ui + vi;
                        r1[k] = ur - vr;
                        i1[k] = ui - vi;
                    }
                }
            }
        }
        if (inverse) {
            const double inv_n = 1.0 / static_cast<double>(n_);
#ifdef _OPENMP
#pragma omp simd
#endif
            for (std::size_t i = 0; i < n_; ++i) {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

private:
    std::size_t n_ = 0;
    std::vector<std::size_t> bitrev_;
    std::vector<std::vector<double>> tw_cos_;
    std::vector<std::vector<double>> tw_sin_fwd_;
    std::vector<std::vector<double>> tw_sin_inv_;
};

}  // namespace detail

// ---------------------------------------------------------------------------
// 1. O(n log n) Split-Complex SIMD Radix-2 FFT Symmetric Toeplitz Operator
// ---------------------------------------------------------------------------

/// @brief Symmetric Toeplitz operator `T_{i,j} = first_row(|i - j|)` applied in
/// O(rhs * n log n) via circulant embedding + split-complex SIMD radix-2 FFT,
/// OpenMP-parallel across right-hand-side pairs with per-thread scratch reuse.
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
        std::vector<double> re(fft_size_, 0.0), im(fft_size_, 0.0);
        re[0] = first_row_[0];
        for (Eigen::Index k = 1; k < n; ++k) {
            re[static_cast<std::size_t>(k)] = first_row_[k];
            re[fft_size_ - static_cast<std::size_t>(k)] = first_row_[k];
        }
        plan_.execute(re.data(), im.data(), /*inverse=*/false);
        spectrum_ = std::move(re);
    }

    [[nodiscard]] Eigen::Index order() const override
    {
        return first_row_.size();
    }

    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        const Eigen::Index n = first_row_.size();
        const Eigen::Index rhs = X.cols();
        if (X.rows() != n) {
            throw std::invalid_argument(
                "ToeplitzFftOperator input size mismatch");
        }
        Y.resize(n, rhs);
        if (rhs == 0) return;

        // Small-n fast path: direct memory-local dot product beats FFT
        // overhead.
        if (n <= 48) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rhs >= 4)
#endif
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

        // Pack pairs of real columns into split-complex FFTs (halving FFT
        // count) with one reusable buffer per OpenMP thread (zero inner
        // allocations).
        const Eigen::Index pairs = (rhs + 1) / 2;
        const double* __restrict spec = spectrum_.data();
#ifdef _OPENMP
#pragma omp parallel if (pairs >= 2)
#endif
        {
            std::vector<double> re(fft_size_);
            std::vector<double> im(fft_size_);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index p = 0; p < pairs; ++p) {
                const Eigen::Index c0 = 2 * p;
                const Eigen::Index c1 = c0 + 1;
                const bool has_c1 = c1 < rhs;
                const double* __restrict x0 = X.col(c0).data();
                const double* __restrict x1 =
                    has_c1 ? X.col(c1).data() : nullptr;
                for (Eigen::Index i = 0; i < n; ++i) {
                    re[static_cast<std::size_t>(i)] = x0[i];
                    im[static_cast<std::size_t>(i)] = has_c1 ? x1[i] : 0.0;
                }
                std::fill(re.begin() + n, re.end(), 0.0);
                std::fill(im.begin() + n, im.end(), 0.0);

                plan_.execute(re.data(), im.data(), /*inverse=*/false);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (std::size_t i = 0; i < fft_size_; ++i) {
                    re[i] *= spec[i];
                    im[i] *= spec[i];
                }
                plan_.execute(re.data(), im.data(), /*inverse=*/true);

                double* __restrict y0 = Y.col(c0).data();
                double* __restrict y1 = has_c1 ? Y.col(c1).data() : nullptr;
                for (Eigen::Index i = 0; i < n; ++i) {
                    y0[i] = re[static_cast<std::size_t>(i)];
                    if (has_c1) y1[i] = im[static_cast<std::size_t>(i)];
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
        while (p < need)
            p <<= 1;
        return p;
    }

    Eigen::VectorXd first_row_;
    std::size_t fft_size_ = 0;
    detail::Radix2FftPlan plan_;
    std::vector<double> spectrum_;
};

// ---------------------------------------------------------------------------
// 1b. T. Chan Optimal Circulant Preconditioner for Symmetric Toeplitz + s I
// ---------------------------------------------------------------------------

enum class CirculantKind {
    Strang,  ///< Exact interior entries `|i - j| < n/2` (optimal for decaying
             ///< kernels)
    Chan,    ///< T. Chan Frobenius-optimal circulant
};

/// @brief Circulant preconditioner C + s I (Strang or T. Chan) for a symmetric
/// Toeplitz operator T + s I.
///
/// Diagonalized exactly by a single length-n FFT (`O(n log n)` solve, zero
/// dense factor, exact `logDeterminant()` in `O(n)`). Defaults to Strang's
/// circulant, which matches T identically for all `|i - j| < n/2` and gives
/// superlinear CG clustering on decaying Matern / SE kernels.
class CirculantPreconditioner final : public LinearPreconditioner {
public:
    CirculantPreconditioner(const Eigen::VectorXd& toeplitz_first_row,
                            double shift,
                            CirculantKind kind = CirculantKind::Strang)
        : n_(toeplitz_first_row.size()), shift_(shift)
    {
        if (n_ <= 0 || !(shift_ > 0.0) || !toeplitz_first_row.allFinite()) {
            throw std::invalid_argument(
                "CirculantPreconditioner requires finite Toeplitz row and "
                "positive shift");
        }
        Eigen::VectorXd c = Eigen::VectorXd::Zero(n_);
        c[0] = toeplitz_first_row[0];
        if (kind == CirculantKind::Strang) {
            const Eigen::Index half = (n_ - 1) / 2;
            for (Eigen::Index k = 1; k <= half; ++k) {
                c[k] = toeplitz_first_row[k];
                c[n_ - k] = toeplitz_first_row[k];
            }
            if (n_ % 2 == 0) {
                c[n_ / 2] = toeplitz_first_row[n_ / 2];
            }
        } else {
            const double inv_n = 1.0 / static_cast<double>(n_);
            for (Eigen::Index k = 1; k < n_; ++k) {
                c[k] = (static_cast<double>(n_ - k) * toeplitz_first_row[k] +
                        static_cast<double>(k) * toeplitz_first_row[n_ - k]) *
                       inv_n;
            }
        }

        const std::size_t nu = static_cast<std::size_t>(n_);
        is_pow2_ = (nu & (nu - 1)) == 0;
        if (is_pow2_) {
            plan_ = std::make_unique<detail::Radix2FftPlan>(nu);
            std::vector<double> re(nu), im(nu, 0.0);
            for (Eigen::Index i = 0; i < n_; ++i) {
                re[static_cast<std::size_t>(i)] = c[i];
            }
            plan_->execute(re.data(), im.data(), /*inverse=*/false);
            eigs_.resize(nu);
            inv_eigs_.resize(nu);
            logdet_ = 0.0;
            for (std::size_t i = 0; i < nu; ++i) {
                // Clamp below shift_ so C + shift I is strictly SPD even for
                // non-positive-definite circulant approximations.
                const double ev = std::max(0.0, re[i]) + shift_;
                eigs_[i] = ev;
                inv_eigs_[i] = 1.0 / ev;
                logdet_ += std::log(ev);
            }
            valid_ = true;
        } else {
            // Exact dense symmetric circulant eigendecomposition for arbitrary
            // n.
            Eigen::MatrixXd C(n_, n_);
            for (Eigen::Index i = 0; i < n_; ++i) {
                for (Eigen::Index j = 0; j < n_; ++j) {
                    const Eigen::Index d = (i - j + n_) % n_;
                    C(i, j) = c[d];
                }
            }
            C.diagonal().array() += shift_;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(C);
            if (es.info() != Eigen::Success) {
                valid_ = false;
                return;
            }
            dense_Q_ = es.eigenvectors();
            dense_inv_eigs_ = es.eigenvalues().cwiseMax(shift_).cwiseInverse();
            logdet_ = es.eigenvalues().cwiseMax(shift_).array().log().sum();
            valid_ = true;
        }
    }

    [[nodiscard]] Eigen::Index order() const noexcept override
    {
        return n_;
    }
    [[nodiscard]] bool valid() const noexcept override
    {
        return valid_;
    }

    [[nodiscard]] Eigen::MatrixXd solve(const Eigen::MatrixXd& X) const override
    {
        if (X.rows() != n_) {
            throw std::invalid_argument(
                "CirculantPreconditioner input size mismatch");
        }
        const Eigen::Index rhs = X.cols();
        if (rhs == 0) return Eigen::MatrixXd(n_, 0);
        if (!is_pow2_) {
            return dense_Q_ *
                   (dense_inv_eigs_.asDiagonal() * (dense_Q_.transpose() * X));
        }

        Eigen::MatrixXd Y(n_, rhs);
        const Eigen::Index pairs = (rhs + 1) / 2;
        const std::size_t nu = static_cast<std::size_t>(n_);
        const double* __restrict inv_ev = inv_eigs_.data();
#ifdef _OPENMP
#pragma omp parallel if (pairs >= 2)
#endif
        {
            std::vector<double> re(nu), im(nu);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (Eigen::Index p = 0; p < pairs; ++p) {
                const Eigen::Index c0 = 2 * p;
                const Eigen::Index c1 = c0 + 1;
                const bool has_c1 = c1 < rhs;
                const double* __restrict x0 = X.col(c0).data();
                const double* __restrict x1 =
                    has_c1 ? X.col(c1).data() : nullptr;
                for (Eigen::Index i = 0; i < n_; ++i) {
                    re[static_cast<std::size_t>(i)] = x0[i];
                    im[static_cast<std::size_t>(i)] = has_c1 ? x1[i] : 0.0;
                }
                plan_->execute(re.data(), im.data(), /*inverse=*/false);
#ifdef _OPENMP
#pragma omp simd
#endif
                for (std::size_t i = 0; i < nu; ++i) {
                    re[i] *= inv_ev[i];
                    im[i] *= inv_ev[i];
                }
                plan_->execute(re.data(), im.data(), /*inverse=*/true);
                double* __restrict y0 = Y.col(c0).data();
                double* __restrict y1 = has_c1 ? Y.col(c1).data() : nullptr;
                for (Eigen::Index i = 0; i < n_; ++i) {
                    y0[i] = re[static_cast<std::size_t>(i)];
                    if (has_c1) y1[i] = im[static_cast<std::size_t>(i)];
                }
            }
        }
        return Y;
    }

    [[nodiscard]] double logDeterminant() const override
    {
        return logdet_;
    }

    [[nodiscard]] double solveFlops(Eigen::Index rhs) const override
    {
        const double nd = static_cast<double>(n_);
        if (is_pow2_) {
            return static_cast<double>(rhs) * 5.0 * nd *
                   std::log2(std::max(2.0, nd));
        }
        return static_cast<double>(rhs) * 4.0 * nd * nd;
    }

private:
    Eigen::Index n_ = 0;
    double shift_ = 0.0;
    bool is_pow2_ = false;
    bool valid_ = false;
    double logdet_ = 0.0;
    std::unique_ptr<detail::Radix2FftPlan> plan_;
    std::vector<double> eigs_;
    std::vector<double> inv_eigs_;
    Eigen::MatrixXd dense_Q_;
    Eigen::VectorXd dense_inv_eigs_;
};

// ---------------------------------------------------------------------------
// 2. OpenMP + BLAS-3 Kronecker Product Operator A_0 x A_1 [x A_2]
// ---------------------------------------------------------------------------

/// @brief Multi-dimensional Kronecker product operator A = A_0 x ... x A_{d-1}
/// (axis 0 fastest: index i0 + n0 * (i1 + n1 * i2)).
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
        for (const auto& f: factors_) {
            if (!f || f->order() <= 0) {
                throw std::invalid_argument(
                    "invalid Kronecker factor operator");
            }
            const Eigen::Index dim = f->order();
            if (order_ > Eigen::NumTraits<Eigen::Index>::highest() / dim) {
                throw std::invalid_argument(
                    "KroneckerOperator order overflows");
            }
            dims_.push_back(dim);
            order_ *= dim;
        }
    }

    [[nodiscard]] Eigen::Index order() const override
    {
        return order_;
    }

    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        if (X.rows() != order_) {
            throw std::invalid_argument(
                "KroneckerOperator input size mismatch");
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
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rhs >= 2)
#endif
            for (Eigen::Index c = 0; c < rhs; ++c) {
                Eigen::MatrixXd V =
                    Eigen::Map<const Eigen::MatrixXd>(X.col(c).data(), n0, n1);
                Eigen::MatrixXd T0;
                factors_[0]->apply(V, T0);
                Eigen::MatrixXd T0t = T0.transpose();
                Eigen::MatrixXd T1;
                factors_[1]->apply(T0t, T1);
                Eigen::Map<Eigen::MatrixXd>(Y.col(c).data(), n0, n1) =
                    T1.transpose();
            }
            return;
        }

        // 3D: fused Mode 0 + Mode 1 per slice k (hot in per-core L1/L2 cache!).
        const Eigen::Index n0 = dims_[0], n1 = dims_[1], n2 = dims_[2];
        const Eigen::Index n01 = n0 * n1;
        for (Eigen::Index c = 0; c < rhs; ++c) {
            Eigen::MatrixXd T1(n01, n2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n2 >= 4)
#endif
            for (Eigen::Index k = 0; k < n2; ++k) {
                Eigen::MatrixXd sl = Eigen::Map<const Eigen::MatrixXd>(
                    X.col(c).data() + k * n01, n0, n1);
                Eigen::MatrixXd out0;
                factors_[0]->apply(sl, out0);
                Eigen::MatrixXd out0_t = out0.transpose();
                Eigen::MatrixXd out1_t;
                factors_[1]->apply(out0_t, out1_t);
                Eigen::Map<Eigen::MatrixXd>(T1.col(k).data(), n0, n1) =
                    out1_t.transpose();
            }

            // Mode 2: row chunks across n01.
            const Eigen::Index chunk = std::max<Eigen::Index>(1, n01 / 24);
            const Eigen::Index nchunks = (n01 + chunk - 1) / chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nchunks >= 2 && n01 >= 256)
#endif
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
// 2b. Exact Kronecker Spectral Preconditioner (A0 x A1 [x A2] + s I)^{-1}
// ---------------------------------------------------------------------------

/// @brief Exact 1D-eigendecomposed inverse of a 1D/2D/3D Kronecker product
/// plus uniform shift: P = (A_0 x ... x A_{d-1}) + shift * I.
///
/// Setup takes O(sum n_k^3) (instant for n_k <= 256), solve runs in
/// O(rhs * N * sum n_k) with fused Mode 0+1 OpenMP L1-cache sweeps, and
/// logDeterminant() is exact in O(N). Gives 1-iteration exact solves for
/// Kronecker GPs and strong spectral preconditioning for heteroscedastic
/// / spatially weighted / KISS-GP systems!
class KroneckerSpectralPreconditioner final : public LinearPreconditioner {
public:
    KroneckerSpectralPreconditioner(const std::vector<Eigen::MatrixXd>& factors,
                                    double shift)
        : dim_(static_cast<int>(factors.size())), shift_(shift)
    {
        if (dim_ < 1 || dim_ > 3 || !(shift_ > 0.0)) {
            throw std::invalid_argument(
                "KroneckerSpectralPreconditioner needs 1..3 factors and "
                "positive shift");
        }
        order_ = 1;
        Q_.resize(static_cast<std::size_t>(dim_));
        lam_.resize(static_cast<std::size_t>(dim_));
        dims_.resize(static_cast<std::size_t>(dim_));
        for (int k = 0; k < dim_; ++k) {
            const auto& F = factors[static_cast<std::size_t>(k)];
            if (F.rows() <= 0 || F.rows() != F.cols()) {
                throw std::invalid_argument("invalid Kronecker factor matrix");
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(F);
            if (es.info() != Eigen::Success) {
                valid_ = false;
                return;
            }
            Q_[static_cast<std::size_t>(k)] = es.eigenvectors();
            lam_[static_cast<std::size_t>(k)] = es.eigenvalues().cwiseMax(0.0);
            dims_[static_cast<std::size_t>(k)] = F.rows();
            order_ *= F.rows();
        }
        inv_eig_.resize(order_);
        logdet_ = 0.0;
        if (dim_ == 1) {
            for (Eigen::Index i = 0; i < dims_[0]; ++i) {
                const double ev = lam_[0][i] + shift_;
                inv_eig_[i] = 1.0 / ev;
                logdet_ += std::log(ev);
            }
        } else if (dim_ == 2) {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1];
            for (Eigen::Index j = 0; j < n1; ++j) {
                for (Eigen::Index i = 0; i < n0; ++i) {
                    const double ev = lam_[0][i] * lam_[1][j] + shift_;
                    inv_eig_[i + n0 * j] = 1.0 / ev;
                    logdet_ += std::log(ev);
                }
            }
        } else {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1], n2 = dims_[2];
            double ld = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : ld) schedule(static) if (order_ >= 4096)
#endif
            for (Eigen::Index k = 0; k < n2; ++k) {
                const double l2 = lam_[2][k];
                for (Eigen::Index j = 0; j < n1; ++j) {
                    const double l12 = lam_[1][j] * l2;
                    const Eigen::Index base = n0 * (j + n1 * k);
                    for (Eigen::Index i = 0; i < n0; ++i) {
                        const double ev = lam_[0][i] * l12 + shift_;
                        inv_eig_[base + i] = 1.0 / ev;
                        ld += std::log(ev);
                    }
                }
            }
            logdet_ = ld;
        }
        valid_ = true;
    }

    [[nodiscard]] Eigen::Index order() const noexcept override
    {
        return order_;
    }
    [[nodiscard]] bool valid() const noexcept override
    {
        return valid_;
    }

    [[nodiscard]] Eigen::MatrixXd solve(const Eigen::MatrixXd& X) const override
    {
        if (X.rows() != order_) {
            throw std::invalid_argument(
                "KroneckerSpectralPreconditioner input mismatch");
        }
        const Eigen::Index rhs = X.cols();
        Eigen::MatrixXd Y(order_, rhs);
        if (rhs == 0) return Y;
        if (dim_ == 1) {
            Y.noalias() =
                Q_[0] * (inv_eig_.asDiagonal() * (Q_[0].transpose() * X));
            return Y;
        }
        if (dim_ == 2) {
            const Eigen::Index n0 = dims_[0], n1 = dims_[1];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rhs >= 2)
#endif
            for (Eigen::Index c = 0; c < rhs; ++c) {
                Eigen::Map<const Eigen::MatrixXd> V(X.col(c).data(), n0, n1);
                Eigen::MatrixXd W = Q_[0].transpose() * V * Q_[1];
                Eigen::Map<Eigen::VectorXd>(W.data(), order_).array() *=
                    inv_eig_.array();
                Eigen::Map<Eigen::MatrixXd>(Y.col(c).data(), n0, n1) =
                    Q_[0] * W * Q_[1].transpose();
            }
            return Y;
        }
        const Eigen::Index n0 = dims_[0], n1 = dims_[1], n2 = dims_[2];
        const Eigen::Index n01 = n0 * n1;
        for (Eigen::Index c = 0; c < rhs; ++c) {
            Eigen::MatrixXd T1(n01, n2);
#ifdef _OPENMP
#pragma omp parallel if (n2 >= 4)
#endif
            {
                Eigen::MatrixXd tmp(n0, n1);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Eigen::Index k = 0; k < n2; ++k) {
                    Eigen::Map<const Eigen::MatrixXd> sl(
                        X.col(c).data() + k * n01, n0, n1);
                    Eigen::Map<Eigen::MatrixXd> dst(T1.col(k).data(), n0, n1);
                    tmp.noalias() = Q_[0].transpose() * sl;
                    dst.noalias() = tmp * Q_[1];
                }
            }
            Eigen::MatrixXd T2(n01, n2);
            const Eigen::Index chunk = std::max<Eigen::Index>(1, n01 / 32);
            const Eigen::Index nchunks = (n01 + chunk - 1) / chunk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nchunks >= 2 && order_ >= 4096)
#endif
            for (Eigen::Index ch = 0; ch < nchunks; ++ch) {
                const Eigen::Index r0 = ch * chunk;
                const Eigen::Index rc = std::min(chunk, n01 - r0);
                T2.middleRows(r0, rc).noalias() = T1.middleRows(r0, rc) * Q_[2];
            }
            Eigen::Map<Eigen::VectorXd>(T2.data(), order_).array() *=
                inv_eig_.array();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nchunks >= 2 && order_ >= 4096)
#endif
            for (Eigen::Index ch = 0; ch < nchunks; ++ch) {
                const Eigen::Index r0 = ch * chunk;
                const Eigen::Index rc = std::min(chunk, n01 - r0);
                T1.middleRows(r0, rc).noalias() =
                    T2.middleRows(r0, rc) * Q_[2].transpose();
            }
#ifdef _OPENMP
#pragma omp parallel if (n2 >= 4)
#endif
            {
                Eigen::MatrixXd tmp(n0, n1);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (Eigen::Index k = 0; k < n2; ++k) {
                    Eigen::Map<const Eigen::MatrixXd> sl(T1.col(k).data(), n0,
                                                         n1);
                    Eigen::Map<Eigen::MatrixXd> dst(Y.col(c).data() + k * n01,
                                                    n0, n1);
                    tmp.noalias() = Q_[0] * sl;
                    dst.noalias() = tmp * Q_[1].transpose();
                }
            }
        }
        return Y;
    }

    [[nodiscard]] double logDeterminant() const override
    {
        return logdet_;
    }

    [[nodiscard]] double solveFlops(Eigen::Index rhs) const override
    {
        double sum_n = 0.0;
        for (Eigen::Index nk: dims_)
            sum_n += static_cast<double>(nk);
        return 4.0 * static_cast<double>(order_) * sum_n *
               static_cast<double>(rhs);
    }

private:
    int dim_ = 0;
    double shift_ = 0.0;
    Eigen::Index order_ = 0;
    bool valid_ = false;
    double logdet_ = 0.0;
    std::vector<Eigen::Index> dims_;
    std::vector<Eigen::MatrixXd> Q_;
    std::vector<Eigen::VectorXd> lam_;
    Eigen::VectorXd inv_eig_;
};

// ---------------------------------------------------------------------------
// 3. OpenMP Row-Parallel CSR Symmetric Sparse Matrix Operator
// ---------------------------------------------------------------------------

/// @brief Symmetric sparse matrix SymmetricOperator with lock-free OpenMP CSR
/// SpMM.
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

    [[nodiscard]] Eigen::Index order() const override
    {
        return mat_.rows();
    }

    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        const Eigen::Index n = mat_.rows();
        const Eigen::Index rhs = X.cols();
        if (X.rows() != n) {
            throw std::invalid_argument(
                "SparseMatrixOperator input size mismatch");
        }
        Eigen::MatrixXd x_copy;
        const Eigen::MatrixXd* input = &X;
        if (X.data() != nullptr && X.data() == Y.data()) {
            x_copy = X;
            input = &x_copy;
        }
        const Eigen::MatrixXd& xin = *input;
        Y.resize(n, rhs);
        const int* outer = mat_.outerIndexPtr();
        const int* inner = mat_.innerIndexPtr();
        const double* vals = mat_.valuePtr();

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 256)
#endif
        for (Eigen::Index i = 0; i < n; ++i) {
            const int start = outer[i];
            const int end = outer[i + 1];
            for (Eigen::Index c = 0; c < rhs; ++c) {
                double s = 0.0;
                for (int p = start; p < end; ++p) {
                    s += vals[p] * xin(inner[p], c);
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
        Eigen::VectorXd col = Eigen::VectorXd::Zero(mat_.rows());
        for (RowSparse::InnerIterator it(mat_, j); it; ++it) {
            col[it.col()] += it.value();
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
// 3b. Vecchia Sparse Upper-Triangular Precision Operator Q = U * U^T
// ---------------------------------------------------------------------------

/// @brief Matrix-free Vecchia sparse precision operator Q = U * U^T where U is
/// a sparse upper-triangular Cholesky factor (e.g. from ScaledVecchiaGP).
///
/// Implements BOTH SymmetricOperator (Q * X via lock-free OpenMP CSR SpMM on
/// U^T then U) AND LinearPreconditioner (Q^{-1} * X via exact sparse triangular
/// back/forward solves and exact `O(n)` `logDeterminant = 2 sum log |U_ii|`).
class VecchiaPrecisionOperator final : public SymmetricOperator,
                                       public LinearPreconditioner {
public:
    using ColSparse = Eigen::SparseMatrix<double, Eigen::ColMajor>;
    using RowSparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;

    explicit VecchiaPrecisionOperator(const ColSparse& U_upper)
        : U_col_(U_upper), U_row_(U_upper), Ut_row_(U_upper.transpose())
    {
        const Eigen::Index n = U_col_.rows();
        if (n <= 0 || U_col_.cols() != n) {
            throw std::invalid_argument(
                "VecchiaPrecisionOperator requires non-empty square factor U");
        }
        U_col_.makeCompressed();
        U_row_.makeCompressed();
        Ut_row_.makeCompressed();
        logdet_ = 0.0;
        valid_ = true;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double d = U_col_.coeff(i, i);
            if (!(std::abs(d) > 0.0) || !std::isfinite(d)) {
                valid_ = false;
                break;
            }
            logdet_ += 2.0 * std::log(std::abs(d));
        }
    }

    [[nodiscard]] Eigen::Index order() const noexcept override
    {
        return U_col_.rows();
    }
    [[nodiscard]] bool valid() const noexcept override
    {
        return valid_;
    }

    /// Apply Q * X = U * (U^T * X) via two OpenMP row-parallel CSR SpMMs.
    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        if (X.rows() != U_col_.rows()) {
            throw std::invalid_argument(
                "VecchiaPrecisionOperator input size mismatch");
        }
        Eigen::MatrixXd UtX;
        spmm(Ut_row_, X, UtX);
        spmm(U_row_, UtX, Y);
    }

    /// Exact solve Q^{-1} * X = U^{-T} * (U^{-1} * X) via sparse triangular
    /// solves.
    [[nodiscard]] Eigen::MatrixXd solve(const Eigen::MatrixXd& X) const override
    {
        if (!valid_) {
            throw std::domain_error(
                "VecchiaPrecisionOperator factor is singular or non-finite");
        }
        if (X.rows() != U_col_.rows()) {
            throw std::invalid_argument(
                "VecchiaPrecisionOperator solve size mismatch");
        }
        const Eigen::Index rhs = X.cols();
        Eigen::MatrixXd Y(U_col_.rows(), rhs);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rhs >= 2)
#endif
        for (Eigen::Index c = 0; c < rhs; ++c) {
            Eigen::VectorXd w =
                U_col_.triangularView<Eigen::Upper>().solve(X.col(c));
            Y.col(c) =
                U_col_.transpose().triangularView<Eigen::Lower>().solve(w);
        }
        return Y;
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        const Eigen::Index n = U_row_.rows();
        Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            double s = 0.0;
            for (RowSparse::InnerIterator it(U_row_, i); it; ++it) {
                s += it.value() * it.value();
            }
            d[i] = s;
        }
        return d;
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        if (j < 0 || j >= U_col_.rows()) {
            throw std::out_of_range(
                "VecchiaPrecisionOperator column out of range");
        }
        Eigen::MatrixXd ej = Eigen::MatrixXd::Zero(U_col_.rows(), 1);
        ej(j, 0) = 1.0;
        Eigen::MatrixXd out;
        apply(ej, out);
        return out.col(0);
    }

    [[nodiscard]] double logDeterminant() const override
    {
        if (!valid_) {
            throw std::domain_error(
                "VecchiaPrecisionOperator factor is singular or non-finite");
        }
        return logdet_;
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        return 4.0 * static_cast<double>(U_col_.nonZeros()) *
               static_cast<double>(rhs);
    }

    [[nodiscard]] double solveFlops(Eigen::Index rhs) const override
    {
        return 4.0 * static_cast<double>(U_col_.nonZeros()) *
               static_cast<double>(rhs);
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
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows >= 256)
#endif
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

    ColSparse U_col_;
    RowSparse U_row_;
    RowSparse Ut_row_;
    double logdet_ = 0.0;
    bool valid_ = false;
};

// ---------------------------------------------------------------------------
// 4. Structured Kernel Interpolation Operator W * K_grid * W^T (KISS-GP / SKI)
// ---------------------------------------------------------------------------

/// @brief KISS-GP / SKI operator A = scale * W * K_grid * W^T.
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

    [[nodiscard]] Eigen::Index order() const override
    {
        return W_row_.rows();
    }

    using SymmetricOperator::apply;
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
        const Eigen::Index n = W_row_.rows();
        const Eigen::Index m = W_row_.cols();
        Eigen::VectorXd diag(n);
        const int* outer = W_row_.outerIndexPtr();
        const int* inner = W_row_.innerIndexPtr();
        const double* vals = W_row_.valuePtr();

        const Eigen::Index blk = 64;
        for (Eigen::Index r0 = 0; r0 < n; r0 += blk) {
            const Eigen::Index rc = std::min(blk, n - r0);
            Eigen::MatrixXd Wr = Eigen::MatrixXd::Zero(m, rc);
            for (Eigen::Index c = 0; c < rc; ++c) {
                for (int p = outer[r0 + c]; p < outer[r0 + c + 1]; ++p) {
                    Wr(inner[p], c) += vals[p];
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
            wj(it.col(), 0) += it.value();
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
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows >= 256)
#endif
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

/// @brief Symmetric low-rank feature operator A = Phi * Phi^T (two BLAS-3
/// GEMMs).
class LowRankFeatureOperator final : public SymmetricOperator {
public:
    explicit LowRankFeatureOperator(Eigen::MatrixXd features)
        : phi_(std::move(features))
    {
        if (phi_.rows() <= 0 || phi_.cols() <= 0) {
            throw std::invalid_argument(
                "LowRankFeatureOperator requires non-empty features");
        }
    }

    [[nodiscard]] Eigen::Index order() const override
    {
        return phi_.rows();
    }

    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        if (X.rows() != phi_.rows()) {
            throw std::invalid_argument(
                "LowRankFeatureOperator input size mismatch");
        }
        const Eigen::MatrixXd tmp = phi_.transpose() * X;
        Y.resize(phi_.rows(), X.cols());
        Y.noalias() = phi_ * tmp;
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        return phi_.rowwise().squaredNorm();
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        if (j < 0 || j >= phi_.rows()) {
            throw std::out_of_range(
                "LowRankFeatureOperator column out of range");
        }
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
// 6. Tensor-Train Matrix Product Operator (Pre-Indexed OpenMP/BLAS-3 TT-MPO)
// ---------------------------------------------------------------------------

/// @brief Symmetric Tensor-Train Matrix Product Operator (MPO) of d cores.
///
/// Pre-indexes non-zero (a, b) operator blocks at construction and dispatches
/// OpenMP parallelism across BOTH RHS columns (large rhs) and spatial slabs /
/// column blocks (small rhs, including rhs == 1!), saturating multi-core CPUs
/// on 3D IGA/FVM/PDE Kronecker-sum operators.
class TensorTrainMpoOperator final : public SymmetricOperator {
public:
    struct MpoCore {
        Eigen::Index r_left = 1;
        Eigen::Index r_right = 1;
        Eigen::Index n = 1;
        std::vector<Eigen::MatrixXd>
            blocks;  ///< size r_left * r_right, each n x n
    };

    explicit TensorTrainMpoOperator(std::vector<MpoCore> cores)
        : cores_(std::move(cores))
    {
        if (cores_.empty() || cores_.front().r_left != 1 ||
            cores_.back().r_right != 1) {
            throw std::invalid_argument("invalid TensorTrainMpoOperator cores");
        }
        order_ = 1;
        nz_blocks_.resize(cores_.size());
        for (std::size_t k = 0; k < cores_.size(); ++k) {
            const Eigen::Index nk_core = cores_[k].n;
            const Eigen::Index rl = cores_[k].r_left;
            const Eigen::Index rr = cores_[k].r_right;
            if (nk_core <= 0 || rl <= 0 || rr <= 0 ||
                rl > Eigen::NumTraits<Eigen::Index>::highest() / rr ||
                static_cast<Eigen::Index>(cores_[k].blocks.size()) != rl * rr) {
                throw std::invalid_argument("MPO core block count mismatch");
            }
            if (k + 1 < cores_.size() &&
                cores_[k].r_right != cores_[k + 1].r_left) {
                throw std::invalid_argument("MPO adjacent TT ranks disagree");
            }
            if (order_ > Eigen::NumTraits<Eigen::Index>::highest() / nk_core) {
                throw std::invalid_argument(
                    "TensorTrainMpoOperator order overflows");
            }
            dims_.push_back(nk_core);
            order_ *= nk_core;
            // Pre-index non-zero blocks and detect diagonal / narrow-banded
            // structure (FVM TPFA bw=0/1, FEM/IGA B-spline bw=1..4) once!
            const Eigen::Index nk = cores_[k].n;
            for (Eigen::Index b = 0; b < cores_[k].r_right; ++b) {
                for (Eigen::Index a = 0; a < cores_[k].r_left; ++a) {
                    const auto idx =
                        static_cast<std::size_t>(a * cores_[k].r_right + b);
                    const auto& W = cores_[k].blocks[idx];
                    if (W.rows() != nk || W.cols() != nk) {
                        throw std::invalid_argument(
                            "MPO core block shape mismatch");
                    }
                    if (W.isZero(0.0)) continue;
                    Eigen::Index bw = 0;
                    for (Eigen::Index j = 0; j < nk; ++j) {
                        for (Eigen::Index i = 0; i < nk; ++i) {
                            if (W(i, j) != 0.0) {
                                bw = std::max(bw, std::abs(i - j));
                            }
                        }
                    }
                    NzBlock nb{a, b, idx, bw, {}};
                    if (bw == 0) nb.diag = W.diagonal();
                    nz_blocks_[k].push_back(std::move(nb));
                }
            }
        }
    }

    static TensorTrainMpoOperator fromKroneckerSum(
        const std::vector<std::vector<Eigen::MatrixXd>>& terms,
        const std::vector<double>& weights = {})
    {
        if (terms.empty() || terms[0].empty()) {
            throw std::invalid_argument(
                "fromKroneckerSum requires non-empty terms");
        }
        const Eigen::Index R = static_cast<Eigen::Index>(terms.size());
        const std::size_t d = terms[0].size();
        if (!weights.empty() &&
            static_cast<Eigen::Index>(weights.size()) != R) {
            throw std::invalid_argument(
                "weights count differs from term count");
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
                    throw std::invalid_argument(
                        "inconsistent Kronecker term shape");
                }
                const double w = (k == 0 && !weights.empty())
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

    [[nodiscard]] Eigen::Index order() const override
    {
        return order_;
    }

    using SymmetricOperator::apply;
    void apply(const Eigen::MatrixXd& X, Eigen::MatrixXd& Y) const override
    {
        if (X.rows() != order_) {
            throw std::invalid_argument(
                "TensorTrainMpoOperator input mismatch");
        }
        const Eigen::Index rhs = X.cols();
        const std::size_t d = cores_.size();
        Y.resize(order_, rhs);
        if (rhs == 0) return;

        // Parallelize across RHS columns when rhs >= 4; for small rhs (1..3),
        // parallelize inside each mode sweep across spatial slabs/chunks.
        const bool par_rhs = rhs >= 4;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rhs)
#endif
        for (Eigen::Index col = 0; col < rhs; ++col) {
            std::vector<Eigen::VectorXd> cur(1);
            cur[0] = X.col(col);
            Eigen::Index stride_left = 1;

            for (std::size_t k = 0; k < d; ++k) {
                const auto& core = cores_[k];
                const auto& nzb = nz_blocks_[k];
                const Eigen::Index nk = core.n;
                const Eigen::Index stride_right = order_ / (stride_left * nk);
                std::vector<Eigen::VectorXd> next(
                    static_cast<std::size_t>(core.r_right));
                for (auto& v: next)
                    v.resize(order_);
                std::vector<char> initialized(
                    static_cast<std::size_t>(core.r_right), 0);

                for (const auto& entry: nzb) {
                    const Eigen::VectorXd& src =
                        cur[static_cast<std::size_t>(entry.a)];
                    const Eigen::MatrixXd& W = core.blocks[entry.idx];
                    Eigen::VectorXd& dst =
                        next[static_cast<std::size_t>(entry.b)];
                    const bool overwrite =
                        initialized[static_cast<std::size_t>(entry.b)] == 0;
                    initialized[static_cast<std::size_t>(entry.b)] = 1;
                    const bool use_banded =
                        entry.bw <= 4 && (2 * entry.bw + 1) * 2 < nk;
                    // Banded/diagonal mode sweeps take < 0.3 ms for N <= 250k,
                    // where inner OpenMP fork/join latency dominates compute;
                    // only spawn inner threads when work exceeds fork overhead.
                    const bool par_inner =
                        !par_rhs &&
                        (use_banded ? order_ >= 524288 : order_ >= 32768);

                    if (stride_left == 1) {
                        const Eigen::Index chunk =
                            std::max<Eigen::Index>(16, stride_right / 32);
                        const Eigen::Index nchunks =
                            (par_inner && stride_right >= 64)
                                ? (stride_right + chunk - 1) / chunk
                                : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nchunks > 1)
#endif
                        for (Eigen::Index ch = 0; ch < nchunks; ++ch) {
                            const Eigen::Index c0 =
                                nchunks == 1 ? 0 : ch * chunk;
                            const Eigen::Index cc =
                                nchunks == 1
                                    ? stride_right
                                    : std::min(chunk, stride_right - c0);
                            if (entry.bw == 0) {
                                const double* __restrict dg = entry.diag.data();
                                for (Eigen::Index s = c0; s < c0 + cc; ++s) {
                                    const double* __restrict sp =
                                        src.data() + s * nk;
                                    double* __restrict dp = dst.data() + s * nk;
                                    if (overwrite) {
#ifdef _OPENMP
#pragma omp simd
#endif
                                        for (Eigen::Index i = 0; i < nk; ++i)
                                            dp[i] = dg[i] * sp[i];
                                    } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                                        for (Eigen::Index i = 0; i < nk; ++i)
                                            dp[i] += dg[i] * sp[i];
                                    }
                                }
                            } else if (use_banded) {
                                for (Eigen::Index s = c0; s < c0 + cc; ++s) {
                                    const double* __restrict sp =
                                        src.data() + s * nk;
                                    double* __restrict dp = dst.data() + s * nk;
                                    for (Eigen::Index i = 0; i < nk; ++i) {
                                        const Eigen::Index j0 =
                                            std::max<Eigen::Index>(
                                                0, i - entry.bw);
                                        const Eigen::Index j1 =
                                            std::min<Eigen::Index>(
                                                nk - 1, i + entry.bw);
                                        double acc = overwrite ? 0.0 : dp[i];
                                        for (Eigen::Index j = j0; j <= j1; ++j)
                                            acc += W(i, j) * sp[j];
                                        dp[i] = acc;
                                    }
                                }
                            } else {
                                Eigen::Map<const Eigen::MatrixXd> S(
                                    src.data() + c0 * nk, nk, cc);
                                Eigen::Map<Eigen::MatrixXd> D(
                                    dst.data() + c0 * nk, nk, cc);
                                if (overwrite)
                                    D.noalias() = W * S;
                                else
                                    D.noalias() += W * S;
                            }
                        }
                    } else if (stride_right == 1) {
                        const Eigen::Index chunk =
                            std::max<Eigen::Index>(32, stride_left / 32);
                        const Eigen::Index nchunks =
                            (par_inner && stride_left >= 256)
                                ? (stride_left + chunk - 1) / chunk
                                : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nchunks > 1)
#endif
                        for (Eigen::Index ch = 0; ch < nchunks; ++ch) {
                            const Eigen::Index r0 =
                                nchunks == 1 ? 0 : ch * chunk;
                            const Eigen::Index rc =
                                nchunks == 1
                                    ? stride_left
                                    : std::min(chunk, stride_left - r0);
                            if (entry.bw == 0) {
                                const double* __restrict dg = entry.diag.data();
                                for (Eigen::Index i = 0; i < nk; ++i) {
                                    const double wi = dg[i];
                                    const double* __restrict sp =
                                        src.data() + i * stride_left + r0;
                                    double* __restrict dp =
                                        dst.data() + i * stride_left + r0;
                                    if (overwrite) {
#ifdef _OPENMP
#pragma omp simd
#endif
                                        for (Eigen::Index r = 0; r < rc; ++r)
                                            dp[r] = wi * sp[r];
                                    } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                                        for (Eigen::Index r = 0; r < rc; ++r)
                                            dp[r] += wi * sp[r];
                                    }
                                }
                            } else if (use_banded) {
                                for (Eigen::Index i = 0; i < nk; ++i) {
                                    double* __restrict dp =
                                        dst.data() + i * stride_left + r0;
                                    const Eigen::Index j0 =
                                        std::max<Eigen::Index>(0, i - entry.bw);
                                    const Eigen::Index j1 =
                                        std::min<Eigen::Index>(nk - 1,
                                                               i + entry.bw);
                                    bool first = overwrite;
                                    for (Eigen::Index j = j0; j <= j1; ++j) {
                                        const double wij = W(i, j);
                                        if (wij == 0.0) continue;
                                        const double* __restrict sp =
                                            src.data() + j * stride_left + r0;
                                        if (first) {
#ifdef _OPENMP
#pragma omp simd
#endif
                                            for (Eigen::Index r = 0; r < rc;
                                                 ++r)
                                                dp[r] = wij * sp[r];
                                            first = false;
                                        } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                                            for (Eigen::Index r = 0; r < rc;
                                                 ++r)
                                                dp[r] += wij * sp[r];
                                        }
                                    }
                                    if (first) {
                                        std::fill(dp, dp + rc, 0.0);
                                    }
                                }
                            } else {
                                Eigen::Map<const Eigen::MatrixXd> S(
                                    src.data(), stride_left, nk);
                                Eigen::Map<Eigen::MatrixXd> D(dst.data(),
                                                              stride_left, nk);
                                if (overwrite)
                                    D.middleRows(r0, rc).noalias() =
                                        S.middleRows(r0, rc) * W.transpose();
                                else
                                    D.middleRows(r0, rc).noalias() +=
                                        S.middleRows(r0, rc) * W.transpose();
                            }
                        }
                    } else {
                        const Eigen::Index slab = stride_left * nk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_inner && stride_right >= 4)
#endif
                        for (Eigen::Index s = 0; s < stride_right; ++s) {
                            const double* __restrict sbase =
                                src.data() + s * slab;
                            double* __restrict dbase = dst.data() + s * slab;
                            if (entry.bw == 0) {
                                const double* __restrict dg = entry.diag.data();
                                for (Eigen::Index i = 0; i < nk; ++i) {
                                    const double wi = dg[i];
                                    const double* __restrict sp =
                                        sbase + i * stride_left;
                                    double* __restrict dp =
                                        dbase + i * stride_left;
                                    if (overwrite) {
#ifdef _OPENMP
#pragma omp simd
#endif
                                        for (Eigen::Index r = 0;
                                             r < stride_left; ++r)
                                            dp[r] = wi * sp[r];
                                    } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                                        for (Eigen::Index r = 0;
                                             r < stride_left; ++r)
                                            dp[r] += wi * sp[r];
                                    }
                                }
                            } else if (use_banded) {
                                for (Eigen::Index i = 0; i < nk; ++i) {
                                    double* __restrict dp =
                                        dbase + i * stride_left;
                                    const Eigen::Index j0 =
                                        std::max<Eigen::Index>(0, i - entry.bw);
                                    const Eigen::Index j1 =
                                        std::min<Eigen::Index>(nk - 1,
                                                               i + entry.bw);
                                    bool first = overwrite;
                                    for (Eigen::Index j = j0; j <= j1; ++j) {
                                        const double wij = W(i, j);
                                        if (wij == 0.0) continue;
                                        const double* __restrict sp =
                                            sbase + j * stride_left;
                                        if (first) {
#ifdef _OPENMP
#pragma omp simd
#endif
                                            for (Eigen::Index r = 0;
                                                 r < stride_left; ++r)
                                                dp[r] = wij * sp[r];
                                            first = false;
                                        } else {
#ifdef _OPENMP
#pragma omp simd
#endif
                                            for (Eigen::Index r = 0;
                                                 r < stride_left; ++r)
                                                dp[r] += wij * sp[r];
                                        }
                                    }
                                    if (first) {
                                        std::fill(dp, dp + stride_left, 0.0);
                                    }
                                }
                            } else {
                                Eigen::Map<const Eigen::MatrixXd> S(
                                    sbase, stride_left, nk);
                                Eigen::Map<Eigen::MatrixXd> D(dbase,
                                                              stride_left, nk);
                                if (overwrite)
                                    D.noalias() = S * W.transpose();
                                else
                                    D.noalias() += S * W.transpose();
                            }
                        }
                    }
                }
                for (Eigen::Index b = 0; b < core.r_right; ++b) {
                    if (!initialized[static_cast<std::size_t>(b)]) {
                        next[static_cast<std::size_t>(b)].setZero();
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
        std::vector<Eigen::VectorXd> cur(1, Eigen::VectorXd::Ones(1));
        for (std::size_t k = 0; k < cores_.size(); ++k) {
            const auto& core = cores_[k];
            const Eigen::Index prev_n = cur[0].size();
            std::vector<Eigen::VectorXd> next(
                static_cast<std::size_t>(core.r_right),
                Eigen::VectorXd::Zero(prev_n * core.n));
            for (const auto& entry: nz_blocks_[k]) {
                const Eigen::VectorXd diag_w =
                    core.blocks[entry.idx].diagonal();
                for (Eigen::Index ik = 0; ik < core.n; ++ik) {
                    if (diag_w[ik] == 0.0) continue;
                    next[static_cast<std::size_t>(entry.b)].segment(ik * prev_n,
                                                                    prev_n) +=
                        diag_w[ik] * cur[static_cast<std::size_t>(entry.a)];
                }
            }
            cur = std::move(next);
        }
        return cur[0];
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        if (j < 0 || j >= order_) {
            throw std::out_of_range(
                "TensorTrainMpoOperator column out of range");
        }
        Eigen::Index rem = j;
        std::vector<Eigen::VectorXd> cur(1, Eigen::VectorXd::Ones(1));
        for (std::size_t k = 0; k < cores_.size(); ++k) {
            const auto& core = cores_[k];
            const Eigen::Index jk = rem % core.n;
            rem /= core.n;
            const Eigen::Index prev_n = cur[0].size();
            std::vector<Eigen::VectorXd> next(
                static_cast<std::size_t>(core.r_right),
                Eigen::VectorXd::Zero(prev_n * core.n));
            for (const auto& entry: nz_blocks_[k]) {
                const Eigen::VectorXd col_w = core.blocks[entry.idx].col(jk);
                for (Eigen::Index ik = 0; ik < core.n; ++ik) {
                    if (col_w[ik] == 0.0) continue;
                    next[static_cast<std::size_t>(entry.b)].segment(ik * prev_n,
                                                                    prev_n) +=
                        col_w[ik] * cur[static_cast<std::size_t>(entry.a)];
                }
            }
            cur = std::move(next);
        }
        return cur[0];
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        double flops_per_col = 0.0;
        for (std::size_t k = 0; k < cores_.size(); ++k) {
            flops_per_col += 2.0 * static_cast<double>(order_) *
                             static_cast<double>(cores_[k].n) *
                             static_cast<double>(nz_blocks_[k].size());
        }
        return flops_per_col * static_cast<double>(rhs);
    }

private:
    struct NzBlock {
        Eigen::Index a = 0;
        Eigen::Index b = 0;
        std::size_t idx = 0;
        Eigen::Index bw = 0;
        Eigen::VectorXd diag;
    };

    std::vector<MpoCore> cores_;
    std::vector<std::vector<NzBlock>> nz_blocks_;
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
/// as a gpr::linalg::linop::SymmetricOperator + LinearPreconditioner.
class KroneckerSpdeOperator final : public SymmetricOperator,
                                    public LinearPreconditioner {
public:
    KroneckerSpdeOperator(std::shared_ptr<const bo::KroneckerSpdeField> field,
                          SpdeOperatorKind kind = SpdeOperatorKind::Covariance)
        : field_(std::move(field)), kind_(kind)
    {
        if (!field_) {
            throw std::invalid_argument("KroneckerSpdeOperator needs a field");
        }
    }

    [[nodiscard]] Eigen::Index order() const noexcept override
    {
        return field_->size();
    }
    [[nodiscard]] bool valid() const noexcept override
    {
        return true;
    }

    using SymmetricOperator::apply;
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

    /// Inverse action (when kind_ == Precision, solve applies Q_alpha^{-1}!).
    [[nodiscard]] Eigen::MatrixXd solve(const Eigen::MatrixXd& X) const override
    {
        const Eigen::Index n = field_->size();
        const Eigen::Index rhs = X.cols();
        if (X.rows() != n) {
            throw std::invalid_argument("KroneckerSpdeOperator solve mismatch");
        }
        Eigen::MatrixXd Y(n, rhs);
        for (Eigen::Index c = 0; c < rhs; ++c) {
            Y.col(c) = kind_ == SpdeOperatorKind::Precision
                           ? field_->solvePrior(X.col(c))
                           : field_->applyPrecision(X.col(c));
        }
        return Y;
    }

    [[nodiscard]] Eigen::VectorXd diagonal() const override
    {
        return kind_ == SpdeOperatorKind::Covariance
                   ? field_->marginalVariances()
                   : field_->precisionDiagonal();
    }

    [[nodiscard]] Eigen::VectorXd column(Eigen::Index j) const override
    {
        const Eigen::Index n = field_->size();
        if (j < 0 || j >= n) {
            throw std::out_of_range(
                "KroneckerSpdeOperator column out of range");
        }
        Eigen::VectorXd e = Eigen::VectorXd::Zero(n);
        e[j] = 1.0;
        return kind_ == SpdeOperatorKind::Covariance
                   ? field_->solvePrior(e)
                   : field_->applyPrecision(e);
    }

    [[nodiscard]] double logDeterminant() const override
    {
        const double ld_q = field_->logDeterminant();
        return kind_ == SpdeOperatorKind::Precision ? ld_q : -ld_q;
    }

    [[nodiscard]] double applyFlops(Eigen::Index rhs) const override
    {
        double sum_n = 0.0;
        for (Eigen::Index nk: field_->axisDims()) {
            sum_n += static_cast<double>(nk);
        }
        return 4.0 * static_cast<double>(field_->size()) * sum_n *
               static_cast<double>(rhs);
    }

    [[nodiscard]] double solveFlops(Eigen::Index rhs) const override
    {
        return applyFlops(rhs);
    }

private:
    std::shared_ptr<const bo::KroneckerSpdeField> field_;
    SpdeOperatorKind kind_;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_STRUCTURED_OPERATORS_H_
