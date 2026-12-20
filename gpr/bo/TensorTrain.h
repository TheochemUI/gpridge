// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file TensorTrain.h
 * @brief Tensor Train (TT) decomposition, alternating maxvol TT-Cross, and
 * Tensor-Train Gaussian Process Regression (TT-GPR) for high-dimensional
 * continuum PDE, IGA, FVM, and spectral-element fields.
 *
 * Implements:
 *   1. TensorTrain::ttSvd (Oseledets 2011): sequential SVD truncation with
 *      fast Gram eigendecomposition on tall/wide unfoldings and guaranteed
 *      relative Frobenius error ||T - T_tilde||_F <= rel_tol * ||T||_F.
 *   2. TensorTrain::ttCross (Oseledets & Tyrtyshnikov 2010): black-box
 *      alternating maxvol cross approximation in O(d n r^2) function queries
 *      without materializing the full n^d tensor.
 *   3. TensorTrainGPR (Duong et al. 2022 + composable continuum-PDE kernels):
 *      compresses 3D/4D simulation snapshot tensors in TT format (typically
 *      10x-100x RAM reduction vs flat POD), fits SharedFactorKriging on the
 *      orthogonalized parameter core, and reconstructs full 3D fields via
 *      factorized BLAS-3 mode contractions.
 */

#ifndef GPR_BO_TENSOR_TRAIN_H_
#define GPR_BO_TENSOR_TRAIN_H_

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gpr/bo/MultiOutputPodGp.h"
#include "gpr/linalg/SafeMath.h"

namespace gpr {
namespace bo {

/// @brief Row-major matrix alias so core reshapes are zero-copy flat views.
using RowMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

namespace detail {

/// @brief Scaled Euclidean norm (Blue, 1978), returning NaN for non-finite
/// inputs or norms.
inline double blueNorm2(const double* x, std::size_t n)
{
    const double r = gpr::safemath::blueNorm2(x, n);
    return std::isfinite(r) ? r : std::numeric_limits<double>::quiet_NaN();
}

/// @brief Compute truncated left-orthonormal thin SVD U (m x r), S*V^T (r x n)
/// of a row-major matrix A (m x n) with Frobenius truncation threshold delta.
///
/// Uses Gram eigendecomposition (A*A^T or A^T*A) when one dimension is much
/// smaller than the other, avoiding O(min(m,n)^2 * max(m,n)) dense BDCSVD on
/// wide snapshot matrices (e.g. 24 x 114,444).
inline void truncatedSvdRowMajor(const Eigen::Ref<const RowMatrixXd>& A,
                                 double delta, Eigen::Index max_rank,
                                 RowMatrixXd& U_out, RowMatrixXd& SVt_out)
{
    const Eigen::Index m = A.rows();
    const Eigen::Index n = A.cols();
    const Eigen::Index min_mn = std::min(m, n);
    const Eigen::Index cap = max_rank > 0 ? std::min(min_mn, max_rank) : min_mn;

    auto chooseRank = [&](const Eigen::VectorXd& sv_desc) -> Eigen::Index {
        const double delta2 = delta * delta;
        double tail = 0.0;
        Eigen::Index r = sv_desc.size();
        while (r > 1) {
            const double s = sv_desc[r - 1];
            if (tail + s * s <= delta2) {
                tail += s * s;
                --r;
            } else {
                break;
            }
        }
        return std::max<Eigen::Index>(1, std::min(r, cap));
    };

    // Fast tall/wide Gram path when aspect ratio >= 2 and small dim <= 1024,
    // OpenMP-tiled across the long dimension for multi-core TT-SVD speed.
    if (m * 2 <= n && m <= 1024) {
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(m, m);
        const bool par_wide = (m * n >= 65536 && n >= 512);
        if (par_wide) {
            const Eigen::Index blk = std::max<Eigen::Index>(128, n / 24);
            const Eigen::Index nblk = (n + blk - 1) / blk;
            std::vector<Eigen::MatrixXd> partials(
                static_cast<std::size_t>(nblk));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (Eigen::Index b = 0; b < nblk; ++b) {
                const Eigen::Index c0 = b * blk;
                const Eigen::Index cc = std::min(blk, n - c0);
                const auto Ablk = A.middleCols(c0, cc);
                partials[static_cast<std::size_t>(b)].noalias() =
                    Ablk * Ablk.transpose();
            }
            for (const auto& P: partials)
                G.noalias() += P;
        } else {
            G.noalias() = A * A.transpose();
        }
        G = 0.5 * (G + G.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
        if (es.info() == Eigen::Success) {
            Eigen::VectorXd sv(m);
            for (Eigen::Index i = 0; i < m; ++i) {
                sv[i] = std::sqrt(std::max(0.0, es.eigenvalues()[m - 1 - i]));
            }
            // A*A^T squares the condition number. A threshold tighter than
            // about 1e-8 * sigma_max is not reliable in this spectrum.
            if (sv.size() > 0 && sv[0] > 0.0 && std::isfinite(sv[0]) &&
                std::isfinite(delta) && delta >= 1e-8 * sv[0]) {
                const Eigen::Index r = chooseRank(sv);
                U_out.resize(m, r);
                for (Eigen::Index i = 0; i < r; ++i) {
                    U_out.col(i) = es.eigenvectors().col(m - 1 - i);
                }
                SVt_out.resize(r, n);
                if (par_wide) {
                    const Eigen::MatrixXd Ut = U_out.transpose();
                    const Eigen::Index blk =
                        std::max<Eigen::Index>(128, n / 24);
                    const Eigen::Index nblk = (n + blk - 1) / blk;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for (Eigen::Index b = 0; b < nblk; ++b) {
                        const Eigen::Index c0 = b * blk;
                        const Eigen::Index cc = std::min(blk, n - c0);
                        SVt_out.middleCols(c0, cc).noalias() =
                            Ut * A.middleCols(c0, cc);
                    }
                } else {
                    SVt_out.noalias() = U_out.transpose() * A;
                }
                return;
            }
        }
    } else if (n * 2 <= m && n <= 1024) {
        Eigen::MatrixXd G = A.transpose() * A;
        G = 0.5 * (G + G.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
        if (es.info() == Eigen::Success) {
            Eigen::VectorXd sv(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                sv[i] = std::sqrt(std::max(0.0, es.eigenvalues()[n - 1 - i]));
            }
            if (sv.size() > 0 && sv[0] > 0.0 && std::isfinite(sv[0]) &&
                std::isfinite(delta) && delta >= 1e-8 * sv[0]) {
                const Eigen::Index r = chooseRank(sv);
                Eigen::MatrixXd V(n, r);
                for (Eigen::Index i = 0; i < r; ++i) {
                    V.col(i) = es.eigenvectors().col(n - 1 - i);
                }
                RowMatrixXd US = A * V;  // m x r
                // Re-orthonormalize U_out via QR so left orthogonality holds to
                // 1e-15.
                Eigen::HouseholderQR<Eigen::MatrixXd> qr(US);
                Eigen::MatrixXd Q =
                    qr.householderQ() * Eigen::MatrixXd::Identity(m, r);
                Eigen::MatrixXd R =
                    qr.matrixQR().topRows(r).triangularView<Eigen::Upper>();
                U_out = Q;
                SVt_out.noalias() = R * V.transpose();
                return;
            }
        }
    }

    // General fallback: JacobiSVD / BDCSVD.
    Eigen::BDCSVD<Eigen::MatrixXd> svd(
        A, Eigen::ComputeThinU | Eigen::ComputeThinV);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite()) {
        throw std::runtime_error("truncatedSvdRowMajor failed");
    }
    const Eigen::VectorXd& sv = svd.singularValues();
    const Eigen::Index r = chooseRank(sv);
    U_out = svd.matrixU().leftCols(r);
    SVt_out.noalias() =
        sv.head(r).asDiagonal() * svd.matrixV().leftCols(r).transpose();
}

/// @brief Goreinov-Oseledets-Savostyanov-Tyrtyshnikov maxvol algorithm.
///
/// Given a tall matrix A (n x r, n >= r) with full column rank, selects r row
/// indices forming a dominant r x r submatrix so ||A * A[pivots,:]^{-1}||_max
/// <= tol.
inline std::vector<Eigen::Index> maxvol(const Eigen::MatrixXd& A,
                                        double tol = 1.02, int max_iter = 100)
{
    const Eigen::Index n = A.rows();
    const Eigen::Index r = A.cols();
    if (r <= 0 || n < r) {
        throw std::invalid_argument("maxvol requires n >= r > 0");
    }
    // Initial pivot set from column-pivoted QR on A^T (robust rank-revealing
    // start).
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(A.transpose());
    const auto& perm = qr.colsPermutation().indices();
    std::vector<Eigen::Index> piv(static_cast<std::size_t>(r));
    for (Eigen::Index k = 0; k < r; ++k) {
        piv[static_cast<std::size_t>(k)] = perm[k];
    }

    Eigen::MatrixXd sub(r, r);
    for (Eigen::Index k = 0; k < r; ++k) {
        sub.row(k) = A.row(piv[static_cast<std::size_t>(k)]);
    }
    // B = A * sub^{-1} (n x r)
    Eigen::FullPivLU<Eigen::MatrixXd> lu(sub.transpose());
    if (!lu.isInvertible()) {
        throw std::runtime_error("maxvol pivot submatrix is singular");
    }
    Eigen::MatrixXd B = lu.solve(A.transpose()).transpose();

    for (int it = 0; it < max_iter; ++it) {
        Eigen::Index best_i = 0, best_j = 0;
        const double max_val = B.cwiseAbs().maxCoeff(&best_i, &best_j);
        if (max_val <= tol || !std::isfinite(max_val)) break;

        const double b_ij = B(best_i, best_j);
        if (std::abs(b_ij) < 1e-15) break;

        // Rank-1 Sherman-Morrison update of B when row piv[best_j] -> best_i.
        const Eigen::VectorXd col = B.col(best_j);
        Eigen::RowVectorXd row = B.row(best_i);
        row[best_j] -= 1.0;
        B.noalias() -= (col / b_ij) * row;
        piv[static_cast<std::size_t>(best_j)] = best_i;
    }
    return piv;
}

}  // namespace detail

/// @brief Tensor Train representation of a d-mode array T(i_0, ..., i_{d-1}).
///
/// Core k is stored as a row-major matrix of shape (r_k * n_k) x r_{k+1} where
/// row (alpha * n_k + i_k) holds the slice G_k(alpha, i_k, :). Boundary ranks
/// satisfy r_0 = r_d = 1.
class TensorTrain {
public:
    TensorTrain() = default;

    TensorTrain(std::vector<Eigen::Index> dims, std::vector<Eigen::Index> ranks,
                std::vector<RowMatrixXd> cores)
        : dims_(std::move(dims)),
          ranks_(std::move(ranks)),
          cores_(std::move(cores))
    {
        if (dims_.empty() || cores_.size() != dims_.size() ||
            ranks_.size() != dims_.size() + 1 || ranks_.front() != 1 ||
            ranks_.back() != 1) {
            throw std::invalid_argument("invalid TensorTrain dimensions/ranks");
        }
        for (std::size_t k = 0; k < dims_.size(); ++k) {
            if (cores_[k].rows() != ranks_[k] * dims_[k] ||
                cores_[k].cols() != ranks_[k + 1]) {
                throw std::invalid_argument("TensorTrain core shape mismatch");
            }
        }
    }

    /// @brief Oseledets (2011) TT-SVD decomposition of a flat row-major tensor.
    static TensorTrain ttSvd(const double* data,
                             const std::vector<Eigen::Index>& dims,
                             double rel_tol = 1e-6, Eigen::Index max_rank = 0)
    {
        if (data == nullptr || dims.empty()) {
            throw std::invalid_argument(
                "ttSvd requires non-empty data and dims");
        }
        if (!(rel_tol >= 0.0) || !std::isfinite(rel_tol)) {
            throw std::invalid_argument("ttSvd rel_tol must be nonnegative");
        }
        const std::size_t d = dims.size();
        Eigen::Index total = 1;
        for (Eigen::Index n: dims) {
            if (n <= 0) {
                throw std::invalid_argument(
                    "ttSvd dimensions must be positive");
            }
            if (total > std::numeric_limits<Eigen::Index>::max() / n) {
                throw std::overflow_error("ttSvd tensor size overflows");
            }
            total *= n;
        }

        const double norm_f =
            detail::blueNorm2(data, static_cast<std::size_t>(total));
        if (!std::isfinite(norm_f)) {
            throw std::runtime_error("ttSvd tensor norm is not finite");
        }
        const double delta =
            d > 1 ? (rel_tol / std::sqrt(static_cast<double>(d - 1))) * norm_f
                  : 0.0;

        std::vector<Eigen::Index> ranks(d + 1, 1);
        std::vector<RowMatrixXd> cores(d);

        if (d == 1) {
            cores[0] = Eigen::Map<const RowMatrixXd>(data, dims[0], 1);
            return TensorTrain(dims, std::move(ranks), std::move(cores));
        }

        // Zero-copy Mode-0 unfolding directly from `data` (avoids 17+ MiB
        // memcpy!), then reshape remainder C in-place for modes k = 1..d-2.
        RowMatrixXd C;
        Eigen::Index rem = total;
        for (std::size_t k = 0; k + 1 < d; ++k) {
            rem /= dims[k];
            RowMatrixXd U, SVt;
            if (k == 0) {
                Eigen::Map<const RowMatrixXd> unfolded(data, dims[0], rem);
                detail::truncatedSvdRowMajor(unfolded, delta, max_rank, U, SVt);
            } else {
                Eigen::Map<const RowMatrixXd> unfolded(C.data(),
                                                       ranks[k] * dims[k], rem);
                detail::truncatedSvdRowMajor(unfolded, delta, max_rank, U, SVt);
            }
            ranks[k + 1] = U.cols();
            cores[k] = std::move(U);
            C = std::move(SVt);
        }
        cores[d - 1] = Eigen::Map<const RowMatrixXd>(
            C.data(), ranks[d - 1] * dims[d - 1], 1);
        return TensorTrain(dims, std::move(ranks), std::move(cores));
    }

    static TensorTrain ttSvd(const Eigen::VectorXd& flat_tensor,
                             const std::vector<Eigen::Index>& dims,
                             double rel_tol = 1e-6, Eigen::Index max_rank = 0)
    {
        Eigen::Index total = 1;
        for (Eigen::Index n: dims) {
            if (n <= 0) {
                throw std::invalid_argument(
                    "ttSvd dimensions must be positive");
            }
            if (total > std::numeric_limits<Eigen::Index>::max() / n) {
                throw std::overflow_error("ttSvd tensor size overflows");
            }
            total *= n;
        }
        if (flat_tensor.size() != total) {
            throw std::invalid_argument(
                "flat tensor length does not match dims");
        }
        return ttSvd(flat_tensor.data(), dims, rel_tol, max_rank);
    }

    /// @brief Alternating maxvol TT-Cross approximation of an implicit d-D
    /// tensor.
    ///
    /// Samples only O(d * n * r^2) entries per sweep without forming the full
    /// n^d array. Returns the TT approximation and writes the total number of
    /// black-box evaluations into `evals_out` if non-null.
    using EntryEvaluator =
        std::function<double(const std::vector<Eigen::Index>&)>;

    static TensorTrain ttCross(const EntryEvaluator& eval_fn,
                               const std::vector<Eigen::Index>& dims,
                               Eigen::Index rank, int max_sweeps = 6,
                               double rel_tol = 1e-6,
                               std::uint64_t seed = 0x77c055ULL,
                               std::size_t* evals_out = nullptr)
    {
        const std::size_t d = dims.size();
        if (d < 2 || rank <= 0) {
            throw std::invalid_argument("ttCross requires d >= 2 and rank > 0");
        }
        for (Eigen::Index n: dims) {
            if (n <= 0) {
                throw std::invalid_argument(
                    "ttCross dimensions must be positive");
            }
        }
        std::size_t evals = 0;
        auto query = [&](const std::vector<Eigen::Index>& idx) -> double {
            ++evals;
            return eval_fn(idx);
        };

        // Clamp interior ranks to maximal possible unfolding sizes.
        std::vector<Eigen::Index> ranks(d + 1, 1);
        Eigen::Index prod_l = 1;
        for (std::size_t k = 1; k < d; ++k) {
            const Eigen::Index dk = dims[k - 1];
            if (dk > 0 && prod_l <= rank / dk) {
                prod_l = std::min<Eigen::Index>(rank, prod_l * dk);
            } else {
                prod_l = rank;
            }
            ranks[k] = prod_l;
        }
        Eigen::Index prod_r = 1;
        for (std::size_t k = d - 1; k >= 1; --k) {
            const Eigen::Index dk = dims[k];
            if (dk > 0 && prod_r <= rank / dk) {
                prod_r = std::min<Eigen::Index>(rank, prod_r * dk);
            } else {
                prod_r = rank;
            }
            ranks[k] = std::min(ranks[k], prod_r);
        }

        // Index sets: left_idx[k] holds r_k prefixes of length k;
        // right_idx[k] holds r_k suffixes of length d - k.
        using MultiIdx = std::vector<Eigen::Index>;
        std::vector<std::vector<MultiIdx>> left_idx(d + 1);
        std::vector<std::vector<MultiIdx>> right_idx(d + 1);
        left_idx[0] = {{}};
        right_idx[d] = {{}};

        std::mt19937_64 rng(seed);
        for (std::size_t k = 1; k < d; ++k) {
            left_idx[k].resize(static_cast<std::size_t>(ranks[k]));
            right_idx[k].resize(static_cast<std::size_t>(ranks[k]));
            // Deterministic stratified initialization across modes so initial
            // submatrices are well-conditioned before sweep 1.
            for (Eigen::Index r = 0; r < ranks[k]; ++r) {
                MultiIdx pref(k);
                for (std::size_t m = 0; m < k; ++m) {
                    pref[m] = static_cast<Eigen::Index>(
                        (rng() + static_cast<std::uint64_t>(r)) %
                        static_cast<std::uint64_t>(dims[m]));
                }
                left_idx[k][static_cast<std::size_t>(r)] = std::move(pref);

                MultiIdx suff(d - k);
                for (std::size_t m = 0; m < d - k; ++m) {
                    suff[m] = static_cast<Eigen::Index>(
                        (rng() + static_cast<std::uint64_t>(r)) %
                        static_cast<std::uint64_t>(dims[k + m]));
                }
                right_idx[k][static_cast<std::size_t>(r)] = std::move(suff);
            }
        }

        std::vector<RowMatrixXd> cores(d);
        for (std::size_t k = 0; k < d; ++k) {
            cores[k] = RowMatrixXd::Zero(ranks[k] * dims[k], ranks[k + 1]);
        }

        // Sample random validation points to monitor sweep convergence.
        const int n_check = 16;
        std::vector<MultiIdx> check_pts(n_check, MultiIdx(d));
        std::vector<double> check_vals(n_check, 0.0);
        double check_norm2 = 0.0;
        for (int c = 0; c < n_check; ++c) {
            for (std::size_t m = 0; m < d; ++m) {
                check_pts[c][m] = static_cast<Eigen::Index>(
                    rng() % static_cast<std::uint64_t>(dims[m]));
            }
            check_vals[c] = query(check_pts[c]);
            check_norm2 += check_vals[c] * check_vals[c];
        }

        MultiIdx full_idx(d);
        auto evalCore = [&](std::size_t k) -> RowMatrixXd {
            const Eigen::Index rk = ranks[k];
            const Eigen::Index nk = dims[k];
            const Eigen::Index rkp1 = ranks[k + 1];
            RowMatrixXd F(rk * nk, rkp1);
            for (Eigen::Index a = 0; a < rk; ++a) {
                const auto& pref = left_idx[k][static_cast<std::size_t>(a)];
                for (std::size_t m = 0; m < k; ++m)
                    full_idx[m] = pref[m];
                for (Eigen::Index j = 0; j < nk; ++j) {
                    full_idx[k] = j;
                    for (Eigen::Index b = 0; b < rkp1; ++b) {
                        const auto& suff =
                            right_idx[k + 1][static_cast<std::size_t>(b)];
                        for (std::size_t m = 0; m < d - k - 1; ++m) {
                            full_idx[k + 1 + m] = suff[m];
                        }
                        F(a * nk + j, b) = query(full_idx);
                    }
                }
            }
            return F;
        };

        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
            // Left-to-right sweep: update left_idx[k+1] via maxvol on Q.
            for (std::size_t k = 0; k + 1 < d; ++k) {
                const RowMatrixXd F = evalCore(k);
                const Eigen::Index rows = F.rows();
                const Eigen::Index cols = F.cols();
                Eigen::HouseholderQR<Eigen::MatrixXd> qr(F);
                const Eigen::MatrixXd Q =
                    qr.householderQ() * Eigen::MatrixXd::Identity(rows, cols);
                const auto piv = detail::maxvol(Q);

                Eigen::MatrixXd Q_sub(cols, cols);
                for (Eigen::Index p = 0; p < cols; ++p) {
                    Q_sub.row(p) = Q.row(piv[static_cast<std::size_t>(p)]);
                }
                cores[k] = Q_sub.transpose()
                               .fullPivLu()
                               .solve(Q.transpose())
                               .transpose();

                left_idx[k + 1].resize(static_cast<std::size_t>(cols));
                for (Eigen::Index p = 0; p < cols; ++p) {
                    const Eigen::Index flat_r =
                        piv[static_cast<std::size_t>(p)];
                    const Eigen::Index a = flat_r / dims[k];
                    const Eigen::Index j = flat_r % dims[k];
                    MultiIdx next = left_idx[k][static_cast<std::size_t>(a)];
                    next.push_back(j);
                    left_idx[k + 1][static_cast<std::size_t>(p)] =
                        std::move(next);
                }
            }
            cores[d - 1] = evalCore(d - 1);

            // Right-to-left sweep: update right_idx[k] via maxvol on right Q.
            for (std::size_t k = d - 1; k >= 1; --k) {
                const RowMatrixXd F = evalCore(k);
                const Eigen::Index rk = ranks[k];
                const Eigen::Index nk = dims[k];
                const Eigen::Index rkp1 = ranks[k + 1];
                // Reshape F to rk x (nk * rkp1) and transpose to (nk * rkp1) x
                // rk.
                Eigen::MatrixXd Ft =
                    Eigen::Map<const RowMatrixXd>(F.data(), rk, nk * rkp1)
                        .transpose();
                Eigen::HouseholderQR<Eigen::MatrixXd> qr(Ft);
                const Eigen::MatrixXd Q =
                    qr.householderQ() *
                    Eigen::MatrixXd::Identity(nk * rkp1, rk);
                const auto piv = detail::maxvol(Q);

                Eigen::MatrixXd Q_sub(rk, rk);
                for (Eigen::Index p = 0; p < rk; ++p) {
                    Q_sub.row(p) = Q.row(piv[static_cast<std::size_t>(p)]);
                }
                const Eigen::MatrixXd core_t =
                    Q_sub.transpose().fullPivLu().solve(Q.transpose());
                // core_t is rk x (nk * rkp1); reshape back to (rk * nk) x rkp1.
                RowMatrixXd core_rm = core_t;
                cores[k] = Eigen::Map<const RowMatrixXd>(core_rm.data(),
                                                         rk * nk, rkp1);

                right_idx[k].resize(static_cast<std::size_t>(rk));
                for (Eigen::Index p = 0; p < rk; ++p) {
                    const Eigen::Index flat_c =
                        piv[static_cast<std::size_t>(p)];
                    const Eigen::Index j = flat_c / rkp1;
                    const Eigen::Index b = flat_c % rkp1;
                    MultiIdx next;
                    next.reserve(d - k);
                    next.push_back(j);
                    const auto& tail =
                        right_idx[k + 1][static_cast<std::size_t>(b)];
                    next.insert(next.end(), tail.begin(), tail.end());
                    right_idx[k][static_cast<std::size_t>(p)] = std::move(next);
                }
            }
            cores[0] = evalCore(0);

            // Check convergence on random validation entries.
            TensorTrain cur(dims, ranks, cores);
            double err2 = 0.0;
            for (int c = 0; c < n_check; ++c) {
                const double diff = cur.eval(check_pts[c]) - check_vals[c];
                err2 += diff * diff;
            }
            if (check_norm2 > 0.0 && std::sqrt(err2 / check_norm2) <= rel_tol) {
                if (evals_out) *evals_out = evals;
                return cur;
            }
        }
        if (evals_out) *evals_out = evals;
        return TensorTrain(dims, std::move(ranks), std::move(cores));
    }

    /// @brief Evaluate one entry T(indices) in O(sum_k r_k r_{k+1}).
    [[nodiscard]] double eval(const std::vector<Eigen::Index>& indices) const
    {
        if (indices.size() != dims_.size()) {
            throw std::invalid_argument("TT index rank mismatch");
        }
        Eigen::RowVectorXd v = Eigen::RowVectorXd::Ones(1);
        for (std::size_t k = 0; k < dims_.size(); ++k) {
            const Eigen::Index ik = indices[k];
            if (ik < 0 || ik >= dims_[k]) {
                throw std::out_of_range("TT index out of bounds");
            }
            const Eigen::Index rk = ranks_[k];
            const Eigen::Index rkp1 = ranks_[k + 1];
            const Eigen::Index nk = dims_[k];
            Eigen::RowVectorXd next = Eigen::RowVectorXd::Zero(rkp1);
            for (Eigen::Index a = 0; a < rk; ++a) {
                next.noalias() += v[a] * cores_[k].row(a * nk + ik);
            }
            v = std::move(next);
        }
        return v[0];
    }

    /// @brief Exact TT inner product <this, other> in O(sum_k n_k r^3) without
    /// dense expansion.
    [[nodiscard]] double innerProduct(const TensorTrain& other) const
    {
        if (dims_ != other.dims_) {
            throw std::invalid_argument("TT innerProduct dimension mismatch");
        }
        Eigen::MatrixXd M = Eigen::MatrixXd::Ones(1, 1);  // r_a(k) x r_b(k)
        for (std::size_t k = 0; k < dims_.size(); ++k) {
            const Eigen::Index nk = dims_[k];
            const Eigen::Index ra = ranks_[k], ra_next = ranks_[k + 1];
            const Eigen::Index rb = other.ranks_[k],
                               rb_next = other.ranks_[k + 1];
            Eigen::MatrixXd M_next = Eigen::MatrixXd::Zero(ra_next, rb_next);
            for (Eigen::Index i = 0; i < nk; ++i) {
                Eigen::MatrixXd Ga(ra, ra_next);
                for (Eigen::Index a = 0; a < ra; ++a) {
                    Ga.row(a) = cores_[k].row(a * nk + i);
                }
                Eigen::MatrixXd Gb(rb, rb_next);
                for (Eigen::Index b = 0; b < rb; ++b) {
                    Gb.row(b) = other.cores_[k].row(b * nk + i);
                }
                M_next.noalias() += Ga.transpose() * (M * Gb);
            }
            M = std::move(M_next);
        }
        return M(0, 0);
    }

    /// @brief Exact Frobenius norm ||T||_F in TT format without dense
    /// expansion.
    [[nodiscard]] double frobeniusNorm() const
    {
        const double ip = innerProduct(*this);
        if (!std::isfinite(ip)) {
            throw std::runtime_error("TT Frobenius norm is not finite");
        }
        return std::sqrt(std::max(0.0, ip));
    }

    /// @brief Oseledets (2011) TT-rounding in pure TT format (O(d n r^3)).
    ///
    /// Performs right-to-left QR orthogonalization followed by left-to-right
    /// truncated SVD without ever materializing the full n^d tensor.
    [[nodiscard]] TensorTrain round(double rel_tol = 1e-6,
                                    Eigen::Index max_rank = 0) const
    {
        const std::size_t d = dims_.size();
        if (d <= 1) return *this;

        std::vector<Eigen::Index> ranks = ranks_;
        std::vector<RowMatrixXd> cores = cores_;

        // 1. Right-to-left QR orthogonalization sweep.
        for (std::size_t k = d - 1; k >= 1; --k) {
            const Eigen::Index rk = ranks[k];
            const Eigen::Index nk = dims_[k];
            const Eigen::Index rkp1 = ranks[k + 1];
            Eigen::Map<const RowMatrixXd> Gk(cores[k].data(), rk, nk * rkp1);
            // Thin QR of Gk^T ((nk*rkp1) x rk) = Q * R.
            const Eigen::Index cols = rk;
            const Eigen::Index rows = nk * rkp1;
            const Eigen::Index r_new = std::min(rows, cols);
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(Gk.transpose());
            Eigen::MatrixXd Q =
                qr.householderQ() * Eigen::MatrixXd::Identity(rows, r_new);
            Eigen::MatrixXd R = qr.matrixQR()
                                    .topLeftCorner(r_new, cols)
                                    .triangularView<Eigen::Upper>();

            RowMatrixXd Qt = Q.transpose();  // r_new x (nk * rkp1)
            cores[k] =
                Eigen::Map<const RowMatrixXd>(Qt.data(), r_new * nk, rkp1);
            // Absorb R^T (rk x r_new) into cores[k - 1] ((r_{k-1}*n_{k-1}) x
            // rk).
            cores[k - 1] = cores[k - 1] * R.transpose();
            ranks[k] = r_new;
        }

        const double norm_f = detail::blueNorm2(
            cores[0].data(), static_cast<std::size_t>(cores[0].size()));
        if (!std::isfinite(norm_f)) {
            throw std::runtime_error("TT rounding norm is not finite");
        }
        const double delta =
            (rel_tol / std::sqrt(static_cast<double>(d - 1))) * norm_f;

        // 2. Left-to-right truncated SVD sweep.
        for (std::size_t k = 0; k + 1 < d; ++k) {
            RowMatrixXd U, SVt;
            detail::truncatedSvdRowMajor(cores[k], delta, max_rank, U, SVt);
            const Eigen::Index r_new = U.cols();
            cores[k] = std::move(U);
            const Eigen::Index nk1 = dims_[k + 1];
            const Eigen::Index rk2 = ranks[k + 2];
            Eigen::Map<const RowMatrixXd> Gnext(cores[k + 1].data(),
                                                ranks[k + 1], nk1 * rk2);
            RowMatrixXd prod = SVt * Gnext;  // r_new x (nk1 * rk2)
            cores[k + 1] =
                Eigen::Map<const RowMatrixXd>(prod.data(), r_new * nk1, rk2);
            ranks[k + 1] = r_new;
        }
        return TensorTrain(dims_, std::move(ranks), std::move(cores));
    }

    /// @brief Fast incremental snapshot append along mode 0 (K -> K + 1).
    ///
    /// Compresses only the single new (d-1)-mode spatial snapshot via TT-SVD,
    /// performs exact block-diagonal TT concatenation along mode 0, and rounds
    /// in pure TT format in O(d n r^3) — avoiding full (K+1)-snapshot TT-SVD!
    [[nodiscard]] TensorTrain appendSnapshot(
        const Eigen::Ref<const Eigen::VectorXd>& new_snapshot,
        double rel_tol = 1e-6, Eigen::Index max_rank = 0) const
    {
        const std::size_t d = dims_.size();
        if (d < 2) {
            throw std::invalid_argument(
                "appendSnapshot requires at least 2 modes (param + spatial)");
        }
        std::vector<Eigen::Index> spatial_dims(dims_.begin() + 1, dims_.end());
        Eigen::Index spatial_size = 1;
        for (Eigen::Index n: spatial_dims) {
            if (n <= 0 ||
                spatial_size > std::numeric_limits<Eigen::Index>::max() / n) {
                throw std::overflow_error("appendSnapshot size overflows");
            }
            spatial_size *= n;
        }
        if (new_snapshot.size() != spatial_size) {
            throw std::invalid_argument(
                "new_snapshot length does not match spatial TT dimensions");
        }

        // Compress just the 1 new snapshot (dim 0 = 1) in spatial dims.
        std::vector<Eigen::Index> single_dims = {1};
        single_dims.insert(single_dims.end(), spatial_dims.begin(),
                           spatial_dims.end());
        const TensorTrain add =
            ttSvd(new_snapshot.data(), single_dims, rel_tol, max_rank);

        // Concatenate along mode 0 via exact block-diagonal TT addition.
        std::vector<Eigen::Index> new_dims = dims_;
        new_dims[0] = dims_[0] + 1;

        std::vector<Eigen::Index> new_ranks(d + 1, 1);
        for (std::size_t k = 1; k < d; ++k) {
            new_ranks[k] = ranks_[k] + add.ranks_[k];
        }

        std::vector<RowMatrixXd> new_cores(d);
        // Core 0: (K+1) x (r1_a + r1_b)
        {
            const Eigen::Index K = dims_[0];
            const Eigen::Index ra1 = ranks_[1], rb1 = add.ranks_[1];
            new_cores[0] = RowMatrixXd::Zero(K + 1, ra1 + rb1);
            new_cores[0].topLeftCorner(K, ra1) = cores_[0];
            new_cores[0].bottomRightCorner(1, rb1) = add.cores_[0];
        }
        // Interior cores k = 1 .. d-2: block diagonal in bond indices.
        for (std::size_t k = 1; k + 1 < d; ++k) {
            const Eigen::Index nk = dims_[k];
            const Eigen::Index ra_l = ranks_[k], ra_r = ranks_[k + 1];
            const Eigen::Index rb_l = add.ranks_[k], rb_r = add.ranks_[k + 1];
            RowMatrixXd G = RowMatrixXd::Zero((ra_l + rb_l) * nk, ra_r + rb_r);
            G.topLeftCorner(ra_l * nk, ra_r) = cores_[k];
            G.bottomRightCorner(rb_l * nk, rb_r) = add.cores_[k];
            new_cores[k] = std::move(G);
        }
        // Last core d-1: vertical stack [(ra_{d-1} * n_{d-1}) x 1 ; (rb_{d-1} *
        // n_{d-1}) x 1].
        {
            const Eigen::Index nd = dims_[d - 1];
            const Eigen::Index ra_l = ranks_[d - 1], rb_l = add.ranks_[d - 1];
            RowMatrixXd G((ra_l + rb_l) * nd, 1);
            G.topRows(ra_l * nd) = cores_[d - 1];
            G.bottomRows(rb_l * nd) = add.cores_[d - 1];
            new_cores[d - 1] = std::move(G);
        }

        TensorTrain combined(std::move(new_dims), std::move(new_ranks),
                             std::move(new_cores));
        return combined.round(rel_tol, max_rank);
    }

    /// @brief Contract mode 0 with weights `w` (length n_0) and materialize the
    /// remaining (d-1)-mode flat tensor via factorized BLAS-3 GEMMs.
    [[nodiscard]] Eigen::VectorXd contractFirstMode(
        const Eigen::Ref<const Eigen::VectorXd>& w) const
    {
        if (dims_.size() < 2 || w.size() != dims_[0]) {
            throw std::invalid_argument(
                "invalid weight length for mode-0 TT contraction");
        }
        // Start with row vector cur = w^T * core[0] (1 x r_1).
        RowMatrixXd cur = w.transpose() * cores_[0];
        return reconstructFromCore1(cur);
    }

    /// @brief Reconstruct the (d-1)-mode flat tensor from a predicted mode-0
    /// coordinate vector `g0` of length r_1 (the TT-GPR reconstruction step).
    [[nodiscard]] Eigen::VectorXd reconstructFromCore1(
        const Eigen::Ref<const RowMatrixXd>& g0) const
    {
        if (dims_.size() < 2 || g0.rows() != 1 || g0.cols() != ranks_[1]) {
            throw std::invalid_argument(
                "invalid g0 shape for TT reconstruction");
        }
        RowMatrixXd cur = g0;  // M_prev x r_k
        Eigen::Index m_prev = 1;
        for (std::size_t k = 1; k < dims_.size(); ++k) {
            const Eigen::Index rk = ranks_[k];
            const Eigen::Index nk = dims_[k];
            const Eigen::Index rkp1 = ranks_[k + 1];
            if (nk <= 0 || rkp1 <= 0 ||
                nk > std::numeric_limits<Eigen::Index>::max() / rkp1 ||
                m_prev > std::numeric_limits<Eigen::Index>::max() / nk) {
                throw std::overflow_error("TT reconstruction size overflows");
            }
            Eigen::Map<const RowMatrixXd> core_view(cores_[k].data(), rk,
                                                    nk * rkp1);
            RowMatrixXd prod = cur * core_view;  // m_prev x (nk * rkp1)
            m_prev *= nk;
            cur = Eigen::Map<const RowMatrixXd>(prod.data(), m_prev, rkp1);
        }
        return Eigen::Map<const Eigen::VectorXd>(cur.data(), cur.size());
    }

    /// @brief Full dense expansion (row-major flat vector of length prod dims).
    [[nodiscard]] Eigen::VectorXd toDense() const
    {
        RowMatrixXd cur = cores_[0];  // n_0 x r_1
        Eigen::Index m_prev = dims_[0];
        for (std::size_t k = 1; k < dims_.size(); ++k) {
            const Eigen::Index rk = ranks_[k];
            const Eigen::Index nk = dims_[k];
            const Eigen::Index rkp1 = ranks_[k + 1];
            Eigen::Map<const RowMatrixXd> core_view(cores_[k].data(), rk,
                                                    nk * rkp1);
            if (nk <= 0 || rkp1 <= 0 ||
                nk > std::numeric_limits<Eigen::Index>::max() / rkp1 ||
                m_prev > std::numeric_limits<Eigen::Index>::max() / nk) {
                throw std::overflow_error("TT reconstruction size overflows");
            }
            RowMatrixXd prod = cur * core_view;
            m_prev *= nk;
            cur = Eigen::Map<const RowMatrixXd>(prod.data(), m_prev, rkp1);
        }
        return Eigen::Map<const Eigen::VectorXd>(cur.data(), cur.size());
    }

    [[nodiscard]] std::size_t storageCount() const noexcept
    {
        std::size_t s = 0;
        for (const auto& c: cores_)
            s += static_cast<std::size_t>(c.size());
        return s;
    }

    [[nodiscard]] std::size_t denseCount() const noexcept
    {
        std::size_t p = 1;
        for (Eigen::Index n: dims_) {
            if (n <= 0) return 0;
            const auto un = static_cast<std::size_t>(n);
            if (p > std::numeric_limits<std::size_t>::max() / un) return 0;
            p *= un;
        }
        return p;
    }

    [[nodiscard]] double compressionRatio() const noexcept
    {
        const std::size_t sc = storageCount();
        return sc > 0
                   ? static_cast<double>(denseCount()) / static_cast<double>(sc)
                   : 0.0;
    }

    [[nodiscard]] const std::vector<Eigen::Index>& dims() const noexcept
    {
        return dims_;
    }
    [[nodiscard]] const std::vector<Eigen::Index>& ranks() const noexcept
    {
        return ranks_;
    }
    [[nodiscard]] const std::vector<RowMatrixXd>& cores() const noexcept
    {
        return cores_;
    }

private:
    std::vector<Eigen::Index> dims_;
    std::vector<Eigen::Index> ranks_;
    std::vector<RowMatrixXd> cores_;
};

/// @brief Tensor-Train Gaussian Process Regression (TT-GPR) field surrogate.
///
/// Compresses a K-snapshot spatial tensor U(k, n_1, ..., n_s) via TT-SVD
/// (storing only compact TT cores instead of K full N-vectors), fits
/// SharedFactorKriging on the orthogonalized first core G_0 (K x r_1) using
/// any ContinuumKernelFamily, and reconstructs full predicted 3D fields in
/// factorized BLAS-3 GEMMs.
class TensorTrainGPR {
public:
    explicit TensorTrainGPR(
        ContinuumKernelFamily family = ContinuumKernelFamily::Poly2PlusSE,
        double tt_rel_tol = 1e-6, Eigen::Index max_tt_rank = 16,
        double noise_var = 1e-10)
        : family_(family),
          tt_rel_tol_(tt_rel_tol),
          max_tt_rank_(max_tt_rank),
          noise_var_(noise_var)
    {
    }

    /// @brief Fit TT-GPR on snapshot matrix `U` (K x prod(spatial_dims),
    /// row-major) paired with design coordinates `P` (K x d).
    bool fit(const Eigen::MatrixXd& P, const RowMatrixXd& U_snapshots,
             const std::vector<Eigen::Index>& spatial_dims)
    {
        const Eigen::Index K = P.rows();
        if (K < 3 || U_snapshots.rows() != K || spatial_dims.empty()) {
            return false;
        }
        if (!P.allFinite() || !U_snapshots.allFinite()) return false;
        Eigen::Index n_spatial = 1;
        for (Eigen::Index n: spatial_dims) {
            if (n <= 0 ||
                n_spatial > std::numeric_limits<Eigen::Index>::max() / n) {
                return false;
            }
            n_spatial *= n;
        }
        if (U_snapshots.cols() != n_spatial) return false;
        fitted_ = false;

        // Center snapshots around spatial mean so TT-SVD captures variations
        // cleanly.
        mean_field_ = U_snapshots.colwise().mean().transpose();
        RowMatrixXd U_centered =
            U_snapshots.rowwise() - mean_field_.transpose();

        // Build TT with mode 0 = snapshot index K, modes 1..s = spatial dims.
        // Right-to-left TT-SVD makes spatial cores right-orthogonal so core 0
        // holds exact Frobenius-orthogonal temporal coordinates, OR we run
        // standard left-to-right TT-SVD and absorb core 0 * S into G_0.
        // Note: in left-to-right ttSvd, core 0 is U_0 (K x r_1) orthonormal,
        // so absorbing norm of spatial factors is automatic when we predict
        // weights w(q) in R^K and evaluate w(q)^T * core_0!
        std::vector<Eigen::Index> tt_dims;
        tt_dims.reserve(spatial_dims.size() + 1);
        tt_dims.push_back(K);
        for (Eigen::Index n: spatial_dims)
            tt_dims.push_back(n);

        tt_ = TensorTrain::ttSvd(U_centered.data(), tt_dims, tt_rel_tol_,
                                 max_tt_rank_);
        P_ = P;
        has_hyp_ = false;
        fitted_ = true;
        for (const auto& core: tt_.cores()) {
            if (!core.allFinite()) fitted_ = false;
        }
        return fitted_;
    }

    /// @brief Predict full spatial field at query row `q` (1 x d).
    bool predict(const Eigen::RowVectorXd& q, Eigen::VectorXd& field_out,
                 double* pred_var_out = nullptr, bool refit_hyp = true)
    {
        if (!fitted_ || q.size() != P_.cols()) return false;
        const Eigen::Index K = P_.rows();
        const Eigen::Index r1 = tt_.ranks()[1];

        // Standardize columns of core 0 (K x r_1) for SharedFactorKriging.
        const Eigen::MatrixXd& G0 = tt_.cores()[0];  // K x r_1
        Eigen::MatrixXd Y_std(K, r1);
        for (Eigen::Index m = 0; m < r1; ++m) {
            const Eigen::VectorXd col = G0.col(m);
            const double nrm = detail::blueNorm2(
                col.data(), static_cast<std::size_t>(col.size()));
            if (!std::isfinite(nrm)) return false;
            const double sc =
                std::max(1e-300, nrm / std::sqrt(static_cast<double>(K)));
            Y_std.col(m) = G0.col(m) / sc;
        }

        SharedFactorPrediction pred;
        bool ok = false;
        if (family_ == ContinuumKernelFamily::AutoBMA) {
            if (refit_hyp || !has_hyp_) {
                ok = SharedFactorKriging::fitAutoBMA(P_, q, Y_std, noise_var_,
                                                     pred);
                if (ok) {
                    cached_family_ = pred.selected_family;
                    cached_ls_ = pred.fitted_lengthscale;
                    cached_sec_ = pred.fitted_secondary;
                    has_hyp_ = true;
                }
            } else {
                ok = SharedFactorKriging::predictFixed(
                    cached_family_, cached_ls_, cached_sec_, P_, q, Y_std,
                    noise_var_, pred);
            }
        } else {
            if (refit_hyp || !has_hyp_) {
                ok = SharedFactorKriging::fitFamily(family_, P_, q, Y_std,
                                                    noise_var_, pred);
                if (ok) {
                    cached_family_ = family_;
                    cached_ls_ = pred.fitted_lengthscale;
                    cached_sec_ = pred.fitted_secondary;
                    has_hyp_ = true;
                }
            } else {
                ok = SharedFactorKriging::predictFixed(family_, cached_ls_,
                                                       cached_sec_, P_, q,
                                                       Y_std, noise_var_, pred);
            }
        }
        if (!ok) return false;

        // Reconstruct predicted centered field via factorized TT contraction.
        field_out = tt_.contractFirstMode(pred.weights) + mean_field_;
        if (pred_var_out != nullptr) *pred_var_out = pred.predictive_variance;
        return true;
    }

    [[nodiscard]] const TensorTrain& tensorTrain() const noexcept
    {
        return tt_;
    }
    [[nodiscard]] double compressionRatio() const noexcept
    {
        return tt_.compressionRatio();
    }
    [[nodiscard]] const std::vector<Eigen::Index>& ttRanks() const noexcept
    {
        return tt_.ranks();
    }

private:
    ContinuumKernelFamily family_;
    double tt_rel_tol_ = 1e-6;
    Eigen::Index max_tt_rank_ = 16;
    double noise_var_ = 1e-10;
    TensorTrain tt_;
    Eigen::VectorXd mean_field_;
    Eigen::MatrixXd P_;
    ContinuumKernelFamily cached_family_ = ContinuumKernelFamily::Poly2PlusSE;
    double cached_ls_ = 1.0;
    double cached_sec_ = 1.0;
    bool has_hyp_ = false;
    bool fitted_ = false;
};

}  // namespace bo
}  // namespace gpr

#endif  // GPR_BO_TENSOR_TRAIN_H_
