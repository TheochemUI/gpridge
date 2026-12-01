// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/LU>
#include <Eigen/SparseLU>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpr::quantum {
using SearchSparseMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

// Both backends factor the identical matrix. Sparse conversion retains every
// nonzero coefficient, including small entries and couplings outside a band.
// The backend parameter permits another general sparse LU implementation with
// the same compute/info/solve interface.
template <class SparseBackend = Eigen::SparseLU<SearchSparseMatrix>>
class SearchKktFactor {
    using M = Eigen::MatrixXd;
    using V = Eigen::VectorXd;
    M matrix_;
    SearchSparseMatrix sparse_;
    std::unique_ptr<SparseBackend> sparseFactor_;
    mutable Eigen::PartialPivLU<M> dense_;
    mutable bool denseReady_{};
    bool sparseEnabled_{}, sparseActive_{};
    double tolerance_{1e-8};
    std::size_t sparseFactorizations_{}, fallbacks_{};
    mutable std::size_t residualChecks_{};
    mutable double residualCheckSeconds_{};
    std::string fallbackReason_;
    void requireMatrix() const
    {
        if (matrix_.rows() == 0)
            throw std::logic_error(
                "A search matrix must be factored before solving");
    }
    void prepareDense() const
    {
        requireMatrix();
        if (!denseReady_) {
            dense_.compute(matrix_);
            denseReady_ = true;
        }
    }
    bool verified(const V& solution, const V& rhs) const
    {
        const auto begin = std::chrono::steady_clock::now();
        bool accepted = false;
        if (solution.size() == rhs.size() && solution.allFinite()) {
            const V residual = matrix_ * solution - rhs;
            accepted = residual.allFinite() &&
                       residual.stableNorm() <=
                           tolerance_ * std::max(1., rhs.stableNorm());
        }
        ++residualChecks_;
        residualCheckSeconds_ += std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - begin)
                                     .count();
        return accepted;
    }
    void fallback(const std::string& reason)
    {
        sparseActive_ = false;
        ++fallbacks_;
        fallbackReason_ = reason;
        prepareDense();
    }

public:
    explicit SearchKktFactor(bool sparseEnabled = false,
                             double tolerance = 1e-8)
        : sparseEnabled_(sparseEnabled)
    {
        setTolerance(tolerance);
    }
    void clear()
    {
        matrix_.resize(0, 0);
        sparse_.resize(0, 0);
        sparseFactor_.reset();
        denseReady_ = false;
        sparseActive_ = false;
        fallbackReason_.clear();
    }
    void setSparseEnabled(bool enabled)
    {
        if (enabled != sparseEnabled_) {
            clear();
            sparseEnabled_ = enabled;
        }
    }
    void setTolerance(double tolerance)
    {
        if (!(tolerance > 0) || !std::isfinite(tolerance))
            throw std::invalid_argument(
                "A positive finite search equation tolerance is required");
        tolerance_ = tolerance;
    }
    bool sparseEnabled() const noexcept
    {
        return sparseEnabled_;
    }
    bool usingSparse() const noexcept
    {
        return sparseActive_;
    }
    std::size_t sparseFactorizations() const noexcept
    {
        return sparseFactorizations_;
    }
    std::size_t denseFallbacks() const noexcept
    {
        return fallbacks_;
    }
    std::size_t residualChecks() const noexcept
    {
        return residualChecks_;
    }
    double residualCheckSeconds() const noexcept
    {
        return residualCheckSeconds_;
    }
    const std::string& fallbackReason() const noexcept
    {
        return fallbackReason_;
    }
    const M& matrix() const noexcept
    {
        return matrix_;
    }
    const SearchSparseMatrix& sparseMatrix() const noexcept
    {
        return sparse_;
    }
    const Eigen::PartialPivLU<M>& denseFactor() const
    {
        prepareDense();
        return dense_;
    }
    void compute(M matrix)
    {
        if (matrix.rows() == 0 || matrix.rows() != matrix.cols() ||
            !matrix.allFinite())
            throw std::invalid_argument(
                "A finite nonempty square search matrix is required");
        clear();
        matrix_ = std::move(matrix);
        if (!sparseEnabled_) {
            prepareDense();
            return;
        }
        if (matrix_.rows() > std::numeric_limits<int>::max()) {
            fallback("Search matrix exceeds sparse index capacity");
            return;
        }
        std::vector<Eigen::Triplet<double, int>> entries;
        for (Eigen::Index column = 0; column < matrix_.cols(); ++column)
            for (Eigen::Index row = 0; row < matrix_.rows(); ++row)
                if (matrix_(row, column) != 0.)
                    entries.emplace_back(static_cast<int>(row),
                                         static_cast<int>(column),
                                         matrix_(row, column));
        sparse_.resize(matrix_.rows(), matrix_.cols());
        sparse_.setFromTriplets(entries.begin(), entries.end());
        sparse_.makeCompressed();
        sparseFactor_ = std::make_unique<SparseBackend>();
        sparseFactor_->compute(sparse_);
        ++sparseFactorizations_;
        if (sparseFactor_->info() != Eigen::Success) {
            fallback("Sparse search factorization failed");
            return;
        }
        sparseActive_ = true;
    }
    V solve(const V& rhs)
    {
        requireMatrix();
        if (rhs.size() != matrix_.rows() || !rhs.allFinite())
            throw std::invalid_argument(
                "A finite matching search right-hand side is required");
        if (sparseActive_) {
            V result = sparseFactor_->solve(rhs);
            if (sparseFactor_->info() == Eigen::Success &&
                verified(result, rhs))
                return result;
            fallback(
                "Sparse search solution failed its original-matrix residual");
        }
        prepareDense();
        V result = dense_.solve(rhs);
        if (sparseEnabled_ && !verified(result, rhs))
            throw std::runtime_error(
                "Dense search fallback failed its original-matrix residual");
        return result;
    }
};
}  // namespace gpr::quantum
