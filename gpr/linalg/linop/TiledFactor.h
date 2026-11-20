// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Right-looking panel Cholesky of an implicit symmetric operator. Panel k
// stores L[k:n, k:k+kb) on disk. The resident set is the current panel and
// one streamed previous panel, plus the kb by kb diagonal block. The packed
// factor n(n+1)/2 doubles is the logical size and is not allocated.
//
// The measured case that does not fit is a packed factor of 45 GiB, order
// about 1.1e5, whose factorization is about 4.5e14 floating-point operations.
// plan() reports that case. factor() is the same algorithm at sizes that fit.

#ifndef GPR_LINALG_LINOP_TILED_FACTOR_H_
#define GPR_LINALG_LINOP_TILED_FACTOR_H_

#include <cstdint>
#include <filesystem>
#include <vector>

#include "CovarianceSolver.h"

namespace gpr::linalg::linop {

/// Bytes one trailing panel may occupy before the column count is reduced.
/// The resident set is two such panels.
inline constexpr std::uint64_t kDefaultPanelBytes = 1ull << 20;

struct TiledFactorPlan {
    Eigen::Index order = 0;
    Eigen::Index panel = 0;
    std::uint64_t logical_packed_bytes = 0;
    std::uint64_t resident_bytes = 0;
};

/// Column count whose trailing panel of `order` rows fits in `panel_bytes`.
/// One column is the minimum, so a budget below one column still factors.
[[nodiscard]] TiledFactorPlan planTiledFactor(Eigen::Index order,
                                              std::uint64_t panel_bytes);

class TiledCholeskyFactor final : public CovarianceSolver {
public:
    TiledCholeskyFactor() = default;
    ~TiledCholeskyFactor() override;

    TiledCholeskyFactor(const TiledCholeskyFactor&) = delete;
    TiledCholeskyFactor& operator=(const TiledCholeskyFactor&) = delete;

    /// Factor `op` into `directory`, which this object removes. False when a
    /// panel is not positive definite.
    [[nodiscard]] bool factor(const SymmetricOperator& op,
                              std::uint64_t panel_bytes,
                              const std::filesystem::path& directory);

    /// Store an already computed lower factor as one panel. Solves of that
    /// panel use the training triangular substitution, so a factor adopted
    /// from the equilibrated Cholesky matches the in-core solve.
    [[nodiscard]] bool adoptLower(const Eigen::MatrixXd& lower,
                                  const std::filesystem::path& directory);

    [[nodiscard]] Eigen::Index order() const override;
    [[nodiscard]] Eigen::VectorXd solve(
        const Eigen::VectorXd& y) const override;
    [[nodiscard]] double logDeterminant() const override;
    [[nodiscard]] double inverseQuadratic(
        const Eigen::VectorXd& y) const override;
    [[nodiscard]] Eigen::VectorXd quadraticDiagonal(
        const EigenMatrix& B) const override;

    [[nodiscard]] const TiledFactorPlan& plan() const noexcept
    {
        return plan_;
    }
    [[nodiscard]] std::uint64_t residentHighWater() const noexcept
    {
        return resident_high_water_;
    }
    [[nodiscard]] bool factored() const noexcept
    {
        return factored_;
    }

private:
    struct Panel {
        Eigen::Index start = 0;
        Eigen::Index width = 0;
        std::filesystem::path path;
    };

    [[nodiscard]] Eigen::MatrixXd readRows(const Panel& panel,
                                           Eigen::Index begin,
                                           Eigen::Index end) const;
    void writePanel(const Panel& panel, const Eigen::MatrixXd& values) const;
    [[nodiscard]] Eigen::MatrixXd solveColumns(const Eigen::MatrixXd& B) const;

    TiledFactorPlan plan_;
    std::filesystem::path directory_;
    std::vector<Panel> panels_;
    double log_determinant_ = 0.0;
    std::uint64_t resident_high_water_ = 0;
    bool factored_ = false;
    bool owns_directory_ = false;
    // The panel is the training factor, not a raw LLT of an operator tile.
    bool training_factor_ = false;
};

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_TILED_FACTOR_H_
