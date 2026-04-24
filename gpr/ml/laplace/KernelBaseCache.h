// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_ML_LAPLACE_KERNEL_BASE_CACHE_H_
#define GPR_ML_LAPLACE_KERNEL_BASE_CACHE_H_

#include <Eigen/Dense>
#include <optional>
#include <vector>

#include "../../../data_types/EigenHelpers.h"

namespace gpr {
class GaussianProcessRegression;  // fwd
}

namespace gpr {
namespace laplace {

/// Exploits the kernel factorisation
///
///     K(magn, ls, noise) = magn * K_base(ls) + noise * I_lik
///
/// where K_base is the normalised SexpAt kernel with magn=1 and noise=0.
/// For a CCD grid of K=43 points in theta = (magn, ls_1..ls_nls, noise),
/// only the (ls_1..ls_nls) subspace is perturbed in 6 axis points and
/// 2^nls factorial-corner patterns -- there are
///
///     n_unique = 1 + 2 * nls + 2^nls
///
/// distinct ls patterns, and for each pattern K_base(ls) is the same
/// across all (magn, noise) variations at that pattern.
///
/// This cache memoises K_base(ls_i) * v for a fixed v (typically
/// alpha_star from MapAnchor). Populate once per outer dimer iteration
/// when R or theta_star changes; all K predict calls within that outer
/// iter hit the cache for the K_base * alpha_star matvec.
///
/// Usage:
///
///   KernelBaseCache cache;
///   cache.reset(grid, nls);            // called once per ensureLaplaceFit
///   for each predict:
///       for k = 0..K-1:
///           auto base_matvec = cache.getOrCompute(k, gpr, alpha_star);
///           Kalpha_k = grid[k].magn * base_matvec + grid[k].noise * alpha_star;
///           ...
class KernelBaseCache {
public:
    /// Describes a single grid point's (magn, ls_pattern_idx, noise).
    /// ls_pattern_idx is an index into the unique-ls-pattern table; grid
    /// points sharing the same pattern reuse the same cached matvec.
    struct GridPointDescriptor {
        double magn{1.0};    // linear magn, exp(theta(0))
        double noise{0.0};   // linear noise, exp(theta(end))
        int ls_pattern_idx{0};
    };

    /// Clear + reallocate for a new grid. The caller supplies the grid in
    /// theta-space (log-coordinates) and nls; this class classifies each
    /// grid point by its ls sub-vector and builds the pattern index.
    void reset(const std::vector<Eigen::VectorXd>& theta_grid, int nls);

    /// Return a descriptor for grid point k (into theta_grid passed to reset).
    const GridPointDescriptor& at(std::size_t k) const { return descriptors_[k]; }

    /// Return K_base(ls_pattern_idx) * v. If cached, O(1); otherwise
    /// assembles K_base at the pattern's ls and does a single matvec,
    /// O(N^2) work, and caches the result.
    ///
    /// Precondition: `gpr` is in a usable state (R_matrix, R_indices set);
    /// `v.size() == R_matrix.rows()`. The GPR's current kernel state is
    /// NOT required to be theta_k -- this method sets its own kernel
    /// state to K_base(ls_pattern) internally (magn=1, noise=0) and
    /// restores via ScopedKernelState.
    const Eigen::VectorXd& getOrCompute(std::size_t k,
                                        GaussianProcessRegression& gpr,
                                        const Eigen::VectorXd& v);

    /// Number of cached patterns (0 until reset).
    std::size_t numPatterns() const noexcept { return pattern_ls_.size(); }

    /// Reset all pattern cached matvecs (keeps descriptors, forces
    /// recompute on next getOrCompute). Call when alpha_star changes
    /// (new outer dimer iter).
    void invalidateMatvecs();

private:
    // Parallel arrays, indexed by unique ls pattern.
    std::vector<Eigen::VectorXd> pattern_ls_;                 // ls vector per pattern
    std::vector<std::optional<Eigen::VectorXd>> pattern_Kv_;  // cached K_base(ls) * v

    std::vector<GridPointDescriptor> descriptors_;  // one per theta_grid entry
};

}  // namespace laplace
}  // namespace gpr

#endif  // GPR_ML_LAPLACE_KERNEL_BASE_CACHE_H_
