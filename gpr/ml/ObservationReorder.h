// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// Spatial reordering of GP observations for cache-friendly kernel evaluation.
// Sorts observations by distance to the centroid, making the covariance
// matrix approximately banded for the squared exponential kernel.

#ifndef GPR_ML_OBSERVATIONREORDER_H_
#define GPR_ML_OBSERVATIONREORDER_H_

#include <algorithm>
#include <numeric>
#include <vector>

#include "../../backend/Macros.h"

namespace gpr {

// Compute a permutation that reorders n_obs observation blocks (each of size
// block_size) by the Euclidean distance of each observation's coordinates
// from the centroid. This makes K approximately banded: nearby observations
// (small kernel distance) are adjacent in the matrix.
//
// R_matrix: (n_obs * block_size) x D assembled coordinate matrix
// R_indices: derivative dimension indices (block_size entries per obs)
// Returns: permutation vector p such that R_matrix[p[i]*bs : (p[i]+1)*bs, :]
//          is the reordered matrix.
// Minimum observations before reordering is applied. Below this,
// the cache benefit is negligible and the FP reordering risk is not
// worth it.
constexpr int REORDER_MIN_OBS = 10;

// Map a D-dimensional point to a 1D Hilbert curve index.
// Uses a simplified bit-interleaving (Morton/Z-order) approximation
// that captures spatial locality without the full Hilbert rotation
// logic. For GP kernel matrices, Z-order gives nearly identical
// cache behavior to true Hilbert curves.
inline uint64_t mortonIndex(const Eigen::RowVectorXd& point,
                            const Eigen::RowVectorXd& lo,
                            const Eigen::RowVectorXd& range,
                            int bits_per_dim = 16)
{
    int D = static_cast<int>(point.size());
    // Quantize each coordinate to [0, 2^bits_per_dim)
    std::vector<uint32_t> coords(D);
    uint32_t max_val = (1u << bits_per_dim) - 1;
    for (int d = 0; d < D; ++d) {
        double frac = (range(d) > 1e-30)
                          ? (point(d) - lo(d)) / range(d)
                          : 0.5;
        frac = std::max(0.0, std::min(1.0, frac));
        coords[d] = static_cast<uint32_t>(frac * max_val);
    }

    // Bit-interleave: take bit b from each dimension in turn
    uint64_t index = 0;
    for (int b = bits_per_dim - 1; b >= 0; --b) {
        for (int d = 0; d < D && d < 4; ++d) {
            index <<= 1;
            index |= ((coords[d] >> b) & 1u);
        }
    }
    return index;
}

inline std::vector<int> spatialReorderPermutation(
    const EigenMatrix& R_matrix, const Eigen::VectorXd& R_indices)
{
    // Determine block size
    int block_size = 1;
    if (R_indices.size() > 1) {
        double first = R_indices(0);
        for (Eigen::Index i = 1; i < R_indices.size(); ++i) {
            if (R_indices(i) == first)
                ++block_size;
            else
                break;
        }
    }

    int n_obs = static_cast<int>(R_matrix.rows()) / block_size;
    if (n_obs <= REORDER_MIN_OBS) {
        // Below threshold: return identity permutation
        std::vector<int> id(n_obs);
        std::iota(id.begin(), id.end(), 0);
        return id;
    }

    int D = static_cast<int>(R_matrix.cols());

    // Extract representative coordinate per observation (energy row)
    EigenMatrix coords(n_obs, D);
    for (int i = 0; i < n_obs; ++i)
        coords.row(i) = R_matrix.row(i * block_size);

    // Bounding box
    Eigen::RowVectorXd lo = coords.colwise().minCoeff();
    Eigen::RowVectorXd hi = coords.colwise().maxCoeff();
    Eigen::RowVectorXd range = hi - lo;

    // Compute Z-order (Morton) index for each observation
    std::vector<uint64_t> morton(n_obs);
    for (int i = 0; i < n_obs; ++i)
        morton[i] = mortonIndex(coords.row(i), lo, range);

    // Sort by Morton index
    std::vector<int> perm(n_obs);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(),
              [&](int a, int b) { return morton[a] < morton[b]; });

    return perm;
}

// Apply a block permutation to R_matrix and y (energy_and_gradient).
// Each observation is a contiguous block of block_size rows.
inline void applyBlockPermutation(
    const std::vector<int>& perm, int block_size,
    EigenMatrix& R_matrix, Eigen::VectorXd& R_indices,
    Eigen::VectorXd& y)
{
    int n_obs = static_cast<int>(perm.size());
    int D = static_cast<int>(R_matrix.cols());
    int n_total = n_obs * block_size;

    EigenMatrix R_new(n_total, D);
    Eigen::VectorXd ind_new(n_total);
    Eigen::VectorXd y_new(n_total);

    for (int i = 0; i < n_obs; ++i) {
        int src = perm[i] * block_size;
        int dst = i * block_size;
        R_new.block(dst, 0, block_size, D) =
            R_matrix.block(src, 0, block_size, D);
        ind_new.segment(dst, block_size) = R_indices.segment(src, block_size);
        y_new.segment(dst, block_size) = y.segment(src, block_size);
    }

    R_matrix = std::move(R_new);
    R_indices = std::move(ind_new);
    y = std::move(y_new);
}

}  // namespace gpr

#endif  // GPR_ML_OBSERVATIONREORDER_H_
