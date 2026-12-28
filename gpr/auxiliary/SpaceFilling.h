// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/**
 * @file SpaceFilling.h
 * @brief Space-filling curve utilities for cache-optimal atom ordering.
 *
 * Implements Morton (Z-order) and Hilbert curve indexing for 3D points.
 * Hilbert curves have better locality than Morton curves at octant boundaries.
 *
 * Two-step approach: Coordinates -> Morton -> Hilbert
 * - Morton via pdep (BMI2) or bit interleaving
 * - Morton->Hilbert via 96-byte LUT (2.5x faster than Skilling algorithm)
 *
 * @note Cache locality benefit requires PHYSICAL data reordering, not just
 * iteration permutation. Permuting iteration indices while keeping data in
 * original order causes cache misses due to indirection. To get speedup:
 * 1. Compute hilbert_permutation for atom coordinates
 * 2. Physically reorder position/type arrays by permutation
 * 3. Iterate in natural order over reordered data
 *
 * Reference: https://threadlocalmutex.com/?p=149
 */

#ifndef GPR_AUXILIARY_SPACEFILLING_H_
#define GPR_AUXILIARY_SPACEFILLING_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef __BMI2__
#include <immintrin.h>
#endif

namespace gpr {
namespace sfc {

/**
 * @brief Compute 3D Morton (Z-order) index from integer coordinates.
 *
 * Morton index interleaves bits: xyz -> ...z2y2x2z1y1x1z0y0x0
 * Uses pdep intrinsic on BMI2-capable CPUs, otherwise bit manipulation.
 *
 * @param x X coordinate (0 to 2^bits - 1)
 * @param y Y coordinate (0 to 2^bits - 1)
 * @param z Z coordinate (0 to 2^bits - 1)
 * @return Morton index
 */
inline uint32_t morton_3d(uint32_t x, uint32_t y, uint32_t z)
{
#ifdef __BMI2__
    return static_cast<uint32_t>(_pdep_u32(x, 0x09249249u) |
                                 _pdep_u32(y, 0x12492492u) |
                                 _pdep_u32(z, 0x24924924u));
#else
    auto spread = [](uint32_t v) -> uint32_t {
        v = (v | (v << 16)) & 0x030000FFu;
        v = (v | (v << 8)) & 0x0300F00Fu;
        v = (v | (v << 4)) & 0x030C30C3u;
        v = (v | (v << 2)) & 0x09249249u;
        return v;
    };
    return spread(x) | (spread(y) << 1) | (spread(z) << 2);
#endif
}

/**
 * @brief 96-byte LUT for Morton->Hilbert conversion.
 *
 * 12 transform states x 8 octants = 96 entries.
 * Upper bits encode next transform state, lower 3 bits encode Hilbert
 * sub-index.
 */
// clang-format off
inline constexpr uint8_t MORTON_TO_HILBERT_LUT[96] = {
    48, 33, 27, 34, 47, 78, 28, 77,  // transform 0
    66, 29, 51, 52, 65, 30, 72, 63,  // transform 1
    76, 95, 75, 24, 53, 54, 82, 81,  // transform 2
    18,  3, 17, 80, 61,  4, 62, 15,  // transform 3
     0, 59, 71, 60, 49, 50, 86, 85,  // transform 4
    84, 83,  5, 90, 79, 56,  6, 89,  // transform 5
    32, 23,  1, 94, 11, 12,  2, 93,  // transform 6
    42, 41, 13, 14, 35, 88, 36, 31,  // transform 7
    92, 37, 87, 38, 91, 74,  8, 73,  // transform 8
    46, 45,  9, 10,  7, 20, 64, 19,  // transform 9
    70, 25, 39, 16, 69, 26, 44, 43,  // transform 10
    22, 55, 21, 68, 57, 40, 58, 67,  // transform 11
};
// clang-format on

/**
 * @brief Check the grid resolution for a 3D Hilbert index.
 *
 * @param bits Number of bits per axis, from 1 to 10 inclusive.
 * @throws std::invalid_argument If bits is outside this range.
 */
inline void require_hilbert_bits(uint32_t bits)
{
    if (bits == 0 || bits > 10)
        throw std::invalid_argument(
            "Hilbert bits per axis must be between 1 and 10");
}

/**
 * @brief Convert a 3D Morton index to a Hilbert index.
 *
 * @param morton Z-order index. The conversion reads one three-bit group per level,
 * starting with the most significant group of the selected grid.
 * @param bits Number of bits per axis, from 1 to 10 inclusive.
 * @return The Hilbert index of the same grid point.
 * @throws std::invalid_argument If bits is outside this range.
 */
inline uint32_t morton_to_hilbert_3d(uint32_t morton, uint32_t bits)
{
    require_hilbert_bits(bits);
    uint32_t transform = 0;
    uint32_t hilbert = 0;
    for (int32_t i = 3 * static_cast<int32_t>(bits - 1); i >= 0; i -= 3) {
        uint32_t idx = transform | ((morton >> i) & 7u);
        transform = MORTON_TO_HILBERT_LUT[idx];
        hilbert = (hilbert << 3) | (transform & 7u);
        transform &= ~7u;  // Clear lower 3 bits, keep transform state
    }
    return hilbert;
}

/**
 * @brief Compute 3D Hilbert index from floating-point coordinates.
 *
 * @param x X coordinate
 * @param y Y coordinate
 * @param z Z coordinate
 * @param min_coord Minimum coordinate value (for normalization)
 * @param scale Coordinate range (max - min, for normalization)
 * @param bits Precision bits per dimension (default 10, giving 1024 levels)
 * @return Hilbert index
 */
inline uint32_t hilbert_3d(double x, double y, double z, double min_coord,
                           double scale, uint32_t bits = 10)
{
    require_hilbert_bits(bits);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        !std::isfinite(min_coord) || !std::isfinite(scale))
        throw std::invalid_argument("Hilbert coordinates must be finite");
    // Normalize to [0, 1] then scale to integer grid
    const double inv_scale = (scale > 1e-12) ? 1.0 / scale : 1.0;
    const uint32_t grid_size = (1u << bits) - 1;

    auto to_grid = [=](double v) -> uint32_t {
        double normalized = (v - min_coord) * inv_scale;
        normalized = std::max(0.0, std::min(1.0, normalized));
        return static_cast<uint32_t>(normalized * grid_size);
    };

    uint32_t xi = to_grid(x);
    uint32_t yi = to_grid(y);
    uint32_t zi = to_grid(z);

    return morton_to_hilbert_3d(morton_3d(xi, yi, zi), bits);
}

/**
 * @brief Compute Hilbert-ordered permutation for a set of 3D points.
 *
 * Returns a permutation array such that iterating over atoms in
 * permutation order visits them in Hilbert curve order (spatially coherent).
 *
 * @param coords Pointer to xyz coordinates, packed as [x0,y0,z0,x1,y1,z1,...]
 * @param n_atoms Number of atoms
 * @param bits Hilbert precision (default 10)
 * @return Permutation array where perm[i] is the original index of the i-th
 *         atom in Hilbert order
 */
inline std::vector<size_t> hilbert_permutation(const double* coords,
                                               size_t n_atoms,
                                               uint32_t bits = 10)
{
    if (n_atoms == 0) {
        return {};
    }
    if (coords == nullptr)
        throw std::invalid_argument("Hilbert permutation requires coordinates");

    // Find bounding box
    double min_x = coords[0], max_x = coords[0];
    double min_y = coords[1], max_y = coords[1];
    double min_z = coords[2], max_z = coords[2];

    for (size_t i = 1; i < n_atoms; ++i) {
        double x = coords[i * 3];
        double y = coords[i * 3 + 1];
        double z = coords[i * 3 + 2];
        min_x = std::min(min_x, x);
        max_x = std::max(max_x, x);
        min_y = std::min(min_y, y);
        max_y = std::max(max_y, y);
        min_z = std::min(min_z, z);
        max_z = std::max(max_z, z);
    }

    // Use max dimension for uniform scaling
    double scale =
        std::max({max_x - min_x, max_y - min_y, max_z - min_z, 1e-12});
    double min_coord = std::min({min_x, min_y, min_z});

    // Compute Hilbert indices
    std::vector<std::pair<uint32_t, size_t>> indexed(n_atoms);
    for (size_t i = 0; i < n_atoms; ++i) {
        double x = coords[i * 3];
        double y = coords[i * 3 + 1];
        double z = coords[i * 3 + 2];
        indexed[i] = {hilbert_3d(x, y, z, min_coord, scale, bits), i};
    }

    // Sort by Hilbert index
    std::sort(indexed.begin(), indexed.end());

    // Extract permutation
    std::vector<size_t> perm(n_atoms);
    for (size_t i = 0; i < n_atoms; ++i) {
        perm[i] = indexed[i].second;
    }
    return perm;
}

}  // namespace sfc
}  // namespace gpr

#endif  // GPR_AUXILIARY_SPACEFILLING_H_
