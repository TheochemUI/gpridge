// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * Distance.h
 *
 *  Created on: 30 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_DISTANCE_H_
#define GPR_DISTANCE_H_

#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace aux {

double calculate_aligned_rmsd(const gpr::Coord& P, const gpr::Coord& Q);

struct AtomSignature {
    gpr::Index_t original_index;
    gpr::Index_t type;
    std::vector<double> signature_vec;

    // Comparison operator for sorting
    bool operator<(const AtomSignature& other) const
    {
        if (type != other.type) {
            return type < other.type;
        }
        // Lexicographical comparison of the signature vectors
        return signature_vec < other.signature_vec;
    }
};

std::pair<gpr::Coord, gpr::FieldMatrixIdx> get_canonical_configuration(
    const gpr::Coord& x_in, const gpr::FieldMatrixIdx& types_in);

/**
 * @brief Solves the assignment problem using the Hungarian algorithm.
 *
 * Given a cost matrix, this function finds the minimum cost assignment of
 * workers to jobs, which is equivalent to finding the minimum total distance
 * when pairing atoms of the same type.
 *
 * @param cost_matrix A square matrix where cost_matrix(i, j) is the cost of
 * assigning worker i to job j.
 * @return The minimum total cost of the optimal assignment.
 */
double solve_assignment_problem(const Eigen::MatrixXd& cost_matrix);

#ifdef USE_HIGHS
/**
 * @brief Solves the assignment problem using HIGHS defaults.
 *
 * Basically similar to the one above
 *
 * @param cost_matrix A square matrix where cost_matrix(i, j) is the cost of
 * assigning worker i to job j.
 * @return The minimum total cost of the optimal assignment.
 */
double solve_assignment_problem_highs(const Eigen::MatrixXd& cost_matrix);
#endif

/**
 * @brief Methods to calculate distances between atoms.
 */
/**
 * @brief Cache for raw inverse interatomic distances.
 *
 * During hyperparameter optimization, atomic positions are fixed while
 * lengthscales change every iteration.  This cache stores the position-
 * dependent 1/r_ij values so that dist_at() only needs to recompute the
 * lengthscale-weighted sum on subsequent calls.
 *
 * Cache layout:
 *   invr_x1[pair_idx][n] = 1/r_ij for configuration n in x1
 *   invr_x2[pair_idx][m] = 1/r_ij for configuration m in x2
 *   pair_types[pair_idx] = pairtype index for this atom pair
 *
 * Moving-moving pairs come first (triangular: j < i), then moving-frozen.
 */
struct InverseDistanceCache {
    std::vector<std::vector<double>> invr_x1;  // [pair][n]
    std::vector<std::vector<double>> invr_x2;  // [pair][m]
    std::vector<gpr::Index_t> pair_types;
    Eigen::Index n1 = 0, n2 = 0;
    Eigen::Index n_mov = 0, n_fro = 0;
    bool valid = false;

    void clear()
    {
        invr_x1.clear();
        invr_x2.clear();
        pair_types.clear();
        n1 = n2 = n_mov = n_fro = 0;
        valid = false;
    }
};

/**
 * @brief Methods to calculate distances between atoms.
 */
class Distance {
public:
    Distance();
    virtual ~Distance();

    /**
     * @brief Give the maximum difference in the logarithmic inter-atomic
     *        distances between atomic configurations C and C'.
     *
     * dist(C,C') = MAX_ij{|log(r_ij')-log(r_ij)|} = MAX_ij{|log(r_ij'/r_ij)|},
     * where r_ij and r_ij' are the distances between atoms i and j in
     * configurations C and C', respectively.
     *
     * The input vectors x1 and x2 are assumed to be row vectors including the
     * gpr::Coordinates of the moving atoms: [x_1,y_1,z_1,x_2,y_2,z_2,...].
     *
     * @param x1 gpr::Coordinates of the moving atoms in configurations C (n1 x
     * 3*N_mov)
     * @param x2 gpr::Coordinates of the moving atoms in configurations C' (n2 x
     * 3*N_mov)
     * @param conf_info Structure array including information about the
     * configurations necessary for the GP model
     *                  - conf_info.conf_fro: gpr::Coordinates of active frozen
     * atoms (N_fro x 3)
     *                  - conf_info.atomtype_mov: atomtype indices for moving
     * atoms (1 x N_mov)
     *                  - conf_info.atomtype_fro: pairtype indices for active
     * frozen atoms (1 x N_fro)
     *                  - conf_info.pairtype: pairtype indices for pairs of
     * atomtypes (n_at x n_at)
     *                  - conf_info.n_pt: number of active pairtypes
     *
     * @param dist Matrix including the "distances" from configurations C to
     * configurations C' (n1 x n2)
     */
    void dist_max1Dlog(const gpr::Coord& x1, const gpr::Coord& x2,
                       const gpr::AtomsConfiguration& conf_info,
                       gpr::FieldMatrixd& dist);

    void dist_rmsd(const gpr::Coord& x1, const gpr::Coord& x2,
                   const gpr::AtomsConfiguration& conf_info,
                   gpr::FieldMatrixd& dist);

    /**
     * @brief Give the distance between two atomic configurations as defined
     * in the special GPstuff covariance function 'gpcf_matern32at'.
     *
     * The distance between configurations C and C' is based on the changes
     * of the inter-atomic distances:
     *
     * dist(C,C') = sqrt(SUM_ij{[(1/r_ij-1/r_ij')/l_ij]^2}), where r_ij and
     * r_ij' are the distances between atoms i and j in configurations C and
     * C', respectively, and l_ij is the lengthscale of the corresponding
     * atom pair type.
     *
     * The input vectors x1 and x2 are assumed to be row vectors including
     * the gpr::Coordinates of the moving atoms:
     * [x_1,y_1,z_1,x_2,y_2,z_2,...].
     *
     * The parameter 'conf_info' is a structure array including necessary
     * information about the configurations: conf_info.conf_fro:
     * gpr::Coordinates of active frozen atoms (N_fro x 3)
     * conf_info.atomtype_mov: atomtype indices for moving atoms (1 x N_mov)
     * conf_info.atomtype_fro: atomtype indices for active frozen atoms (1 x
     * N_fro) Atomtypes must be indexed as 1,2,...,n_at (may include also
     * inactive atomtypes). conf_info.pairtype: pairtype indices for pairs
     * of atomtypes (n_at x n_at) conf_info.n_pt: number of active pairtypes
     * Active pairtypes are indexed as 0,1,2,...,n_pt-1. Inactive pairtypes
     * are given index -1.
     *
     * @param x1           gpr::Coordinates of the moving atoms in
     * configurations C (n1 x 3*N_mov)
     * @param x2           gpr::Coordinates of the moving atoms in
     * configurations C' (n2 x 3*N_mov)
     * @param conf_info    structure array including information about the
     * configurations necessary for the GP model
     * @param lengthscale  lengthscales for different atom pair types (1 x
     * n_pt)
     * @param dist         matrix including the distances between
     * configurations C and C' (n1 x n2)
     *
     * @note x2-dependent inverse distances are pre-computed before the x1
     *       loop to avoid redundant coordinate extractions.  Frozen atom
     *       positions are cached outside the (n, m) inner loops.  The final
     *       element-wise sqrt uses a vectorised Eigen ArrayXd map.
     */
    void dist_at(const gpr::Coord& x1, const gpr::Coord& x2,
                 const gpr::AtomsConfiguration& conf_info,
                 const gpr::FieldMatrixd& lengthscale, gpr::FieldMatrixd& dist);

    /**
     * @brief Similar to \e dist_at but calculates vector of distances for every
     *        pair of moving and frozen atoms.
     *
     * @note Same pre-computation optimisations as dist_at: x2 inverse
     *       distances are computed once per atom pair, frozen positions
     *       are cached outside inner loops.
     *
     * @param x1
     * @param x2
     * @param conf_info
     * @param lengthscale
     * @param dist
     */
    void dist_at_vec(const gpr::Coord& x1, const gpr::Coord& x2,
                     const gpr::AtomsConfiguration& conf_info,
                     const gpr::FieldMatrixd& lengthscale,
                     std::vector<gpr::FieldMatrixd>& dist);

    /**
     * @brief Give the distance from each moving atom to its nearest neighbour
     *        atom in configuration C.
     *
     * The input vectors in x are assumed to be row vectors including the
     * gpr::Coordinates of the moving atoms: [x_1,y_1,z_1,x_2,y_2,z_2,...].
     *
     * @param x            gpr::Coordinates of the moving atoms in
     * configurations C (n x 3*N_mov)
     * @param conf_info    structure array including information about the
     * configurations necessary for the GP model
     *                      - conf_info.conf_fro: gpr::Coordinates of active
     * frozen atoms (N_fro x 3)
     *                      - conf_info.atomtype_mov: atomtype indices for
     * moving atoms (1 x N_mov)
     *                      - conf_info.atomtype_fro: pairtype indices for
     * active frozen atoms (1 x N_fro)
     *                      - conf_info.pairtype: pairtype indices for pairs of
     * atomtypes (n_at x n_at)
     *                      - conf_info.n_pt: number of active pairtypes
     *
     * @param dist         matrix including the minimum interatomic distances
     * for each moving atom in configurations C (n x N_mov)
     */
    void mindist_interatomic(const gpr::Coord& x,
                             const gpr::AtomsConfiguration& conf_info,
                             gpr::FieldMatrixd& dist);

    /**
     * @brief Calculates the Earth Mover's Distance between sets of
     * configurations.
     *
     * This method is fully permutation-invariant without needing a
     * canonicalization step. It solves the assignment problem for each atom
     * type to find the minimum "work" required to transform one configuration
     * into another.
     */
    void dist_emd(const gpr::Coord& x1, const gpr::Coord& x2,
                  const gpr::AtomsConfiguration& conf_info,
                  gpr::FieldMatrixd& dist);

    /**
     * @brief Pre-compute and cache raw inverse distances for given positions.
     *
     * Call this once when positions are set (before an optimization loop).
     * Subsequent calls to dist_at_cached() will reuse the cached 1/r values
     * and only apply the lengthscale weighting.
     */
    void cacheInverseDistances(const gpr::Coord& x1, const gpr::Coord& x2,
                               const gpr::AtomsConfiguration& conf_info);

    /**
     * @brief Compute dist_at using cached inverse distances.
     *
     * Requires a prior call to cacheInverseDistances() with the same
     * positions.  Only recomputes the lengthscale-weighted sum.
     * Falls back to dist_at() if cache is invalid.
     */
    void dist_at_cached(const gpr::Coord& x1, const gpr::Coord& x2,
                        const gpr::AtomsConfiguration& conf_info,
                        const gpr::FieldMatrixd& lengthscale,
                        gpr::FieldMatrixd& dist);

    /**
     * @brief Like dist_at_cached but returns SQUARED distances (skips final sqrt).
     *
     * Use with se_kernel_exp_truncate_sq to avoid the sqrt + square roundtrip.
     */
    void dist_at_cached_sq(const gpr::Coord& x1, const gpr::Coord& x2,
                           const gpr::AtomsConfiguration& conf_info,
                           const gpr::FieldMatrixd& lengthscale,
                           gpr::FieldMatrixd& dist_sq);

    /**
     * @brief Like dist_at_cached_sq but reads a contiguous (r1_count, r2_count)
     *        sub-block out of the cached full-N inverse-distance vectors at
     *        offsets (r1_offset, r2_offset).
     *
     * Caller is responsible for the slice being valid: r1_offset + r1_count
     * <= cache.n1, r2_offset + r2_count <= cache.n2, and the cache must
     * have been populated via cacheInverseDistances() with the same
     * full-N x1 / x2 the slice is taken from. Falls back to dist_at on a
     * cached x1 / x2 sub-slice when the cache is invalid (NOT to
     * dist_at on the full input -- the slice indices uniquely identify
     * the wanted block).
     *
     * Returns squared distances (skip the final sqrt) so the caller can
     * compose with se_kernel_exp_truncate_sq without the
     * sqrt+square round-trip.
     */
    void dist_at_cached_sq_slice(Eigen::Index r1_offset, Eigen::Index r1_count,
                                 Eigen::Index r2_offset, Eigen::Index r2_count,
                                 const gpr::FieldMatrixd& lengthscale,
                                 gpr::FieldMatrixd& dist_sq) const;

    bool hasCachedDistances() const { return cache_.valid; }
    void clearCache() { cache_.clear(); }

private:
    InverseDistanceCache cache_;
};

} /* namespace aux */

#endif /* GPR_DISTANCE_H_ */
