// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

#include <cstdint>
#include <vector>

#include "../../data_types/Coord.h"
#include "../../data_types/Field.h"
#include "../../structures/Structures.h"

namespace gpr::geometry {
class PairBox;
}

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

/**
 * @brief Like solve_assignment_problem, but returns the optimal assignment.
 *
 * @param cost_matrix A square matrix where cost_matrix(i, j) is the cost of
 * assigning worker i to job j.
 * @return result[i] = column (job) assigned to row (worker) i. Empty on an
 * empty or non-square / non-finite cost matrix.
 */
std::vector<int> solve_assignment_indices(const Eigen::MatrixXd& cost_matrix);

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
 * @brief Cache for raw inverse interatomic distances.
 *
 * During hyperparameter optimization, the geometry is fixed while
 * length scales change every iteration.  This cache stores the
 * geometry-dependent 1/r_ij values so that dist_at() only needs to
 * recompute the length-scale-weighted sum on subsequent calls.
 * The geometry is the moving coordinates, the cell, the frozen
 * positions, the atom types, and the pair-type map.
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
    // Moving coordinates, the cell, and the frozen geometry the inverse
    // distances were built from. Moving-frozen 1/r and the stored pair-type
    // index both depend on frozen positions, atom types, and the pair-type
    // map. Row counts, moving coordinates, and the cell alone do not
    // establish that a cached entry describes the geometry being asked about.
    gpr::Coord x1_cached;
    gpr::Coord x2_cached;
    gpr::Coord frozen_positions;
    gpr::FieldMatrixIdx moving_types;
    gpr::FieldMatrixIdx frozen_types;
    gpr::FieldMatrixi pairtype_map;
    double cell_cached[9] = {0., 0., 0., 0., 0., 0., 0., 0., 0.};
    Eigen::Index n1 = 0, n2 = 0;
    Eigen::Index n_mov = 0, n_fro = 0;
    gpr::Index_t n_pt = 0;
    bool valid = false;

    void clear()
    {
        invr_x1.clear();
        invr_x2.clear();
        pair_types.clear();
        x1_cached.resize(0, 0);
        x2_cached.resize(0, 0);
        frozen_positions.resize(0, 0);
        moving_types.resize(0, 0);
        frozen_types.resize(0, 0);
        pairtype_map.resize(0, 0);
        for (int i = 0; i < 9; ++i)
            cell_cached[i] = 0.0;
        n1 = n2 = n_mov = n_fro = 0;
        n_pt = 0;
        valid = false;
    }

    template <class Matrix>
    static bool sameMatrix(const Matrix& cached, const Matrix& current)
    {
        return cached.rows() == current.rows() &&
               cached.cols() == current.cols() &&
               (cached.size() == 0 || cached == current);
    }

    /// Whether the cache was built from these moving coordinates and this
    /// configuration. Length scales are not part of the key.
    [[nodiscard]] bool matches(const gpr::Coord& x1, const gpr::Coord& x2,
                               const gpr::AtomsConfiguration& conf) const
    {
        if (!valid || x1_cached.rows() != x1.rows() ||
            x1_cached.cols() != x1.cols() || x2_cached.rows() != x2.rows() ||
            x2_cached.cols() != x2.cols() || x1_cached != x1 ||
            x2_cached != x2 || n_mov != conf.atoms_mov.type.size() ||
            n_fro != conf.atoms_froz_active.type.size() || n_pt != conf.n_pt) {
            return false;
        }
        for (int i = 0; i < 9; ++i) {
            if (cell_cached[i] != conf.cell[i]) return false;
        }
        return sameMatrix(frozen_positions, conf.atoms_froz_active.positions) &&
               sameMatrix(moving_types, conf.atoms_mov.type) &&
               sameMatrix(frozen_types, conf.atoms_froz_active.type) &&
               sameMatrix(pairtype_map, conf.pairtype);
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
     * It returns the maximum absolute logarithmic change in any interatomic
     * distance. For atoms i,j this is abs(log(r_ij'/r_ij)), where r_ij and
     * r_ij' are their distances in configurations C and C'.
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
     * dist(C,C') = sqrt(2 SUM_{i<j}{[(1/r_ij-1/r_ij')/l_ij]^2}), where r_ij and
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
     * @param take_sqrt    Return distances when true and squared distances
     * otherwise
     *
     * @note x2-dependent inverse distances are pre-computed before the x1
     *       loop to avoid redundant coordinate extractions.  Frozen atom
     *       positions are cached outside the (n, m) inner loops.  The final
     *       element-wise sqrt uses a vectorised Eigen ArrayXd map.
     */
    void dist_at(const gpr::Coord& x1, const gpr::Coord& x2,
                 const gpr::AtomsConfiguration& conf_info,
                 const gpr::FieldMatrixd& lengthscale, gpr::FieldMatrixd& dist,
                 bool take_sqrt = true);

    /// Maximum pair-feature distance over the distinct coordinate rows.
    /// Observation/channel tags after the moving coordinates are ignored.
    /// Repeated energy and gradient rows do not enlarge the geometry work.
    double range_at(const gpr::Coord& positions,
                    const gpr::AtomsConfiguration& conf_info,
                    const gpr::FieldMatrixd& lengthscale);

    /**
     * @brief Similar to \e dist_at but calculates vector of distances for every
     *        pair of moving and frozen atoms.
     *
     * @note Same pre-computation optimisations as dist_at: x2 inverse
     *       distances are computed once per atom pair, frozen positions
     *       are cached outside inner loops.
     *
     * @param x1 First set of configurations, with moving coordinates in each
     *           row.
     * @param x2 Second set of configurations, with frozen coordinates in each
     *           row.
     * @param conf_info Atom counts and pair-type metadata for the structures.
     * @param lengthscale Length scale associated with each pair type.
     * @param dist Output distance matrices organized by pair type.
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
     * moving coordinates, cell, frozen positions, atom types, and
     * pair-type map.  Only recomputes the length-scale-weighted sum.
     * Falls back to dist_at() when the cache is empty or that geometry
     * does not match.
     */
    void dist_at_cached(const gpr::Coord& x1, const gpr::Coord& x2,
                        const gpr::AtomsConfiguration& conf_info,
                        const gpr::FieldMatrixd& lengthscale,
                        gpr::FieldMatrixd& dist);

    /**
     * @brief Like dist_at_cached but returns SQUARED distances (skips final
     * sqrt).
     *
     * The SexpatCF covariance kernels take these to avoid the sqrt + square
     * roundtrip.
     */
    void dist_at_cached_sq(const gpr::Coord& x1, const gpr::Coord& x2,
                           const gpr::AtomsConfiguration& conf_info,
                           const gpr::FieldMatrixd& lengthscale,
                           gpr::FieldMatrixd& dist_sq);

    bool hasCachedDistances() const
    {
        return cache_.valid;
    }
    void clearCache()
    {
        cache_.clear();
    }

    /// Moving-frozen pairs at or beyond radius from atoms_mov.positions use
    /// the dipole tensor about that fixed model reference. Query coordinates
    /// use its local minimum-image chart. Zero keeps every pair exact.
    void setFarFieldRadius(double radius);
    [[nodiscard]] double farFieldRadius() const
    {
        return far_field_radius_;
    }

    /// The radial far-field list is opt-in. The direct loop is the default
    /// at every size. The list is slower than that loop at every size
    /// measured in docs/verification/far-field-ladder.txt, from 63 through
    /// 32000 atoms. Nothing above 32000 atoms was measured.
    void setRadialFarFieldList(bool enabled)
    {
        radial_far_field_list_ = enabled;
        clearCache();
    }
    [[nodiscard]] bool radialFarFieldList() const
    {
        return radial_far_field_list_;
    }

    /// Entries to the radial-list branch of dist_at and dist_at_vec.
    /// Stays zero while the direct loop is selected.
    [[nodiscard]] std::uint64_t radialListEntries() const
    {
        return radial_list_entries_;
    }

    /// True when this call uses the radial assembly. A pair cutoff always
    /// does. A far-field radius does only after setRadialFarFieldList(true).
    [[nodiscard]] bool selectsRadialFarField(
        const gpr::AtomsConfiguration& conf) const
    {
        if (conf.pair_cutoff > 0.0) return true;
        return far_field_radius_ > 0.0 && radial_far_field_list_;
    }

    /// Minimum pair distance floor (Angstrom) used by inverse-distance kernels.
    /// Coincident or MIC-self pairs have r == 0; clamping r^2 at
    /// kMinPairDistanceSq keeps 1/r finite so (invr1 - invr2)^2 never produces
    /// inf - inf -> NaN in the Sexpat Gram matrix while leaving every
    /// physically valid pair bit-identical.
    static constexpr double kMinPairDistance = 1.0e-9;
    static constexpr double kMinPairDistanceSq =
        kMinPairDistance * kMinPairDistance;

private:
    /// Below this many elements the staging pass plus the cross-TU dispatch
    /// cost more than the vector arithmetic saves. Measured: n=10 batches
    /// regressed 18-24% against the fused scalar loop, n=20 batches gained
    /// 11-16%.
    static constexpr Eigen::Index kReciprocalSqrtVectorThreshold = 16;

    /**
     * @brief Inverse distances from a strided atom column to a fixed point.
     *
     * Above the vector threshold this stages r^2 and inverts the batch
     * SIMD-wide; below it the staging pass and the call cost more than the
     * vector arithmetic saves, so it evaluates 1/sqrt fused in a single pass
     * exactly as the original loop did. Both forms are the same arithmetic.
     */
    static void inverseDistancesToPoint(const double* data, Eigen::Index cols,
                                        Eigen::Index off, double fx, double fy,
                                        double fz, Eigen::Index n, double* out,
                                        const gpr::geometry::PairBox& box);

    /**
     * @brief Inverse distances between two strided atom columns.
     *
     * Same two regimes as inverseDistancesToPoint.
     */
    static void inverseDistancesBetween(const double* data, Eigen::Index cols,
                                        Eigen::Index off_a, Eigen::Index off_b,
                                        Eigen::Index n, double* out,
                                        const gpr::geometry::PairBox& box);

    /**
     * @brief In-place r2[i] <- 1/sqrt(r2[i]) over a contiguous batch.
     *
     * Routes to the Highway kernel when built with it, and to the scalar loop
     * otherwise. Both forms are the same arithmetic: IEEE-754 requires sqrt
     * and divide to be correctly rounded, so the vector and scalar results
     * agree exactly and do not depend on the batch length.
     */
    static void reciprocalSqrtInPlace(double* r2, Eigen::Index count);

    /**
     * @brief Build the per-pairtype inverse squared lengthscales.
     *
     * ARD passes one lengthscale per pairtype; the scalar case passes one and
     * is broadcast across @p n_pt entries. Every distance kernel indexes the
     * result by pairtype, so the returned column count is the single authority
     * on which pairtypes are active -- see isActivePairtype.
     */
    static void buildInverseSquaredLengthscales(
        const gpr::FieldMatrixd& lengthscale, gpr::Index_t n_pt,
        gpr::FieldMatrixd& s2);

    /**
     * @brief Whether a pairtype indexes a valid lengthscale.
     *
     * pairtype() stores EMPTY (-1) for unregistered type pairs; Index_t is
     * unsigned, so that arrives here as UINT32_MAX and fails the upper bound
     * on its own. Both tests are kept so the intent survives a signedness
     * change.
     */
    static bool isActivePairtype(gpr::Index_t pt, Eigen::Index n_lengthscales)
    {
        return pt != static_cast<gpr::Index_t>(EMPTY) &&
               static_cast<Eigen::Index>(pt) < n_lengthscales;
    }

    /**
     * @brief Shared accumulation for dist_at_cached and dist_at_cached_sq.
     *
     * Fills @p dist with the squared configuration distances built from the
     * cached inverse interatomic distances. dist_at_cached takes the sqrt
     * afterwards; keeping one accumulation body stops the two from drifting.
     */
    void accumulateCachedSquaredDistances(
        const gpr::AtomsConfiguration& conf_info,
        const gpr::FieldMatrixd& lengthscale, gpr::FieldMatrixd& dist);

    InverseDistanceCache cache_;
    double far_field_radius_ = 0.0;
    bool radial_far_field_list_ = false;
    std::uint64_t radial_list_entries_ = 0;
    // Scratch for the x1 inverse distances, batched the same way as x2 so the
    // reciprocal square root is evaluated SIMD-wide instead of once per
    // configuration inside the accumulation loop.
    std::vector<double> scratch_invr1_;
    // Per-instance scratch buffer for x2 inverse distances. Hoisted out of
    // dist_at / dist_at_vec / dist_at_cached_sq inner loops so the n_pair
    // resize per call reuses capacity instead of round-tripping through
    // malloc / free (the allocator otherwise takes 5-6% of post-alpha-K
    // wall on dense-kernel fixtures). Each kernel call resizes the buffer
    // to n2 and overwrites every element, so no cross-call invariant is
    // implied.
    std::vector<double> scratch_invr2_;
};

} /* namespace aux */

#endif /* GPR_DISTANCE_H_ */
