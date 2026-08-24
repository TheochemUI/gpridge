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

#include <array>
#include <cstdint>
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
 * @brief Methods to calculate distances between atoms.
 */
/**
 * @brief Cache of raw inverse interatomic distances, keyed per coordinate set.
 *
 * 1/r_ij depends on positions alone, so dist_at() can rebuild its
 * lengthscale-weighted sum from cached reciprocals whenever a set of
 * positions recurs. Two access patterns dominate and both recur heavily:
 * hyperparameter optimization holds both coordinate sets fixed and sweeps
 * the lengthscale, while prediction holds the training set fixed (~1e3
 * rows) and sweeps only the query (~10 rows), thousands of times over.
 *
 * Keying one entry on the ordered pair (x1, x2) serves the first pattern
 * and defeats the second: a moved query fails the key, so the training
 * reciprocals are discarded and rebuilt alongside it, which is ~99% of the
 * reciprocal work thrown away per prediction.
 *
 * Each coordinate set therefore owns a slot and a call binds two of them.
 * A moved query costs a query-sized rebuild; a recurring coordinate set
 * costs nothing whichever side it appears on; and a set appearing on both
 * sides (the symmetric training kernel) binds one slot twice rather than
 * storing itself twice. Two slots hold the whole working set, one training
 * and one query, so a set is only ever evicted by a third distinct
 * geometry.
 *
 * Pair ordering within a slot is moving-moving first (triangular, j < i),
 * then moving-frozen, and pair_types indexes both alike.
 */
struct InverseDistanceCache {
    /// Reciprocal distances for one coordinate set: invr[pair][row].
    struct Slot {
        gpr::Coord coords;
        std::vector<std::vector<double>> invr;
        Eigen::Index n = 0;
        std::uint64_t stamp = 0;  ///< last-use clock reading, for eviction
        bool valid = false;

        /// Whether this slot holds exactly these positions.
        [[nodiscard]] bool holds(const gpr::Coord& x) const
        {
            return valid && coords.rows() == x.rows() &&
                   coords.cols() == x.cols() && coords == x;
        }
    };

    /// One training geometry plus one query geometry is the whole working
    /// set; a third slot would only ever hold a geometry nothing asks for
    /// again.
    static constexpr std::size_t kSlots = 2;

    std::array<Slot, kSlots> slots;

    /// Active pair list, shared by every slot. Depends on conf_info, not on
    /// positions, so it outlives any individual geometry.
    std::vector<gpr::Index_t> pair_types;
    Eigen::Index n_mov = 0, n_fro = 0, n_pt = 0;
    std::uint64_t clock = 0;

    void clear()
    {
        for (Slot& s : slots) {
            s.coords.resize(0, 0);
            s.invr.clear();
            s.n = 0;
            s.stamp = 0;
            s.valid = false;
        }
        pair_types.clear();
        n_mov = n_fro = n_pt = 0;
        clock = 0;
    }

    /// Whether the shared pair list was built for this configuration.
    [[nodiscard]] bool describes(const gpr::AtomsConfiguration& conf) const;

    [[nodiscard]] bool anyValid() const
    {
        return slots[0].valid || slots[1].valid;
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
                 const gpr::FieldMatrixd& lengthscale, gpr::FieldMatrixd& dist,
                 bool take_sqrt = true);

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
     * @brief Pre-bind slots for these positions.
     *
     * Optional: dist_at_cached() binds what it needs on its own. Calling
     * this up front moves the reciprocal work out of the first timed
     * iteration of a loop.
     */
    void cacheInverseDistances(const gpr::Coord& x1, const gpr::Coord& x2,
                               const gpr::AtomsConfiguration& conf_info);

    /**
     * @brief Compute dist_at through the inverse-distance cache.
     *
     * Binds a slot per coordinate set, rebuilding only those whose
     * positions changed, then applies the lengthscale weighting. Equal to
     * dist_at() for every input; no call sequence can make it disagree.
     */
    void dist_at_cached(const gpr::Coord& x1, const gpr::Coord& x2,
                        const gpr::AtomsConfiguration& conf_info,
                        const gpr::FieldMatrixd& lengthscale,
                        gpr::FieldMatrixd& dist);

    /**
     * @brief Like dist_at_cached but returns SQUARED distances (skips final
     * sqrt).
     *
     * Use with se_kernel_exp_truncate_sq to avoid the sqrt + square roundtrip.
     */
    void dist_at_cached_sq(const gpr::Coord& x1, const gpr::Coord& x2,
                           const gpr::AtomsConfiguration& conf_info,
                           const gpr::FieldMatrixd& lengthscale,
                           gpr::FieldMatrixd& dist_sq);

    /// Whether any geometry is currently cached.
    bool hasCachedDistances() const
    {
        return cache_.anyValid();
    }

    /// Slot rebuilds since construction. The reason the cache is keyed per
    /// coordinate set rather than per (x1, x2) pair is that a moved query
    /// must not rebuild the training side, and that is a property of how
    /// often this counter advances, not of the values returned.
    [[nodiscard]] std::uint64_t cacheRebuilds() const
    {
        return rebuilds_;
    }
    void clearCache()
    {
        cache_.clear();
    }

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
                                        double fz, Eigen::Index n,
                                        double* out);

    /**
     * @brief Inverse distances between two strided atom columns.
     *
     * Same two regimes as inverseDistancesToPoint.
     */
    static void inverseDistancesBetween(const double* data, Eigen::Index cols,
                                        Eigen::Index off_a, Eigen::Index off_b,
                                        Eigen::Index n, double* out);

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
     * @brief Bind the slot holding @p x, rebuilding it if no slot does.
     *
     * Resets the shared pair list first when @p conf_info differs from the
     * one it was built against, since the pair ordering every slot indexes
     * by would otherwise be stale.
     *
     * @return index into cache_.slots.
     */
    std::size_t bindSlot(const gpr::Coord& x,
                         const gpr::AtomsConfiguration& conf_info);

    /**
     * @brief Fill one slot's reciprocal distances for @p x.
     *
     * Appends to cache_.pair_types when that list is still empty, so the
     * first slot bound after a configuration change defines the ordering
     * the rest follow.
     */
    void buildSlot(std::size_t slot, const gpr::Coord& x,
                   const gpr::AtomsConfiguration& conf_info);

    /**
     * @brief Shared accumulation for dist_at_cached and dist_at_cached_sq.
     *
     * Fills @p dist with the squared configuration distances built from the
     * two bound slots. dist_at_cached takes the sqrt afterwards; keeping one
     * accumulation body stops the two from drifting.
     */
    void accumulateCachedSquaredDistances(
        std::size_t s1, std::size_t s2,
        const gpr::AtomsConfiguration& conf_info,
        const gpr::FieldMatrixd& lengthscale, gpr::FieldMatrixd& dist);

    InverseDistanceCache cache_;
    std::uint64_t rebuilds_ = 0;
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
