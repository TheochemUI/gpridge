// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

/*
 * ProblemSetUpimer.cpp
 *
 *  Created on: 24 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "ProblemSetUp.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../potentials/OracleBatch.h"
#include "../potentials/PotentialWrapper.h"
#include "MinImage.h"

#ifdef GPR_HAVE_MPI
#include <mpi.h>
#ifdef GPR_LINALG_SCALAPACK
#include "../linalg/DistributedState.h"
#endif
#endif

namespace aux {

ProblemSetUp::ProblemSetUp() { }

ProblemSetUp::~ProblemSetUp() { }

void ProblemSetUp::cutOffEnergy(const gpr::FieldMatrixd& E_reference,
                                gpr::FieldMatrixd& E_R)
{
    if (E_R.size() == 0) return;
    // E_reference is the per-observation zero level; when E_R holds
    // multiple observation rows (e.g. an init_observations buffer
    // carried over from a sibling phase) but E_reference is a single
    // row, broadcast the scalar zero level across every row instead
    // of letting Eigen assert on the row mismatch. Same-shape inputs
    // take the elementwise path verbatim.
    if (E_reference.rows() == E_R.rows() && E_reference.cols() == E_R.cols()) {
        E_R = E_R - E_reference;
        return;
    }
    if (E_reference.size() == 1) {
        const double e0 = E_reference(0, 0);
        E_R.array() -= e0;
        return;
    }
    // Single-column reference broadcast across rows.
    if (E_reference.cols() == E_R.cols() && E_reference.rows() == 1) {
        E_R.rowwise() -= E_reference.row(0);
        return;
    }
    // Single-row reference broadcast across columns.
    if (E_reference.rows() == E_R.rows() && E_reference.cols() == 1) {
        E_R.colwise() -= E_reference.col(0);
        return;
    }
    // Same-shape fallback (will still assert if dimensions do not
    // match; this preserves the original failure mode for unrelated
    // mis-sizings that are not the legitimate scalar-broadcast case).
    E_R = E_R - E_reference;
}

namespace {

// Rows of R that list every atom of the frame, frozen ones included, cut
// down to their moving columns. A frozen atom in such a row sits at
// distance zero from itself and would activate whatever the radius. Rows
// that already hold only the moving atoms come back unchanged.
gpr::Coord movingColumns(const gpr::Coord& R,
                         const gpr::AtomsConfiguration& atoms_config)
{
    const Eigen::Index n_atoms = atoms_config.is_frozen.size();
    const Eigen::Index n_moving = atoms_config.atoms_mov.positions.cols() / 3;
    if (n_moving == n_atoms || R.cols() != 3 * n_atoms) return R;
    Eigen::Index flags = 0;
    for (Eigen::Index a = 0; a < n_atoms; ++a)
        if (*(atoms_config.is_frozen.data() + a) == MOVING_ATOM) ++flags;
    if (flags != n_moving)
        throw std::runtime_error("moving-atom mask does not match atoms_mov");
    gpr::Coord packed(R.rows(), 3 * n_moving);
    packed.setZero();
    for (Eigen::Index i = 0; i < R.rows(); ++i) {
        Eigen::Index m = 0;
        for (Eigen::Index a = 0; a < n_atoms; ++a) {
            if (*(atoms_config.is_frozen.data() + a) != MOVING_ATOM) continue;
            for (Eigen::Index c = 0; c < 3; ++c)
                packed(i, 3 * m + c) = R(i, 3 * a + c);
            ++m;
        }
    }
    return packed;
}

// Pair distances between moving atoms are unchanged by any rigid motion of
// the moving set, so only the frozen anchors can fix it. One anchor leaves
// three rotations about itself and two leave the rotation about the line
// through them: the GP then predicts no force along that rotation and a
// search on it cannot remove the true force there. Anchors that span a plane
// leave no rigid motion. Returns the smallest count from requested, taken
// in the sorted order, whose anchors span a plane. A pool on one line keeps
// the rotation about it at every count, so the request then stands.
template <class Position>
gpr::Index_t anchorsFixingRigidMotion(gpr::Index_t requested,
                                      const std::vector<gpr::Index_t>& order,
                                      const Position& position,
                                      const gpr::geometry::PairBox& box)
{
    const auto pool = static_cast<gpr::Index_t>(order.size());
    gpr::Index_t count = std::min(requested, pool);
    const auto spansPlane = [&](gpr::Index_t n) {
        if (n < 3) return false;
        const Eigen::Vector3d base = position(order[0]);
        const Eigen::Vector3d u = box.displacement(base, position(order[1]));
        for (gpr::Index_t j = 2; j < n; ++j) {
            const Eigen::Vector3d v =
                box.displacement(base, position(order[j]));
            if (u.cross(v).norm() > 1e-6 * u.norm() * v.norm()) return true;
        }
        return false;
    };
    for (gpr::Index_t n = count; n <= pool; ++n)
        if (spansPlane(n)) return n;
    return count;
}

// Integer combination of the nonzero cell rows. A zero row is omitted, so
// an open axis stays out of the rebuild. The caller uses this only when
// the minimum-image wrap exceeds the rounding bound.
// Column-pivoted Householder least squares, in this translation unit, so
// the fit adds no exported symbol.
struct PeriodicRowRebuild {
    int rows = 0;
    double column[3][3] = {};

    explicit PeriodicRowRebuild(const double cell[9])
    {
        for (int row = 0; row < 3; ++row) {
            const double x = cell[3 * row];
            const double y = cell[3 * row + 1];
            const double z = cell[3 * row + 2];
            if (x == 0.0 && y == 0.0 && z == 0.0) continue;
            column[rows][0] = x;
            column[rows][1] = y;
            column[rows][2] = z;
            ++rows;
        }
    }

    bool fractional(const double b_in[3], double coeff[3]) const
    {
        double a[3][3] = {};
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < 3; ++i)
                a[i][j] = column[j][i];
        double b[3] = {b_in[0], b_in[1], b_in[2]};
        int pivot[3] = {0, 1, 2};
        int rank = rows;
        for (int k = 0; k < rank; ++k) {
            int best = k;
            double best_norm = -1.0;
            for (int j = k; j < rank; ++j) {
                double sum = 0.0;
                for (int i = k; i < 3; ++i)
                    sum += a[i][j] * a[i][j];
                if (sum > best_norm) {
                    best_norm = sum;
                    best = j;
                }
            }
            if (!(best_norm > 0.0)) {
                rank = k;
                break;
            }
            if (best != k) {
                for (int i = 0; i < 3; ++i) {
                    const double swap = a[i][k];
                    a[i][k] = a[i][best];
                    a[i][best] = swap;
                }
                const int swap = pivot[k];
                pivot[k] = pivot[best];
                pivot[best] = swap;
            }
            double norm = 0.0;
            for (int i = k; i < 3; ++i)
                norm += a[i][k] * a[i][k];
            norm = std::sqrt(norm);
            if (a[k][k] > 0.0) norm = -norm;
            const double u0 = a[k][k] - norm;
            if (u0 == 0.0) continue;
            const double v1 = (k + 1 < 3) ? a[k + 1][k] / u0 : 0.0;
            const double v2 = (k + 2 < 3) ? a[k + 2][k] / u0 : 0.0;
            const double beta = 2.0 / (1.0 + v1 * v1 + v2 * v2);
            const auto reflect = [&](double& r0, double& r1, double& r2) {
                const double scale = beta * (r0 + v1 * r1 + v2 * r2);
                r0 -= scale;
                r1 -= scale * v1;
                r2 -= scale * v2;
            };
            for (int j = k; j < rank; ++j) {
                double r0 = a[k][j];
                double r1 = (k + 1 < 3) ? a[k + 1][j] : 0.0;
                double r2 = (k + 2 < 3) ? a[k + 2][j] : 0.0;
                reflect(r0, r1, r2);
                a[k][j] = r0;
                if (k + 1 < 3) a[k + 1][j] = r1;
                if (k + 2 < 3) a[k + 2][j] = r2;
            }
            {
                double r0 = b[k];
                double r1 = (k + 1 < 3) ? b[k + 1] : 0.0;
                double r2 = (k + 2 < 3) ? b[k + 2] : 0.0;
                reflect(r0, r1, r2);
                b[k] = r0;
                if (k + 1 < 3) b[k + 1] = r1;
                if (k + 2 < 3) b[k + 2] = r2;
            }
            a[k][k] = norm;
            if (k + 1 < 3) a[k + 1][k] = 0.0;
            if (k + 2 < 3) a[k + 2][k] = 0.0;
        }
        double solved[3] = {};
        for (int i = rank - 1; i >= 0; --i) {
            double sum = b[i];
            for (int j = i + 1; j < rank; ++j)
                sum -= a[i][j] * solved[j];
            if (!(std::fabs(a[i][i]) > 0.0) || !std::isfinite(a[i][i]))
                return false;
            solved[i] = sum / a[i][i];
            if (!std::isfinite(solved[i])) return false;
        }
        coeff[0] = coeff[1] = coeff[2] = 0.0;
        for (int i = 0; i < rank; ++i)
            coeff[pivot[i]] = solved[i];
        return true;
    }

    bool withinBound(const Eigen::Vector3d& delta, double bound) const
    {
        if (rows <= 0) return false;
        const double rhs[3] = {delta.x(), delta.y(), delta.z()};
        double coeff[3] = {};
        if (!fractional(rhs, coeff)) return false;
        double residual[3] = {rhs[0], rhs[1], rhs[2]};
        for (int j = 0; j < rows; ++j) {
            const double whole = std::round(coeff[j]);
            residual[0] -= whole * column[j][0];
            residual[1] -= whole * column[j][1];
            residual[2] -= whole * column[j][2];
        }
        return std::hypot(residual[0], residual[1], residual[2]) <= bound;
    }
};

// Frozen atoms on a moving atom. An open cell keeps the Cartesian norm
// at DBL_EPSILON. A periodic cell uses the minimum-image norm against
// 8 * DBL_EPSILON times the longest configured row. When that norm
// exceeds the bound, the periodic rows rebuild the separation and the
// site is accepted when the rebuild lies within the bound. The wrap of
// an exact lattice vector carries rounding that grows with the cell
// condition number, so it can land at any multiple of the bound.
struct MinimumImageClones {
    std::vector<gpr::Index_t> active;
    std::vector<gpr::Index_t> inactive;
};

MinimumImageClones minimumImageClones(
    const gpr::geometry::PairBox& box, const double cell[9],
    const gpr::AtomsPositionAndType& moving_atoms,
    const gpr::AtomsPositionAndType& active_atoms,
    const gpr::AtomsPositionAndType& inactive_atoms)
{
    MinimumImageClones clones;
    const Eigen::Index num_moving_atoms = moving_atoms.type.size();
    if (num_moving_atoms == 0) return clones;

    const bool periodic = box.periodic();
    double bound = DBL_EPSILON;
    if (periodic) {
        double longest = 0.0;
        for (int row = 0; row < 3; ++row) {
            const double len =
                std::hypot(cell[3 * row], cell[3 * row + 1], cell[3 * row + 2]);
            if (len > longest) longest = len;
        }
        bound = 8.0 * DBL_EPSILON * longest;
    }

    std::optional<PeriodicRowRebuild> rebuild;
    const auto coincides = [&](const Eigen::Vector3d& moving,
                               const Eigen::Vector3d& frozen) {
        if (!periodic) return (moving - frozen).norm() <= DBL_EPSILON;
        const double wrap = box.displacement(moving, frozen).norm();
        if (wrap <= bound) return true;
        if (!rebuild) rebuild.emplace(cell);
        return rebuild->withinBound(frozen - moving, bound);
    };

    const Eigen::Index num_active_atoms = active_atoms.type.size();
    const Eigen::Index num_inactive_atoms = inactive_atoms.type.size();
    for (Eigen::Index m = 0; m < num_moving_atoms; ++m) {
        const Eigen::Vector3d mov_at_pos =
            gpr::coord::at(moving_atoms.positions, m);
        for (Eigen::Index n = 0; n < num_active_atoms; ++n) {
            const Eigen::Vector3d act_at_pos =
                gpr::coord::at(active_atoms.positions, n);
            if (coincides(mov_at_pos, act_at_pos)) clones.active.push_back(n);
        }
        for (Eigen::Index n = 0; n < num_inactive_atoms; ++n) {
            const Eigen::Vector3d inact_at_pos =
                gpr::coord::at(inactive_atoms.positions, n);
            if (coincides(mov_at_pos, inact_at_pos))
                clones.inactive.push_back(n);
        }
    }

    std::sort(clones.active.begin(), clones.active.end());
    clones.active.erase(std::unique(clones.active.begin(), clones.active.end()),
                        clones.active.end());
    std::sort(clones.inactive.begin(), clones.inactive.end());
    clones.inactive.erase(
        std::unique(clones.inactive.begin(), clones.inactive.end()),
        clones.inactive.end());
    return clones;
}

}  // namespace

bool ProblemSetUp::activateFrozenAtoms(const gpr::Coord& R_given,
                                       const double activation_distance,
                                       gpr::AtomsConfiguration& atoms_config)
{
    const gpr::Coord R = movingColumns(R_given, atoms_config);
    const gpr::geometry::PairBox box(atoms_config.cell);
    gpr::AtomsPositionAndType* inactive_atoms =
        &atoms_config.atoms_froz_inactive;
    gpr::AtomsPositionAndType* active_atoms = &atoms_config.atoms_froz_active;
    gpr::AtomsPositionAndType* moving_atoms = &atoms_config.atoms_mov;
    std::vector<int> activated_atoms(inactive_atoms->positions.cols() / 3,
                                     EMPTY);
    std::vector<gpr::Index_t> activated_atomtypes;  // auxiliary vector
    bool active_set_changed = false;

    //!> We let it go on if all atoms are moving. If frozen atoms exist, some
    //! of them must be either active or inactive: all of them already active
    //! (every frozen atom within the activation distance from the start) is a
    //! complete state with nothing left to activate, not an error.
    if (moving_atoms->positions.cols() != atoms_config.positions.cols()) {
        gpr::assertMsg(
            inactive_atoms->type.size() != 0 || active_atoms->type.size() != 0,
            "Error! Frozen atoms exist but neither the active nor the "
            "inactive frozen set holds any!\n");
    }

    // First, check that there are no clones of moving atoms among inactive
    // frozen atoms. If such a clone exists - remove it from the set of inactive
    // frozen atoms. We are checking atoms by calculating the distance between
    // them.
    const gpr::Index_t n_active_before_cleanup =
        static_cast<gpr::Index_t>(active_atoms->type.size());
    {
        const MinimumImageClones clones =
            minimumImageClones(box, atoms_config.cell, *moving_atoms,
                               *active_atoms, *inactive_atoms);
        eraseClones(clones.active, *active_atoms);
        eraseClones(clones.inactive, *inactive_atoms);
    }
    removeDuplicatedAtoms(*moving_atoms, *active_atoms, *inactive_atoms);
    active_set_changed = active_atoms->type.size() != n_active_before_cleanup;

    // Keep a fixed number of frozen atoms nearest to any moving atom in R.
    // Membership changes require re-featuring the stored observations, even
    // though the number of pair features stays constant.
    const gpr::Index_t nn_frozen = atoms_config.nn_frozen;
    if (nn_frozen > 0) {
        const gpr::Index_t n_act_old = static_cast<gpr::Index_t>(
            gpr::coord::numPoints(active_atoms->positions));
        const gpr::Index_t n_inact = static_cast<gpr::Index_t>(
            gpr::coord::numPoints(inactive_atoms->positions));
        const gpr::Index_t pool = n_act_old + n_inact;
        if (pool == 0) return active_set_changed;

        // Snapshot the pooled frozen atoms (active first, then inactive)
        // before any resize zeroes the buffers.
        const gpr::Coord oa_pos = active_atoms->positions;
        const gpr::FieldMatrixIdx oa_type = active_atoms->type;
        const gpr::Coord oi_pos = inactive_atoms->positions;
        const gpr::FieldMatrixIdx oi_type = inactive_atoms->type;
        auto pool_pos = [&](gpr::Index_t k) {
            return k < n_act_old ? gpr::coord::at(oa_pos, k)
                                 : gpr::coord::at(oi_pos, k - n_act_old);
        };
        auto pool_type = [&](gpr::Index_t k) {
            return k < n_act_old ? *(oa_type.data() + k)
                                 : *(oi_type.data() + (k - n_act_old));
        };

        std::vector<double> mindist(pool);
        for (gpr::Index_t k = 0; k < pool; ++k) {
            const Eigen::Vector3d p = pool_pos(k);
            double dmin = std::numeric_limits<double>::infinity();
            for (Eigen::Index i = 0; i < R.rows(); ++i)
                for (Eigen::Index m = 0, end = R.cols() / 3; m < end; ++m)
                    dmin =
                        std::min(dmin, box.dist2(p, gpr::coord::at(R, i, m)));
            mindist[k] = dmin;
        }
        std::vector<gpr::Index_t> order(pool);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](gpr::Index_t a, gpr::Index_t b) {
                             return mindist[a] < mindist[b];
                         });
        const gpr::Index_t n_new_act =
            anchorsFixingRigidMotion(nn_frozen, order, pool_pos, box);

        // The active set is unchanged iff exactly the previously-active atoms
        // (pool indices [0, n_act_old)) are reselected; any chosen index >=
        // n_act_old means a previously-inactive atom entered.
        bool changed = active_set_changed || (n_new_act != n_act_old);
        for (gpr::Index_t r = 0; r < n_new_act && !changed; ++r)
            if (order[r] >= n_act_old) changed = true;

        // Preserve the active feature ordering when membership is unchanged.
        // Descriptor rows use frozen-atom order, so reordering without a model
        // refresh would make cached observations inconsistent with predictions.
        if (!changed) return false;
        if (n_new_act > nn_frozen)
            std::cout << "\n Using " << n_new_act << " nearest frozen atoms "
                      << "instead of " << nn_frozen << ": fewer anchors leave "
                      << "a rigid rotation of the moving atoms that pair "
                      << "distances do not see.\n";

        active_atoms->resize(n_new_act);
        inactive_atoms->resize(pool - n_new_act);
        for (gpr::Index_t r = 0; r < pool; ++r) {
            const gpr::Index_t src = order[r];
            if (r < n_new_act) {
                gpr::coord::set(active_atoms->positions, 0, r, pool_pos(src));
                *(active_atoms->type.data() + r) = pool_type(src);
            } else {
                const gpr::Index_t d = r - n_new_act;
                gpr::coord::set(inactive_atoms->positions, 0, d, pool_pos(src));
                *(inactive_atoms->type.data() + d) = pool_type(src);
            }
        }

        if (changed) {
            // Register moving x active-frozen pairtypes for any new types.
            std::set<gpr::Index_t> umov(
                moving_atoms->type.data(),
                moving_atoms->type.data() + moving_atoms->type.size());
            std::set<gpr::Index_t> uact(
                active_atoms->type.data(),
                active_atoms->type.data() + active_atoms->type.size());
            for (const auto& ai: umov) {
                for (const auto& aj: uact) {
                    if (atoms_config.pairtype(ai, aj) == EMPTY) {
                        ++atoms_config.n_pt;
                        atoms_config.pairtype(ai, aj) =
                            atoms_config.n_pt + EMPTY;
                        atoms_config.pairtype(aj, ai) =
                            atoms_config.n_pt + EMPTY;
                    }
                }
            }
        }
        return changed;
    }

    // Do it only if inactive atoms exist
    if (inactive_atoms->positions.size() != 0) {
        if (activation_distance > 0.) {
            // Activate inactive frozen atoms (for every omage) within the
            // radius of 'activation_distance' from some moving atom
            gpr::Index_t num_inactive_atoms =
                gpr::coord::numPoints(inactive_atoms->positions);
            std::vector<int> activated_atoms(num_inactive_atoms, EMPTY);
            for (Eigen::Index i = 0; i < R.rows(); ++i) {
                for (gpr::Index_t n = 0; n < num_inactive_atoms; ++n) {
                    Eigen::Vector3d atom_fro_inactive =
                        gpr::coord::at(inactive_atoms->positions, n);
                    for (Eigen::Index m = 0, end = R.cols() / 3; m < end; ++m) {
                        if (box.dist2(atom_fro_inactive,
                                      gpr::coord::at(R, i, m)) <
                            activation_distance * activation_distance)
                            activated_atoms[n] = n;
                    }
                }
            }

            // Check how many atoms were activated
            long num_activated_atoms = activated_atoms.size() -
                                       std::count(activated_atoms.begin(),
                                                  activated_atoms.end(), EMPTY);
            // std::cout <<num_activated_atoms << " were activated\n" ;

            if (num_activated_atoms != 0) {
                // Existing active atoms must be carried across the grow:
                // AtomsPositionAndType::resize() setZero()s its buffers (it
                // does not preserve), so without saving + restoring them the
                // previously-active frozen atoms are wiped to position 0 /
                // type 0. That makes pairtype(type 0, moving type) == EMPTY
                // and indexes the per-pairtype distance vector at -1 (segfault)
                // -- only triggered when the active set grows incrementally
                // (small actdist_fro + a migrating moving atom), which the
                // all-at-once activation in the molecular benches never hits.
                const gpr::Index_t existing_active =
                    static_cast<gpr::Index_t>(active_atoms->type.size());
                gpr::Coord existing_positions = active_atoms->positions;
                gpr::FieldMatrixIdx existing_type = active_atoms->type;

                gpr::Index_t tot_activated_atoms =
                    existing_active + (gpr::Index_t)num_activated_atoms;
                std::cout << "\n Now we have " << tot_activated_atoms
                          << " total active atoms\n";
                active_atoms->resize(tot_activated_atoms);
                activated_atomtypes.resize(num_activated_atoms);

                // Restore the previously-active frozen atoms (resize zeroed
                // them); the newly-activated atoms are appended after.
                for (gpr::Index_t k = 0; k < existing_active; ++k) {
                    gpr::coord::set(active_atoms->positions, 0, k,
                                    gpr::coord::at(existing_positions, k));
                    *(active_atoms->type.data() + k) =
                        *(existing_type.data() + k);
                }

                gpr::Index_t counter = existing_active;
                gpr::Index_t new_idx = 0;
                // Append newly-activated inactive atoms after the existing ones
                for (gpr::Index_t n = 0; n < activated_atoms.size(); ++n) {
                    if (activated_atoms[n] != EMPTY) {
                        gpr::coord::set(
                            active_atoms->positions, 0, counter,
                            gpr::coord::at(inactive_atoms->positions, n));
                        *(active_atoms->type.data() + counter) =
                            *(inactive_atoms->type.data() + n);
                        activated_atomtypes[new_idx] =
                            *(active_atoms->type.data() + counter);
                        ++counter;
                        ++new_idx;
                    }
                }

                // Now remove reassigned inactive atoms
                for (int n = (int)activated_atoms.size() - 1; n >= 0; --n) {
                    if (activated_atoms[n] != EMPTY) {
                        gpr::coord::deleteColumnAt(inactive_atoms->positions,
                                                   activated_atoms[n]);
                        gpr::field::deleteColumn(inactive_atoms->type,
                                                 activated_atoms[n]);
                    }
                }

                active_set_changed = true;
            }
        } else {
            // Activate all inactive frozen atoms, preserving any already-active
            // frozen atoms and recording newly activated atom types so their
            // moving x frozen pairtypes are registered below.
            const gpr::Index_t num_inactive_atoms =
                gpr::coord::numPoints(inactive_atoms->positions);
            if (num_inactive_atoms > 0) {
                const gpr::Index_t existing_active =
                    static_cast<gpr::Index_t>(active_atoms->type.size());
                gpr::Coord existing_positions = active_atoms->positions;
                gpr::FieldMatrixIdx existing_type = active_atoms->type;

                active_atoms->resize(existing_active + num_inactive_atoms);
                activated_atomtypes.resize(
                    static_cast<std::size_t>(num_inactive_atoms));

                for (gpr::Index_t k = 0; k < existing_active; ++k) {
                    gpr::coord::set(active_atoms->positions, 0, k,
                                    gpr::coord::at(existing_positions, k));
                    *(active_atoms->type.data() + k) =
                        *(existing_type.data() + k);
                }
                for (gpr::Index_t n = 0; n < num_inactive_atoms; ++n) {
                    const gpr::Index_t dst = existing_active + n;
                    gpr::coord::set(
                        active_atoms->positions, 0, dst,
                        gpr::coord::at(inactive_atoms->positions, n));
                    const gpr::Index_t atom_type =
                        *(inactive_atoms->type.data() + n);
                    *(active_atoms->type.data() + dst) = atom_type;
                    activated_atomtypes[static_cast<std::size_t>(n)] =
                        atom_type;
                }
                inactive_atoms->clear();
                active_set_changed = true;
            }
        }

        // Activate new pairtypes if necessary
        if (active_set_changed) {
            // Get unique indices from `atoms_config.atomtype_mov`.
            std::set<gpr::Index_t> unique_atomtype_mov(
                moving_atoms->type.data(),
                moving_atoms->type.data() + moving_atoms->type.size());
            std::set<gpr::Index_t> unique_atomtype_activated(
                activated_atomtypes.begin(), activated_atomtypes.end());

            // NOTE: Same logic as setPairtypeForMovingAtoms() but for
            // activated-frozen × moving pairs rather than moving × moving.
            for (auto& at_i: unique_atomtype_mov) {
                for (auto& at_j: unique_atomtype_activated) {
                    if (atoms_config.pairtype(at_i, at_j) == EMPTY) {
                        ++atoms_config.n_pt;
                        atoms_config.pairtype(at_i, at_j) =
                            atoms_config.n_pt + EMPTY;
                        atoms_config.pairtype(at_j, at_i) =
                            atoms_config.n_pt + EMPTY;
                    }
                }
            }
        }
    }

    // Eviction (Stage 2 fix): the active frozen set is non-monotonic. Active
    // frozen atoms that have left the activation radius are returned to the
    // inactive set, so the set tracks a moving window around the migrating
    // moving atom(s) instead of growing without bound (the bloat failure mode
    // the CuH2-step demonstrator surfaced). The eviction predicate is the same
    // within-actdist test used for activation, applied every step; no
    // hysteresis margin (uniform rule). When every active atom is still within
    // range -- the all-at-once activation the molecular benches produce --
    // nothing is evicted and the partition is unchanged (bit-identical).
    //
    // Opt-in (config: evict_frozen): the default keeps the monotonic
    // activation contract (so the molecular benches and the activateFrozenAtoms
    // unit test stay bit-identical); eviction is a non-monotonic active-set
    // variant the caller enables explicitly, mirroring the opt-in
    // nearest-neighbour construction rather than replacing actdist_fro.
    if (atoms_config.evict_frozen && activation_distance > 0. &&
        active_atoms->positions.size() != 0) {
        const gpr::Index_t n_active = static_cast<gpr::Index_t>(
            gpr::coord::numPoints(active_atoms->positions));
        std::vector<gpr::Index_t> keep, evict;
        keep.reserve(n_active);
        for (gpr::Index_t a = 0; a < n_active; ++a) {
            const Eigen::Vector3d pa =
                gpr::coord::at(active_atoms->positions, a);
            bool within = false;
            for (Eigen::Index i = 0; i < R.rows() && !within; ++i) {
                for (Eigen::Index m = 0, end = R.cols() / 3; m < end; ++m) {
                    if (box.dist2(pa, gpr::coord::at(R, i, m)) <
                        activation_distance * activation_distance) {
                        within = true;
                        break;
                    }
                }
            }
            if (within)
                keep.push_back(a);
            else
                evict.push_back(a);
        }
        if (!evict.empty()) {
            const gpr::Coord old_active_pos = active_atoms->positions;
            const gpr::FieldMatrixIdx old_active_type = active_atoms->type;
            const gpr::Index_t n_inactive_old = static_cast<gpr::Index_t>(
                gpr::coord::numPoints(inactive_atoms->positions));
            const gpr::Coord old_inactive_pos = inactive_atoms->positions;
            const gpr::FieldMatrixIdx old_inactive_type = inactive_atoms->type;

            // Rebuild the active set from the survivors (order preserved).
            active_atoms->resize(static_cast<gpr::Index_t>(keep.size()));
            for (std::size_t k = 0; k < keep.size(); ++k) {
                gpr::coord::set(active_atoms->positions, 0,
                                static_cast<gpr::Index_t>(k),
                                gpr::coord::at(old_active_pos, keep[k]));
                *(active_atoms->type.data() + k) =
                    *(old_active_type.data() + keep[k]);
            }

            // Restore the existing inactive atoms (resize zeros), then append
            // the evicted atoms after them.
            inactive_atoms->resize(n_inactive_old +
                                   static_cast<gpr::Index_t>(evict.size()));
            for (gpr::Index_t k = 0; k < n_inactive_old; ++k) {
                gpr::coord::set(inactive_atoms->positions, 0, k,
                                gpr::coord::at(old_inactive_pos, k));
                *(inactive_atoms->type.data() + k) =
                    *(old_inactive_type.data() + k);
            }
            for (std::size_t e = 0; e < evict.size(); ++e) {
                const gpr::Index_t dst =
                    n_inactive_old + static_cast<gpr::Index_t>(e);
                gpr::coord::set(inactive_atoms->positions, 0, dst,
                                gpr::coord::at(old_active_pos, evict[e]));
                *(inactive_atoms->type.data() + dst) =
                    *(old_active_type.data() + evict[e]);
            }
            std::cout << "\n Evicted " << evict.size() << " frozen atoms; "
                      << keep.size() << " remain active\n";
            active_set_changed = true;
        }
    }
    return active_set_changed;
}

void ProblemSetUp::updateConf(const gpr::Coord& unfreezed_atoms,
                              const gpr::AtomsConfiguration& atoms_config,
                              gpr::Coord& coord_atom_new)
{
    const Eigen::Index num_atoms = atoms_config.is_frozen.size();
    const Eigen::Index num_images = unfreezed_atoms.rows();
    const Eigen::Index full_cols = atoms_config.positions.cols();
    const Eigen::Index moving_cols = unfreezed_atoms.cols();
    if (full_cols % 3 != 0 || full_cols / 3 != num_atoms ||
        moving_cols % 3 != 0)
        throw std::runtime_error("moving-atom mask does not match atoms_mov");
    Eigen::Index flags = 0;
    for (Eigen::Index n = 0; n < num_atoms; ++n)
        if (*(atoms_config.is_frozen.data() + n) == MOVING_ATOM) ++flags;
    if (flags != moving_cols / 3)
        throw std::runtime_error("moving-atom mask does not match atoms_mov");
    if (num_images > 0 && atoms_config.positions.rows() == 0) {
        if (num_atoms == 0) {
            coord_atom_new.resize(num_images, 0);
            return;
        }
        throw std::runtime_error("atom positions are uninitialized");
    }

    coord_atom_new.resize(num_images, full_cols);
    for (Eigen::Index row = 0; row < num_images; ++row) {
        const Eigen::Index source_row =
            atoms_config.positions.rows() == num_images ? row : 0;
        coord_atom_new.row(row) = atoms_config.positions.row(source_row);

        gpr::Index_t counter = 0;
        for (Eigen::Index n = 0; n < num_atoms; ++n) {
            if (*(atoms_config.is_frozen.data() + n) == MOVING_ATOM) {
                gpr::coord::set(
                    coord_atom_new, static_cast<gpr::Index_t>(row),
                    static_cast<gpr::Index_t>(n),
                    gpr::coord::at(unfreezed_atoms,
                                   static_cast<gpr::Index_t>(row), counter));
                ++counter;
            }
        }
    }
}

void ProblemSetUp::setPairtypeForMovingAtoms(
    const gpr::FieldMatrixIdx& atomtype_mov, gpr::Index_t& n_pt,
    gpr::FieldMatrixi& pairtype)
{
    Eigen::Index N_mov = atomtype_mov.size();
    for (Eigen::Index i = 0; i < N_mov - 1; ++i) {
        gpr::Index_t at_i = atomtype_mov(0, i);
        for (Eigen::Index j = i + 1; j < N_mov; ++j) {
            gpr::Index_t at_j = atomtype_mov(0, j);
            if (pairtype(at_i, at_j) == EMPTY) {
                ++n_pt;
                pairtype(at_i, at_j) = n_pt + EMPTY;
                pairtype(at_j, at_i) = n_pt + EMPTY;
            }
        }
    }
}

void ProblemSetUp::removeDuplicatedAtoms(
    const gpr::AtomsPositionAndType& moving_atoms,
    gpr::AtomsPositionAndType& active_atoms,
    gpr::AtomsPositionAndType& inactive_atoms)
{
    std::vector<gpr::Index_t> clones_act;
    std::vector<gpr::Index_t> clones_inact;
    Eigen::Index num_active_atoms = active_atoms.type.size();
    Eigen::Index num_inactive_atoms = inactive_atoms.type.size();
    Eigen::Index num_moving_atoms = moving_atoms.type.size();

    if (num_moving_atoms == 0) return;

    for (Eigen::Index m = 0; m < num_moving_atoms; ++m) {
        Eigen::Vector3d mov_at_pos = gpr::coord::at(moving_atoms.positions, m);
        for (Eigen::Index n = 0; n < num_active_atoms; ++n) {
            Eigen::Vector3d act_at_pos =
                gpr::coord::at(active_atoms.positions, n);
            if ((mov_at_pos - act_at_pos).norm() <= DBL_EPSILON) {
                clones_act.push_back(n);
            }
        }
        for (Eigen::Index n = 0; n < num_inactive_atoms; ++n) {
            Eigen::Vector3d inact_at_pos =
                gpr::coord::at(inactive_atoms.positions, n);
            if ((mov_at_pos - inact_at_pos).norm() <= DBL_EPSILON) {
                clones_inact.push_back(n);
            }
        }
    }

    // Sort and Unique to ensure safe backward deletion
    std::sort(clones_act.begin(), clones_act.end());
    auto last_act = std::unique(clones_act.begin(), clones_act.end());
    clones_act.erase(last_act, clones_act.end());

    std::sort(clones_inact.begin(), clones_inact.end());
    auto last_inact = std::unique(clones_inact.begin(), clones_inact.end());
    clones_inact.erase(last_inact, clones_inact.end());

    eraseClones(clones_act, active_atoms);
    eraseClones(clones_inact, inactive_atoms);
}

void ProblemSetUp::eraseClones(const std::vector<gpr::Index_t>& clones,
                               gpr::AtomsPositionAndType& atoms)
{
    if (!clones.empty()) {
        gpr::io::LogManager log_man;
        log_man << "Warning! Some (in)active frozen atoms were discovered as "
                   "duplicates of the moving atoms and will be removed from "
                   "the data sets..\n";
        for (int n = (int)clones.size() - 1; n >= 0; --n) {
            gpr::coord::deleteColumnAt(atoms.positions, clones[n]);
            gpr::field::deleteColumn(atoms.type, clones[n]);
        }
    }
}

void ProblemSetUp::calculateGeneralPotential(
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::vector3_reg (&cell_dimensions)[3],
    gpr::Observation& middle_point, pot::PotentialWrapper& general_potential,
    gpr::Index_t& num_of_calls, Eigen::Index batch_chunk)
{
    const Eigen::Index num_im = middle_point.R.rows();
    const Eigen::Index dim = middle_point.R.cols();
    const Eigen::Index num_atoms = atoms_config.is_frozen.size();
    gpr::Coord coord_atom_new;
    double box[9];

    box[0] = cell_dimensions[0](0);
    box[1] = cell_dimensions[0](1);
    box[2] = cell_dimensions[0](2);

    box[3] = cell_dimensions[1](0);
    box[4] = cell_dimensions[1](1);
    box[5] = cell_dimensions[1](2);

    box[6] = cell_dimensions[2](0);
    box[7] = cell_dimensions[2](1);
    box[8] = cell_dimensions[2](2);

    updateConf(middle_point.R, atoms_config, coord_atom_new);

    middle_point.E.resize(num_im, 1);
    middle_point.E.setZero();
    middle_point.G.resize(num_im, dim);
    middle_point.G.setZero();
    const Eigen::Index full_dim = coord_atom_new.cols();

    pot::OracleBatchLayout layout = pot::OracleBatchLayout::world(batch_chunk);
#ifdef GPR_HAVE_MPI
    if (layout.nprocs > 1) {
        // Trigger DistributedState::initialize() so the dup'd gpr_comm_ is
        // valid before any collective in this function uses it.
        gpr::linalg::DistributedState::instance().initialize();
        layout.comm = gpr::linalg::DistributedState::instance().world_comm();
    }
#endif
    // Independent images rotate through the communicator so that small
    // central stencils use every rank; the rotation is a function of the
    // call count, which every rank holds.
    layout.owner_offset =
        layout.nprocs > 1
            ? static_cast<int>(num_of_calls %
                               static_cast<gpr::Index_t>(layout.nprocs))
            : 0;

    // Owned images are evaluated in one call per group through the
    // potential's batch surface; a potential without one is walked image
    // by image. Every attempted image counts as one oracle call, so the
    // count a failure leaves behind is the number of geometries the
    // potential was asked for.
    std::vector<double> energies(static_cast<std::size_t>(num_im), 0.0);
    Eigen::MatrixXd gradients = Eigen::MatrixXd::Zero(num_im, full_dim);
    gpr::Index_t local_new_calls = 0;
    std::string failure;
    const auto nonfinite = [](double energy, const Eigen::RowVectorXd& grad) {
        return !std::isfinite(energy) || !grad.allFinite();
    };
    for (const auto& group: pot::ownedOracleGroups(num_im, layout)) {
        if (!failure.empty()) break;
        try {
            if (general_potential.hasForceBatch() && group.size() > 1) {
                const std::size_t B = group.size();
                const auto stride = static_cast<std::size_t>(full_dim);
                std::vector<double> R(B * stride);
                std::vector<double> F(B * stride,
                                      std::numeric_limits<double>::quiet_NaN());
                std::vector<double> U(B,
                                      std::numeric_limits<double>::quiet_NaN());
                for (std::size_t b = 0; b < B; ++b) {
                    const Eigen::Index n = group[b];
                    std::copy(coord_atom_new.row(n).data(),
                              coord_atom_new.row(n).data() + full_dim,
                              R.data() + b * stride);
                }
                local_new_calls += static_cast<gpr::Index_t>(B);
                general_potential.forceBatch(num_atoms, B, R.data(),
                                             atoms_config.atomicNrs.data(),
                                             F.data(), U.data(), nullptr, box);
                for (std::size_t b = 0; b < B; ++b) {
                    const Eigen::Index n = group[b];
                    energies[static_cast<std::size_t>(n)] = U[b];
                    gradients.row(n) = Eigen::Map<const Eigen::RowVectorXd>(
                        F.data() + b * stride, full_dim);
                    if (nonfinite(U[b], gradients.row(n)))
                        throw std::runtime_error(
                            "Potential evaluation returned nonfinite energy "
                            "or forces");
                }
            } else {
                for (const Eigen::Index n: group) {
                    ++local_new_calls;
                    double E_local = std::numeric_limits<double>::quiet_NaN();
                    Eigen::RowVectorXd G_local = Eigen::RowVectorXd::Constant(
                        full_dim, std::numeric_limits<double>::quiet_NaN());
                    general_potential.force(
                        num_atoms, coord_atom_new.row(n).data(),
                        atoms_config.atomicNrs.data(), G_local.data(), &E_local,
                        nullptr /*variance*/, box);
                    energies[static_cast<std::size_t>(n)] = E_local;
                    gradients.row(n) = G_local;
                    if (nonfinite(E_local, G_local))
                        throw std::runtime_error(
                            "Potential evaluation returned nonfinite energy "
                            "or forces");
                }
            }
        } catch (const std::exception& error) {
            failure = error.what();
            if (failure.empty()) failure = "Potential evaluation failed";
        } catch (...) {
            failure = "Potential evaluation raised a non-standard exception";
        }
    }

    // Publish failures before any value collective. All participants leave
    // through the same exception and count every attempted oracle call.
    const auto outcome = pot::agreeOracleBatchStatus(
        failure.empty() ? pot::OracleBatchStatus::Ok
                        : pot::OracleBatchStatus::Failed,
        failure, layout);
#ifdef GPR_HAVE_MPI
    if (layout.nprocs > 1) {
        gpr::Index_t global_calls = 0;
        MPI_Allreduce(&local_new_calls, &global_calls, 1, MPI_UINT32_T, MPI_SUM,
                      layout.comm);
        num_of_calls += global_calls;
    } else {
        num_of_calls += local_new_calls;
    }
#else
    num_of_calls += local_new_calls;
#endif
    if (outcome.status != pot::OracleBatchStatus::Ok) {
        middle_point.E.setConstant(std::numeric_limits<double>::quiet_NaN());
        middle_point.G.setConstant(std::numeric_limits<double>::quiet_NaN());
        throw std::runtime_error(outcome.message);
    }

    // Every rank holds the owners' values after the union; entries a rank
    // did not evaluate are positive zero; the bitwise union preserves the
    // owner's values without changing signed zeros.
    pot::allreduceOwnedOracleValues(energies, gradients, layout);

    // Forces of the moving atoms become the gradient rows of the
    // observation.
    for (Eigen::Index n = 0; n < num_im; ++n) {
        middle_point.E(n, 0) = energies[static_cast<std::size_t>(n)];
        gpr::Index_t counter = 0;
        for (Eigen::Index m = 0; m < num_atoms; ++m) {
            if (*(atoms_config.is_frozen.data() + m) == MOVING_ATOM) {
                middle_point.G(n, 3 * counter) = gradients(n, 3 * m);
                middle_point.G(n, 3 * counter + 1) = gradients(n, 3 * m + 1);
                middle_point.G(n, 3 * counter + 2) = gradients(n, 3 * m + 2);
                counter++;
            }
        }
        middle_point.G.row(n) *= -1.;
    }
}

void ProblemSetUp::initializeEnergyAndGradient(
    const gpr::FieldMatrixd& E_reference,
    const gpr::AtomsConfiguration& atoms_config,
    const gpr::vector3_reg (&system_size)[3], gpr::Observation& middle_point,
    pot::PotentialWrapper& general_potential, gpr::Index_t& num_of_calls)
{
    middle_point.E.resize(E_reference.rows(), E_reference.cols());
    middle_point.E.setZero();
    calculateGeneralPotential(atoms_config, system_size, middle_point,
                              general_potential, num_of_calls);
}

} /* namespace aux */
