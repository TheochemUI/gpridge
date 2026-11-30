// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Endpoint pre-assignment for gprn via the IRA library (Gunde et al.,
// Iterative Rotations and Assignments). Solves the joint rotation +
// permutation + translation matching of a product structure onto the
// reactant frame, so that linear / IDPP / SIDPP interpolation between
// the two endpoints connects physically corresponding atoms. Mirrors
// eOn's IRACompare::match usage of libira_match.

#ifndef GPR_AUXILIARY_IRAALIGN_H_
#define GPR_AUXILIARY_IRAALIGN_H_

#include <Eigen/Dense>
#include <array>
#include <vector>

#include "MinImage.h"

namespace aux {

struct EndpointAlignResult {
    bool available = false;        //!< built with WITH_IRA and libira linked
    bool applied = false;          //!< libira_match succeeded (error == 0)
    bool identity = false;         //!< identity assignment found: the caller
                                   //!< MUST keep the original product
                                   //!< coordinates (bit-equal pass-through)
    double hausdorff = 0.0;        //!< Hausdorff distance after alignment
    int error = 0;                 //!< 0 on success; libira cerr or local code
    std::vector<int> permutation;  //!< 0-based map: reactant slot i takes
                                   //!< product atom permutation[i]
    Eigen::VectorXd aligned;       //!< product mapped onto the reactant frame
                                   //!< (flat 3N, xyzxyz); empty when identity
    std::array<double, 9> rotation{1.0, 0.0, 0.0, 0.0, 1.0,
                                   0.0, 0.0, 0.0, 1.0};  //!< row-major R
    std::array<double, 3> translation{0.0, 0.0, 0.0};
    const char* method = "none";    //!< "ira_match" or "cshda_svd"
    int bond_changes_identity = 0;  //!< covalent bond changes R->P under
                                    //!< the input ordering
    int bond_changes_assigned = 0;  //!< the same under the min-distance
                                    //!< assignment
    bool bond_graph_kept_identity = false;  //!< assignment rejected: it
                                            //!< is no symmetry of either
                                            //!< endpoint's bond graph
};

//! Match the product endpoint onto the reactant frame.
//!
//! Coordinates are flat 3N arrays (xyzxyz), which is exactly the
//! Fortran-side (3, nat) column-major layout libira expects. Types are
//! atomic numbers per endpoint in that endpoint's own file order.
//! kmax_factor is libira_match's km_factor (must exceed 1.0; the IRA
//! examples and eOn's tests use values in [1.0, 10.0], default 1.8).
//!
//! When the assignment comes back as the identity (permutation[i] == i,
//! rotation within 1e-9 of I, translation within 1e-9 of 0) the result
//! sets identity=true and leaves `aligned` empty: consistently ordered
//! inputs pass through without picking up floating-point noise from
//! the rotation product.
//!
//! Collinear molecules (e.g. HCN) have no IRA rotation basis, so
//! libira_match reports "no basis could be found"; the helper then
//! falls back to libira_cshda_svd (geometric-center CShDA assignment +
//! single-shot SVD), which resolves permutations and translations in
//! an already rotation-consistent frame -- exactly the scrambled-order
//! endpoint case.
EndpointAlignResult alignProductToReactant(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::vector<int>& reactant_types,
    const std::vector<int>& product_types, double kmax_factor = 1.8);

//! Rigid (rotation + translation) alignment of the product endpoint onto
//! the reactant frame using the identity atom correspondence (rgmin's
//! rgmin_rigid_align, the Horn quaternion solution of the Wahba problem,
//! over flat 3N xyzxyz coordinates).
//!
//! Unlike alignProductToReactant this never permutes atoms. A reaction
//! whose endpoints are written in a rotated or translated frame (e.g. a
//! .con where the heavy atoms appear swapped end-to-end, as in the HCN /
//! HNC isomerisation) still interpolates physically because the rigid
//! transform removes the spurious frame difference; at the same time the
//! input atom identities are preserved, so a reaction whose endpoints
//! share an atom-type multiset (the migrating vs spectator hydrogens of a
//! tautomerisation) is never re-indexed into a different reaction. Rigid
//! motion is an energy-invariant symmetry operation, so the product's
//! internal geometry is unchanged.
//!
//! Returns the flat 3N aligned product. On a size mismatch or an empty /
//! non-multiple-of-three input the product is returned unchanged.
Eigen::VectorXd kabschAlignProductToReactant(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions);

//! RMSD after the same rigid alignment, sqrt(sum_i norm(R m_i + t - r_i)^2 /
//! n_atoms) in the given atom order. NaN on a size mismatch, an empty or
//! non-multiple-of-three input, or a non-finite coordinate.
double rigidAlignedRmsd(const Eigen::VectorXd& reference,
                        const Eigen::VectorXd& mobile);

//! Endpoint correspondence by minimum total displacement, computed
//! consistently.
//!
//! Anchors the rigid alignment to the IDENTITY atom correspondence (a Kabsch
//! rotation over the input pairing), then solves the type-constrained
//! minimum-total-distance assignment (Hungarian) in that fixed frame.
//! Decoupling the rotation from the permutation is what makes the result
//! consistent: a free-rotation RMSD/Hausdorff search (IRA) co-optimises both
//! and shuffles a reaction's equivalent atoms into a lower-score but
//! chemically wrong reordering. Minimising total distance in the
//! identity-anchored frame re-pairs atoms that are closer to a different
//! partner; the re-pairing is kept only when the permutation maps the
//! covalent bond graph (Cordero radii, 1.2 tolerance) of the reactant or of
//! the product onto itself, so equivalent atoms of an endpoint may be
//! renamed while the reaction stays that of the supplied ordering.
//! Endpoints that do not list the same elements in the same order have no
//! supplied correspondence and take the assignment.
//!
//! Needs no IRA: pure Eigen Kabsch + Hungarian, so it is always available
//! and deterministic. Returns identity=true for a bit-equal pass-through.
EndpointAlignResult alignProductToReactantMinDist(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::vector<int>& reactant_types,
    const std::vector<int>& product_types);

//! Place each product atom on the minimum image relative to the reactant
//! atom in the same slot. No rotation and no permutation: a periodic cell
//! is not free to rotate, and a fixed atom stays on its site.
Eigen::VectorXd unwrapEndpointsMinimumImage(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::array<double, 9>& cell);

//! Same correspondence as alignProductToReactantMinDist, with minimum-image
//! distances and no rigid rotation. `aligned` is the unwrapped product.
EndpointAlignResult alignProductPeriodicMinImage(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::vector<int>& reactant_types,
    const std::vector<int>& product_types, const std::array<double, 9>& cell);

}  // namespace aux

#endif  // GPR_AUXILIARY_IRAALIGN_H_
