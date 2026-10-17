// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "IRAAlign.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <set>
#include <utility>

#include "../prior/CovalentBondPrior.h"
#include "Distance.h"
#include "MinImage.h"

#ifdef WITH_IRA
extern "C" {
#include "iralib_interf.h"
}
#endif

namespace {
using PosMap = Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>>;
using BondSet = std::set<std::pair<int, int>>;

// Covalent bond graph from Cordero radii: a pair is bonded when its
// distance lies below kCovalentBondTolerance times the radius sum, the
// tolerance pymatgen's CovalentBondNN and RDKit's xyz2mol apply.
constexpr double kCovalentBondTolerance = 1.2;

BondSet covalentBonds(const PosMap& P, const std::vector<int>& types)
{
    BondSet bonds;
    const int nat = static_cast<int>(P.cols());
    for (int i = 0; i < nat; ++i) {
        for (int j = i + 1; j < nat; ++j) {
            const double cutoff =
                kCovalentBondTolerance * (gpr::priors::cordero_radius_angstrom(
                                              types[static_cast<size_t>(i)]) +
                                          gpr::priors::cordero_radius_angstrom(
                                              types[static_cast<size_t>(j)]));
            if ((P.col(i) - P.col(j)).norm() < cutoff) bonds.emplace(i, j);
        }
    }
    return bonds;
}

int bondChangeCount(const BondSet& a, const BondSet& b)
{
    int n = 0;
    for (const auto& e: a)
        n += b.count(e) == 0;
    for (const auto& e: b)
        n += a.count(e) == 0;
    return n;
}
}  // namespace

namespace aux {

EndpointAlignResult alignProductToReactant(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::vector<int>& reactant_types,
    const std::vector<int>& product_types, double kmax_factor)
{
    EndpointAlignResult res;
#ifdef WITH_IRA
    res.available = true;
    const int nat = static_cast<int>(reactant_types.size());
    if (static_cast<int>(product_types.size()) != nat ||
        reactant_positions.size() != 3 * nat ||
        product_positions.size() != 3 * nat || nat == 0) {
        res.error = -2;  // shape mismatch; not a libira failure
        return res;
    }

    // libira takes non-const pointers; work on copies. The flat xyzxyz
    // layout is the (3, nat) column-major array Fortran expects.
    std::vector<int> typ1(reactant_types), typ2(product_types);
    std::vector<double> c1(reactant_positions.data(),
                           reactant_positions.data() + 3 * nat);
    std::vector<double> c2(product_positions.data(),
                           product_positions.data() + 3 * nat);

    // Candidate central atoms: -1 in slot 0 means "use the geometric
    // center as origin", the equal-atom-count convention eOn's
    // IRACompare::match uses (indices are F-style otherwise).
    std::vector<int> cand1(static_cast<size_t>(nat), 0);
    std::vector<int> cand2(static_cast<size_t>(nat), 0);
    cand1[0] = -1;
    cand2[0] = -1;

    std::vector<double> rmat_buf(9, 0.0);
    std::vector<double> tr_buf(3, 0.0);
    std::vector<int> perm_buf(static_cast<size_t>(nat), 0);
    double hd = 0.0;
    int ierr = 0;
    double* rmat = rmat_buf.data();
    double* tr = tr_buf.data();
    int* perm = perm_buf.data();

    libira_match(nat, typ1.data(), c1.data(), cand1.data(), nat, typ2.data(),
                 c2.data(), cand2.data(), kmax_factor, &rmat, &tr, &perm, &hd,
                 &ierr);
    res.method = "ira_match";

    if (ierr != 0) {
        // Collinear structures (no IRA rotation basis) land here.
        // CShDA on geometric-center-recentered coordinates + a
        // single-shot SVD resolves permutation + translation for
        // endpoints that already share a rotational frame.
        std::vector<double> dists_buf(static_cast<size_t>(nat), 0.0);
        double* dists = dists_buf.data();
        int svd_err = 0;
        libira_cshda_svd(nat, typ1.data(), c1.data(), nat, typ2.data(),
                         c2.data(), /*dthr=*/999.9, /*recenter=*/1, &perm,
                         &dists, &rmat, &tr, &svd_err);
        if (svd_err == 0) {
            ierr = 0;
            hd = 0.0;
            for (int i = 0; i < nat; ++i)
                hd = std::max(hd, dists[i]);
            res.method = "cshda_svd";
        }
        if (dists != dists_buf.data()) std::free(dists);
    }

    res.error = ierr;
    if (ierr == 0) {
        res.hausdorff = hd;
        res.permutation.assign(perm, perm + nat);

        // Type consistency: the assignment must map like onto like.
        for (int i = 0; i < nat; ++i) {
            const int p = res.permutation[static_cast<size_t>(i)];
            if (p < 0 || p >= nat ||
                typ2[static_cast<size_t>(p)] != typ1[static_cast<size_t>(i)]) {
                res.error = -3;
                break;
            }
        }
    }

    if (res.error == 0) {
        res.applied = true;
        for (int k = 0; k < 9; ++k)
            res.rotation[static_cast<size_t>(k)] = rmat[k];
        for (int d = 0; d < 3; ++d)
            res.translation[static_cast<size_t>(d)] = tr[d];

        // Identity gate: consistently ordered inputs must pass through
        // bit-equal, so detect the identity assignment and skip the
        // floating-point transform entirely. The returned rmat is in C
        // row-major order (rmat[3*i + j] = R(i, j)) after libira's
        // final transpose; the SVD rotation carries ~1e-15 noise for
        // identical structures, hence the 1e-9 gate.
        bool perm_identity = true;
        for (int i = 0; i < nat; ++i) {
            if (res.permutation[static_cast<size_t>(i)] != i) {
                perm_identity = false;
                break;
            }
        }
        double dev = 0.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double ident = (i == j) ? 1.0 : 0.0;
                dev = std::max(dev, std::fabs(rmat[3 * i + j] - ident));
            }
            dev = std::max(dev, std::fabs(tr[i]));
        }

        if (perm_identity && dev < 1e-9) {
            res.identity = true;
        } else {
            // Apply the match exactly as documented by libira_match:
            //   coords2_new(:, i) = R * coords2(:, perm(i)) + tr
            res.aligned.resize(3 * nat);
            for (int i = 0; i < nat; ++i) {
                const int p = res.permutation[static_cast<size_t>(i)];
                for (int d = 0; d < 3; ++d) {
                    res.aligned[3 * i + d] = rmat[3 * d + 0] * c2[3 * p + 0] +
                                             rmat[3 * d + 1] * c2[3 * p + 1] +
                                             rmat[3 * d + 2] * c2[3 * p + 2] +
                                             tr[d];
                }
            }
        }
    }

    // libira's wrapper fills the caller buffers in place, but guard the
    // reallocation path the same way eOn does: replacement buffers come
    // from c_malloc on the Fortran side, so std::free matches.
    if (rmat != rmat_buf.data()) std::free(rmat);
    if (tr != tr_buf.data()) std::free(tr);
    if (perm != perm_buf.data()) std::free(perm);
#else
    (void)reactant_positions;
    (void)product_positions;
    (void)reactant_types;
    (void)product_types;
    (void)kmax_factor;
    res.error = -1;
#endif
    return res;
}

Eigen::VectorXd kabschAlignProductToReactant(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions)
{
    const Eigen::Index n = reactant_positions.size();
    if (n == 0 || n != product_positions.size() || n % 3 != 0) {
        return product_positions;
    }
    const int nat = static_cast<int>(n / 3);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> react(
        reactant_positions.data(), 3, nat);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> prod(
        product_positions.data(), 3, nat);

    const Eigen::Vector3d react_centroid = react.rowwise().mean();
    const Eigen::Vector3d prod_centroid = prod.rowwise().mean();
    const Eigen::Matrix<double, 3, Eigen::Dynamic> react_c =
        react.colwise() - react_centroid;
    const Eigen::Matrix<double, 3, Eigen::Dynamic> prod_c =
        prod.colwise() - prod_centroid;

    // Covariance of the centred clouds; the SVD gives the rotation that
    // minimises sum_i || R (prod_i - prod_c) - (react_i - react_c) ||^2.
    const Eigen::Matrix3d covariance = prod_c * react_c.transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
    // Reflection guard: force a proper rotation (det = +1) rather than a
    // roto-reflection, which would mirror the structure.
    d(2, 2) = (svd.matrixV() * svd.matrixU().transpose()).determinant() < 0.0
                  ? -1.0
                  : 1.0;
    const Eigen::Matrix3d rotation =
        svd.matrixV() * d * svd.matrixU().transpose();

    Eigen::VectorXd aligned(n);
    Eigen::Map<Eigen::Matrix<double, 3, Eigen::Dynamic>> out(aligned.data(), 3,
                                                             nat);
    out = (rotation * prod_c).colwise() + react_centroid;
    return aligned;
}

EndpointAlignResult alignProductToReactantMinDist(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::vector<int>& reactant_types,
    const std::vector<int>& product_types)
{
    EndpointAlignResult res;
    const Eigen::Index n = reactant_positions.size();
    const int nat = static_cast<int>(n / 3);
    if (n == 0 || n != product_positions.size() || n % 3 != 0 ||
        static_cast<int>(reactant_types.size()) != nat ||
        static_cast<int>(product_types.size()) != nat) {
        res.error = -2;  // shape mismatch
        return res;
    }
    res.available = true;

    // Anchor the rigid frame to the IDENTITY correspondence: the input
    // ordering is the authoritative chemical pairing, so the Kabsch rotation
    // is computed over the identity pairing. This removes a spurious frame
    // difference (mis-framed endpoints like collinear HCN or the spread-vs-
    // compact 03_h2co frames) WITHOUT coupling the rotation to the
    // permutation. That coupling is exactly what lets a free-rotation
    // RMSD/Hausdorff search (IRA) shuffle a reaction's equivalent atoms into
    // a lower-score but chemically wrong reordering.
    const Eigen::VectorXd aligned_id =
        kabschAlignProductToReactant(reactant_positions, product_positions);

    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> react(
        reactant_positions.data(), 3, nat);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> prod_id(
        aligned_id.data(), 3, nat);

    // Type-constrained minimum-total-distance assignment in the fixed
    // identity-anchored frame. A type mismatch is penalised above any
    // feasible same-type total, so the Hungarian only pairs like with like.
    Eigen::MatrixXd cost(nat, nat);
    double max_dist = 0.0;
    for (int i = 0; i < nat; ++i)
        for (int j = 0; j < nat; ++j)
            max_dist =
                std::max(max_dist, (react.col(i) - prod_id.col(j)).norm());
    const double type_penalty = (max_dist + 1.0) * (nat + 1);
    for (int i = 0; i < nat; ++i) {
        for (int j = 0; j < nat; ++j) {
            double d = (react.col(i) - prod_id.col(j)).norm();
            if (reactant_types[i] != product_types[j]) d += type_penalty;
            cost(i, j) = d;
        }
    }

    const std::vector<int> perm = aux::solve_assignment_indices(cost);
    if (static_cast<int>(perm.size()) != nat) {
        res.error = -4;  // solver failure
        return res;
    }
    for (int i = 0; i < nat; ++i) {
        if (perm[static_cast<size_t>(i)] < 0 ||
            perm[static_cast<size_t>(i)] >= nat ||
            product_types[static_cast<size_t>(perm[static_cast<size_t>(i)])] !=
                reactant_types[static_cast<size_t>(i)]) {
            res.error = -3;  // assignment crossed atom types
            return res;
        }
    }
    res.applied = true;
    res.permutation.assign(perm.begin(), perm.end());

    bool perm_identity = true;
    for (int i = 0; i < nat; ++i)
        if (perm[static_cast<size_t>(i)] != i) {
            perm_identity = false;
            break;
        }
    if (!perm_identity) {
        // A shorter total displacement is a valid re-pairing only when it
        // is the same reaction: the supplied correspondence states which
        // bonds form and which break, and minimum total distance across a
        // rearrangement swaps like atoms between partners into another
        // reaction (a proton relay through a second water becomes the
        // direct four-centre transfer, with fewer bond changes and a
        // higher barrier). Two correspondences describe one reaction when
        // they differ by a symmetry of an endpoint: the re-pairing stands
        // when the permutation maps the reactant's bond graph onto itself
        // (it renames equivalent reactant atoms, two carboxylate oxygens
        // or the hydrogens of a methyl group) or the product's. When the
        // two endpoints do not list the same elements in the same order
        // the input ordering is no correspondence and the assignment is
        // taken.
        Eigen::VectorXd prod_swapped(n);
        for (int i = 0; i < nat; ++i)
            for (int d = 0; d < 3; ++d)
                prod_swapped[3 * i + d] =
                    product_positions[3 * perm[static_cast<size_t>(i)] + d];
        const BondSet react_bonds = covalentBonds(react, reactant_types);
        const BondSet identity_bonds = covalentBonds(
            PosMap(product_positions.data(), 3, nat), product_types);
        const BondSet assigned_bonds =
            covalentBonds(PosMap(prod_swapped.data(), 3, nat), reactant_types);
        res.bond_changes_identity =
            bondChangeCount(react_bonds, identity_bonds);
        res.bond_changes_assigned =
            bondChangeCount(react_bonds, assigned_bonds);
        BondSet permuted_react_bonds;
        for (const auto& bond: react_bonds) {
            const int a = perm[static_cast<size_t>(bond.first)];
            const int b = perm[static_cast<size_t>(bond.second)];
            permuted_react_bonds.insert({std::min(a, b), std::max(a, b)});
        }
        const bool endpoint_symmetry = assigned_bonds == identity_bonds ||
                                       permuted_react_bonds == react_bonds;
        if (product_types == reactant_types && !endpoint_symmetry) {
            std::iota(res.permutation.begin(), res.permutation.end(), 0);
            perm_identity = true;
            res.bond_graph_kept_identity = true;
        }
    }

    if (perm_identity) {
        // Identity correspondence: keep the rigid reframe. A true no-op
        // (already a common frame) passes the product through bit-equal.
        res.method = "kabsch_identity";
        const double dev =
            (aligned_id - product_positions).cwiseAbs().maxCoeff();
        if (dev < 1e-9) {
            res.identity = true;
        } else {
            res.aligned = aligned_id;
        }
        double hd = 0.0;
        for (int i = 0; i < nat; ++i)
            hd = std::max(hd, (react.col(i) - prod_id.col(i)).norm());
        res.hausdorff = hd;
    } else {
        // Genuine re-pairing (scrambled input ordering): permute the product
        // then refine the rigid rotation once for the chosen pairing. The
        // assignment is not reopened, so there is no rotation/permutation
        // coupling.
        Eigen::VectorXd prod_perm(n);
        for (int i = 0; i < nat; ++i)
            for (int d = 0; d < 3; ++d)
                prod_perm[3 * i + d] =
                    product_positions[3 * perm[static_cast<size_t>(i)] + d];
        res.aligned =
            kabschAlignProductToReactant(reactant_positions, prod_perm);
        res.method = "kabsch_hungarian";
        Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> pa(
            res.aligned.data(), 3, nat);
        double hd = 0.0;
        for (int i = 0; i < nat; ++i)
            hd = std::max(hd, (react.col(i) - pa.col(i)).norm());
        res.hausdorff = hd;
    }
    return res;
}

Eigen::VectorXd unwrapEndpointsMinimumImage(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions, const std::array<double, 9>& cell)
{
    const Eigen::Index n = reactant_positions.size();
    if (n == 0 || n != product_positions.size() || n % 3 != 0 ||
        !gpr::geometry::cellIsMicLattice(cell.data())) {
        return product_positions;
    }
    const int nat = static_cast<int>(n / 3);
    const gpr::geometry::PairBox box(cell);
    Eigen::VectorXd unwrapped(n);
    for (int i = 0; i < nat; ++i) {
        const Eigen::Vector3d from = reactant_positions.segment<3>(3 * i);
        const Eigen::Vector3d to = product_positions.segment<3>(3 * i);
        unwrapped.segment<3>(3 * i) = from + box.displacement(from, to);
    }
    return unwrapped;
}

EndpointAlignResult alignProductPeriodicMinImage(
    const Eigen::VectorXd& reactant_positions,
    const Eigen::VectorXd& product_positions,
    const std::vector<int>& reactant_types,
    const std::vector<int>& product_types, const std::array<double, 9>& cell)
{
    EndpointAlignResult res;
    const Eigen::Index n = reactant_positions.size();
    const int nat = static_cast<int>(n / 3);
    if (n == 0 || n != product_positions.size() || n % 3 != 0 ||
        static_cast<int>(reactant_types.size()) != nat ||
        static_cast<int>(product_types.size()) != nat ||
        !gpr::geometry::cellIsMicLattice(cell.data())) {
        res.error = -2;
        return res;
    }
    res.available = true;
    const gpr::geometry::PairBox box(cell);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> react(
        reactant_positions.data(), 3, nat);
    Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> prod(
        product_positions.data(), 3, nat);

    auto mic_norm = [&](int i, int j) {
        return box.displacement(react.col(i), prod.col(j)).norm();
    };
    Eigen::MatrixXd cost(nat, nat);
    double max_dist = 0.0;
    for (int i = 0; i < nat; ++i)
        for (int j = 0; j < nat; ++j)
            max_dist = std::max(max_dist, mic_norm(i, j));
    const double type_penalty = (max_dist + 1.0) * (nat + 1);
    for (int i = 0; i < nat; ++i) {
        for (int j = 0; j < nat; ++j) {
            double d = mic_norm(i, j);
            if (reactant_types[static_cast<std::size_t>(i)] !=
                product_types[static_cast<std::size_t>(j)])
                d += type_penalty;
            cost(i, j) = d;
        }
    }
    const std::vector<int> perm = aux::solve_assignment_indices(cost);
    if (static_cast<int>(perm.size()) != nat) {
        res.error = -4;
        return res;
    }
    for (int i = 0; i < nat; ++i) {
        const int p = perm[static_cast<std::size_t>(i)];
        if (p < 0 || p >= nat ||
            product_types[static_cast<std::size_t>(p)] !=
                reactant_types[static_cast<std::size_t>(i)]) {
            res.error = -3;
            return res;
        }
    }
    res.applied = true;
    res.method = "periodic_min_image";
    res.permutation.assign(perm.begin(), perm.end());

    bool perm_identity = true;
    for (int i = 0; i < nat; ++i)
        if (perm[static_cast<std::size_t>(i)] != i) {
            perm_identity = false;
            break;
        }

    auto bonds_of = [&](const Eigen::VectorXd& flat,
                        const std::vector<int>& types) {
        BondSet bonds;
        Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> P(
            flat.data(), 3, nat);
        for (int i = 0; i < nat; ++i) {
            for (int j = i + 1; j < nat; ++j) {
                const double cutoff =
                    kCovalentBondTolerance *
                    (gpr::priors::cordero_radius_angstrom(
                         types[static_cast<std::size_t>(i)]) +
                     gpr::priors::cordero_radius_angstrom(
                         types[static_cast<std::size_t>(j)]));
                if (box.displacement(P.col(i), P.col(j)).norm() < cutoff)
                    bonds.emplace(i, j);
            }
        }
        return bonds;
    };

    if (!perm_identity) {
        Eigen::VectorXd prod_swapped(n);
        for (int i = 0; i < nat; ++i)
            prod_swapped.segment<3>(3 * i) =
                product_positions.segment<3>(3 * perm[static_cast<std::size_t>(i)]);
        const BondSet react_bonds = bonds_of(reactant_positions, reactant_types);
        const BondSet identity_bonds = bonds_of(product_positions, product_types);
        const BondSet assigned_bonds = bonds_of(prod_swapped, reactant_types);
        res.bond_changes_identity = bondChangeCount(react_bonds, identity_bonds);
        res.bond_changes_assigned = bondChangeCount(react_bonds, assigned_bonds);
        BondSet permuted_react_bonds;
        for (const auto& bond: react_bonds) {
            const int a = perm[static_cast<std::size_t>(bond.first)];
            const int b = perm[static_cast<std::size_t>(bond.second)];
            permuted_react_bonds.insert({std::min(a, b), std::max(a, b)});
        }
        const bool endpoint_symmetry = assigned_bonds == identity_bonds ||
                                       permuted_react_bonds == react_bonds;
        if (product_types == reactant_types && !endpoint_symmetry) {
            std::iota(res.permutation.begin(), res.permutation.end(), 0);
            perm_identity = true;
            res.bond_graph_kept_identity = true;
        }
    }

    Eigen::VectorXd chosen = product_positions;
    if (!perm_identity) {
        for (int i = 0; i < nat; ++i)
            chosen.segment<3>(3 * i) = product_positions.segment<3>(
                3 * res.permutation[static_cast<std::size_t>(i)]);
    }
    const Eigen::VectorXd unwrapped =
        unwrapEndpointsMinimumImage(reactant_positions, chosen, cell);
    double hd = 0.0;
    for (int i = 0; i < nat; ++i)
        hd = std::max(hd, (react.col(i) - unwrapped.segment<3>(3 * i)).norm());
    res.hausdorff = hd;
    if (perm_identity &&
        (unwrapped - product_positions).cwiseAbs().maxCoeff() < 1e-9) {
        res.identity = true;
    } else {
        res.aligned = unwrapped;
    }
    return res;
}

}  // namespace aux
