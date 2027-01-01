// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "IRAAlign.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <rgdesc.h>
#include <set>
#include <utility>

#include "../prior/CovalentBondPrior.h"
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

BondSet covalentBonds(const PosMap& P, const std::vector<int>& types,
                      const gpr::geometry::PairBox& box)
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
            if (box.displacement(P.col(i), P.col(j)).norm() < cutoff)
                bonds.emplace(i, j);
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
BondSet relabel(const BondSet& bonds, const std::vector<int>& permutation)
{
    BondSet result;
    for (const auto& [i, j]: bonds) {
        const auto [a, b] = std::minmax(permutation[i], permutation[j]);
        result.emplace(a, b);
    }
    return result;
}

// Map each reactant slot to a product atom of the same species. The rigid
// frame is fixed before assignment. Only the distance sees periodicity.
aux::EndpointAlignResult assignEndpoints(
    const Eigen::VectorXd& reactant, const Eigen::VectorXd& product,
    const Eigen::VectorXd& placed, const std::vector<int>& reactant_types,
    const std::vector<int>& product_types, const double* cell = nullptr)
{
    aux::EndpointAlignResult res;
    res.available = true;
    const auto n = reactant_types.size();
    const std::vector<std::uint32_t> left(reactant_types.begin(),
                                          reactant_types.end());
    const std::vector<std::uint32_t> right(product_types.begin(),
                                           product_types.end());
    auto cloud = [&](const double* xyz, const std::uint32_t* species) {
        rgdesc_align_cloud_t points{};
        points.version = RGDESC_VERSION_INIT;
        points.n_atoms = n;
        points.positions = xyz;
        points.species = species;
        points.cell = cell;
        if (cell) {
            const auto axes = gpr::geometry::cellPeriodicAxes(cell);
            std::copy(axes.begin(), axes.end(), points.periodic);
        }
        return points;
    };
    const auto reference = cloud(reactant.data(), left.data());
    const auto mobile = cloud(placed.data(), right.data());
    rgdesc_align_assign_config_t config{};
    config.version = RGDESC_VERSION_INIT;
    config.cost = 1;  // Minimize the sum of distances in the input units.
    std::vector<std::size_t> rows(n), columns(n);
    std::vector<double> distances(n);
    rgdesc_align_assign_out_t pairs{};
    pairs.version = RGDESC_VERSION_INIT;
    pairs.capacity = n;
    pairs.reference_index = rows.data();
    pairs.mobile_index = columns.data();
    pairs.distances = distances.data();
    if (rgdesc_align_assign(&reference, &mobile, &config, &pairs) != RGDESC_OK) {
        res.error = -4;
        return res;
    }
    // A partial matching is valid for clouds with unequal species counts.
    // A reaction path needs one partner for every atom.
    if (pairs.count != n) {
        res.error = -3;
        return res;
    }
    res.applied = true;
    auto& perm = res.permutation;
    perm.resize(n);
    for (std::size_t i = 0; i < n; ++i)
        perm[rows[i]] = static_cast<int>(columns[i]);
    if (std::is_sorted(perm.begin(), perm.end())) return res;

    // A permutation can turn a proton relay into a direct transfer. When
    // the input order pairs like atoms, accept only a symmetry of either
    // endpoint. Compare edges in product numbering so each graph is built
    // once, on the original coordinates.
    gpr::geometry::PairBox box;
    if (cell) box.reset(cell);
    const auto initial =
        covalentBonds(PosMap(reactant.data(), 3, n), reactant_types, box);
    const auto final =
        covalentBonds(PosMap(product.data(), 3, n), product_types, box);
    const auto mapped = relabel(initial, perm);
    res.bond_changes_identity = bondChangeCount(initial, final);
    res.bond_changes_assigned = bondChangeCount(mapped, final);
    if (reactant_types == product_types && mapped != initial &&
        relabel(final, perm) != final) {
        std::iota(perm.begin(), perm.end(), 0);
        res.bond_graph_kept_identity = true;
    }
    return res;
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
    const std::size_t n_atoms = reactant_types.size();
    // Reject an empty system before libira: cshda_svd recenters with a
    // division by nat. Also reject a count whose 3 * nat multiply cannot
    // fit in the signed size passed to libira.
    if (n_atoms == 0 ||
        n_atoms >
            static_cast<std::size_t>(std::numeric_limits<int>::max()) / 3 ||
        product_types.size() != n_atoms ||
        reactant_positions.size() != static_cast<Eigen::Index>(3 * n_atoms) ||
        product_positions.size() != static_cast<Eigen::Index>(3 * n_atoms)) {
        res.error = -2;  // shape mismatch; not a libira failure
        return res;
    }
    if (!std::isfinite(kmax_factor) || !(kmax_factor > 1.0) ||
        !reactant_positions.allFinite() || !product_positions.allFinite()) {
        res.error = -5;  // non-finite input, or kmax_factor <= 1
        return res;
    }
    const int nat = static_cast<int>(n_atoms);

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

        // Type consistency and a real permutation: every product atom is
        // used once, and the assignment maps like onto like.
        std::vector<char> seen(static_cast<std::size_t>(nat), 0);
        for (int i = 0; i < nat; ++i) {
            const int p = res.permutation[static_cast<size_t>(i)];
            if (p < 0 || p >= nat || seen[static_cast<std::size_t>(p)] != 0 ||
                typ2[static_cast<size_t>(p)] != typ1[static_cast<size_t>(i)]) {
                res.error = -3;
                break;
            }
            seen[static_cast<std::size_t>(p)] = 1;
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
        reactant_types.size() != static_cast<std::size_t>(nat) ||
        product_types.size() != static_cast<std::size_t>(nat)) {
        res.error = -2;  // shape mismatch
        return res;
    }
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

    res = assignEndpoints(reactant_positions, product_positions, aligned_id,
                          reactant_types, product_types);
    if (!res.applied) return res;
    const auto& perm = res.permutation;
    if (std::is_sorted(perm.begin(), perm.end())) {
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
        res.method = "kabsch_min_distance";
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
        reactant_types.size() != static_cast<std::size_t>(nat) ||
        product_types.size() != static_cast<std::size_t>(nat) ||
        !gpr::geometry::cellIsMicLattice(cell.data())) {
        res.error = -2;
        return res;
    }
    res = assignEndpoints(reactant_positions, product_positions,
                          product_positions, reactant_types, product_types,
                          cell.data());
    if (!res.applied) return res;
    res.method = "periodic_min_image";
    const PosMap react(reactant_positions.data(), 3, nat);
    const bool perm_identity =
        std::is_sorted(res.permutation.begin(), res.permutation.end());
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
