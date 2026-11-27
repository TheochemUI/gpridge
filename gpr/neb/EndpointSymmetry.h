// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_NEB_ENDPOINTSYMMETRY_H_
#define GPR_NEB_ENDPOINTSYMMETRY_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace gpr::neb {

/// A symmetry of an isolated molecule that exchanges the two endpoints of a
/// band:
///
///   x'_a = Q x_{p(a)} + t,
///
/// with p a permutation of like atoms and Q orthogonal. A potential that is
/// invariant under relabelling identical atoms and under rigid motion
/// (improper motion too when det Q = -1) satisfies E(x') = E(x) and
/// grad E(x')_a = Q grad E(x)_{p(a)} at every x, so one measured energy and
/// gradient row yields a second exact row at x'. For a degenerate
/// rearrangement the minimum-energy path is mapped onto itself in reverse,
/// and the second row lands on the half of the band the first did not
/// measure. The force covariance this relies on is that of Glielmo, Sollich
/// and De Vita, DOI 10.1103/PhysRevB.95.214302.
struct EndpointSymmetry {
    std::vector<int> permutation;
    Eigen::Matrix3d orthogonal = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    /// Labelled displacement between the mapped reactant and the product.
    double forward_residual = std::numeric_limits<double>::quiet_NaN();
    /// Labelled displacement between the mapped product and the reactant.
    double reverse_residual = std::numeric_limits<double>::quiet_NaN();

    [[nodiscard]] bool empty() const noexcept
    {
        return permutation.empty();
    }

    /// How closely the operation is known: the larger endpoint residual.
    /// An image this close to a row is that row, up to the endpoints'
    /// own mismatch.
    [[nodiscard]] double resolution() const noexcept
    {
        return std::max(forward_residual, reverse_residual);
    }

    [[nodiscard]] Eigen::VectorXd mapPositions(const Eigen::VectorXd& x) const
    {
        return mapVector(x, true);
    }

    [[nodiscard]] Eigen::VectorXd mapGradient(const Eigen::VectorXd& g) const
    {
        return mapVector(g, false);
    }

private:
    [[nodiscard]] Eigen::VectorXd mapVector(const Eigen::VectorXd& v,
                                            bool translate) const
    {
        const auto nat = static_cast<Eigen::Index>(permutation.size());
        if (v.size() != 3 * nat)
            throw std::invalid_argument(
                "EndpointSymmetry: vector length does not match the "
                "permutation");
        Eigen::VectorXd out(v.size());
        for (Eigen::Index a = 0; a < nat; ++a) {
            const Eigen::Index source =
                permutation[static_cast<std::size_t>(a)];
            Eigen::Vector3d mapped = orthogonal * v.segment<3>(3 * source);
            if (translate) mapped += translation;
            out.segment<3>(3 * a) = mapped;
        }
        return out;
    }
};

namespace detail {

/// Largest, over elements, of the mean displacement of that element's atoms
/// with the atom labels held fixed: the EMD trust metric's form under the
/// identity assignment, in the same units.
inline double labelledElementDisplacement(
    const Eigen::VectorXd& a, const Eigen::VectorXd& b,
    const std::vector<int>& atomic_numbers)
{
    std::map<int, std::pair<double, int>> per_element;
    for (std::size_t atom = 0; atom < atomic_numbers.size(); ++atom) {
        const auto row = static_cast<Eigen::Index>(3 * atom);
        auto& slot = per_element[atomic_numbers[atom]];
        slot.first += (a.segment<3>(row) - b.segment<3>(row)).norm();
        ++slot.second;
    }
    double worst = 0.0;
    for (const auto& [element, slot]: per_element) {
        (void)element;
        worst = std::max(worst, slot.first / slot.second);
    }
    return worst;
}

}  // namespace detail

/// The endpoint-exchanging symmetry with permutation @p permutation
/// (slot a of the mapped geometry takes atom permutation[a]). Q and t are the
/// orthogonal Procrustes fit of the permuted reactant onto the product, which
/// is optimal over proper and improper rotations alike; the fit is exact for a
/// degenerate reaction whose endpoints are symmetry images. Throws when the
/// permutation is not a non-identity bijection of like atoms.
inline EndpointSymmetry endpointSymmetryFromPermutation(
    const std::vector<int>& permutation, const Eigen::VectorXd& reactant,
    const Eigen::VectorXd& product, const std::vector<int>& atomic_numbers)
{
    const std::size_t nat = atomic_numbers.size();
    if (nat < 2 || permutation.size() != nat ||
        reactant.size() != static_cast<Eigen::Index>(3 * nat) ||
        product.size() != reactant.size())
        throw std::invalid_argument(
            "endpoint symmetry: the permutation, the atomic numbers and both "
            "endpoints must describe the same atoms");
    std::vector<char> seen(nat, 0);
    bool identity = true;
    for (std::size_t a = 0; a < nat; ++a) {
        const int source = permutation[a];
        if (source < 0 || static_cast<std::size_t>(source) >= nat ||
            seen[static_cast<std::size_t>(source)])
            throw std::invalid_argument(
                "endpoint symmetry: the permutation is not a bijection");
        seen[static_cast<std::size_t>(source)] = 1;
        if (atomic_numbers[static_cast<std::size_t>(source)] !=
            atomic_numbers[a])
            throw std::invalid_argument(
                "endpoint symmetry: the permutation exchanges unlike atoms");
        identity = identity && static_cast<std::size_t>(source) == a;
    }
    if (identity)
        throw std::invalid_argument(
            "endpoint symmetry: the identity permutation exchanges nothing");

    EndpointSymmetry symmetry;
    symmetry.permutation = permutation;
    Eigen::Matrix<double, 3, Eigen::Dynamic> source(3, nat);
    Eigen::Matrix<double, 3, Eigen::Dynamic> target(3, nat);
    for (std::size_t a = 0; a < nat; ++a) {
        source.col(static_cast<Eigen::Index>(a)) =
            reactant.segment<3>(3 * permutation[a]);
        target.col(static_cast<Eigen::Index>(a)) =
            product.segment<3>(static_cast<Eigen::Index>(3 * a));
    }
    const Eigen::Vector3d source_centroid = source.rowwise().mean();
    const Eigen::Vector3d target_centroid = target.rowwise().mean();
    const Eigen::Matrix3d covariance =
        (source.colwise() - source_centroid) *
        (target.colwise() - target_centroid).transpose();
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
    symmetry.orthogonal = svd.matrixV() * svd.matrixU().transpose();
    symmetry.translation =
        target_centroid - symmetry.orthogonal * source_centroid;
    symmetry.forward_residual = detail::labelledElementDisplacement(
        symmetry.mapPositions(reactant), product, atomic_numbers);
    symmetry.reverse_residual = detail::labelledElementDisplacement(
        symmetry.mapPositions(product), reactant, atomic_numbers);
    return symmetry;
}

/// endpointSymmetryFromPermutation, refused unless the operation carries each
/// endpoint to within @p radius of the other: only then do the mirrored rows
/// of one basin sit inside the trust region of the other's images.
inline EndpointSymmetry requireEndpointSymmetry(
    const std::vector<int>& permutation, const Eigen::VectorXd& reactant,
    const Eigen::VectorXd& product, const std::vector<int>& atomic_numbers,
    double radius)
{
    EndpointSymmetry symmetry = endpointSymmetryFromPermutation(
        permutation, reactant, product, atomic_numbers);
    if (!(symmetry.forward_residual <= radius) ||
        !(symmetry.reverse_residual <= radius)) {
        std::ostringstream message;
        message << "endpoint symmetry: the operation maps the reactant "
                << symmetry.forward_residual << " A and the product "
                << symmetry.reverse_residual
                << " A from the other endpoint, beyond the trust radius "
                << radius << " A";
        throw std::invalid_argument(message.str());
    }
    return symmetry;
}

}  // namespace gpr::neb

#endif  // GPR_NEB_ENDPOINTSYMMETRY_H_
