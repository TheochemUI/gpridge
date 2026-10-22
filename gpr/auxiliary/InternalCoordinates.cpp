// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "InternalCoordinates.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include "MinImage.h"

namespace gpr {
namespace geometry {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

void validateAtomIndex(int atom, int n_atoms)
{
    if (atom < 0 || atom >= n_atoms) {
        throw std::invalid_argument(
            "internal coordinate atom index is invalid");
    }
}

void validateMovingAtoms(int n_atoms, const std::vector<char>& moving_atoms)
{
    if (!moving_atoms.empty() &&
        static_cast<int>(moving_atoms.size()) != n_atoms) {
        throw std::invalid_argument(
            "internal coordinate moving-atom mask size mismatch");
    }
}

void validateGeometryPositions(int n_atoms, const Eigen::VectorXd& positions)
{
    if (n_atoms < 0) {
        throw std::invalid_argument(
            "internal coordinate atom count is invalid");
    }
    if (positions.size() != static_cast<Eigen::Index>(3 * n_atoms) ||
        !positions.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate geometry has invalid shape or values");
    }
}

bool atomIsMoving(int atom, const std::vector<char>& moving_atoms)
{
    return moving_atoms.empty() ||
           moving_atoms[static_cast<std::size_t>(atom)] != 0;
}

Eigen::Vector3d atomPosition(const Eigen::VectorXd& x, int atom)
{
    if (atom < 0 || static_cast<Eigen::Index>(3 * atom + 2) >= x.size()) {
        throw std::invalid_argument(
            "internal coordinate atom index is invalid");
    }
    Eigen::Vector3d out;
    out << x[3 * atom], x[3 * atom + 1], x[3 * atom + 2];
    return out;
}

void addAtomGradient(Eigen::VectorXd& gradient, int atom,
                     const Eigen::Vector3d& value)
{
    if (atom < 0 ||
        static_cast<Eigen::Index>(3 * atom + 2) >= gradient.size()) {
        throw std::invalid_argument(
            "internal coordinate atom index is invalid");
    }
    gradient.segment<3>(3 * atom) += value;
}

double primitiveValue(const PrimitiveInternal& primitive,
                      const Eigen::VectorXd& x, const PairBox& box)
{
    if (primitive.kind == PrimitiveKind::Bond) {
        const auto a = atomPosition(x, primitive.atoms[0]);
        const auto b = atomPosition(x, primitive.atoms[1]);
        const double r = box.displacement(a, b).norm();
        if (r <= std::numeric_limits<double>::min()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate bond has zero length");
        }
        return r;
    }
    if (primitive.kind == PrimitiveKind::Angle) {
        const auto a = atomPosition(x, primitive.atoms[0]);
        const auto b = atomPosition(x, primitive.atoms[1]);
        const auto c = atomPosition(x, primitive.atoms[2]);
        const auto u = box.displacement(b, a);
        const auto v = box.displacement(b, c);
        const double denom = u.norm() * v.norm();
        if (denom <= std::numeric_limits<double>::min()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate angle has zero-length leg");
        }
        return std::atan2(u.cross(v).norm(), u.dot(v));
    }
    if (primitive.kind == PrimitiveKind::LinearBend) {
        const auto a = atomPosition(x, primitive.atoms[0]);
        const auto b = atomPosition(x, primitive.atoms[1]);
        const auto c = atomPosition(x, primitive.atoms[2]);
        const auto u = box.displacement(b, a);
        const auto v = box.displacement(b, c);
        const double ru = u.norm();
        const double rv = v.norm();
        if (ru <= std::numeric_limits<double>::min() ||
            rv <= std::numeric_limits<double>::min()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has zero-length leg");
        }
        return primitive.reference.dot(u / ru + v / rv);
    }

    const auto a = atomPosition(x, primitive.atoms[0]);
    const auto b = atomPosition(x, primitive.atoms[1]);
    const auto c = atomPosition(x, primitive.atoms[2]);
    const auto d = atomPosition(x, primitive.atoms[3]);
    const auto dx1 = box.displacement(a, b);
    const auto dx2 = box.displacement(b, c);
    const auto dx3 = box.displacement(c, d);
    const auto n1 = dx1.cross(dx2);
    const auto n2 = dx2.cross(dx3);
    const double numer = dx2.dot(n1.cross(n2));
    const double denom = dx2.norm() * n1.dot(n2);
    const double norm2 = numer * numer + denom * denom;
    if (norm2 <= std::numeric_limits<double>::min()) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has degenerate plane");
    }
    return std::atan2(numer, denom);
}

void primitiveGradient(const PrimitiveInternal& primitive,
                       const Eigen::VectorXd& x, const PairBox& box,
                       Eigen::VectorXd& gradient)
{
    if (gradient.size() != x.size()) {
        gradient.resize(x.size());
    }
    gradient.setZero();
    if (primitive.kind == PrimitiveKind::Bond) {
        const int ia = primitive.atoms[0];
        const int ib = primitive.atoms[1];
        const Eigen::Vector3d a = atomPosition(x, ia);
        const Eigen::Vector3d b = atomPosition(x, ib);
        const Eigen::Vector3d d = box.displacement(a, b);
        const double r = d.norm();
        if (r <= std::numeric_limits<double>::min()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate bond has zero length");
        }
        addAtomGradient(gradient, ia, -d / r);
        addAtomGradient(gradient, ib, d / r);
        return;
    }

    if (primitive.kind == PrimitiveKind::Angle) {
        const int ia = primitive.atoms[0];
        const int ib = primitive.atoms[1];
        const int ic = primitive.atoms[2];
        const Eigen::Vector3d a = atomPosition(x, ia);
        const Eigen::Vector3d b = atomPosition(x, ib);
        const Eigen::Vector3d c = atomPosition(x, ic);
        const Eigen::Vector3d u = box.displacement(b, a);
        const Eigen::Vector3d v = box.displacement(b, c);
        const double ru = u.norm();
        const double rv = v.norm();
        const double denom = ru * rv;
        if (denom <= std::numeric_limits<double>::min()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate angle has zero-length leg");
        }
        const Eigen::Vector3d cross = u.cross(v);
        const double cross_norm = cross.norm();
        const double sin_theta = cross_norm / denom;
        const double sin2 = sin_theta * sin_theta;
        if (angleIsCollinear(sin2)) {
            // Cone point of the angle. With a bending-plane reference n0
            // (recorded from a geometry where the triple is bent), the
            // one-sided limit along the in-plane transverse direction
            // p = n0 x u_hat is finite: both end atoms bend toward the same
            // side of the axis, so d theta / d a = -p/|u|,
            // d theta / d c = -p/|v|, d theta / d b = -(sum).
            // Without a reference the direction is undefined.
            if (primitive.reference.squaredNorm() > 0.0) {
                const Eigen::Vector3d uh = u / ru;
                Eigen::Vector3d p = primitive.reference.cross(uh);
                const double pn = p.norm();
                if (pn > std::numeric_limits<double>::min()) {
                    p /= pn;
                    const Eigen::Vector3d da = -p / ru;
                    const Eigen::Vector3d dc = -p / rv;
                    addAtomGradient(gradient, ia, da);
                    addAtomGradient(gradient, ib, -da - dc);
                    addAtomGradient(gradient, ic, dc);
                    return;
                }
            }
            throw UndefinedInternalCoordinate(
                "internal coordinate angle is collinear");
        }
        // Each end-atom derivative is perpendicular to its bond and
        // has magnitude 1 / bond length, including near-linear bends.
        const Eigen::Vector3d normal = cross / cross_norm;
        const Eigen::Vector3d dtheta_du = (u / ru).cross(normal) / ru;
        const Eigen::Vector3d dtheta_dv = normal.cross(v / rv) / rv;
        addAtomGradient(gradient, ia, dtheta_du);
        addAtomGradient(gradient, ib, -dtheta_du - dtheta_dv);
        addAtomGradient(gradient, ic, dtheta_dv);
        return;
    }

    if (primitive.kind == PrimitiveKind::LinearBend) {
        // d(n . u_hat)/da = (I - u_hat u_hat^T) n / |u|; same for v at c;
        // atom b carries minus the sum. Smooth for every non-degenerate leg.
        const int ia = primitive.atoms[0];
        const int ib = primitive.atoms[1];
        const int ic = primitive.atoms[2];
        const Eigen::Vector3d a = atomPosition(x, ia);
        const Eigen::Vector3d b = atomPosition(x, ib);
        const Eigen::Vector3d c = atomPosition(x, ic);
        const Eigen::Vector3d u = box.displacement(b, a);
        const Eigen::Vector3d v = box.displacement(b, c);
        const double ru = u.norm();
        const double rv = v.norm();
        if (ru <= std::numeric_limits<double>::min() ||
            rv <= std::numeric_limits<double>::min()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has zero-length leg");
        }
        const Eigen::Vector3d uh = u / ru;
        const Eigen::Vector3d vh = v / rv;
        const Eigen::Vector3d& n = primitive.reference;
        const Eigen::Vector3d da = (n - uh.dot(n) * uh) / ru;
        const Eigen::Vector3d dc = (n - vh.dot(n) * vh) / rv;
        addAtomGradient(gradient, ia, da);
        addAtomGradient(gradient, ib, -da - dc);
        addAtomGradient(gradient, ic, dc);
        return;
    }

    const int ia = primitive.atoms[0];
    const int ib = primitive.atoms[1];
    const int ic = primitive.atoms[2];
    const int id = primitive.atoms[3];
    const Eigen::Vector3d a = atomPosition(x, ia);
    const Eigen::Vector3d b = atomPosition(x, ib);
    const Eigen::Vector3d c = atomPosition(x, ic);
    const Eigen::Vector3d d = atomPosition(x, id);
    const Eigen::Vector3d dx1 = box.displacement(a, b);
    const Eigen::Vector3d dx2 = box.displacement(b, c);
    const Eigen::Vector3d dx3 = box.displacement(c, d);
    const double dx2_norm = dx2.norm();
    if (dx2_norm <= std::numeric_limits<double>::min()) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has zero central bond");
    }
    const Eigen::Vector3d n1 = dx1.cross(dx2);
    const Eigen::Vector3d n2 = dx2.cross(dx3);
    const double numer = dx2.dot(n1.cross(n2));
    const double denom_dihedral = dx2_norm * n1.dot(n2);
    const double atan_norm2 = numer * numer + denom_dihedral * denom_dihedral;
    if (atan_norm2 <= std::numeric_limits<double>::min()) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has degenerate plane");
    }

    // Loop invariants: the twelve directional passes below each rebuilt
    // these from the same unchanged n1, n2, so they carry identical
    // values every pass.
    const Eigen::Vector3d n1_cross_n2 = n1.cross(n2);
    const double n1_dot_n2 = n1.dot(n2);
    const std::array<int, 4> atoms = {ia, ib, ic, id};
    for (int local_atom = 0; local_atom < 4; ++local_atom) {
        for (int dim = 0; dim < 3; ++dim) {
            Eigen::Vector3d ddx1 = Eigen::Vector3d::Zero();
            Eigen::Vector3d ddx2 = Eigen::Vector3d::Zero();
            Eigen::Vector3d ddx3 = Eigen::Vector3d::Zero();
            Eigen::Vector3d e = Eigen::Vector3d::Zero();
            e(dim) = 1.0;
            if (local_atom == 0) {
                ddx1 -= e;
            } else if (local_atom == 1) {
                ddx1 += e;
                ddx2 -= e;
            } else if (local_atom == 2) {
                ddx2 += e;
                ddx3 -= e;
            } else {
                ddx3 += e;
            }

            const Eigen::Vector3d dn1 = ddx1.cross(dx2) + dx1.cross(ddx2);
            const Eigen::Vector3d dn2 = ddx2.cross(dx3) + dx2.cross(ddx3);
            const double dnumer =
                ddx2.dot(n1_cross_n2) + dx2.dot(dn1.cross(n2) + n1.cross(dn2));
            const double dnorm_dx2 = dx2.dot(ddx2) / dx2_norm;
            const double ddenom =
                dnorm_dx2 * n1_dot_n2 + dx2_norm * (dn1.dot(n2) + n1.dot(dn2));
            gradient(3 * atoms[static_cast<std::size_t>(local_atom)] + dim) =
                (denom_dihedral * dnumer - numer * ddenom) / atan_norm2;
        }
    }
}

double wrapAngularResidual(double value)
{
    if (!std::isfinite(value)) return value;
    return std::remainder(value, 2.0 * kPi);
}

std::pair<int, int> normalizedBond(int a, int b)
{
    if (a == b) {
        throw std::invalid_argument(
            "internal coordinate bond is self-referential");
    }
    return (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
}

}  // namespace

PrimitiveInternal PrimitiveInternal::bond(int a, int b)
{
    PrimitiveInternal out;
    out.kind = PrimitiveKind::Bond;
    out.atoms = {a, b, -1, -1};
    return out;
}

PrimitiveInternal PrimitiveInternal::angle(int a, int b, int c)
{
    PrimitiveInternal out;
    out.kind = PrimitiveKind::Angle;
    out.atoms = {a, b, c, -1};
    return out;
}

PrimitiveInternal PrimitiveInternal::dihedral(int a, int b, int c, int d)
{
    PrimitiveInternal out;
    out.kind = PrimitiveKind::Dihedral;
    out.atoms = {a, b, c, d};
    return out;
}

PrimitiveInternal PrimitiveInternal::linearBend(
    int a, int b, int c, const Eigen::Vector3d& reference)
{
    PrimitiveInternal out;
    out.kind = PrimitiveKind::LinearBend;
    out.atoms = {a, b, c, -1};
    out.reference = reference;
    return out;
}

int PrimitiveInternal::arity() const
{
    switch (kind) {
        case PrimitiveKind::Bond:
            return 2;
        case PrimitiveKind::Angle:
        case PrimitiveKind::LinearBend:
            return 3;
        case PrimitiveKind::Dihedral:
            return 4;
    }
    return 0;
}

bool angleIsCollinear(double sin2)
{
    // The normalized bending-plane normal carries 1/sin(theta): the plane
    // is a usable chart direction only while that amplification stays inside
    // the conditioning bound the chart itself applies to its B-matrix,
    // kappa_max = 1/sqrt(eps) (the singular-value cutoff of the chart SVD).
    // 1/sin(theta) <= 1/sqrt(eps)  <=>  sin^2(theta) >= eps. Below that the
    // angle is treated as collinear and its smooth replacement (the linear
    // bend pair) or the limit gradient takes over.
    constexpr double eps = std::numeric_limits<double>::epsilon();
    return !(sin2 > eps);
}

namespace {

bool tripleIsCollinear(const Eigen::VectorXd& x, const PairBox& box, int ia,
                       int ib, int ic, Eigen::Vector3d* axis)
{
    const Eigen::Vector3d u =
        box.displacement(atomPosition(x, ib), atomPosition(x, ia));
    const Eigen::Vector3d v =
        box.displacement(atomPosition(x, ib), atomPosition(x, ic));
    const double denom = u.norm() * v.norm();
    if (denom <= std::numeric_limits<double>::min()) return false;
    // The cross product resolves small bends without subtracting two
    // numbers near one. Topology and gradient evaluation share this test.
    const double sin_theta = u.cross(v).norm() / denom;
    if (!angleIsCollinear(sin_theta * sin_theta)) return false;
    if (axis) {
        // u and v are antiparallel: u - v is twice the axis.
        const Eigen::Vector3d d = u / u.norm() - v / v.norm();
        *axis = d / d.norm();
    }
    return true;
}

}  // namespace

std::vector<PrimitiveInternal> resolveCollinearAngles(
    const std::vector<PrimitiveInternal>& primitives,
    const Eigen::VectorXd& positions, const std::array<double, 9>& cell)
{
    const PairBox box(cell);
    std::vector<PrimitiveInternal> out;
    out.reserve(primitives.size() + 4);
    for (const auto& p: primitives) {
        if (p.kind == PrimitiveKind::Angle) {
            Eigen::Vector3d axis;
            if (!tripleIsCollinear(positions, box, p.atoms[0], p.atoms[1],
                                   p.atoms[2], &axis)) {
                PrimitiveInternal kept = p;
                const Eigen::Vector3d u =
                    box.displacement(atomPosition(positions, p.atoms[1]),
                                     atomPosition(positions, p.atoms[0]));
                const Eigen::Vector3d v =
                    box.displacement(atomPosition(positions, p.atoms[1]),
                                     atomPosition(positions, p.atoms[2]));
                const Eigen::Vector3d nrm = u.cross(v);
                const double nn = nrm.norm();
                if (nn > std::numeric_limits<double>::min())
                    kept.reference = nrm / nn;
                out.push_back(kept);
                continue;
            }
            // Orthonormal references: axis x (least-aligned Cartesian unit)
            // and axis x that; both perpendicular to the molecular axis.
            int least = 0;
            for (int k = 1; k < 3; ++k) {
                if (std::abs(axis(k)) < std::abs(axis(least))) least = k;
            }
            Eigen::Vector3d e = Eigen::Vector3d::Zero();
            e(least) = 1.0;
            Eigen::Vector3d n1 = axis.cross(e);
            n1 /= n1.norm();
            const Eigen::Vector3d n2 = axis.cross(n1);
            out.push_back(PrimitiveInternal::linearBend(p.atoms[0], p.atoms[1],
                                                        p.atoms[2], n1));
            out.push_back(PrimitiveInternal::linearBend(p.atoms[0], p.atoms[1],
                                                        p.atoms[2], n2));
            continue;
        }
        if (p.kind == PrimitiveKind::Dihedral) {
            if (tripleIsCollinear(positions, box, p.atoms[0], p.atoms[1],
                                  p.atoms[2], nullptr) ||
                tripleIsCollinear(positions, box, p.atoms[1], p.atoms[2],
                                  p.atoms[3], nullptr)) {
                continue;
            }
        }
        out.push_back(p);
    }
    return out;
}

std::vector<PrimitiveInternal> primitiveTopologyFromBondGraph(
    int n_atoms, const std::vector<std::pair<int, int>>& bonds)
{
    if (n_atoms < 0) {
        throw std::invalid_argument(
            "internal coordinate atom count is invalid");
    }

    std::set<std::pair<int, int>> unique_bonds;
    for (const auto& bond: bonds) {
        validateAtomIndex(bond.first, n_atoms);
        validateAtomIndex(bond.second, n_atoms);
        unique_bonds.insert(normalizedBond(bond.first, bond.second));
    }

    std::vector<std::vector<int>> neighbours(static_cast<std::size_t>(n_atoms));
    std::vector<PrimitiveInternal> primitives;
    primitives.reserve(unique_bonds.size());
    for (const auto& bond: unique_bonds) {
        primitives.push_back(PrimitiveInternal::bond(bond.first, bond.second));
        neighbours[static_cast<std::size_t>(bond.first)].push_back(bond.second);
        neighbours[static_cast<std::size_t>(bond.second)].push_back(bond.first);
    }
    for (auto& atoms: neighbours)
        std::sort(atoms.begin(), atoms.end());

    for (int center = 0; center < n_atoms; ++center) {
        const auto& atoms = neighbours[static_cast<std::size_t>(center)];
        for (std::size_t i = 0; i < atoms.size(); ++i) {
            for (std::size_t k = i + 1; k < atoms.size(); ++k) {
                primitives.push_back(
                    PrimitiveInternal::angle(atoms[i], center, atoms[k]));
            }
        }
    }

    std::set<std::array<int, 4>> unique_dihedrals;
    for (const auto& bond: unique_bonds) {
        const int b = bond.first;
        const int c = bond.second;
        for (const int a: neighbours[static_cast<std::size_t>(b)]) {
            if (a == c) continue;
            for (const int d: neighbours[static_cast<std::size_t>(c)]) {
                if (d == b || d == a) continue;
                std::array<int, 4> forward = {a, b, c, d};
                std::array<int, 4> reverse = {d, c, b, a};
                unique_dihedrals.insert(std::min(forward, reverse));
            }
        }
    }
    for (const auto& atoms: unique_dihedrals) {
        primitives.push_back(PrimitiveInternal::dihedral(atoms[0], atoms[1],
                                                         atoms[2], atoms[3]));
    }

    return primitives;
}

namespace {

// Cutoff-free proximity graphs under the minimum-image convention.
//
// For a source atom a, every atom c that can block the edge (a, b) satisfies
// |c - a| < |b - a|: Gabriel needs |c - m| < |d|/2 with m the midpoint of the
// MIC displacement d, so |c - a| <= |c - m| + |m - a| < |d|; the relative
// neighbourhood lune needs max(|c - a|, |c - b|) < |d| directly. Hence with
// the neighbours of a sorted by MIC distance, the blockers of the candidate
// at rank r are exactly the strictly closer prefix. That prefix scan is the
// same exact graph as the all-atoms test, cutoff-free and without a k.
std::vector<std::pair<int, int>> pairwiseBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, const std::array<double, 9>& cell,
    BondGraphKind kind)
{
    if (n_atoms < 0 ||
        positions.size() != static_cast<Eigen::Index>(3 * n_atoms)) {
        throw std::invalid_argument("bond graph positions have invalid shape");
    }
    validateMovingAtoms(n_atoms, moving_atoms);
    const PairBox box(cell);
    const auto moving = [&](int atom) {
        return moving_atoms.empty() ||
               moving_atoms[static_cast<std::size_t>(atom)] != 0;
    };
    struct Neighbour {
        int atom;
        double dist2;
        Eigen::Vector3d displacement;
    };
    std::vector<std::pair<int, int>> bonds;
    std::vector<Neighbour> sorted;
    sorted.reserve(static_cast<std::size_t>(std::max(0, n_atoms - 1)));
    for (int a = 0; a < n_atoms; ++a) {
        const Eigen::Vector3d xa = positions.segment<3>(3 * a);
        sorted.clear();
        for (int c = 0; c < n_atoms; ++c) {
            if (c == a) continue;
            const Eigen::Vector3d d =
                box.displacement(xa, positions.segment<3>(3 * c));
            sorted.push_back({c, d.squaredNorm(), d});
        }
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const Neighbour& l, const Neighbour& r) {
                             return l.dist2 < r.dist2;
                         });
        for (std::size_t r = 0; r < sorted.size(); ++r) {
            const Neighbour& cand = sorted[r];
            const int b = cand.atom;
            if (b < a) continue;  // each unordered pair once
            if (!moving(a) && !moving(b)) continue;
            const double dab2 = cand.dist2;
            bool blocked = false;
            if (kind == BondGraphKind::Gabriel) {
                const Eigen::Vector3d midpoint = xa + 0.5 * cand.displacement;
                const double radius2 = 0.25 * dab2;
                for (std::size_t q = 0; q < r && !blocked; ++q) {
                    if (!(sorted[q].dist2 < dab2)) break;
                    const Eigen::Vector3d xq =
                        positions.segment<3>(3 * sorted[q].atom);
                    blocked = box.dist2(midpoint, xq) < radius2;
                }
            } else {
                const Eigen::Vector3d xb = xa + cand.displacement;
                for (std::size_t q = 0; q < r && !blocked; ++q) {
                    if (!(sorted[q].dist2 < dab2)) break;
                    const Eigen::Vector3d xq =
                        positions.segment<3>(3 * sorted[q].atom);
                    blocked =
                        std::max(sorted[q].dist2, box.dist2(xb, xq)) < dab2;
                }
            }
            if (!blocked) bonds.emplace_back(a, b);
        }
    }
    std::sort(bonds.begin(), bonds.end());
    return bonds;
}

}  // namespace

std::vector<PrimitiveInternal> resolveCollinearAngles(
    const std::vector<PrimitiveInternal>& primitives,
    const std::vector<Eigen::VectorXd>& geometries,
    const std::array<double, 9>& cell)
{
    if (geometries.empty()) return primitives;
    const PairBox box(cell);
    std::vector<PrimitiveInternal> out;
    out.reserve(primitives.size() + 4);
    for (const auto& p: primitives) {
        if (p.kind == PrimitiveKind::Angle) {
            bool resolved = false;
            for (const auto& x: geometries) {
                Eigen::Vector3d axis;
                if (tripleIsCollinear(x, box, p.atoms[0], p.atoms[1],
                                      p.atoms[2], &axis)) {
                    int least = 0;
                    for (int k = 1; k < 3; ++k) {
                        if (std::abs(axis(k)) < std::abs(axis(least)))
                            least = k;
                    }
                    Eigen::Vector3d e = Eigen::Vector3d::Zero();
                    e(least) = 1.0;
                    Eigen::Vector3d n1 = axis.cross(e);
                    n1 /= n1.norm();
                    const Eigen::Vector3d n2 = axis.cross(n1);
                    out.push_back(PrimitiveInternal::linearBend(
                        p.atoms[0], p.atoms[1], p.atoms[2], n1));
                    out.push_back(PrimitiveInternal::linearBend(
                        p.atoms[0], p.atoms[1], p.atoms[2], n2));
                    resolved = true;
                    break;
                }
            }
            if (!resolved) {
                // Keep the angle; remember the bending plane of the first
                // geometry where it is bent, the reference for the limit
                // gradient should a later query meet the triple collinear.
                PrimitiveInternal kept = p;
                for (const auto& x: geometries) {
                    const Eigen::Vector3d u =
                        box.displacement(atomPosition(x, p.atoms[1]),
                                         atomPosition(x, p.atoms[0]));
                    const Eigen::Vector3d v =
                        box.displacement(atomPosition(x, p.atoms[1]),
                                         atomPosition(x, p.atoms[2]));
                    const Eigen::Vector3d nrm = u.cross(v);
                    const double nn = nrm.norm();
                    if (nn > std::numeric_limits<double>::min()) {
                        kept.reference = nrm / nn;
                        break;
                    }
                }
                out.push_back(kept);
            }
            continue;
        }
        if (p.kind == PrimitiveKind::Dihedral) {
            bool degenerate = false;
            for (const auto& x: geometries) {
                if (tripleIsCollinear(x, box, p.atoms[0], p.atoms[1],
                                      p.atoms[2], nullptr) ||
                    tripleIsCollinear(x, box, p.atoms[1], p.atoms[2],
                                      p.atoms[3], nullptr)) {
                    degenerate = true;
                    break;
                }
            }
            if (degenerate) continue;
        }
        out.push_back(p);
    }
    return out;
}

std::vector<std::pair<int, int>> gabrielBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, const std::array<double, 9>& cell)
{
    return bondGraph(n_atoms, positions, moving_atoms, BondGraphKind::Gabriel,
                     cell);
}

std::vector<std::pair<int, int>> relativeNeighborhoodBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, const std::array<double, 9>& cell)
{
    return bondGraph(n_atoms, positions, moving_atoms,
                     BondGraphKind::RelativeNeighborhood, cell);
}

std::vector<std::pair<int, int>> bondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, BondGraphKind kind,
    const std::array<double, 9>& cell)
{
    return pairwiseBondGraph(n_atoms, positions, moving_atoms, cell, kind);
}

std::vector<std::pair<int, int>> unionBondGraph(
    int n_atoms, const std::vector<Eigen::VectorXd>& geometries,
    const std::vector<char>& moving_atoms, BondGraphKind kind,
    const std::array<double, 9>& cell)
{
    std::set<std::pair<int, int>> bonds;
    for (const auto& positions: geometries) {
        const auto graph =
            bondGraph(n_atoms, positions, moving_atoms, kind, cell);
        bonds.insert(graph.begin(), graph.end());
    }
    return {bonds.begin(), bonds.end()};
}

std::vector<PrimitiveInternal> primitiveTopologyFromGeometry(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, BondGraphKind kind,
    const std::array<double, 9>& cell)
{
    return resolveCollinearAngles(
        primitiveTopologyFromBondGraph(
            n_atoms, bondGraph(n_atoms, positions, moving_atoms, kind, cell)),
        positions, cell);
}

int countBonds(const std::vector<PrimitiveInternal>& primitives)
{
    return static_cast<int>(std::count_if(
        primitives.begin(), primitives.end(), [](const PrimitiveInternal& p) {
            return p.kind == PrimitiveKind::Bond;
        }));
}

int countAngles(const std::vector<PrimitiveInternal>& primitives)
{
    return static_cast<int>(std::count_if(
        primitives.begin(), primitives.end(), [](const PrimitiveInternal& p) {
            return p.kind == PrimitiveKind::Angle;
        }));
}

int countDihedrals(const std::vector<PrimitiveInternal>& primitives)
{
    return static_cast<int>(std::count_if(
        primitives.begin(), primitives.end(), [](const PrimitiveInternal& p) {
            return p.kind == PrimitiveKind::Dihedral;
        }));
}

InternalCoordinateSet::InternalCoordinateSet(
    int n_atoms, std::vector<char> moving_atoms,
    std::vector<PrimitiveInternal> primitives, std::array<double, 9> cell)
    : n_atoms_(n_atoms),
      moving_atoms_(std::move(moving_atoms)),
      primitives_(std::move(primitives)),
      active_columns_(),
      cell_(cell)
{
    if (n_atoms_ < 0) {
        throw std::invalid_argument(
            "internal coordinate atom count is invalid");
    }
    validateMovingAtoms(n_atoms_, moving_atoms_);
    for (const auto& primitive: primitives_) {
        for (int i = 0; i < primitive.arity(); ++i) {
            validateAtomIndex(primitive.atoms[static_cast<std::size_t>(i)],
                              n_atoms_);
        }
    }

    active_columns_.reserve(static_cast<std::size_t>(3 * n_atoms_));
    for (int atom = 0; atom < n_atoms_; ++atom) {
        const bool moving = moving_atoms_.empty() ||
                            moving_atoms_[static_cast<std::size_t>(atom)] != 0;
        if (!moving) continue;
        for (int dim = 0; dim < 3; ++dim) {
            active_columns_.push_back(3 * atom + dim);
        }
    }
}

bool InternalCoordinateSet::hasSameDefinition(
    const InternalCoordinateSet& other) const noexcept
{
    if (n_atoms_ != other.n_atoms_ || moving_atoms_ != other.moving_atoms_ ||
        cell_ != other.cell_ || primitives_.size() != other.primitives_.size())
        return false;
    for (std::size_t i = 0; i < primitives_.size(); ++i) {
        const auto& a = primitives_[i];
        const auto& b = other.primitives_[i];
        if (a.kind != b.kind || a.atoms != b.atoms ||
            (a.reference.array() != b.reference.array()).any())
            return false;
    }
    return true;
}

void InternalCoordinateSet::validatePositions(
    const Eigen::VectorXd& positions) const
{
    if (positions.size() != static_cast<Eigen::Index>(3 * n_atoms_) ||
        !positions.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate positions have invalid shape or values");
    }
}

Eigen::VectorXd InternalCoordinateSet::values(
    const Eigen::VectorXd& positions) const
{
    validatePositions(positions);
    const PairBox box(cell_);
    Eigen::VectorXd out(static_cast<Eigen::Index>(primitives_.size()));
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives_.size()); ++row) {
        out(row) = primitiveValue(primitives_[static_cast<std::size_t>(row)],
                                  positions, box);
    }
    return out;
}

Eigen::MatrixXd InternalCoordinateSet::jacobian(
    const Eigen::VectorXd& positions) const
{
    validatePositions(positions);
    Eigen::MatrixXd J(static_cast<Eigen::Index>(primitives_.size()),
                      positions.size());
    J.setZero();
    const PairBox box(cell_);
    Eigen::VectorXd gradient(positions.size());
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives_.size()); ++row) {
        primitiveGradient(primitives_[static_cast<std::size_t>(row)], positions,
                          box, gradient);
        J.row(row) = gradient.transpose();
    }
    return J;
}

Eigen::MatrixXd InternalCoordinateSet::activeJacobian(
    const Eigen::VectorXd& positions) const
{
    validatePositions(positions);
    Eigen::MatrixXd J(static_cast<Eigen::Index>(primitives_.size()),
                      static_cast<Eigen::Index>(active_columns_.size()));
    J.setZero();
    const PairBox box(cell_);
    Eigen::VectorXd full_gradient(positions.size());
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives_.size()); ++row) {
        primitiveGradient(primitives_[static_cast<std::size_t>(row)], positions,
                          box, full_gradient);
        for (Eigen::Index col = 0;
             col < static_cast<Eigen::Index>(active_columns_.size()); ++col) {
            J(row, col) =
                full_gradient(active_columns_[static_cast<std::size_t>(col)]);
        }
    }
    return J;
}

Eigen::VectorXd InternalCoordinateSet::activeStep(
    const Eigen::VectorXd& full_step) const
{
    if (full_step.size() != static_cast<Eigen::Index>(3 * n_atoms_) ||
        !full_step.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate step has invalid shape or values");
    }
    Eigen::VectorXd step(static_cast<Eigen::Index>(active_columns_.size()));
    for (Eigen::Index col = 0;
         col < static_cast<Eigen::Index>(active_columns_.size()); ++col) {
        step(col) = full_step(active_columns_[static_cast<std::size_t>(col)]);
    }
    return step;
}

Eigen::VectorXd InternalCoordinateSet::residualToTarget(
    const Eigen::VectorXd& target, const Eigen::VectorXd& current) const
{
    if (target.size() != current.size() ||
        target.size() != static_cast<Eigen::Index>(primitives_.size())) {
        throw std::invalid_argument(
            "internal coordinate target has invalid shape");
    }
    Eigen::VectorXd residual = target - current;
    for (Eigen::Index row = 0; row < residual.size(); ++row) {
        const auto kind = primitives_[static_cast<std::size_t>(row)].kind;
        if (kind == PrimitiveKind::Angle || kind == PrimitiveKind::Dihedral) {
            residual(row) = wrapAngularResidual(residual(row));
        }
    }
    return residual;
}

InternalCoordinateSet::RetractionReport
InternalCoordinateSet::retractLinearizedReport(
    const Eigen::VectorXd& positions,
    const Eigen::VectorXd& cartesian_step) const
{
    validatePositions(positions);
    RetractionReport report;
    if (cartesian_step.size() != positions.size() ||
        !cartesian_step.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate retraction step has invalid shape or values");
    }

    const Eigen::VectorXd active_step = activeStep(cartesian_step);
    const PairBox box(cell_);
    std::vector<std::size_t> regular_rows;
    std::vector<double> target_values;
    bool target_in_domain = true;
    Eigen::VectorXd full_gradient(positions.size());
    for (std::size_t row = 0; row < primitives_.size(); ++row) {
        try {
            const double value =
                primitiveValue(primitives_[row], positions, box);
            primitiveGradient(primitives_[row], positions, box, full_gradient);
            Eigen::VectorXd active_gradient(
                static_cast<Eigen::Index>(active_columns_.size()));
            for (Eigen::Index col = 0;
                 col < static_cast<Eigen::Index>(active_columns_.size());
                 ++col) {
                active_gradient(col) = full_gradient(
                    active_columns_[static_cast<std::size_t>(col)]);
            }
            regular_rows.push_back(row);
            const double target = value + active_gradient.dot(active_step);
            target_values.push_back(target);
            if (primitives_[row].kind == PrimitiveKind::Angle &&
                (target < 0.0 || target > kPi))
                target_in_domain = false;
        } catch (const std::invalid_argument&) {
            // A primitive that cannot be evaluated at these positions (a
            // degenerate angle, say) contributes no row: it is left out of
            // regular_rows and target_values rather than aborting the build.
        }
    }

    Eigen::VectorXd x = positions;
    for (Eigen::Index col = 0;
         col < static_cast<Eigen::Index>(active_columns_.size()); ++col) {
        const Eigen::Index full_col =
            active_columns_[static_cast<std::size_t>(col)];
        x(full_col) += cartesian_step(full_col);
    }
    // A valence-angle target outside [0, pi] has no Cartesian inverse.
    // Crossing the cone point is valid atomic motion, so this chart-domain
    // failure retains the requested Cartesian step with frozen atoms fixed.
    if (regular_rows.empty() || !target_in_domain) {
        report.positions = x;
        if (!target_in_domain)
            report.residual = std::numeric_limits<double>::infinity();
        return report;
    }

    Eigen::VectorXd target(static_cast<Eigen::Index>(target_values.size()));
    for (Eigen::Index row = 0; row < target.size(); ++row) {
        target(row) = target_values[static_cast<std::size_t>(row)];
    }
    const auto subsetValues = [&](const Eigen::VectorXd& pos,
                                  Eigen::VectorXd& out) {
        out.resize(static_cast<Eigen::Index>(regular_rows.size()));
        for (Eigen::Index row = 0; row < out.size(); ++row) {
            const std::size_t primitive_row =
                regular_rows[static_cast<std::size_t>(row)];
            try {
                out(row) = primitiveValue(primitives_[primitive_row], pos, box);
            } catch (const std::invalid_argument&) {
                return false;
            }
        }
        return true;
    };
    const auto subsetResidual = [&](const Eigen::VectorXd& current) {
        Eigen::VectorXd residual = target - current;
        for (Eigen::Index row = 0; row < residual.size(); ++row) {
            const auto kind =
                primitives_[regular_rows[static_cast<std::size_t>(row)]].kind;
            if (kind == PrimitiveKind::Angle ||
                kind == PrimitiveKind::Dihedral) {
                residual(row) = wrapAngularResidual(residual(row));
            }
        }
        return residual;
    };
    const auto subsetActiveJacobian = [&](const Eigen::VectorXd& pos,
                                          Eigen::MatrixXd& J) {
        J.resize(static_cast<Eigen::Index>(regular_rows.size()),
                 static_cast<Eigen::Index>(active_columns_.size()));
        Eigen::VectorXd gradient(pos.size());
        for (Eigen::Index row = 0; row < J.rows(); ++row) {
            const std::size_t primitive_row =
                regular_rows[static_cast<std::size_t>(row)];
            try {
                primitiveGradient(primitives_[primitive_row], pos, box,
                                  gradient);
            } catch (const std::invalid_argument&) {
                return false;
            }
            for (Eigen::Index col = 0; col < J.cols(); ++col) {
                J(row, col) =
                    gradient(active_columns_[static_cast<std::size_t>(col)]);
            }
        }
        return true;
    };

    Eigen::VectorXd best = x;
    Eigen::VectorXd current_values;
    if (!subsetValues(x, current_values)) {
        report.positions = best;
        return report;
    }
    double best_residual = subsetResidual(current_values).norm();
    const double residual_tol =
        std::numeric_limits<double>::epsilon() * std::max(1.0, target.norm()) *
        std::max<double>(
            1.0, static_cast<double>(target.size() + active_columns_.size()));
    auto finish = [&](const Eigen::VectorXd& retracted) {
        report.positions = retracted;
        report.residual = best_residual;
        return report;
    };
    if (best_residual <= residual_tol) return finish(best);

    // Corrections lie in the anchor Jacobian's row space. Its nullspace
    // contains allowed Cartesian motion that the primitives cannot resolve
    // to first order; fitting their nonlinear residual must preserve it.
    Eigen::MatrixXd anchor_jacobian;
    if (!subsetActiveJacobian(positions, anchor_jacobian) ||
        anchor_jacobian.cols() == 0) {
        return finish(best);
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> anchor_svd(anchor_jacobian,
                                                 Eigen::ComputeThinV);
    // Near-linear bend references leave rotational derivatives at the
    // coordinate resolution. Inverting them amplifies quadratic target
    // residuals into first-order changes to the requested Cartesian step.
    const double rank_threshold =
        std::sqrt(std::numeric_limits<double>::epsilon());
    anchor_svd.setThreshold(rank_threshold);
    if (anchor_svd.rank() == 0) return finish(best);
    const Eigen::MatrixXd correction_basis =
        anchor_svd.matrixV().leftCols(anchor_svd.rank());

    const int max_steps =
        std::max<int>(1, static_cast<int>(active_columns_.size()));
    const double eps = std::numeric_limits<double>::epsilon();
    // current_values contains the primitives at the accepted geometry x.
    for (int iter = 0; iter < max_steps; ++iter) {
        report.iterations = iter + 1;
        const Eigen::VectorXd residual = subsetResidual(current_values);
        if (residual.norm() <= residual_tol) return finish(x);
        Eigen::MatrixXd J;
        if (!subsetActiveJacobian(x, J)) break;
        if (J.rows() == 0 || J.cols() == 0) break;
        const Eigen::MatrixXd correction_jacobian = J * correction_basis;
        // First-order stationarity of the least-squares objective: the
        // residual is orthogonal to the allowed correction derivatives up
        // to the resolution of the product. A redundant target need not
        // have a zero residual at this fixed point.
        if ((correction_jacobian.transpose() * residual).norm() <=
            eps * correction_jacobian.norm() * residual.norm()) {
            return finish(best);
        }
        Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod(
            correction_jacobian);
        cod.setThreshold(rank_threshold);
        if (cod.rank() == 0) break;
        const Eigen::VectorXd delta_active =
            correction_basis * cod.solve(residual);
        if (delta_active.size() !=
                static_cast<Eigen::Index>(active_columns_.size()) ||
            !delta_active.allFinite() || delta_active.norm() == 0.0) {
            break;
        }
        // Stationarity: a Gauss-Newton step below the resolution of the
        // coordinates cannot change the geometry.
        const double coordinate_scale = std::max(1.0, x.norm());
        const double delta_norm = delta_active.norm();
        if (delta_norm <= eps * coordinate_scale) return finish(best);
        const double residual_before = best_residual;

        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < std::numeric_limits<double>::digits; ++ls) {
            // A damped step below the coordinate resolution is the same
            // geometry: no further halving can improve the residual.
            if (alpha * delta_norm <= eps * coordinate_scale) break;
            Eigen::VectorXd trial = x;
            for (Eigen::Index col = 0; col < delta_active.size(); ++col) {
                trial(active_columns_[static_cast<std::size_t>(col)]) +=
                    alpha * delta_active(col);
            }
            if (!trial.allFinite()) {
                alpha *= 0.5;
                continue;
            }
            Eigen::VectorXd trial_values;
            if (!subsetValues(trial, trial_values)) {
                alpha *= 0.5;
                continue;
            }
            const double trial_residual = subsetResidual(trial_values).norm();
            if (std::isfinite(trial_residual) &&
                trial_residual < best_residual) {
                x = trial;
                best = trial;
                best_residual = trial_residual;
                current_values = trial_values;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted || best_residual <= residual_tol) break;
        // Stationarity: a decrease below the resolution of the residual is
        // the least-squares floor of an inconsistent (redundant) target.
        if (residual_before - best_residual <= eps * residual_before) break;
    }
    return finish(best);
}

Eigen::VectorXd sellaInternalTrust(const InternalCoordinateSet& coordinates)
{
    const auto& primitives = coordinates.primitives();
    Eigen::VectorXd trust(static_cast<Eigen::Index>(primitives.size()));
    for (std::size_t i = 0; i < primitives.size(); ++i) {
        switch (primitives[i].kind) {
            case PrimitiveKind::Dihedral:
                trust(static_cast<Eigen::Index>(i)) = 0.3;
                break;
            case PrimitiveKind::Bond:
            case PrimitiveKind::Angle:
            case PrimitiveKind::LinearBend:
                trust(static_cast<Eigen::Index>(i)) = 0.2;
                break;
        }
    }
    return trust;
}

Eigen::VectorXd scaleCartesianStepToInternalTrust(
    const InternalCoordinateSet& coordinates, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& cartesian_step,
    const Eigen::VectorXd& internal_trust_per_primitive)
{
    if (cartesian_step.size() != positions.size() ||
        !cartesian_step.allFinite() || !positions.allFinite()) {
        return cartesian_step;
    }
    const Eigen::VectorXd trust = internal_trust_per_primitive.size() > 0
                                      ? internal_trust_per_primitive
                                      : sellaInternalTrust(coordinates);
    if (trust.size() == 0 || trust.maxCoeff() <= 0.0) return cartesian_step;
    const Eigen::MatrixXd B = coordinates.jacobian(positions);
    if (B.cols() != cartesian_step.size() || B.rows() == 0) {
        return cartesian_step;
    }
    const Eigen::VectorXd ds = B * cartesian_step;
    double worst_ratio = 1.0;
    for (Eigen::Index k = 0; k < ds.size(); ++k) {
        const double radius = k < trust.size() ? trust(k) : 0.0;
        if (!(radius > 0.0)) continue;
        const double change = std::abs(ds(k));
        if (std::isfinite(change) && change / radius > worst_ratio)
            worst_ratio = change / radius;
    }
    if (worst_ratio > 1.0) return cartesian_step / worst_ratio;
    return cartesian_step;
}

Eigen::VectorXd retractRestrictedStep(
    const InternalCoordinateSet& coordinates, const Eigen::VectorXd& positions,
    const Eigen::VectorXd& cartesian_step,
    const Eigen::VectorXd& internal_trust_per_primitive)
{
    const Eigen::VectorXd scaled = scaleCartesianStepToInternalTrust(
        coordinates, positions, cartesian_step, internal_trust_per_primitive);
    try {
        const Eigen::VectorXd retracted =
            coordinates.retractLinearized(positions, scaled);
        if (retracted.size() == positions.size() && retracted.allFinite())
            return retracted;
    } catch (const std::invalid_argument&) {
    } catch (const std::runtime_error&) {
    }
    return positions + scaled;
}

AffineCoordinateChart::AffineCoordinateChart(
    Eigen::VectorXd anchor, const Eigen::MatrixXd& constraint_jacobian)
    : anchor_(std::move(anchor))
{
    if (anchor_.size() == 0 || !anchor_.allFinite() ||
        constraint_jacobian.cols() != anchor_.size() ||
        !constraint_jacobian.allFinite())
        throw std::invalid_argument(
            "affine chart has invalid anchor or constraints");
    tangent_basis_ = constraintFreeBasis(constraint_jacobian);
    tangent_projector_.noalias() = tangent_basis_ * tangent_basis_.transpose();
}

void AffineCoordinateChart::validatePositions(
    const Eigen::VectorXd& positions) const
{
    if (positions.size() != anchor_.size() || !positions.allFinite())
        throw std::invalid_argument(
            "affine chart positions have invalid shape or values");
}

Eigen::VectorXd AffineCoordinateChart::coordinates(
    const Eigen::VectorXd& positions) const
{
    validatePositions(positions);
    return tangent_basis_.transpose() * (positions - anchor_);
}

Eigen::MatrixXd AffineCoordinateChart::jacobian(
    const Eigen::VectorXd& positions) const
{
    validatePositions(positions);
    return tangent_basis_.transpose();
}

InternalCoordinateChart::InternalCoordinateChart(
    std::shared_ptr<const InternalCoordinateSet> internal_coordinates,
    Eigen::VectorXd anchor_positions)
    : internal_coordinates_(std::move(internal_coordinates)),
      anchor_positions_(std::move(anchor_positions))
{
    if (!internal_coordinates_) {
        throw std::invalid_argument(
            "internal coordinate chart requires a coordinate set");
    }
    {
        // A topology built without positions may carry valence angles that
        // are collinear at this anchor; the chart takes the smooth linear
        // bend pair for those (and drops the undefined dihedrals).
        if (anchor_positions_.size() !=
                static_cast<Eigen::Index>(3 *
                                          internal_coordinates_->numAtoms()) ||
            !anchor_positions_.allFinite()) {
            throw std::invalid_argument(
                "internal coordinate chart anchor has invalid shape or values");
        }
        std::vector<PrimitiveInternal> resolved = resolveCollinearAngles(
            internal_coordinates_->primitives(), anchor_positions_,
            internal_coordinates_->cell());
        bool changed =
            resolved.size() != internal_coordinates_->primitives().size();
        for (std::size_t i = 0; !changed && i < resolved.size(); ++i) {
            changed =
                resolved[i].kind != internal_coordinates_->primitives()[i].kind;
        }
        if (changed) {
            internal_coordinates_ =
                std::make_shared<const InternalCoordinateSet>(
                    internal_coordinates_->numAtoms(),
                    internal_coordinates_->movingAtoms(), std::move(resolved),
                    internal_coordinates_->cell());
        }
    }

    anchor_internal_values_ = internal_coordinates_->values(anchor_positions_);
    if (!anchor_internal_values_.allFinite()) return;
    const Eigen::MatrixXd B0 =
        internal_coordinates_->jacobian(anchor_positions_);
    if (B0.rows() == 0 || B0.cols() == 0 || !B0.allFinite()) return;

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        B0, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::Index nonredundant_rank = svd.rank();
    if (nonredundant_rank <= 0) return;

    const Eigen::VectorXd inverse_singular_values =
        svd.singularValues().head(nonredundant_rank).cwiseInverse();
    normal_operator_ = inverse_singular_values.asDiagonal() *
                       svd.matrixU().leftCols(nonredundant_rank).transpose();
    tangent_basis_ = svd.matrixV().leftCols(nonredundant_rank);
    tangent_projector_.noalias() = tangent_basis_ * tangent_basis_.transpose();
}

Eigen::VectorXd InternalCoordinateChart::coordinates(
    const Eigen::VectorXd& positions) const
{
    if (!valid()) return Eigen::VectorXd{};
    Eigen::VectorXd delta =
        internal_coordinates_->values(positions) - anchor_internal_values_;
    const auto& primitives = internal_coordinates_->primitives();
    for (Eigen::Index i = 0; i < delta.size(); ++i) {
        if (primitives[static_cast<std::size_t>(i)].kind ==
            PrimitiveKind::Dihedral) {
            delta(i) = std::remainder(delta(i), 2.0 * kPi);
        }
    }
    return normal_operator_ * delta;
}

Eigen::MatrixXd InternalCoordinateChart::jacobian(
    const Eigen::VectorXd& positions) const
{
    if (!valid()) return Eigen::MatrixXd{};
    return normal_operator_ * internal_coordinates_->jacobian(positions);
}

Eigen::MatrixXd constraintFreeBasis(const Eigen::MatrixXd& constraint_jacobian)
{
    if (constraint_jacobian.cols() == 0) return Eigen::MatrixXd();
    if (constraint_jacobian.rows() == 0) {
        return Eigen::MatrixXd::Identity(constraint_jacobian.cols(),
                                         constraint_jacobian.cols());
    }
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(constraint_jacobian,
                                          Eigen::ComputeFullV);
    const Eigen::VectorXd singular = svd.singularValues();
    int rank = 0;
    if (singular.size() > 0) {
        const double sigma_max = singular.cwiseAbs().maxCoeff();
        const double cutoff =
            std::numeric_limits<double>::epsilon() *
            static_cast<double>(std::max(constraint_jacobian.rows(),
                                         constraint_jacobian.cols())) *
            sigma_max;
        for (Eigen::Index i = 0; i < singular.size(); ++i) {
            if (singular(i) > cutoff) ++rank;
        }
    }
    return svd.matrixV().rightCols(
        static_cast<Eigen::Index>(constraint_jacobian.cols() - rank));
}

}  // namespace geometry
}  // namespace gpr
