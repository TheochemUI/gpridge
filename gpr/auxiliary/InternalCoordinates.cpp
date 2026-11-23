// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "InternalCoordinates.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SparseQR>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include "../derivatives/NestedAutoDiff.h"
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

/// Value of a primitive from its leg displacements, for any scalar type.
/// legs[k] is atom k+1 minus atom k for bonds and dihedrals, and atom 0 or
/// atom 2 minus atom 1 for angles and linear bends.
template <typename Real>
Real primitiveValueFromLegs(
    const PrimitiveInternal& primitive,
    const std::array<Eigen::Matrix<Real, 3, 1>, 3>& legs)
{
    using derivatives::nestedAtan2;
    using std::sqrt;
    switch (primitive.kind) {
        case PrimitiveKind::Bond:
            return sqrt(legs[0].dot(legs[0]));
        case PrimitiveKind::Angle: {
            const Eigen::Matrix<Real, 3, 1> cross = legs[0].cross(legs[1]);
            const Real sine = sqrt(cross.dot(cross));
            const Real cosine = legs[0].dot(legs[1]);
            return nestedAtan2(sine, cosine);
        }
        case PrimitiveKind::LinearBend: {
            const Eigen::Matrix<Real, 3, 1> reference =
                primitive.reference.unaryExpr(
                    [](double v) { return derivatives::lift<Real>(v); });
            return reference.dot(legs[0] / sqrt(legs[0].dot(legs[0]))) +
                   reference.dot(legs[1] / sqrt(legs[1].dot(legs[1])));
        }
        case PrimitiveKind::Dihedral: {
            const Eigen::Matrix<Real, 3, 1> n1 = legs[0].cross(legs[1]);
            const Eigen::Matrix<Real, 3, 1> n2 = legs[1].cross(legs[2]);
            const Real numer = legs[1].dot(n1.cross(n2));
            const Real denom = sqrt(legs[1].dot(legs[1])) * n1.dot(n2);
            return nestedAtan2(numer, denom);
        }
    }
    throw std::logic_error("unknown internal coordinate primitive");
}

/// Directional derivative of a primitive's Cartesian gradient along
/// direction, by forward mode over forward mode: the outer derivative is the
/// gradient in the primitive's own atom coordinates, the inner one the
/// direction.
void primitiveDirectionalGradient(const PrimitiveInternal& primitive,
                                  const Eigen::VectorXd& x,
                                  const Eigen::VectorXd& direction,
                                  const PairBox& box, Eigen::VectorXd& out)
{
    using Inner = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;
    using Outer = Eigen::AutoDiffScalar<Eigen::Matrix<Inner, 12, 1>>;
    const int arity = primitive.arity();
    std::array<Eigen::Vector3d, 4> atoms;
    std::array<Eigen::Matrix<Outer, 3, 1>, 4> local;
    for (int k = 0; k < arity; ++k) {
        const int atom = primitive.atoms[static_cast<std::size_t>(k)];
        atoms[static_cast<std::size_t>(k)] = atomPosition(x, atom);
        for (int dim = 0; dim < 3; ++dim) {
            Eigen::Matrix<Inner, 12, 1> seed;
            for (int j = 0; j < 12; ++j)
                seed(j) = Inner(j == 3 * k + dim ? 1.0 : 0.0,
                                Eigen::Matrix<double, 1, 1>::Zero());
            local[static_cast<std::size_t>(k)](dim) = Outer(
                Inner(x(3 * atom + dim), Eigen::Matrix<double, 1, 1>::Constant(
                                             direction(3 * atom + dim))),
                seed);
        }
    }
    // The minimum image is locally constant, so each leg is the plain
    // difference plus a fixed lattice shift.
    const auto leg = [&](int from, int to) {
        const auto f = static_cast<std::size_t>(from);
        const auto t = static_cast<std::size_t>(to);
        const Eigen::Vector3d shift =
            box.displacement(atoms[f], atoms[t]) - (atoms[t] - atoms[f]);
        Eigen::Matrix<Outer, 3, 1> out = local[t] - local[f];
        for (int dim = 0; dim < 3; ++dim)
            out(dim) += derivatives::lift<Outer>(shift(dim));
        return out;
    };
    std::array<Eigen::Matrix<Outer, 3, 1>, 3> legs;
    switch (primitive.kind) {
        case PrimitiveKind::Bond:
            legs[0] = leg(0, 1);
            break;
        case PrimitiveKind::Angle:
        case PrimitiveKind::LinearBend:
            legs[0] = leg(1, 0);
            legs[1] = leg(1, 2);
            break;
        case PrimitiveKind::Dihedral:
            legs[0] = leg(0, 1);
            legs[1] = leg(1, 2);
            legs[2] = leg(2, 3);
            break;
    }
    const Outer value = primitiveValueFromLegs(primitive, legs);
    for (int k = 0; k < arity; ++k)
        for (int dim = 0; dim < 3; ++dim)
            out(3 * primitive.atoms[static_cast<std::size_t>(k)] + dim) +=
                value.derivatives()(3 * k + dim).derivatives()(0);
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

Eigen::MatrixXd InternalCoordinateSet::directionalJacobian(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& direction) const
{
    validatePositions(positions);
    if (direction.size() != positions.size() || !direction.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate direction has invalid shape or values");
    }
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(primitives_.size()), positions.size());
    const PairBox box(cell_);
    Eigen::VectorXd gradient(positions.size()), row_out(positions.size());
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives_.size()); ++row) {
        const auto& primitive = primitives_[static_cast<std::size_t>(row)];
        // Validates the geometry the same way the Jacobian does.
        primitiveGradient(primitive, positions, box, gradient);
        if (primitive.kind == PrimitiveKind::Angle) {
            const Eigen::Vector3d b =
                atomPosition(positions, primitive.atoms[1]);
            const Eigen::Vector3d u = box.displacement(
                b, atomPosition(positions, primitive.atoms[0]));
            const Eigen::Vector3d v = box.displacement(
                b, atomPosition(positions, primitive.atoms[2]));
            const double sin_theta = u.cross(v).norm() / (u.norm() * v.norm());
            if (angleIsCollinear(sin_theta * sin_theta)) {
                throw UndefinedInternalCoordinate(
                    "internal coordinate angle curvature is undefined at "
                    "collinearity");
            }
        }
        row_out.setZero();
        primitiveDirectionalGradient(primitive, positions, direction, box,
                                     row_out);
        if (!row_out.allFinite()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate curvature is undefined at this geometry");
        }
        out.row(row) = row_out.transpose();
    }
    return out;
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

Eigen::VectorXd InternalCoordinateSet::linearizedChange(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& direction) const
{
    validatePositions(positions);
    if (direction.size() != positions.size() || !direction.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate direction has invalid shape or values");
    }
    const PairBox box(cell_);
    Eigen::VectorXd change(static_cast<Eigen::Index>(primitives_.size()));
    Eigen::VectorXd gradient(positions.size());
    for (Eigen::Index row = 0; row < change.size(); ++row) {
        primitiveGradient(primitives_[static_cast<std::size_t>(row)], positions,
                          box, gradient);
        change(row) = gradient.dot(direction);
    }
    return change;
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

namespace {

struct SparseRow {
    std::array<Eigen::Index, 12> column{};
    std::array<double, 12> value{};
    int nnz = 0;
};

void harvestRow(const PrimitiveInternal& primitive,
                const Eigen::VectorXd& gradient,
                const std::vector<Eigen::Index>& active_of_full,
                bool active_only, SparseRow& row)
{
    row.nnz = 0;
    const int slots = primitive.arity();
    for (int k = 0; k < slots; ++k) {
        const int atom = primitive.atoms[static_cast<std::size_t>(k)];
        if (atom < 0) continue;
        for (int dim = 0; dim < 3; ++dim) {
            const Eigen::Index full = static_cast<Eigen::Index>(3 * atom + dim);
            const double component = gradient(full);
            if (component == 0.0) continue;
            Eigen::Index column = full;
            if (active_only) {
                column = active_of_full[static_cast<std::size_t>(full)];
                if (column < 0) continue;
            }
            row.column[static_cast<std::size_t>(row.nnz)] = column;
            row.value[static_cast<std::size_t>(row.nnz)] = component;
            ++row.nnz;
        }
    }
}

double sparseDot(const SparseRow& row, const Eigen::VectorXd& vector)
{
    double sum = 0.0;
    for (int i = 0; i < row.nnz; ++i) {
        sum += row.value[static_cast<std::size_t>(i)] *
               vector(row.column[static_cast<std::size_t>(i)]);
    }
    return sum;
}

using SparseWilsonMatrix = Eigen::SparseMatrix<double>;
using SparseWilsonQr =
    Eigen::SparseQR<SparseWilsonMatrix, Eigen::COLAMDOrdering<int>>;

// Leading right singular vectors of a compact factor, and S^{-1} U^T.
// ~threshold~ is the JacobiSVD prescribed threshold: singular values at or
// below threshold * sigma_max are dropped. The min-norm solution of
// factor * y = rhs is right * (inverse_left * rhs).
struct CompactRFactor {
    Eigen::MatrixXd right;
    Eigen::MatrixXd inverse_left;
};

double wilsonSvdThreshold(Eigen::Index rows, Eigen::Index cols)
{
    return std::numeric_limits<double>::epsilon() *
           static_cast<double>(std::max(rows, cols));
}

bool factorCompactR(const Eigen::MatrixXd& factor, double threshold,
                    CompactRFactor& out, Eigen::VectorXd* singular = nullptr)
{
    if (factor.size() == 0 || !factor.allFinite()) return false;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        factor, Eigen::ComputeThinU | Eigen::ComputeThinV);
    svd.setThreshold(threshold);
    const Eigen::Index rank = svd.rank();
    if (rank <= 0) return false;
    out.right = svd.matrixV().leftCols(rank);
    out.inverse_left = svd.matrixU().leftCols(rank).transpose();
    out.inverse_left.array().colwise() /=
        svd.singularValues().head(rank).array();
    if (singular != nullptr) *singular = svd.singularValues().head(rank);
    return out.right.allFinite() && out.inverse_left.allFinite();
}

// Sparse QR of a Wilson matrix. Pivoting stays at the underflow floor so
// the compact R still carries the numerical null columns; the SVD of that
// R, not the QR, decides the rank. This is the chart factorisation.
bool qrSparseWilson(const SparseWilsonMatrix& wilson, SparseWilsonQr& qr,
                    Eigen::Index& compact_rows, Eigen::MatrixXd& r)
{
    qr.setPivotThreshold(std::numeric_limits<double>::min());
    qr.compute(wilson);
    if (qr.info() != Eigen::Success) return false;
    compact_rows = std::min(wilson.rows(), wilson.cols());
    r = Eigen::MatrixXd(qr.matrixR().topRows(compact_rows));
    return r.size() != 0 && r.allFinite();
}

// Row space of B in the original column order, and S^{-1} U_R^T from the
// compact R. Applying Q^T first gives S^{-1} U^T without forming B^T.
bool factorSparseWilson(const SparseWilsonMatrix& wilson, SparseWilsonQr& qr,
                        Eigen::Index& compact_rows,
                        Eigen::MatrixXd& tangent_basis,
                        Eigen::MatrixXd& inverse_left,
                        Eigen::VectorXd* singular = nullptr)
{
    Eigen::MatrixXd r;
    if (!qrSparseWilson(wilson, qr, compact_rows, r)) return false;
    CompactRFactor factor;
    if (!factorCompactR(r, wilsonSvdThreshold(wilson.rows(), wilson.cols()),
                        factor, singular))
        return false;
    tangent_basis = qr.colsPermutation() * factor.right;
    inverse_left = std::move(factor.inverse_left);
    return tangent_basis.allFinite() && inverse_left.allFinite();
}

// Columns of a Wilson matrix at which a left-looking sparse QR of the
// Gabriel complex no longer fits the retraction budget. Below this the
// row space is the chart factorisation. Above it, B^T B's well-separated
// head is already that singular subspace, and the unresolved tail, the
// part whose Gram eigenvalues sit at the eigensolver floor, is replaced
// by the chart's compact SVD of B restricted to the tail.
constexpr Eigen::Index kExactWilsonQrColumns = 160;

// Relative singular-value cutoff of the dense retraction reference. On the
// Gram it sits at the eigensolver floor and lets rigid modes through; on
// the singular values below it is the resolution at which a row is still
// invertible without spending a first-order Cartesian move on a
// second-order residual.
double retractionStepThreshold()
{
    return std::sqrt(std::numeric_limits<double>::epsilon());
}

void selectRowSpace(const Eigen::MatrixXd& directions,
                    const Eigen::VectorXd& singular, double sigma_max,
                    Eigen::Index rows, Eigen::Index cols,
                    Eigen::MatrixXd& basis, Eigen::MatrixXd& step_basis)
{
    const double chart_cut = wilsonSvdThreshold(rows, cols) * sigma_max;
    const double step_cut = retractionStepThreshold() * sigma_max;
    Eigen::Index chart_rank = 0;
    Eigen::Index step_rank = 0;
    for (Eigen::Index i = 0; i < singular.size(); ++i) {
        if (!(singular(i) > chart_cut)) continue;
        ++chart_rank;
        if (singular(i) >= step_cut) ++step_rank;
    }
    basis.resize(directions.rows(), chart_rank);
    step_basis.resize(directions.rows(), step_rank);
    Eigen::Index chart_col = 0;
    Eigen::Index step_col = 0;
    for (Eigen::Index i = 0; i < singular.size(); ++i) {
        if (!(singular(i) > chart_cut)) continue;
        basis.col(chart_col++) = directions.col(i);
        if (singular(i) >= step_cut && step_col < step_basis.cols())
            step_basis.col(step_col++) = directions.col(i);
    }
}

// Right singular vectors of a wide Wilson matrix. The tail of B^T B is
// refined by a Jacobi SVD of B W, the same decomposition the chart applies
// to compact R, so a rigid eigenvalue at the Gram floor is measured as a
// null singular value and dropped.
bool refinedWilsonRowSpace(const SparseWilsonMatrix& wilson,
                           Eigen::MatrixXd& basis, Eigen::MatrixXd& step_basis)
{
    const Eigen::Index cols = wilson.cols();
    const Eigen::Index rows = wilson.rows();
    if (cols <= 0 || rows <= 0) return false;
    Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(cols, cols);
    std::vector<int> count(static_cast<std::size_t>(rows), 0);
    for (int column = 0; column < wilson.outerSize(); ++column) {
        for (SparseWilsonMatrix::InnerIterator it(wilson, column); it; ++it) {
            if (it.row() >= 0 && it.row() < rows)
                ++count[static_cast<std::size_t>(it.row())];
        }
    }
    std::vector<int> start(static_cast<std::size_t>(rows) + 1, 0);
    for (Eigen::Index row = 0; row < rows; ++row)
        start[static_cast<std::size_t>(row) + 1] =
            start[static_cast<std::size_t>(row)] +
            count[static_cast<std::size_t>(row)];
    const int nnz = start[static_cast<std::size_t>(rows)];
    std::vector<int> flat_column(static_cast<std::size_t>(nnz));
    std::vector<double> flat_value(static_cast<std::size_t>(nnz));
    std::vector<int> cursor = start;
    for (int column = 0; column < wilson.outerSize(); ++column) {
        for (SparseWilsonMatrix::InnerIterator it(wilson, column); it; ++it) {
            if (it.row() < 0 || it.row() >= rows) continue;
            const int at = cursor[static_cast<std::size_t>(it.row())]++;
            flat_column[static_cast<std::size_t>(at)] = it.col();
            flat_value[static_cast<std::size_t>(at)] = it.value();
        }
    }
    for (Eigen::Index row = 0; row < rows; ++row) {
        const int begin = start[static_cast<std::size_t>(row)];
        const int end = start[static_cast<std::size_t>(row) + 1];
        for (int a = begin; a < end; ++a) {
            const int ca = flat_column[static_cast<std::size_t>(a)];
            const double va = flat_value[static_cast<std::size_t>(a)];
            if (ca < 0 || ca >= cols) continue;
            for (int b = begin; b < end; ++b) {
                const int cb = flat_column[static_cast<std::size_t>(b)];
                if (cb < 0 || cb >= cols) continue;
                gram(ca, cb) += va * flat_value[static_cast<std::size_t>(b)];
            }
        }
    }
    if (!gram.allFinite()) return false;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(gram);
    if (solver.info() != Eigen::Success) return false;
    const Eigen::VectorXd& lambda = solver.eigenvalues();
    const double lambda_max = lambda(lambda.size() - 1);
    if (!(lambda_max > 0.0) || !std::isfinite(lambda_max)) return false;
    // Head eigenvalues are separated from the floor by four orders in the
    // singular value, so their eigenvectors are the singular vectors.
    const double tail_lambda = 1.0e-4 * lambda_max;
    Eigen::Index tail = 0;
    while (tail < lambda.size() && lambda(tail) < tail_lambda)
        ++tail;
    const Eigen::Index head = lambda.size() - tail;
    Eigen::MatrixXd directions(cols, lambda.size());
    Eigen::VectorXd singular(lambda.size());
    if (head > 0) {
        directions.rightCols(head) = solver.eigenvectors().rightCols(head);
        for (Eigen::Index i = 0; i < head; ++i) {
            singular(tail + i) = std::sqrt(std::max(0.0, lambda(tail + i)));
        }
    }
    if (tail > 0) {
        const Eigen::MatrixXd tail_vectors =
            solver.eigenvectors().leftCols(tail);
        Eigen::MatrixXd restricted = Eigen::MatrixXd::Zero(rows, tail);
        for (Eigen::Index row = 0; row < rows; ++row) {
            const int begin = start[static_cast<std::size_t>(row)];
            const int end = start[static_cast<std::size_t>(row) + 1];
            for (int a = begin; a < end; ++a) {
                const int ca = flat_column[static_cast<std::size_t>(a)];
                if (ca < 0 || ca >= cols) continue;
                restricted.row(row) += flat_value[static_cast<std::size_t>(a)] *
                                       tail_vectors.row(ca);
            }
        }
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(restricted, Eigen::ComputeThinV);
        const Eigen::Index resolved = svd.singularValues().size();
        if (resolved <= 0) return false;
        // Columns of V that the thin SVD does not report are a null
        // complement (more tail directions than rows). Singular value 0
        // drops them from the row space.
        directions.leftCols(tail).setZero();
        directions.leftCols(resolved) =
            tail_vectors * svd.matrixV().rowwise().reverse();
        singular.head(tail).setZero();
        singular.head(resolved) = svd.singularValues().reverse();
    }
    double sigma_max = std::sqrt(lambda_max);
    for (Eigen::Index i = 0; i < singular.size(); ++i)
        sigma_max = std::max(sigma_max, singular(i));
    if (!(sigma_max > 0.0) || !singular.allFinite() || !directions.allFinite())
        return false;
    selectRowSpace(directions, singular, sigma_max, rows, cols, basis,
                   step_basis);
    return basis.cols() > 0 && basis.allFinite() && step_basis.allFinite();
}

// Min-norm solution of N y = g after the row space has already removed
// singular values below the retraction cutoff, so N's eigenvalues are not
// the rigid-mode floor the Gram cutoff used to keep.
bool solveDeflatedNormal(const Eigen::MatrixXd& normal,
                         const Eigen::VectorXd& rhs, Eigen::VectorXd& solution)
{
    solution.setZero(rhs.size());
    if (normal.rows() == 0 || normal.cols() != normal.rows() ||
        rhs.size() != normal.cols() || !normal.allFinite() || !rhs.allFinite())
        return false;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(normal);
    if (solver.info() != Eigen::Success) return false;
    const Eigen::VectorXd& lambda = solver.eigenvalues();
    if (lambda.size() == 0) return false;
    const double lambda_max = lambda(lambda.size() - 1);
    if (!(lambda_max > 0.0) || !std::isfinite(lambda_max)) return false;
    const double relative = retractionStepThreshold();
    const double cutoff = relative * relative * lambda_max;
    const Eigen::MatrixXd& vectors = solver.eigenvectors();
    bool any = false;
    for (Eigen::Index i = 0; i < lambda.size(); ++i) {
        if (!(lambda(i) >= cutoff) || !(lambda(i) > 0.0)) continue;
        any = true;
        solution.noalias() +=
            vectors.col(i) * (vectors.col(i).dot(rhs) / lambda(i));
    }
    return any && solution.allFinite();
}

// Length used to decide that a Cartesian correction is below coordinate
// resolution. x.norm() is not that length: translating a molecule changes
// it while every interatomic vector stays put, and a failed line search far
// from the origin was then reported as a retraction. The primitives are
// functions of those vectors, so the scale is the RMS distance of the atoms
// they touch from their centroid. A step much smaller than machine epsilon
// times that spread cannot change a primitive at the precision the chart
// resolves, and a cluster tighter than one length unit keeps the unit floor
// a compact system already used.
double translationInvariantCoordinateScale(
    const Eigen::VectorXd& positions,
    const std::vector<PrimitiveInternal>& primitives,
    const std::vector<std::size_t>& rows)
{
    const Eigen::Index n_atoms = positions.size() / 3;
    if (n_atoms <= 0 || rows.empty()) return 1.0;
    std::vector<char> used(static_cast<std::size_t>(n_atoms), 0);
    int count = 0;
    for (const std::size_t row: rows) {
        if (row >= primitives.size()) continue;
        const PrimitiveInternal& primitive = primitives[row];
        const int arity = primitive.arity();
        for (int slot = 0; slot < arity; ++slot) {
            const int atom = primitive.atoms[static_cast<std::size_t>(slot)];
            if (atom < 0 || atom >= n_atoms) continue;
            char& mark = used[static_cast<std::size_t>(atom)];
            if (mark != 0) continue;
            mark = 1;
            ++count;
        }
    }
    if (count <= 0) return 1.0;
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
        if (used[static_cast<std::size_t>(atom)] == 0) continue;
        centroid += positions.segment<3>(3 * atom);
    }
    centroid /= static_cast<double>(count);
    double sum_sq = 0.0;
    for (Eigen::Index atom = 0; atom < n_atoms; ++atom) {
        if (used[static_cast<std::size_t>(atom)] == 0) continue;
        sum_sq += (positions.segment<3>(3 * atom) - centroid).squaredNorm();
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(count));
    return std::max(1.0, rms);
}

}  // namespace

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
    std::vector<Eigen::Index> active_of_full(
        static_cast<std::size_t>(positions.size()), -1);
    for (Eigen::Index col = 0;
         col < static_cast<Eigen::Index>(active_columns_.size()); ++col) {
        const Eigen::Index full =
            active_columns_[static_cast<std::size_t>(col)];
        if (full >= 0 && static_cast<std::size_t>(full) < active_of_full.size())
            active_of_full[static_cast<std::size_t>(full)] = col;
    }

    std::vector<std::size_t> regular_rows;
    std::vector<double> target_values;
    bool target_in_domain = true;
    const Eigen::Index n_active =
        static_cast<Eigen::Index>(active_columns_.size());
    std::vector<Eigen::Triplet<double>> anchor_entries;
    anchor_entries.reserve(12 * primitives_.size());
    Eigen::VectorXd full_gradient(positions.size());
    SparseRow sparse;
    for (std::size_t row = 0; row < primitives_.size(); ++row) {
        try {
            const double value =
                primitiveValue(primitives_[row], positions, box);
            primitiveGradient(primitives_[row], positions, box, full_gradient);
            harvestRow(primitives_[row], full_gradient, active_of_full, true,
                       sparse);
            ++report.wilson_rows_evaluated;
            regular_rows.push_back(row);
            const double target = value + sparseDot(sparse, active_step);
            target_values.push_back(target);
            const Eigen::Index subset_row =
                static_cast<Eigen::Index>(regular_rows.size() - 1);
            for (int i = 0; i < sparse.nnz; ++i) {
                anchor_entries.emplace_back(
                    subset_row, sparse.column[static_cast<std::size_t>(i)],
                    sparse.value[static_cast<std::size_t>(i)]);
            }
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
    for (Eigen::Index col = 0; col < n_active; ++col) {
        const Eigen::Index full_col =
            active_columns_[static_cast<std::size_t>(col)];
        x(full_col) += cartesian_step(full_col);
    }
    // A valence-angle target outside [0, pi] has no Cartesian inverse.
    // Crossing the cone point is valid atomic motion, so this chart-domain
    // case retains the requested Cartesian step with frozen atoms fixed
    // and reports that status. An empty primitive set is a failure: the
    // Cartesian trial is not returned in its place.
    if (!target_in_domain) {
        report.positions = x;
        report.residual = std::numeric_limits<double>::infinity();
        report.status = RetractionStatus::AngleDomain;
        return report;
    }
    if (regular_rows.empty()) {
        report.status = RetractionStatus::Failed;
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

    Eigen::VectorXd best = x;
    Eigen::VectorXd current_values;
    if (!subsetValues(x, current_values)) {
        report.status = RetractionStatus::Failed;
        return report;
    }
    double best_residual = subsetResidual(current_values).norm();
    const double residual_tol =
        std::numeric_limits<double>::epsilon() * std::max(1.0, target.norm()) *
        std::max<double>(
            1.0, static_cast<double>(target.size() + active_columns_.size()));
    auto fail = [&]() {
        report.positions.resize(0);
        report.residual = best_residual;
        report.status = RetractionStatus::Failed;
        return report;
    };
    auto finish = [&](const Eigen::VectorXd& retracted) {
        // An accepted residual can sit on a singular primitive gradient
        // (a valence angle on its cone has a value and no derivative).
        // That geometry is Failed, not a retraction.
        for (const std::size_t row: regular_rows) {
            // The recheck is a Wilson evaluation of the accepted geometry,
            // so it counts with the anchor pass and the iteration passes.
            ++report.wilson_rows_evaluated;
            try {
                primitiveGradient(primitives_[row], retracted, box,
                                  full_gradient);
            } catch (const std::invalid_argument&) {
                return fail();
            }
        }
        report.positions = retracted;
        report.residual = best_residual;
        report.status = RetractionStatus::Retracted;
        return report;
    };
    if (best_residual <= residual_tol) return finish(best);

    // Corrections lie in the anchor Jacobian's row space. Its nullspace
    // contains allowed Cartesian motion that the primitives cannot resolve
    // to first order; fitting their nonlinear residual must preserve it.
    // The row space is the chart factorisation: a sparse QR of B and the
    // SVD of compact R when that QR fits, and the same SVD on the
    // unresolved tail of B^T B when it does not. Either way a rigid-body
    // eigenvalue at the Gram floor is a null singular value and is dropped.
    // Rows between that floor and the retraction cutoff stay in the reported
    // rank, but inverting them replaces a second-order residual with a
    // first-order Cartesian move, so the step uses the resolved rows only.
    Eigen::MatrixXd correction_basis;
    Eigen::MatrixXd step_basis;
    {
        SparseWilsonMatrix anchor_wilson(
            static_cast<Eigen::Index>(regular_rows.size()), n_active);
        anchor_wilson.setFromTriplets(anchor_entries.begin(),
                                      anchor_entries.end());
        if (n_active == 0) return fail();
        if (n_active <= kExactWilsonQrColumns) {
            SparseWilsonQr anchor_qr;
            Eigen::Index anchor_compact = 0;
            Eigen::MatrixXd anchor_inverse;
            Eigen::VectorXd anchor_sigma;
            if (!factorSparseWilson(anchor_wilson, anchor_qr, anchor_compact,
                                    correction_basis, anchor_inverse,
                                    &anchor_sigma)) {
                return fail();
            }
            const double sigma_max =
                anchor_sigma.size() == 0 ? 0.0 : anchor_sigma.maxCoeff();
            Eigen::MatrixXd chart_basis;
            selectRowSpace(correction_basis, anchor_sigma, sigma_max,
                           anchor_wilson.rows(), anchor_wilson.cols(),
                           chart_basis, step_basis);
            correction_basis = std::move(chart_basis);
        } else if (!refinedWilsonRowSpace(anchor_wilson, correction_basis,
                                          step_basis)) {
            return fail();
        }
    }
    report.anchor_rank = correction_basis.cols();
    if (step_basis.cols() <= 0) return fail();

    const int max_steps = std::max<int>(1, static_cast<int>(n_active));
    const double eps = std::numeric_limits<double>::epsilon();
    bool any_accepted = false;
    // current_values contains the primitives at the accepted geometry x.
    for (int iter = 0; iter < max_steps; ++iter) {
        report.iterations = iter + 1;
        const Eigen::VectorXd residual = subsetResidual(current_values);
        if (residual.norm() <= residual_tol) return finish(x);
        // J and J^T residual from one sparse pass. The Gauss-Newton step is
        // the min-norm solution of J V y = residual. V is the resolved part
        // of the anchor row space. The same sparse QR and compact-R SVD
        // produce the step when V is narrow enough; a wide V is already
        // deflated, so the normal matrix is factored directly.
        const bool wide_step = step_basis.cols() > kExactWilsonQrColumns;
        std::vector<Eigen::Triplet<double>> entries;
        Eigen::MatrixXd jtj;
        if (!wide_step)
            entries.reserve(static_cast<std::size_t>(residual.size()) * 12);
        else
            jtj = Eigen::MatrixXd::Zero(n_active, n_active);
        Eigen::VectorXd jtr = Eigen::VectorXd::Zero(n_active);
        bool rows_defined = true;
        for (Eigen::Index row = 0; row < residual.size(); ++row) {
            const std::size_t primitive_row =
                regular_rows[static_cast<std::size_t>(row)];
            try {
                primitiveGradient(primitives_[primitive_row], x, box,
                                  full_gradient);
            } catch (const std::invalid_argument&) {
                rows_defined = false;
                break;
            }
            harvestRow(primitives_[primitive_row], full_gradient,
                       active_of_full, true, sparse);
            ++report.wilson_rows_evaluated;
            for (int i = 0; i < sparse.nnz; ++i) {
                const Eigen::Index column =
                    sparse.column[static_cast<std::size_t>(i)];
                const double value = sparse.value[static_cast<std::size_t>(i)];
                if (!wide_step)
                    entries.emplace_back(row, column, value);
                else {
                    for (int j = 0; j < sparse.nnz; ++j) {
                        jtj(column,
                            sparse.column[static_cast<std::size_t>(j)]) +=
                            value * sparse.value[static_cast<std::size_t>(j)];
                    }
                }
                jtr(column) += value * residual(row);
            }
        }
        // An undefined or vanishing primitive gradient is not a retracted
        // point, including when an earlier iterate had already been accepted.
        if (!rows_defined || !jtr.allFinite()) return fail();
        Eigen::VectorXd coefficients;
        if (!wide_step) {
            SparseWilsonMatrix wilson(residual.size(), n_active);
            wilson.setFromTriplets(entries.begin(), entries.end());
            SparseWilsonQr qr;
            Eigen::Index compact_rows = 0;
            Eigen::MatrixXd r_factor;
            if (!qrSparseWilson(wilson, qr, compact_rows, r_factor))
                return fail();
            const Eigen::MatrixXd permuted_basis =
                qr.colsPermutation().transpose() * step_basis;
            const Eigen::MatrixXd projected_r = r_factor * permuted_basis;
            if (!projected_r.allFinite()) return fail();
            const double jacobian_norm = projected_r.norm();
            if (!(jacobian_norm > 0.0)) return fail();
            const Eigen::VectorXd projected = step_basis.transpose() * jtr;
            if (!projected.allFinite()) return fail();
            // First-order stationarity of the least-squares objective: the
            // residual is orthogonal to the allowed correction derivatives
            // up to the resolution of the product. A redundant target need
            // not have a zero residual at this fixed point.
            if (projected.norm() <= eps * jacobian_norm * residual.norm()) {
                return finish(best);
            }
            CompactRFactor reduced;
            if (!factorCompactR(projected_r, retractionStepThreshold(),
                                reduced)) {
                return any_accepted ? finish(best) : fail();
            }
            const Eigen::VectorXd qt = qr.matrixQ().adjoint() * residual;
            if (qt.size() < compact_rows ||
                !qt.head(compact_rows).allFinite()) {
                return any_accepted ? finish(best) : fail();
            }
            coefficients =
                reduced.right * (reduced.inverse_left * qt.head(compact_rows));
        } else {
            if (!jtj.allFinite()) return fail();
            const Eigen::MatrixXd normal =
                step_basis.transpose() * jtj * step_basis;
            const Eigen::VectorXd projected = step_basis.transpose() * jtr;
            double gram_trace = 0.0;
            for (Eigen::Index i = 0; i < normal.rows(); ++i)
                gram_trace += normal(i, i);
            const double jacobian_norm = std::sqrt(std::max(0.0, gram_trace));
            if (!normal.allFinite() || !projected.allFinite() ||
                !(jacobian_norm > 0.0)) {
                return fail();
            }
            if (projected.norm() <= eps * jacobian_norm * residual.norm()) {
                return finish(best);
            }
            if (!solveDeflatedNormal(normal, projected, coefficients)) {
                return any_accepted ? finish(best) : fail();
            }
        }
        const Eigen::VectorXd delta_active = step_basis * coefficients;
        if (delta_active.size() != n_active || !delta_active.allFinite() ||
            !(delta_active.norm() > 0.0)) {
            return any_accepted ? finish(best) : fail();
        }
        // A correction below the resolution of the interatomic vectors
        // does not move the geometry. That is not a retraction unless a
        // step was already accepted or the constraint residual itself is
        // within tolerance.
        const double coordinate_scale =
            translationInvariantCoordinateScale(x, primitives_, regular_rows);
        const double delta_norm = delta_active.norm();
        if (delta_norm <= eps * coordinate_scale) {
            if (any_accepted || residual.norm() <= residual_tol)
                return finish(best);
            return fail();
        }
        const double residual_before = best_residual;

        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < std::numeric_limits<double>::digits; ++ls) {
            // Further halving would not change the stored coordinates.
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
                any_accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            if (any_accepted || best_residual <= residual_tol)
                return finish(best);
            return fail();
        }
        if (best_residual <= residual_tol) return finish(best);
        // Stationarity: a decrease below the resolution of the residual is
        // the least-squares floor of an inconsistent (redundant) target.
        if (residual_before - best_residual <= eps * residual_before) {
            return finish(best);
        }
    }
    return any_accepted ? finish(best) : fail();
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
    const Eigen::VectorXd ds =
        coordinates.linearizedChange(positions, cartesian_step);
    if (ds.size() == 0) return cartesian_step;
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
    const Eigen::VectorXd retracted =
        coordinates.retractLinearized(positions, scaled);
    if (retracted.size() != positions.size() || !retracted.allFinite()) {
        throw InternalCoordinateRetractionFailed(
            "internal coordinate retraction failed");
    }
    return retracted;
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

Eigen::MatrixXd AffineCoordinateChart::directionalJacobian(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& direction) const
{
    validatePositions(positions);
    if (direction.size() != positions.size())
        throw std::invalid_argument(
            "affine coordinate direction has invalid shape");
    return Eigen::MatrixXd::Zero(tangent_basis_.cols(), positions.size());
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
    const Eigen::Index n = anchor_positions_.size();
    const auto& primitives = internal_coordinates_->primitives();
    if (n == 0 || primitives.empty()) return;
    const PairBox box(internal_coordinates_->cell());
    Eigen::VectorXd gradient(n);
    std::vector<Eigen::Index> unused;
    SparseRow sparse;
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(12 * primitives.size());
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives.size()); ++row) {
        const auto& primitive = primitives[static_cast<std::size_t>(row)];
        primitiveGradient(primitive, anchor_positions_, box, gradient);
        harvestRow(primitive, gradient, unused, false, sparse);
        for (int i = 0; i < sparse.nnz; ++i) {
            entries.emplace_back(row,
                                 sparse.column[static_cast<std::size_t>(i)],
                                 sparse.value[static_cast<std::size_t>(i)]);
        }
    }

    // Sparse QR applies orthogonal transformations directly to B, so it
    // does not square B's condition number. Only the compact R factor is
    // dense for the final SVD. The rank cutoff is machine epsilon times
    // max(m, n), matching constraintFreeBasis and the dense SVD in the
    // chart parity sweep. Eigen's own default is epsilon times the
    // diagonal size min(m, n); the wider cutoff is the one those dense
    // comparisons use, and it drops roundoff singular values of a
    // primitive-redundant Wilson matrix. Retraction uses this same
    // factorisation for its row space and Gauss-Newton steps.
    SparseWilsonMatrix wilson(static_cast<Eigen::Index>(primitives.size()), n);
    wilson.setFromTriplets(entries.begin(), entries.end());
    if (!factorSparseWilson(wilson, anchor_qr_, compact_qr_rows_,
                            tangent_basis_, inverse_r_left_)) {
        tangent_basis_.resize(0, 0);
        inverse_r_left_.resize(0, 0);
        return;
    }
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
    const Eigen::VectorXd qt_delta = anchor_qr_.matrixQ().adjoint() * delta;
    return inverse_r_left_ * qt_delta.head(compact_qr_rows_);
}

Eigen::MatrixXd InternalCoordinateChart::jacobian(
    const Eigen::VectorXd& positions) const
{
    if (!valid()) return Eigen::MatrixXd{};
    if (positions.size() != anchor_positions_.size() || !positions.allFinite())
        throw std::invalid_argument(
            "internal coordinate chart positions have invalid shape or values");
    const Eigen::Index n = anchor_positions_.size();
    const PairBox box(internal_coordinates_->cell());
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(12 * internal_coordinates_->primitives().size());
    Eigen::VectorXd gradient_query(n);
    std::vector<Eigen::Index> unused;
    SparseRow right;
    const auto& primitives = internal_coordinates_->primitives();
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives.size()); ++row) {
        const auto& primitive = primitives[static_cast<std::size_t>(row)];
        primitiveGradient(primitive, positions, box, gradient_query);
        harvestRow(primitive, gradient_query, unused, false, right);
        for (int i = 0; i < right.nnz; ++i) {
            entries.emplace_back(row, right.column[static_cast<std::size_t>(i)],
                                 right.value[static_cast<std::size_t>(i)]);
        }
    }
    SparseWilsonMatrix wilson(static_cast<Eigen::Index>(primitives.size()), n);
    wilson.setFromTriplets(entries.begin(), entries.end());
    Eigen::MatrixXd qt_wilson(compact_qr_rows_, n);
    for (Eigen::Index column = 0; column < n; ++column) {
        const Eigen::VectorXd dense_column(wilson.col(column));
        const Eigen::VectorXd transformed =
            anchor_qr_.matrixQ().adjoint() * dense_column;
        qt_wilson.col(column) = transformed.head(compact_qr_rows_);
    }
    return inverse_r_left_ * qt_wilson;
}

Eigen::MatrixXd InternalCoordinateChart::directionalJacobian(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& direction) const
{
    if (!valid()) return Eigen::MatrixXd{};
    const Eigen::MatrixXd wilson_derivative =
        internal_coordinates_->directionalJacobian(positions, direction);
    Eigen::MatrixXd qt_derivative(compact_qr_rows_, wilson_derivative.cols());
    for (Eigen::Index column = 0; column < wilson_derivative.cols(); ++column) {
        const Eigen::VectorXd transformed =
            anchor_qr_.matrixQ().adjoint() * wilson_derivative.col(column);
        qt_derivative.col(column) = transformed.head(compact_qr_rows_);
    }
    return inverse_r_left_ * qt_derivative;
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
