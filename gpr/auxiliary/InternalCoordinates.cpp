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
#include "../dimer/Dimer.h"
#include "../linalg/SafeMath.h"
#include "../ml/RgminObjective.h"
#include "MinImage.h"

namespace gpr {
namespace geometry {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// Overflow-safe Euclidean norms. std::hypot scales, so a component past
// ~1e154 does not flush the way sqrt(x*x + y*y + z*z) does.
double safeHypot(double x, double y)
{
    return std::hypot(x, y);
}

double blueNorm2(const Eigen::Vector3d& v)
{
    return std::hypot(v.x(), v.y(), v.z());
}

// Bond lengths must match Eigen's Vector3d::norm(), which is sqrt of the
// sum of squares. std::hypot is correctly rounded and differs by 1 ULP on
// ordinary coordinates. Fall back to hypot only when that sum overflows.
double cartesianNorm(const Eigen::Vector3d& v)
{
    const double sq = v.squaredNorm();
    if (std::isfinite(sq)) return std::sqrt(sq);
    return blueNorm2(v);
}

// Kahan, "How Futile are Mindless Assessments of Roundoff", section 12.
// theta = 2 atan2(||uh - vh||, ||uh + vh||) lies in [0, pi]. Folding to
// the acute angle would map a linear molecule onto 0.
double kahanAxisAngle(const Eigen::Vector3d& u, const Eigen::Vector3d& v)
{
    const double nu = blueNorm2(u);
    const double nv = blueNorm2(v);
    if (!(nu > std::numeric_limits<double>::min()) ||
        !(nv > std::numeric_limits<double>::min())) {
        throw UndefinedInternalCoordinate(
            "internal coordinate angle has zero-length leg");
    }
    const Eigen::Vector3d uh = u / nu;
    const Eigen::Vector3d vh = v / nv;
    return 2.0 * std::atan2(blueNorm2(uh - vh), blueNorm2(uh + vh));
}

// Sine of the angle between u and v, computed from unit vectors so the
// cross product cannot overflow.
double legSine(const Eigen::Vector3d& u, const Eigen::Vector3d& v)
{
    const double nu = blueNorm2(u);
    const double nv = blueNorm2(v);
    if (!(nu > 0.0) || !(nv > 0.0) || !std::isfinite(nu) ||
        !std::isfinite(nv)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return blueNorm2((u / nu).cross(v / nv));
}

bool dihedralLegsDegenerate(const Eigen::Vector3d& dx1,
                            const Eigen::Vector3d& dx2,
                            const Eigen::Vector3d& dx3)
{
    const double sin_b = legSine(dx1, dx2);
    const double sin_c = legSine(dx2, dx3);
    if (!std::isfinite(sin_b) || !std::isfinite(sin_c)) return true;
    return angleIsCollinear(sin_b * sin_b) || angleIsCollinear(sin_c * sin_c);
}

// Unit bending-plane normal. A collinear triple has no usable plane, so
// the reference is left unset rather than filled with roundoff.
bool bendingPlaneNormal(const Eigen::Vector3d& u, const Eigen::Vector3d& v,
                        Eigen::Vector3d& normal)
{
    const double sine = legSine(u, v);
    if (!std::isfinite(sine) || angleIsCollinear(sine * sine)) return false;
    const double nu = blueNorm2(u);
    const double nv = blueNorm2(v);
    const Eigen::Vector3d n = (u / nu).cross(v / nv);
    normal = n / sine;
    return normal.allFinite();
}

// Orthonormal bend axes perpendicular to a unit antiparallel axis.
// Returns false instead of dividing by a zero or non-finite normal.
bool linearBendFrame(const Eigen::Vector3d& axis, Eigen::Vector3d& n1,
                     Eigen::Vector3d& n2)
{
    if (!axis.allFinite() || !(blueNorm2(axis) > 0.0)) return false;
    int least = 0;
    for (int k = 1; k < 3; ++k) {
        if (std::abs(axis(k)) < std::abs(axis(least))) least = k;
    }
    Eigen::Vector3d e = Eigen::Vector3d::Zero();
    e(least) = 1.0;
    n1 = axis.cross(e);
    const double n1n = blueNorm2(n1);
    if (!(n1n > 0.0) || !n1.allFinite()) return false;
    n1 /= n1n;
    n2 = axis.cross(n1);
    return n2.allFinite() && blueNorm2(n2) > 0.0;
}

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
        const double r = cartesianNorm(box.displacement(a, b));
        if (!(r > std::numeric_limits<double>::min()) || !std::isfinite(r)) {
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
        return kahanAxisAngle(u, v);
    }
    if (primitive.kind == PrimitiveKind::LinearBend) {
        const auto a = atomPosition(x, primitive.atoms[0]);
        const auto b = atomPosition(x, primitive.atoms[1]);
        const auto c = atomPosition(x, primitive.atoms[2]);
        const auto u = box.displacement(b, a);
        const auto v = box.displacement(b, c);
        if (!primitive.reference.allFinite()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has a non-finite reference");
        }
        const double ru = blueNorm2(u);
        const double rv = blueNorm2(v);
        if (!(ru > std::numeric_limits<double>::min()) ||
            !(rv > std::numeric_limits<double>::min())) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has zero-length leg");
        }
        const double value = primitive.reference.dot(u / ru + v / rv);
        if (!std::isfinite(value)) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has a non-finite reference");
        }
        return value;
    }

    const auto a = atomPosition(x, primitive.atoms[0]);
    const auto b = atomPosition(x, primitive.atoms[1]);
    const auto c = atomPosition(x, primitive.atoms[2]);
    const auto d = atomPosition(x, primitive.atoms[3]);
    const auto dx1 = box.displacement(a, b);
    const auto dx2 = box.displacement(b, c);
    const auto dx3 = box.displacement(c, d);
    const double l1 = blueNorm2(dx1);
    const double l2 = blueNorm2(dx2);
    const double l3 = blueNorm2(dx3);
    if (!(l1 > std::numeric_limits<double>::min()) ||
        !(l2 > std::numeric_limits<double>::min()) ||
        !(l3 > std::numeric_limits<double>::min()) ||
        dihedralLegsDegenerate(dx1, dx2, dx3)) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has degenerate plane");
    }
    // The dihedral is invariant under positive scaling of each leg. Evaluate
    // it on unit legs so the plane normals cannot overflow to infinity.
    const Eigen::Vector3d e1 = dx1 / l1;
    const Eigen::Vector3d e2 = dx2 / l2;
    const Eigen::Vector3d e3 = dx3 / l3;
    const Eigen::Vector3d n1 = e1.cross(e2);
    const Eigen::Vector3d n2 = e2.cross(e3);
    const double numer = e2.dot(n1.cross(n2));
    const double denom = n1.dot(n2);
    if (!std::isfinite(numer) || !std::isfinite(denom) ||
        !(safeHypot(numer, denom) > 0.0)) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has degenerate plane");
    }
    return std::atan2(numer, denom);
}

// Derivatives of a primitive by the positions of its own atoms, in the order
// of PrimitiveInternal::atoms. Slots past the arity are not written.
using AtomGradients = std::array<Eigen::Vector3d, 4>;

void primitiveAtomGradients(const PrimitiveInternal& primitive,
                            const Eigen::VectorXd& x, const PairBox& box,
                            AtomGradients& gradients)
{
    if (primitive.kind == PrimitiveKind::Bond) {
        const Eigen::Vector3d a = atomPosition(x, primitive.atoms[0]);
        const Eigen::Vector3d b = atomPosition(x, primitive.atoms[1]);
        const Eigen::Vector3d d = box.displacement(a, b);
        const double r = cartesianNorm(d);
        if (!(r > std::numeric_limits<double>::min()) || !std::isfinite(r)) {
            throw UndefinedInternalCoordinate(
                "internal coordinate bond has zero length");
        }
        gradients[0] = -d / r;
        gradients[1] = d / r;
        return;
    }

    if (primitive.kind == PrimitiveKind::Angle) {
        const Eigen::Vector3d a = atomPosition(x, primitive.atoms[0]);
        const Eigen::Vector3d b = atomPosition(x, primitive.atoms[1]);
        const Eigen::Vector3d c = atomPosition(x, primitive.atoms[2]);
        const Eigen::Vector3d u = box.displacement(b, a);
        const Eigen::Vector3d v = box.displacement(b, c);
        const double ru = blueNorm2(u);
        const double rv = blueNorm2(v);
        if (!(ru > std::numeric_limits<double>::min()) ||
            !(rv > std::numeric_limits<double>::min())) {
            throw UndefinedInternalCoordinate(
                "internal coordinate angle has zero-length leg");
        }
        const Eigen::Vector3d uh = u / ru;
        const Eigen::Vector3d vh = v / rv;
        const Eigen::Vector3d plane = uh.cross(vh);
        const double sin_theta = blueNorm2(plane);
        const double sin2 = sin_theta * sin_theta;
        if (angleIsCollinear(sin2)) {
            // Cone point. p = n0 x u_hat is the in-plane transverse direction.
            // Antiparallel cone (theta -> pi): both ends move toward -p, so
            // d theta / d c = -p/|v|. Parallel cone (theta -> 0): the c end
            // flips, d theta / d c = +p/|v|. d theta / d a = -p/|u| on both.
            // Without a reference the direction is undefined.
            if (primitive.reference.allFinite() &&
                primitive.reference.squaredNorm() > 0.0) {
                Eigen::Vector3d p = primitive.reference.cross(uh);
                const double pn = blueNorm2(p);
                if (pn > std::numeric_limits<double>::min() && p.allFinite()) {
                    p /= pn;
                    const Eigen::Vector3d da = -p / ru;
                    const double end_sign = uh.dot(vh) > 0.0 ? 1.0 : -1.0;
                    const Eigen::Vector3d dc = end_sign * (p / rv);
                    gradients[0] = da;
                    gradients[1] = -da - dc;
                    gradients[2] = dc;
                    return;
                }
            }
            throw UndefinedInternalCoordinate(
                "internal coordinate angle is collinear");
        }
        // Each end-atom derivative is perpendicular to its bond and
        // has magnitude 1 / bond length, including near-linear bends.
        const Eigen::Vector3d normal = plane / sin_theta;
        const Eigen::Vector3d dtheta_du = uh.cross(normal) / ru;
        const Eigen::Vector3d dtheta_dv = normal.cross(vh) / rv;
        gradients[0] = dtheta_du;
        gradients[1] = -dtheta_du - dtheta_dv;
        gradients[2] = dtheta_dv;
        return;
    }

    if (primitive.kind == PrimitiveKind::LinearBend) {
        // d(n . u_hat)/da = (I - u_hat u_hat^T) n / |u|; same for v at c;
        // atom b carries minus the sum. Smooth for every non-degenerate leg.
        const Eigen::Vector3d a = atomPosition(x, primitive.atoms[0]);
        const Eigen::Vector3d b = atomPosition(x, primitive.atoms[1]);
        const Eigen::Vector3d c = atomPosition(x, primitive.atoms[2]);
        const Eigen::Vector3d u = box.displacement(b, a);
        const Eigen::Vector3d v = box.displacement(b, c);
        if (!primitive.reference.allFinite()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has a non-finite reference");
        }
        const double ru = blueNorm2(u);
        const double rv = blueNorm2(v);
        if (!(ru > std::numeric_limits<double>::min()) ||
            !(rv > std::numeric_limits<double>::min())) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has zero-length leg");
        }
        const Eigen::Vector3d uh = u / ru;
        const Eigen::Vector3d vh = v / rv;
        const Eigen::Vector3d& n = primitive.reference;
        const Eigen::Vector3d da = (n - uh.dot(n) * uh) / ru;
        const Eigen::Vector3d dc = (n - vh.dot(n) * vh) / rv;
        if (!da.allFinite() || !dc.allFinite()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate linear bend has a non-finite reference");
        }
        gradients[0] = da;
        gradients[1] = -da - dc;
        gradients[2] = dc;
        return;
    }

    const Eigen::Vector3d a = atomPosition(x, primitive.atoms[0]);
    const Eigen::Vector3d b = atomPosition(x, primitive.atoms[1]);
    const Eigen::Vector3d c = atomPosition(x, primitive.atoms[2]);
    const Eigen::Vector3d d = atomPosition(x, primitive.atoms[3]);
    const Eigen::Vector3d dx1 = box.displacement(a, b);
    const Eigen::Vector3d dx2 = box.displacement(b, c);
    const Eigen::Vector3d dx3 = box.displacement(c, d);
    const double dx2_norm = blueNorm2(dx2);
    if (!(dx2_norm > std::numeric_limits<double>::min())) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has zero central bond");
    }
    if (dihedralLegsDegenerate(dx1, dx2, dx3)) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has degenerate plane");
    }
    const Eigen::Vector3d n1 = dx1.cross(dx2);
    const Eigen::Vector3d n2 = dx2.cross(dx3);
    const double numer = dx2.dot(n1.cross(n2));
    const double denom_dihedral = dx2_norm * n1.dot(n2);
    if (!std::isfinite(numer) || !std::isfinite(denom_dihedral)) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has degenerate plane");
    }
    // d(atan2(n, d))/dx = (d dn - n dd) / (n^2 + d^2). Scale by
    // max(|n|, |d|) so the denominator cannot overflow to infinity and
    // wipe a well-defined derivative out to zero.
    const double scale = std::max(std::abs(numer), std::abs(denom_dihedral));
    const double ns = numer / scale;
    const double ds = denom_dihedral / scale;
    const double hypot2 = ns * ns + ds * ds;
    if (!(scale > 0.0) || !(hypot2 > 0.0) || !std::isfinite(hypot2)) {
        throw UndefinedInternalCoordinate(
            "internal coordinate dihedral has degenerate plane");
    }
    const double atan_den = scale * hypot2;

    const Eigen::Vector3d n1_cross_n2 = n1.cross(n2);
    const double n1_dot_n2 = n1.dot(n2);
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
            const double component = (ds * dnumer - ns * ddenom) / atan_den;
            if (!std::isfinite(component)) {
                throw UndefinedInternalCoordinate(
                    "internal coordinate dihedral has degenerate plane");
            }
            gradients[static_cast<std::size_t>(local_atom)](dim) = component;
        }
    }
}

bool gradientsFinite(const PrimitiveInternal& primitive,
                     const AtomGradients& gradients)
{
    for (int slot = 0; slot < primitive.arity(); ++slot) {
        if (!gradients[static_cast<std::size_t>(slot)].allFinite())
            return false;
    }
    return true;
}

void primitiveGradient(const PrimitiveInternal& primitive,
                       const Eigen::VectorXd& x, const PairBox& box,
                       Eigen::VectorXd& gradient)
{
    if (gradient.size() != x.size()) {
        gradient.resize(x.size());
    }
    gradient.setZero();
    AtomGradients gradients;
    gradients.fill(Eigen::Vector3d::Zero());
    primitiveAtomGradients(primitive, x, box, gradients);
    for (int slot = 0; slot < primitive.arity(); ++slot) {
        addAtomGradient(gradient,
                        primitive.atoms[static_cast<std::size_t>(slot)],
                        gradients[static_cast<std::size_t>(slot)]);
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

/// Derivatives of a primitive's Cartesian gradient along the columns of
/// directions, by forward mode over forward mode: the outer derivative is
/// the gradient in the primitive's own atom coordinates, the inner one runs
/// over the directions. Rows follow the atom slots of the primitive, three
/// per slot; the rows of a slot beyond its arity are zero. The identity
/// returns the primitive's Hessian in those coordinates.
template <int Directions>
Eigen::Matrix<double, 12, Directions> primitiveGradientDerivatives(
    const PrimitiveInternal& primitive, const Eigen::VectorXd& x,
    const Eigen::Matrix<double, 12, Directions>& directions, const PairBox& box)
{
    using Tangent = Eigen::Matrix<double, Directions, 1>;
    using Inner = Eigen::AutoDiffScalar<Tangent>;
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
                seed(j) =
                    Inner(j == 3 * k + dim ? 1.0 : 0.0, Tangent::Zero().eval());
            local[static_cast<std::size_t>(k)](dim) =
                Outer(Inner(x(3 * atom + dim),
                            Tangent(directions.row(3 * k + dim).transpose())),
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
    Eigen::Matrix<double, 12, Directions> out =
        Eigen::Matrix<double, 12, Directions>::Zero();
    for (int row = 0; row < 3 * arity; ++row)
        out.row(row) = value.derivatives()(row).derivatives().transpose();
    return out;
}

/// Refuses a primitive whose gradient or curvature is undefined at x: the
/// geometries its gradient refuses, a valence angle at collinearity and a
/// dihedral over a collinear bond angle.
void requirePrimitiveCurvature(const PrimitiveInternal& primitive,
                               const Eigen::VectorXd& x, const PairBox& box)
{
    AtomGradients gradients;
    gradients.fill(Eigen::Vector3d::Zero());
    primitiveAtomGradients(primitive, x, box, gradients);
    if (primitive.kind == PrimitiveKind::Angle) {
        const Eigen::Vector3d b = atomPosition(x, primitive.atoms[1]);
        const Eigen::Vector3d u =
            box.displacement(b, atomPosition(x, primitive.atoms[0]));
        const Eigen::Vector3d v =
            box.displacement(b, atomPosition(x, primitive.atoms[2]));
        const double sine = legSine(u, v);
        if (!std::isfinite(sine) || angleIsCollinear(sine * sine)) {
            throw UndefinedInternalCoordinate(
                "internal coordinate angle curvature is undefined at "
                "collinearity");
        }
    } else if (primitive.kind == PrimitiveKind::Dihedral) {
        const Eigen::Vector3d a = atomPosition(x, primitive.atoms[0]);
        const Eigen::Vector3d b = atomPosition(x, primitive.atoms[1]);
        const Eigen::Vector3d c = atomPosition(x, primitive.atoms[2]);
        const Eigen::Vector3d d = atomPosition(x, primitive.atoms[3]);
        if (dihedralLegsDegenerate(box.displacement(a, b),
                                   box.displacement(b, c),
                                   box.displacement(c, d))) {
            throw UndefinedInternalCoordinate(
                "internal coordinate dihedral curvature is undefined at "
                "a collinear bond angle");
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
    const double ru = blueNorm2(u);
    const double rv = blueNorm2(v);
    if (!(ru > std::numeric_limits<double>::min()) ||
        !(rv > std::numeric_limits<double>::min()))
        return false;
    const Eigen::Vector3d uh = u / ru;
    const Eigen::Vector3d vh = v / rv;
    // The cross of the unit vectors resolves a small bend without subtracting
    // two numbers near one. Topology and the gradient share this test.
    const double sine = blueNorm2(uh.cross(vh));
    const double sin2 = sine * sine;
    if (!std::isfinite(sin2)) {
        // No usable plane. Drop a dihedral (null axis). Do not invent a
        // linear-bend axis from a non-finite sine.
        return axis == nullptr;
    }
    if (!angleIsCollinear(sin2)) return false;
    if (axis != nullptr) {
        // A linear-bend axis exists only on the antiparallel cone. On the
        // parallel cone u_hat - v_hat vanishes, and dividing by that norm
        // writes NaN into the bend references.
        if (!(uh.dot(vh) < 0.0)) return false;
        const Eigen::Vector3d d = uh - vh;
        const double dn = blueNorm2(d);
        if (!(dn > 0.0) || !d.allFinite()) return false;
        *axis = d / dn;
        if (!axis->allFinite()) return false;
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
                Eigen::Vector3d nrm;
                if (bendingPlaneNormal(u, v, nrm)) kept.reference = nrm;
                out.push_back(kept);
                continue;
            }
            Eigen::Vector3d bend_1;
            Eigen::Vector3d bend_2;
            if (!linearBendFrame(axis, bend_1, bend_2)) {
                out.push_back(p);
                continue;
            }
            out.push_back(PrimitiveInternal::linearBend(p.atoms[0], p.atoms[1],
                                                        p.atoms[2], bend_1));
            out.push_back(PrimitiveInternal::linearBend(p.atoms[0], p.atoms[1],
                                                        p.atoms[2], bend_2));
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
                    Eigen::Vector3d bend_1;
                    Eigen::Vector3d bend_2;
                    if (!linearBendFrame(axis, bend_1, bend_2)) continue;
                    out.push_back(PrimitiveInternal::linearBend(
                        p.atoms[0], p.atoms[1], p.atoms[2], bend_1));
                    out.push_back(PrimitiveInternal::linearBend(
                        p.atoms[0], p.atoms[1], p.atoms[2], bend_2));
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
                    Eigen::Vector3d nrm;
                    if (bendingPlaneNormal(u, v, nrm)) {
                        kept.reference = nrm;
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
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives_.size()); ++row) {
        const auto& primitive = primitives_[static_cast<std::size_t>(row)];
        requirePrimitiveCurvature(primitive, positions, box);
        Eigen::Matrix<double, 12, 1> local =
            Eigen::Matrix<double, 12, 1>::Zero();
        for (int slot = 0; slot < primitive.arity(); ++slot)
            local.segment<3>(3 * slot) = direction.segment<3>(
                3 * primitive.atoms[static_cast<std::size_t>(slot)]);
        const Eigen::Matrix<double, 12, 1> change =
            primitiveGradientDerivatives<1>(primitive, positions, local, box);
        if (!change.allFinite()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate curvature is undefined at this geometry");
        }
        for (int slot = 0; slot < primitive.arity(); ++slot)
            out.block<1, 3>(
                row, 3 * primitive.atoms[static_cast<std::size_t>(slot)]) +=
                change.segment<3>(3 * slot).transpose();
    }
    return out;
}

Eigen::MatrixXd InternalCoordinateSet::weightedHessian(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& weights) const
{
    validatePositions(positions);
    if (weights.size() != static_cast<Eigen::Index>(primitives_.size()) ||
        !weights.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate weights have invalid shape or values");
    }
    Eigen::MatrixXd out =
        Eigen::MatrixXd::Zero(positions.size(), positions.size());
    const PairBox box(cell_);
    const Eigen::Matrix<double, 12, 12> identity =
        Eigen::Matrix<double, 12, 12>::Identity();
    for (Eigen::Index row = 0; row < weights.size(); ++row) {
        const auto& primitive = primitives_[static_cast<std::size_t>(row)];
        requirePrimitiveCurvature(primitive, positions, box);
        const Eigen::Matrix<double, 12, 12> hessian =
            primitiveGradientDerivatives<12>(primitive, positions, identity,
                                             box);
        if (!hessian.allFinite()) {
            throw UndefinedInternalCoordinate(
                "internal coordinate curvature is undefined at this geometry");
        }
        for (int a = 0; a < primitive.arity(); ++a)
            for (int b = 0; b < primitive.arity(); ++b)
                out.block<3, 3>(
                    3 * primitive.atoms[static_cast<std::size_t>(a)],
                    3 * primitive.atoms[static_cast<std::size_t>(b)]) +=
                    weights(row) * hessian.block<3, 3>(3 * a, 3 * b);
    }
    return 0.5 * (out + out.transpose());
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
                const AtomGradients& gradients,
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
            const double component =
                gradients[static_cast<std::size_t>(k)](dim);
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

// Adds the outer product of a sparse row with itself.
void addRowProduct(const SparseRow& row, Eigen::MatrixXd& gram)
{
    for (int i = 0; i < row.nnz; ++i) {
        const double value = row.value[static_cast<std::size_t>(i)];
        double* const column =
            gram.col(row.column[static_cast<std::size_t>(i)]).data();
        for (int j = 0; j < row.nnz; ++j) {
            column[row.column[static_cast<std::size_t>(j)]] +=
                value * row.value[static_cast<std::size_t>(j)];
        }
    }
}

using SparseWilsonMatrix = Eigen::SparseMatrix<double>;
using SparseWilsonRows = Eigen::SparseMatrix<double, Eigen::RowMajor>;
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
// Gabriel complex no longer fits the retraction budget. Up to this width the
// row space is the chart factorisation, and every step comes from that QR. A
// wider system is solved through its normal equations.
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

// Directions of the active coordinates that a wide Wilson matrix B does not
// resolve, and a metric on the others.
struct WideRowSpace {
    // Singular values above the chart's cutoff.
    Eigen::Index chart_rank = 0;
    // Orthonormal directions whose singular values are not inverted.
    Eigen::MatrixXd unresolved;
    // Cholesky factor of B^T B with its mean eigenvalue on ~unresolved~.
    Eigen::LLT<Eigen::MatrixXd> metric;

    // Component of an active-space vector in the row space of the step.
    [[nodiscard]] Eigen::VectorXd project(const Eigen::VectorXd& vector) const
    {
        const Eigen::VectorXd outside = unresolved.transpose() * vector;
        return vector - unresolved * outside;
    }
};

// Applies the cutoffs of selectRowSpace to orthonormal directions of a wide
// Wilson matrix. A direction that is not listed is resolved.
void selectUnresolved(const Eigen::MatrixXd& directions,
                      const Eigen::VectorXd& singular, double sigma_max,
                      Eigen::Index rows, WideRowSpace& space)
{
    const Eigen::Index cols = directions.rows();
    const double chart_cut = wilsonSvdThreshold(rows, cols) * sigma_max;
    const double step_cut = retractionStepThreshold() * sigma_max;
    space.chart_rank = cols;
    space.unresolved.resize(cols, singular.size());
    Eigen::Index dropped = 0;
    for (Eigen::Index i = 0; i < singular.size(); ++i) {
        const bool in_chart = singular(i) > chart_cut;
        if (!in_chart) --space.chart_rank;
        if (!in_chart || singular(i) < step_cut)
            space.unresolved.col(dropped++) = directions.col(i);
    }
    space.unresolved.conservativeResize(Eigen::NoChange, dropped);
}

// Orthonormal basis of the translations and rotations, restricted to the
// active coordinates.
Eigen::MatrixXd activeRigidMotions(
    const Eigen::VectorXd& positions,
    const std::vector<Eigen::Index>& active_columns)
{
    const gpr::Coord geometry = positions.transpose();
    const Eigen::MatrixXd motions = dimer::rigid_motion_basis(geometry);
    Eigen::MatrixXd active(static_cast<Eigen::Index>(active_columns.size()),
                           motions.cols());
    for (Eigen::Index row = 0; row < active.rows(); ++row)
        active.row(row) =
            motions.row(active_columns[static_cast<std::size_t>(row)]);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(active);
    return qr.householderQ() *
           Eigen::MatrixXd::Identity(active.rows(), active.cols());
}

Eigen::MatrixXd wilsonGram(const SparseWilsonRows& wilson)
{
    Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(wilson.cols(), wilson.cols());
    for (Eigen::Index row = 0; row < wilson.outerSize(); ++row) {
        for (SparseWilsonRows::InnerIterator a(wilson, row); a; ++a) {
            double* const column = gram.col(a.col()).data();
            for (SparseWilsonRows::InnerIterator b(wilson, row); b; ++b)
                column[b.col()] += a.value() * b.value();
        }
    }
    return gram;
}

// Right singular vectors and singular values of a wide Wilson matrix from the
// whole spectrum of B^T B. Its tail is refined by a Jacobi SVD of B W, the
// same decomposition the chart applies to compact R, so a rigid eigenvalue at
// the Gram floor is measured as a null singular value.
bool refinedWilsonSpectrum(const SparseWilsonRows& wilson,
                           const Eigen::MatrixXd& gram,
                           Eigen::MatrixXd& directions,
                           Eigen::VectorXd& singular)
{
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(gram);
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
    directions = solver.eigenvectors();
    singular.setZero(lambda.size());
    for (Eigen::Index i = tail; i < lambda.size(); ++i)
        singular(i) = std::sqrt(lambda(i));
    if (tail > 0) {
        const Eigen::MatrixXd tail_vectors =
            solver.eigenvectors().leftCols(tail);
        const Eigen::MatrixXd restricted = wilson * tail_vectors;
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(restricted,
                                                    Eigen::ComputeFullV);
        const Eigen::Index measured = svd.singularValues().size();
        // With more tail directions than rows, the last columns of V have no
        // singular value of their own: they are null.
        directions.leftCols(tail) =
            tail_vectors * svd.matrixV().rowwise().reverse();
        singular.segment(tail - measured, measured) =
            svd.singularValues().reverse();
    }
    return singular.allFinite() && directions.allFinite();
}

// Row space of a wide Wilson matrix. A complete set of primitives leaves only
// rigid motions unresolved, and an SVD of B on them measures which of their
// combinations are null: a frozen atom or a periodic cell resolves some. The
// condition number of the metric then proves that no other direction is
// unresolved. Separate fragments, a set of bonds alone or fewer primitives than
// coordinates fail that proof, and the whole spectrum of B^T B takes over.
bool wideWilsonRowSpace(const SparseWilsonRows& wilson,
                        const Eigen::MatrixXd& motions, WideRowSpace& space)
{
    const Eigen::Index cols = wilson.cols();
    const double eps = std::numeric_limits<double>::epsilon();
    const Eigen::MatrixXd gram = wilsonGram(wilson);
    const double trace = gram.trace();
    if (!gram.allFinite() || !(trace > 0.0)) return false;
    const auto factorMetric = [&](double shift) {
        Eigen::MatrixXd metric = gram;
        metric.noalias() += (trace / static_cast<double>(cols)) *
                            space.unresolved * space.unresolved.transpose();
        metric.diagonal().array() += shift;
        space.metric.compute(metric);
        return space.metric.info() == Eigen::Success;
    };
    if (wilson.rows() >= cols) {
        const Eigen::MatrixXd image = wilson * motions;
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(image, Eigen::ComputeThinV);
        // No eigenvalue exceeds the largest row sum of the magnitudes.
        const double sigma_max =
            std::sqrt(gram.cwiseAbs().rowwise().sum().maxCoeff());
        selectUnresolved(motions * svd.matrixV(), svd.singularValues(),
                         sigma_max, wilson.rows(), space);
        if (factorMetric(0.0) &&
            space.metric.rcond() > static_cast<double>(cols) * eps)
            return true;
    }
    Eigen::MatrixXd directions;
    Eigen::VectorXd singular;
    if (!refinedWilsonSpectrum(wilson, gram, directions, singular))
        return false;
    selectUnresolved(directions, singular, singular.maxCoeff(), wilson.rows(),
                     space);
    if (space.unresolved.cols() == cols) return false;
    // A resolved singular value near the cutoff has its square at the rounding
    // errors of B^T B. The shift keeps the factor positive there.
    return factorMetric(0.0) || factorMetric(eps * trace);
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

// J^T J, J^T (q - target) and |q - target|^2 at one correction of the
// Cartesian trial. The residual is infinite where a primitive is undefined.
struct NormalEquations {
    Eigen::VectorXd correction;
    Eigen::MatrixXd normal;
    Eigen::VectorXd gradient;
    double squared_residual = std::numeric_limits<double>::infinity();
};

// The least-squares problem of a wide retraction: the correction in the row
// space of the step that brings the primitives of the Cartesian trial closest
// to their targets. rgmin solves it with a trust-region Newton-CG method whose
// Hessian is the Gauss-Newton matrix J^T J and whose preconditioner is the
// metric of the anchor.
struct WideRetraction {
    const std::vector<PrimitiveInternal>& primitives;
    const std::vector<std::size_t>& rows;
    const Eigen::VectorXd& target;
    const std::vector<Eigen::Index>& active_columns;
    const std::vector<Eigen::Index>& active_of_full;
    const PairBox& box;
    const Eigen::VectorXd& trial;
    const double residual_tol;
    InternalCoordinateSet::RetractionReport& report;
    WideRowSpace space{};
    double scale = 1.0;
    // The geometry of the current model and the last trial.
    std::array<NormalEquations, 2> points{};
    std::size_t model = 0;
    funcmin::RgminCallbackFailure failure{};

    [[nodiscard]] Eigen::VectorXd geometry(const NormalEquations& point) const
    {
        Eigen::VectorXd positions = trial;
        for (Eigen::Index col = 0; col < point.correction.size(); ++col)
            positions(active_columns[static_cast<std::size_t>(col)]) +=
                point.correction(col);
        return positions;
    }

    void linearize(NormalEquations& point)
    {
        const Eigen::Index n_active = point.correction.size();
        point.normal.setZero(n_active, n_active);
        point.gradient.setZero(n_active);
        point.squared_residual = std::numeric_limits<double>::infinity();
        const Eigen::VectorXd positions = geometry(point);
        Eigen::VectorXd residual(target.size());
        AtomGradients gradients;
        gradients.fill(Eigen::Vector3d::Zero());
        SparseRow sparse;
        for (Eigen::Index row = 0; row < residual.size(); ++row) {
            const PrimitiveInternal& primitive =
                primitives[rows[static_cast<std::size_t>(row)]];
            try {
                residual(row) =
                    target(row) - primitiveValue(primitive, positions, box);
                primitiveAtomGradients(primitive, positions, box, gradients);
            } catch (const std::invalid_argument&) {
                return;
            }
            if (!gradientsFinite(primitive, gradients)) return;
            if (primitive.kind == PrimitiveKind::Angle ||
                primitive.kind == PrimitiveKind::Dihedral)
                residual(row) = wrapAngularResidual(residual(row));
            harvestRow(primitive, gradients, active_of_full, true, sparse);
            ++report.wilson_rows_evaluated;
            addRowProduct(sparse, point.normal);
            for (int i = 0; i < sparse.nnz; ++i)
                point.gradient(sparse.column[static_cast<std::size_t>(i)]) -=
                    sparse.value[static_cast<std::size_t>(i)] * residual(row);
        }
        const double squared = safemath::dot2(residual, residual);
        if (std::isfinite(squared) && point.gradient.allFinite())
            point.squared_residual = squared;
    }

    // The model or the last trial at this correction, or a new trial.
    NormalEquations& at(const Eigen::VectorXd& correction)
    {
        for (NormalEquations& point: points) {
            if (point.correction.size() == correction.size() &&
                point.correction == correction)
                return point;
        }
        NormalEquations& next = points[1 - model];
        next.correction = correction;
        ++report.iterations;
        linearize(next);
        return next;
    }

    static rgmin_status_t objective(void* user,
                                    const DLManagedTensorVersioned* x,
                                    double* value,
                                    DLManagedTensorVersioned* gradient) noexcept
    {
        auto& self = *static_cast<WideRetraction*>(user);
        return self.failure.invoke("retraction objective", [&] {
            const NormalEquations& point = self.at(funcmin::tensorToVec(x));
            auto out = funcmin::tensorToVec(gradient);
            *value = 0.5 * self.scale * point.squared_residual;
            // rgmin refuses an infinite value and stops at a zero gradient.
            if (std::isfinite(point.squared_residual) &&
                std::sqrt(point.squared_residual) > self.residual_tol)
                out = self.scale * self.space.project(point.gradient);
            else
                out.setZero();
            return RGMIN_SUCCESS;
        });
    }

    static rgmin_status_t curvature(void* user,
                                    const DLManagedTensorVersioned* x,
                                    const DLManagedTensorVersioned* direction,
                                    DLManagedTensorVersioned* product) noexcept
    {
        auto& self = *static_cast<WideRetraction*>(user);
        return self.failure.invoke("retraction curvature", [&] {
            const NormalEquations& point = self.at(funcmin::tensorToVec(x));
            self.model = static_cast<std::size_t>(&point - self.points.data());
            const Eigen::VectorXd image =
                point.normal * funcmin::tensorToVec(direction);
            funcmin::tensorToVec(product) =
                self.scale * self.space.project(image);
            return RGMIN_SUCCESS;
        });
    }

    static rgmin_status_t precondition(void* user,
                                       const DLManagedTensorVersioned* residual,
                                       DLManagedTensorVersioned* out) noexcept
    {
        auto& self = *static_cast<WideRetraction*>(user);
        return self.failure.invoke("retraction preconditioner", [&] {
            funcmin::tensorToVec(out) = self.space.project(
                self.space.metric.solve(funcmin::tensorToVec(residual)));
            return RGMIN_SUCCESS;
        });
    }
};

// Retracts a system with more than kExactWilsonQrColumns active columns.
// ~anchor_wilson~ is the Wilson matrix at ~anchor~, and ~step_norm~ the length
// of the Cartesian step. The report stays Failed without an accepted point.
void retractWide(WideRetraction& problem, const SparseWilsonRows& anchor_wilson,
                 const Eigen::VectorXd& anchor, double step_norm)
{
    InternalCoordinateSet::RetractionReport& report = problem.report;
    const auto accept = [&](const NormalEquations& point) {
        report.positions = problem.geometry(point);
        report.residual = std::sqrt(point.squared_residual);
        report.status = RetractionStatus::Retracted;
    };
    const Eigen::Index n_active = anchor_wilson.cols();
    NormalEquations& start = problem.points[0];
    start.correction.setZero(n_active);
    problem.linearize(start);
    const double start_squared = start.squared_residual;
    report.residual = std::sqrt(start_squared);
    if (!std::isfinite(start_squared)) return;
    if (report.residual <= problem.residual_tol) return accept(start);
    if (!wideWilsonRowSpace(anchor_wilson,
                            activeRigidMotions(anchor, problem.active_columns),
                            problem.space))
        return;
    report.anchor_rank = problem.space.chart_rank;

    // Rounding error of one primitive, and what it leaves of the gradient. A
    // redundant target has no zero residual, so stationarity ends the search.
    const double target_rms =
        problem.target.norm() /
        std::sqrt(static_cast<double>(problem.target.size()));
    const double resolution =
        std::numeric_limits<double>::epsilon() * std::max(1.0, target_rms);
    const double gradient_resolution =
        resolution * std::sqrt(start.normal.trace());
    const double gradient_norm = problem.space.project(start.gradient).norm();
    if (!std::isfinite(gradient_norm)) return;
    if (gradient_norm <= gradient_resolution) return accept(start);

    // rgmin solves its model to the square root of the gradient norm. This
    // scale asks for three digits at the start: another product with J^T J is
    // much cheaper than another pass over the primitives. In the metric of the
    // preconditioner the Gauss-Newton step is not longer than the residual, so
    // the first radius admits it. rgmin also holds the Cartesian length of a
    // step to the radius, which leaves room for twice the step it corrects.
    problem.scale = 1.0e-6 / gradient_norm;
    rgmin_control_t control{};
    control.maxiter = static_cast<std::size_t>(n_active);
    control.istep = 2.0 * (report.residual + step_norm);
    control.maxmove = -1.0;
    // rgmin stops at noise_c times these two. A change of the value has to
    // exceed its rounding error three times, and the gradient is compared with
    // the same resolution as at the start.
    control.noise_c = 3.0;
    control.noise_eps =
        problem.scale * gradient_resolution /
        (control.noise_c * std::sqrt(static_cast<double>(n_active)));
    control.noise_eps_f = problem.scale * resolution * report.residual;
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    Eigen::VectorXd correction = Eigen::VectorXd::Zero(n_active);
    const rgmin::TensorHandle tensor(rgmin::borrow_cpu_f64(
        correction.data(), static_cast<std::size_t>(n_active)));
    if (!tensor) throw std::bad_alloc();
    rgmin_report_t outcome{};
    const rgmin_status_t status = rgmin_minimize_hvp_precond(
        WideRetraction::objective, WideRetraction::curvature,
        WideRetraction::precondition, &problem, tensor.get(), &control, 0, 0,
        &outcome);
    problem.failure.rethrow();
    // rgmin accepts decreases only, so the better of the two kept points is at
    // least as good as its result, also when a collapsed radius ended the run.
    const NormalEquations& best =
        problem.points[1].squared_residual < problem.points[0].squared_residual
            ? problem.points[1]
            : problem.points[0];
    const bool stationary =
        status == RGMIN_SUCCESS && outcome.stop == RGMIN_STOP_NOISE_FLOOR;
    if (best.squared_residual < start_squared || stationary) accept(best);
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
    AtomGradients gradients;
    gradients.fill(Eigen::Vector3d::Zero());
    SparseRow sparse;
    for (std::size_t row = 0; row < primitives_.size(); ++row) {
        try {
            const double value =
                primitiveValue(primitives_[row], positions, box);
            primitiveAtomGradients(primitives_[row], positions, box, gradients);
            if (!std::isfinite(value) ||
                !gradientsFinite(primitives_[row], gradients)) {
                throw UndefinedInternalCoordinate(
                    "internal coordinate value is not finite");
            }
            harvestRow(primitives_[row], gradients, active_of_full, true,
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
    const double residual_tol =
        std::numeric_limits<double>::epsilon() * std::max(1.0, target.norm()) *
        std::max<double>(
            1.0, static_cast<double>(target.size() + active_columns_.size()));
    if (n_active > kExactWilsonQrColumns) {
        SparseWilsonRows anchor_wilson(target.size(), n_active);
        anchor_wilson.setFromTriplets(anchor_entries.begin(),
                                      anchor_entries.end());
        WideRetraction problem{.primitives = primitives_,
                               .rows = regular_rows,
                               .target = target,
                               .active_columns = active_columns_,
                               .active_of_full = active_of_full,
                               .box = box,
                               .trial = x,
                               .residual_tol = residual_tol,
                               .report = report};
        retractWide(problem, anchor_wilson, positions, active_step.norm());
        return report;
    }
    const auto subsetValues = [&](const Eigen::VectorXd& pos,
                                  Eigen::VectorXd& out) {
        out.resize(static_cast<Eigen::Index>(regular_rows.size()));
        for (Eigen::Index row = 0; row < out.size(); ++row) {
            const std::size_t primitive_row =
                regular_rows[static_cast<std::size_t>(row)];
            try {
                out(row) = primitiveValue(primitives_[primitive_row], pos, box);
                if (!std::isfinite(out(row))) return false;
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
                primitiveAtomGradients(primitives_[row], retracted, box,
                                       gradients);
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
    // SVD of compact R. A rigid-body motion is a null singular value there
    // and is dropped. Rows between that floor and the retraction cutoff stay
    // in the reported rank, but inverting them replaces a second-order
    // residual with a first-order Cartesian move, so the step uses the
    // resolved rows only.
    Eigen::MatrixXd correction_basis;
    Eigen::MatrixXd step_basis;
    {
        SparseWilsonMatrix anchor_wilson(
            static_cast<Eigen::Index>(regular_rows.size()), n_active);
        anchor_wilson.setFromTriplets(anchor_entries.begin(),
                                      anchor_entries.end());
        if (n_active == 0) return fail();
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
                       anchor_wilson.rows(), anchor_wilson.cols(), chart_basis,
                       step_basis);
        correction_basis = std::move(chart_basis);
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
        if (!residual.allFinite()) return fail();
        if (residual.norm() <= residual_tol) return finish(x);
        // J and J^T residual from one sparse pass. The Gauss-Newton step is
        // the min-norm solution of J V y = residual. V is the resolved part
        // of the anchor row space. The same sparse QR and compact-R SVD
        // produce the step.
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(static_cast<std::size_t>(residual.size()) * 12);
        Eigen::VectorXd jtr = Eigen::VectorXd::Zero(n_active);
        bool rows_defined = true;
        for (Eigen::Index row = 0; row < residual.size(); ++row) {
            const std::size_t primitive_row =
                regular_rows[static_cast<std::size_t>(row)];
            try {
                primitiveAtomGradients(primitives_[primitive_row], x, box,
                                       gradients);
            } catch (const std::invalid_argument&) {
                rows_defined = false;
                break;
            }
            if (!gradientsFinite(primitives_[primitive_row], gradients)) {
                rows_defined = false;
                break;
            }
            harvestRow(primitives_[primitive_row], gradients, active_of_full,
                       true, sparse);
            ++report.wilson_rows_evaluated;
            for (int i = 0; i < sparse.nnz; ++i) {
                const Eigen::Index column =
                    sparse.column[static_cast<std::size_t>(i)];
                const double value = sparse.value[static_cast<std::size_t>(i)];
                entries.emplace_back(row, column, value);
                jtr(column) += value * residual(row);
            }
        }
        // An undefined or vanishing primitive gradient is not a retracted
        // point, including when an earlier iterate had already been accepted.
        if (!rows_defined || !jtr.allFinite()) return fail();
        SparseWilsonMatrix wilson(residual.size(), n_active);
        wilson.setFromTriplets(entries.begin(), entries.end());
        SparseWilsonQr qr;
        Eigen::Index compact_rows = 0;
        Eigen::MatrixXd r_factor;
        if (!qrSparseWilson(wilson, qr, compact_rows, r_factor)) return fail();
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
        if (!factorCompactR(projected_r, retractionStepThreshold(), reduced)) {
            return any_accepted ? finish(best) : fail();
        }
        const Eigen::VectorXd qt = qr.matrixQ().adjoint() * residual;
        if (qt.size() < compact_rows || !qt.head(compact_rows).allFinite()) {
            return any_accepted ? finish(best) : fail();
        }
        const Eigen::VectorXd coefficients =
            reduced.right * (reduced.inverse_left * qt.head(compact_rows));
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
    AtomGradients gradients;
    gradients.fill(Eigen::Vector3d::Zero());
    std::vector<Eigen::Index> unused;
    SparseRow sparse;
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(12 * primitives.size());
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives.size()); ++row) {
        const auto& primitive = primitives[static_cast<std::size_t>(row)];
        primitiveAtomGradients(primitive, anchor_positions_, box, gradients);
        harvestRow(primitive, gradients, unused, false, sparse);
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
    AtomGradients gradients;
    gradients.fill(Eigen::Vector3d::Zero());
    std::vector<Eigen::Index> unused;
    SparseRow right;
    const auto& primitives = internal_coordinates_->primitives();
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(primitives.size()); ++row) {
        const auto& primitive = primitives[static_cast<std::size_t>(row)];
        primitiveAtomGradients(primitive, positions, box, gradients);
        harvestRow(primitive, gradients, unused, false, right);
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

Eigen::MatrixXd InternalCoordinateChart::weightedHessian(
    const Eigen::VectorXd& positions, const Eigen::VectorXd& weights) const
{
    if (!valid()) return Eigen::MatrixXd{};
    if (weights.size() != rank() || !weights.allFinite()) {
        throw std::invalid_argument(
            "internal coordinate chart weights have invalid shape or values");
    }
    // w . z = w . S^-1 U^T dq, so the primitive weights are U S^-1 w.
    Eigen::VectorXd compact = Eigen::VectorXd::Zero(anchor_qr_.rows());
    compact.head(compact_qr_rows_) = inverse_r_left_.transpose() * weights;
    const Eigen::VectorXd primitive_weights = anchor_qr_.matrixQ() * compact;
    return internal_coordinates_->weightedHessian(positions, primitive_weights);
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
