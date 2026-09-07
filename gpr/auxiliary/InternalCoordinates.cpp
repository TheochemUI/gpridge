// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "InternalCoordinates.h"
#include "MinImage.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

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
    Eigen::Vector3d out;
    out << x[3 * atom], x[3 * atom + 1], x[3 * atom + 2];
    return out;
}

void addAtomGradient(Eigen::VectorXd& gradient, int atom,
                     const Eigen::Vector3d& value)
{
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
            throw std::invalid_argument(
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
            throw std::invalid_argument(
                "internal coordinate angle has zero-length leg");
        }
        return std::atan2(u.cross(v).norm(), u.dot(v));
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
        throw std::invalid_argument(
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
            throw std::invalid_argument(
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
            throw std::invalid_argument(
                "internal coordinate angle has zero-length leg");
        }
        const Eigen::Vector3d cross = u.cross(v);
        const double cross_norm = cross.norm();
        const double sin_theta = cross_norm / denom;
        const double sin2 = sin_theta * sin_theta;
        if (sin2 <= std::numeric_limits<double>::min()) {
            throw std::invalid_argument(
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
        throw std::invalid_argument(
            "internal coordinate dihedral has zero central bond");
    }
    const Eigen::Vector3d n1 = dx1.cross(dx2);
    const Eigen::Vector3d n2 = dx2.cross(dx3);
    const double numer = dx2.dot(n1.cross(n2));
    const double denom_dihedral = dx2_norm * n1.dot(n2);
    const double atan_norm2 = numer * numer + denom_dihedral * denom_dihedral;
    if (atan_norm2 <= std::numeric_limits<double>::min()) {
        throw std::invalid_argument(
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

int PrimitiveInternal::arity() const
{
    switch (kind) {
        case PrimitiveKind::Bond:
            return 2;
        case PrimitiveKind::Angle:
            return 3;
        case PrimitiveKind::Dihedral:
            return 4;
    }
    return 0;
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

template <typename IsBlocked>
std::vector<std::pair<int, int>> pairwiseBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, IsBlocked is_blocked)
{
    validateGeometryPositions(n_atoms, positions);
    validateMovingAtoms(n_atoms, moving_atoms);

    std::vector<std::pair<int, int>> bonds;
    for (int a = 0; a < n_atoms; ++a) {
        const Eigen::Vector3d xa = positions.segment<3>(3 * a);
        for (int b = a + 1; b < n_atoms; ++b) {
            if (!atomIsMoving(a, moving_atoms) &&
                !atomIsMoving(b, moving_atoms)) {
                continue;
            }
            const Eigen::Vector3d xb = positions.segment<3>(3 * b);
            const double dab2 = (xb - xa).squaredNorm();
            if (dab2 <= 0.0) {
                throw std::invalid_argument(
                    "internal coordinate geometry has coincident atoms");
            }
            if (!is_blocked(a, b, xa, xb, dab2)) bonds.emplace_back(a, b);
        }
    }
    return bonds;
}

bool gabrielEdgeBlocked(int n_atoms, const Eigen::VectorXd& positions, int a,
                        int b, const Eigen::Vector3d& xa,
                        const Eigen::Vector3d& xb, double dab2)
{
    const Eigen::Vector3d midpoint = 0.5 * (xa + xb);
    const double radius2 = 0.25 * dab2;
    for (int k = 0; k < n_atoms; ++k) {
        if (k == a || k == b) continue;
        const Eigen::Vector3d xk = positions.segment<3>(3 * k);
        if ((xk - midpoint).squaredNorm() < radius2) return true;
    }
    return false;
}

bool relativeNeighborhoodEdgeBlocked(int n_atoms,
                                     const Eigen::VectorXd& positions, int a,
                                     int b, const Eigen::Vector3d& xa,
                                     const Eigen::Vector3d& xb, double dab2)
{
    for (int k = 0; k < n_atoms; ++k) {
        if (k == a || k == b) continue;
        const Eigen::Vector3d xk = positions.segment<3>(3 * k);
        const double dak2 = (xk - xa).squaredNorm();
        const double dbk2 = (xk - xb).squaredNorm();
        if (std::max(dak2, dbk2) < dab2) return true;
    }
    return false;
}

}  // namespace

std::vector<std::pair<int, int>> gabrielBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms)
{
    return bondGraph(n_atoms, positions, moving_atoms, BondGraphKind::Gabriel);
}

std::vector<std::pair<int, int>> relativeNeighborhoodBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms)
{
    return bondGraph(n_atoms, positions, moving_atoms,
                     BondGraphKind::RelativeNeighborhood);
}

std::vector<std::pair<int, int>> bondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, BondGraphKind kind)
{
    if (kind == BondGraphKind::RelativeNeighborhood) {
        return pairwiseBondGraph(n_atoms, positions, moving_atoms,
                                 [&](int a, int b, const Eigen::Vector3d& xa,
                                     const Eigen::Vector3d& xb, double dab2) {
                                     return relativeNeighborhoodEdgeBlocked(
                                         n_atoms, positions, a, b, xa, xb,
                                         dab2);
                                 });
    }
    return pairwiseBondGraph(n_atoms, positions, moving_atoms,
                             [&](int a, int b, const Eigen::Vector3d& xa,
                                 const Eigen::Vector3d& xb, double dab2) {
                                 return gabrielEdgeBlocked(n_atoms, positions,
                                                           a, b, xa, xb, dab2);
                             });
}

std::vector<std::pair<int, int>> unionBondGraph(
    int n_atoms, const std::vector<Eigen::VectorXd>& geometries,
    const std::vector<char>& moving_atoms, BondGraphKind kind)
{
    std::set<std::pair<int, int>> bonds;
    for (const auto& positions: geometries) {
        const auto graph = bondGraph(n_atoms, positions, moving_atoms, kind);
        bonds.insert(graph.begin(), graph.end());
    }
    return {bonds.begin(), bonds.end()};
}

std::vector<PrimitiveInternal> primitiveTopologyFromGeometry(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms, BondGraphKind kind)
{
    return primitiveTopologyFromBondGraph(
        n_atoms, bondGraph(n_atoms, positions, moving_atoms, kind));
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
    Eigen::VectorXd full_gradient(positions.size());
    for (std::size_t row = 0; row < primitives_.size(); ++row) {
        try {
            const double value = primitiveValue(primitives_[row], positions, box);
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
            target_values.push_back(value + active_gradient.dot(active_step));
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
    if (regular_rows.empty()) {
        report.positions = x;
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
                primitiveGradient(primitives_[primitive_row], pos, box, gradient);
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

    const int max_steps =
        std::max<int>(1, static_cast<int>(active_columns_.size()));
    const double eps = std::numeric_limits<double>::epsilon();
    // current_values stays valid for the live x: it is seeded above and
    // re-seeded from the accepted trial's values below, which are the
    // same primitives at the same geometry. Re-evaluating here repeated
    // that whole pass every iteration.
    for (int iter = 0; iter < max_steps; ++iter) {
        report.iterations = iter + 1;
        const Eigen::VectorXd residual = subsetResidual(current_values);
        if (residual.norm() <= residual_tol) return finish(x);
        Eigen::MatrixXd J;
        if (!subsetActiveJacobian(x, J)) break;
        if (J.rows() == 0 || J.cols() == 0) break;
        // First-order stationarity of the least-squares objective: the
        // residual is orthogonal to the range of J up to the resolution of
        // the product. This is the fixed point of the Gauss-Newton map for
        // an inconsistent (redundant) target.
        if ((J.transpose() * residual).norm() <=
            eps * J.norm() * residual.norm()) {
            return finish(best);
        }
        Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> cod(J);
        if (cod.rank() == 0) break;
        const Eigen::VectorXd delta_active = cod.solve(residual);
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

    anchor_internal_values_ = internal_coordinates_->values(anchor_positions_);
    const Eigen::MatrixXd B0 =
        internal_coordinates_->jacobian(anchor_positions_);
    if (B0.rows() == 0 || B0.cols() == 0) return;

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
