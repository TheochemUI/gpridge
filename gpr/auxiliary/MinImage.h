// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_MINIMAGE_H_
#define GPR_AUXILIARY_MINIMAGE_H_

#include <minimage.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace gpr {
namespace geometry {

/// Isolated molecule: every entry of the ASE-style 3x3 cell is zero.
[[nodiscard]] inline bool cellIsZero(const double cell[9]) noexcept
{
    for (int i = 0; i < 9; ++i) {
        if (cell[i] != 0.0) return false;
    }
    return true;
}

[[nodiscard]] inline bool cellIsZero(const std::array<double, 9>& cell) noexcept
{
    return cellIsZero(cell.data());
}

/// Baker / Hermes 25 A cubic vacuum box. Oracle and CON convention
/// (omitted-cell fallback, Baker endpoints), not a periodic lattice.
/// Off-diagonal entries may be cos(90 deg) leftovers from expanding
/// CON lengths and angles.
[[nodiscard]] inline bool cellIsVacuumBox(const double cell[9]) noexcept
{
    constexpr double L = 25.0;
    constexpr double tol = 1.0e-12;
    if (cell[0] != L || cell[4] != L || cell[8] != L) return false;
    return std::abs(cell[1]) <= tol && std::abs(cell[2]) <= tol &&
           std::abs(cell[3]) <= tol && std::abs(cell[5]) <= tol &&
           std::abs(cell[6]) <= tol && std::abs(cell[7]) <= tol;
}

[[nodiscard]] inline bool cellIsVacuumBox(
    const std::array<double, 9>& cell) noexcept
{
    return cellIsVacuumBox(cell.data());
}

/// Nonzero ASE 3x3 that is not the 25 A vacuum convention.
[[nodiscard]] inline bool cellIsMicLattice(const double cell[9]) noexcept
{
    return !cellIsZero(cell) && !cellIsVacuumBox(cell);
}

[[nodiscard]] inline bool cellIsMicLattice(
    const std::array<double, 9>& cell) noexcept
{
    return cellIsMicLattice(cell.data());
}

/// Copy src onto dest only when src is a MIC lattice.
inline bool copyMicLattice(double dest[9], const double src[9]) noexcept
{
    if (!cellIsMicLattice(src)) return false;
    for (int i = 0; i < 9; ++i)
        dest[i] = src[i];
    return true;
}

[[nodiscard]] inline std::array<double, 9> micLattice(
    const double cell[9]) noexcept
{
    std::array<double, 9> out{};
    copyMicLattice(out.data(), cell);
    return out;
}

[[nodiscard]] inline std::array<double, 9> micLattice(
    const std::array<double, 9>& cell) noexcept
{
    return micLattice(cell.data());
}

/// Axes of an ASE row-major cell that are periodic: the rows that are not
/// zero. A periodic lattice has no zero row, so a zero row marks an open
/// axis: a slab periodic in x and y carries a zero third row.
[[nodiscard]] inline std::array<bool, 3> cellPeriodicAxes(
    const double cell[9]) noexcept
{
    std::array<bool, 3> periodic{};
    for (int row = 0; row < 3; ++row)
        periodic[row] = cell[3 * row] != 0.0 || cell[3 * row + 1] != 0.0 ||
                        cell[3 * row + 2] != 0.0;
    return periodic;
}

/// Radius inside which every pair displacement has one nearest image.
///
/// h_i is the length of lattice row i orthogonal to the span of the other
/// periodic rows: the cell volume divided by the area of the other two rows
/// for a bulk cell, the in-plane row spacing for a slab, or the row length
/// for a wire. A sphere of radius min_i h_i / 2 fits inside the
/// cell parallelepiped and so inside the Wigner-Seitz cell, whose boundary
/// is where the nearest image changes and a pair displacement turns
/// discontinuously. Zero for a cell that is not a MIC lattice.
[[nodiscard]] inline double uniqueImageRadius(const double cell[9]) noexcept
{
    if (!cellIsMicLattice(cell)) return 0.0;
    const std::array<bool, 3> periodic = cellPeriodicAxes(cell);
    double radius = std::numeric_limits<double>::infinity();
    for (int row = 0; row < 3; ++row) {
        if (!periodic[row]) continue;
        Eigen::Vector3d v(cell[3 * row], cell[3 * row + 1], cell[3 * row + 2]);
        Eigen::Vector3d basis[2];
        int n_basis = 0;
        for (int other = 0; other < 3; ++other) {
            if (other == row || !periodic[other]) continue;
            Eigen::Vector3d u(cell[3 * other], cell[3 * other + 1],
                              cell[3 * other + 2]);
            for (int k = 0; k < n_basis; ++k)
                u -= u.dot(basis[k]) * basis[k];
            const double norm = u.norm();
            if (norm > 0.0) basis[n_basis++] = u / norm;
        }
        for (int k = 0; k < n_basis; ++k)
            v -= v.dot(basis[k]) * basis[k];
        radius = std::min(radius, 0.5 * v.norm());
    }
    return std::isfinite(radius) ? radius : 0.0;
}

[[nodiscard]] inline double uniqueImageRadius(
    const std::array<double, 9>& cell) noexcept
{
    return uniqueImageRadius(cell.data());
}

/// Copy of cell with the rows of the open axes of periodic set to zero,
/// the form every distance consumer reads a periodicity mask from.
inline void zeroOpenAxes(double cell[9],
                         const std::array<bool, 3>& periodic) noexcept
{
    for (int row = 0; row < 3; ++row)
        if (!periodic[row])
            for (int k = 0; k < 3; ++k)
                cell[3 * row + k] = 0.0;
}

/// Pair displacement through the LODE minimage mi_* C ABI.
///
/// A zero cell keeps the Cartesian difference q - p and never calls
/// mi_*. A cell with three nonzero rows builds one mi_cell (ASE
/// row-major) and every displacement is the nearest Euclidean lattice
/// image. A cell with one or two zero rows is periodic along its nonzero
/// rows only (a slab or a wire): an mi_pbc_cell takes the nearest image
/// over the lattice of those rows and none along the open axes.
/// Distances and derivatives use that same displacement.
/// The 25 A vacuum box stays off this path at the load and overlay
/// sites (cellIsMicLattice), not inside PairBox.
class PairBox {
public:
    PairBox() = default;

    explicit PairBox(const double cell[9])
    {
        reset(cell);
    }

    explicit PairBox(const std::array<double, 9>& cell)
    {
        reset(cell.data());
    }

    /// Periodic along the axes of periodic only; the rows of the open axes
    /// are ignored.
    PairBox(const double cell[9], const std::array<bool, 3>& periodic)
    {
        double rows[9];
        std::copy(cell, cell + 9, rows);
        zeroOpenAxes(rows, periodic);
        reset(rows);
    }

    void reset(const double cell[9])
    {
        axes_ = cellPeriodicAxes(cell);
        periodic_ = axes_[0] || axes_[1] || axes_[2];
        partial_ = periodic_ && !(axes_[0] && axes_[1] && axes_[2]);
        if (!periodic_) return;
        if (!partial_) {
            if (mi_cell_from_ase(cell, nullptr, &box_) != 0)
                throwLastError("minimage: cell_from_ase failed");
            return;
        }
        const int mask[3] = {axes_[0] ? 1 : 0, axes_[1] ? 1 : 0,
                             axes_[2] ? 1 : 0};
        if (mi_pbc_cell_from_ase(cell, mask, nullptr, &partial_box_) != 0)
            throwLastError("minimage: pbc_cell_from_ase failed");
    }

    /// Some axis is periodic.
    [[nodiscard]] bool periodic() const noexcept
    {
        return periodic_;
    }

    /// The periodic axes, a, b, c.
    [[nodiscard]] const std::array<bool, 3>& periodicAxes() const noexcept
    {
        return axes_;
    }

    /// Displacement from p to q. Cartesian q - p when the cell is zero.
    void displacement(const double p[3], const double q[3], double dr[3]) const
    {
        if (!periodic_) {
            dr[0] = q[0] - p[0];
            dr[1] = q[1] - p[1];
            dr[2] = q[2] - p[2];
            return;
        }
        if (!partial_) {
            if (mi_displacement_euclidean(&box_, p, q, dr) != 0)
                throwLastError("minimage: displacement failed");
            return;
        }
        if (mi_displacement_euclidean_pbc(&partial_box_, p, q, dr) != 0)
            throwLastError("minimage: displacement failed");
    }

    [[nodiscard]] Eigen::Vector3d displacement(const Eigen::Vector3d& p,
                                               const Eigen::Vector3d& q) const
    {
        Eigen::Vector3d dr;
        displacement(p.data(), q.data(), dr.data());
        return dr;
    }

    [[nodiscard]] double dist2(const Eigen::Vector3d& p,
                               const Eigen::Vector3d& q) const
    {
        if (!periodic_) return (q - p).squaredNorm();
        return displacement(p, q).squaredNorm();
    }

private:
    [[noreturn]] static void throwLastError(const char* fallback)
    {
        const char* msg = mi_last_error();
        throw std::invalid_argument(msg ? std::string(msg)
                                        : std::string(fallback));
    }

    bool periodic_ = false;
    bool partial_ = false;
    std::array<bool, 3> axes_{};
    mi_cell box_{};
    mi_pbc_cell partial_box_{};
};

/// Per-atom displacement of a flat xyzxyz vector. A null box, or a box
/// that is not periodic, returns `to - from`.
[[nodiscard]] inline Eigen::VectorXd flatMinimumImageDisplacement(
    const PairBox* box, const Eigen::VectorXd& from, const Eigen::VectorXd& to)
{
    if (from.size() != to.size())
        throw std::invalid_argument("minimum-image displacement size mismatch");
    if (box == nullptr || !box->periodic()) return to - from;
    if (from.size() % 3 != 0)
        throw std::invalid_argument(
            "minimum-image displacement needs 3N coordinates");
    Eigen::VectorXd delta(from.size());
    const int n_atoms = static_cast<int>(from.size() / 3);
    for (int atom = 0; atom < n_atoms; ++atom) {
        const Eigen::Vector3d p = from.segment<3>(3 * atom);
        const Eigen::Vector3d q = to.segment<3>(3 * atom);
        delta.segment<3>(3 * atom) = box->displacement(p, q);
    }
    return delta;
}

}  // namespace geometry
}  // namespace gpr

#endif  // GPR_AUXILIARY_MINIMAGE_H_
