// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_MINIMAGE_H_
#define GPR_AUXILIARY_MINIMAGE_H_

#include <minimage.h>

#include <array>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>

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

/// Isolated-molecule oracle convention: a 25 A cubic vacuum box
/// (Baker CON / Hermes ZBL eOn gh-188). Not a periodic lattice.
inline constexpr double kOracleVacuumLength = 25.0;
inline constexpr double kVacuumBoxLength = kOracleVacuumLength;

[[nodiscard]] inline bool nearVacuumEntry(double value,
                                          double target) noexcept
{
    const double delta = value - target;
    return delta <= 1.0e-12 && delta >= -1.0e-12;
}

[[nodiscard]] inline bool conCellIsOracleVacuum(const double lengths[3],
                                                const double angles[3]) noexcept
{
    return lengths[0] == kOracleVacuumLength &&
           lengths[1] == kOracleVacuumLength &&
           lengths[2] == kOracleVacuumLength && angles[0] == 90.0 &&
           angles[1] == 90.0 && angles[2] == 90.0;
}

[[nodiscard]] inline bool cellIsVacuumBoxLengthsAndAngles(
    const double lengths[3], const double angles[3]) noexcept
{
    return conCellIsOracleVacuum(lengths, angles);
}

/// 25 A cube, including the trig-expanded CON 90-degree matrix.
[[nodiscard]] inline bool cellIsVacuumBox(const double cell[9]) noexcept
{
    return nearVacuumEntry(cell[0], kVacuumBoxLength) &&
           nearVacuumEntry(cell[1], 0.0) && nearVacuumEntry(cell[2], 0.0) &&
           nearVacuumEntry(cell[3], 0.0) &&
           nearVacuumEntry(cell[4], kVacuumBoxLength) &&
           nearVacuumEntry(cell[5], 0.0) && nearVacuumEntry(cell[6], 0.0) &&
           nearVacuumEntry(cell[7], 0.0) &&
           nearVacuumEntry(cell[8], kVacuumBoxLength);
}

[[nodiscard]] inline bool cellIsVacuumBox(
    const std::array<double, 9>& cell) noexcept
{
    return cellIsVacuumBox(cell.data());
}

[[nodiscard]] inline bool cellIsOracleVacuum(const double cell[9]) noexcept
{
    return cellIsVacuumBox(cell);
}

[[nodiscard]] inline bool cellIsOracleVacuum(
    const std::array<double, 9>& cell) noexcept
{
    return cellIsVacuumBox(cell);
}

/// CON lengths declare a MIC lattice only when they are positive and
/// are not the 25 A vacuum convention. Omitted-cell and Baker vacuum
/// both stay off the MIC path.
[[nodiscard]] inline bool conDeclaresMicLattice(const double lengths[3],
                                                const double angles[3]) noexcept
{
    return lengths[0] > 0.0 && lengths[1] > 0.0 && lengths[2] > 0.0 &&
           !conCellIsOracleVacuum(lengths, angles);
}

[[nodiscard]] inline bool cellIsMicLattice(const double cell[9]) noexcept
{
    return !cellIsZero(cell) && !cellIsVacuumBox(cell);
}

[[nodiscard]] inline bool cellIsMicLattice(
    const std::array<double, 9>& cell) noexcept
{
    return cellIsMicLattice(cell.data());
}

/// Copy src onto dest only when src is a MIC lattice. Vacuum and zero
/// src leave dest as the isolated-molecule zero cell.
inline bool copyMicLattice(double dest[9], const double src[9]) noexcept
{
    if (!cellIsMicLattice(src)) {
        for (int i = 0; i < 9; ++i) dest[i] = 0.0;
        return false;
    }
    for (int i = 0; i < 9; ++i) dest[i] = src[i];
    return true;
}

inline void assignMicCell(double dest[9], const double src[9]) noexcept
{
    copyMicLattice(dest, src);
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

/// Pair displacement through the LODE minimage mi_* C ABI.
///
/// A zero cell keeps the Cartesian difference q - p and never calls
/// mi_*. A nonzero 3x3 cell builds one mi_cell (ASE row-major) and
/// every displacement is mi_displacement. There is no second MIC.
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

    void reset(const double cell[9])
    {
        periodic_ = !cellIsZero(cell);
        if (!periodic_) return;
        if (mi_cell_from_ase(cell, nullptr, &box_) != 0) {
            const char* msg = mi_last_error();
            throw std::invalid_argument(
                msg ? std::string(msg) : std::string("minimage: cell_from_ase failed"));
        }
    }

    [[nodiscard]] bool periodic() const noexcept
    {
        return periodic_;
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
        if (mi_displacement(&box_, p, q, dr) != 0) {
            const char* msg = mi_last_error();
            throw std::invalid_argument(
                msg ? std::string(msg)
                    : std::string("minimage: displacement failed"));
        }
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
        double out = 0.0;
        if (mi_dist2(&box_, p.data(), q.data(), &out) != 0) {
            const char* msg = mi_last_error();
            throw std::invalid_argument(
                msg ? std::string(msg) : std::string("minimage: dist2 failed"));
        }
        return out;
    }

private:
    bool periodic_ = false;
    mi_cell box_{};
};

}  // namespace geometry
}  // namespace gpr

#endif  // GPR_AUXILIARY_MINIMAGE_H_
