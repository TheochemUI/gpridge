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

/// Pair displacement through the LODE minimage mi_* C ABI.
///
/// A zero cell keeps the Cartesian difference q - p and never calls
/// mi_*. A nonzero 3x3 cell builds one mi_cell (ASE row-major) and
/// every displacement is mi_displacement. There is no second MIC.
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
