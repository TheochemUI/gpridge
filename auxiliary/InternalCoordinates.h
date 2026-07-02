// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_INTERNALCOORDINATES_H_
#define GPR_AUXILIARY_INTERNALCOORDINATES_H_

#include <Eigen/Dense>
#include <array>
#include <utility>
#include <vector>

namespace gpr {
namespace geometry {

enum class PrimitiveKind {
    Bond,
    Angle,
    Dihedral,
};

struct PrimitiveInternal {
    PrimitiveKind kind = PrimitiveKind::Bond;
    std::array<int, 4> atoms = {-1, -1, -1, -1};

    [[nodiscard]] static PrimitiveInternal bond(int a, int b);
    [[nodiscard]] static PrimitiveInternal angle(int a, int b, int c);
    [[nodiscard]] static PrimitiveInternal dihedral(int a, int b, int c,
                                                   int d);
    [[nodiscard]] int arity() const;
};

[[nodiscard]] std::vector<PrimitiveInternal> primitiveTopologyFromBondGraph(
    int n_atoms, const std::vector<std::pair<int, int>>& bonds);
[[nodiscard]] std::vector<std::pair<int, int>> gabrielBondGraph(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms = {});
[[nodiscard]] std::vector<PrimitiveInternal> primitiveTopologyFromGeometry(
    int n_atoms, const Eigen::VectorXd& positions,
    const std::vector<char>& moving_atoms = {});

[[nodiscard]] int countBonds(const std::vector<PrimitiveInternal>& primitives);
[[nodiscard]] int countAngles(const std::vector<PrimitiveInternal>& primitives);
[[nodiscard]] int
countDihedrals(const std::vector<PrimitiveInternal>& primitives);

class InternalCoordinateSet {
public:
    InternalCoordinateSet(int n_atoms, std::vector<char> moving_atoms,
                          std::vector<PrimitiveInternal> primitives);

    [[nodiscard]] int numAtoms() const noexcept { return n_atoms_; }
    [[nodiscard]] const std::vector<PrimitiveInternal>& primitives() const
    {
        return primitives_;
    }
    [[nodiscard]] const std::vector<Eigen::Index>& activeColumns() const
    {
        return active_columns_;
    }

    [[nodiscard]] Eigen::VectorXd values(const Eigen::VectorXd& positions) const;
    [[nodiscard]] Eigen::MatrixXd
    jacobian(const Eigen::VectorXd& positions) const;
    [[nodiscard]] Eigen::MatrixXd
    activeJacobian(const Eigen::VectorXd& positions) const;
    [[nodiscard]] Eigen::VectorXd
    activeStep(const Eigen::VectorXd& full_step) const;
    [[nodiscard]] Eigen::VectorXd
    retractLinearized(const Eigen::VectorXd& positions,
                      const Eigen::VectorXd& cartesian_step) const;

private:
    int n_atoms_ = 0;
    std::vector<char> moving_atoms_;
    std::vector<PrimitiveInternal> primitives_;
    std::vector<Eigen::Index> active_columns_;

    [[nodiscard]] Eigen::VectorXd
    residualToTarget(const Eigen::VectorXd& target,
                     const Eigen::VectorXd& current) const;
    void validatePositions(const Eigen::VectorXd& positions) const;
};

[[nodiscard]] Eigen::MatrixXd
constraintFreeBasis(const Eigen::MatrixXd& constraint_jacobian);

}  // namespace geometry
}  // namespace gpr

#endif  // GPR_AUXILIARY_INTERNALCOORDINATES_H_
