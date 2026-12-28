// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace gpr::geometry {
class InternalCoordinateChart;
}

namespace gpr::optim {

/// @brief Coordinates in which a quadratic model about one geometry is formed.
///
/// A model quadratic in Cartesian displacements moves the atoms of a turning
/// fragment along straight lines and stretches their bonds at second order. A
/// model quadratic in the local coordinates z of an internal-coordinate chart
/// turns the fragment. Either model is held as the mass-weighted Cartesian
/// Hessian at the anchor, the matrix a gradient stencil measures there, so
/// measured actions and index tests read one object whatever the frame. The
/// frame splits off the part that the curvature of its coordinates makes,
///
///     H = J^T H_z J + sum_a (dE/dz_a) d^2 z_a / dx dx,
///
/// predicts energy and gradient at the geometry a step reaches from H_z, and
/// carries H_z to that geometry.
///
/// Vectors are mass weighted unless their name says Cartesian: displacements
/// times the root of the mass, gradients and Hessian rows and columns divided
/// by it.
class QuadraticFrame {
public:
    /// @brief Model values at a geometry away from the anchor.
    struct Prediction {
        /// False where the frame has no coordinates for that geometry.
        bool valid = false;
        Eigen::VectorXd positions;
        double energy_change = 0.0;
        /// The anchor gradient expressed at the geometry. The measured
        /// gradient less this one is the change the curvature made.
        Eigen::VectorXd carried_gradient;
        /// The model gradient at the geometry.
        Eigen::VectorXd gradient;
        /// Frame coordinates of the geometry: the displacement in the
        /// Cartesian frame, the chart coordinates in an internal one.
        Eigen::VectorXd coordinates;
        /// Derivative of the chart coordinates at the geometry; empty in the
        /// Cartesian frame.
        Eigen::MatrixXd jacobian;
    };

    /// Changes a Hessian so that it reproduces a measured gradient change
    /// over a step.
    using SecantUpdate = std::function<void(
        Eigen::MatrixXd& hessian, const Eigen::VectorXd& step,
        const Eigen::VectorXd& gradient_change)>;

    /// @brief Frame of Cartesian displacements from `anchor`.
    QuadraticFrame(Eigen::VectorXd anchor, Eigen::VectorXd root_masses);
    /// @brief Frame of the local coordinates of `chart` about its anchor.
    QuadraticFrame(
        std::shared_ptr<const geometry::InternalCoordinateChart> chart,
        Eigen::VectorXd root_masses);

    /// @brief True for a frame of internal coordinates.
    [[nodiscard]] bool internal() const noexcept
    {
        return chart_ != nullptr;
    }

    /// @brief J^T H_z J at the anchor: `hessian` without the curvature of the
    /// frame's coordinates under `gradient`. The Cartesian frame returns
    /// `hessian`. Empty where a coordinate has no curvature.
    [[nodiscard]] Eigen::MatrixXd coordinateHessian(
        const Eigen::MatrixXd& hessian, const Eigen::VectorXd& gradient) const;

    /// @brief Cartesian positions that a tangent step at the anchor reaches.
    /// The internal frame retracts the step onto its primitives; the result
    /// is empty when that retraction fails.
    [[nodiscard]] Eigen::VectorXd reach(const Eigen::VectorXd& step) const;

    /// @brief Energy change and gradient of the model at Cartesian
    /// `positions`.
    [[nodiscard]] Prediction predict(const Eigen::MatrixXd& coordinate_hessian,
                                     const Eigen::VectorXd& gradient,
                                     const Eigen::VectorXd& positions) const;

    /// @brief Mass-weighted Cartesian Hessian at the predicted geometry.
    /// H_z is constant over the step, `update` corrects it by the gradient
    /// change measured there, and the curvature of the coordinates enters
    /// again under `measured_gradient`. Empty where a coordinate has no
    /// curvature at that geometry.
    [[nodiscard]] Eigen::MatrixXd carryHessian(
        const Eigen::MatrixXd& coordinate_hessian, const Prediction& arrival,
        const Eigen::VectorXd& measured_gradient,
        const SecantUpdate& update) const;

    /// @brief Unit tangent at the predicted geometry with the coordinate
    /// change of the anchor tangent `direction`.
    [[nodiscard]] Eigen::VectorXd carryDirection(
        const Eigen::VectorXd& direction, const Prediction& arrival) const;

private:
    /// Mass-weighted sum_a w_a d^2 z_a / dx dx at Cartesian `positions`, with
    /// w the least-squares coordinate gradient; empty where it is undefined.
    [[nodiscard]] Eigen::MatrixXd coordinateCurvature(
        const Eigen::VectorXd& positions, const Eigen::MatrixXd& lift,
        const Eigen::VectorXd& gradient) const;

    Eigen::VectorXd anchor_;
    Eigen::VectorXd root_;
    std::shared_ptr<const geometry::InternalCoordinateChart> chart_;
    /// Chart Jacobian at the anchor and its pseudoinverse, both on
    /// mass-weighted coordinates. The pseudoinverse returns displacements
    /// without rigid motion.
    Eigen::MatrixXd jacobian_;
    Eigen::MatrixXd lift_;
};

/// @brief Index of the frame that carries a model to the geometry of
/// `arrivals`, the predictions of `frames` in their order.
///
/// A wrong curvature along the step misses `measured_gradient` in every frame
/// alike, at first order in the step, and the predictions of the frames differ
/// at second order. The gradient therefore tells the frames apart only where
/// it lies nearer to one prediction than half the distance between the two.
/// The Cartesian frame carries the model where the gradient proves it so. The
/// internal frame carries it everywhere else: a Cartesian one leaves the
/// directions of a turning fragment behind at first order in the angle, and
/// they take up a part of an X-H stretch, which is thousands of times as stiff
/// as the modes that steer a walk down a torsion. A frame without coordinates
/// for that geometry carries nothing.
[[nodiscard]] std::size_t carryingFrame(
    const std::vector<QuadraticFrame>& frames,
    const std::vector<QuadraticFrame::Prediction>& arrivals,
    const Eigen::VectorXd& measured_gradient);

/// @brief Internal-coordinate chart of a molecule that spans all `dimension`
/// vibrational directions at `positions`.
///
/// The bonds are the covalent ones and the shortest links between separate
/// fragments. Where their bonds, angles and dihedrals leave a direction out,
/// the relative neighborhood graph and then the Gabriel graph are tried. Null
/// when none spans the space: frozen atoms, which fix the frame that internal
/// coordinates leave out, or a star of coplanar bonds.
[[nodiscard]] std::shared_ptr<const geometry::InternalCoordinateChart>
spanningInternalChart(const Eigen::VectorXd& positions,
                      const std::vector<int>& atomic_numbers,
                      const std::array<double, 9>& cell,
                      Eigen::Index dimension);

}  // namespace gpr::optim
