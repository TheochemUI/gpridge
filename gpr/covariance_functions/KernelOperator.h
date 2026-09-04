// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_KERNELOPERATOR_H_
#define GPR_KERNELOPERATOR_H_

#include <Eigen/Dense>
#include <memory>
#include <vector>

#include "../auxiliary/InternalCoordinates.h"
#include "ConstrainedChartCovariance.h"
#include "GeodesicHeatEnergyForceKernel.h"
#include "ManifoldEnergyForceKernel.h"

namespace gpr {

/// Joint energy-gradient covariance on the Observation layout [E; G].
///
/// Channel -1 is energy. Channel d in [0, D) is Cartesian gradient
/// component d. The assembled tensor stacks those channels as
/// [E; G_col0; ...; G_colD-1].
class KernelOperator {
public:
    virtual ~KernelOperator() = default;

    /// Covariance between one channel at each set of geometry rows.
    [[nodiscard]] virtual Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const = 0;

    /// Cross covariance in Observation order on each operand.
    [[nodiscard]] virtual Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const;

    /// Joint covariance in Observation order [E; G_col0; ...; G_colD-1].
    [[nodiscard]] virtual Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const;
};

/// K = sum_i K_i on the same [E; G] layout.
///
/// Nonnegative weights live on the summands, not on this operator and not
/// on Sexpat. An empty sum is rejected.
class Sum : public KernelOperator {
public:
    explicit Sum(std::vector<std::shared_ptr<const KernelOperator>> summands);

    [[nodiscard]] const std::vector<std::shared_ptr<const KernelOperator>>&
    summands() const noexcept
    {
        return summands_;
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override;

private:
    std::vector<std::shared_ptr<const KernelOperator>> summands_;
};

/// Scalar squared-exponential kernel on chart coordinates pulled through Dz.
///
/// The SE instance is ManifoldEnergyForceKernel: E(x) = f(z(x)) induces
/// G(x) = Dz(x)^T grad_z f, so the joint [E; G] tensor stays one PSD
/// object.
class Pullback : public KernelOperator {
public:
    Pullback(std::shared_ptr<const geometry::InternalCoordinateChart> chart,
             double magnitude_variance, double length_scale);
    explicit Pullback(
        std::shared_ptr<const ManifoldEnergyForceKernel> squared_exponential);

    [[nodiscard]] const ManifoldEnergyForceKernel& squaredExponential() const
    {
        return *squared_exponential_;
    }
    [[nodiscard]] const geometry::InternalCoordinateChart& chart() const
    {
        return squared_exponential_->chart();
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override;

private:
    std::shared_ptr<const ManifoldEnergyForceKernel> squared_exponential_;
};

/// Project: K = N K_q N^T on a fixed tangent chart.
///
/// Reuses ConstrainedChartCovariance. Any off-manifold v satisfies
/// v^T K v = 0 by construction.
class Project {
public:
    explicit Project(
        std::shared_ptr<const geometry::InternalCoordinateChart> chart);
    explicit Project(ConstrainedChartCovariance constrained);

    [[nodiscard]] const ConstrainedChartCovariance& constrained() const
    {
        return constrained_;
    }
    [[nodiscard]] const Eigen::MatrixXd& tangentBasis() const noexcept
    {
        return constrained_.tangentBasis();
    }

    /// Single-geometry sandwich. K_q is r x r; the result is D x D.
    [[nodiscard]] Eigen::MatrixXd apply(const Eigen::MatrixXd& K_q) const;

    /// n-point sandwich. K_q is (n r) x (n r); the result is (n D) x (n D).
    [[nodiscard]] Eigen::MatrixXd applyField(const Eigen::MatrixXd& K_q,
                                             Eigen::Index n_points) const;

    /// Ambient prior quadratic form v^T K v. Zero for off-manifold v.
    [[nodiscard]] double ambientVariance(const Eigen::MatrixXd& K_q,
                                         const Eigen::VectorXd& v) const;

private:
    ConstrainedChartCovariance constrained_;
};

/// Kronecker: K = k \otimes M for a fixed Gram M.
///
/// M may be any finite square Gram, including the chart projector N N^T.
/// The identity Gram M = I yields K = k \otimes I.
class Kronecker {
public:
    explicit Kronecker(Eigen::MatrixXd gram);

    [[nodiscard]] const Eigen::MatrixXd& gram() const noexcept
    {
        return gram_;
    }

    /// K = scalar_kernel \otimes M. scalar_kernel is n x n.
    [[nodiscard]] Eigen::MatrixXd apply(
        const Eigen::MatrixXd& scalar_kernel) const;

    [[nodiscard]] static Kronecker identity(Eigen::Index dimension);

private:
    Eigen::MatrixXd gram_;
};

class SexpatCF;

/// Inverse-distance pair-type SE primitive as a KernelOperator summand.
///
/// This wraps SexpatCF's atomistic kernel only. Geodesic add and
/// manifold dispatch are assembled outside Sexpat as Sum and Pullback.
class Sexpat : public KernelOperator {
public:
    explicit Sexpat(const SexpatCF& primitive);

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

private:
    const SexpatCF* primitive_;
};

/// Finite spectral heat kernel as a KernelOperator summand.
///
/// Production geodesic add is Sum(Sexpat, GeodesicHeat). This class
/// returns only the geodesic component.
class GeodesicHeat : public KernelOperator {
public:
    explicit GeodesicHeat(
        std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel);

    [[nodiscard]] const GeodesicHeatEnergyForceKernel& kernel() const
    {
        return *kernel_;
    }

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override;

private:
    std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel_;
};

}  // namespace gpr

#endif  // GPR_KERNELOPERATOR_H_
