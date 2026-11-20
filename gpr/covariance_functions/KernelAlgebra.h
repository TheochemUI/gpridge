// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Expression algebra for joint energy-gradient kernels.
//
// Sums reuse KernelOperator::Sum. Products, scales, constant and linear
// kernels, active coordinates, per-species coordinate masks, warps, feature
// pullbacks, group sums, and periodizations implement covarianceBlock on the
// shared KernelOperator interface.

#ifndef GPR_KERNEL_ALGEBRA_H_
#define GPR_KERNEL_ALGEBRA_H_

#include <Eigen/Dense>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/InternalCoordinates.h"
#include "KernelOperator.h"

namespace gpr {

/// Length scales and signal variance of a stationary radial kernel.
/// A single length scale applies isotropically to any ambient dimension.
struct Ard {
    Eigen::VectorXd length_scales;
    double variance = 1.0;

    [[nodiscard]] static Ard isotropic(double length, double variance = 1.0);
    [[nodiscard]] static Ard anisotropic(Eigen::VectorXd length_scales,
                                         double variance = 1.0);
};

/// Finite permutation group on coordinate indices.
/// Element g sends coordinate i to permutations[g][i]: (g x)_i = x_{sigma(i)}.
class InvariantGroup {
public:
    explicit InvariantGroup(
        std::vector<std::vector<Eigen::Index>> permutations);

    [[nodiscard]] static InvariantGroup swap(Eigen::Index first,
                                             Eigen::Index second,
                                             Eigen::Index dimension);

    [[nodiscard]] Eigen::Index order() const noexcept
    {
        return static_cast<Eigen::Index>(permutations_.size());
    }
    [[nodiscard]] Eigen::Index dimension() const noexcept
    {
        return dimension_;
    }
    [[nodiscard]] const std::vector<Eigen::Index>& permutation(
        Eigen::Index element) const
    {
        return permutations_.at(static_cast<std::size_t>(element));
    }

private:
    std::vector<std::vector<Eigen::Index>> permutations_;
    Eigen::Index dimension_ = 0;
};

/// Owning kernel expression. Empty until constructed by a Kernel builder.
class KernelExpr {
public:
    KernelExpr() = default;

    [[nodiscard]] explicit operator bool() const noexcept
    {
        return static_cast<bool>(kernel_);
    }
    [[nodiscard]] const std::shared_ptr<const KernelOperator>& get() const
    {
        return kernel_;
    }
    /// Exact required ambient dimension, or -1 when dimension-polymorphic.
    [[nodiscard]] Eigen::Index inputDimension() const noexcept
    {
        return input_dim_;
    }
    /// Minimum required ambient dimension when inputDimension() < 0.
    [[nodiscard]] Eigen::Index minInputDimension() const noexcept
    {
        return min_input_dim_;
    }

private:
    friend struct Kernel;
    friend KernelExpr operator+(const KernelExpr&, const KernelExpr&);
    friend KernelExpr operator*(const KernelExpr&, const KernelExpr&);
    friend KernelExpr operator*(double, const KernelExpr&);
    friend KernelExpr operator*(const KernelExpr&, double);
    friend class Symmetry;

    KernelExpr(std::shared_ptr<const KernelOperator> kernel,
               Eigen::Index input_dim, Eigen::Index min_input_dim = 1)
        : kernel_(std::move(kernel)),
          input_dim_(input_dim),
          min_input_dim_(input_dim >= 0 ? input_dim : min_input_dim)
    {
    }

    std::shared_ptr<const KernelOperator> kernel_;
    Eigen::Index input_dim_ = -1;
    Eigen::Index min_input_dim_ = 1;
};

/// Group action factor summing a kernel over permutations or lattice shifts.
class Symmetry {
public:
    enum class Kind { Invariant, Period };

    [[nodiscard]] Kind kind() const noexcept
    {
        return kind_;
    }

private:
    friend struct Kernel;
    friend KernelExpr operator*(const KernelExpr&, const Symmetry&);
    friend KernelExpr operator*(const Symmetry&, const KernelExpr&);

    Kind kind_ = Kind::Invariant;
    InvariantGroup group_{{}};
    std::vector<Eigen::VectorXd> shifts_;
};

struct Kernel {
    [[nodiscard]] static KernelExpr squaredExponential(Ard ard);
    [[nodiscard]] static KernelExpr matern52(Ard ard);
    [[nodiscard]] static KernelExpr constant(double variance,
                                             Eigen::Index dimension = -1);
    [[nodiscard]] static KernelExpr linear(Eigen::VectorXd variances,
                                           Eigen::VectorXd offset = {});
    [[nodiscard]] static KernelExpr linear(double variance,
                                           Eigen::Index dimension = -1);
    [[nodiscard]] static KernelExpr activeDims(
        std::vector<Eigen::Index> dims, KernelExpr kernel,
        Eigen::Index ambient_dimension = -1);
    /// Restrict kernel to the moving Cartesian coordinates of atomic_number.
    [[nodiscard]] static KernelExpr speciesActiveDims(
        const AtomsConfiguration& configuration, int atomic_number,
        KernelExpr kernel);
    /// Sum per-species kernels over each listed atomic number.
    [[nodiscard]] static KernelExpr perSpecies(
        const AtomsConfiguration& configuration,
        const std::map<int, KernelExpr>& species_kernels);
    /// Componentwise coordinate warp w(x_d) -> (y_d, dy_d/dx_d).
    [[nodiscard]] static KernelExpr warp(
        std::function<void(double, double&, double&)> warp, KernelExpr kernel);
    /// Pull back feature_kernel along phi(x) with row-feature Jacobian dphi/dx.
    [[nodiscard]] static KernelExpr changeOfVariables(
        std::function<void(const Eigen::VectorXd&, Eigen::VectorXd&,
                           Eigen::MatrixXd&)>
            feature,
        Eigen::Index input_dimension, KernelExpr feature_kernel);
    [[nodiscard]] static KernelExpr inverseDistance(
        const AtomsConfiguration& configuration, KernelExpr feature_kernel);
    [[nodiscard]] static KernelExpr internalCoordinates(
        std::shared_ptr<const geometry::CoordinateChart> chart,
        KernelExpr feature_kernel);
    [[nodiscard]] static KernelExpr invariant(InvariantGroup group,
                                              KernelExpr kernel);
    [[nodiscard]] static KernelExpr periodize(
        std::vector<Eigen::VectorXd> shifts, KernelExpr kernel);
    [[nodiscard]] static Symmetry invariant(InvariantGroup group);
    [[nodiscard]] static Symmetry periodize(
        std::vector<Eigen::VectorXd> shifts);
};

[[nodiscard]] KernelExpr operator+(const KernelExpr& left,
                                   const KernelExpr& right);
[[nodiscard]] KernelExpr operator*(const KernelExpr& left,
                                   const KernelExpr& right);
/// Operator-level scale for callers that hold a KernelOperator.
[[nodiscard]] std::shared_ptr<const KernelOperator> scaledKernelOperator(
    double scale, std::shared_ptr<const KernelOperator> kernel);
[[nodiscard]] KernelExpr operator*(double scale, const KernelExpr& kernel);
[[nodiscard]] KernelExpr operator*(const KernelExpr& kernel, double scale);
[[nodiscard]] KernelExpr operator*(const KernelExpr& kernel,
                                   const Symmetry& symmetry);
[[nodiscard]] KernelExpr operator*(const Symmetry& symmetry,
                                   const KernelExpr& kernel);

/// Autoregressive two-level co-kriging covariance: f_high = rho * f_low +
/// delta.
class KennedyOHagan {
public:
    enum class Fidelity { Low, High };

    KennedyOHagan(double rho, KernelExpr low, KernelExpr delta);

    [[nodiscard]] double rho() const noexcept
    {
        return rho_;
    }
    [[nodiscard]] const KernelExpr& lowKernel() const noexcept
    {
        return low_;
    }
    [[nodiscard]] const KernelExpr& discrepancyKernel() const noexcept
    {
        return delta_;
    }
    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        Fidelity left_fidelity, Fidelity right_fidelity,
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right,
        Eigen::Index left_channel, Eigen::Index right_channel) const;
    [[nodiscard]] Eigen::MatrixXd jointCrossCovariance(
        Fidelity left_fidelity, Fidelity right_fidelity,
        const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) const;

private:
    double rho_ = 1.0;
    KernelExpr low_;
    KernelExpr delta_;
};

}  // namespace gpr

#endif  // GPR_KERNEL_ALGEBRA_H_
