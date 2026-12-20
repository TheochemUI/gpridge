// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_KERNELOPERATOR_H_
#define GPR_KERNELOPERATOR_H_

#include <Eigen/Dense>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "../../data_types/Coord.h"
#include "../auxiliary/InternalCoordinates.h"
#include "../auxiliary/PairCutoff.h"
#include "ConstrainedChartCovariance.h"
#include "GeodesicHeatEnergyForceKernel.h"
#include "ManifoldEnergyForceKernel.h"
#include "gpr/linalg/MpiContext.h"

namespace gpr {

/// Joint energy-gradient covariance on the Observation layout [E; G].
///
/// Channel -1 is energy. Channel d in [0, D) is Cartesian gradient
/// component d. The assembled tensor stacks those channels as
/// [E; G_col0; ...; G_colD-1].
class KernelOperator {
public:
    virtual ~KernelOperator() = default;

    using MeanFunction = std::function<Eigen::VectorXd(const Eigen::MatrixXd&)>;
    using CrossCovarianceFunction =
        std::function<Eigen::MatrixXd(const Eigen::MatrixXd&)>;
    using JointCovarianceTileFunction =
        std::function<Eigen::MatrixXd(Eigen::Index, Eigen::Index)>;
    using MeanHessianFunction = std::function<bool(
        const Eigen::VectorXd&, const Eigen::VectorXd&, Eigen::VectorXd&)>;
    using HessianAction =
        std::function<bool(const Eigen::VectorXd&, Eigen::VectorXd&)>;
    using MeanHessianPreparation =
        std::function<HessianAction(const Eigen::VectorXd&)>;
    /// Outcome of a dense mean Hessian. Refused is final: an exact term,
    /// or a chart that cannot supply curvature, declined the query.
    /// Unavailable means no term refused but a generic term has no
    /// analytic contraction, so the caller's action path owns the answer.
    enum class MeanHessianStatus { Computed, Refused, Unavailable };
    using MeanHessianMatrixFunction = std::function<MeanHessianStatus(
        const Eigen::VectorXd&, Eigen::MatrixXd&)>;

    /// Own the fitted mean coefficients and construct a scoped linear
    /// Hessian operator at each requested geometry. No query is retained by
    /// the fitted model. An empty preparation requests the directional path.
    [[nodiscard]] virtual MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd&, const Eigen::VectorXd&) const
    {
        return {};
    }

    /// Immutable observation functionals for a fixed right operand. Query
    /// geometries are evaluated afresh; an empty function requests fallback.
    [[nodiscard]] virtual CrossCovarianceFunction prepareCrossCovariance(
        const Eigen::MatrixXd&) const
    {
        return {};
    }

    /// Own geometry and parameters for repeated single-geometry [E; G] tiles.
    /// The arguments index the supplied rows. An empty function requests
    /// evaluation through jointEnergyGradientCrossCovariance.
    [[nodiscard]] virtual JointCovarianceTileFunction
    prepareJointCovarianceTiles(const Eigen::MatrixXd&) const
    {
        return {};
    }

    /// Owning fitted derivative coefficients; query geometry is evaluated
    /// afresh. An empty function requests the generic scalar-kernel action.
    [[nodiscard]] virtual MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd&, const Eigen::VectorXd&) const
    {
        return {};
    }

    /// Immutable fitted coefficients with fresh evaluation at every query.
    /// An empty function requests the owning generic covariance product.
    [[nodiscard]] virtual MeanFunction prepareMean(const Eigen::MatrixXd&,
                                                   const Eigen::VectorXd&) const
    {
        return {};
    }

    /// Whether the mean Hessian is an exact product, is refused because a
    /// chart cannot supply its curvature, or has to be found by calling
    /// meanHessianVector. Wrappers report their components.
    enum class MeanCurvature { Unknown, Exact, Refused };
    [[nodiscard]] virtual MeanCurvature meanCurvature() const noexcept
    {
        return MeanCurvature::Unknown;
    }

    /// Hessian action of the scalar kernel expansion with joint [E; G]
    /// training coefficients. False denotes an unsupported derivative.
    [[nodiscard]] virtual bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const;

    /// Covariance between one channel at each set of geometry rows.
    [[nodiscard]] virtual Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const = 0;

    /// Energy self covariance at each geometry, without an all-pairs matrix.
    [[nodiscard]] virtual Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const;

    /// sqrt(-2 log rho) for normalized positive energy covariance rho.
    /// Nonpositive covariance or invalid variance gives infinite distance.
    /// This support score does not require a triangle inequality.
    [[nodiscard]] Eigen::MatrixXd energyCorrelationDistances(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const;

    /// Cross covariance in Observation order on each operand.
    [[nodiscard]] virtual Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const;

    /// Contract the joint cross covariance with coefficients in [E; G] order.
    /// Operators can apply their feature contractions without a dense tensor.
    [[nodiscard]] virtual Eigen::VectorXd applyJointCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions,
        const Eigen::VectorXd& weights) const;

    /// Joint covariance in Observation order [E; G_col0; ...; G_colD-1].
    [[nodiscard]] virtual Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const;

    /// Marginal prior variances in the same channel order as the joint matrix.
    [[nodiscard]] virtual Eigen::VectorXd jointEnergyGradientDiagonal(
        const Eigen::MatrixXd& positions) const;
};

/// Owning fitted mean, using the kernel's representation or its exact product.
[[nodiscard]] KernelOperator::MeanFunction makeKernelMean(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights);

[[nodiscard]] KernelOperator::CrossCovarianceFunction makeKernelCrossCovariance(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training);

/// The kernel's own Hessian preparation, or an empty function when it has
/// none. Unlike makeKernelMeanHessian*, no meanHessianVector stand-in is made,
/// so an empty result means the kernel has no analytic Hessian to prepare.
[[nodiscard]] KernelOperator::MeanHessianFunction
makeAnalyticKernelMeanHessianVector(
    const std::shared_ptr<const KernelOperator>& kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights);

[[nodiscard]] KernelOperator::MeanHessianPreparation
makeAnalyticKernelMeanHessian(
    const std::shared_ptr<const KernelOperator>& kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights);

[[nodiscard]] KernelOperator::MeanHessianFunction makeKernelMeanHessianVector(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights);

/// @brief Hessian action that reports whether an exact child refused.
using RefusalAwareHessianAction = std::function<bool(
    const Eigen::VectorXd&, Eigen::VectorXd&, bool& exact_refusal)>;
/// @brief Query preparation that reports whether an exact child refused.
using RefusalAwareHessianPreparation = std::function<RefusalAwareHessianAction(
    const Eigen::VectorXd&, bool& exact_refusal)>;

/// @brief Prepare a fitted kernel Hessian action that propagates exact-child
/// refusals through composite operators.
[[nodiscard]] RefusalAwareHessianPreparation makeRefusalAwareKernelMeanHessian(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights,
    bool* all_exact = nullptr, bool* has_exact_or_refusal = nullptr);

[[nodiscard]] KernelOperator::MeanHessianPreparation makeKernelMeanHessian(
    std::shared_ptr<const KernelOperator> kernel,
    const Eigen::MatrixXd& training, const Eigen::VectorXd& weights);

/// @brief Dense mean Hessian of a kernel from the columns of its
/// refusal-aware action. A failed column is Refused when an exact child
/// refused it and Unavailable when only a generic child missed; the matrix
/// is left empty in both cases.
[[nodiscard]] KernelOperator::MeanHessianMatrixFunction
makeKernelMeanHessianMatrix(std::shared_ptr<const KernelOperator> kernel,
                            const Eigen::MatrixXd& training,
                            const Eigen::VectorXd& weights);

/// K = sum_i K_i on the same [E; G] layout.
///
/// Nonnegative weights live on the summands, not on this operator and not
/// on Sexpat. An empty sum is rejected.
class Sum : public KernelOperator {
public:
    explicit Sum(std::vector<std::shared_ptr<const KernelOperator>> summands);

    [[nodiscard]] JointCovarianceTileFunction prepareJointCovarianceTiles(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] CrossCovarianceFunction prepareCrossCovariance(
        const Eigen::MatrixXd& training) const override;

    [[nodiscard]] MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanFunction prepareMean(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override;

    [[nodiscard]] const std::vector<std::shared_ptr<const KernelOperator>>&
    summands() const noexcept
    {
        return summands_;
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override;

    [[nodiscard]] Eigen::VectorXd applyJointCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions,
        const Eigen::VectorXd& weights) const override;

private:
    std::vector<std::shared_ptr<const KernelOperator>> summands_;
};

/// @brief Scaled kernel operator K = scale * K_child with nonnegative finite
/// scale.
class Scaled : public KernelOperator {
public:
    Scaled(std::shared_ptr<const KernelOperator> child, double scale);

    [[nodiscard]] double scale() const noexcept
    {
        return scale_;
    }

    [[nodiscard]] const std::shared_ptr<const KernelOperator>& child()
        const noexcept
    {
        return child_;
    }

    [[nodiscard]] JointCovarianceTileFunction prepareJointCovarianceTiles(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] CrossCovarianceFunction prepareCrossCovariance(
        const Eigen::MatrixXd& training) const override;

    [[nodiscard]] MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanFunction prepareMean(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override;

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] Eigen::VectorXd applyJointCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions,
        const Eigen::VectorXd& weights) const override;

private:
    std::shared_ptr<const KernelOperator> child_;
    double scale_;
};

/// Scalar squared-exponential kernel on chart coordinates pulled through Dz.
///
/// The SE instance is ManifoldEnergyForceKernel: E(x) = f(z(x)) induces
/// G(x) = Dz(x)^T grad_z f, so the joint [E; G] tensor stays one PSD
/// object.
class Pullback : public KernelOperator {
public:
    Pullback(std::shared_ptr<const geometry::CoordinateChart> chart,
             double magnitude_variance, double length_scale);
    explicit Pullback(
        std::shared_ptr<const ManifoldEnergyForceKernel> squared_exponential);

    [[nodiscard]] JointCovarianceTileFunction prepareJointCovarianceTiles(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override
    {
        if (!chart().providesDirectionalJacobian())
            return MeanCurvature::Refused;
        if (squared_exponential_->derivative() !=
            ManifoldEnergyForceKernel::Derivative::Value)
            return MeanCurvature::Unknown;
        return MeanCurvature::Exact;
    }

    [[nodiscard]] const ManifoldEnergyForceKernel& squaredExponential() const
    {
        return *squared_exponential_;
    }
    [[nodiscard]] const geometry::CoordinateChart& chart() const
    {
        return squared_exponential_->chart();
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;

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
/// Reuses ConstrainedChartCovariance. Any v orthogonal to range(N) satisfies
/// v^T K v = 0. The basis determines model support, not physical constraints.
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

    /// Ambient prior quadratic form v^T K v. Zero for v orthogonal to N.
    [[nodiscard]] double ambientVariance(const Eigen::MatrixXd& K_q,
                                         const Eigen::VectorXd& v) const;

private:
    ConstrainedChartCovariance constrained_;
};

/// Kronecker: \f$ K = k \otimes M \f$ for a fixed Gram \f$ M \f$.
///
/// \f$M\f$ may be any finite square Gram, including the chart projector
/// \f$N N^T\f$. The identity Gram \f$M = I\f$ yields \f$K = k \otimes I\f$.
class Kronecker {
public:
    explicit Kronecker(Eigen::MatrixXd gram);

    [[nodiscard]] const Eigen::MatrixXd& gram() const noexcept
    {
        return gram_;
    }

    /// \f$K = k \otimes M\f$, where \f$k\f$ is an \f$n \times n\f$ scalar
    /// kernel.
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
    struct AlphaKPairInfo {
        Eigen::Index atom_a = 0;
        Eigen::Index atom_b = 0;
        bool is_frozen = false;
        double inv_l2 = 0.0;
        Eigen::Index length_index = 0;
    };

    struct PreparedAlphaK {
        Eigen::Index num_train = 0;
        Eigen::Index dof = 0;
        std::vector<AlphaKPairInfo> pairs;
        std::vector<double> alpha_E;
        std::vector<double> inv_r_train;
        std::vector<double> c_p_train;
        std::vector<CutoffPairFeatures> cutoff_rows;
        std::vector<std::vector<double>> cutoff_gradient_weights;
        std::vector<double> cutoff_inv_l2;
        bool valid = false;
    };

    enum class HessianPrecision {
        /// Blocked compensated binary64 per-query setup. Preparation throws
        /// std::range_error when 2 / l^2 or a gradient-weight contraction is
        /// not representable in binary64.
        Double,
        LongDouble  ///< Extended-precision (long double) per-query setup.
    };

    explicit Sexpat(const SexpatCF& primitive);
    Sexpat(const SexpatCF& primitive, HessianPrecision precision);
    explicit Sexpat(std::shared_ptr<const SexpatCF> primitive);
    Sexpat(std::shared_ptr<const SexpatCF> primitive,
           HessianPrecision precision);

    void setHessianPrecision(HessianPrecision precision) noexcept
    {
        hessian_precision_ = precision;
    }
    [[nodiscard]] HessianPrecision hessianPrecision() const noexcept
    {
        return hessian_precision_;
    }
    void setUseLongDoubleHessian(bool enabled) noexcept
    {
        hessian_precision_ =
            enabled ? HessianPrecision::LongDouble : HessianPrecision::Double;
    }
    [[nodiscard]] bool useLongDoubleHessian() const noexcept
    {
        return hessian_precision_ == HessianPrecision::LongDouble;
    }

    [[nodiscard]] JointCovarianceTileFunction prepareJointCovarianceTiles(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] MeanFunction prepareMean(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] MeanHessianPreparation prepareMeanHessian(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    using MeanHessianMatrixFunction =
        std::function<bool(const Eigen::VectorXd&, Eigen::MatrixXd&)>;

    /// @brief Dense Sexpat mean Hessian from two GEMMs and the pair blocks.
    [[nodiscard]] MeanHessianMatrixFunction prepareMeanHessianMatrix(
        const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const;

    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override
    {
        return MeanCurvature::Exact;
    }

    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    /// Assemble all Cartesian channels from one sparse pair walk per geometry.
    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override;

    /// Prepare Cartesian derivative weights in active pair coordinates.
    /// Uniform translation weights vanish exactly for moving-moving pairs.
    [[nodiscard]] bool prepareAlphaK(
        const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
        PreparedAlphaK& prepared) const;

    [[nodiscard]] Eigen::VectorXd applyJointCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions,
        const Eigen::VectorXd& weights) const override;

    /// Add the joint kernel action at query geometries to the output arrays.
    void predictMeanAlphaK(
        const Coord& x_train, const Coord& x_test,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
        Eigen::Ref<Eigen::VectorXd> mu_E_out,
        Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>>
            mu_G_out) const;

    /// Apply cached training weights with the same kernel parameters.
    void predictMeanAlphaKPrepared(
        const PreparedAlphaK& prepared, const Coord& x_test,
        Eigen::Ref<Eigen::VectorXd> mu_E_out,
        Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>>
            mu_G_out) const;

    /// Add alpha^T (dK/dtheta) alpha for log amplitude and log lengths.
    /// Local evaluation enters no MPI collectives. Distributed evaluation
    /// assigns each symmetric training pair to one rank and reduces once.
    void trainingGradientAlphaK(
        const Coord& x_train, const Eigen::Ref<const Eigen::VectorXd>& alpha_E,
        const Eigen::Ref<const Eigen::VectorXd>& alpha_G_flat,
        Eigen::Ref<Eigen::VectorXd> quad_out, bool distributed = false,
        std::size_t* local_pair_count = nullptr,
        const linalg::MpiContext* process_group = nullptr) const;

private:
    std::shared_ptr<const SexpatCF> owned_primitive_;
    const SexpatCF* primitive_;
    HessianPrecision hessian_precision_ = HessianPrecision::Double;
};

/// Finite spectral heat kernel as a KernelOperator summand.
///
/// This summand augments either Sexpat or Pullback through Sum and
/// returns only the geodesic component.
class GeodesicHeat : public KernelOperator {
public:
    explicit GeodesicHeat(
        std::shared_ptr<const GeodesicHeatEnergyForceKernel> kernel);

    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override
    {
        return MeanCurvature::Exact;
    }

    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

    [[nodiscard]] const GeodesicHeatEnergyForceKernel& kernel() const
    {
        return *kernel_;
    }

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;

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
