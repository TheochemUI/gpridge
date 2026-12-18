// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef GPR_SPECIESENVIRONMENTKERNEL_H_
#define GPR_SPECIESENVIRONMENTKERNEL_H_

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../auxiliary/MatrixComparison.h"
#include "../linalg/EnvironmentGpuExecutor.h"
#include "../linalg/LocalExecutor.h"
#include "GaussianEnvironmentWeights.h"
#include "KernelOperator.h"

namespace gpr {

namespace linalg {
struct MpiContext;
}

/// Species-resolved descriptors of one configuration. Each row of values is
/// an atomic environment. Its Jacobian has Cartesian components in rows and
/// descriptor features in columns; frozen atoms can contribute environments
/// without introducing independent Cartesian degrees of freedom.
struct AtomicEnvironments {
    std::vector<int> atomic_numbers;
    Eigen::MatrixXd values;
    std::vector<Eigen::MatrixXd> jacobians;
};

/// Atomic descriptors with explicit Cartesian row support. Each Jacobian row
/// maps through support to one of dimensions full moving coordinates. Missing
/// rows are exactly zero; frozen centers remain rows of values.
struct SupportedAtomicEnvironments {
    std::vector<int> atomic_numbers;
    Eigen::MatrixXd values;
    std::vector<Eigen::MatrixXd> jacobians;
    std::vector<std::vector<Eigen::Index>> support;
    Eigen::Index dimensions = 0;
};

/// Sum of atomic radial covariances within each central element. The radial
/// function is squared-exponential unless Matern 5/2 is selected. Neighbor
/// species belong to separate descriptor features. Energy-gradient and
/// gradient-gradient blocks differentiate the same scalar energy kernel.
class SpeciesEnvironmentKernel : public KernelOperator {
public:
    using LengthScales = std::map<int, double>;
    using Descriptor =
        std::function<AtomicEnvironments(const Eigen::VectorXd&)>;
    using SupportedDescriptor =
        std::function<SupportedAtomicEnvironments(const Eigen::VectorXd&)>;

    [[nodiscard]] CrossCovarianceFunction prepareCrossCovariance(
        const Eigen::MatrixXd& training) const override;

    /// Squared-exponential curvature is analytic. Matern 5/2 does not reuse
    /// that Hessian, so callers must not treat it as exact.
    [[nodiscard]] MeanCurvature meanCurvature() const noexcept override
    {
        return matern52_ ? MeanCurvature::Refused : MeanCurvature::Exact;
    }

    [[nodiscard]] bool meanHessianVector(
        const Coord& training, const Eigen::VectorXd& weights,
        const Eigen::VectorXd& position, const Eigen::VectorXd& direction,
        Eigen::VectorXd& action) const override;

    [[nodiscard]] MeanHessianFunction prepareMeanHessianVector(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    SpeciesEnvironmentKernel(
        Descriptor descriptor, LengthScales length_scales,
        double magnitude_variance = 1.0, linalg::LocalExecutor execution = {},
        std::shared_ptr<const linalg::EnvironmentGpuExecutor> device =
            linalg::configuredEnvironmentGpu(),
        bool matern52 = detail::useMatern52EnvironmentKernel())
        : descriptor_(std::move(descriptor)),
          length_scales_(std::move(length_scales)),
          magnitude_variance_(magnitude_variance),
          execution_(std::move(execution)),
          device_(std::move(device)),
          matern52_(matern52)
    {
        if (!descriptor_)
            throw std::invalid_argument("atomic descriptor is required");
        validateParameters(length_scales_, magnitude_variance_);
    }

    [[nodiscard]] double magnitudeVariance() const noexcept
    {
        return magnitude_variance_;
    }

    /// @brief Whether the radial function is Matern 5/2.
    [[nodiscard]] bool matern52() const noexcept
    {
        return matern52_;
    }

    /// @brief Select Matern 5/2 or the squared-exponential radial function.
    void setMatern52(bool enabled) noexcept
    {
        matern52_ = enabled;
    }

    [[nodiscard]] const LengthScales& lengthScales() const noexcept
    {
        return length_scales_;
    }

    /// One configuration pair in [E; Cartesian gradients] order. The default
    /// length scale is one for elements absent from the supplied map.
    [[nodiscard]] static Eigen::MatrixXd energyGradientBlock(
        const AtomicEnvironments& left, const AtomicEnvironments& right,
        const LengthScales& length_scales, double magnitude_variance,
        int log_length_species = 0,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    [[nodiscard]] Eigen::MatrixXd covarianceBlock(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions, Eigen::Index left_channel,
        Eigen::Index right_channel) const override;

    [[nodiscard]] Eigen::VectorXd energyDiagonal(
        const Eigen::MatrixXd& positions) const override;

    [[nodiscard]] MeanFunction prepareMean(
        const Eigen::MatrixXd& training,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] Eigen::VectorXd applyJointCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions,
        const Eigen::VectorXd& weights) const override;

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCrossCovariance(
        const Eigen::MatrixXd& left_positions,
        const Eigen::MatrixXd& right_positions) const override
    {
        if (detail::matrixExactlyEqual(left_positions, right_positions))
            return jointEnergyGradientCovariance(left_positions);
        return assemble(evaluate(left_positions), evaluate(right_positions),
                        left_positions.cols(), right_positions.cols());
    }

    [[nodiscard]] Eigen::MatrixXd jointEnergyGradientCovariance(
        const Eigen::MatrixXd& positions) const override
    {
        const auto environments = evaluate(positions);
        return jointFromEnvironments(environments, length_scales_,
                                     magnitude_variance_, 0, execution_,
                                     device_, matern52_);
    }

    /// Inverse Cartesian step scale induced by the fitted environment metric.
    [[nodiscard]] double directionalInverseLength(
        const Eigen::VectorXd& positions,
        const Eigen::VectorXd& direction) const
    {
        const auto environment = descriptor_(positions);
        if (validateEnvironments(environment) != direction.size() ||
            !direction.allFinite())
            throw std::invalid_argument("invalid environment-kernel direction");
        double inverse_length = 0.0;
        for (Eigen::Index atom = 0; atom < environment.values.rows(); ++atom) {
            const auto found =
                length_scales_.find(environment.atomic_numbers[atom]);
            const double length =
                found == length_scales_.end() ? 1.0 : found->second;
            inverse_length = std::max(
                inverse_length,
                (environment.jacobians[atom].transpose() * direction).norm() /
                    length);
        }
        return inverse_length;
    }

    /// Fit-scoped descriptor rows can be reused across hyperparameter trials.
    /// A positive species requests the analytic derivative with respect to
    /// its log length; zero returns the covariance itself.
    [[nodiscard]] static Eigen::MatrixXd jointFromEnvironments(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        int log_length_species = 0,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    [[nodiscard]] static Eigen::MatrixXd jointFromEnvironments(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        int log_length_species, const linalg::LocalExecutor& execution,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    [[nodiscard]] static Eigen::MatrixXd jointFromEnvironments(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        int log_length_species, const linalg::LocalExecutor& execution,
        const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    /// Covariance followed by log-length derivatives in requested species
    /// order. Descriptor differences and directional contractions share one
    /// traversal.
    [[nodiscard]] static std::vector<Eigen::MatrixXd>
    jointWithLogLengthDerivatives(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        const std::vector<int>& species,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    /// Collective fitting assembly on the supplied process group. All ranks
    /// provide identical descriptor rows and parameters; each geometry pair
    /// has one owner and every rank receives the complete tensors.
    [[nodiscard]] static std::vector<Eigen::MatrixXd>
    jointWithLogLengthDerivatives(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        const std::vector<int>& species, const linalg::MpiContext& context,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    /// Local workers assemble disjoint pairs before the calling thread enters
    /// collectives. An MPI application supplies at least FUNNELED support.
    [[nodiscard]] static std::vector<Eigen::MatrixXd>
    jointWithLogLengthDerivatives(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        const std::vector<int>& species, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    [[nodiscard]] static std::vector<Eigen::MatrixXd>
    jointWithLogLengthDerivatives(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        const std::vector<int>& species, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution,
        const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    /// Inducing-point form of the same tensors. The configurations named by
    /// `inducing` carry the residual process; every other configuration sees
    /// the Nystrom projection K_PZ K_ZZ^-1 K_ZP of the exact covariance, and
    /// its own diagonal block is restored exactly (FITC), so each single
    /// geometry keeps the exact prior energy/force covariance while only
    /// cross-configuration correlations are approximated. Assembly costs one
    /// configuration pair per (configuration, inducing) pair instead of one
    /// per configuration pair. An inducing set naming every configuration
    /// returns jointWithLogLengthDerivatives itself, entry for entry.
    [[nodiscard]] static std::vector<Eigen::MatrixXd>
    sparseJointWithLogLengthDerivatives(
        const std::vector<AtomicEnvironments>& environments,
        const std::vector<Eigen::Index>& inducing,
        const LengthScales& length_scales, double magnitude_variance,
        const std::vector<int>& species, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution,
        const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
        bool matern52 = detail::useMatern52EnvironmentKernel());

    /// Nystrom projection of the covariance alone, without derivatives.
    [[nodiscard]] static Eigen::MatrixXd sparseJointFromEnvironments(
        const std::vector<AtomicEnvironments>& environments,
        const std::vector<Eigen::Index>& inducing,
        const LengthScales& length_scales, double magnitude_variance,
        const linalg::LocalExecutor& execution = {},
        const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device =
            linalg::configuredEnvironmentGpu(),
        bool matern52 = detail::useMatern52EnvironmentKernel());

    /// @brief Fit-scoped precomputed geometric invariants for hyperparameter
    /// optimization over fixed configurations and inducing subset.
    /// Caches hyperparameter-independent descriptor distances, Jacobian
    /// projections, and Gram products `J_a J_b^T` once per unique pair so
    /// repeated L-BFGS / SCG evaluations reduce to cheap scalar-weighted
    /// accumulations with bit-for-bit identical output to
    /// `sparseJointWithLogLengthDerivatives`.
    struct PreparedSparseJoint {
        struct AtomPairInvariant {
            int species = 0;
            double raw_dist2 = 0.0;
            Eigen::VectorXd left_proj;   // J_a (phi_a - phi_b), length d
            Eigen::VectorXd right_proj;  // J_b (phi_a - phi_b), length d
            Eigen::MatrixXd gram;        // J_a J_b^T, d x d
        };
        struct ConfigPairCache {
            Eigen::Index left = 0;
            Eigen::Index right = 0;
            std::vector<AtomPairInvariant> pairs;
        };

        Eigen::Index count = 0;
        Eigen::Index dimensions = 0;
        std::vector<Eigen::Index> inducing_rows;
        bool exact_full = true;
        bool active = false;
        std::vector<ConfigPairCache>
            cross_pairs;  // exact upper triangle OR (i, basis_j)
        std::vector<ConfigPairCache>
            self_pairs;  // (i, i) for sparse FITC diagonal
    };

    /// @brief Precompute hyperparameter-independent geometric invariants once
    /// per environment residual fit. Automatically disables itself (setting
    /// `active = false`) if a GPU device executor is active or if the exact
    /// Gram cache would exceed `max_cache_bytes` (0 = auto host-RAM budget).
    [[nodiscard]] static PreparedSparseJoint prepareSparseJoint(
        const std::vector<AtomicEnvironments>& environments,
        const std::vector<Eigen::Index>& inducing,
        const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution = {},
        const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device =
            nullptr,
        std::size_t max_cache_bytes = 0);

    /// @brief Evaluate the exact joint covariance and species log-length
    /// derivatives from a prepared geometric cache (matching
    /// `sparseJointWithLogLengthDerivatives` identically). Falls back cleanly
    /// to `sparseJointWithLogLengthDerivatives` if `!prepared.active`.
    [[nodiscard]] static std::vector<Eigen::MatrixXd>
    evaluatePreparedSparseJoint(
        const PreparedSparseJoint& prepared,
        const std::vector<AtomicEnvironments>& environments,
        const std::vector<Eigen::Index>& inducing,
        const LengthScales& length_scales, double magnitude_variance,
        const std::vector<int>& species, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution,
        const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
        bool matern52 = detail::useMatern52EnvironmentKernel());

private:
    struct MeanBasis {
        using FeatureRows = Eigen::Matrix<double, Eigen::Dynamic,
                                          Eigen::Dynamic, Eigen::RowMajor>;
        std::vector<int> species;
        FeatureRows values;
        FeatureRows force_weights;
        Eigen::VectorXd energy_weights;
    };
    [[nodiscard]] std::shared_ptr<const MeanBasis> prepareMeanBasis(
        const Eigen::MatrixXd& training, const Eigen::VectorXd& weights) const;
    [[nodiscard]] bool applyMeanHessianBasis(const MeanBasis& basis,
                                             const Eigen::VectorXd& position,
                                             const Eigen::VectorXd& direction,
                                             Eigen::VectorXd& action) const;
    [[nodiscard]] Eigen::VectorXd applyMeanBasis(const Eigen::MatrixXd& query,
                                                 const MeanBasis& basis) const;

    [[nodiscard]] std::vector<Eigen::MatrixXd> forceFeatureWeights(
        const std::vector<AtomicEnvironments>& environments,
        const Eigen::VectorXd& weights) const;

    [[nodiscard]] static std::vector<Eigen::MatrixXd> jointChannels(
        const std::vector<AtomicEnvironments>& environments,
        const LengthScales& length_scales, double magnitude_variance,
        const std::vector<int>& channels, const linalg::MpiContext& context,
        const linalg::LocalExecutor& execution,
        const std::shared_ptr<const linalg::EnvironmentGpuExecutor>& device,
        bool matern52);

    static void validateParameters(const LengthScales& scales, double magnitude)
    {
        if (!std::isfinite(magnitude) || magnitude < 0.0)
            throw std::invalid_argument(
                "atomic covariance weight must be finite and nonnegative");
        for (const auto& [species, length]: scales)
            if (species <= 0 || !std::isfinite(length) || length <= 0.0 ||
                !std::isfinite(1.0 / (length * length)))
                throw std::invalid_argument(
                    "atomic length scales must be finite and positive");
    }

    static Eigen::Index validateEnvironments(
        const AtomicEnvironments& environments)
    {
        const Eigen::Index count = environments.values.rows();
        if (count <= 0 || environments.values.cols() <= 0 ||
            static_cast<Eigen::Index>(environments.atomic_numbers.size()) !=
                count ||
            static_cast<Eigen::Index>(environments.jacobians.size()) != count ||
            !environments.values.allFinite())
            throw std::invalid_argument(
                "atomic environments have invalid dimensions or values");
        const Eigen::Index dimensions = environments.jacobians.front().rows();
        for (Eigen::Index atom = 0; atom < count; ++atom) {
            const auto& jacobian = environments.jacobians[atom];
            if (environments.atomic_numbers[atom] <= 0 ||
                jacobian.rows() != dimensions ||
                jacobian.cols() != environments.values.cols() ||
                !jacobian.allFinite())
                throw std::invalid_argument(
                    "atomic environment species or Jacobian is invalid");
        }
        return dimensions;
    }

    [[nodiscard]] std::vector<AtomicEnvironments> evaluate(
        const Eigen::MatrixXd& positions) const
    {
        if (positions.cols() <= 0 || !positions.allFinite())
            throw std::invalid_argument(
                "atomic covariance positions are invalid");
        std::vector<AtomicEnvironments> result;
        result.reserve(positions.rows());
        for (Eigen::Index i = 0; i < positions.rows(); ++i) {
            auto environment = descriptor_(positions.row(i).transpose());
            if (validateEnvironments(environment) != positions.cols())
                throw std::invalid_argument(
                    "atomic descriptor Jacobian has incompatible Cartesian "
                    "dimensions");
            result.push_back(std::move(environment));
        }
        return result;
    }

    [[nodiscard]] Eigen::MatrixXd assemble(
        const std::vector<AtomicEnvironments>& left,
        const std::vector<AtomicEnvironments>& right, Eigen::Index dl,
        Eigen::Index dr) const;

    Descriptor descriptor_;
    LengthScales length_scales_;
    double magnitude_variance_;
    linalg::LocalExecutor execution_;
    std::shared_ptr<const linalg::EnvironmentGpuExecutor> device_;
    bool matern52_ = false;
};

}  // namespace gpr

#endif  // GPR_SPECIESENVIRONMENTKERNEL_H_
