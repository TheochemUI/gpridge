// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "../../structures/Structures.h"
#include "../covariance_functions/SpeciesEnvironmentKernel.h"
#include "../linalg/MpiCommunicator.h"

namespace gpr {

/// Variational posterior of an additive atomic energy, conditioned on complete
/// energy and Cartesian-gradient observations. Only inducing-size matrices are
/// factored. The fixed descriptor basis is independent of the physical atoms.
class AtomicInducingPosterior {
public:
    struct Basis {
        std::vector<int> atomic_numbers;
        Eigen::MatrixXd values;
    };
    struct Objective {
        double value;
        Eigen::VectorXd gradient;
        double trace_penalty;
    };

    explicit AtomicInducingPosterior(
        std::shared_ptr<const linalg::MpiCommunicator> communication = {});
    ~AtomicInducingPosterior();
    AtomicInducingPosterior(AtomicInducingPosterior&&) noexcept;
    AtomicInducingPosterior& operator=(AtomicInducingPosterior&&) noexcept;
    AtomicInducingPosterior(const AtomicInducingPosterior&) = delete;
    AtomicInducingPosterior& operator=(const AtomicInducingPosterior&) = delete;

    /// Collective on the supplied process group. Owns the complete raw data,
    /// descriptor and inducing centers; each rank caches its configuration
    /// slab. An omitted energy reference selects the first measured energy.
    /// Jitter is a fixed nonnegative fraction of the atomic kernel's magnitude
    /// variance. A values-only descriptor must return the same species and
    /// features as descriptor; when omitted, energy queries use descriptor.
    /// A supplied supported descriptor replaces the dense descriptor for full
    /// queries and training. Its sorted unique row indices retain the complete
    /// Cartesian dimension; the dense descriptor may then be empty.
    void prepare(const Observation& observations,
                 SpeciesEnvironmentKernel::Descriptor descriptor, Basis basis,
                 double inducing_relative_jitter = 0.0,
                 std::optional<double> energy_reference = std::nullopt,
                 SpeciesEnvironmentKernel::Descriptor values_descriptor = {},
                 SpeciesEnvironmentKernel::SupportedDescriptor
                     supported_descriptor = {});

    /// Parameter order: log magnitude variance, sorted species log lengths,
    /// log energy noise variance, log gradient noise variance.
    [[nodiscard]] const std::vector<int>& parameterSpecies() const noexcept;
    [[nodiscard]] Eigen::VectorXd initialParameters(
        double magnitude_variance,
        const SpeciesEnvironmentKernel::LengthScales& lengths,
        double energy_noise_variance, double gradient_noise_variance) const;

    /// Collective variational negative log evidence and its exact derivatives.
    /// Invalid numerical parameters return infinity and a nonfinite gradient.
    [[nodiscard]] Objective evaluate(const Eigen::VectorXd& log_theta) const;
    /// Collective conditioning at the supplied parameters, without
    /// optimization. A rejected fit invalidates the prediction state.
    [[nodiscard]] bool fit(const Eigen::VectorXd& log_theta);
    [[nodiscard]] bool built() const noexcept;
    void invalidate() noexcept;
    [[nodiscard]] Eigen::Index observationCount() const noexcept;
    [[nodiscard]] Eigen::Index inducingCount() const noexcept;
    /// Stored Jacobian coefficients in this rank's training cache. Rows that
    /// are identically zero occupy no coefficient storage.
    [[nodiscard]] std::size_t cachedJacobianElements() const noexcept;

    /// Maximum descriptor Jacobian Frobenius norm divided by its fitted
    /// species length. The bound includes coordinates orthogonal to a query
    /// direction and supplies a Cartesian finite-difference scale.
    [[nodiscard]] double inverseCartesianLengthScale(
        const Eigen::VectorXd& position) const;
    /// Queries are rank-local. They return physical energy/gradient units and
    /// include all moving Cartesian coordinates, with E shaped 1-by-N and G
    /// shaped N-by-D. Variance is latent: observation noise is absent, and the
    /// unresolved prior covariance K-Q is retained.
    void calculatePotential(Observation& image) const;
    void calculateVariance(Observation& image) const;
    /// Energy marginals use descriptor values and one inducing row per query,
    /// without assembling Cartesian-gradient rows or covariance terms.
    void calculateEnergyVariance(const EigenMatrix& positions,
                                 Eigen::RowVectorXd& variance) const;
    /// Joint layout: every energy, followed by each Cartesian gradient column.
    void calculateCovariance(const EigenMatrix& positions,
                             EigenMatrix& covariance) const;
    [[nodiscard]] double functionalVariance(
        const EigenMatrix& positions, const Eigen::VectorXd& weights) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpr
